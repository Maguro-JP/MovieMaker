"""編集画面の「制作チャット」から送った「生成: 」の文を入口が断るときの動きと、依頼の文の並び方を確かめる。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog
from moviemaker.chat import studio_command
from moviemaker.desktop import create_application, Editor
from moviemaker.instruction import Request
from moviemaker.studio import Studio

SCENE = "夕焼けの砂浜を犬が走る"
STILL = "examples/idle/03-fox.png"
CLOSE_AND_SEND = "新しい動画を作るときは、編集画面を閉じてから、チャットに「生成: 」に続けて指示を送ってください。"
PICTURE_FIRST = ("立ち絵の待機で新しい動画を作るときは、編集画面を閉じて、資料絵を選んでから、"
                 "チャットに「生成: 」に続けて指示を送ってください。")
UNSAVED = "保存していない編集があるため、編集画面は開いたままにしています。"
NO_PICTURE = "絵の内容が書かれていません。何を映すかを書いてください（例: 猫が歩く 4秒）。"
NO_ARTWORK = "資料絵を選んでから送信してください。"


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = QSettings(str(self.root / "app.ini"), QSettings.IniFormat)
        self.editor = Editor(self.settings)
        self.addCleanup(self.editor.deleteLater)
        # 生成モデルの選択を、動かす PC の環境変数に頼らせない
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in ("MOVIEMAKER_WAN", "MOVIEMAKER_WAN22", "MOVIEMAKER_VACE", "MOVIEMAKER_LTX", "MOVIEMAKER_VIDEO_MODE"):
            os.environ.pop(name, None)
        # この PC の GPU と取得済みのモデルの有無で、作成の前の案内に分かれないようにする
        for name, value in (("getting_started.video_model_blocked", ""), ("first_setup.model_ready", True),
                            ("first_setup.translator_ready", True)):
            ready = patch(f"moviemaker.{name}", return_value=value)
            ready.start()
            self.addCleanup(ready.stop)
        # 待ち続ける窓（資料絵を選ぶ窓、開き直した編集画面）は、開いたら落とす。止まる試験は、原因を追いにくい
        for target, name in ((QFileDialog, "getOpenFileName"), (Studio, "exec")):
            blocked = patch.object(target, name, side_effect=AssertionError(f"{name} が呼ばれました"))
            blocked.start()
            self.addCleanup(blocked.stop)

    def choose(self, engine, artwork="", last_video=""):
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData(engine))
        self.assertEqual(self.editor.video_mode.currentData(), engine)
        self.editor.artwork = artwork
        self.editor.last_video = last_video

    def replies(self):
        return [m["content"] for m in self.editor.conversation.entries if m["role"] == "assistant"]

    def sent(self):
        return [m["content"] for m in self.editor.conversation.entries if m["role"] == "user"]

    def studio(self):
        s = Studio(self.settings, self.editor)
        self.addCleanup(s.deleteLater)
        s.add_paths([STILL], initial=True)
        s.show()
        s.open_chat()
        return s

    def send(self, s, text):
        """制作チャットに文を送り、入口の作成に渡った依頼を返す（作成は始めない）。"""
        self.editor.conversation.entries.clear()
        with patch.object(self.editor, "start_instruction") as start:
            s.chat_panel.input.setPlainText(text)
            s.chat_panel.send()
        return [(r.engine, r.seconds, r.fps, r.prompt, r.reference) for r in (c.args[0] for c in start.call_args_list)]

    def send_to_entry(self, text):
        self.editor.conversation.entries.clear()
        with patch.object(self.editor, "start_instruction") as start:
            self.editor.chat.input.setPlainText(text)
            self.editor.chat.send()
        return [(r.engine, r.seconds, r.fps, r.prompt, r.reference) for r in (c.args[0] for c in start.call_args_list)]


class RefusedByTheEntryTests(Case):
    """入口が断る文を編集画面から送ったときは、編集画面を閉じない。"""

    def test_refused_text_keeps_the_studio_and_its_history(self):
        cases = (("wan", "", "生成: 4秒", NO_PICTURE), ("wan", "", "生成: 181秒", "この方式は1〜180秒で指定してください。"),
                 ("wan", "", "生成: 60fps", NO_PICTURE), ("wan", "", "生成: 2.5秒 猫", "秒数は整数で指定してください。"),
                 ("wan", "", "生成: 25fps 猫が歩く", "出力は24、30、48、60、120 fpsから指定してください。"),
                 ("wan22", STILL, "生成: 4秒", NO_PICTURE), ("vace", STILL, "生成: 61秒 猫", "この方式は1〜60秒で指定してください。"),
                 ("ltx", STILL, "生成: 9秒", NO_PICTURE), ("ltx", STILL, "生成: 61秒 猫が歩く", "この方式は1〜60秒で指定してください。"))
        s = self.studio()
        studio_command(s, "明るさを10上げて")
        studio_command(s, "元に戻す")
        self.assertEqual((s.movie, len(s.redo_stack)), (s.saved, 1))
        for engine, artwork, text, reply in cases:
            with self.subTest(engine=engine, text=text):
                self.choose(engine, artwork)
                self.assertEqual(self.send(s, text), [])
                self.assertEqual(self.replies(), [reply])
                self.assertEqual(self.sent(), [text])
                self.assertTrue(s.isVisible())
                self.assertEqual(len(s.redo_stack), 1)  # 閉じると、やり直しの履歴が失われる

    def test_cancelled_picture_dialog_keeps_the_studio_open(self):
        s = self.studio()
        for engine in ("wan22", "vace", "ltx"):
            with self.subTest(engine=engine), patch.object(QFileDialog, "getOpenFileName", return_value=("", "")) as picker:
                self.choose(engine)
                self.assertEqual(self.send(s, "生成: " + SCENE), [])
                picker.assert_called_once()
                # 選んでいる間に制作チャットから次の文を送れないよう、窓の持ち主は制作チャットにする
                self.assertIs(picker.call_args.args[0], s.chat_window)
                self.assertEqual(self.replies(), [NO_ARTWORK])
                self.assertTrue(s.isVisible())
                self.assertEqual(self.editor.artwork, "")

    def test_chosen_picture_closes_the_studio_and_starts_the_video(self):
        for engine in ("wan22", "vace", "ltx"):
            with self.subTest(engine=engine), patch.object(QFileDialog, "getOpenFileName", return_value=(STILL, "")) as picker:
                self.choose(engine)
                s = self.studio()
                started = self.send(s, "生成: " + SCENE + "。3秒")
                picker.assert_called_once()  # 入口で、もう一度は聞かない
                self.assertEqual([(r[0], r[1], r[3], Path(r[4])) for r in started], [(engine, 3, SCENE, Path(STILL))])
                self.assertEqual(self.replies(), [])
                self.assertFalse(s.isVisible())
                self.assertEqual(self.editor.art_button.text(), "資料絵  03-fox.png")

    def test_refused_text_does_not_ask_for_a_picture(self):
        """始められない文では、資料絵を選ぶ窓を開かずに断る（選んだ手間を無駄にしない）。入口も編集画面も同じ。"""
        for engine, text, reply in (("wan22", "生成: 4秒", NO_PICTURE), ("vace", "生成: 4秒", NO_PICTURE), ("ltx", "生成: 4秒", NO_PICTURE),
                                    ("wan22", "生成: 61秒 猫", "この方式は1〜60秒で指定してください。"),
                                    ("ltx", "生成: 25fps 猫が歩く", "出力は24、30、48、60、120 fpsから指定してください。")):
            with self.subTest(engine=engine, text=text), \
                    patch.object(QFileDialog, "getOpenFileName", return_value=(STILL, "")) as picker:
                self.choose(engine)
                s = self.studio()
                for send in (self.send_to_entry, lambda text: self.send(s, text)):
                    self.assertEqual((send(text), self.replies()), ([], [reply]))
                    picker.assert_not_called()
                    self.assertEqual(self.editor.artwork, "")
                self.assertTrue(s.isVisible())

    def test_chosen_picture_does_not_close_the_studio_when_the_video_cannot_start(self):
        broken = str(Path(self.enterContext(tempfile.TemporaryDirectory())) / "壊れた絵.png")
        Path(broken).write_bytes(b"not a picture")
        self.choose("wan22")
        s = self.studio()
        with patch.object(QFileDialog, "getOpenFileName", return_value=(broken, "")) as picker:
            self.assertEqual(self.send(s, "生成: " + SCENE), [])
            picker.assert_called_once()
        self.assertEqual(self.replies(), ["資料絵を読めません。"])
        self.assertTrue(s.isVisible())

    def test_edit_made_while_choosing_the_picture_keeps_the_studio_open(self):
        self.choose("wan22")
        s = self.studio()

        def edit_then_choose(*args, **kwargs):
            studio_command(s, "明るさを10上げて")
            return STILL, ""
        with patch.object(QFileDialog, "getOpenFileName", side_effect=edit_then_choose), \
                patch("moviemaker.studio.QMessageBox.question") as confirm:
            self.assertEqual(self.send(s, "生成: " + SCENE), [])
            confirm.assert_not_called()
        self.assertEqual(self.replies(), [UNSAVED + CLOSE_AND_SEND])
        self.assertTrue(s.isVisible())
        self.assertEqual(s.current().brightness, 10)

    def test_studio_answers_what_the_entry_would_answer(self):
        """編集画面は、入口が作成を始める文でだけ閉じ、断る文には、入口と同じ言葉を返す。"""
        texts = ("生成: " + SCENE, "生成：" + SCENE + " 4秒", "生成: 4秒", "生成: 9秒", "生成: 60fps", "生成: 。", "生成: 4秒 猫",
                 "生成: 2.5秒 猫", "生成: 25fps 猫が歩く", "生成: 11秒 猫が歩く", "生成: 猫が歩く。3秒", "生成: 4秒でお願いします")
        scenes = [("wan", "", "")] + [(engine, artwork, chosen) for engine in ("wan22", "vace", "ltx")
                                      for artwork, chosen in ((STILL, ""), ("", ""), ("", STILL))]
        closed = 0
        s = self.studio()
        for engine, artwork, chosen in scenes:
            for text in texts:
                with self.subTest(engine=engine, artwork=artwork, chosen=chosen, text=text), \
                        patch.object(QFileDialog, "getOpenFileName", return_value=(chosen, "")) as picker:
                    self.choose(engine, artwork)
                    entry = (self.send_to_entry(text), self.replies(), picker.call_count)
                    picker.reset_mock()
                    self.choose(engine, artwork)
                    if not s.isVisible():  # 閉じたときだけ、開き直す
                        s = self.studio()
                    self.assertEqual((self.send(s, text), self.replies(), picker.call_count), entry)
                    self.assertEqual(s.isVisible(), not entry[0])
                    closed += not s.isVisible()
        self.assertGreater(closed, 30)


class PortraitTests(Case):
    """立ち絵の待機を選んでいるときに、編集画面から送った「生成: 」の文。"""

    def test_notice_says_to_choose_the_picture_first(self):
        """前の動画があって資料絵が無いと、入口は「生成: 」の文も編集画面に回す。閉じて送り直す案内は出さない。"""
        from moviemaker.chat_video import sample
        self.choose("portrait", "", STILL)
        s = self.studio()
        for text in ("生成: 微笑んで右を見る", "生成: " + SCENE):
            with self.subTest(text=text):
                self.assertEqual(self.send(s, text), [])
                self.assertEqual(self.replies(), [PICTURE_FIRST])
                self.assertTrue(s.isVisible())
        studio_command(s, "明るさを10上げて")
        self.assertEqual(self.send(s, "生成: 微笑んで右を見る"), [])
        self.assertEqual(self.replies(), [UNSAVED + PICTURE_FIRST])
        self.assertTrue(s.isVisible())
        # 案内のとおりに、資料絵を選んでから入口のチャットに送ると、作成が始まる
        with patch.object(self.editor, "open_studio") as reopened:
            self.choose("portrait", str(sample()), STILL)
            started = self.send_to_entry("生成: 微笑んで右を見る")
            reopened.assert_not_called()
        self.assertEqual([r[0] for r in started], ["portrait"])

    def test_other_states_keep_the_notice_that_works(self):
        """資料絵を選んであるとき・前の動画が無いときは、閉じて送り直せば入口が作成に進むので、今までの案内を返す。"""
        from moviemaker.chat_video import sample
        s = self.studio()
        for artwork, last_video in ((str(sample()), STILL), (str(sample()), ""), ("", "")):
            with self.subTest(artwork=artwork, last_video=last_video):
                self.choose("portrait", artwork, last_video)
                self.assertEqual(self.send(s, "生成: 微笑んで右を見る"), [])
                self.assertEqual(self.replies(), [CLOSE_AND_SEND])
                self.assertTrue(s.isVisible())


class CannotStartTests(Case):
    """入口が作成に進めないときは、編集画面を閉じず、入口にも渡さない。"""

    def test_entry_that_cannot_start_is_not_asked(self):
        from moviemaker.chat_video import sample
        s = self.studio()
        with patch.object(self.editor, "chat_command", return_value="") as handed, \
                patch.object(self.editor, "open_studio") as reopened:
            for artwork, last_video in ((str(sample()), STILL), (str(sample()), ""), ("", "")):
                with self.subTest(engine="portrait", artwork=artwork, last_video=last_video):
                    self.choose("portrait", artwork, last_video)
                    self.send(s, "生成: 微笑んで右を見る")
                    self.assertEqual(self.replies(), [CLOSE_AND_SEND])
            self.choose("wan")
            for name in ("job", "_instruction_job"):
                with self.subTest(busy=name), patch.object(self.editor, name, object()):
                    self.send(s, "生成: " + SCENE)
                    self.assertEqual(self.replies(), [CLOSE_AND_SEND])
            handed.assert_not_called()
            reopened.assert_not_called()
        self.assertTrue(s.isVisible())


class ListedRequestTests(Case):
    """作成を始めるときに、依頼の文を利用者の文として並べるかどうか。"""

    def jobs(self, needs_setup=False):
        return (patch("moviemaker.desktop.InstructionJob", side_effect=lambda req, _: MagicMock(request=req)),
                patch("moviemaker.getting_started.needs_setup", return_value=needs_setup))

    def test_request_from_the_instruction_tab_is_listed_after_an_unanswered_text(self):
        """「指示」タブの依頼は、チャットの最後の行が何であっても並べる。"""
        job, setup = self.jobs()
        with job, setup:
            for last in ("猫が歩く動画を作りたいのですが、どう書けばよいですか", "猫が歩く", "生成: 猫が歩く"):
                with self.subTest(last=last):
                    self.editor.conversation.entries[:] = [dict(role="user", content=last)]
                    self.editor.start_tab_instruction(Request("猫が歩く", None, 4, 60, str(self.root / "a.mp4"), engine="wan"))
                    self.editor._instruction_job = None
                    self.assertEqual(self.sent(), [last, "猫が歩く"])

    def test_text_sent_from_the_chat_is_listed_once(self):
        job, setup = self.jobs()
        for engine, artwork in (("wan", ""), ("wan22", STILL), ("vace", STILL), ("ltx", STILL)):
            for text in ("生成: " + SCENE, SCENE + "。3秒", "2秒、" + SCENE):
                with self.subTest(engine=engine, text=text), job as started, setup:
                    self.choose(engine, artwork)
                    self.editor.conversation.entries.clear()
                    self.editor.chat.input.setPlainText(text)
                    self.editor.chat.send()
                    self.editor._instruction_job = None
                    self.assertEqual([c.args[0].prompt for c in started.call_args_list], [SCENE])
                    self.assertEqual(self.sent(), [text])

    def test_text_sent_from_the_chat_is_listed_once_after_the_setup(self):
        """AI の準備を挟んで作成が始まるときも、チャットから送った文を、もう一度は並べない。"""
        self.choose("wan")
        proceed = []
        job, _ = self.jobs()
        with job as started, patch("moviemaker.getting_started.needs_setup", return_value=True) as needs, \
                patch("moviemaker.getting_started.offer_setup", side_effect=lambda parent, go, declined, **_: proceed.append(go)):
            self.editor.conversation.entries.clear()
            self.editor.chat.input.setPlainText("生成: " + SCENE)
            self.editor.chat.send()
            started.assert_not_called()
            self.editor.conversation.post("AI の準備が終わりました。")
            needs.return_value = False
            proceed[0]()
            started.assert_called_once()
        self.editor._instruction_job = None
        self.assertEqual(self.sent(), ["生成: " + SCENE])


if __name__ == "__main__":
    unittest.main()
