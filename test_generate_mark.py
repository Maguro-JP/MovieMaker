"""チャットの「生成: 」の印（新しい動画と決めて送る文）の動きを確かめる。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch
from PySide6.QtCore import QSettings
from moviemaker import chat as chat_module
from moviemaker.chat import studio_command
from moviemaker.chat_video import video_prompt
from moviemaker.desktop import create_application, Editor
from moviemaker.studio import Studio

SCENE = "夕焼けの砂浜を犬が走る"
STILL = "examples/idle/03-fox.png"


class GenerateMarkCase(unittest.TestCase):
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

    def choose(self, engine):
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData(engine))
        self.assertEqual(self.editor.video_mode.currentData(), engine)

    def replies(self):
        return [m["content"] for m in self.editor.conversation.entries if m["role"] == "assistant"]

    def sent(self):
        return [m["content"] for m in self.editor.conversation.entries if m["role"] == "user"]


class TakeBackInTheFirstChatTests(GenerateMarkCase):
    """入口のチャットの取り消しの言い方は、新しい動画の指示にしない。"""
    WORDS = ("今のやめて","やっぱりやめて","さっきのを取り消して","元に戻して","元に戻す","やめて","キャンセル","停止")

    def test_no_video_is_started(self):
        for engine in ("wan", "wan22", "portrait"):
            for video in ("", STILL):
                self.choose(engine)
                self.editor.last_video = video
                for text in self.WORDS:
                    with (self.subTest(text, engine=engine, video=video), patch.object(self.editor, "start_instruction") as start,
                          patch.object(self.editor, "choose_art") as art, patch.object(self.editor, "open_studio") as studio):
                        self.assertIn("いま作成している動画は無い", self.editor.chat_command(text))
                        for called in (start, art, studio):
                            called.assert_not_called()

    def test_the_words_stop_a_video_being_made(self):
        self.addCleanup(setattr, self.editor, "_instruction_job", None)
        self.editor._instruction_job = object()
        with patch.object(self.editor, "stop_instruction") as stop:
            for text in ("停止", "やめて", "やっぱりやめて", "キャンセル"):
                self.editor.chat_command(text)
            self.assertEqual(stop.call_count, 4)
            for text in ("元に戻して", "猫が歩く"):
                with self.assertRaisesRegex(ValueError, "作成中です"):
                    self.editor.chat_command(text)
            self.assertEqual(stop.call_count, 4)


class StudioChatTests(GenerateMarkCase):
    """編集画面の「制作チャット」に届いた「生成: 」の文。"""

    def studio(self, parent=True):
        s = Studio(self.settings, self.editor if parent else None)
        self.addCleanup(s.deleteLater)
        s.add_paths([STILL], initial=True)
        s.show()
        s.open_chat()
        return s

    def send(self, s, text):
        s.chat_panel.session.entries.clear()
        s.chat_panel.input.setPlainText(text)
        s.chat_panel.send()

    def test_marked_text_closes_the_studio_and_starts_a_new_video(self):
        self.choose("wan")
        for text in ("生成: " + SCENE, "生成：" + SCENE, " 生成 :" + SCENE):
            with self.subTest(text=text), patch.object(self.editor, "start_instruction") as start:
                s = self.studio()
                self.send(s, text)
                start.assert_called_once()
                request = start.call_args[0][0]
                self.assertEqual((request.seconds, request.prompt, request.engine), (*video_prompt(SCENE, 5), "wan"))
                self.assertFalse(s.isVisible())
                self.assertEqual(self.replies(), [])

    def test_unsaved_edits_keep_the_studio_open_and_say_what_to_do(self):
        self.choose("wan")
        s = self.studio()
        studio_command(s, "明るさを10上げて")
        edited = s.movie
        with patch.object(self.editor, "start_instruction") as start, \
                patch("moviemaker.studio.QMessageBox.question") as confirm:
            self.send(s, "生成: " + SCENE)
            start.assert_not_called()
            confirm.assert_not_called()
        self.assertTrue(s.isVisible())
        self.assertIs(s.movie, edited)
        self.assertEqual(len(self.replies()), 1)
        self.assertIn("保存していない編集", self.replies()[0])
        self.assertIn("編集画面を閉じてから、チャットに「生成: 」に続けて", self.replies()[0])
        # 編集を取り消して、失われる物が無くなれば、そのまま作成に進む
        studio_command(s, "元に戻す")
        with patch.object(self.editor, "start_instruction") as start:
            self.send(s, "生成: " + SCENE)
            start.assert_called_once()
        self.assertFalse(s.isVisible())

    def test_mark_alone_asks_for_the_content_without_closing(self):
        self.choose("wan")
        s = self.studio()
        for text in ("生成:", "生成： "):
            with self.subTest(text=text), patch.object(self.editor, "start_instruction") as start:
                self.send(s, text)
                start.assert_not_called()
                self.assertTrue(s.isVisible())
                self.assertEqual(len(self.replies()), 1)
                self.assertIn("「生成: 」に続けて", self.replies()[0])

    def test_mark_alone_in_the_studio_shows_the_example_for_the_engine(self):
        s = self.studio()
        for engine, example in (("wan", "例: 生成: 夕暮れの海岸に白い波が打ち寄せる"), ("portrait", "例: 生成: 微笑んで右を見る")):
            with self.subTest(engine=engine):
                self.choose(engine)
                self.send(s, "生成:")
                self.assertEqual(len(self.replies()), 1)
                self.assertTrue(self.replies()[0].endswith(example), self.replies()[0])
        self.assertTrue(s.isVisible())

    def test_studio_stays_open_when_the_entry_cannot_start(self):
        notice = "新しい動画を作るときは、編集画面を閉じてから、チャットに「生成: 」に続けて指示を送ってください。"
        s = self.studio()
        with patch.object(self.editor, "start_instruction") as start, patch.object(self.editor, "open_studio") as reopened:
            # 立ち絵の待機は、印の付いた文も編集画面に回すことがある。閉じて渡すと、編集画面が開き直す
            self.choose("portrait")
            self.send(s, "生成: " + SCENE)
            self.assertEqual(self.replies(), [notice])
            # 入口が書き出しや作成の途中のときも、閉じない
            self.choose("wan")
            for name in ("job", "_instruction_job"):
                with self.subTest(busy=name), patch.object(self.editor, name, object()):
                    self.send(s, "生成: " + SCENE)
                    self.assertEqual(self.replies(), [notice])
            start.assert_not_called()
            reopened.assert_not_called()
        self.assertTrue(s.isVisible())
        # 入口のチャットを持たない編集画面（単体で開いた画面）でも、同じ案内を返す
        alone = self.studio(parent=False)
        self.assertEqual(studio_command(alone, "生成: " + SCENE), notice)
        self.assertTrue(alone.isVisible())

    def test_running_studio_job_is_reported_first(self):
        self.choose("wan")
        s = self.studio()
        with patch.object(s, "job", object()), patch.object(self.editor, "start_instruction") as start:
            with self.assertRaisesRegex(ValueError, "処理中です"):
                studio_command(s, "生成: " + SCENE)
            start.assert_not_called()
        self.assertTrue(s.isVisible())

    def test_text_without_the_mark_is_still_read_as_an_edit(self):
        self.choose("wan")
        s = self.studio()
        asked = []
        with patch.object(self.editor, "start_instruction") as start, \
                patch.object(chat_module.Conversation, "ask", lambda *a, **k: asked.append(1)):
            self.assertEqual(studio_command(s, "明るさを10上げて"), "1番  明るさ 10%")
            for text in (SCENE, "動画生成: " + SCENE, "生成して: " + SCENE, "再生成"):
                with self.subTest(text=text):
                    before = len(asked)
                    studio_command(s, text)
                    self.assertEqual(len(asked), before + 1)
            start.assert_not_called()
        self.assertTrue(s.isVisible())
        self.assertEqual(s.current().brightness, 10)

    def test_marked_text_typed_into_the_studio_opened_from_the_entry_chat(self):
        """入口のチャットから開いた編集画面で、案内どおり「生成: 」を送る。"""
        self.choose("wan")
        self.editor.last_video = STILL
        self.addCleanup(setattr, self.editor, "last_video", "")
        seen = []

        def shown(dialog):
            for _ in range(5):
                self.app.processEvents()
            dialog.show()
            dialog.chat_panel.input.setPlainText("生成: " + SCENE)
            dialog.chat_panel.send()
            seen.append(dialog.isVisible())
            return 0
        with patch.object(Studio, "exec", shown), patch.object(self.editor, "start_instruction") as start:
            self.editor.chat.input.setPlainText("編集")
            self.editor.chat.send()
            start.assert_called_once()
            self.assertEqual(start.call_args[0][0].prompt, video_prompt(SCENE, 5)[1])
        self.assertEqual(seen, [False])
        self.assertEqual(self.sent(), ["編集", "生成: " + SCENE])


class EntryChatTests(GenerateMarkCase):
    """入口のチャットに届いた「生成: 」の文。"""

    def send(self, text):
        self.editor.conversation.entries.clear()
        self.editor.chat.input.setPlainText(text)
        self.editor.chat.send()

    def started(self, text):
        """文を送り、作成のジョブに渡った依頼を返す（ジョブは動かさない）。"""
        with patch("moviemaker.desktop.InstructionJob", side_effect=lambda req, _: MagicMock(request=req)) as job, \
                patch("moviemaker.getting_started.needs_setup", return_value=False):
            self.send(text)
        self.editor._instruction_job = None
        return [call.args[0] for call in job.call_args_list]

    def test_sent_text_is_listed_once(self):
        """依頼の文は、送った文から印や秒数を外した物。利用者の文として、もう一度は並べない。"""
        self.choose("wan14")
        for text, seconds in (("生成: " + SCENE, 4), ("生成：" + SCENE, 4), (SCENE, 4),
                              (SCENE + "。3秒", 3), ("生成: " + SCENE + "。3秒", 3), ("2秒、" + SCENE, 2)):
            with self.subTest(text=text):
                requests = self.started(text)
                self.assertEqual([(r.prompt, r.seconds) for r in requests], [(SCENE, seconds)])
                self.assertEqual(self.sent(), [text])
                self.assertTrue(self.replies()[0].startswith("作成中"))
        # 資料絵から作る生成モデルでも同じ
        self.editor.artwork = STILL
        self.addCleanup(setattr, self.editor, "artwork", "")
        for engine in ("wan22", "vace", "ltx"):
            for text in ("生成: " + SCENE, SCENE + "。3秒"):
                with self.subTest(engine=engine, text=text):
                    self.choose(engine)
                    requests = self.started(text)
                    self.assertEqual([r.prompt for r in requests], [SCENE])
                    self.assertEqual(self.sent(), [text])

    def test_example_in_the_notice_starts_a_video_with_every_engine(self):
        """印だけの文に返す例文は、選んでいる生成モデルで、そのまま送ると作成が始まる。"""
        import re
        from moviemaker.chat_video import sample
        engines = [self.editor.video_mode.itemData(i) for i in range(self.editor.video_mode.count())]
        self.assertEqual(sorted(engines), ["h3", "ltx", "portrait", "turbo", "vace", "wan", "wan14", "wan14i", "wan22"])
        self.addCleanup(setattr, self.editor, "artwork", "")
        for engine in engines:
            for mark in ("生成:", "生成： "):
                with self.subTest(engine=engine, mark=mark), patch.object(self.editor, "start_instruction") as start:
                    self.choose(engine)
                    self.editor.artwork = "" if engine in ("wan14", "wan", "turbo") else str(sample())
                    self.send(mark)
                    start.assert_not_called()
                    self.assertEqual(len(self.replies()), 1)
                    example = re.search(r"例: (生成: .+)$", self.replies()[0])
                    self.assertIsNotNone(example, self.replies()[0])
                    self.send(example[1])
                    start.assert_called_once()
                    self.assertEqual(start.call_args[0][0].engine, engine)
                    self.assertEqual(self.replies(), [])

    def test_mark_alone_does_not_open_the_picture_dialog(self):
        """資料絵から作る生成モデルで資料絵が無くても、印だけの文では、資料絵を選ぶ窓を開かない。"""
        self.editor.artwork = ""
        for engine in ("wan22", "vace", "ltx", "portrait"):
            with self.subTest(engine=engine), patch.object(self.editor, "start_instruction") as start, \
                    patch("moviemaker.desktop.QFileDialog.getOpenFileName", return_value=("", "")) as picker:
                self.choose(engine)
                self.send("生成:")
                picker.assert_not_called()
                start.assert_not_called()
                self.assertEqual(len(self.replies()), 1)
                self.assertIn("「生成: 」に続けて", self.replies()[0])
                # 内容のある文では、今までどおり、資料絵を選ぶ窓を開く
                self.send("生成: " + SCENE)
                picker.assert_called_once()
                self.assertEqual(self.replies(), ["資料絵を選んでから送信してください。"])

    def test_text_with_only_settings_is_refused_before_starting(self):
        """設定の語や記号しか無い文は、作成を始めてから断るのではなく、送ったときに断る。"""
        from moviemaker.chat_video import sample
        notice = "絵の内容が書かれていません。何を映すかを書いてください（例: 猫が歩く 4秒）。"
        self.addCleanup(setattr, self.editor, "artwork", "")

        def outcome(engine, text):
            self.choose(engine)
            self.editor.artwork = "" if engine in ("wan14", "wan", "turbo") else str(sample())
            with patch.object(self.editor, "start_instruction") as start:
                self.send(text)
            requests = [call.args[0] for call in start.call_args_list]
            return [(r.engine, r.seconds, r.fps) for r in requests], self.replies()

        # 文章だけから作る Wan 2.1 は、絵の内容が無ければ何も映せない。新しい動画と決めて送った文は、記号だけでも断る
        for text in ("生成: 4秒", "生成：4秒", "生成: 60fps", "生成: 。", "生成: 4秒 60fps", "生成: 4秒でお願いします",
                     "4秒", "4秒でお願いします"):
            with self.subTest(engine="wan", text=text):
                self.assertEqual(outcome("wan", text), ([], [notice]))
        # 印の無い文は、ワーカーが断らない物（記号や英字の設定だけ）を、今までどおり作成に渡す
        for text in ("60fps", "。"):
            with self.subTest(engine="wan", text=text):
                self.assertEqual(outcome("wan", text), ([("wan", 4, 60)], []))
        # 資料絵から作る生成モデルは、ワーカーが英訳で断る文（日本語の設定の語だけ）を断る
        for engine in ("wan22", "vace", "ltx"):
            for text in ("生成: 4秒", "生成: 4秒 60fps", "生成: 4秒でお願いします", "4秒"):
                with self.subTest(engine=engine, text=text):
                    self.assertEqual(outcome(engine, text), ([], [notice]))
            # 資料絵だけで作れている依頼は、今までどおり作る
            for text, fps in (("生成: 60fps", 60), ("生成: 。", None), ("60fps", 60)):
                with self.subTest(engine=engine, text=text):
                    started, replies = outcome(engine, text)
                    self.assertEqual([r[:2] for r in started], [(engine, 4)])
                    self.assertEqual(replies, [])
                    if fps:
                        self.assertEqual(started[0][2], fps)
        # 立ち絵の待機は、秒数だけで待機の動画を作る
        for text in ("生成: 4秒", "4秒"):
            with self.subTest(engine="portrait", text=text):
                self.assertEqual(outcome("portrait", text), ([("portrait", 4, 24)], []))
        # 秒数と fps の断りは、今までどおり先に出る
        for text, reply in (("生成: 181秒", "この方式は1〜180秒で指定してください。"), ("生成: 2.5秒", "秒数は整数で指定してください。"),
                            ("生成: 25fps", "出力は24、30、48、60、120 fpsから指定してください。")):
            with self.subTest(text=text):
                self.assertEqual(outcome("wan", text), ([], [reply]))
        # 絵の内容がある文と、絵文字だけの文は、今までどおり作る
        for engine in ("wan", "wan22", "vace", "ltx"):
            for text in ("生成: 猫が歩く 4秒", "生成: 🐈 4秒", "生成: a cat walks", "猫が歩く。4秒", "生成: 48fps 猫が歩く"):
                with self.subTest(engine=engine, text=text):
                    started, replies = outcome(engine, text)
                    self.assertEqual(([r[:2] for r in started], replies), ([(engine, 4)], []))

    def test_refusal_matches_what_the_worker_refuses(self):
        """作成の前の断りは、ワーカーが英訳で断る文と同じ文に、同じ言葉で出す。"""
        from moviemaker import generate_ai
        from moviemaker.chat_video import require_picture

        class Reached(Exception):
            """翻訳モデルの読み込みまで進んだ（絵の内容がある）。"""

        def worker(text):
            try:
                with patch.object(generate_ai, "translator_assets", side_effect=Reached), \
                        patch.object(generate_ai, "stage"):
                    generate_ai.translate(text)
            except Reached:
                return ""
            except ValueError as refused:
                return str(refused)
            return ""

        def entry(text, engine, marked=False):
            try:
                require_picture(text, engine, marked)
            except ValueError as refused:
                return str(refused)
            return ""

        self.assertTrue(worker("4秒").startswith("絵の内容が書かれていません"))
        for text in ("4秒", "4秒 60fps", "4秒でお願いします", "5秒で作って", "60fps", "。", "...", "24 fps", "猫が歩く 4秒", "🐈 4秒", "🐈",
                     "a cat walks", "夕暮れ", "4秒。全身の待機モーション。", "待機", "生成", "お願いします"):
            with self.subTest(text=text):
                for engine in ("wan", "wan22", "vace", "ltx"):
                    self.assertEqual(entry(text, engine), worker(text))
                for engine in ("wan22", "vace", "ltx"):
                    self.assertEqual(entry(text, engine, True), worker(text))
                # Wan 2.1 に「生成: 」を付けて送った文は、ワーカーが断る文に加えて、訳す物も絵文字も無い文を断る
                bare = not generate_ai.translation_units(text) and not generate_ai.picture_clauses(text)
                self.assertEqual(bool(entry(text, "wan", True)), bare)
                if worker(text):
                    self.assertEqual(entry(text, "wan", True), worker(text))

    def test_reading_the_text_does_not_load_ai_libraries(self):
        """判定は AI 用のスクリプトの読み方を使う。画面の側で、AI のライブラリーを読み込まない。"""
        import subprocess
        import sys
        code = ("import sys\n"
                "from moviemaker.chat_video import require_picture\n"
                "for text in ('猫が歩く 4秒', '🐈'):\n"
                "    require_picture(text, 'wan')\n"
                "try:\n"
                "    require_picture('4秒', 'ltx')\n"
                "except ValueError:\n"
                "    pass\n"
                "else:\n"
                "    raise SystemExit('4秒 を断っていません')\n"
                "heavy = ('torch', 'numpy', 'onnxruntime', 'diffusers', 'transformers', 'huggingface_hub', 'sentencepiece', 'PIL')\n"
                "print(sorted(name for name in sys.modules if name.split('.')[0] in heavy))\n")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "[]"), done.stderr[-2000:])

    def test_request_from_the_instruction_tab_is_still_listed(self):
        """チャットから送っていない依頼（「指示」タブ）は、今までどおり、依頼の文を並べる。"""
        from moviemaker.instruction import Request
        with patch("moviemaker.desktop.InstructionJob", side_effect=lambda req, _: MagicMock(request=req)), \
                patch("moviemaker.getting_started.needs_setup", return_value=False):
            for before in ([], [dict(role="user", content="編集")],
                           [dict(role="user", content=SCENE), dict(role="assistant", content="作成しました")]):
                with self.subTest(before=before):
                    self.editor.conversation.entries[:] = before
                    self.editor.start_instruction(Request(SCENE, None, 4, 60, str(self.root / "a.mp4"), engine="wan"))
                    self.editor._instruction_job = None
                    self.assertEqual(self.sent()[-1], SCENE)
                    self.assertEqual(len(self.sent()), 1 + sum(m["role"] == "user" for m in before))


if __name__ == "__main__":
    unittest.main()
