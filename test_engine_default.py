"""GPU の準備が済んだ人には最初から AI 動画を選び、下書きを本番と取り違えさせない。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import first_setup, getting_started, minimax_h3  # noqa: E402
from moviemaker.instruction import Instructions  # noqa: E402


class EngineDefaultTest(unittest.TestCase):
    def test_ai_video_is_selected_when_gpu_and_model_are_ready(self):
        with patch.object(getting_started, "gpu_ready", return_value=(True, "")), \
                patch.object(first_setup, "model_ready", return_value=True):
            form = Instructions()
        self.assertEqual(form.engine.currentData(), "wan14")

    def test_best_way_that_needs_no_download_is_selected(self):
        """動画モデルは、チャットと同じく、取得まで済んでいるときだけ。形の崩れやすい Wan 2.1 は、取得してあっても選ばない。"""
        for gpu, draws, models, engine in ((True, True, ("turbo", "wan", "wan14", "ja"), "wan14"), (True, True, ("turbo", "wan", "ja"), "turbo"),
                                           (False, True, ("turbo", "wan", "ja"), "turbo"), (True, True, ("ja",), "simple"),
                                           (False, True, ("turbo",), "turbo"), (False, False, ("turbo", "wan", "ja"), "simple")):
            with self.subTest(gpu=gpu, draws=draws, models=models), \
                    patch.object(getting_started, "gpu_ready", return_value=(gpu, "")), \
                    patch.object(getting_started, "can_draw", return_value=draws), \
                    patch.object(first_setup, "model_ready", side_effect=lambda name: name in models), \
                    patch.object(first_setup, "translator_ready", return_value="ja" in models):
                form = Instructions()
                self.assertEqual(form.engine.currentData(), engine)

    def test_the_best_model_comes_first_where_it_works(self):
        with patch.object(minimax_h3, "blocked", return_value=""), patch.object(getting_started, "gpu_ready", return_value=(True, "")), \
                patch.object(first_setup, "model_ready", return_value=True):
            self.assertEqual(Instructions().engine.currentData(), "h3")
            self.assertEqual(getting_started.first_engine(), "h3")
        for reason in ("GPU がありません。", "Windows 版だけ"):  # 動かない PC では、選ばせない
            with patch.object(minimax_h3, "blocked", return_value=reason), patch.object(first_setup, "model_ready", return_value=True):
                self.assertNotEqual(getting_started.first_engine(), "h3")

    def test_default_changes_when_the_gpu_is_known_not_to_work(self):
        for text, engine in (("", "turbo"), ("海辺を犬が走る", "wan14")):  # 書き始めた人の作り方は、黙って替えない
            with self.subTest(text), patch.object(getting_started, "can_draw", return_value=True), \
                    patch.object(first_setup, "model_ready", return_value=True), \
                    patch.object(first_setup, "translator_ready", return_value=True), \
                    patch.object(getting_started, "gpu_ready", return_value=(True, "")) as ready:
                form = Instructions()
                form.prompt.setPlainText(text)
                ready.return_value = (False, "使えません")
                form.drop_default_wan()
                self.assertEqual(form.engine.currentData(), engine)

    def test_draft_is_default_without_gpu_and_says_it_is_only_a_draft(self):
        with patch.object(getting_started, "gpu_ready", return_value=(False, "まだです")), \
                patch.object(getting_started, "can_draw", return_value=False):
            form = Instructions()
        self.assertEqual(form.engine.currentData(), "simple")
        self.assertIn("下書き", form.explanation.text())
        self.assertIn("AI 動画", form.explanation.text())

    def test_gpu_check_failure_does_not_break_the_form(self):
        with patch.object(getting_started, "gpu_ready", side_effect=OSError("x")):
            form = Instructions()
        self.assertEqual(form.engine.currentData(), "simple")


class WanLengthTest(unittest.TestCase):
    """AI 動画（Wan 2.2 A14B）は 5 秒分のコマしか作れない。それより長い動画は、動きを遅くして作らずに断る。"""

    def form(self, engine="wan14"):
        with patch.object(getting_started, "gpu_ready", return_value=(False, "")):
            form = Instructions()
        form.prompt.setPlainText("雪山の上にオーロラが揺れる")
        form.engine.setCurrentIndex(form.engine.findData(engine))
        return form

    def test_limit_matches_the_story_scenes(self):
        from moviemaker.instruction import WAN_SECONDS
        from moviemaker.story import scene_limit
        self.assertEqual(WAN_SECONDS, scene_limit("wan14i"))

    def test_a_length_beyond_one_scene_is_made_in_scenes(self):
        form = self.form()
        self.assertEqual(form.seconds.maximum(), 180)
        self.assertIn("AI 生成", form.estimate.text())
        self.assertIn("場面に分けて", form.seconds.toolTip())
        asked = []
        form.requested.connect(asked.append)
        form.seconds.setValue(8)
        self.assertIn("2 場面", form.estimate.text())
        self.assertTrue(form.run_button.isEnabled())
        for engine in ("turbo", "simple"):
            form.engine.setCurrentIndex(form.engine.findData(engine))
            self.assertEqual(form.seconds.value(), 8)  # 入力した長さは、生成方式を替えても残る
            self.assertTrue(form.run_button.isEnabled())

    def test_history_with_a_longer_length_is_restored_as_recorded(self):
        form = self.form("turbo")
        form.restore_ai({"engine": "wan", "prompt": "海", "seconds": 8, "fps": 24, "seed": 3})
        self.assertEqual((form.engine.currentData(), form.seconds.value()), ("turbo", 8), "使わなくなったモデルの依頼は、この PC の今の作り方に替える")
        self.assertTrue(form.run_button.isEnabled())
        form.restore_ai({"engine": "wan", "prompt": "海", "seconds": 4, "fps": 24, "seed": 3})
        self.assertEqual((form.seconds.value(), form.seconds.maximum()), (4, 180))
        self.assertTrue(form.run_button.isEnabled())


class ChatFirstMovieBase(unittest.TestCase):
    """起動の画面を開き、チャットに文を送る試験の準備。"""
    TEXT = "夕暮れの海岸に白い波が打ち寄せる 4秒"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        keep = patch.dict(os.environ)
        keep.start()
        self.addCleanup(keep.stop)
        for name in ("MOVIEMAKER_VIDEO_MODE", "MOVIEMAKER_AI_PYTHON"):
            os.environ.pop(name, None)

    def editor(self, kind="", needs_setup=False):
        from PySide6.QtCore import QSettings
        from moviemaker.desktop import Editor
        for name, value in (("ai_state", (kind, "")), ("needs_setup", needs_setup),
                            ("video_model_blocked", ""), ("wan_download", None)):
            fixed = patch.object(getting_started, name, return_value=value)
            fixed.start()
            self.addCleanup(fixed.stop)
        for name in ("model_ready", "translator_ready"):  # 取得済みのモデルの有無も、動かす PC に任せない
            fixed = patch(f"moviemaker.first_setup.{name}", return_value=True)
            fixed.start()
            self.addCleanup(fixed.stop)
        editor = Editor(QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(editor.deleteLater)
        return editor

    def choose(self, editor, engine):
        editor.video_mode.setCurrentIndex(editor.video_mode.findData(engine))

    def send(self, editor, text=TEXT):
        editor.chat.input.setPlainText(text)
        editor.chat.send()
        return editor.conversation.entries[-1]["content"]


class ChatFirstMovieTest(ChatFirstMovieBase):
    """チャットに文章だけを書いて送った、初めての人が、1 本目の動画まで進めること。"""

    def test_default_model_makes_a_movie_from_text_alone(self):
        for kind, engine, size in (("gpu", "wan14", (832, 480)), ("cpu", "turbo", (1280, 720)), ("", "turbo", (1280, 720))):
            with self.subTest(kind=kind):
                editor = self.editor(kind)
                self.assertEqual(editor.video_mode.currentData(), engine)
                with patch.object(editor, "start_instruction") as start, \
                        patch("moviemaker.desktop.QFileDialog.getOpenFileName") as picker:
                    self.send(editor)
                picker.assert_not_called()
                request = start.call_args.args[0]
                self.assertEqual((request.engine, request.seconds, request.size, request.reference),
                                 (engine, 4, size, ""))

    def test_drawing_uses_the_same_settings_as_the_instruction_tab(self):
        editor = self.editor("cpu")
        with patch.object(editor, "start_instruction") as start:
            self.send(editor, "猫が歩く")
            form = editor.instructions
            form.engine.setCurrentIndex(form.engine.findData("turbo"))
            form.prompt.setPlainText("猫が歩く")
            form.seconds.setValue(4)
            with patch("moviemaker.instruction.QFileDialog.getSaveFileName", return_value=(str(self.root / "a.mp4"), "")):
                form.choose_output()
        chat, tab = (call.args[0] for call in start.call_args_list)
        for key in ("engine", "prompt", "seconds", "fps", "size", "crf", "motion", "density", "stabilize"):  # シードは、依頼ごとに替わる
            self.assertEqual(getattr(chat, key), getattr(tab, key), key)

    def test_chosen_model_is_remembered(self):
        editor = self.editor("gpu")
        self.choose(editor, "portrait")
        editor.video_mode.activated.emit(editor.video_mode.currentIndex())
        self.assertEqual(self.editor("gpu").video_mode.currentData(), "portrait")

    def test_default_follows_the_setup_until_the_user_chooses(self):
        editor = self.editor("")
        with patch.object(getting_started, "ai_state", return_value=("gpu", "")):
            editor._setup_changed()
            self.assertEqual(editor.video_mode.currentData(), "wan14")
            self.choose(editor, "wan14i")
            editor.video_mode.activated.emit(editor.video_mode.currentIndex())
            editor._setup_changed()
            self.assertEqual(editor.video_mode.currentData(), "wan14i")

    def test_a_movie_model_without_a_picture_starts_from_a_drawn_one(self):
        """絵を描ける PC では、資料絵を選んでいなくても断らず、文章から最初の絵を描いて始める。絵を選ぶ窓は開かない。"""
        editor = self.editor("gpu")
        for engine in ("wan14i",):
            with self.subTest(engine=engine), patch.object(editor, "start_instruction") as start, \
                    patch("moviemaker.desktop.QFileDialog.getOpenFileName", return_value=("", "")) as picker:
                self.choose(editor, engine)
                self.send(editor)
                picker.assert_not_called()
                start.assert_called_once()
                self.assertEqual((start.call_args.args[0].engine, start.call_args.args[0].reference), (engine, ""))

    def test_picture_model_explains_instead_of_opening_a_file_dialog(self):
        editor = self.editor("gpu")
        for engine in ("portrait", "wan14i"):
            getting_started.ai_state.return_value = ("gpu" if engine == "portrait" else "", "")  # 絵を描けない PC では、断って理由を出す
            with self.subTest(engine=engine), patch.object(editor, "start_instruction") as start, \
                    patch("moviemaker.desktop.QFileDialog.getOpenFileName", return_value=("", "")) as picker:
                self.choose(editor, engine)
                reply = self.send(editor)
                picker.assert_not_called()
                start.assert_not_called()
                self.assertIn("＋ 資料絵を選ぶ", reply)
                self.assertIn("文章から動画 / Wan 2.2 A14B" if engine == "portrait" else "文章から動画 / AI 作画", reply)
                self.assertEqual(editor.chat.input.toPlainText(), self.TEXT)

    def test_retake_words_without_a_request_do_not_ask_for_a_picture(self):
        editor = self.editor("cpu")
        with patch.object(editor, "start_instruction") as start, \
                patch("moviemaker.desktop.QFileDialog.getOpenFileName", return_value=("", "")) as picker:
            for text in ("別案", "作り直し", "再生成"):
                self.assertIn("まだ無い", self.send(editor, text))
        picker.assert_not_called()
        start.assert_not_called()

    def test_text_comes_back_when_nothing_was_made(self):
        editor = self.editor("", needs_setup=True)
        with patch.object(getting_started, "offer_setup",
                          side_effect=lambda parent, proceed, declined, **_: declined(getting_started.SETUP_LATER)):
            reply = self.send(editor)
        self.assertEqual(editor.chat.input.toPlainText(), self.TEXT)
        self.assertIn(getting_started.SETUP_LATER, reply)
        self.assertIn("簡易アニメ・元絵", reply)
        self.assertFalse(editor.setup_button.isHidden())
        # 使えるようになったら、ボタンを片付ける
        with patch.object(getting_started, "needs_setup", return_value=False), \
                patch.object(getting_started, "ai_state", return_value=("cpu", "")):
            editor._setup_changed()
        self.assertTrue(editor.setup_button.isHidden())

    def test_text_comes_back_when_making_failed(self):
        editor = self.editor("cpu")
        with patch("moviemaker.desktop.InstructionJob") as job, patch.object(editor, "export_error"):
            self.send(editor)
            self.assertEqual(editor.chat.input.toPlainText(), "")
            job.return_value.request = editor._last_order
            editor._instruction_result = ("", "失敗しました", False)
            editor._instruction_finished()
        self.assertEqual(editor.chat.input.toPlainText(), self.TEXT)

    def test_a_sentence_being_written_is_not_overwritten(self):
        editor = self.editor("cpu")
        with patch("moviemaker.desktop.InstructionJob") as job, patch.object(editor, "export_error"):
            self.send(editor)
            editor.chat.input.setPlainText("次の文")
            job.return_value.request = editor._last_order
            editor._instruction_result = ("", "失敗しました", False)
            editor._instruction_finished()
        self.assertEqual(editor.chat.input.toPlainText(), "次の文")

    def test_example_and_picture_button_follow_the_model(self):
        editor = self.editor("gpu")
        self.assertEqual(editor.art_button.text(), "＋ 資料絵を選ぶ")
        for engine, picture in (("wan", False), ("turbo", False), ("portrait", True), ("wan22", True)):
            with self.subTest(engine=engine):
                self.choose(editor, engine)
                self.assertEqual(not editor.art_button.isHidden(), picture)
                example = editor.chat.input.placeholderText()
                self.assertEqual("資料絵を選んでから" in example, picture)
                self.assertEqual("白い波" in example, not picture)

    def test_settings_not_needed_for_the_first_movie_are_folded(self):
        editor = self.editor("gpu")
        for part in (editor.output_rate, editor.stabilize, editor.repeat_button):
            self.assertFalse(part.isVisibleTo(editor.chat))
        editor.details_action.trigger()
        for part in (editor.output_rate, editor.stabilize, editor.repeat_button):
            self.assertTrue(part.isVisibleTo(editor.chat))
        again = self.editor("gpu")  # 開いたままにした人には、次も開いて見せる
        self.assertTrue(again.output_rate.isVisibleTo(again.chat))

    def test_repeat_button_waits_for_a_request_the_model_can_use(self):
        editor = self.editor("gpu")
        self.assertFalse(editor.repeat_button.isEnabled())
        self.assertIn("依頼", editor.repeat_button.toolTip())
        with patch("moviemaker.desktop.InstructionJob") as job, patch.object(editor, "export_error"):
            self.send(editor)
            self.assertFalse(editor.repeat_button.isEnabled())  # 作成中
            job.return_value.request = editor._last_order
            editor._instruction_result = ("", "失敗しました", False)
            editor._instruction_finished()
        self.assertTrue(editor.repeat_button.isEnabled())
        with patch.object(editor, "start_instruction") as start:
            editor.repeat_button.click()
        self.assertEqual(start.call_args.args[0].prompt, "夕暮れの海岸に白い波が打ち寄せる 4秒")
        self.choose(editor, "wan22")
        self.assertFalse(editor.repeat_button.isEnabled())

    def test_instruction_tab_stays_usable_without_the_setup(self):
        editor = self.editor("", needs_setup=True)
        editor.start_prompt.click()
        form = editor.instructions
        self.assertEqual(form.engine.currentData(), "simple")
        form.engine.setCurrentIndex(form.engine.findData("turbo"))
        self.assertTrue(form.explanation.text().startswith("AI の準備が要ります（まだです）。"))
        from moviemaker.instruction import Request
        with patch.object(getting_started, "offer_setup",
                          side_effect=lambda parent, proceed, declined, **_: declined(getting_started.SETUP_LATER)):
            editor.start_tab_instruction(Request("猫", None, 1, 24, str(self.root / "b.mp4"), engine="turbo"))
        self.assertEqual(editor.edit_tabs.tabText(editor.edit_tabs.currentIndex()), "指示")
        with patch.object(getting_started, "needs_setup", return_value=False):
            editor._setup_changed()
        self.assertFalse(form.explanation.text().startswith("AI の準備が要ります"))

    def test_start_screen_offers_the_short_film_first_among_the_smaller_entries(self):
        editor = self.editor("gpu")
        layout = editor.start_actions.layout()
        order = [layout.itemAt(i).widget() for i in range(layout.count())]
        # 大きなボタンは「動画を作る」だけ。ほかの入口は、その下の 1 つの並びにあり、短編が先頭に来る
        self.assertLess(order.index(editor.start_chat), order.index(editor.start_story.parentWidget()))
        self.assertIs(editor.start_story.parentWidget().layout().itemAt(0).widget(), editor.start_story)
        self.assertIn("短編をつくる", editor.start_story.text())
        with patch.object(editor, "open_story") as story:
            editor.start_story.click()
        story.assert_called_once()
        self.assertEqual(editor.start_guide.text(), editor.guide_action.text())

    def test_start_buttons_are_not_cut_in_a_low_window(self):
        editor = self.editor("gpu")
        editor.show()
        for size in ((700, 470), (1280, 800), (1366, 768)):
            editor.resize(*size)
            for _ in range(30):
                APP.processEvents()
            for button in (editor.start_chat, editor.start_story, editor.start_studio, editor.start_prompt,
                           editor.start_frames, editor.start_guide):
                with self.subTest(size=size, button=button.text()):
                    if size[0] > 700:
                        self.assertTrue(button.isVisible())
                    if button.isVisible():
                        self.assertGreaterEqual(button.height(), button.sizeHint().height())
                        self.assertTrue(editor.preview.rect().contains(editor.start_actions.geometry()))
        editor.dirty = False
        editor.close()

    def test_failure_window_names_the_failure_and_opens_the_place_to_fix_it(self):
        from PySide6.QtWidgets import QMessageBox
        from moviemaker.desktop import CreationError
        editor = self.editor("gpu")
        for text, button, target in (
                ("日本語の翻訳モデルが見つかりません。モデル一覧で翻訳モデルを取得するか、英語で指示してください。",
                 "モデル一覧を開く", "show_model_catalog"),
                ("AI の準備がまだです。ヘルプメニューの「はじめに・使い方…」を開いてください。",
                 "はじめに・使い方を開く", "show_guide")):
            with self.subTest(button=button), patch.object(editor, target) as opened:
                editor.export_error(CreationError(text))
                box = editor._failure_box
                self.assertIn("動画を作成できませんでした", box.windowTitle())
                self.assertEqual(box.text(), text)
                next(b for b in box.buttons() if b.text() == button).click()
                APP.processEvents()
                opened.assert_called_once()
        with patch.object(QMessageBox, "warning") as warning:
            editor.export_error(CreationError("失敗しました"))
            editor.export_error("書けません")
        self.assertEqual([call.args[1] for call in warning.call_args_list], ["動画を作成できませんでした", "書き出しできません"])

    def test_draft_and_drawing_play_when_they_are_ready(self):
        from types import SimpleNamespace
        from moviemaker.instruction import Request
        editor = self.editor("cpu")
        for engine in ("simple", "turbo"):
            with self.subTest(engine=engine), patch.object(editor, "_show_playback") as play:
                play.side_effect = lambda *_a, **_k: setattr(editor, "_preview_dialog", MagicMock())
                request = Request("猫", None, 1, 24, str(self.root / "c.mp4"), engine=engine)
                editor._instruction_job = SimpleNamespace(request=request, deleteLater=lambda: None)
                editor._idle_warning = ""
                editor._from_chat = True
                editor._instruction_result = (request.destination, "", False)
                editor._instruction_finished()
                play.assert_called_once_with(request.destination, temporary=False)
                editor._preview_dialog = None

    def test_reply_says_where_to_watch_a_movie_that_does_not_play_by_itself(self):
        from moviemaker.instruction import Request
        editor = self.editor("cpu")
        request = Request("猫", None, 1, 24, str(self.root / "c.mp4"), engine="turbo")
        for from_chat in (True, False):
            editor._from_chat = from_chat
            self.assertEqual(editor._plays_when_made(request), from_chat)
            self.assertEqual("「作成履歴」の「再生」で見られます" in editor._next_step(request), not from_chat)


class ChangeOrNewMovieTest(unittest.TestCase):
    """生成モデルを自分で選んでいない人が、手元の動画への直しを送ったら、新しい動画を作り始めないこと。"""
    CHANGES = (
        "もっと左を見て", "風を強く", "風をもう少し弱く", "正面を向いて", "笑顔で", "微笑んで 4秒", "まばたきを増やして", "うなずいて",
        "左を見る", "視線は右", "動きを控えめに", "ここをゆっくりにして", "最初の1秒を消して", "いい感じにして", "空を赤くして",
        "背景を海に", "背景は青", "犬を消して", "犬を消してほしい", "文字を入れたい", "もう少し長く", "もう一度", "やり直して",
        "動きが速すぎる", "画面が見づらい", "顔が見えるようにして", "さっきのほうがよかった", "この動画を短くして",
        "髪の色を変えてください", "最後をきれいに終わらせて", "音楽は入れられる？", "どうやって直すの", "ありがとう", "いいね",
        "待機モーション", "再生成", "別案 空を赤くして", "色を濃いめ", "雰囲気をやわらかくしてほしい", "make it slower",
        "ゆっくり", "もっと大きく動かして", "手の動きを直す", "動き80%", "瞬きだけ", "全体的に暗い", "最初から", "ぼやけてる", "前よりいい", "保存したい", "3番目の場面を入れ替えて",
    )
    NEW = (
        "ゆっくり歩く猫", "猫が歩く 4秒", "夕暮れの海岸に白い波が打ち寄せる 4秒", "草原を走る犬", "女の子が左を見て微笑む",
        "左を見る女の子", "風に揺れる草原", "雪が降る夜の街", "雪が降って、町が白くなる", "赤い車が海沿いを走っていく",
        "猫の動画を作って", "海の動画がほしい", "夕焼けの空を描いてください", "生成: 左を見て微笑む", "新しい動画 桜が散る",
        "宇宙を飛ぶロケット 3秒", "笑顔の女の子が手を振る", "少し微笑む少女", "森の中を鹿が歩いている。", "a cat walking on the beach",
        "動画を作って 花火", "最後に花が咲く庭", "髪をなびかせる女性", "ペンギンが滑って転ぶ 5秒", "静かな湖に月が映る",
        "強く輝く星", "まばたきする猫", "女の子が笑って", "背景は夜の街で、猫が歩く", "湯気の立つコーヒー", "この街に朝が来る", "猫の動画を作りたい",
    )

    def test_reads_a_change_apart_from_a_new_movie(self):
        from moviemaker.chat_commands import asks_change
        for texts, expected in ((self.CHANGES, True), (self.NEW, False)):
            for text in texts:
                with self.subTest(text=text):
                    self.assertEqual(asks_change(text), expected)

    def test_a_long_text_is_read_in_time(self):
        import time
        from moviemaker.chat_commands import asks_change
        for part in ("猫が", "て", "もう", "1", "、", "の動画", "お願い", " "):
            start = time.monotonic()
            asks_change(part * 20000)
            self.assertLess(time.monotonic() - start, 2, part)


class ChatWithMovieTest(ChatFirstMovieBase):
    """手元に動画がある人の、チャットの行き先。"""

    def with_movie(self, editor, idle=False):
        movie = self.root / "made.mp4"
        movie.write_bytes(b"")
        editor.last_video = str(movie)
        if idle:
            movie.with_suffix(".motion.json").write_text("{}")
            editor.last_illustration = str(self.root / "art.png")
        return str(movie)

    def test_a_guess_that_starts_a_new_movie_tells_how_to_edit(self):
        """直しか新しい動画かをアプリが推測したときは、編集の言葉が無い文でも、前の動画の直し方を返事に書く。"""
        editor = self.editor("cpu")
        editor.last_video = str(self.root / "前.mp4")
        with patch.object(editor, "start_instruction") as start:
            self.assertIn("「編集」と送って", self.send(editor, "犬の足が5本ある"))
            start.assert_called_once()
            self.assertNotIn("「編集」と送って", self.send(editor, "生成: 犬が走る"))
        editor.last_video = ""
        with patch.object(editor, "start_instruction"):
            self.assertNotIn("「編集」と送って", self.send(editor, "犬が走る"))

    def test_a_name_of_an_edit_alone_is_a_change(self):
        """題材の無い、直しの名前だけの文で、長く掛かる作成を始めない。題材のある文は作成に回す。"""
        from moviemaker.chat_commands import asks_change
        for text in ("スロー", "テロップ「おはよう」", "早送り", "逆再生", "回転", "ズーム", "保存", "MP4で保存する", "暗い", "画質が悪い",
                     "顔が崩れてる", "音声を差し替える", "首をかしげる", "ヘルプ", "undo", "slower", "mute", "左", "正面", "笑顔",
                     "左右反転", "お願いします", "字幕", "60fps", "気に入りました", "完璧です", "ピントが合ってない", "最後が急に終わる", "足が溶けてる",
                     "髪が不自然", "gifで保存", "too fast", "speed it up", "crop it", "I don't like it"):
            with self.subTest(text=text):
                self.assertTrue(asks_change(text))
        for text in ("花火", "猫", "暗い森", "明るい部屋", "笑顔の少女", "回転する地球", "逆再生する滝", "顔が崩れるゾンビ", "首を振る扇風機",
                     "白黒の猫", "スローな波", "左右に揺れるブランコ", "音楽を奏でる少女", "最高の夕日", "まぶしい太陽", "氷が溶けている", "電車が駅で止まる",
                     "a slow river", "a flying fast car"):
            with self.subTest(text=text):
                self.assertFalse(asks_change(text))

    def test_a_change_goes_to_the_editing_window(self):
        for kind in ("cpu", "gpu"):
            editor = self.editor(kind)
            movie = self.with_movie(editor)
            for text in ("ここをゆっくりにして", "最初の1秒を消して", "いい感じにして", "もっと左を見て"):
                with self.subTest(kind=kind, text=text), patch.object(editor, "start_instruction") as start, \
                        patch.object(editor, "open_studio") as studio:
                    self.send(editor, text)
                    start.assert_not_called()
                    self.assertEqual((studio.call_args.kwargs["paths"], studio.call_args.kwargs["command"]), ([movie], text))

    def test_a_change_to_an_idle_movie_makes_another_take(self):
        editor = self.editor("cpu")
        self.with_movie(editor, idle=True)
        for text in ("もっと左を見て", "風を強く"):
            with self.subTest(text=text), patch.object(editor, "start_instruction") as start, \
                    patch("moviemaker.story_view.StoryView") as view, \
                    patch("moviemaker.chat.story_command", return_value="別案") as command:
                view.return_value.last_idle = None
                self.send(editor, text)
                APP.processEvents()
                start.assert_not_called()
                self.assertEqual(command.call_args.args[1], text)

    def test_a_new_movie_is_still_made_from_the_text(self):
        editor = self.editor("cpu")
        self.with_movie(editor, idle=True)
        for text in ("ゆっくり歩く猫", "生成: 左を見て微笑む", "草原を走る犬 4秒"):
            with self.subTest(text=text), patch.object(editor, "start_instruction") as start, \
                    patch.object(editor, "open_studio") as studio:
                self.send(editor, text)
                studio.assert_not_called()
                self.assertEqual(start.call_args.args[0].engine, "turbo")

    def test_a_chosen_model_is_used_as_chosen(self):
        editor = self.editor("gpu")
        editor.video_mode.activated.emit(editor.video_mode.currentIndex())
        self.with_movie(editor)
        with patch.object(editor, "start_instruction") as start, patch.object(editor, "open_studio") as studio:
            self.send(editor, "もっと左を見て")
        studio.assert_not_called()
        self.assertEqual(start.call_args.args[0].engine, "wan14")

    def test_a_picture_from_an_opened_project_is_used_for_the_change(self):
        from moviemaker.chat_video import sample
        editor = self.editor("cpu")
        self.with_movie(editor)
        editor.artwork = editor.last_illustration = str(sample())
        with patch.object(editor, "start_instruction") as start:
            self.send(editor, "もっと左を見て")
        self.assertEqual((start.call_args.args[0].engine, start.call_args.args[0].reference), ("portrait", editor.artwork))

    def test_repeat_button_works_after_opening_a_project_and_stops_after_new(self):
        from moviemaker.chat_video import sample
        from moviemaker.desktop import Project, _request_record
        from moviemaker.instruction import Request
        movie = self.root / "a.mp4"
        movie.write_bytes(b"")
        for engine in ("wan22", "wan", "turbo"):
            with self.subTest(engine=engine):
                editor = self.editor("gpu")
                self.choose(editor, engine)
                request = Request("手を振る", None, 4, 24, str(movie), engine=engine,
                                  reference=str(sample()) if engine == "wan22" else "")
                with patch("moviemaker.desktop.first_frame_png", return_value=b"png"):
                    editor.set_project(Project([], last_video=str(movie), last_request=_request_record(request)))
                self.assertTrue(editor.repeat_button.isEnabled())
                editor.set_project(Project([]))
                self.assertFalse(editor.repeat_button.isEnabled())

    def test_failure_window_with_a_button_closes_with_escape(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from moviemaker.desktop import CreationError
        editor = self.editor("gpu")
        with patch.object(editor, "show_model_catalog") as opened:
            for close in (lambda box: QTest.keyClick(box, Qt.Key.Key_Escape), lambda box: box.close()):
                editor.export_error(CreationError("モデル一覧で翻訳モデルを取得してください。"))
                box = editor._failure_box
                close(box)
                APP.processEvents()
                self.assertFalse(box.isVisible())
        opened.assert_not_called()

    def retake(self, editor, engine="wan"):
        from moviemaker.instruction import Request
        editor.last_request = editor._last_order = Request("海", None, 4, 24, str(self.root / "a.mp4"), engine=engine)

    def test_retake_text_comes_back_when_the_setup_is_put_off(self):
        text = "再生成 空を赤くする"
        editor = self.editor("", needs_setup=True)
        self.retake(editor)
        with patch.object(getting_started, "offer_setup",
                          side_effect=lambda parent, proceed, declined, **_: declined(getting_started.SETUP_LATER)), \
                patch("moviemaker.desktop.QFileDialog.getSaveFileName", return_value=(str(self.root / "b.mp4"), "")):
            reply = self.send(editor, text)
        self.assertEqual(editor.chat.input.toPlainText(), text)
        self.assertIn("準備なしで試すなら", reply)

    def test_retake_text_comes_back_when_making_failed_or_was_refused(self):
        editor = self.editor("cpu")
        self.retake(editor, "turbo")
        with patch("moviemaker.desktop.InstructionJob") as job, patch.object(editor, "export_error"), \
                patch("moviemaker.desktop.QFileDialog.getSaveFileName", return_value=(str(self.root / "b.mp4"), "")):
            self.send(editor, "別案 空を赤くする")
            self.assertEqual(editor.conversation.entries[-2]["content"], "海。空を赤くする")
            job.return_value.request = editor._last_order
            editor._instruction_result = ("", "失敗しました", False)
            editor._instruction_finished()
        self.assertEqual(editor.chat.input.toPlainText(), "別案 空を赤くする")
        self.retake(editor, "simple")
        self.assertIn("作成していません", self.send(editor, "再生成 もっと楽しく"))
        self.assertEqual(editor.chat.input.toPlainText(), "再生成 もっと楽しく")

    def test_button_does_not_bring_back_an_old_sentence(self):
        editor = self.editor("cpu")
        self.retake(editor, "turbo")
        editor._sent_text = "前に送った文"
        with patch("moviemaker.desktop.InstructionJob") as job, patch.object(editor, "export_error"):
            editor.repeat_video()
            self.assertTrue(editor._plays_when_made(editor._last_order))
            job.return_value.request = editor._last_order
            editor._instruction_result = ("", "失敗しました", False)
            editor._instruction_finished()
        self.assertEqual(editor.chat.input.toPlainText(), "")

    def test_picture_button_and_reply_are_seen_in_the_smallest_window(self):
        editor = self.editor("gpu")
        editor.resize(700, 470)
        editor.show()
        self.choose(editor, "wan22")
        editor._show_editor_tab(2)
        with patch.object(editor, "start_instruction"):
            self.send(editor)
        for _ in range(60):
            APP.processEvents()
        view = editor.chat_tools.viewport()
        top = editor.art_button.mapTo(view, editor.art_button.rect().topLeft()).y()
        self.assertGreaterEqual(top, 0)
        self.assertLessEqual(top + editor.art_button.height(), view.height())
        log = editor.chat.log
        self.assertGreaterEqual(log.viewport().height(), log.fontMetrics().lineSpacing() * 4)
        # 大きい窓に戻せば、見出しも戻る
        editor.resize(1366, 768)
        for _ in range(60):
            APP.processEvents()
        self.assertTrue(editor.chat.title.isVisible() and editor.model_heading.isVisible())
        editor.dirty = False
        editor.close()


class PlaybackNoteTest(unittest.TestCase):
    """再生の画面は、作成履歴に無い動画を「作成履歴に保存した動画」と言わない。"""

    def test_note_follows_the_kind_of_movie(self):
        from PySide6.QtMultimedia import QMediaPlayer
        from moviemaker.playback import Playback
        for options, said in (({"temporary": False}, False), ({"temporary": False, "in_history": True}, True),
                              ({}, False)):
            with self.subTest(options=options):
                view = Playback("none.mp4", None, **options)
                view._status(QMediaPlayer.MediaStatus.LoadedMedia)
                self.assertEqual("作成履歴に保存した動画" in view.notice.text(), said)
                self.assertTrue(view.notice.text())
                view.reject()

    def test_catalog_uses_the_names_on_the_screen(self):
        from moviemaker import model_catalog
        text = Path(model_catalog.__file__).read_text(encoding="utf-8")
        self.assertNotIn("指示から作成", text)

if __name__ == "__main__":
    unittest.main()
