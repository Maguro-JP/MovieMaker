"""動画ができたあとの画面で、返事と操作が読めることを、低い画面の大きさで確かめる。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtWidgets import QPushButton
from moviemaker.desktop import Editor, _model_label, create_application
from moviemaker.instruction import Request


def reply(window, engine="turbo"):
    """動画ができたときに、アプリが実際に出す返事。"""
    request = Request("夕焼けの砂浜を犬が走る", None, 4, 24, "movie.mp4", engine=engine)
    return "作成しました  movie.mp4\n" + window._next_step(request)


class ResultLayoutTests(unittest.TestCase):
    def setUp(self):
        self.app = create_application()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.window = Editor(QSettings(str(Path(temp.name) / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(self.window.deleteLater)
        self.window.resize(1028, 749)  # 1024×768 の画面に収まる大きさ
        self.window.show()
        self.settle()
        self.window._show_editor_tab(2)
        self.window.conversation.post("夕焼けの砂浜を犬が走る", "user")
        self.window.conversation.post(reply(self.window))
        self.window._history_records = [{"path": "movie.mp4", "prompt": "夕焼けの砂浜を犬が走る", "engine": "turbo"}]
        self.window._refresh_history()
        self.window._show_history(True)
        self.settle()

    def settle(self):
        for _ in range(30):
            self.app.processEvents()

    def test_the_last_reply_stays_readable_when_the_history_opens(self):
        log = self.window.chat.log
        self.assertGreaterEqual(log.viewport().height(), 3 * log.fontMetrics().lineSpacing())
        self.assertEqual(log.verticalScrollBar().value(), log.verticalScrollBar().maximum())

    def test_send_and_history_buttons_are_fully_visible(self):
        chat, history = self.window.chat, self.window.history_panel
        for owner in (chat, history):
            for button in owner.findChildren(QPushButton):
                if button.isVisible() and (owner is history or button.text() in ("履歴消去", "相談", "送信")):
                    with self.subTest(button.text()):
                        bottom = button.mapTo(owner, QPoint(0, button.height())).y()
                        self.assertLessEqual(bottom, owner.height())
                        self.assertEqual(button.visibleRegion().boundingRect().height(), button.height())

    def test_no_setting_is_cut_in_the_middle(self):
        """設定の欄を、部品の途中で切らない。余った高さは、返事の欄に回す。"""
        window = self.window
        window.picture_choice.show()
        for made in (True, False):
            window.scene_button.setVisible(made)
            window._show_history(made)
            for height in range(620, 1081, 20):
                window.resize(1280, height)
                self.settle()
                window.chat_tools.verticalScrollBar().setValue(0)
                self.app.processEvents()
                for name in ("video_mode", "picture_choice", "art_button", "model_note", "sample_button", "details_button"):
                    part = getattr(window, name)
                    with self.subTest(name, height=height, made=made):
                        self.assertIn(part.visibleRegion().boundingRect().height(), (0, part.height()))

    def test_a_reader_who_scrolled_up_is_not_moved(self):
        chat = self.window.chat
        for number in range(20):
            chat.session.post(f"返事 {number}")
        self.settle()
        bar = chat.log.verticalScrollBar()
        bar.triggerAction(bar.SliderAction.SliderToMinimum)
        self.window._show_history(False)
        self.settle()
        self.window._show_history(True)
        self.settle()
        self.assertEqual(bar.value(), 0)

    def test_a_history_the_user_made_taller_keeps_its_height_when_a_movie_is_made(self):
        window = self.window
        window.resize(1600, 1000)
        self.settle()
        window.resizeDocks([window.editor_dock, window.history_dock], [300, 500], Qt.Orientation.Vertical)
        self.settle()
        before = window.history_dock.height()
        window._show_history(True)
        self.settle()
        self.assertEqual(window.history_dock.height(), before)

    def test_a_chat_moved_to_the_bottom_does_not_squeeze_the_preview(self):
        window = self.window
        window._show_history(False)
        window.resize(1600, 1000)
        window._move_panel(window.editor_dock, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.settle()
        before = window.editor_dock.height()
        window._show_history(True)
        self.settle()
        self.assertLessEqual(window.editor_dock.height(), before + 60)

    def test_the_history_names_the_way_it_was_made_in_screen_words(self):
        self.assertIn("AI 作画", self.window.history_list.item(0).text())
        self.assertEqual(_model_label("simple", "", ""), "簡易アニメ")
        self.assertEqual(_model_label("wan", "/models/My.wan-v1", ""), "My.wan-v1")

    def test_an_idle_movie_replaces_the_picture_of_the_movie_before(self):
        """待機の動画は途中の絵を持たないので、前に作った動画の絵が、真ん中に残っていた。"""
        import subprocess
        from types import SimpleNamespace
        from PySide6.QtGui import QColor, QPixmap
        from moviemaker.instruction import InstructionJob, Request
        from moviemaker.pipeline import find_ffmpeg

        def render(_reference, destination, _check, _stage, publish=None):
            subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=blue:size=64x96:rate=24",
                            "-frames:v", "4", "-pix_fmt", "yuv420p", destination], check=True, timeout=60)

        before = QPixmap(64, 36)
        before.fill(QColor("red"))
        self.window._created_preview = before
        with tempfile.TemporaryDirectory() as root:
            request = Request("左を見る", None, 4, 24, str(Path(root) / "idle.mp4"), engine="portrait",
                              reference="fox.png", plan=SimpleNamespace(render=render))
            job = InstructionJob(request, self.window)
            job.poster.connect(self.window._instruction_poster)
            job.run()
        picture = self.window._created_preview.toImage()
        self.assertEqual((picture.width(), picture.height()), (64, 96))
        self.assertGreater(picture.pixelColor(30, 40).blue(), 200)


class LowWindowTests(unittest.TestCase):
    """低い窓でも、作成履歴がチャットの入力欄と「送信」を隠さないこと。"""

    def setUp(self):
        self.app = create_application()
        self.enterContext(patch("moviemaker.getting_started.needs_setup", return_value=False))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ini = str(Path(temp.name) / "app.ini")

    def settle(self):
        for _ in range(30):
            self.app.processEvents()

    def window(self, size):
        window = Editor(QSettings(self.ini, QSettings.Format.IniFormat))
        self.addCleanup(window.deleteLater)
        window._history_records = [{"path": "movie.mp4", "prompt": "夕焼けの砂浜を犬が走る", "engine": "turbo"}]
        window._refresh_history()
        window.resize(*size)
        window.show()
        self.settle()
        window._show_editor_tab(2)
        self.settle()
        return window

    def assertChatUsable(self, window):
        chat, dock = window.chat, window.editor_dock
        self.assertFalse(dock.visibleRegion().isEmpty())
        if not window.history_dock.isHidden():
            self.assertFalse(dock.geometry().intersects(window.history_dock.geometry()))
        self.assertLessEqual(dock.geometry().bottom(), window.statusBar().y())
        for part in (chat.input, *(b for b in chat.findChildren(QPushButton) if b.text() in ("履歴消去", "相談", "送信"))):
            self.assertLessEqual(part.mapTo(window, QPoint(0, part.height())).y(), dock.geometry().bottom() + 1)
            self.assertEqual(part.visibleRegion().boundingRect().size(), part.size())

    def test_chat_stays_usable_at_every_height(self):
        for size in ((1280, 800), (1024, 700), (1000, 660), (911, 600), (911, 472), (700, 470)):
            with self.subTest(size=size):
                window = self.window(size)
                window._show_history(True)
                self.settle()
                self.assertChatUsable(window)
                for button in (window.chat_stop, window.setup_button):  # 作成中と、準備を断ったあと
                    button.show()
                    window._fit_chat_tools()
                    self.settle()
                    self.assertChatUsable(window)
                    button.hide()
                    window._fit_chat_tools()
                window.close()
                Path(self.ini).unlink(missing_ok=True)

    def test_the_history_is_in_sight_after_every_movie(self):
        """1 本目のあとに見えていた作成履歴が、2 本目からタブの裏に回ると、できた動画が見つからない。"""
        for size in ((1280, 800), (1366, 728), (1280, 720), (1024, 700), (1280, 680), (1024, 680)):
            with self.subTest(size=size), patch("moviemaker.desktop.InstructionJob"), \
                    patch.object(Editor, "_show_playback"):
                window = self.window(size)
                for number in range(3):
                    request = Request("雪の森", None, 4, 24, f"movie{number}.mp4", engine="simple")
                    window.start_instruction(request, from_chat=True)
                    self.settle()
                    self.assertChatUsable(window)
                    # 履歴を見せるために、作成の進みを見えなくしない
                    self.assertIn(window.work_stage.text(), window.statusBar().currentMessage())
                    if size[1] >= 700:  # これより低いと、入るかどうかが PC の文字の高さで変わる
                        self.assertFalse(window.work_stage.visibleRegion().isEmpty(), number)
                    if number:  # 1 本目の前は、作成履歴をまだ出していない
                        self.assertFalse(window.history_list.visibleRegion().isEmpty(), number)
                    window._instruction_job.request = request
                    window._instruction_result = (request.destination, "", False)
                    window._preview_dialog = object()  # 再生の窓は、別の試験で確かめる
                    window._instruction_finished()
                    window._preview_dialog = None
                    self.settle()
                    self.assertChatUsable(window)
                    self.assertFalse(window.history_list.visibleRegion().isEmpty(), number)
                    self.assertFalse(window.history_button.visibleRegion().isEmpty(), number)
                    log = window.chat.log
                    self.assertGreaterEqual(log.viewport().height(), 2 * log.fontMetrics().lineSpacing())
                window.dirty = False
                window.close()
                Path(self.ini).unlink(missing_ok=True)

    def test_the_way_to_see_the_movie_is_read_after_the_instructions_tab(self):
        """「指示」タブから作ると再生の窓が出ないので、見る方法の行が、返事の欄の外に出ない。"""
        for size in ((1366, 698), (1280, 800), (1024, 700)):
            for mode in ("turbo", "portrait"):
                with self.subTest(size=size, mode=mode), patch("moviemaker.desktop.InstructionJob"), \
                        patch.object(Editor, "_show_playback") as play:
                    window = self.window(size)
                    window.video_mode.setCurrentIndex(window.video_mode.findData(mode))
                    window.conversation.post("前の返事\n" * 12)
                    request = Request("雪の森", None, 4, 24, "movie.mp4", engine="turbo")
                    window.start_instruction(request, from_chat=False, download_ok=True)
                    self.settle()
                    window._instruction_job.request = request
                    window._instruction_result = (request.destination, "", False)
                    window._instruction_finished()
                    self.settle()
                    play.assert_not_called()
                    log = window.chat.log
                    block = log.document().lastBlock()
                    top = log.document().documentLayout().blockBoundingRect(block).top() - log.verticalScrollBar().value()
                    begin = block.text().index("「作成履歴」の「再生」で見られます。")
                    layout = block.layout()
                    first = layout.lineForTextPosition(begin)
                    last = layout.lineForTextPosition(begin + len("「作成履歴」の「再生」で見られます。") - 1)
                    self.assertGreaterEqual(top + first.y(), 0)
                    self.assertLessEqual(top + last.y() + last.height(), log.viewport().height() + 1)
                    window.dirty = False
                    window.close()
                    Path(self.ini).unlink(missing_ok=True)

    def test_the_text_only_button_keeps_the_chat_usable(self):
        for size in ((1280, 800), (1024, 700), (911, 472), (700, 470)):
            for history in (False, True):
                with self.subTest(size=size, history=history):
                    window = self.window(size)
                    window._show_history(history)
                    window._settings.setValue("video/nativeSelected", "wan14i")
                    window._pick_default_model()
                    window._offer_text_only(True)
                    self.settle()
                    self.assertChatUsable(window)
                    for button in (window.text_button, window.art_button):
                        self.assertEqual(button.visibleRegion().boundingRect().size(), button.size())
                    window._offer_text_only(False)
                    self.assertTrue(window.attach_button.isVisible())
                    window.close()
                    Path(self.ini).unlink(missing_ok=True)

    def test_chat_stays_usable_while_a_movie_is_made(self):
        for size in ((1280, 800), (1160, 760), (1024, 700), (911, 600), (911, 472), (700, 470)):
            for history in (False, True):
                with self.subTest(size=size, history=history), patch("moviemaker.desktop.InstructionJob"):
                    window = self.window(size)
                    window._show_history(history)
                    self.settle()
                    window.start_instruction(Request("雪の森", None, 4, 24, "movie.mp4", engine="simple"), from_chat=True)
                    self.settle()
                    self.assertChatUsable(window)
                    self.assertTrue(window.chat_stop.isVisible())
                    self.assertIn("始めています", window.statusBar().currentMessage())
                    if size == (1280, 800):
                        self.assertTrue(window.work_progress.isVisible())
                    window._instruction_job = None
                    window.dirty = False
                    window.close()
                    Path(self.ini).unlink(missing_ok=True)

    def test_the_history_can_be_opened_from_its_tab_and_comes_back_beside_the_chat(self):
        window = self.window((911, 472))
        window._show_history(True)
        self.settle()
        self.assertIn(window.history_dock, window.tabifiedDockWidgets(window.editor_dock))
        window.history_action.trigger()
        self.settle()
        self.assertFalse(window.history_dock.visibleRegion().isEmpty())
        window.resize(1280, 800)
        self.settle()
        self.assertEqual(window.tabifiedDockWidgets(window.editor_dock), [])
        self.assertGreater(window.history_dock.y(), window.editor_dock.y())
        self.assertChatUsable(window)

    def test_the_history_opened_from_the_menu_does_not_cover_the_chat(self):
        window = self.window((911, 472))
        window.history_dock.hide()
        self.settle()
        window.history_action.trigger()
        self.settle()
        self.assertIn(window.history_dock, window.tabifiedDockWidgets(window.editor_dock))
        self.assertFalse(window.history_dock.visibleRegion().isEmpty())  # 頼んだ欄が、前に出ている
        window.editor_dock.raise_()
        self.settle()
        self.assertChatUsable(window)

    def test_the_arrangement_comes_back_in_a_taller_window_after_a_restart(self):
        window = self.window((911, 472))
        window._show_history(True)
        self.settle()
        window.close()
        again = self.window((911, 472))
        self.assertChatUsable(again)
        again.resize(1280, 800)
        self.settle()
        self.assertEqual(again.tabifiedDockWidgets(again.editor_dock), [])
        self.assertChatUsable(again)

    def test_tabs_the_user_made_are_left_alone(self):
        window = self.window((911, 472))
        window._show_history(True)
        window.resize(1280, 800)
        self.settle()
        window.tabifyDockWidget(window.editor_dock, window.history_dock)
        window.resize(1300, 820)
        self.settle()
        self.assertIn(window.history_dock, window.tabifiedDockWidgets(window.editor_dock))


if __name__ == "__main__":
    unittest.main()
