"""動画ができたあとの画面で、返事と操作が読めることを、低い画面の大きさで確かめる。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import tempfile
import unittest
from pathlib import Path

from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtWidgets import QPushButton
from moviemaker.desktop import Editor, _model_label, create_application

REPLY = "作成しました movie.mp4\n作り直すときは「再生成 <変更点>」、仕上げは「編集」です。新しく作るときは「指示」タブを使います。"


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
        self.window.conversation.post(REPLY)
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


if __name__ == "__main__":
    unittest.main()
