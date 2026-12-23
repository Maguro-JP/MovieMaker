"""キーボードと右クリックの操作（Tab での移動、メニューの言葉、動画編集のボタンのあとの入力の位置）の確認。"""
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from moviemaker.chat import Chat, Conversation
    from moviemaker.desktop import create_application
    from moviemaker.story_view import StoryView
    from moviemaker.studio import Studio
    from PySide6.QtCore import QPoint, QSettings, Qt, QTimer
    from PySide6.QtGui import QContextMenuEvent, QInputMethodEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QDialog, QLabel, QPlainTextEdit, QScrollBar, QTextBrowser
except ModuleNotFoundError as exc:
    if exc.name not in ("PySide6", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets"):
        raise
    Studio = None

from moviemaker.pngcodec import write_png

if Studio is not None:
    KEY, LEFT = Qt.Key, Qt.MouseButton.LeftButton
    CTRL, SHIFT = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier


@unittest.skipIf(Studio is None, "Desktop UI requires PySide6")
class KeyboardCase(unittest.TestCase):
    app = None

    @classmethod
    def setUpClass(cls):
        KeyboardCase.app = KeyboardCase.app or create_application()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.settings = QSettings(str(self.root / "keyboard.ini"), QSettings.Format.IniFormat)
        # 同じ区間どうしは、入れ替えても編集の変化にならない。区間ごとに別の絵にする。
        self.pictures = [str(self.root / f"絵{i}.png") for i in range(4)]
        for i, path in enumerate(self.pictures):
            write_png(path, 64, 36, bytes((240, 40 * i, 16)) * (64 * 36))

    def _show(self, window):
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.hide)
        window.show()
        window.activateWindow()
        self.app.processEvents()
        return window

    def _studio(self, count=3):
        studio = self._show(Studio(self.settings, None))
        studio.add_paths(self.pictures[:count])
        studio.timeline.setCurrentCell(0, min(1, count - 1))
        studio.slider.setValue(1000)
        return studio

    def _story(self):
        return self._show(StoryView(None))

    def _chat(self):
        self.sent = []
        chat = Chat(Conversation(self.settings), lambda text: self.sent.append(text) or "", lambda: "")
        return self._show(chat)

    def _assert_tab_leaves(self, field):
        """Tab で次へ、Shift+Tab で戻る。どちらも、欄の文を変えない。"""
        window = field.window()
        field.setPlainText("海辺")
        field.setFocus()
        QTest.keyClick(field, KEY.Key_Tab)
        self.assertEqual(field.toPlainText(), "海辺")
        following = window.focusWidget()
        self.assertIsNot(following, field)
        QTest.keyClick(following, KEY.Key_Tab, SHIFT)
        self.assertIs(window.focusWidget(), field)
        return following


class TabKeyTest(KeyboardCase):
    def test_tab_leaves_the_chat_input(self):
        chat = self._chat()
        self._assert_tab_leaves(chat.input)

    def test_tab_reaches_sending_before_erasing(self):
        """「履歴消去」は戻せないので、入力欄から続けて押したキーで先に届かないようにする。"""
        chat = self._chat()
        chat.input.setFocus()
        names = []
        for _ in range(3):
            QTest.keyClick(chat.focusWidget(), KEY.Key_Tab)
            names.append(chat.focusWidget().text())
        self.assertEqual(names, ["相談", "送信", "履歴消去"])

    def test_the_send_button_can_be_reached_and_pressed_without_the_mouse(self):
        chat = self._chat()
        chat.input.setPlainText("海辺")
        chat.input.setFocus()
        for _ in range(10):
            QTest.keyClick(chat.focusWidget(), KEY.Key_Tab)
            if chat.focusWidget().objectName() == "export":
                break
        QTest.keyClick(chat.focusWidget(), KEY.Key_Space)
        self.assertEqual(self.sent, ["海辺"])

    def test_enter_and_ctrl_enter_keep_their_meaning_in_the_chat_input(self):
        chat = self._chat()
        chat.input.setFocus()
        QTest.keyClicks(chat.input, "a")
        QTest.keyClick(chat.input, KEY.Key_Return)
        QTest.keyClicks(chat.input, "b")
        self.assertEqual((chat.input.toPlainText(), self.sent), ("a\nb", []))
        QTest.keyClick(chat.input, KEY.Key_Return, CTRL)
        self.assertEqual((chat.input.toPlainText(), self.sent), ("", ["a\nb"]))

    def test_text_being_converted_stays_until_it_is_decided(self):
        chat = self._chat()
        chat.input.setFocus()
        self.app.sendEvent(chat.input, QInputMethodEvent("うみべ", []))
        self.assertEqual((chat.input.toPlainText(), self.sent), ("", []))
        self.assertIs(chat.focusWidget(), chat.input)
        decided = QInputMethodEvent()
        decided.setCommitString("海辺")
        self.app.sendEvent(chat.input, decided)
        self.assertEqual(chat.input.toPlainText(), "海辺")

    def test_tab_leaves_the_caption(self):
        studio = self._studio()
        studio.tabs.setCurrentIndex(1)
        following = self._assert_tab_leaves(studio.fields["caption"])
        self.assertIs(following, studio.fields["position"])
        self.assertEqual(studio.current().caption, "海辺")

    def test_tab_leaves_the_story_request(self):
        story = self._story()
        self.assertIs(self._assert_tab_leaves(story.brief), story.duration)

    def test_tab_leaves_the_instructions_in_the_dialogs(self):
        """途中で開く窓の、動きや絵の指示の欄。"""
        seen = []

        def look(dialog):
            field = dialog.findChild(QPlainTextEdit)
            dialog.show()
            dialog.activateWindow()
            seen.append(dialog.windowTitle())
            self._assert_tab_leaves(field)
            dialog.hide()
            return 0

        studio, story = self._studio(), self._story()
        story.reference = self.pictures[0]
        with patch.object(QDialog, "exec", look), patch.object(story, "setup_offered", return_value=False):
            for start in (lambda: studio.motion(False), story.omni_take, story.model_drawings, story.wan_idle):
                with self.subTest(dialog=len(seen)):
                    count = len(seen)
                    start()
                    self.assertEqual(len(seen), count + 1)

    def test_tab_leaves_the_timeline(self):
        """タイムラインに入力の位置が移ったあとも、キーボードだけで次へ進める。"""
        studio = self._studio()
        studio.timeline.setFocus()
        QTest.keyClick(studio.timeline, KEY.Key_Tab)
        self.assertIsNot(studio.focusWidget(), studio.timeline)
        self.assertEqual(studio.timeline.currentColumn(), 1)
        QTest.keyClick(studio.focusWidget(), KEY.Key_Tab, SHIFT)
        self.assertIs(studio.focusWidget(), studio.timeline)


class RightClickTest(KeyboardCase):
    def _menu(self, target, pos):
        """右クリックして出たメニューの項目の名前。"""
        names = []

        def look():
            menu = QApplication.activePopupWidget()
            if menu is not None:
                names[:] = [a.text().split("\t")[0] for a in menu.actions() if not a.isSeparator()]
                menu.close()

        timer = QTimer()
        timer.timeout.connect(look)
        timer.start(20)
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, target.mapToGlobal(pos))
        QApplication.sendEvent(target, event)
        until = time.monotonic() + 30
        while not names and time.monotonic() < until:
            QTest.qWait(20)
        timer.stop()
        return names

    def test_scroll_bar_menu_is_japanese(self):
        for direction, expected in (
                (Qt.Orientation.Vertical, ["ここまでスクロール", "いちばん上", "いちばん下", "1 画面上へ", "1 画面下へ",
                                           "上へスクロール", "下へスクロール"]),
                (Qt.Orientation.Horizontal, ["ここまでスクロール", "左端", "右端", "1 画面左へ", "1 画面右へ",
                                             "左へスクロール", "右へスクロール"])):
            with self.subTest(direction=direction.name):
                bar = QScrollBar(direction)
                bar.setRange(0, 100)
                bar.resize(200, 200)
                self._show(bar)
                self.assertEqual(self._menu(bar, QPoint(5, 5)), expected)

    def test_link_menu_is_japanese(self):
        link = '<a href="https://example.invalid/">配布元の利用条件を開く</a>'
        label = self._show(QLabel(link))
        self.assertEqual(self._menu(label, QPoint(15, label.height() // 2)), ["リンクの URL をコピー(&L)"])
        text = QTextBrowser()
        text.setHtml(link)
        self._show(text)
        place = text.cursorRect().center() + QPoint(10, 0)
        self.assertEqual(self._menu(text.viewport(), place),
                         ["コピー(&C)", "リンクの URL をコピー(&L)", "すべて選択"])


class TimelineAfterButtonTest(KeyboardCase):
    """動画編集のボタンを押したあと、続けてタイムラインをキーで操作できる。"""

    def test_letting_go_of_the_other_button_does_not_cancel_the_press(self):
        studio = self._studio()
        button = studio.duplicate
        QTest.mousePress(button, LEFT)
        QTest.mouseRelease(button, Qt.MouseButton.RightButton)
        QTest.mouseRelease(button, LEFT)
        self.assertEqual(len(studio.movie.clips), 4)

    EDITS = ("divide", "trim_in", "trim_out", "before", "after", "cut", "copy", "paste", "duplicate", "delete",
             "undo", "redo")

    def _ready(self, name):
        studio = self._studio()
        if name == "paste":
            studio.copy_clip()
        if name in ("undo", "redo"):
            studio.delete.click()
        if name == "redo":
            studio.undo.click()
        return studio

    def test_arrow_delete_and_undo_work_after_each_button(self):
        for name in self.EDITS:
            with self.subTest(button=name):
                studio = self._ready(name)
                QTest.mouseClick(getattr(studio, name), LEFT)
                self.assertIs(studio.focusWidget(), studio.timeline)
                column, tab = studio.timeline.currentColumn(), studio.tabs.currentIndex()
                count = len(studio.movie.clips)
                step = -1 if column == count - 1 else 1
                QTest.keyClick(studio.focusWidget(), KEY.Key_Right if step == 1 else KEY.Key_Left)
                self.assertEqual((studio.timeline.currentColumn(), studio.tabs.currentIndex()), (column + step, tab))
                QTest.keyClick(studio.focusWidget(), KEY.Key_Delete)
                self.assertEqual(len(studio.movie.clips), count - 1)
                QTest.keyClick(studio.focusWidget(), KEY.Key_Z, CTRL)
                self.assertEqual(len(studio.movie.clips), count)

    def test_space_repeats_a_button_until_it_cannot_be_pressed(self):
        """キーで押したボタンは、続けて押せる間は選んだままにする。"""
        studio = self._studio(4)
        studio.after.setFocus()
        QTest.keyClick(studio.after, KEY.Key_Space)
        self.assertIs(studio.focusWidget(), studio.after)
        QTest.keyClick(studio.after, KEY.Key_Space)
        self.assertEqual(studio.timeline.currentColumn(), 3)
        self.assertFalse(studio.after.isEnabled())
        self.assertIs(studio.focusWidget(), studio.timeline)

    def test_removing_the_last_clip_can_be_undone_by_key(self):
        studio = self._studio(1)
        studio.slider.setFocus()
        QTest.keyClick(studio.slider, KEY.Key_Delete)
        self.assertEqual(studio.movie.clips, ())
        self.assertIs(studio.focusWidget(), studio.timeline)
        QTest.keyClick(studio.focusWidget(), KEY.Key_Z, CTRL)
        self.assertEqual(len(studio.movie.clips), 1)

    def test_shortcuts_do_not_take_the_place_from_a_usable_field(self):
        studio = self._studio()
        studio.slider.setFocus()
        QTest.keyClick(studio.slider, KEY.Key_B, CTRL)
        self.assertEqual(len(studio.movie.clips), 4)
        self.assertIs(studio.focusWidget(), studio.slider)


if __name__ == "__main__":
    unittest.main()
