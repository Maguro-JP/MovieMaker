"""最初の画面で、どの作り方（生成モデル）で作るかが見え、そこから替えられる。"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import QRect, QSettings
    from PySide6.QtWidgets import QApplication, QPushButton
except ImportError:  # pragma: no cover
    QApplication = None


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class StartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def start(self):
        from moviemaker.welcome import Start
        start = Start([QPushButton("短編をつくる")])
        self.addCleanup(start.deleteLater)
        return start

    def test_the_way_of_making_is_named_under_the_button(self):
        start = self.start()
        start.set_model("文章から動画 / AI 作画・GPU 不要")
        self.assertEqual(start.using.text(), "作り方: 文章から動画 / AI 作画・GPU 不要")
        self.assertEqual(start.change.text(), "作り方を変える")
        self.assertFalse(start.change.autoDefault())

    def test_the_button_tells_that_it_was_pressed(self):
        start = self.start()
        pressed = []
        start.change_model.connect(lambda: pressed.append(1))
        start.change.click()
        self.assertEqual(pressed, [1])

    def test_a_low_window_keeps_the_field_and_the_button(self):
        """入らない高さでは、作り方の行を先に隠し、欄と「動画を作る」を残す。"""
        start = self.start()
        start.set_model("文章から動画 / AI 作画・GPU 不要")
        start.show()
        start.fit(QRect(0, 0, 640, 150))
        self.assertFalse(start.input.isHidden())
        self.assertFalse(start.make.isHidden())
        self.assertTrue(start.row.isHidden())
        start.fit(QRect(0, 0, 640, 700))
        self.assertFalse(start.row.isHidden())


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class EditorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from moviemaker import getting_started
        from moviemaker.desktop import Editor
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for name, value in (("needs_setup", False), ("ai_state", ("gpu", "")),
                            ("video_model_blocked", ""), ("wan_download", None)):
            fixed = patch.object(getting_started, name, return_value=value)
            fixed.start()
            self.addCleanup(fixed.stop)
        for name in ("model_ready", "translator_ready"):  # 取得済みのモデルの有無を、動かす PC に任せない
            fixed = patch(f"moviemaker.first_setup.{name}", return_value=True)
            fixed.start()
            self.addCleanup(fixed.stop)
        self.editor = Editor(QSettings(str(Path(self.tmp.name) / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(self.editor.close)

    def choose(self, key):
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData(key))

    def test_the_start_screen_follows_the_chosen_model(self):
        for key in ("turbo", "wan22"):
            self.choose(key)
            self.assertEqual(self.editor.start_actions.using.text(), "作り方: " + self.editor._model_name(key))

    def test_changing_opens_the_choice_in_the_chat_tab(self):
        self.editor.start_actions.change.click()
        self.assertEqual(self.editor.edit_tabs.currentIndex(), 2)
        self.assertFalse(self.editor.editor_dock.isHidden())

    def test_a_picture_model_says_that_the_first_picture_is_drawn(self):
        """資料絵を選ばなくても始められるのに、「資料絵が要ります。」と書いたままだった。"""
        self.choose("wan22")
        self.assertIn("資料絵を選ばなければ、文章から最初の絵を描いて始めます。", self.editor.model_note.text())
        self.assertNotIn("資料絵が要ります。", self.editor.model_note.text())
        self.choose("portrait")
        self.assertIn("資料絵が要ります。", self.editor.model_note.text())


class NamesTest(unittest.TestCase):
    def test_no_class_defines_a_method_twice(self):
        """同じ名前のメソッドを足すと、前の物が黙って消える（生成モデルを選んだことが覚えられなくなった）。"""
        import ast
        twice = []
        for path in sorted((Path(__file__).parent / "moviemaker").glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
                if isinstance(node, ast.ClassDef):
                    seen = {}
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            plain = not any(isinstance(mark, ast.Attribute) and mark.attr in ("setter", "deleter", "getter")
                                            or getattr(mark, "id", "") == "overload" for mark in item.decorator_list)
                            if plain and item.name in seen:
                                twice.append(f"{path.name}:{item.lineno} {node.name}.{item.name}（前は {seen[item.name]} 行目）")
                            seen.setdefault(item.name, item.lineno)
        self.assertEqual(twice, [])


if __name__ == "__main__":
    unittest.main()
