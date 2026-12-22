"""「指示」タブの、欄の下の文の長さ。

文字の幅は PC ごとに違うので、どの PC の文字でも欄が横に並ぶ広い幅（1200）と、
どの PC の文字でも 1 行に 1 つになる細い幅（125）で確かめる。
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest

try:
    from PySide6.QtWidgets import QApplication
    from moviemaker.instruction import Instructions, subject_tooltip
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    Instructions = None

WIDE, NARROW = 1200, 125


@unittest.skipIf(Instructions is None, "Desktop UI tests require PySide6")
class NarrowNotesTest(unittest.TestCase):
    """細いパネルでは、欄の下の文を短くする（長い文が折り返して、スクロールの量が増えないようにする）。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.ui = Instructions()
        self.addCleanup(self.ui.close)
        self.ui.resize(WIDE, 620)
        self.ui.show()

    def _engine(self, name):
        self.ui.engine.setCurrentIndex(self.ui.engine.findData(name))
        self.app.processEvents()

    def _width(self, width):
        self.ui.resize(width, 620)
        self.app.processEvents()

    def _person(self):
        self._engine("simple")
        self.ui.subject.setCurrentIndex(self.ui.subject.findData("person"))

    def test_output_size_note_is_short_in_narrow_panel(self):
        self._person()
        self._width(NARROW)
        self.assertEqual(self.ui.output_size.text(), "作成する大きさ: 768 × 432")
        # 細いパネルのまま「画面」を変えても、短い文のままにする
        self.ui.select_canvas((720, 1280))
        self.assertEqual(self.ui.output_size.text(), "作成する大きさ: 432 × 768")

    def test_output_size_note_keeps_the_reason_in_wide_panel(self):
        self._person()
        self.assertEqual(self.ui.output_size.text(), "作成する大きさ: 768 × 432（題材: 人物）")
        self._width(NARROW)
        self._width(WIDE)
        self.assertEqual(self.ui.output_size.text(), "作成する大きさ: 768 × 432（題材: 人物）")

    def test_output_size_note_explains_the_reason_in_tooltip(self):
        """短い文では理由が読めないので、大きさが変わる理由をツールチップで読めるようにする。"""
        self._person()
        for width in (WIDE, NARROW):
            with self.subTest(width=width):
                self._width(width)
                self.assertEqual(self.ui.output_size.toolTip(), subject_tooltip("person"))


if __name__ == "__main__":
    unittest.main()
