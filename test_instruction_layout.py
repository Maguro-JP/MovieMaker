"""「指示」タブの、欄の下の文の長さと、キーボードでの欄の移動と、押せない欄の見た目。

文字の幅は PC ごとに違うので、どの PC の文字でも欄が横に並ぶ広い幅（1200）と、
どの PC の文字でも 1 行に 1 つになる細い幅（125）で確かめる。
"""
from collections import Counter
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import unittest

try:
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QComboBox, QDoubleSpinBox, QSpinBox, QVBoxLayout, QWidget
    from moviemaker.appearance import THEMES, stylesheet
    from moviemaker.desktop import STYLE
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

    def test_estimate_is_one_line_in_narrow_panel(self):
        """カメラの動きや補間が入ることと、拡大されることは残したまま、1 行の短い文にする。"""
        self._engine("turbo")
        self.ui.seconds.setValue(3)
        self.ui.fps.setValue(24)
        self.ui.density.setCurrentIndex(self.ui.density.findData(4))
        self.ui.select_canvas((1280, 720))
        full = "AI 生成 1 枚  →  カメラの動き  →  出力 72 フレーム\n作画 1024×576 → 出力 1280×720 に拡大"
        self.assertEqual(self.ui.estimate.text(), full)
        self._width(NARROW)
        self.assertEqual(self.ui.estimate.text(), "1 枚 → カメラの動き・拡大 → 72 フレーム")
        # 作画と出力の大きさは、ツールチップで読める
        self.assertEqual(self.ui.estimate.toolTip(), full)
        # 細いパネルのまま欄を変えても、短い文のままにする
        self.ui.select_canvas((320, 320))
        self.assertEqual(self.ui.estimate.text(), "1 枚 → カメラの動き・縮小 → 72 フレーム")
        self.ui.density.setCurrentIndex(self.ui.density.findData(1))
        self.assertEqual(self.ui.estimate.text(), "1 枚 → カメラの動き・縮小 → 72 フレーム")
        self.ui.density.setCurrentIndex(self.ui.density.findData(4))
        self.ui.select_canvas((640, 360))  # 描く大きさと同じ
        self.assertEqual(self.ui.estimate.text(), "1 枚 → カメラの動き → 72 フレーム")
        self._engine("wan")
        self.assertEqual(self.ui.estimate.text(), "49 枚 → 補間 → 72 フレーム")
        self._width(WIDE)
        self.assertEqual(self.ui.estimate.text(), "AI 生成 49 枚  →  補間  →  出力 72 フレーム")

    def test_narrow_estimate_without_extra_steps_keeps_the_plain_line(self):
        """補間も拡大も無いときは、間に書く物が無いので、枚数とフレーム数の文をそのまま出す。"""
        self._engine("wan")
        self.ui.seconds.setValue(3)
        self.ui.fps.setValue(8)
        self._width(NARROW)
        self.assertEqual(self.ui.estimate.text(), "AI 生成 49 枚  →  出力 24 フレーム")

    def test_narrow_panel_keeps_the_length_warning(self):
        self._engine("wan")
        self.ui.seconds.setMaximum(10)
        self.ui.seconds.setValue(8)
        warning = self.ui.estimate.text()
        self.assertIn("秒までです", warning)
        self._width(NARROW)
        self.assertEqual(self.ui.estimate.text(), warning)


@unittest.skipIf(Instructions is None, "Desktop UI tests require PySide6")
class KeyboardTest(unittest.TestCase):
    """キーボードだけで、指示の入力欄から前後の欄へ移れる。

    窓が前面に出ているかどうかは PC ごとに違うので、前面のときに焦点を受ける部品（focusWidget）で確かめる。
    """

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.ui = Instructions()
        self.addCleanup(self.ui.close)
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("simple"))
        self.ui.resize(WIDE, 620)
        self.ui.show()
        self.ui.prompt.setPlainText("夕焼けの空")
        self.ui.prompt.setFocus()

    def test_tab_leaves_the_prompt_for_the_next_field(self):
        self.assertIs(self.ui.focusWidget(), self.ui.prompt)
        QTest.keyClick(self.ui.prompt, Qt.Key.Key_Tab)
        self.assertIs(self.ui.focusWidget(), self.ui.pick_reference)
        # Tab は移動に使うので、指示の文には入らない
        self.assertEqual(self.ui.prompt.toPlainText(), "夕焼けの空")

    def test_shift_tab_comes_back_and_goes_on_to_the_previous_field(self):
        QTest.keyClick(self.ui.prompt, Qt.Key.Key_Tab)
        QTest.keyClick(self.ui.focusWidget(), Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
        self.assertIs(self.ui.focusWidget(), self.ui.prompt)
        QTest.keyClick(self.ui.prompt, Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
        self.assertIs(self.ui.focusWidget(), self.ui.engine)
        self.assertEqual(self.ui.prompt.toPlainText(), "夕焼けの空")


def _luminance(color):
    def linear(value):
        value /= 255
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4
    return sum(weight * linear(value) for weight, value in zip((0.2126, 0.7152, 0.0722), color))


def _contrast(first, second):
    """2 つの色の明るさの比（1 が同じ色、21 が白と黒）。"""
    light, dark = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def _colors(widget):
    """撮った絵から、欄の背景の色（いちばん多い色）と、文字の色（背景からいちばん離れた色）を取る。"""
    image = widget.grab().toImage()
    count = Counter()
    for y in range(image.height()):
        for x in range(image.width()):
            color = image.pixelColor(x, y)
            count[(color.red(), color.green(), color.blue())] += 1
    background = count.most_common(1)[0][0]
    return background, max(count, key=lambda color: _contrast(color, background))


@unittest.skipIf(Instructions is None, "Desktop UI tests require PySide6")
class DisabledLookTest(unittest.TestCase):
    """押せない欄は、押せる欄と違う色にする。文字は、読める濃さを保つ。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _fields(self, theme):
        panel = QWidget()
        self.addCleanup(panel.close)
        panel.setStyleSheet(stylesheet(STYLE, theme))
        layout = QVBoxLayout(panel)
        made = []
        for kind in (QComboBox, QSpinBox, QDoubleSpinBox):
            pair = []
            for enabled in (True, False):
                field = kind()
                if kind is QComboBox:
                    field.addItem("指定なし")
                field.setEnabled(enabled)
                layout.addWidget(field)
                pair.append(field)
            made.append(pair)
        panel.show()
        self.app.processEvents()
        return made

    def test_disabled_fields_look_different_and_stay_readable(self):
        for theme in THEMES:
            for enabled, disabled in self._fields(theme):
                with self.subTest(theme=theme, field=type(enabled).__name__):
                    usual, faded = _colors(enabled), _colors(disabled)
                    self.assertNotEqual(usual[0], faded[0], "背景の色が同じ")
                    self.assertNotEqual(usual[1], faded[1], "文字の色が同じ")
                    self.assertGreaterEqual(_contrast(*faded), 3)


if __name__ == "__main__":
    unittest.main()
