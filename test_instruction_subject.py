"""指示画面の題材選択欄（品質・画面は現行 main の選択欄を固定する）。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    from PySide6.QtCore import QEvent, QObject
    from PySide6.QtWidgets import QApplication, QFileDialog, QWidget
    from moviemaker.instruction import Instructions, Request, size_for_subject
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    Instructions = None


@unittest.skipIf(Instructions is None, "Desktop UI tests require PySide6")
class SubjectSizeTest(unittest.TestCase):
    def test_no_subject_keeps_canvas_size(self):
        self.assertEqual(size_for_subject((1280, 720), None), (1280, 720))

    def test_person_scales_long_side_to_profile(self):
        # person の gen_long_side は 768。画角を保ち偶数寸法になる。
        self.assertEqual(size_for_subject((1280, 720), "person"), (768, 432))
        self.assertEqual(size_for_subject((720, 1280), "person"), (432, 768))
        self.assertEqual(size_for_subject((1080, 1080), "person"), (768, 768))

    def test_unknown_subject_is_rejected_with_reason(self):
        with self.assertRaises(ValueError):
            size_for_subject((1280, 720), "scenery")


@unittest.skipIf(Instructions is None, "Desktop UI tests require PySide6")
class SubjectUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.ui = Instructions()
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("simple"))
        self.ui.prompt.setPlainText("夕焼けの空で赤いボールが右へ進む")
        self.requests = []
        self.ui.requested.connect(self.requests.append)

    def _choose(self):
        with TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "out.mp4")
            with patch.object(QFileDialog, "getSaveFileName",
                              return_value=(target, "")):
                self.ui.choose_output()
        self.assertEqual(len(self.requests), 1)
        return self.requests[0]

    def test_defaults_match_current_main(self):
        req = self._choose()
        self.assertEqual(req.size, (1280, 720))
        self.assertEqual(req.crf, 18)
        self.assertIsNone(req.subject)

    def test_person_subject_reaches_request_and_size(self):
        self.ui.subject.setCurrentIndex(self.ui.subject.findData("person"))
        req = self._choose()
        self.assertEqual(req.subject, "person")
        self.assertEqual(req.size, (768, 432))

    def test_subject_hidden_for_ai_engines(self):
        self.ui.show()
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("turbo"))
        self.assertFalse(self.ui.subject.isVisible())
        self.ui.engine.setCurrentIndex(self.ui.engine.findData("simple"))
        self.assertTrue(self.ui.subject.isVisible())

    def test_request_subject_defaults_to_none(self):
        req = Request("指示", None, 3, 24, "out.mp4")
        self.assertIsNone(req.subject)


@unittest.skipIf(Instructions is None, "Desktop UI tests require PySide6")
class BuildTest(unittest.TestCase):
    """作っている途中の部品を、親の無い単独の窓として表示しない（起動のときに、小さな窓がちらつく）。"""

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_no_field_is_shown_as_its_own_window_while_building(self):
        class Watch(QObject):
            def __init__(self):
                super().__init__()
                self.shown = []

            def eventFilter(self, obj, event):
                if event.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow():
                    self.shown.append(f"{type(obj).__name__} {obj.accessibleName()}".strip())
                return False

        for ready, engine in ((False, "simple"), (True, "wan")):
            with self.subTest(engine=engine):
                watch = Watch()
                self.app.installEventFilter(watch)
                try:
                    with patch("moviemaker.getting_started.gpu_ready", return_value=(ready, "")):
                        ui = Instructions()
                finally:
                    self.app.removeEventFilter(watch)
                self.assertEqual(ui.engine.currentData(), engine)
                self.assertEqual(watch.shown, [])
                ui.deleteLater()


if __name__ == "__main__":
    unittest.main()
