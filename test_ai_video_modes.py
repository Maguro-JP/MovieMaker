"""Verify UI routes; it does not assume access to model weights or a GPU."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QFileDialog
from moviemaker.instruction import Instructions


class TestAIVideoModes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_no_silent_image_dependency_and_mode_switch_keeps_existing_reference(self):
        widget = Instructions()
        self.addCleanup(widget.close)
        self.assertIn("モデル不要", widget.mode.text())
        with TemporaryDirectory() as folder:
            p = Path(folder)
            source = str(p / "any.png")
            with patch.object(QFileDialog, "getOpenFileName", return_value=(source, "")):
                widget.choose_source()
            self.assertEqual(widget.reference, source)
            widget.prompt.setPlainText("右から左へ進む車")
            widget.use_native_ai(object())  # accepted only after real setup in the app
            self.assertIn("文章から生成", widget.mode.text())
            self.assertTrue(widget.pick_reference.isHidden())
            self.assertTrue(widget.run_button.isEnabled())
            emitted = []
            widget.requested.connect(emitted.append)
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(p / "motion"), "")):
                widget.choose_output()
            self.assertTrue(emitted[-1].native_video)
            self.assertIsNone(emitted[-1].source)
            self.assertEqual(emitted[-1].destination, str(p / "motion.mp4"))
            widget.choose_simple()
            self.assertEqual(widget.reference, source)
            self.assertEqual(widget.pick_reference.text(), "any.png")
            self.assertFalse(widget.pick_reference.isHidden())
            self.assertIn("カメラ移動", widget.mode.text())
