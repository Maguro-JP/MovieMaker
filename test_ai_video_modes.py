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

    def test_setup_opens_with_read_only_check_without_downloading(self):
        from PySide6.QtTest import QTest
        from moviemaker.ai_setup_view import AiSetupView
        from moviemaker import ai_setup
        ready_plan = ai_setup.Setup(Path.cwd() / "runtime", Path.cwd() / "models",
                                    ai_setup.Device("NVIDIA fixture", "580.1", "GPU-fixture", 8000, 7800))
        widget = AiSetupView(None)
        self.addCleanup(widget.close)
        with patch.object(ai_setup, "inspect_setup", return_value=ready_plan) as inspect, \
             patch.object(ai_setup, "validate_setup", side_effect=ai_setup.SetupError("not checked")), \
             patch.object(ai_setup, "setup_and_check") as provision:
            widget.show()
            for _ in range(100):
                self.app.processEvents()
                if widget.worker is None and widget.plan is not None:
                    break
                QTest.qWait(10)
            inspect.assert_called_once()
            provision.assert_not_called()
            self.assertIn("実生成で確認", widget.status.text())
            self.assertFalse(widget.install.isEnabled())
            widget.consent.setChecked(True)
            self.assertTrue(widget.install.isEnabled())

    def test_late_setup_result_does_not_switch_mode_after_cancel(self):
        import threading
        from PySide6.QtTest import QTest
        from moviemaker.ai_setup_view import AiSetupView
        from moviemaker import ai_setup
        plan = ai_setup.Setup(Path.cwd() / "runtime", Path.cwd() / "models",
                              ai_setup.Device("NVIDIA fixture", "580.1", "GPU-fixture", 8000, 7800))
        widget = AiSetupView(None)
        self.addCleanup(widget.close)
        release = threading.Event()
        self.addCleanup(release.set)

        def finish(**_options):
            if not release.wait(2):
                raise RuntimeError("test provisioning did not finish")
            return plan

        ready_signals = []
        widget.ready.connect(ready_signals.append)
        widget.plan = plan
        widget.consent.setChecked(True)
        with patch.object(ai_setup, "setup_and_check", side_effect=finish):
            widget.start_install()
            widget.close_or_cancel()
            self.assertFalse(widget.close_button.isEnabled())
            widget.show_progress("late worker update", 1, 2)
            self.assertIn("中止", widget.status.text())
            release.set()
            for _ in range(50):
                if widget.worker is None:
                    break
                QTest.qWait(10)
            self.assertIsNone(widget.worker)
        self.assertFalse(ready_signals)
        self.assertFalse(widget.install.isEnabled())
        self.assertIn("切り替えていません", widget.status.text())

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
