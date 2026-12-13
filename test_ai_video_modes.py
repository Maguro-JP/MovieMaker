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

    def test_opt_in_native_editor_routes_only_explicit_image_selection(self):
        from PySide6.QtCore import QSettings, Qt
        from PySide6.QtTest import QTest
        from moviemaker.desktop import Editor
        with TemporaryDirectory() as folder:
            root = Path(folder)
            settings = QSettings(str(root / "prefs.ini"), QSettings.Format.IniFormat)
            default = Editor(settings)
            self.addCleanup(default.close)
            default.instructions.use_native_ai(object())
            self.assertTrue(default.instructions.image_option.isHidden())
            editor = Editor(settings, experimental_i2v=True)
            self.addCleanup(editor.close)
            widget = editor.instructions
            editor.show()
            self.app.processEvents()
            self.assertTrue(widget.image_option.isHidden())
            widget.use_native_ai(object())
            widget.prompt.setPlainText("鳥が飛ぶ")
            self.assertTrue(widget.image_option.isVisible())
            QTest.mouseClick(widget.image_option, Qt.MouseButton.LeftButton)
            self.assertTrue(widget.pick_reference.isVisible())
            self.assertFalse(widget.run_button.isEnabled())
            source = str(root / "bird.png")
            with patch.object(QFileDialog, "getOpenFileName", return_value=(source, "")):
                widget.pick_reference.click()
            self.assertTrue(widget.run_button.isEnabled())
            emitted = []
            widget.requested.disconnect(editor.start_instruction)
            widget.requested.connect(emitted.append)
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(root / "motion.mp4"), "")):
                widget.run_button.click()
                self.assertTrue(emitted[-1].image_video)
                self.assertEqual(emitted[-1].source, source)
                QTest.mouseClick(widget.image_option, Qt.MouseButton.LeftButton)
                widget.run_button.click()
                self.assertFalse(emitted[-1].image_video)
                self.assertIsNone(emitted[-1].source)
            self.assertEqual(widget.reference, source)

    def test_image_job_delivers_original_odd_width_pixels_to_engine(self):
        from types import SimpleNamespace
        from moviemaker import instruction
        from moviemaker.pngcodec import write_png
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, target = root / "input@2x.png", root / "output.mp4"
            rgb = bytes((i * 17) % 256 for i in range(5 * 3 * 3))
            write_png(str(source), 5, 3, rgb)
            job = instruction.InstructionJob(instruction.Request("鳥が飛ぶ", str(source), 3, 12, str(target), True, True), None)
            events = []
            job.outcome.connect(lambda *a: events.append(a))
            plan = SimpleNamespace(local_app_data=root, cache=root, device=SimpleNamespace(uuid="GPU-identified"))

            def generate(prompt, frame, destination, **options):
                self.assertEqual(prompt, "鳥が飛ぶ")
                self.assertEqual((frame.width, frame.height, bytes(frame.data)), (5, 3, rgb))
                self.assertNotIn("width", options)
                self.assertNotIn("height", options)
                self.assertEqual(options["cuda_uuid"], "GPU-identified")
                Path(destination).write_bytes(b"worker-validation-test-double")

            with patch.object(instruction, "checked_setup", return_value=plan), \
                 patch.object(instruction, "standalone_image_video", side_effect=generate) as i2v, \
                 patch.object(instruction, "standalone_text_video") as t2v, \
                 patch.object(instruction, "make_animation") as simple:
                job.run()
                i2v.assert_called_once()
                t2v.assert_not_called()
                simple.assert_not_called()
            self.assertEqual(events, [(str(target), "", False)])

    def test_unsupported_source_fails_before_model_and_never_writes(self):
        from moviemaker import instruction
        from moviemaker.pngcodec import write_png
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source, destination = root / "input.png", root / "output.mp4"
            write_png(str(source), 833, 1, bytes(833 * 3))
            job = instruction.InstructionJob(instruction.Request("動く", str(source), 3, 12,
                                                                str(destination), True, True), None)
            events = []
            job.outcome.connect(lambda *a: events.append(a))
            with patch.object(instruction, "checked_setup") as setup:
                job.run()
                setup.assert_not_called()
            self.assertFalse(destination.exists())
            self.assertEqual(events[-1][0], "")
            self.assertIn("縮小・切り抜きはしません", events[-1][1])
