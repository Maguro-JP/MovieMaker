"""Run actual Qt model selection without downloading assets or launching inference."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QFileDialog
from moviemaker.instruction import Instructions
from moviemaker.video_backends import DEFAULT_BACKEND, HUNYUAN_T2V


class VideoModelSelectionTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_selected_backend_routes_download_and_request_then_survives_reopen(self):
        with TemporaryDirectory() as folder:
            settings = QSettings(str(Path(folder) / "settings.ini"), QSettings.Format.IniFormat)
            ui = Instructions(experimental_i2v=True, experimental_models=True, settings=settings)
            self.addCleanup(ui.close)
            ui.use_native_ai(object())
            self.assertEqual(ui.selected_model(), DEFAULT_BACKEND)
            ui.image_option.setChecked(True)
            self.assertTrue(ui.uses_image_video())
            ui.model_choice.setCurrentIndex(ui.model_choice.findData(HUNYUAN_T2V))
            self.assertFalse(ui.uses_image_video())
            with patch("moviemaker.instruction.ModelDownloadView") as dialog:
                ui.download_selected.click()
                dialog.assert_called_once_with(ui, model_id=HUNYUAN_T2V)
                dialog.return_value.exec.assert_called_once_with()
            captured = []
            ui.requested.connect(captured.append)
            ui.prompt.setPlainText("固定カメラで猫が瞬きする")
            path = str(Path(folder) / "motion.mp4")
            with patch.object(QFileDialog, "getSaveFileName", return_value=(path, "")):
                ui.run_button.click()
            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0].model_id, HUNYUAN_T2V)
            self.assertFalse(captured[0].image_video)
            self.assertIsNone(captured[0].source)
            reopened = Instructions(experimental_models=True, settings=settings)
            self.addCleanup(reopened.close)
            self.assertEqual(reopened.selected_model(), HUNYUAN_T2V)

    def test_unknown_saved_backend_does_not_fall_back_in_experimental_mode(self):
        with TemporaryDirectory() as folder:
            settings = QSettings(str(Path(folder) / "settings.ini"), QSettings.Format.IniFormat)
            settings.setValue("ai/video_model_id", "removed-model")
            ui = Instructions(experimental_models=True, settings=settings)
            self.addCleanup(ui.close)
            ui.use_native_ai(object())
            ui.prompt.setPlainText("固定カメラで猫が瞬きする")
            self.assertIsNone(ui.selected_model())
            self.assertFalse(ui.run_button.isEnabled())
            standard = Instructions(settings=settings)
            self.addCleanup(standard.close)
            self.assertEqual(standard.selected_model(), DEFAULT_BACKEND)

    def test_fresh_setup_opens_for_hunyuan_without_preparing_wan(self):
        ui = Instructions(experimental_models=True)
        self.addCleanup(ui.close)
        self.assertFalse(ui.native_video)
        self.assertFalse(ui.model_choice.isHidden())
        ui.model_choice.setCurrentIndex(ui.model_choice.findData(HUNYUAN_T2V))
        with patch("moviemaker.instruction.AiSetupView") as setup:
            ui.setup.click()
            setup.assert_called_once_with(ui, model_id=HUNYUAN_T2V)
            setup.return_value.exec.assert_called_once_with()
        self.assertFalse(ui.native_video)
