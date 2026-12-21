"""「はじめに」画面: 初回だけ出ること、各段のボタンが準備の画面につながること。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from moviemaker import getting_started
from moviemaker.model_catalog import ENTRIES

APP = QApplication.instance() or QApplication([])


class GettingStartedTest(unittest.TestCase):
    def test_shown_only_until_opened_once(self):
        with tempfile.TemporaryDirectory() as root:
            settings = QSettings(str(Path(root) / "s.ini"), QSettings.Format.IniFormat)
            self.assertTrue(getting_started.should_show(settings))
            settings.setValue(getting_started.SETTING, True)
            self.assertFalse(getting_started.should_show(settings))

    def test_buttons_open_model_and_translator(self):
        calls = []
        view = getting_started.GettingStarted(open_models=calls.append,
                                              open_translator=lambda: calls.append("translator"))
        view.model_button.click()
        view.translator_button.click()
        self.assertEqual(calls, [getting_started.RECOMMENDED_MODEL, "translator"])

    def test_recommended_model_is_in_catalog_and_preselected(self):
        from moviemaker.model_catalog_view import ModelCatalogView
        from PySide6.QtWidgets import QWidget
        parent = QWidget()
        view = ModelCatalogView(parent, select=getting_started.RECOMMENDED_MODEL)
        self.assertEqual(ENTRIES[view.entries.currentRow()].model_id, getting_started.RECOMMENDED_MODEL)
        self.assertTrue(view.download.isEnabled())
        plain = ModelCatalogView(parent)
        self.assertTrue(plain.download.isEnabled())
        self.assertIn("アプリ内で取得できます", plain.entries.currentItem().text())

    def test_setup_script_is_shipped(self):
        self.assertTrue(getting_started.setup_script().is_file())

    def test_gpu_status_explains_missing_environment(self):
        old = os.environ.pop("MOVIEMAKER_AI_PYTHON", None)
        try:
            os.environ["MOVIEMAKER_AI_PYTHON"] = str(Path(tempfile.gettempdir()) / "missing-python")
            ready, detail = getting_started.gpu_ready()
            self.assertFalse(ready)
            self.assertIn("GPU", detail)
        finally:
            os.environ.pop("MOVIEMAKER_AI_PYTHON", None)
            if old is not None:
                os.environ["MOVIEMAKER_AI_PYTHON"] = old

    def test_current_python_without_torch_is_not_ready(self):
        from unittest import mock
        import importlib.util
        with mock.patch("moviemaker.ai_movie.ai_python", return_value=sys.executable), \
             mock.patch.object(importlib.util, "find_spec", return_value=None):
            ready, detail = getting_started.gpu_ready()
        self.assertFalse(ready)
        self.assertIn("PyTorch", detail)

    def test_lead_names_the_real_menu_item(self):
        from PySide6.QtWidgets import QLabel
        source = (Path(__file__).parent / "moviemaker" / "desktop.py").read_text(encoding="utf-8")
        view = getting_started.GettingStarted()  # 画面を保持してから子のラベルを読む
        texts = [l.text() for l in view.findChildren(QLabel)]
        self.assertIn('addAction("はじめに・使い方…")', source)
        self.assertTrue(any("「はじめに・使い方…」" in t for t in texts))


if __name__ == "__main__":
    unittest.main()
