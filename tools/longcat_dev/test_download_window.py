import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from moviemaker.model_download_view import ModelDownloadView
from tools.longcat_dev import download_window as m


class TestLongCatWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _drain(self, view):
        end = monotonic() + 5
        while view.worker is not None and monotonic() < end:
            self.app.processEvents()
            sleep(.005)
        self.assertIsNone(view.worker)

    def test_window_keeps_both_profiles_out_of_generation(self):
        with TemporaryDirectory() as tmp, patch.object(m.longcat, "acquire") as dl:
            for profile, count, size in (("base", 22, "77.6"), ("with-lora", 24, "83.3")):
                view = ModelDownloadView(cache=tmp, profile=m.download_profile(profile))
                view.show()
                self.app.processEvents()
                try:
                    labels = " ".join(label.text() for label in view.findChildren(QLabel))
                    self.assertIn(f"{count}点・最大{size} GB", labels)
                    self.assertIn(str(m.longcat.snapshot_root(tmp)), labels)
                    self.assertFalse(view.select.isVisible())
                    self.assertFalse(view.download.isEnabled())
                    QTest.mouseClick(view.download, Qt.MouseButton.LeftButton)
                    self.assertIsNone(view.worker)
                    QTest.mouseClick(view.verify, Qt.MouseButton.LeftButton)
                    self._drain(view)
                    self.assertIn(f"0 / {count}", view.message.text())
                    self.assertFalse((Path(tmp) / "moviemaker-video").exists())
                finally:
                    view.close()
            dl.assert_not_called()

    def test_button_dispatches_only_after_consent_and_no_runtime_claim(self):
        with TemporaryDirectory() as tmp, patch.object(m.longcat, "acquire", return_value=[None] * 22) as dl:
            view = ModelDownloadView(cache=tmp, profile=m.download_profile())
            view.show()
            self.app.processEvents()
            try:
                QTest.mouseClick(view.consent, Qt.MouseButton.LeftButton, pos=view.consent.rect().topLeft() + QPoint(6, view.consent.height() // 2))
                self.assertTrue(view.download.isEnabled())
                QTest.mouseClick(view.download, Qt.MouseButton.LeftButton)
                self._drain(view)
                dl.assert_called_once()
                self.assertEqual(dl.call_args.kwargs["confirmed_revision"], m.longcat.REVISION)
                self.assertEqual(dl.call_args.kwargs["profile"], "base")
                self.assertIn("AI動画の動作確認はまだ", view.message.text())
                self.assertIsNone(view.selected_folder)
            finally:
                view.close()
