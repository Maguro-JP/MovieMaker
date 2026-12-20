import os
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from moviemaker.model_download_view import ModelDownloadView
from tools.wan_animate2_dev import download_window as m


class AnimateDownloadWindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def drain(self, view):
        end = monotonic() + 5
        while view.worker is not None and monotonic() < end:
            self.app.processEvents()
            sleep(.005)
        self.assertIsNone(view.worker)

    def test_offline_check_does_not_enable_generation_or_download(self):
        with TemporaryDirectory() as tmp, patch.object(m.animate, "download") as download:
            view = ModelDownloadView(cache=tmp, profile=m.download_profile())
            view.show()
            self.app.processEvents()
            try:
                labels = " ".join(item.text() for item in view.findChildren(QLabel))
                self.assertIn("公式ファイル5点・最大25.6 GB", labels)
                self.assertIn(str(m.animate.snapshot_root(tmp)), labels)
                self.assertFalse(view.select.isVisible())
                self.assertFalse(view.download.isEnabled())
                QTest.mouseClick(view.verify, Qt.MouseButton.LeftButton)
                self.drain(view)
                self.assertIn("0 / 5", view.message.text())
                self.assertFalse(m.animate.snapshot_root(tmp).exists())
                download.assert_not_called()
            finally:
                view.close()

    def test_real_click_requires_consent_and_never_selects_model(self):
        with TemporaryDirectory() as tmp, patch.object(m.animate, "download") as download:
            view = ModelDownloadView(cache=tmp, profile=m.download_profile())
            view.show()
            self.app.processEvents()
            try:
                QTest.mouseClick(view.download, Qt.MouseButton.LeftButton)
                download.assert_not_called()
                QTest.mouseClick(view.consent, Qt.MouseButton.LeftButton,
                                 pos=view.consent.rect().topLeft() + QPoint(6, view.consent.height() // 2))
                self.assertTrue(view.download.isEnabled())
                QTest.mouseClick(view.download, Qt.MouseButton.LeftButton)
                self.drain(view)
                download.assert_called_once()
                self.assertEqual(download.call_args.kwargs["confirmed_revision"], m.animate.REVISION)
                self.assertIn("AI動画の動作確認はまだ", view.message.text())
                self.assertIsNone(view.selected_folder)
            finally:
                view.close()
