"""Native Qt interaction through real staged-file verification (tiny fixtures)."""
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import video_model_store as store
try:
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from moviemaker.model_catalog import ENTRIES
    from moviemaker.model_catalog_view import ModelCatalogView
    from moviemaker.model_download_view import ModelDownloadView
    from moviemaker.video_backends import BACKENDS
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    QApplication = None


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class TestModelDownload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp) / "shared"
        self.payload = {f"split_files/vae/test-{i}.safetensors": bytes([i + 1]) * 17
                        for i in range(3)}
        self.entries = tuple(store.ModelFile(p, len(b), hashlib.sha256(b).hexdigest())
                             for p, b in self.payload.items())
        self.enterContext(patch.object(store, "FILES", self.entries))
        self.net = self.enterContext(patch.object(
            store, "_official_stream", side_effect=lambda f: io.BytesIO(self.payload[f.path])))
        self.dialog = ModelDownloadView(cache=self.root)
        self.dialog.show()
        self.addCleanup(self.dialog.close)

    def wait_transfer(self):
        self.assertIsNotNone(self.dialog.worker)
        for _ in range(300):
            if self.dialog.worker is None:
                return
            QTest.qWait(10)
        self.fail("Model worker did not finish within three seconds")

    def test_download_only_after_click_and_offline_verify(self):
        d = self.dialog
        self.assertFalse(d.download.isEnabled())
        d.start(True)
        self.net.assert_not_called()
        self.assertFalse(self.root.exists())
        QTest.mouseClick(d.verify, Qt.MouseButton.LeftButton)
        self.wait_transfer()
        self.assertIn("0 / 3", d.message.text())
        self.net.assert_not_called()
        self.assertFalse(self.root.exists())
        QTest.mouseClick(d.consent, Qt.MouseButton.LeftButton, pos=QPoint(8, d.consent.height() // 2))
        self.assertTrue(d.consent.isChecked())
        self.assertTrue(d.download.isEnabled())
        self.net.assert_not_called()
        QTest.mouseClick(d.download, Qt.MouseButton.LeftButton)
        self.wait_transfer()
        self.assertEqual(self.net.call_count, 3)
        self.assertIn("3点を照合済み", d.message.text())
        self.assertIn("動作確認はまだ", d.message.text())
        for p, b in self.payload.items():
            self.assertEqual((store.snapshot_root(self.root) / p).read_bytes(), b)
        self.net.reset_mock()
        QTest.mouseClick(d.verify, Qt.MouseButton.LeftButton)
        self.wait_transfer()
        self.assertIn("3点を照合済み", d.message.text())
        self.net.assert_not_called()

    def test_hash_failure_does_not_mark_downloaded(self):
        self.net.side_effect = lambda _: io.BytesIO(b"!" * 17)
        self.dialog.consent.setChecked(True)
        QTest.mouseClick(self.dialog.download, Qt.MouseButton.LeftButton)
        self.wait_transfer()
        self.assertIn("SHA-256", self.dialog.message.text())
        self.assertNotIn("照合済み", self.dialog.message.text())
        self.assertEqual(list(self.root.rglob("*.safetensors")), [])
        self.assertEqual(list(self.root.rglob("*.part")), [])

    def test_catalog_does_not_offer_unintegrated_downloads(self):
        catalog = ModelCatalogView(None)
        self.addCleanup(catalog.close)
        seen = set()
        with patch("moviemaker.model_catalog_view.ModelDownloadView") as expected:
            for row, entry in enumerate(ENTRIES):
                with self.subTest(model=entry.label):
                    expected.reset_mock()
                    catalog.entries.setCurrentRow(row)
                    can_download = entry.model_id in BACKENDS
                    self.assertEqual(catalog.download.isEnabled(), can_download)
                    catalog.download.click()
                    if not can_download:
                        catalog.open_download()
                    if can_download:
                        seen.add(entry.model_id)
                        expected.assert_called_once_with(catalog, model_id=entry.model_id)
                        expected.return_value.exec.assert_called_once()
                    else:
                        expected.assert_not_called()
            catalog.entries.setCurrentRow(-1)
            expected.reset_mock()
            catalog.open_download()
            expected.assert_not_called()
        self.assertEqual(seen, set(BACKENDS))
        self.net.assert_not_called()

    def test_catalog_opens_real_dialog_with_selected_manifest_and_no_network(self):
        catalog = ModelCatalogView(None)
        self.addCleanup(catalog.close)
        opened = []
        with patch("moviemaker.model_download_view.shared_hub_dir", return_value=self.root), \
                patch.object(ModelDownloadView, "exec", new=lambda dialog: opened.append(dialog)), \
                patch.object(store, "_request_stream") as request:
            for row, entry in enumerate(ENTRIES):
                if entry.model_id not in BACKENDS:
                    continue
                with self.subTest(model=entry.label):
                    opened.clear()
                    catalog.entries.setCurrentRow(row)
                    catalog.download.click()
                    self.assertEqual(len(opened), 1)
                    dialog = opened[0]
                    self.assertIs(dialog.manifest, BACKENDS[entry.model_id])
                    self.assertIsNone(dialog.worker)
                    self.assertFalse(dialog.download.isEnabled())
                    dialog.close()
                    dialog.deleteLater()
            request.assert_not_called()
        self.assertFalse(self.root.exists())
