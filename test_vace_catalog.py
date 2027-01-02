from collections import namedtuple
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QEventLoop, QSettings, QTimer, Qt
from PySide6.QtWidgets import QDialog
from moviemaker.desktop import Editor, create_application
from moviemaker import vace_model_store as ltx
from moviemaker.local_video import configure
from moviemaker.model_catalog import ENTRIES
from moviemaker.model_catalog_view import ModelCatalogView
from moviemaker.model_download_view import ModelDownloadView


class VaceCatalogTest(unittest.TestCase):
    def test_official_manifest_capacity_refuses_before_download(self):
        DiskUsage = namedtuple("DiskUsage", "total used free")
        with TemporaryDirectory() as d, patch.object(ltx.store, "_request_stream") as fetch:
            with patch.object(ltx.store.shutil, "disk_usage",
                              return_value=DiskUsage(ltx.TOTAL_BYTES, 1, ltx.TOTAL_BYTES-1)):
                with self.assertRaisesRegex(ltx.store.ModelStoreError, f"{ltx.TOTAL_BYTES:,}"):
                    ltx.download(cache=d, confirmed_revision=ltx.REVISION)
            with patch.object(ltx.store, "_windows_volume_format", return_value="FAT32"):
                with self.assertRaisesRegex(ltx.store.ModelStoreError, "4 GB"):
                    ltx.download(cache=d, confirmed_revision=ltx.REVISION)
            fetch.assert_not_called()
            self.assertEqual(list(Path(d).iterdir()), [])


    def test_the_catalog_allows_the_existing_native_route(self):
        """推奨モデルと別に既存の生成経路も選択・再取得できる。"""
        create_application()
        catalog = ModelCatalogView(None)
        self.addCleanup(catalog.close)
        catalog.entries.setCurrentRow(next(i for i, e in enumerate(ENTRIES) if e.model_id == "vace13-diffusers"))
        self.assertTrue(catalog.download.isEnabled())
        self.assertTrue(catalog.own.isEnabled())
        self.assertNotIn("今の版では使いません", catalog.details.text())

