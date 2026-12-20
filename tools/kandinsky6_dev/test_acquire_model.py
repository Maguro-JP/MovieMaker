import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.kandinsky6_dev import acquire_model as a


class AcquireTest(unittest.TestCase):
    def test_inventory(self):
        files = a.files()
        self.assertEqual(len(files), 32)
        self.assertEqual(sum(row.size for row in files), 26_670_691_331)

    def test_rejects_unsupported_paths(self):
        for path in ("../model.json", "C:/model.json", "dir\\model.json", "run.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                a.Artifact(path, 1, "0" * 64)

    def test_consent_no_disk_or_network(self):
        with TemporaryDirectory() as d, patch.object(a, "_open") as transfer:
            with self.assertRaises(a.store.ModelStoreError):
                a.acquire(cache=d, confirmed_revision="")
            self.assertEqual(list(Path(d).iterdir()), [])
            transfer.assert_not_called()

    def test_real_store_installs_and_refuses_overwrite(self):
        body = b"content"
        item = a.Artifact("model_index.json", len(body), hashlib.sha256(body).hexdigest())
        with TemporaryDirectory() as d, patch.object(a, "files", return_value=(item,)), \
                patch.object(a.store, "_request_stream", side_effect=lambda *a, **k: io.BytesIO(body)) as transfer:
            call = lambda: a.acquire(cache=d, confirmed_revision=a.REVISION)
            path = a.snapshot_root(d) / item.path
            self.assertEqual(call()[0].status, "verified")
            self.assertEqual(path.read_bytes(), body)
            transfer.assert_called_once_with(item, start=0, repository=a.REPOSITORY, revision=a.REVISION)
            self.assertEqual(call()[0].status, "verified")
            transfer.assert_called_once()
            path.write_bytes(b"corrupt")
            with self.assertRaises(a.store.ModelStoreError):
                call()
            self.assertEqual(path.read_bytes(), b"corrupt")

    def test_cancel_no_writes(self):
        item = a.Artifact("empty.json", 1, hashlib.sha256(b"x").hexdigest())
        with TemporaryDirectory() as d, patch.object(a, "files", return_value=(item,)), patch.object(a, "_open") as transfer:
            with self.assertRaises(a.store.ModelDownloadCancelled):
                a.acquire(cache=d, confirmed_revision=a.REVISION, cancel=lambda: True)
            self.assertEqual(list(Path(d).iterdir()), [])
            transfer.assert_not_called()
