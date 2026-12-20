import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.longcat_dev import acquire_longcat_files as m


class AcquireTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name)
        self.payload = b"abcdef"
        self.art = m.Artifact("dit/config.json", len(self.payload),
                              hashlib.sha256(self.payload).hexdigest())
        self.path = m.snapshot_root(self.cache) / self.art.path

    def acquire(self, **kwargs):
        with patch.object(m, "files", return_value=(self.art,)):
            return m.acquire(cache=self.cache, confirmed_revision=m.REVISION, **kwargs)

    def test_pinned_resume_then_verified_reuse(self):
        with patch.object(m.store, "_request_stream", side_effect=[
                io.BytesIO(b"abc"), io.BytesIO(b"def")]) as http:
            self.assertEqual(self.acquire()[0].status, "verified")
            self.assertEqual(self.acquire()[0].status, "verified")
        actual = [x.kwargs for x in http.call_args_list]
        self.assertEqual(actual, [dict(start=i, repository=m.REPOSITORY, revision=m.REVISION)
                                  for i in (0, 3)])
        self.assertEqual(self.path.read_bytes(), self.payload)

    def test_same_size_wrong_digest_never_published(self):
        with patch.object(m.store, "_request_stream", return_value=io.BytesIO(b"badbad")):
            with self.assertRaises(m.store.ModelStoreError):
                self.acquire()
        self.assertFalse(self.path.exists())
        self.assertFalse(list(self.cache.rglob("*.part")))

    def test_capacity_and_explicit_confirmation(self):
        with patch.object(m.store, "_request_stream") as http:
            with self.assertRaises(m.store.ModelStoreError):
                m.acquire(cache=self.cache, confirmed_revision="wrong")
            with patch.object(m.store.shutil, "disk_usage", return_value=SimpleNamespace(free=5)):
                with self.assertRaises(m.store.ModelStoreError):
                    self.acquire()
            http.assert_not_called()
        self.assertFalse(self.path.exists())

    def test_cancel_mid_transfer_cleans_pending_files(self):
        done = False

        def progress(*_):
            nonlocal done
            done = True

        with patch.object(m.store, "_request_stream", return_value=io.BytesIO(self.payload)):
            with self.assertRaises(m.store.ModelDownloadCancelled):
                self.acquire(progress=progress, cancel=lambda: done)
        self.assertFalse(self.path.exists())
        self.assertFalse(list(self.cache.rglob("*.part")))

    def test_bad_existing_content_is_not_replaced(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"old")
        with patch.object(m.store, "_request_stream") as http:
            with self.assertRaises(m.store.ModelStoreError):
                self.acquire()
            http.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()
