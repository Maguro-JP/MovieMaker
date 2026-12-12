"""Tiny transfer fixtures. No release archive or Internet requests."""
from contextlib import contextmanager
import hashlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from moviemaker import standalone_runtime_archive as r


class RuntimeArchiveTest(unittest.TestCase):
    payload = b"tiny fixture archive"

    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name) / "LocalAppData"
        self.path = r.verify_runtime_archive(self.base).path
        for field, value in (
            ("ASSET_BYTES", len(self.payload)),
            ("ASSET_SHA256", hashlib.sha256(self.payload).hexdigest()),
        ):
            mock = patch.object(r, field, value)
            mock.start()
            self.addCleanup(mock.stop)
        opener = patch.object(r, "_official_stream", side_effect=lambda: io.BytesIO(self.payload))
        self.stream = opener.start()
        self.addCleanup(opener.stop)

    def download(self, **options):
        return r.download_runtime_archive(confirmed_asset_id=r.ASSET_ID,
                                          local_app_data=self.base, **options)

    def test_no_confirmation_no_writes(self):
        with self.assertRaises(r.RuntimeArchiveError):
            r.download_runtime_archive(confirmed_asset_id=0, local_app_data=self.base)
        self.assertFalse(self.base.exists())
        self.stream.assert_not_called()

    def test_reuses_valid_archive_and_never_launches_or_extracts(self):
        events = []
        self.assertEqual(self.download(progress=lambda n, total: events.append((n, total))).status, "verified")
        self.assertEqual(events, [(len(self.payload), len(self.payload))])
        self.assertEqual(r.verify_runtime_archive(self.base).status, "verified")
        self.assertEqual(self.download().status, "verified")
        self.assertEqual(list(p.name for p in self.path.parent.iterdir()), [r.FILENAME])
        self.stream.assert_called_once()

    def test_invalid_prior_archive_not_overwritten(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"x" * len(self.payload))
        self.assertEqual(r.verify_runtime_archive(self.base).status, "invalid")
        with self.assertRaisesRegex(r.RuntimeArchiveError, "上書き"):
            self.download()
        self.assertEqual(self.path.read_bytes(), b"x" * len(self.payload))
        self.stream.assert_not_called()

    def test_integrity_mismatch_and_cancellation_leave_no_partial(self):
        self.stream.side_effect = lambda: io.BytesIO(b"x" * len(self.payload))
        with self.assertRaisesRegex(r.RuntimeArchiveError, "SHA-256"):
            self.download()
        self.stream.side_effect = lambda: io.BytesIO(self.payload)
        flag = {"cancel": False}
        def progress(*_):
            flag["cancel"] = True
        with self.assertRaises(r.RuntimeArchiveCancelled):
            self.download(progress=progress, cancel=lambda: flag["cancel"])
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.base.rglob("*.part")), [])

    def test_racing_archive_not_overwritten(self):
        @contextmanager
        def racing():
            self.path.write_bytes(b"unrelated archive")
            yield io.BytesIO(self.payload)
        self.stream.side_effect = racing
        with self.assertRaisesRegex(r.RuntimeArchiveError, "上書き"):
            self.download()
        self.assertEqual(self.path.read_bytes(), b"unrelated archive")
        self.assertEqual(list(self.base.rglob("*.part")), [])

    @unittest.skipUnless(os.name == "nt", "Windows exclusive rename")
    def test_download_does_not_require_hardlinks_on_windows(self):
        with patch("os.link", side_effect=OSError("hard links unavailable")) as link:
            self.assertEqual(self.download().status, "verified")
            link.assert_not_called()
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(list(self.base.rglob("*.part")), [])

    def test_symlink_to_user_data_is_rejected(self):
        outside = self.base.parent / "other"
        outside.mkdir()
        self.path.parent.parent.mkdir(parents=True)
        try:
            self.path.parent.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("symlink unavailable")
        with self.assertRaisesRegex(r.RuntimeArchiveError, "リンク"):
            self.download()
        self.assertEqual(list(outside.iterdir()), [])
        self.stream.assert_not_called()

    def test_low_space_blocks_before_network(self):
        with patch.object(r, "_has_space", return_value=False):
            with self.assertRaisesRegex(r.RuntimeArchiveError, "容量"):
                self.download()
        self.assertFalse(self.base.exists())
        self.stream.assert_not_called()


class RuntimeArchiveMetadataTest(unittest.TestCase):
    def test_official_metadata_and_redirect_allowlist(self):
        self.assertEqual(r.ASSET_ID, 856653468)
        self.assertEqual(r.ASSET_BYTES, 2_049_102_226)
        self.assertEqual(len(r.ASSET_SHA256), 64)
        self.assertTrue(r._allowed_https(r.ASSET_URL))
        self.assertTrue(r._allowed_https("https://release-assets.githubusercontent.com/official"))
        for url in ("http://github.com/insecure", "https://github.com.evil.example/",
                    "https://user@github.com", "https://github.com:8443/",
                    "https://release-assets.githubusercontent.com:invalid/", "file:///data"):
            self.assertFalse(r._allowed_https(url), url)
