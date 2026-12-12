"""End-to-end cache installation with tiny streams; never downloads production models."""
from contextlib import contextmanager
import hashlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from moviemaker import video_model_store as m


class StoreTest(unittest.TestCase):
    fixture = b"test-video-weights"
    item = m.ModelFile("split_files/vae/test.safetensors", len(fixture),
                       hashlib.sha256(fixture).hexdigest())

    def setUp(self):
        self.dir = TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.cache = Path(self.dir.name) / "hub"
        self.root = m.snapshot_root(self.cache)
        self.target = self.root / self.item.path
        self.addCleanup(patch.stopall)
        patch.object(m, "FILES", (self.item,)).start()
        self.stream = patch.object(m, "_official_stream",
                                   side_effect=lambda _: io.BytesIO(self.fixture)).start()

    def download(self, **options):
        return m.download_video_files(confirmed_revision=m.REVISION, cache=self.cache, **options)

    def test_confirmation_and_offline_probe_have_no_side_effect(self):
        self.assertEqual(m.verify_video_files(self.cache)[0].status, "missing")
        with self.assertRaises(m.ModelStoreError):
            m.download_video_files(confirmed_revision="main", cache=self.cache)
        self.assertFalse(self.cache.exists())
        self.stream.assert_not_called()

    def test_trial_transfer_publishes_and_second_run_reuses(self):
        events = []
        self.assertEqual(self.download(progress=lambda _item, n, total: events.append((n, total)))[0].status,
                         "verified")
        self.assertEqual(self.target.read_bytes(), self.fixture)
        self.assertEqual(m.verify_video_files(self.cache)[0].status, "verified")
        self.assertEqual(self.download()[0].status, "verified")
        self.stream.assert_called_once_with(self.item)
        self.assertEqual(events, [(len(self.fixture), len(self.fixture))])

    def test_same_length_bad_download_never_becomes_installed(self):
        self.stream.side_effect = lambda _: io.BytesIO(b"x" * len(self.fixture))
        with self.assertRaisesRegex(m.ModelStoreError, "SHA-256"):
            self.download()
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.cache.rglob("*.part")), [])
        self.stream.assert_called_once()

    def test_bad_existing_file_is_preserved(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"x" * len(self.fixture))
        self.assertEqual(m.verify_video_files(self.cache)[0].status, "invalid")
        with self.assertRaisesRegex(m.ModelStoreError, "上書きしません"):
            self.download()
        self.assertEqual(self.target.read_bytes(), b"x" * len(self.fixture))
        self.stream.assert_not_called()

    def test_cancellation_mid_file_leaves_only_other_app_data(self):
        legacy = self.cache / "models--another--app" / "record"
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(b"untouched")
        state = {"stop": False}
        def progress(*_):
            state["stop"] = True
        with self.assertRaises(m.ModelDownloadCancelled):
            self.download(progress=progress, cancel=lambda: state["stop"])
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.cache.rglob("*.part")), [])
        self.assertEqual(legacy.read_bytes(), b"untouched")

    def test_concurrent_arrival_is_not_replaced(self):
        @contextmanager
        def competing(_):
            self.target.write_bytes(b"user already saved this")
            yield io.BytesIO(self.fixture)
        self.stream.side_effect = competing
        with self.assertRaisesRegex(m.ModelStoreError, "上書きしません"):
            self.download()
        self.assertEqual(self.target.read_bytes(), b"user already saved this")
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    def test_fat32_rejects_any_oversize_weight_before_opening_network(self):
        large = m.ModelFile(self.item.path, 2**32, self.item.sha256)
        with patch.object(m, "FILES", (large,)), \
                patch.object(m, "_windows_volume_format", return_value="FAT32") as fmt:
            with self.assertRaisesRegex(m.ModelStoreError, "FAT32"):
                self.download()
        fmt.assert_called_once_with(Path(self.dir.name).resolve())
        self.stream.assert_not_called()
        self.assertFalse(self.cache.exists())

    @unittest.skipUnless(os.name == "nt", "exercises actual Windows same-directory rename")
    def test_windows_publication_does_not_require_hard_links(self):
        with patch("moviemaker.atomic_output.os.link", side_effect=OSError("hard links unsupported")) as link:
            self.assertEqual(self.download()[0].status, "verified")
        link.assert_not_called()
        self.assertEqual(self.target.read_bytes(), self.fixture)
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    @unittest.skipUnless(os.name == "nt", "checks the Windows volume API only")
    def test_win_volume_api_reports_the_temp_volume(self):
        self.assertTrue(m._windows_volume_format(Path(self.dir.name).resolve()))

    def test_concurrent_identical_file_is_reused_after_no_replace_collision(self):
        @contextmanager
        def competing(_):
            self.target.write_bytes(self.fixture)
            yield io.BytesIO(self.fixture)
        self.stream.side_effect = competing
        self.assertEqual(self.download()[0].status, "verified")
        self.assertEqual(self.target.read_bytes(), self.fixture)
        self.assertEqual(list(self.cache.rglob("*.part")), [])

    def test_subdir_link_is_rejected_before_writing(self):
        outside = Path(self.dir.name) / "elsewhere"
        outside.mkdir()
        self.target.parent.parent.mkdir(parents=True)
        try:
            self.target.parent.symlink_to(outside, target_is_directory=True)
        except OSError:
            self.skipTest("symlink unavailable")
        with self.assertRaisesRegex(m.ModelStoreError, "リンク"):
            self.download()
        self.assertEqual(list(outside.iterdir()), [])
        self.stream.assert_not_called()


class ManifestTest(unittest.TestCase):
    def test_pinned_exact_size_and_https_redirects(self):
        self.assertEqual(m.TOTAL_BYTES, 18_144_966_705)
        self.assertEqual(len(m.REVISION), 40)
        self.assertTrue(m._allowed_https("https://us.aws.cdn.hf.co/file"))
        for url in ("http://huggingface.co/file", "https://evil.cdn.hf.co.example/file",
                    "https://user@huggingface.co/file", "https://huggingface.co:invalid/file",
                    "https://huggingface.co:8443/file", "file:///tmp/weights"):
            self.assertFalse(m._allowed_https(url), url)
        with self.assertRaises(ValueError):
            m.ModelFile("../escape.safetensors", 1, "0" * 64)
