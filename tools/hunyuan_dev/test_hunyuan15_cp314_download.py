from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock

from hunyuan15_cp314_abi import AbiError
from hunyuan15_cp314_download import download_wheels
from hunyuan15_cp314_profile import ARCHIVE_BYTES, PACKAGE_COUNT, PROFILE


class CP314Download(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve() / "default"
        self.base.mkdir()
        self.marker = self.base / "hunyuan15-active.json"
        self.marker.write_text("CP312 sentinel")
        self.assets = Path(__file__).resolve().parent
        self.exe = self.base / "selected.exe"
        self.verify = Mock()
        self.fetch = Mock(side_effect=self.record_verified)

    def record_verified(self, wheelhouse, entries, **kw):
        self.assertEqual(len(entries), PACKAGE_COUNT)
        self.assertEqual(sum(kw["sizes"].values()), ARCHIVE_BYTES)
        self.assertEqual(kw["sizes"], {k: v["size"] for k, v in entries.items()})
        wheelhouse.mkdir(parents=True)
        return {k: v["sha256"] for k, v in entries.items()}

    def run_stage(self, **kw):
        return download_wheels(self.base, self.assets, self.exe,
                               **({"verify": self.verify, "fetch": self.fetch} | kw))

    def test_isolated_download_and_progress_forwarding(self):
        progress, bytes_progress = Mock(), Mock()
        root, wheels, hashes = self.run_stage(progress=progress, byte_progress=bytes_progress)
        self.verify.assert_called_once_with(self.exe)
        self.assertEqual(root, self.base.with_name(self.base.name + "-" + PROFILE))
        self.assertEqual(wheels, root / "wheels")
        self.assertEqual(len(hashes), PACKAGE_COUNT)
        self.assertIs(self.fetch.call_args.kwargs["progress"], progress)
        self.assertIs(self.fetch.call_args.kwargs["byte_progress"], bytes_progress)
        self.assertEqual(self.marker.read_text(), "CP312 sentinel")
        self.assertFalse((root / "hunyuan15-active.json").exists())
        self.assertFalse((root / "slots").exists())

    def test_invalid_abi_before_fetch(self):
        self.verify.side_effect = AbiError("Wrong ABI")
        with self.assertRaises(AbiError):
            self.run_stage()
        self.fetch.assert_not_called()
        self.assertFalse(self.base.with_name(self.base.name + "-" + PROFILE).exists())

    def test_absent_lock_does_not_fall_back(self):
        self.assets = self.base
        (self.base / "windows_wheels.json").write_text("{}")
        with self.assertRaises(FileNotFoundError):
            self.run_stage()
        self.fetch.assert_not_called()

    def test_resume_cache_redirect_does_not_touch_default(self):
        root = self.base.with_name(self.base.name + "-" + PROFILE)
        root.mkdir()
        try:
            (root / "wheels").symlink_to(self.base, target_is_directory=True)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaisesRegex(ValueError, "redirected"):
            self.run_stage()
        self.verify.assert_not_called()
        self.fetch.assert_not_called()
        self.assertEqual(self.marker.read_text(), "CP312 sentinel")

    def test_cancelled_before_abi_or_network(self):
        with self.assertRaises(InterruptedError):
            self.run_stage(cancel=lambda: True)
        self.verify.assert_not_called()
        self.fetch.assert_not_called()

    def test_real_downloader_rejects_low_space_before_writes(self):
        from hunyuan15_fetch_runtime import acquire
        net = Mock()
        with self.assertRaises(OSError):
            self.run_stage(fetch=lambda *a, **k: acquire(*a, **k, opener=net,
                disk_usage=lambda _: SimpleNamespace(free=ARCHIVE_BYTES - 1)))
        net.assert_not_called()
        self.assertFalse(self.base.with_name(self.base.name + "-" + PROFILE).exists())
