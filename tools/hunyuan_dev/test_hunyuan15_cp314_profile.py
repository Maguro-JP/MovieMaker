"""Offline profile foundation tests; no installs or executable discovery."""
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from hunyuan15_cp314_profile import PROFILE, profile_root, wheel_manifest


class Profile(unittest.TestCase):
    def test_locked_assets(self):
        entries = wheel_manifest(Path(__file__).parent)
        self.assertEqual(len(entries),40)
        self.assertEqual(sum(row["size"] for row in entries.values()),2_950_204_452)

    def test_no_legacy_fallback(self):
        with patch.object(Path,"open",side_effect=FileNotFoundError) as op:
            with self.assertRaises(FileNotFoundError):
                wheel_manifest(Path("assets"))
        op.assert_called_once_with(encoding="utf-8")
        self.assertEqual(op.call_args_list[0].args,())

    def test_reject_off_publisher(self):
        entries = wheel_manifest(Path(__file__).parent)
        next(iter(entries.values()))["url"]="https://wrong.invalid/file.whl"
        with patch.object(Path,"open",return_value=io.StringIO(json.dumps(entries))):
            with self.assertRaises(ValueError):
                wheel_manifest(Path("assets"))

    def test_distinct_namespace(self):
        old = (Path.cwd() / "runtime").resolve()
        new = profile_root(old)
        self.assertEqual(new,old.parent / f"runtime-{PROFILE}")
        self.assertNotEqual(new/"hunyuan15-active.json",old/"hunyuan15-active.json")

    def test_reject_redirect_to_old_root(self):
        old = (Path.cwd() / "runtime").resolve()
        with patch.object(Path,"resolve",return_value=old):
            with self.assertRaises(ValueError):
                profile_root(old)
