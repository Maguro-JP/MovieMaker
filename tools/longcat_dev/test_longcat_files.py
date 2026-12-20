import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_longcat_files import selected, verify


class LongCatFilesTest(unittest.TestCase):
    def test_pinned_profiles(self):
        meta = json.loads(Path(__file__).with_name("longcat-video-files.json").read_text())
        for profile, count, size in (("base", 22, 77_577_229_713),
                                     ("with-lora", 24, 83_309_785_777)):
            with self.subTest(profile=profile):
                rows = selected(meta, profile)
                self.assertEqual((len(rows), sum(row["size"] for row in rows)), (count, size))

    def test_verifies_content_not_only_name_or_size(self):
        raw = b"abc"
        row = {"path": "dit/sample.bin", "group": "base", "size": 3,
               "sha256": hashlib.sha256(raw).hexdigest()}
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / row["path"]
            p.parent.mkdir()
            self.assertEqual(verify(tmp, [row])["problems"][0]["state"], "missing")
            p.write_bytes(b"x")
            self.assertEqual(verify(tmp, [row])["problems"][0]["state"], "size_mismatch")
            p.write_bytes(b"xyz")
            self.assertEqual(verify(tmp, [row])["problems"][0]["state"], "digest_mismatch")
            p.write_bytes(raw)
            self.assertEqual(verify(tmp, [row]), {"files_ok": True, "verified_files": 1, "problems": []})

    def test_bad_or_duplicate_paths_fail(self):
        row = {"path": "dit/sample.bin", "group": "base", "size": 3, "sha256": "a" * 64}
        for rows in ([row, row], [{**row, "path": "dit/../wrong"}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                selected({"files": rows}, "base")
