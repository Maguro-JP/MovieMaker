import hashlib
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import unittest

from model_store import inventory, verify


class ModelStoreTest(unittest.TestCase):
    def test_pinned_inventory(self):
        manifest = inventory()
        self.assertEqual(manifest["revision"], "4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81")
        rows = manifest["files"]
        paths = {row["path"] for row in rows}
        self.assertEqual(len(paths), len(rows))
        self.assertEqual(len(rows), 32)
        self.assertEqual(sum(row["bytes"] for row in rows), 26_670_691_331)
        self.assertTrue({"model_index.json", "audio_vae/config.json", "vocoder/config.json"} <= paths)
        self.assertEqual(sum(row["algorithm"] == "sha256" for row in rows), 11)
        for row in rows:
            self.assertGreater(row["bytes"], 0)
            self.assertFalse(PurePosixPath(row["path"]).is_absolute())
            self.assertNotIn("..", row["path"].split("/"))
            self.assertIn(row["algorithm"], {"sha256", "git-blob-sha1"})
            self.assertEqual(len(row["digest"]), 64 if row["algorithm"] == "sha256" else 40)
            int(row["digest"], 16)

    def test_verification(self):
        data = b"test"
        rows = {"files": [
            {"path": "model.bin", "bytes": 4, "algorithm": "sha256",
             "digest": hashlib.sha256(data).hexdigest()},
            {"path": "dir/model.json", "bytes": 4, "algorithm": "git-blob-sha1",
             "digest": "30d74d258442c7c65512eafab474568dd706c430"},
        ]}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "dir").mkdir()
            (root / "model.bin").write_bytes(data)
            (root / "dir/model.json").write_bytes(data)
            self.assertEqual(list(verify(root, rows).values()), ["ready", "ready"])
            (root / "model.bin").write_bytes(b"test too long")
            self.assertEqual(verify(root, rows)["model.bin"], "invalid")
            (root / "model.bin").write_bytes(b"tset")
            (root / "dir/model.json").unlink()
            self.assertEqual(list(verify(root, rows).values()), ["invalid", "missing"])
            (root / "model.bin").unlink()
            try:
                (root / "model.bin").symlink_to(root / "dir/model.json")
            except OSError:
                pass
            else:
                self.assertEqual(verify(root, rows)["model.bin"], "invalid")
