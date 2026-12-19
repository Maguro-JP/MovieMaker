"""Offline managed-model repair checks on the actual runner filesystem."""
import json
import tempfile
import unittest
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hunyuan15_fetch_snapshot import acquire_snapshot
from hunyuan15_snapshot_verify import verify_snapshot

REV = "a" * 40
REPO = "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"
GOOD = {"model_index.json": b"abc", "model/model.safetensors": b"12345"}


def inputs(tmp_path):
    cache = tmp_path / "models"
    registry = tmp_path / "registry.json"
    files = {name: {"bytes": len(data), "sha256": sha256(data).hexdigest()}
             for name, data in GOOD.items()}
    registry.write_text(json.dumps({"text": {"repo": REPO, "revision": REV, "files": files},
                                    "image": {"repo": REPO.replace("_t2v", "_i2v"), "revision": "b"*40,
                                              "files": files}}))
    return cache, registry


def run(inputs, get, **kw):
    kw.setdefault("confirmed", True)
    return acquire_snapshot(inputs[0], kw.pop("mode", "text"), _registry=inputs[1], _open=get, **kw)


def fake_download(payloads, calls):
    @contextmanager
    def get(request, *, timeout):
        name = request.full_url.split("/resolve/")[1].split("/", 1)[1]
        calls.append(name)
        body = payloads[name]
        yield SimpleNamespace(status=200, headers={"Content-Length": str(len(body))},
                              read=BytesIO(body).read, geturl=lambda: request.full_url)
    return get



class SnapshotRepair(unittest.TestCase):
    def setUp(self):
        working = tempfile.TemporaryDirectory()
        self.addCleanup(working.cleanup)
        self.inputs = inputs(Path(working.name))

    def test_default_keeps_invalid_snapshot_and_avoids_fetch(self):
        cache, _ = self.inputs
        dest = cache / "text" / REV
        dest.mkdir(parents=True)
        old = dest / "model_index.json"
        old.write_bytes(b"old")
        with self.assertRaisesRegex(ValueError, "上書き"):
            run(self.inputs, lambda *a, **k: self.fail("unexpected network"))
        self.assertEqual(old.read_bytes(), b"old")
        self.assertFalse(list(dest.parent.glob(".repair-backup-*")))

    def test_explicit_repair_preserves_invalid_original_until_verified(self):
        cache, registry = self.inputs
        dest = cache / "text" / REV
        dest.mkdir(parents=True)
        old = dest / "model_index.json"
        old.write_bytes(b"old")
        get = fake_download({**GOOD, "model/model.safetensors": b"wrong"}, [])
        with self.assertRaisesRegex(ValueError, "内容"):
            run(self.inputs, get, repair=True)
        assert old.read_bytes() == b"old"
        assert not list(dest.parent.glob(".repair-backup-*"))

        calls = []
        assert run(self.inputs, fake_download(GOOD, calls), repair=True) == dest
        assert calls == ["model/model.safetensors"]
        assert verify_snapshot(cache, "text", _registry=registry) == dest
        backups = list(dest.parent.glob(".repair-backup-*/" + REV))
        assert len(backups) == 1
        assert (backups[0] / "model_index.json").read_bytes() == b"old"
        assert run(self.inputs, lambda *a, **k: self.fail("unexpected network"), repair=True) == dest
        assert list(dest.parent.glob(".repair-backup-*/" + REV)) == backups

    def test_explicit_repair_restores_old_model_if_publish_fails(self):
        cache, _ = self.inputs
        dest = cache / "text" / REV
        dest.mkdir(parents=True)
        old = dest / "model_index.json"
        old.write_bytes(b"old")
        stage = cache / ".acquire" / "text" / REV
        real_rename = Path.rename

        def rename(source, target):
            if source == stage and target == dest:
                raise PermissionError("synthetic promotion failure")
            return real_rename(source, target)

        patcher = patch.object(Path, "rename", rename)
        patcher.start()
        self.addCleanup(patcher.stop)
        with self.assertRaisesRegex(PermissionError, "synthetic promotion failure"):
            run(self.inputs, fake_download(GOOD, []), repair=True)
        assert old.read_bytes() == b"old"
        assert (stage / "model_index.json").read_bytes() == b"abc"
