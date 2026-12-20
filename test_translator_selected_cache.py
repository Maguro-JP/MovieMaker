"""Use real subprocess and storage to cover a saved managed Wan across hub changes."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from moviemaker import ai_movie, translator_model_store as translator, video_model_store, wan21_model_store as wan


class SelectedModelTranslationTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.old = root / "old"
        self.new = root / "new"
        self.new.mkdir()
        self.job = root / "job"
        self.job.mkdir()
        self.model = wan.snapshot_root(self.old)
        fixtures = {
            "model_index.json": b'{"_class_name":"WanPipeline"}',
            "transformer/config.json": b'{"_class_name":"WanTransformer3DModel","in_channels":16}',
            "transformer/test.safetensors": b"not model weights",
            "text_encoder/test.safetensors": b"not model weights",
            "vae/test.safetensors": b"not model weights",
            "tokenizer/config.json": b"{}",
            "scheduler/config.json": b"{}",
        }
        manifest = []
        for name, data in fixtures.items():
            path = self.model / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            manifest.append(wan._Artifact(name, len(data), sha256(data).hexdigest()))
        self.enterContext(patch.object(wan, "_FILES", tuple(manifest)))

        self.pack_content = {item.path: ("fixture " + item.path).encode() for item in translator._FILES}
        self.enterContext(patch.object(translator, "_FILES", tuple(
            translator._Artifact(name, len(data), sha256(data).hexdigest())
            for name, data in self.pack_content.items()
        )))
        self.enterContext(patch.object(video_model_store, "_request_stream",
                                       side_effect=AssertionError("no download should start")))
        self.enterContext(patch.dict(os.environ, {k: v for k, v in os.environ.items() if k not in
            {"MOVIEMAKER_TRANSLATOR", "MOVIEMAKER_TRANSLATOR_LOCAL_ONLY", "MOVIEMAKER_WAN",
             "HF_HUB_CACHE"}}, clear=True))
        self.write_pack(self.old)

    def write_pack(self, cache):
        folder = translator.snapshot_root(cache)
        for name, data in self.pack_content.items():
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return folder

    def run_child(self, cache, prompt):
        keys = ["MOVIEMAKER_TRANSLATOR", "MOVIEMAKER_TRANSLATOR_LOCAL_ONLY", "HF_HUB_CACHE"]
        out = self.job / "result.json"
        out.unlink(missing_ok=True)
        script = ("import json, os, pathlib, sys; cfg=json.load(sys.stdin);"
                  "pathlib.Path(sys.argv[1]).write_text(json.dumps("
                  "[cfg, {k:os.getenv(k) for k in sys.argv[2:]}]),encoding='utf8')")
        config = dict(prompt=prompt, engine="wan", model_profile="wan21-diffusers", model_path=str(self.model))
        with patch.object(ai_movie, "shared_hub_dir", return_value=str(cache)), \
                patch.object(video_model_store, "shared_hub_dir", return_value=str(cache)):
            ai_movie.run_process([sys.executable, "-c", script, str(out), *keys], self.job,
                                 lambda: None, lambda *_: None, config=config)
        got, env = json.loads(out.read_text(encoding="utf8"))
        self.assertEqual(got, config)
        self.assertEqual(env["HF_HUB_CACHE"], str(cache))
        return env

    def test_folder_switch_reuses_old_pack_for_japanese_only(self):
        old_pack = str(translator.snapshot_root(self.old))
        self.assertEqual(self.run_child(self.old, "まばたき")["MOVIEMAKER_TRANSLATOR"], old_pack)
        jp = self.run_child(self.new, "まばたき")
        self.assertEqual(jp["MOVIEMAKER_TRANSLATOR"], old_pack)
        self.assertEqual(jp["MOVIEMAKER_TRANSLATOR_LOCAL_ONLY"], "1")
        en = self.run_child(self.new, "blink once")
        self.assertIsNone(en["MOVIEMAKER_TRANSLATOR"])
        self.assertIsNone(en["MOVIEMAKER_TRANSLATOR_LOCAL_ONLY"])
        self.assertFalse(translator.snapshot_root(self.new).exists())

    def test_current_pack_and_explicit_override_have_priority(self):
        new_pack = self.write_pack(self.new)
        self.assertEqual(self.run_child(self.new, "まばたき")["MOVIEMAKER_TRANSLATOR"], str(new_pack))
        with patch.dict(os.environ, {"MOVIEMAKER_TRANSLATOR": "explicit-folder"}):
            self.assertEqual(self.run_child(self.new, "まばたき")["MOVIEMAKER_TRANSLATOR"], "explicit-folder")

    def test_same_size_damage_in_fallback_is_not_selected(self):
        old_pack = translator.snapshot_root(self.old)
        p = old_pack / "source.spm"
        p.write_bytes(b"x" * p.stat().st_size)
        with self.assertRaises(video_model_store.ModelStoreError):
            self.run_child(self.new, "まばたき")
        self.assertFalse((self.job / "result.json").exists())

    def test_invalid_current_pack_is_not_hidden_by_valid_old_pack(self):
        current = self.write_pack(self.new) / "source.spm"
        current.write_bytes(b"x" * current.stat().st_size)
        with self.assertRaises(video_model_store.ModelStoreError):
            self.run_child(self.new, "まばたき")
        self.assertFalse((self.job / "result.json").exists())

    def test_missing_both_packs_does_not_invent_a_path(self):
        old_pack = translator.snapshot_root(self.old)
        from shutil import rmtree
        rmtree(old_pack)
        env = self.run_child(self.new, "まばたき")
        self.assertEqual(env["MOVIEMAKER_TRANSLATOR_LOCAL_ONLY"], "1")
        self.assertIsNone(env["MOVIEMAKER_TRANSLATOR"])
