"""共有・従来キャッシュを同じ読み込み経路で検証する。"""
import os
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

from moviemaker.ai_provider import DiffusersProvider, ModelLoadError
from moviemaker.model_paths import shared_hub_dir


class ModelPathsTest(unittest.TestCase):
    def test_windows_uses_the_system_drive_and_override(self):
        self.assertEqual(shared_hub_dir({}, windows=True), r"C:\LLM\huggingface")
        self.assertEqual(shared_hub_dir({"SystemDrive": "E:"}, windows=True),
                         r"E:\LLM\huggingface")
        self.assertEqual(shared_hub_dir({"SystemDrive": "E:", "LLM_HOME": r"D:\AI Models"},
                                        windows=True), r"D:\AI Models\huggingface")
        self.assertIsNone(shared_hub_dir({}, windows=False))

    def test_automatic_location_can_preserve_or_switch_the_cache(self):
        preferred = r"C:\LLM\huggingface"
        def run(available, broken=None, local_dir=None):
            probes, loads = [], []
            def snapshot(model_id, **kwargs):
                self.assertTrue(kwargs["local_files_only"])
                cache = kwargs.get("cache_dir")
                probes.append(cache)
                if cache not in available:
                    raise FileNotFoundError("not in this cache")
                return "snapshot"
            def pretrained(model_id, **kwargs):
                cache = kwargs.get("cache_dir")
                loads.append((cache, kwargs["local_files_only"]))
                self.assertTrue(kwargs["use_safetensors"])
                self.assertNotIn("trust_remote_code", kwargs)
                if broken is not None and cache == broken:
                    raise OSError("the snapshot is incomplete")
                pipe = SimpleNamespace()
                pipe.to = lambda device: pipe
                return pipe
            modules = {"torch": SimpleNamespace(float32="fp32"),
                       "diffusers": SimpleNamespace(AutoPipelineForText2Image=SimpleNamespace(
                           from_pretrained=pretrained)),
                       "huggingface_hub": SimpleNamespace(snapshot_download=snapshot)}
            with mock.patch.dict(sys.modules, modules), mock.patch.dict(os.environ), \
                    mock.patch("moviemaker.ai_provider.shared_hub_dir", return_value=preferred):
                DiffusersProvider(model_id=local_dir or "test/model")._pipe("txt2img")
            return probes, loads
        self.assertEqual(run({preferred, None}), ([preferred, None], [(preferred, True)]))
        self.assertEqual(run({None}), ([preferred, None], [(None, True)]))
        self.assertEqual(run({preferred, None}, broken=preferred),
                         ([preferred, None], [(preferred, True), (None, True)]))
        self.assertEqual(run(set()), ([preferred, None], [(preferred, False)]))
        with TemporaryDirectory() as path:
            self.assertEqual(run(set(), local_dir=path), ([], [(None, True)]))
        with self.assertRaises(ModelLoadError):
            run({preferred}, broken=preferred)


if __name__ == "__main__":
    unittest.main()
