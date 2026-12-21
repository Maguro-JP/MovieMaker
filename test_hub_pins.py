import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from moviemaker import generate_ai, translator_model_store


class HubPinTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

        def snapshot_download(repo, **kwargs):
            self.calls.append((repo, kwargs))
            if kwargs.get("local_files_only"):
                raise FileNotFoundError(repo)
            return str(self.root)

        hub = types.ModuleType("huggingface_hub")
        hub.snapshot_download = snapshot_download
        patcher = mock.patch.dict(sys.modules, {"huggingface_hub": hub})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_every_hub_download_names_a_revision(self):
        for repo in generate_ai.HUB_REVISIONS:
            self.calls.clear()
            generate_ai.model_dir(repo, ["a.json"])
            self.assertEqual(len(self.calls), 2)
            for _, kwargs in self.calls:
                self.assertEqual(kwargs["revision"], generate_ai.HUB_REVISIONS[repo])

    def test_turbo_and_translators_are_pinned(self):
        self.assertIn(generate_ai.TURBO, generate_ai.HUB_REVISIONS)
        self.assertIn("Helsinki-NLP/opus-mt-ja-en", generate_ai.HUB_REVISIONS)
        self.assertEqual(generate_ai.HUB_REVISIONS["Xenova/opus-mt-ja-en"],
                         translator_model_store.REVISION)


if __name__ == "__main__":
    unittest.main()


class WanPinTest(unittest.TestCase):
    def test_wan_and_vace_match_managed_stores(self):
        from moviemaker import vace_model_store as store, wan21_model_store
        self.assertEqual(generate_ai.HUB_REVISIONS[generate_ai.WAN], wan21_model_store.REVISION)
        self.assertEqual(wan21_model_store.REPOSITORY, generate_ai.WAN)
        self.assertEqual(store.REPOSITORY, generate_ai.VACE)
        self.assertEqual(generate_ai.HUB_REVISIONS[generate_ai.VACE], store.REVISION)

    def test_from_pretrained_passes_revision(self):
        source = Path(generate_ai.__file__).read_text(encoding="utf-8")
        self.assertIn('local["revision"] = HUB_REVISIONS[model]', source)
