import ast
import unittest
from pathlib import Path

from moviemaker import ltx_model_store, ltx_video


class LtxPinTest(unittest.TestCase):
    def test_hub_source_matches_managed_store(self):
        self.assertEqual(ltx_video.HUB_REPOSITORY, ltx_model_store.REPOSITORY)
        self.assertEqual(ltx_video.HUB_REVISION, ltx_model_store.REVISION)

    def test_from_pretrained_never_uses_unpinned_repo(self):
        source = Path(ltx_video.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)}
        self.assertNotIn("Lightricks/LTX-Video", literals)
        self.assertIn('"revision": HUB_REVISION', source)


if __name__ == "__main__":
    unittest.main()
