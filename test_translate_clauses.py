"""日本語の指示を英訳する前後の、モデルに依らない部分の試験。"""
import math
import tempfile
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from moviemaker import generate_ai, translator_model_store as model, video_model_store as store


class ClauseTest(unittest.TestCase):
    def test_splits_on_japanese_and_ascii_punctuation(self):
        self.assertEqual(generate_ai.split_clauses("夕暮れ、海岸の灯台。大きな波\nanime, 4k"),
                         ["夕暮れ", "海岸の灯台", "大きな波", "anime", "4k"])

    def test_join_drops_sentence_periods_and_empty_parts(self):
        self.assertEqual(generate_ai.join_clauses(["Under the stars.", "", "A green aurora sways. "]),
                         "Under the stars, A green aurora sways")

    def test_setting_words_are_not_sent_to_the_translator(self):
        text = generate_ai._SETTING_WORDS.sub("", "白い船が霧の中に消える10秒の映像。60fps、4 秒")
        self.assertEqual(generate_ai.split_clauses(text), ["白い船が霧の中に消える"])

    def test_translate_uses_glossary_and_keeps_english_without_loading_a_model(self):
        with patch.object(generate_ai, "translator_assets", side_effect=AssertionError("model loaded")):
            self.assertEqual(generate_ai.translate("A red car, cinematic"), "A red car, cinematic")


class BeamSearchTest(unittest.TestCase):
    END = 0

    def test_beam_finds_sequence_that_greedy_misses(self):
        import numpy as np
        # 最初の 1 語だけ見ると 1 が有利だが、文の全体では 2 から始まる列の方が確からしい。
        table = {(): [0.0001, 0.55, 0.4498, 0.0001], (2,): [0.0001, 0.0001, 0.0001, 0.9997],
                 (2, 3): [0.9997, 0.0001, 0.0001, 0.0001]}
        spread = [0.34, 0.33, 0.32, 0.01]  # 1 から始めると、どの続きも確からしさが割れる

        def step(ids):
            return np.log(np.array(table.get(tuple(ids[1:]), spread)))
        self.assertEqual(generate_ai.beam_search(step, 9, self.END, beams=1, limit=5), [1])
        self.assertEqual(generate_ai.beam_search(step, 9, self.END, beams=3, limit=5, length_penalty=0.0), [2, 3])

    def test_stops_at_limit_without_end(self):
        import numpy as np
        self.assertEqual(generate_ai.beam_search(lambda ids: np.log(np.array([1e-9, 1.0])), 9, self.END,
                                                 beams=1, limit=3), [1, 1, 1])


class LegacyPackTest(unittest.TestCase):
    """以前の版が取得した量子化版だけのフォルダーも、取り直すまで使える。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        self.root = model.snapshot_root(self.cache)
        def fixtures(names):
            files = {name: ("fixture:" + name).encode() for name in names}
            return files, tuple(model._Artifact(n, len(d), sha256(d).hexdigest()) for n, d in files.items())
        self.new_files, new = fixtures((*generate_ai._TRANSLATOR_WEIGHTS, *generate_ai._TRANSLATOR_VOCAB))
        self.old_files, old = fixtures((*generate_ai._TRANSLATOR_LEGACY_WEIGHTS, *generate_ai._TRANSLATOR_VOCAB))
        self.addCleanup(patch.stopall)
        patch.object(model, "_FILES", new).start()
        patch.object(model, "_LEGACY_FILES", old).start()

    def _write(self, files):
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def test_legacy_pack_verifies_and_worker_accepts_it(self):
        self._write(self.old_files)
        root = model.verified_root(self.cache)
        with patch.dict("os.environ", {"MOVIEMAKER_TRANSLATOR_LOCAL_ONLY": "1", "MOVIEMAKER_TRANSLATOR": str(root)}):
            self.assertEqual(generate_ai.translator_assets(), (root, root))

    def test_broken_legacy_pack_is_refused(self):
        self._write(self.old_files)
        (self.root / generate_ai._TRANSLATOR_LEGACY_WEIGHTS[0]).write_bytes(b"x")
        with self.assertRaises(store.ModelStoreError):
            model.verified_root(self.cache)

    def test_download_fetches_the_full_precision_weights(self):
        names = [artifact.path for artifact in __import__("importlib").reload(model)._FILES]
        self.assertIn("onnx/encoder_model.onnx", names)
        self.assertIn("onnx/decoder_model.onnx", names)
        self.assertFalse(any("quantized" in name for name in names))
        self.assertTrue(math.isclose(model.TOTAL_BYTES, sum(a.size for a in model._FILES)))


if __name__ == "__main__":
    unittest.main()
