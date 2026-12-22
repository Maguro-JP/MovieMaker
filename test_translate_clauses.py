"""日本語の指示を英訳する前後の、モデルに依らない部分の試験。"""
import json
import math
import sys
import tempfile
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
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
        self.assertEqual(generate_ai.content_clauses("白い船が霧の中に消える10秒の映像。60fps、4 秒"),
                         ["白い船が霧の中に消える"])

    def test_setting_words_at_the_edges_of_a_clause_are_removed(self):
        """チャットは「文、空白、秒数」の形で長さを受け取り、文はそのまま翻訳に渡る。"""
        for text, expected in (
                ("夕暮れの海岸に白い波が打ち寄せる 4秒", ["夕暮れの海岸に白い波が打ち寄せる"]),
                ("猫が歩く 4秒 60fps", ["猫が歩く"]),
                ("猫が歩く4秒", ["猫が歩く"]),
                ("猫が歩く4秒60FPS", ["猫が歩く"]),
                ("白い船が霧の中に消える10秒の映像", ["白い船が霧の中に消える"]),
                ("猫が歩く4秒の動画", ["猫が歩く"]),
                ("星空の下で踊る少女\u3000６秒", ["星空の下で踊る少女"]),
                ("雪の降る街を歩く人々 5秒くらい", ["雪の降る街を歩く人々"]),
                ("海辺を走る犬 3秒間", ["海辺を走る犬"]),
                ("湖に映る月2.5秒", ["湖に映る月"]),
                ("花火が夜空に上がる 120フレーム", ["花火が夜空に上がる"]),
                ("猫が歩く 4秒で", ["猫が歩く"]),
                ("4秒 猫が歩く", ["猫が歩く"]),
                ("4秒間の動画 猫が歩く", ["猫が歩く"]),
                ("30fps 花びらが舞う", ["花びらが舞う"]),
                ("4秒の動画で猫が歩く", ["猫が歩く"]),
                ("10秒の映像で花が咲く", ["花が咲く"]),
                ("4秒くらいの動画で猫が歩く", ["猫が歩く"]),
                ("猫が 4秒 歩く", ["猫が 歩く"]),
                ("5秒：少女が微笑む", ["少女が微笑む"]),
                ("少女が微笑む/5秒", ["少女が微笑む"]),
                ("少女が微笑む 5秒・24fps", ["少女が微笑む"]),
                ("3秒・24fps・馬が走る", ["馬が走る"]),
                ("猫が歩く（4秒）", ["猫が歩く"]),
                ("猫が歩く (4秒, 60fps)", ["猫が歩く"]),
                ("a cat walking 4秒", ["a cat walking"]),
                ("猫が歩く, cinematic 60fps", ["猫が歩く", "cinematic"]),
                ("赤い風船が空へ飛ぶ 4秒、青い空 60fps", ["赤い風船が空へ飛ぶ", "青い空"]),
                ("４秒 猫が歩く", ["猫が歩く"]),
                ("猫が歩く\n4秒", ["猫が歩く"]),
                ("猫が歩く 60fps4秒", ["猫が歩く"]),
                ("（猫が歩く 4秒）", ["（猫が歩く ）"]),
                ("猫が歩く 4秒 10秒数える子供", ["猫が歩く 10秒数える子供"]),
                ("約4秒の動画で、猫が歩く", ["猫が歩く"]),
                ("猫が歩く およそ4秒", ["猫が歩く"]),
                ("猫の予約 4秒", ["猫の予約"]),
                ("夕暮れ 4秒", ["夕暮れ"])):
            with self.subTest(text):
                self.assertEqual(generate_ai.content_clauses(text), expected)

    def test_request_words_after_setting_words_are_removed_with_them(self):
        # 「4秒でお願いします」は設定の頼み方で、絵の内容ではない。訳に入ると、秒数が絵の指示として伝わる。
        for text, expected in (
                ("猫が歩く 4秒でお願いします", ["猫が歩く"]),
                ("猫が歩く動画を4秒で作って", ["猫が歩く動画を"]),
                ("猫が歩く4秒の動画を作ってください", ["猫が歩く"]),
                ("夕暮れの海岸、4秒でお願いします", ["夕暮れの海岸"]),
                ("猫が歩く。60fpsにして", ["猫が歩く"]),
                ("猫が歩く、5秒くらいでお願い", ["猫が歩く"]),
                ("猫が歩く 4秒にしてほしいです", ["猫が歩く"]),
                ("5秒の動画をお願いします。猫が歩く", ["猫が歩く"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), expected)
        # 頼む言い方で終わらない物と、数量を受ける語に続く物は、絵の内容として残す。
        for text in ("4秒にして走り出す猫", "深呼吸を10秒して", "残り4秒でお願いします", "10秒お願いした人"):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), [text])

    def test_numbers_that_are_part_of_the_picture_are_kept(self):
        for text in ("10秒数える子供", "5秒で消える花火", "3秒後に爆発する", "1.5倍速で走る車",
                     "24フレーム目でジャンプする", "時計が12時5秒を指している", "60fpsで滑らかに歩く",
                     "タイマーが10秒を表示する", "秒速5センチメートルで落ちる桜", "1秒ごとに色が変わるネオン",
                     "残り10秒のカウントダウン", "最後の3秒で振り向く", "最初の 2秒", "あと5秒", "ラスト3秒",
                     "約10秒のカウントダウン", "毎秒60フレーム", "5秒ほど歩く猫", "時計は12時5秒", "16:9 の画面で猫が歩く"):
            with self.subTest(text):
                self.assertEqual(generate_ai.content_clauses(text), [text])
        self.assertEqual(generate_ai.content_clauses("カウントダウン、残り10秒"), ["カウントダウン", "残り10秒"])
        self.assertEqual(generate_ai.content_clauses("10秒数える子供 4秒"), ["10秒数える子供"])

    def test_clause_without_content_is_skipped(self):
        for text in ("4秒", "4秒の動画で", "60fps、4 秒", "120フレーム", "4秒 60fps", "約4秒", "（4秒）", "🌸、4秒"):
            with self.subTest(text):
                self.assertEqual(generate_ai.content_clauses(text), [])

    def test_numbers_and_abbreviations_are_not_split(self):
        for text in ("1.5倍速で走る車", "1．5倍速で走る車", "1,000人の行進", "Mt. Fuji と桜"):
            with self.subTest(text):
                self.assertEqual(generate_ai.split_clauses(text), [text])
        self.assertEqual(generate_ai.split_clauses("女性が歩く...ゆっくりと.終わり"), ["女性が歩く", "ゆっくりと", "終わり"])
        self.assertEqual(generate_ai.split_clauses("猫が歩く, cinematic lighting. Slow"),
                         ["猫が歩く", "cinematic lighting. Slow"])

    def test_translate_uses_glossary_and_keeps_english_without_loading_a_model(self):
        with patch.object(generate_ai, "translator_assets", side_effect=AssertionError("model loaded")):
            self.assertEqual(generate_ai.translate("A red car, cinematic"), "A red car, cinematic")


class _FakePieces:
    """1 文字を 1 ピースとして扱う、SentencePiece の代わり。"""

    def encode(self, clause, out_type=str):
        return ["▁", *clause]

    def decode(self, pieces):
        return "".join(pieces)


class TranslateTest(unittest.TestCase):
    """本物の translate を、翻訳モデルの読み込みだけ偽物にして動かす。

    偽の翻訳モデルは、受け取ったピースの列をそのまま訳として返す。
    """

    def setUp(self):
        import numpy as np
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        known = "▁桜ロボットが踊る猫歩く犬走滑らかにを秒数え子供時計指しているフレーム目でジャンプする倍速車fps0123456789.夕暮れ"
        vocab = {t: i for i, t in enumerate(["</s>", "<unk>", "<pad>", *dict.fromkeys(known)])}
        (folder / "vocab.json").write_text(json.dumps(vocab), encoding="utf8")
        for name in ("source.spm", "target.spm"):
            (folder / name).write_bytes(b"")
        self.sessions = []

        def session(path, options, providers):
            self.sessions.append(Path(path).name)

            def run(outputs, feeds):
                if "encoder_hidden_states" not in feeds:
                    return [feeds["input_ids"]]
                logits = np.zeros((1, 1, len(vocab)))
                source, at = feeds["encoder_hidden_states"][0], feeds["input_ids"].shape[1] - 1
                logits[0, 0, source[min(at, len(source) - 1)]] = 50
                return [logits]
            return SimpleNamespace(run=run)
        fakes = {"onnxruntime": SimpleNamespace(disable_telemetry_events=lambda: None, InferenceSession=session,
                                                SessionOptions=SimpleNamespace),
                 "sentencepiece": SimpleNamespace(SentencePieceProcessor=lambda model_proto: _FakePieces())}
        for patcher in (patch.dict(sys.modules, fakes), patch.object(generate_ai, "stage"),
                        patch.object(generate_ai, "translator_assets", return_value=(folder, folder))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def translate(self, text):
        return generate_ai.translate(text).replace("▁", "")

    def test_clause_made_only_of_setting_words_is_dropped(self):
        for text in ("4秒の動画で、猫が歩く", "4秒で、猫が歩く", "4秒くらい、猫が歩く", "2.5秒、猫が歩く",
                     "30fps・4秒間の映像で、猫が歩く", "猫が歩く。60FPS、4 秒"):
            with self.subTest(text):
                self.assertEqual(self.translate(text), "猫が歩く")

    def test_setting_words_beside_the_content_are_not_translated(self):
        for text in ("猫が歩く 4秒", "猫が歩く 4秒 60fps", "猫が歩く4秒", "猫が歩く4秒の動画", "4秒 猫が歩く",
                     "4秒の動画で猫が歩く", "猫が歩く/4秒", "猫が歩く。4秒で。", "猫が歩く（4秒）"):
            with self.subTest(text):
                self.assertEqual(self.translate(text), "猫が歩く")

    def test_only_setting_words_cannot_be_translated(self):
        for text in ("4秒", "4秒の動画で、", "🌸、60fps 4秒"):
            with self.subTest(text), self.assertRaises(ValueError):
                self.translate(text)

    def test_setting_words_inside_a_clause_are_kept(self):
        for text in ("10秒数える子供", "24フレーム目でジャンプする", "時計が12時5秒を指している", "60fpsで滑らかに歩く"):
            with self.subTest(text):
                self.assertEqual(self.translate(text), text)

    def test_decimal_reaches_the_model_in_one_piece(self):
        self.assertEqual(self.translate("1.5倍速で走る車"), "1.5倍速で走る車")

    def test_emoji_does_not_change_the_translation(self):
        for text, plain in (("桜🌸", "桜"), ("☀️桜", "桜"), ("ロボットが踊る🤖✨", "ロボットが踊る"), ("夕暮れ✨", "夕暮れ")):
            with self.subTest(text):
                self.assertEqual(self.translate(text), self.translate(plain))

    def test_clause_that_becomes_empty_is_skipped(self):
        self.assertEqual(self.translate("桜、🌸"), "桜")
        self.assertEqual(self.translate("🌸✨、桜"), "桜")
        self.assertEqual(self.translate("桜、鬱"), "桜")  # 語彙に無い字だけの句

    def test_model_is_loaded_once_per_process(self):
        self.translate("桜")
        self.translate("猫が歩く")
        self.assertEqual(len(self.sessions), 2)  # エンコーダーとデコーダーを 1 回ずつ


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
