"""日本語の指示の英訳（moviemaker/generate_ai.py）のうち、訳の前後の手入れの細かい決まり。"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from moviemaker import generate_ai


class _FakeTranslator(unittest.TestCase):
    """偽の翻訳モデル。TABLE のとおりに訳し、受け取った原文を received に控える。表に無い原文は、そのまま返す。"""

    TABLE = {}
    EXTRA = ""  # TABLE に無い字で、語彙に入れておく字

    def setUp(self):
        import numpy as np
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        letters = dict.fromkeys("".join((*self.TABLE, *self.TABLE.values(), self.EXTRA)))
        vocab = {t: i for i, t in enumerate(["</s>", "<unk>", "<pad>", *letters])}
        tokens = {i: t for t, i in vocab.items()}
        (folder / "vocab.json").write_text(json.dumps(vocab), encoding="utf8")
        for name in ("source.spm", "target.spm"):
            (folder / name).write_bytes(b"")
        self.received = []

        def session(path, options, providers):
            def run(outputs, feeds):
                if "encoder_hidden_states" not in feeds:
                    self.received.append("".join(tokens[i] for i in feeds["input_ids"][0][:-1]))
                    return [feeds["input_ids"]]
                source = "".join(tokens[i] for i in feeds["encoder_hidden_states"][0][:-1])
                answer, at = self.TABLE.get(source, source), feeds["input_ids"].shape[1] - 1
                logits = np.zeros((1, 1, len(vocab)))
                logits[0, 0, vocab[answer[at]] if at < len(answer) else vocab["</s>"]] = 50
                return [logits]
            return SimpleNamespace(run=run)
        pieces = SimpleNamespace(encode=lambda clause, out_type=str: list(clause), decode="".join)
        fakes = {"onnxruntime": SimpleNamespace(disable_telemetry_events=lambda: None, InferenceSession=session,
                                                SessionOptions=SimpleNamespace),
                 "sentencepiece": SimpleNamespace(SentencePieceProcessor=lambda model_proto: pieces)}
        for patcher in (patch.dict(sys.modules, fakes), patch.object(generate_ai, "stage"),
                        patch.object(generate_ai, "translator_assets", return_value=(folder, folder))):
            patcher.start()
            self.addCleanup(patcher.stop)


class WrittenPronounTest(_FakeTranslator):
    """指示に英語で書いてある I・We・You は、絵に入れたい文字や歌詞。翻訳モデルが補った主語とは分けて残す。"""

    TABLE = {
        "We Are The World と書かれた看板。": "We are The World.",
        "I love you と書いた手紙。": "I love you.",
        "You と書かれたTシャツの少年。": "You and the T-shirt boy.",
        "手を振る。": "I'll wave.",
        "AIのロボットが歩く。": "I see an AI robot walking.",
        "Weekly と書かれた雑誌を読む。": "We read a magazine that says Weekly.",
    }

    def test_pronouns_written_in_english_are_kept(self):
        for text, expected in (("We Are The World と書かれた看板", "We are The World"),
                               ("I love you と書いた手紙", "I love you"),
                               ("You と書かれたTシャツの少年", "You and the T-shirt boy")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)

    def test_pronouns_added_by_the_model_are_still_dropped(self):
        # 英字の語の一部（AI の I、Weekly の We）は、利用者が書いた I・We ではない。
        for text, expected in (("手を振る", "wave"), ("AIのロボットが歩く", "see an AI robot walking"),
                               ("Weekly と書かれた雑誌を読む", "read a magazine that says Weekly")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)


class LongInputTest(_FakeTranslator):
    """区切りの無い長い入力でも、画風の語の書き直しがすぐ終わる。終わらないと、長すぎる指示を断るまでワーカーが止まって見える。"""

    SIZE = 30000
    EXTRA = "abc def猫"

    def cases(self):
        def fill(unit):
            return (unit * (self.SIZE // len(unit) + 1))[:self.SIZE]
        return {"英字の語の連続": fill("abc def "), "英字だけ": "a" * self.SIZE, "英字と空白": fill("a "),
                "英字と空白 2 つ": fill("ab  "), "英字と記号": fill("a'"), "英字と横線": fill("a-b&c "),
                "漢字だけ": "山" * self.SIZE, "カタカナだけ": "カ" * self.SIZE, "長音だけ": "ー" * self.SIZE,
                "漢字と空白": fill("山川 "), "漢字と風": fill("山風"), "英字と風": fill("ab風"), "風だけ": "風" * self.SIZE,
                "調だけ": "調" * self.SIZE, "漢字のあとに英字": "山" * (self.SIZE // 2) + "a" * (self.SIZE // 2)}

    def test_style_rewrite_takes_time_in_proportion_to_the_length(self):
        for name, text in self.cases().items():
            with self.subTest(name):
                started = time.process_time()  # ほかの処理に待たされた時間を含めないよう、CPU 時間で測る
                generate_ai.style_suffix(text)
                self.assertLess(time.process_time() - started, 0.5)

    def test_too_long_instruction_is_refused_quickly(self):
        started = time.process_time()
        with self.assertRaisesRegex(ValueError, "日本語の指示を短くしてください。"):
            generate_ai.translate("abc def " * 2000 + "猫")
        self.assertLess(time.process_time() - started, 1.0)

    def test_long_names_are_still_rewritten(self):
        # X の長さに上限を付けても、長い作品名のあとの「風」は書き直す。
        name = "The Legend of the Seven Golden Mountains and the Silver River of Stars"
        self.assertEqual(generate_ai.style_suffix(f"{name}風の草原"), f"{name} styleの草原")
        self.assertEqual(generate_ai.style_suffix("超巨大宇宙戦艦銀河鉄道大冒険活劇浪漫時代絵巻風の街"), "超巨大宇宙戦艦銀河鉄道大冒険活劇浪漫時代絵巻スタイルの街")


if __name__ == "__main__":
    unittest.main()
