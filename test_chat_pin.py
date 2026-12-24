import contextlib
import io
import os
import sys
import types
import unittest
from unittest import mock

from moviemaker import chat_worker, story_worker


class ChatPinTest(unittest.TestCase):
    def test_default_model_is_pinned(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MOVIEMAKER_WRITER", None)
            name, pin = chat_worker.model_source()
        self.assertEqual(name, "Qwen/Qwen3-0.6B")
        self.assertEqual(len(pin["revision"]), 40)

    def test_first_download_size_is_defined_with_the_pin(self):
        # 画面に出す「初回の取得量」の元。固定した版のファイルの大きさの合計
        self.assertEqual(chat_worker.DEFAULT_BYTES, sum(chat_worker.DEFAULT_FILES.values()))
        self.assertEqual(chat_worker.DEFAULT_BYTES, 1_519_182_365)
        self.assertEqual(chat_worker.DEFAULT_FILES["model.safetensors"], 1_503_300_328)

    def test_user_model_is_not_pinned(self):
        with mock.patch.dict(os.environ, {"MOVIEMAKER_WRITER": r"C:\models\mine"}):
            self.assertEqual(chat_worker.model_source(), (r"C:\models\mine", {}))

    def test_empty_env_falls_back_to_default(self):
        with mock.patch.dict(os.environ, {"MOVIEMAKER_WRITER": ""}):
            self.assertEqual(chat_worker.model_source()[0], "Qwen/Qwen3-0.6B")

    def scenario_loads(self, writer):
        """短編の脚本が、文章モデルの読み込みに渡す名前と引数。本物の AI のライブラリーは使わない。"""
        class Loaded(Exception):
            """2 つ目の読み込みまで進んだ。"""

        loads = []

        def tokenizer(name, **options):
            loads.append((name, options.get("revision")))

        def model(name, **options):
            loads.append((name, options.get("revision")))
            raise Loaded

        torch = types.SimpleNamespace(set_num_threads=lambda count: None, float32="float32")
        transformers = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=tokenizer),
            AutoModelForCausalLM=types.SimpleNamespace(from_pretrained=model),
            StoppingCriteria=object, StoppingCriteriaList=list)
        # story_worker は moviemaker/ をカレントにして動くので、隣の chat_worker をその名前で読む
        with mock.patch.dict(sys.modules, torch=torch, transformers=transformers, chat_worker=chat_worker), \
                mock.patch.dict(os.environ, {"MOVIEMAKER_WRITER": writer}), \
                contextlib.redirect_stdout(io.StringIO()), self.assertRaises(Loaded):
            story_worker.scenario({"count": 1, "brief": "黒猫が歩く", "output": "unused"})
        return loads

    def test_story_script_uses_the_same_pinned_model(self):
        """B-161: 短編の脚本も、相談と同じ版を読み込む。版が違うと、同じモデルを 2 回取得する。"""
        self.assertEqual(self.scenario_loads(""), [("Qwen/Qwen3-0.6B", chat_worker.DEFAULT_REVISION)] * 2)
        self.assertEqual(self.scenario_loads("own/model"), [("own/model", None)] * 2)


if __name__ == "__main__":
    unittest.main()
