import os
import unittest
from unittest import mock

from moviemaker import chat_worker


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


if __name__ == "__main__":
    unittest.main()
