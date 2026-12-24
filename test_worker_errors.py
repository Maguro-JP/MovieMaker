import errno
import unittest
import unittest.mock

from moviemaker import generate_ai, light_model


class LocalEntryNotFoundError(Exception):
    pass


class ConnectionError(Exception):
    pass


class WorkerErrorTest(unittest.TestCase):
    def test_offline_download_is_japanese(self):
        message = generate_ai.friendly_error(LocalEntryNotFoundError("Cannot find the requested files"))
        self.assertIn("インターネット", message)

    def test_wrapped_network_error_is_found(self):
        try:
            try:
                raise ConnectionError("Max retries exceeded")
            except ConnectionError as inner:
                raise ValueError("load failed") from inner
        except ValueError as outer:
            self.assertIn("ダウンロード", generate_ai.friendly_error(outer))

    def test_disk_full_is_japanese(self):
        message = generate_ai.friendly_error(OSError(errno.ENOSPC, "No space left on device"))
        self.assertIn("ディスクの空き", message)

    def test_out_of_memory_still_reported(self):
        self.assertIn("メモリー", generate_ai.friendly_error(RuntimeError("CUDA out of memory")))

    def test_other_errors_fall_through(self):
        self.assertIsNone(generate_ai.friendly_error(ValueError("LTX の出力サイズが違います")))

    def test_a_missing_part_wrapped_by_another_error_points_to_the_setup(self):
        for cause in (ModuleNotFoundError("No module named 'accelerate'"), ImportError("DLL load failed while importing _C"),
                      SyntaxError("source code string cannot contain null bytes")):
            error = RuntimeError("Failed to import diffusers.pipelines")
            error.__cause__ = cause
            with self.subTest(cause=cause):
                self.assertIn("AI の準備", generate_ai.friendly_error(error))

    def test_a_model_that_cannot_be_read_is_told_to_the_app(self):
        import json
        SafetensorError = type("SafetensorError", (Exception,), {})
        InvalidProtobuf = type("InvalidProtobuf", (Exception,), {})
        wrapped = OSError("Unable to load weights from checkpoint file")
        wrapped.__cause__ = SafetensorError("invalid JSON in header")
        for error, told in ((SafetensorError("Error while deserializing header"), True), (wrapped, True),
                            (InvalidProtobuf("Protobuf parsing failed."), True),
                            (json.JSONDecodeError("Expecting value", "", 0), True),
                            (ValueError(generate_ai.BLACK), True), (ValueError(generate_ai.UNTRANSLATED), True),
                            (light_model.Damaged("モデルに無い重みです: a"), True),
                            (ValueError("LTX の出力サイズが違います"), False),
                            (RuntimeError("CUDA out of memory"), False),
                            (OSError(errno.ENOSPC, "No space left on device"), False)):
            with self.subTest(error=error), unittest.mock.patch.object(generate_ai, "stage") as stage:
                generate_ai.tell_broken(error)
                self.assertEqual(stage.called, told)

    def test_every_unexplained_failure_is_told_whatever_its_words(self):
        """読み込む部品（tokenizers、transformers、sentencepiece）が、同じ大きさのまま壊れたファイルで、実際に出す失敗。"""
        crc = OSError(errno.EACCES, "データ エラー (巡回冗長検査 (CRC) エラーです。)")
        for error in (Exception("expected value at line 1 column 1"),
                      Exception("control character (\\u0000-\\u001F) found while parsing a string at line 39 column 161885"),
                      Exception("stream did not contain valid UTF-8"),
                      AttributeError("'bool' object has no attribute '__module__'"),
                      RuntimeError("INTERNAL: src/sentencepiece_processor.cc(109) [model_proto->ParseFromArray(serialized.data(), serialized.size())] "),
                      KeyError("</s>"), crc):
            with self.subTest(error=error), unittest.mock.patch.object(generate_ai, "stage") as stage:
                generate_ai.tell_broken(error)
                stage.assert_called_once_with(generate_ai.MODEL_BROKEN, "")

    def test_failures_with_a_known_reason_do_not_blame_the_model(self):
        """照合は数 GB を読むので、原因の分かっている失敗では始めない。"""
        ConnectTimeout = type("ConnectTimeout", (Exception,), {})
        for error in (MemoryError(), RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1 bytes."),
                      ConnectTimeout("timed out"), ImportError("DLL load failed while importing _C"),
                      ValueError("絵の内容が書かれていません。")):
            with self.subTest(error=error), unittest.mock.patch.object(generate_ai, "stage") as stage:
                generate_ai.tell_broken(error)
                stage.assert_not_called()


if __name__ == "__main__":
    unittest.main()
