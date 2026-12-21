import errno
import unittest

from moviemaker import generate_ai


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


if __name__ == "__main__":
    unittest.main()
