import os
import sys
import unittest

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from moviemaker.chat import chat_failure_message
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    chat_failure_message = None


@unittest.skipIf(chat_failure_message is None, "requires PySide6")
class ChatFailureMessageTest(unittest.TestCase):
    def test_missing_module_points_to_gpu_setup(self):
        message = chat_failure_message("ModuleNotFoundError: No module named 'transformers'")
        self.assertIn("GPU の準備", message)

    def test_offline_points_to_internet(self):
        message = chat_failure_message("requests.exceptions.ConnectionError: Max retries exceeded")
        self.assertIn("インターネット", message)

    def test_memory_error(self):
        self.assertIn("メモリー", chat_failure_message("RuntimeError: CUDA out of memory"))

    def test_unknown_error_points_to_log_not_old_script(self):
        message = chat_failure_message("Traceback: something else")
        self.assertIn("moviemaker.log", message)
        self.assertNotIn("Start-Chat.cmd", message)


if __name__ == "__main__":
    unittest.main()
