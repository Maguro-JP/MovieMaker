import unittest

from moviemaker.ai_movie import crash_message


class CrashMessageTest(unittest.TestCase):
    def test_windows_access_violation(self):
        self.assertIn("ドライバー", crash_message(3221225477, ""))
        self.assertIn("ドライバー", crash_message(-1073741819, ""))

    def test_killed_for_memory(self):
        self.assertIn("メモリー", crash_message(-9, ""))
        self.assertIn("メモリー", crash_message(1, "torch.OutOfMemoryError: CUDA out of memory"))

    def test_broken_environment(self):
        self.assertIn("GPU の準備", crash_message(1, "ImportError: DLL load failed while importing _C"))

    def test_unknown_crash_is_japanese_with_log_hint(self):
        message = crash_message(1, "Traceback (most recent call last):\n  File x\nKeyError: 'y'")
        self.assertIn("moviemaker.log", message)
        self.assertNotIn("Traceback", message)

    def test_japanese_reason_from_child_is_kept(self):
        message = crash_message(1, "Traceback ...\nValueError: 動画の生成に失敗しました\n")
        self.assertIn("動画の生成に失敗", message)
        self.assertIn("moviemaker.log", message)


if __name__ == "__main__":
    unittest.main()
