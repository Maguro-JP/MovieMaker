import errno
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from moviemaker import ai_movie
from moviemaker.ai_movie import crash_message


class CrashMessageTest(unittest.TestCase):
    def test_windows_access_violation(self):
        self.assertIn("ドライバー", crash_message(3221225477, ""))
        self.assertIn("ドライバー", crash_message(-1073741819, ""))

    def test_killed_for_memory(self):
        self.assertIn("メモリー", crash_message(-9, ""))
        self.assertIn("メモリー", crash_message(1, "torch.OutOfMemoryError: CUDA out of memory"))

    def test_broken_environment(self):
        self.assertIn("AI の準備", crash_message(1, "ImportError: DLL load failed while importing _C"))

    def test_a_python_that_cannot_start_points_to_the_setup(self):
        for code, text in ((103, "No Python at '\"C:\\Python312\\python.exe'"), (0xC0000135, ""), (-1073741515, ""),
                           (106, "error: uv trampoline failed to canonicalize script path"),
                           (1, "Fatal Python error: init_fs_encoding: failed to get the Python codec")):
            with self.subTest(code=code):
                self.assertIn("AI の準備", crash_message(code, text))

    def test_an_ai_python_that_windows_refuses_to_start_points_to_the_setup(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch("moviemaker.ai_movie.subprocess.Popen", side_effect=OSError(8, "Exec format error")), \
                self.assertRaises(RuntimeError) as caught:
            ai_movie.run_process(["python.exe"], Path(folder), lambda: None, lambda *_: None, {"engine": "rife_check"})
        self.assertIn("AI の準備", str(caught.exception))
        self.assertNotIn("Exec format", str(caught.exception))

    def test_a_full_disk_is_told_even_when_the_worker_could_not_write_why(self):
        child = "import sys; sys.stdin.read(); sys.exit(1)"
        for free, expected in ((0, True), (10**12, False)):
            with self.subTest(free=free), tempfile.TemporaryDirectory() as folder, \
                    patch("moviemaker.ai_movie.shutil.disk_usage", return_value=SimpleNamespace(free=free)), \
                    patch("moviemaker.debuglog.write"), self.assertRaises(RuntimeError) as caught:
                ai_movie.run_process([sys.executable, "-c", child], Path(folder), lambda: None, lambda *_: None,
                                     {"engine": "rife_check"})
            self.assertEqual("空き" in str(caught.exception), expected)
            if expected:
                self.assertIn(folder, str(caught.exception))

    def test_a_full_disk_at_the_start_is_told_in_japanese(self):
        request = SimpleNamespace(source=None, engine="turbo", seconds=1, density=1)
        with patch("moviemaker.ai_movie.tempfile.TemporaryDirectory", side_effect=OSError(errno.ENOSPC, "No space left on device")), \
                patch("moviemaker.debuglog.write"), self.assertRaises(ValueError) as caught:
            ai_movie.generate(request, "a.mp4", lambda: None, lambda *_: None)
        self.assertIn("空きを作って", str(caught.exception))
        self.assertNotIn("No space", str(caught.exception))

    def test_ffmpeg_stopped_by_a_full_disk_is_told_in_japanese(self):
        self.assertIn("空き", crash_message(1, "av_interleaved_write_frame(): No space left on device"))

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
