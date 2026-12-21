import os, sys, tempfile, unittest
from pathlib import Path
from unittest import mock


class DebugLogTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"MOVIEMAKER_LOG_DIR": self.dir.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.dir.cleanup()

    def test_failed_ai_process_keeps_full_error_in_log(self):
        from moviemaker import ai_movie
        folder = Path(self.dir.name) / "work"
        folder.mkdir()
        code = "import sys; sys.stderr.write('Traceback\\n' + 'x'*2000 + '\\nRealCause: torch DLL'); sys.exit(3)"
        with self.assertRaises(RuntimeError):
            ai_movie.run_process([sys.executable, "-c", code], folder, lambda: None, lambda *a: None)
        text = (Path(self.dir.name) / "moviemaker.log").read_text(encoding="utf-8")
        self.assertIn("終了コード 3", text)
        self.assertIn("Traceback", text)  # 画面に出す 600 文字では切れる先頭も残る
        self.assertIn("RealCause: torch DLL", text)

    def test_child_python_writes_japanese_errors_as_utf8(self):
        from moviemaker import ai_movie, debuglog
        folder = Path(self.dir.name) / "work2"
        folder.mkdir()
        code = "import sys; print('動画の生成に失敗', file=sys.stderr); sys.exit(1)"
        with mock.patch.dict(os.environ, {"PYTHONIOENCODING": "cp932"}):
            with self.assertRaises(RuntimeError) as caught:
                ai_movie.run_process([sys.executable, "-c", code], folder, lambda: None, lambda *a: None)
        self.assertIn("動画の生成に失敗", str(caught.exception))
        self.assertIn("動画の生成に失敗", debuglog.log_file().read_text(encoding="utf-8"))

    def test_uncaught_exception_is_logged_and_unwritable_dir_is_harmless(self):
        from moviemaker import debuglog
        old = sys.excepthook
        try:
            sys.excepthook = lambda *a: None
            debuglog.start("9.9.9")
            try:
                raise ValueError("boom")
            except ValueError:
                sys.excepthook(*sys.exc_info())
        finally:
            sys.excepthook = old
        text = debuglog.log_file().read_text(encoding="utf-8")
        self.assertIn("MovieMaker 9.9.9", text)
        self.assertIn("ValueError: boom", text)
        with mock.patch.dict(os.environ, {"MOVIEMAKER_LOG_DIR": str(debuglog.log_file())}):
            debuglog.write("書けない場所")  # 例外を出さない


if __name__ == "__main__":
    unittest.main()
