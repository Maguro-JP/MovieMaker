"""Windows の起動用の cmd が、利用者に Python 3.12 を先に入れさせないことを確かめる。"""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parent


class NoPythonPrerequisiteTest(unittest.TestCase):
    def test_start_scripts_find_python_themselves(self):
        for name in ("Start-AI.cmd", "Start-Local.cmd", "Start-Wan22.cmd"):
            text = (ROOT / name).read_text(encoding="utf8")
            self.assertNotIn("py -3.12", text, name)
            self.assertIn('call "%~dp0Find-Python.cmd" || goto failed', text, name)
            # 括弧の中では %PY312% が先に展開されて空になるため、call で読み直す。
            self.assertIn('call "%%PY312%%"', text, name)
            self.assertNotRegex(text, r"(?i)install python|check python", name)

    def test_find_python_falls_back_to_pinned_uv(self):
        text = (ROOT / "Find-Python.cmd").read_text(encoding="utf8")
        self.assertIn("py -3.12", text)
        self.assertRegex(text, r"releases/download/\d+\.\d+\.\d+/uv-x86_64-pc-windows-msvc\.zip")
        self.assertIn("python install 3.12", text)
        self.assertIn("python find --python-preference only-managed 3.12", text)
        self.assertNotIn("setlocal", text.lower())  # 呼び出し元に PY312 を返すため

    def test_worker_message_points_to_in_app_setup(self):
        text = (ROOT / "moviemaker" / "generate_ai.py").read_text(encoding="utf8")
        self.assertNotIn("Start-AI.cmd", text)
        self.assertIn("GPU の準備", text)


if __name__ == "__main__":
    unittest.main()
