"""Windows の起動用の cmd が、利用者に Python 3.12 を先に入れさせないことを確かめる。"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
FOR_F = re.compile(r'(?i)\bfor\s+/f\s+(?:"(?P<options>[^"]*)"\s+)?%%\S\s+in\s+\((?P<set>.*)\)\s+do\b')

# py ランチャーと uv.exe の代わり。batch から call なしで .cmd を呼ぶと戻ってこないため、
# 本物と同じ .exe にする。引数が違うときは終了コード 1 を返す。
FAKE_TOOL = r"""
class FakeTool {
    static int Main(string[] args) {
        switch (string.Join("|", args)) {
            case "-3.12|-c|":
            case "python|install|3.12":
                return 0;
            case "-3.12|-c|import sys; print(sys.executable)":
                System.Console.WriteLine(@"C:\Fake Launcher\python.exe");
                return 0;
            case "python|find|--python-preference|only-managed|3.12":
                System.Console.WriteLine(@"C:\Fake Managed\python.exe");
                return 0;
        }
        return 1;
    }
}
"""


def bare_for_f_commands(text):
    """コマンドとして実行されない書き方の for /f の集合を返す。

    引用符が無い集合はファイルの一覧として読まれる。1 語だけの集合は、
    ファイル名や文字列を読む正しい使い方なので除く。
    """
    found = []
    for line in text.splitlines():
        if line.lstrip().lower().startswith(("rem ", "::")) or not re.search(r"(?i)\bfor\s+/f\b", line):
            continue
        match = FOR_F.search(line)
        if not match:
            found.append(line.strip())  # 読み取れない書き方は見逃さない
            continue
        body = match["set"].strip()
        quote = "`" if "usebackq" in (match["options"] or "").lower() else "'"
        is_command = len(body) > 2 and body[0] == body[-1] == quote
        if not is_command and not re.fullmatch(r'"[^"]*"|[^\s"]+', body):
            found.append(body)
    return found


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

    def test_for_f_commands_are_quoted(self):
        # 検査そのものが、誤りと正しい書き方を見分けることを先に確かめる。
        self.assertEqual(bare_for_f_commands('for /f "delims=" %%p in (py -c "x()") do set "A=%%p"'), ['py -c "x()"'])
        self.assertEqual(bare_for_f_commands('for /f "delims=" %%p in (`py -V`) do set "A=%%p"'), ["`py -V`"])
        self.assertEqual(bare_for_f_commands("for /f %%p in ('py -V') do set A=%%p"), [])
        self.assertEqual(bare_for_f_commands('for /f "usebackq" %%p in (`"a b.exe" -V`) do set A=%%p'), [])
        self.assertEqual(bare_for_f_commands("for /f %%p in (list.txt) do set A=%%p"), [])
        scripts = sorted(ROOT.glob("*.cmd"))
        self.assertIn(ROOT / "Find-Python.cmd", scripts)
        for script in scripts:
            with self.subTest(script=script.name):
                self.assertEqual(bare_for_f_commands(script.read_text(encoding="utf8")), [])

    @unittest.skipUnless(os.name == "nt", "cmd.exe は Windows にだけある")
    def test_find_python_sets_py312_in_cmd(self):
        windows = Path(os.environ["SystemRoot"])
        compilers = sorted((windows / "Microsoft.NET").glob("Framework*/v4*/csc.exe"))
        self.assertTrue(compilers, "偽の py.exe を作る csc.exe がありません")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "fake.cs").write_text(FAKE_TOOL, encoding="utf8")
            subprocess.run([str(compilers[-1]), "/nologo", "/out:fake.exe", "fake.cs"],
                           cwd=root, check=True, timeout=120)
            launcher = root / "launcher"
            launcher.mkdir()
            shutil.copy(root / "fake.exe", launcher / "py.exe")
            local = root / "Local Data"  # 空白を含む場所でも uv.exe を呼べること
            (local / "MovieMaker" / "uv").mkdir(parents=True)
            shutil.copy(root / "fake.exe", local / "MovieMaker" / "uv" / "uv.exe")
            empty = root / "empty"
            empty.mkdir()
            (root / "run.cmd").write_text(
                '@echo off\ncall "%FIND_PYTHON%" || exit /b 1\necho [%PY312%]\n', encoding="ascii")
            for path, expected in ((launcher, r"[C:\Fake Launcher\python.exe]"),
                                   (empty, r"[C:\Fake Managed\python.exe]")):
                with self.subTest(expected=expected):
                    # 本物の py は PATH に残さない。System32 は for /f が cmd.exe を呼ぶために残す。
                    # 偽の uv.exe を先に置いてあるので、curl.exe での取得には進まない。
                    env = {**os.environ, "PATH": f"{path};{windows / 'System32'}", "LOCALAPPDATA": str(local),
                           "FIND_PYTHON": str(ROOT / "Find-Python.cmd")}
                    result = subprocess.run([os.environ["COMSPEC"], "/d", "/c", "run.cmd"], cwd=root, env=env,
                                            capture_output=True, text=True, errors="replace", timeout=60)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(result.stdout.strip().splitlines()[-1:], [expected], result.stderr)

    def test_worker_message_points_to_in_app_setup(self):
        text = (ROOT / "moviemaker" / "generate_ai.py").read_text(encoding="utf8")
        self.assertNotIn("Start-AI.cmd", text)
        self.assertIn("AI の準備", text)


if __name__ == "__main__":
    unittest.main()
