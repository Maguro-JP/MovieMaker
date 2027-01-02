"""Every test module in the repository root must run in the pull request check.

A test file that no workflow lists never runs in CI, so a regression it would
catch slips through unnoticed. This test fails as soon as a new test_*.py is
added without listing it in editor-check.yml.
"""
import os
import pathlib
import re
import unittest

ROOT = pathlib.Path(__file__).resolve().parent
WORKFLOW = ROOT / ".github" / "workflows" / "editor-check.yml"


class CiCoverageTest(unittest.TestCase):
    def test_every_test_module_runs_in_pull_request_check(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        listed = set(re.findall(r"\btest_[a-z0-9_]+", text))
        modules = {p.stem for p in ROOT.glob("test_*.py")}
        missing = sorted(modules - listed)
        self.assertEqual(missing, [], f"editor-check.yml の unittest に足してください: {missing}")

    def test_the_window_opens_without_the_parts_left_out_of_the_exe(self):
        """exe に入れない部品を画面のコードが読むと、手元の試験は通り、配った物だけが起動しない。"""
        import subprocess
        import sys
        left_out = re.findall(r'"(\w+)"', re.search(r"excludes=\[(.*?)\]", (ROOT / "MovieMaker.spec").read_text(encoding="utf-8"), re.S)[1])
        self.assertIn("numpy", left_out)
        code = (f"import sys\nfor name in {left_out!r}: sys.modules[name] = None\n"
                "import moviemaker.desktop, moviemaker.studio, moviemaker.chat, moviemaker.chat_orders, moviemaker.edit_length, moviemaker.edit_targets\n"
                "import moviemaker.freeze, moviemaker.loudness, moviemaker.movie_looks, moviemaker.scene_tone, moviemaker.scene_words, moviemaker.silence, moviemaker.title_card\n")
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                              env={**os.environ, "PYTHONUTF8": "1", "QT_QPA_PLATFORM": "offscreen"})
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[-800:])

    def test_the_runner_reports_failures_and_modules_that_die(self):
        import subprocess
        import sys
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            for name, body in (("test_ok", "pass"), ("test_bad", "self.fail('だめ')"), ("test_dead", "__import__('os')._exit(7)")):
                (pathlib.Path(tmp) / f"{name}.py").write_text(
                    f"import unittest\nclass T(unittest.TestCase):\n    def test_it(self):\n        {body}\n", encoding="utf-8")

            def run(*names):
                done = subprocess.run([sys.executable, str(ROOT / "tools" / "run_tests.py"), *names], cwd=tmp, capture_output=True,
                                      env={**os.environ, "PYTHONUTF8": "1"})
                return done.returncode, done.stdout.decode("utf-8").split("モジュールのうち")[-1]
            self.assertEqual(run("test_ok")[0], 0)
            code, told = run("test_ok", "test_bad", "test_dead", "test_missing")
            self.assertEqual(code, 1)
            self.assertNotIn("test_ok", told)
            for name in ("test_bad（1）", "test_dead（7）", "test_missing（1）"):
                self.assertIn(name, told)
            self.assertEqual(run()[0], 1)  # 一覧が空なら、通ったことにしない

    @unittest.skipIf(os.name == "nt", "Windows では、場所の名前を長くしないために、1 か所に集めない")
    def test_the_runner_leaves_no_temporary_folders(self):
        """試験が消し忘れた一時フォルダーは、動かすたびにたまり、数 GB になって、空きを使い切る。"""
        import subprocess
        import sys
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            place = pathlib.Path(tmp) / "temp"
            place.mkdir()
            (pathlib.Path(tmp) / "test_left.py").write_text(
                "import tempfile, unittest\nclass T(unittest.TestCase):\n    def test_it(self):\n"
                "        print('場所', tempfile.mkdtemp())\n", encoding="utf-8")
            done = subprocess.run([sys.executable, str(ROOT / "tools" / "run_tests.py"), "test_left"], cwd=tmp, capture_output=True,
                                  env={**os.environ, "PYTHONUTF8": "1", "TMPDIR": str(place), "TEMP": str(place), "TMP": str(place)})
            told = done.stdout.decode("utf-8")
            self.assertEqual(done.returncode, 0, told)
            self.assertIn(f"場所 {place}", told)
            self.assertEqual(list(place.iterdir()), [])

    def test_pull_request_paths_cover_all_test_files(self):
        self.assertIn("'test_*.py'", WORKFLOW.read_text(encoding="utf-8"))

    def test_tests_do_not_need_ffmpeg_on_the_path(self):
        """Windows の検査の PC では、ffmpeg は PATH に無く、アプリの部品の中にだけある。

        名前だけで起動する試験は、手元でだけ通る。pipeline.ffmpeg_run で起動するか、PATH に有るかを確かめてから動かす。
        """
        loose = []
        for path in ROOT.glob("test_*.py"):
            text = path.read_text(encoding="utf-8")
            if re.search(r"""(?:run|check_output|check_call|call|Popen)\(\s*\[["']ff(?:mpeg|probe)["']""", text) and not re.search(r"""which\(["']ffmpeg["']\)""", text):
                loose.append(path.name)
        self.assertEqual(sorted(loose), [], f"pipeline.ffmpeg_run で起動してください: {sorted(loose)}")

    def test_tests_of_a_consultation_pin_the_ai_setup_state(self):
        """「相談」も、AI の準備がまだの Windows では、始める代わりに準備を勧める。相談を始める試験は、その試験の中で状態を決める。"""
        loose = []
        for path in ROOT.glob("test_*.py"):
            text = path.read_text(encoding="utf-8")
            pinned = any("needs_setup" in part for part in re.split(r"(?m)^    def ", text) if part.startswith("setUp("))
            for test in re.split(r"(?m)^    def (?=test_)", text)[1:]:
                if re.search(r"(?<!self)\.consult\(\)|ask_button\.click\(", test) and not re.search(r"needs_setup|self\.pc\(|MOVIEMAKER_AI_PYTHON", test) and not pinned:
                    loose.append(f"{path.name}: {test.split('(')[0]}")
        self.assertEqual(sorted(loose), [], f"getting_started.needs_setup を差し替えてください: {sorted(loose)}")

    def test_tests_starting_a_job_from_the_editor_pin_the_ai_setup_state(self):
        """Editor.start_instruction は、AI の準備がまだの Windows では、作成の代わりに準備を勧める。

        試験がこの PC の準備の状態に任せると、Linux では通り、Windows の検査でだけ落ちる。start_instruction を
        呼ぶ試験のファイルは、getting_started.needs_setup を差し替えて、どちらの状態を確かめるかを決める。
        """
        loose = []
        for path in ROOT.glob("test_*.py"):
            text = path.read_text(encoding="utf-8")
            if path.name != pathlib.Path(__file__).name and "start_instruction(" in text and "needs_setup" not in text:
                loose.append(path.name)
        self.assertEqual(sorted(loose), [], f"needs_setup を差し替えてください: {sorted(loose)}")


if __name__ == "__main__":
    unittest.main()
