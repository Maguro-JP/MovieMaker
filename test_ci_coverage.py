"""Every test module in the repository root must run in the pull request check.

A test file that no workflow lists never runs in CI, so a regression it would
catch slips through unnoticed. This test fails as soon as a new test_*.py is
added without listing it in editor-check.yml.
"""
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

    def test_pull_request_paths_cover_all_test_files(self):
        self.assertIn("'test_*.py'", WORKFLOW.read_text(encoding="utf-8"))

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
