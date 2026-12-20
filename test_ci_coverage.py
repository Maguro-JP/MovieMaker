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


if __name__ == "__main__":
    unittest.main()
