"""版の表記が、どこでも同じ値になっていること。"""
import re
import unittest
from pathlib import Path

import moviemaker

ROOT = Path(__file__).resolve().parent


class VersionTest(unittest.TestCase):
    def setUp(self):
        self.version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()

    def test_version_file_is_three_numbers(self):
        self.assertRegex(self.version, r"^\d+\.\d+\.\d+$")

    def test_package_version_matches_the_version_file(self):
        """リリースのワークフローは、この 2 つが違うと止まる。PR の検査の段階で気付けるようにする。"""
        self.assertEqual(moviemaker.__version__, self.version)

    def test_readme_names_the_same_version(self):
        """README の「現在の版」は、版を上げるたびに古いまま残りやすい。VERSION と同じ値にする。"""
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"現在の版は (\S+) です", readme), [self.version])


if __name__ == "__main__":
    unittest.main()
