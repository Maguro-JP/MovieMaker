"""アプリのアイコンが、窓、exe、インストーラーのどれにも付くこと。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import unittest

from PIL import Image

from moviemaker.desktop import create_application

ROOT = Path(__file__).resolve().parent
ICON = ROOT / "moviemaker" / "icon" / "moviemaker.ico"


class IconTest(unittest.TestCase):
    def test_every_size_windows_shows_is_in_the_file(self):
        with Image.open(ICON) as icon:
            self.assertLessEqual({(s, s) for s in (16, 24, 32, 48, 256)}, icon.info["sizes"])

    def test_the_windows_of_the_app_have_it(self):
        icon = create_application().windowIcon()
        self.assertFalse(icon.isNull())
        self.assertFalse(icon.pixmap(32, 32).isNull())

    def test_the_exe_and_the_installer_have_it(self):
        spec = (ROOT / "MovieMaker.spec").read_text(encoding="utf-8")
        self.assertIn('icon="moviemaker/icon/moviemaker.ico"', spec)
        self.assertIn('("moviemaker/icon/moviemaker.ico", "moviemaker/icon")', spec)
        script = (ROOT / "installer" / "moviemaker.iss").read_text(encoding="utf-8")
        self.assertIn("\nSetupIconFile=..\\moviemaker\\icon\\moviemaker.ico\n", script)


if __name__ == "__main__":
    unittest.main()
