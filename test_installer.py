"""インストーラーの、入れる場所の決め方と、それに合わせるアプリの側を確かめる。

インストーラーそのものは Windows でしか動かない。入れ替え、前の版の片付け、管理者でない利用者での導入は、
tools/check_installer_update.ps1 が、本物の Setup で確かめる。
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

from moviemaker import ai_movie, ai_parts, bundled_ai, save_location, startup
from tools import build_ai_python

ROOT = Path(__file__).resolve().parent
SCRIPT = (ROOT / "installer" / "moviemaker.iss").read_text(encoding="utf-8")
LINES = [line for line in SCRIPT.splitlines() if not line.startswith(";")]


def setting(name):
    return next((line.split("=", 1)[1] for line in LINES if line.startswith(name + "=")), None)


class ScriptTest(unittest.TestCase):
    def test_nobody_is_asked_for_the_permission_of_an_administrator(self):
        self.assertEqual(setting("PrivilegesRequired"), "lowest")
        self.assertNotIn("dialog", setting("PrivilegesRequiredOverridesAllowed") or "")
        self.assertEqual(setting("DefaultDirName"), r"{autopf}\{#MyAppName}")

    def test_the_identity_is_the_one_of_the_published_versions(self):
        """変えると、前の版を見つけられず、2 つ残る。"""
        self.assertIn('#define MyAppId "{F0EFC81E-D9EA-4C56-B2D4-B523ED2A65A5}"', LINES)
        self.assertEqual(setting("AppId"), "{{#MyAppId}")

    def test_the_questions_are_only_the_ones_that_are_needed(self):
        self.assertEqual(setting("ShowLanguageDialog"), "no")
        self.assertNotIn("[Tasks]", LINES)

    def test_nothing_of_the_user_is_created_or_deleted(self):
        """ドキュメントに書けない PC で、導入が止まらない。消す命令は、アプリが入れた物の名前だけにする。"""
        code = "\n".join(LINES)
        self.assertNotIn("{userdocs}", code)
        self.assertNotIn("{localappdata}", code)
        self.assertNotIn("[Dirs]", LINES)
        deleted = [re.search(r'Name: "([^"]+)"', line)[1] for line in LINES if line.startswith("Type: ")]
        for name in deleted:
            self.assertRegex(name, r"^\{app\}\\(_internal|ai-python|\.old|\.old-done|models\\installed\.ini)$|MyOtherName\}\.lnk", name)

    def test_the_new_version_must_start_before_the_former_one_is_removed(self):
        body = SCRIPT[SCRIPT.index("procedure RemoveFormer;"):SCRIPT.index("procedure CurStepChanged")]
        self.assertLess(body.index(startup.INSTALLED_CHECK), body.index("'runas'"))

    def test_the_checks_use_the_place_of_the_installer(self):
        text = (ROOT / "tools" / "full_check.ps1").read_text(encoding="utf-8")
        self.assertNotIn("ProgramFiles", text)
        self.assertIn(r"Programs\MovieMaker\MovieMaker.exe", text)
        flow = (ROOT / ".github" / "workflows" / "full-check.yml").read_text(encoding="utf-8")
        self.assertIn("run: ./tools/check_installer_update.ps1", flow)
        self.assertIn("'tools/check_installer_update.ps1'", flow)

    def test_the_longest_path_fits_with_a_long_user_name(self):
        """利用者のフォルダーの名前（20 文字の名前と、同じ名前があったときに Windows が足す PC の名前など）と、更新中の控えを足しても、260 文字に届かない。"""
        place = "C:\\Users\\" + "x" * 40 + r"\AppData\Local\Programs\MovieMaker\.old" + "\\" + bundled_ai.FOLDER + "\\"
        self.assertLess(len(place) + build_ai_python.LONGEST, 260)


class InstalledCheckTest(unittest.TestCase):
    """新しい版が起動できるかを、インストーラーが窓を出さずに聞く。"""

    def ask(self, **modules):
        with mock.patch.object(sys, "argv", ["MovieMaker.exe", startup.INSTALLED_CHECK]), \
                mock.patch.object(startup, "show") as show, mock.patch.object(startup.debuglog, "start") as log, \
                mock.patch.dict(sys.modules, modules):
            code = startup.run()
        show.assert_not_called()
        log.assert_not_called()
        return code

    def test_it_answers_without_opening_anything(self):
        with mock.patch("moviemaker.desktop.main", side_effect=AssertionError("画面は開かない")):
            self.assertEqual(self.ask(), 0)

    def test_a_missing_part_is_an_error(self):
        self.assertNotEqual(self.ask(**{"moviemaker.desktop": None}), 0)


class StartFolderTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(os.chdir, os.getcwd())
        self.documents, self.movies = self.root / "Documents", self.root / "Videos"
        self.movies.mkdir()
        where = save_location.QStandardPaths.StandardLocation
        self.enterContext(mock.patch.object(save_location.QStandardPaths, "writableLocation", side_effect=lambda kind: str(
            {where.DocumentsLocation: self.documents, where.MoviesLocation: self.movies}[kind])))
        self.enterContext(mock.patch.dict(os.environ, LOCALAPPDATA=str(self.root / "local")))

    def test_the_folder_of_the_former_versions_is_used(self):
        self.documents.mkdir()
        self.assertEqual(save_location.start_folder(), self.documents / "MovieMaker")
        self.assertEqual(Path.cwd(), (self.documents / "MovieMaker").resolve())
        self.assertEqual(list((self.documents / "MovieMaker").iterdir()), [])

    def test_the_videos_folder_is_used_when_documents_cannot_be_written(self):
        self.documents.write_text("フォルダーではない")
        self.assertEqual(save_location.start_folder(), self.movies)

    def test_the_app_starts_even_if_no_folder_can_be_written(self):
        with mock.patch.object(save_location, "_writes", return_value=False):
            before = Path.cwd()
            self.assertIsNone(save_location.start_folder())
        self.assertEqual(Path.cwd(), before)


class MovedBundleTest(unittest.TestCase):
    """前の版の一式から作った GPU 用の環境（取得した PyTorch が入っている）を、一式の場所が変わっても使い続ける。"""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.bundle = self.root / "Programs" / "MovieMaker" / "ai-python"
        self.python = bundled_ai.python_in(self.bundle)
        self.python.parent.mkdir(parents=True)
        self.python.write_bytes(b"")
        (self.python.parent / "python3").write_bytes(b"")
        self.former = str(self.python.parent).replace("Programs", "Program Files")
        self.env = self.root / "MovieMaker" / ai_movie.AI_ENVS[0]
        (self.env / "Scripts").mkdir(parents=True)
        (self.env / "Scripts" / "python.exe").write_bytes(b"")
        (self.env / "ready").write_text("OK")
        self.enterContext(mock.patch.dict(os.environ, LOCALAPPDATA=str(self.root)))
        self.find = self.enterContext(mock.patch.object(bundled_ai, "find", return_value=str(self.python)))

    def configure(self, home, version=ai_parts.PYTHON + ".16"):
        self.text = f"home = {home}\ninclude-system-site-packages = false\nversion = {version}\nexecutable = {home}{os.sep}python.exe\n"
        (self.env / "pyvenv.cfg").write_text(self.text, encoding="utf-8")

    def test_the_environment_is_connected_to_the_new_place(self):
        self.configure(self.former)
        self.assertEqual(ai_movie.managed_python(), (str(self.env / "Scripts" / "python.exe"), "gpu"))
        self.assertEqual((self.env / "pyvenv.cfg").read_text(encoding="utf-8"), self.text.replace(self.former, str(self.python.parent)))

    def test_other_environments_are_left_alone(self):
        for home, version in ((self.former, "3.99.1"), (str(self.root / "Python312"), ai_parts.PYTHON + ".1")):
            with self.subTest(home=home, version=version):
                self.configure(home, version)
                self.assertEqual(ai_movie.managed_python(), (str(self.python), "cpu"))
                self.assertEqual((self.env / "pyvenv.cfg").read_text(encoding="utf-8"), self.text)

    def test_nothing_is_changed_without_a_bundle(self):
        self.find.return_value = None
        self.configure(self.former)
        self.assertEqual(ai_movie.managed_python(), (None, None))
        self.assertEqual((self.env / "pyvenv.cfg").read_text(encoding="utf-8"), self.text)


if __name__ == "__main__":
    unittest.main()
