"""インストーラーの、入れる場所の決め方と、それに合わせるアプリの側を確かめる。

インストーラーそのものは Windows でしか動かない。入れ替え、前の版の片付け、管理者でない利用者での導入は、
tools/check_installer_update.ps1 が、本物の Setup で確かめる。
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from PySide6.QtCore import QSettings

from moviemaker import ai_movie, ai_parts, bundled_ai, bundled_models, desktop, save_location, startup
from tools import build_ai_python

ROOT = Path(__file__).resolve().parent
SCRIPT = (ROOT / "installer" / "moviemaker.iss").read_text(encoding="utf-8")
LINES = [line for line in SCRIPT.splitlines() if not line.startswith(";")]


def setting(name):
    return next((line.split("=", 1)[1] for line in LINES if line.startswith(name + "=")), None)


def defined(name):
    return next(line.split('"')[1] for line in LINES if line.startswith(f"#define {name} "))


def body(name):
    """[Code] の中の関数 name の中身。注釈は除く。"""
    found = re.search(rf"(?ms)^(?:procedure|function) {name}\b.*?^end;", SCRIPT)
    return re.sub(r"(?s)\{ .*?\}", "", found[0])


def in_order(text, *words):
    """words が text の中に、この順で全部あるか。"""
    at = 0
    for word in words:
        at = text.find(word, at)
        if at < 0:
            return False
        at += len(word)
    return True


class ScriptTest(unittest.TestCase):
    def test_adopted_icon_is_packaged_and_used_by_setup_and_shortcuts(self):
        import struct
        icon = ROOT / "moviemaker/app-icon.ico"
        png = ROOT / "moviemaker/app-icon.png"
        raw = icon.read_bytes()
        self.assertEqual(struct.unpack_from("<HHH", raw), (0, 1, 7))
        sizes = set()
        for i in range(7):
            w, h, _, _, planes, bits, length, offset = struct.unpack_from("<BBBBHHII", raw, 6 + 16 * i)
            sizes.add((w or 256, h or 256))
            self.assertEqual((planes, bits), (0, 32))
            self.assertLessEqual(offset + length, len(raw))
            self.assertEqual(raw[offset:offset + 8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(sizes, {(n, n) for n in (16, 24, 32, 48, 64, 128, 256)})
        self.assertEqual(struct.unpack_from(">II", png.read_bytes(), 16), (1024, 1024))
        spec = (ROOT / "MovieMaker.spec").read_text(encoding="utf-8")
        self.assertIn('("moviemaker/app-icon.png", "moviemaker")', spec)
        self.assertIn('icon="moviemaker/app-icon.ico"', spec)
        self.assertEqual(setting("SetupIconFile"), r"..\moviemaker\app-icon.ico")
        self.assertEqual(setting("UninstallDisplayIcon"), r"{app}\{#MyAppExeName}")
        self.assertIn(r"Parameters, Place, Place + '\MovieMaker.exe', 0", body("PutIcon"))
        update = (ROOT / "tools/check_installer_update.ps1").read_text(encoding="utf-8-sig")
        self.assertIn(r'Copy-Item "moviemaker\app-icon.ico" "$broken\moviemaker"', update)

    def test_nobody_is_asked_for_the_permission_of_an_administrator(self):
        self.assertEqual(setting("PrivilegesRequired"), "lowest")
        self.assertNotIn("dialog", setting("PrivilegesRequiredOverridesAllowed") or "")
        self.assertEqual(setting("DefaultDirName"), r"{code:ProgramsPlace}\{#MyAppName}")
        self.assertTrue(in_order(body("ProgramsPlace"), "try", "ExpandConstant('{autopf}')", "SaveStringToFile(Result", "RaiseException(",
                                 "except", r"GetEnv('USERPROFILE') + '\AppData\Local\Programs'"))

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
            self.assertRegex(name, r"^\{app\}\\(_internal|ai-python|\{#OldName\}|\{#DoneName\}(\{code:SetAside\})?|models\\installed\.ini)$|^\{code:ShellPlace\|auto(desktop|programs)\}\\\{#(MyAppName|MyOtherName|SetupIcon)\}\.lnk$", name)

    def test_a_place_of_windows_that_cannot_be_read_does_not_stop_the_installation(self):
        """つながらない共有フォルダーを指すデスクトップの定数を、[Code] の外で使うと、導入が始まる前に止まる。"""
        sections = "\n".join(LINES).split("[Code]", 1)[0]
        self.assertNotIn("[Icons]", LINES)
        self.assertEqual(re.findall(r"\{(?:auto|user|common|local|group)\w*\}", sections), [])
        self.assertEqual(re.findall(r"ExpandConstant\('\{((?!app|tmp)\w+)\}", SCRIPT), ["autopf"])
        self.assertTrue(in_order(body("ShellPlace"), "try", "ExpandConstant('{' + Name + '}')", "except", "ExpandConstant('{app}')"))
        self.assertTrue(in_order(body("PutIcon"), "if Folder <> ExpandConstant('{app}') then", "try", "CreateShellLink(", "except"))

    def test_the_place_of_the_app_is_told_when_no_icon_was_made(self):
        self.assertTrue(in_order(body("PutIcons"), "Made := PutIcon(Programs", "if PutIcon(Desktop", "Made := True;",
                                 "if not Made then", "Ask(", r"Place + '\MovieMaker.exe'"))
        self.assertTrue(in_order(body("CurStepChanged"), "RemoveFormer;", "PutIcons;"))

    def test_the_folder_of_models_is_never_handled_as_a_whole(self):
        """入れる先に、利用者のモデルの置き場（models）があることがある。扱うのは、インストーラーが入れる名前だけにする。"""
        names = re.findall(r"Result := '([^']+)'", body("PartName"))
        self.assertEqual(names, ["_internal", "MovieMaker.exe", "ai-python"] + [
            "models\\" + name for name in (bundled_models.TRANSLATOR, bundled_models.RIFE,
                                           bundled_models.SHARPEN, bundled_models.INSTALLED)])
        self.assertIn(f"Parts = {len(names)};", SCRIPT)

    def test_only_what_the_installer_put_is_moved_or_deleted(self):
        owned = body("Owned")
        self.assertTrue(in_order(owned, "Index < 2", "AppIsIn(Folder)", "Index = 2", r"\ai-python\bundle.json", r"\models\installed.ini"))
        self.assertTrue(in_order(body("MoveAside"), "if Owned(Place, I) then", "RenameFile("))
        self.assertTrue(in_order(body("PartsMB"), "if Owned(Folder, I) or DirExists(", "FolderSize("))
        self.assertTrue(in_order(body("MoveFormer"), "if not HasParts(Place) then", "Exit;", "if MoveAside then", "DropAside;"))
        self.assertNotIn("PartName(I)", body("MoveFormer"))  # 消すのは、控えへ移した自分の物だけ
        self.assertTrue(in_order(body("PrepareToInstall"), "Result := Blocked("))
        self.assertTrue(in_order(body("Blocked"), "InTheWay(Folder)", "Short(Folder, 0) and Short(Folder, PartsMB(Folder) + FormerMB(Folder))", "NoRoomMessage(Folder)"))
        self.assertTrue(in_order(body("InTheWay"), r"HasFiles(Folder + '\_internal') and not AppIsIn(Folder)",
                                 r"HasFiles(Folder + '\ai-python') and not Owned(Folder, 2)"))

    def test_a_failure_brings_the_former_version_back(self):
        """文だけの確認。本物の Setup での動きは、check_installer_update.ps1 が見る。"""
        self.assertIn('{code:SetAside}"', "\n".join(LINES))
        self.assertTrue(in_order(body("SetAside"), "if Installing then", "MoveFormer;"))
        self.assertTrue(in_order(body("MoveFormer"), r"if DirExists(Place + '\{#OldName}') then", "RestoreFormer;",
                                 "if MoveAside then", "Aside := not Short(Place, 0);", "RestoreFormer;", "Abort;"))
        self.assertTrue(in_order(body("DeinitializeSetup"), "if Aside then", "RestoreFormer;"))
        self.assertTrue(in_order(body("CurStepChanged"), "Installing := True;", "if Aside then", "Aside := False;", "DropAside;"))
        self.assertTrue(in_order(body("DropAside"), r"RenameFile(Place + '\{#OldName}', Place + '\{#DoneName}')", "Remove("))

    def test_the_former_version_elsewhere_makes_room_only_with_a_permission(self):
        """前の版と新しい版の両方を置けない PC でも、更新できる。断られたら、何も置かず、何も消さずに終わる。"""
        move = body("MoveFormer")
        self.assertTrue(in_order(move, "if Short(Place, 0) and Short(Place, PartsMB(Place)) then", "空きが足りないため", "RoomText(Place)",
                                 "MB_YESNO, IDYES) <> IDYES) or not UninstallFormer(True)", "Ask(NoRoomMessage(Place)", "Abort;",
                                 "MoveAside", "Aside := not Short(Place, 0);", "if not Aside then", "DropAside;"))
        self.assertIn("ExtractFileDrive(Former), ExtractFileDrive(Folder)) = 0", body("FormerMB"))
        self.assertTrue(in_order(body("UninstallFormer"), "'runas'", "FileExists(Former)", "Result := FormerUninstaller = '';"))
        self.assertIn("要る空き", body("RoomText"))
        self.assertIn("RoomText(Folder)", body("NoRoomMessage"))
        self.assertIn("先に片付けます", body("UpdateReadyMemo"))

    def test_folders_without_files_do_not_block_the_next_installation(self):
        """Setup は空のフォルダーを先に作る。置き始めてすぐに電源が切れると、それだけが残る。"""
        self.assertIn("FileExists(Path) or (FolderSize(Path) > 0)", body("HasFiles"))
        self.assertNotIn("DirExists(Folder + '\\_internal')", body("InTheWay"))
        self.assertNotIn("DirExists(Folder + '\\ai-python')", body("InTheWay"))

    def test_the_former_version_is_waited_for_when_it_goes_first(self):
        """片付いている途中であきらめると、アプリが 1 つも無い PC になる。"""
        self.assertTrue(in_order(body("UninstallFormer"), "if First then", "Limit := 600", "if Code <> 0 then", "Limit := 15;", "(Wait > Limit * 2) and (FormerUninstaller <> '')"))
        self.assertIn("UninstallFormer(False)", body("RemoveFormer"))
        self.assertIn("前の版には戻せません", body("MoveFormer"))
        self.assertIn("(Former = '') or not Short(WizardDirValue, 0)", body("ShouldSkipPage"))

    def test_a_crash_is_not_taken_for_a_slow_start(self):
        self.assertTrue(in_order(body("RunCheck"), "GetExitCodeProcess(", "(Code = 3) and (Turn < 600)", "Code := 1;"))

    def test_the_room_that_is_needed_is_counted_from_the_files(self):
        """決め打ちの数だと、多ければ入れられる PC を断り、少なければ置く途中で止まる。"""
        self.assertEqual([line for line in LINES if "#define NeedMB" in line], ["#define NeedMB Bytes / 1048576 + 20"])
        self.assertIn("Bytes + FileSize(Item) + 4096", SCRIPT)
        self.assertIn("Int64(Found.SizeLow) + 4096", body("FolderSize"))
        for folder in ('"..\\dist\\MovieMaker"', "AiPython", "Models"):
            self.assertRegex(SCRIPT, r"(?m)^ *#(define|expr) Folders\[.+\] =? ?.*" + re.escape(folder.replace("\\\\", "\\")) + "$")

    def test_a_spare_copy_replaces_the_app_only_when_it_is_whole(self):
        """消し残りを前の版として戻すと、使えていた版が起動できなくなる。"""
        self.assertTrue(in_order(body("Working"), r"FileExists(Folder + '\MovieMaker.exe') and FileExists(Folder + Marker)"))
        self.assertTrue(in_order(body("BringBack"), r"Whole := Working(Place + '\{#OldName}');", "if Whole then", r"Remove(Place + '\' + PartName(I))",
                                 r"else if Exists(Place + '\' + PartName(I))", "Remove(Old + PartName(I));", "if not Result then", "Exit;", "RenameFile("))

    def test_going_back_leaves_no_mark_of_models_the_former_version_did_not_have(self):
        """印だけが残ると、あとで利用者が置いたモデルを、次の更新が自分の物として動かす。"""
        self.assertTrue(in_order(body("BringBack"), "if DirExists(Old + 'models') then", "else if Whole then", r"DeleteFile(Place + '\models\installed.ini');", "RenameFile("))

    def test_what_the_uninstaller_could_not_delete_is_marked_as_ours(self):
        """印が無いと、次に入れるときに、ほかのアプリの物として断る。"""
        marks = re.findall(r"MarkLeft\(ExpandConstant\('\{app\}(.+?)'\), '(.+?)'\);", body("CurUninstallStepChanged"))
        self.assertEqual(marks, [("\\_internal", r"\moviemaker\generate_ai.py"), (r"\ai-python", r"\installed.ini")])
        self.assertIn("Marker = '" + "".join(marks[0]) + "';", SCRIPT)
        self.assertIn("'" + "".join(marks[1]) + "'", body("Owned"))
        self.assertIn("CurUninstallStep = usPostUninstall", body("CurUninstallStepChanged"))
        self.assertIn("if DirExists(Folder)", body("MarkLeft"))

    def test_a_stopped_uninstallation_leaves_only_what_the_next_one_can_clear(self):
        """消す途中で電源が切れると、中の印だけが先に消えた部品が残る。いつもの場所に入れ直せるように、先に控えの名前へ移す。"""
        self.assertTrue(in_order(body("CurUninstallStepChanged"), "CurUninstallStep = usUninstall", "PutAway(0);", "PutAway(2);", "usPostUninstall"))
        away = body("PutAway")
        self.assertTrue(in_order(away, "if not Owned(App, Index) then", "Exit;", r"RenameFile(App + '\' + PartName(Index), App + '\{#DoneName}\' + PartName(Index))"))
        self.assertIn('Type: filesandordirs; Name: "{app}\\{#DoneName}"', LINES)  # 移した物は、アンインストーラーが消す
        self.assertIn(r"Remove(Place + '\{#DoneName}');", body("MoveFormer"))  # 消し残りは、次に入れるときに消す

    def test_a_first_file_that_was_being_written_does_not_block_the_next_installation(self):
        """Setup は、一時の名前で書いてから、本当の名前に替える。その間に止まると、一時の名前の物だけが残る。"""
        self.assertTrue(in_order(body("HasFiles"), "FolderSize(Path) > 0", "and not OnlyStarted(Path)"))
        self.assertTrue(in_order(body("OnlyStarted"), r"'\is-*.tmp'", "= FolderSize(Path)"))

    def test_an_open_app_is_closed_before_the_files_are_replaced(self):
        self.assertEqual(setting("CloseApplications"), "force")
        self.assertEqual(body("RegisterExtraCloseApplicationsResources").count("RegisterExtraCloseApplicationsResource(False"), 2)

    def test_a_quiet_installation_opens_no_window(self):
        """答える人がいないので、窓を出すと、そこで止まったままになる。"""
        self.assertNotIn("SuppressibleMsgBox", "\n".join(LINES))
        self.assertEqual(len(re.findall(r"\bMsgBox\(", SCRIPT)), 2)
        self.assertTrue(in_order(body("Ask"), "if WizardSilent then", "Result := Default", "else", "MsgBox("))
        self.assertTrue(in_order(body("NextButtonClick"), "not WizardSilent then", "MsgBox("))
        self.assertTrue(in_order(body("PrepareToInstall"), "Blocked(", "WizardSilent then", "Log(Result);", "Abort;"))  # 文を返すと、Setup が窓を出す

    def test_a_version_of_this_user_is_told_when_it_is_installed_for_everyone(self):
        self.assertTrue(in_order(body("OwnCopyLeft"), "IsAdminInstallMode and RegKeyExists(HKCU, UninstallKey)"))
        for name in ("UpdateReadyMemo", "TellOwnCopy"):
            self.assertIn("if OwnCopyLeft then", body(name))
        self.assertIn("TellOwnCopy;", body("CurStepChanged"))
        line = next(line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if "/ALLUSERS" in line)
        self.assertIn("先に", line)

    def test_the_former_versions_are_named_by_the_last_one(self):
        """管理者の許可で入る最後の版。"""
        for text in (SCRIPT, (ROOT / "README.md").read_text(encoding="utf-8")):
            self.assertRegex(text, r"1\.5\.46 まで(の版)?は、?管理者の許可で")

    def test_the_new_version_must_start_before_the_former_one_is_removed(self):
        self.assertIn(startup.INSTALLED_CHECK, body("RunCheck"))
        self.assertTrue(in_order(body("StartProblem"), "RunCheck(", "SysErrorMessage(Code)", "Code <> 0", "LoadStringsFromFile("))
        self.assertTrue(in_order(body("RemoveFormer"), "(Problem = '') then", "if UninstallFormer(False) then"))
        run = next(line for line in LINES if "postinstall" in line)
        self.assertIn("Check: Starts", run)

    def test_an_update_that_does_not_start_goes_back_to_the_former_version(self):
        """登録を書き換える前の [Registry] で確かめる。そこでの中止は、置いた物を消し、前の版のまま終わる。"""
        line = next(line for line in LINES if "{code:CheckStart}" in line)
        self.assertTrue(line.startswith("Root: HKA;") and line.endswith("Flags: dontcreatekey"), line)
        self.assertTrue(in_order(body("CheckStart"), "Problem := StartProblem(Place);", r"Aside and RegKeyExists(HKA, UninstallKey) and Working(Place + '\{#OldName}')",
                                 "if Back and not IsAdminInstallMode then", r"Back := (StartProblem(Place + '\{#OldName}') = '') or TimedOut;",
                                 "TellProblem(Back);", "if Back then", "Abort;"))
        self.assertNotIn("StartProblem", body("CurStepChanged"))  # ここでは、登録がもう新しい版になっている

    def test_a_version_that_answers_too_late_is_not_one_that_does_not_start(self):
        """初めての起動だけが遅い PC で、更新のたびに前の版へ戻さない。"""
        self.assertTrue(in_order(body("StartProblem"), "for Turn := 1 to 2 do", "RunCheck(", "TimedOut := Code = 3;", "if not TimedOut then", "Break;"))
        self.assertIn("Back := not TimedOut and Aside", body("CheckStart"))
        self.assertTrue(in_order(body("TellProblem"), "if Back then", "else if TimedOut then", "確かめられませんでした"))

    def test_the_check_ends_even_if_the_app_stops_before_python_starts(self):
        """アプリの側の打ち切りは、Python が動き始めたあとにしか効かない。"""
        limit = int(re.search(r"CheckLimit = (\d+);", SCRIPT)[1])
        self.assertGreater(limit, startup.CHECK_LIMIT)
        self.assertTrue(in_order(body("RunCheck"), "CreateProcess(", "for Turn := 1 to CheckLimit * 10 do", "Redraw;", "WaitForSingleObject(Started.Process, 100)",
                                 "TerminateProcess(Started.Process, 3);", "GetExitCodeProcess("))
        self.assertIsNone(re.search(r"\bExec\(", "\n".join(LINES)))

    def test_the_checks_use_the_place_of_the_installer(self):
        text = (ROOT / "tools" / "full_check.ps1").read_text(encoding="utf-8")
        self.assertNotIn("ProgramFiles", text)
        flow = (ROOT / ".github" / "workflows" / "full-check.yml").read_text(encoding="utf-8")
        self.assertIn("run: ./tools/check_installer_update.ps1", flow)
        self.assertIn("'tools/check_installer_update.ps1'", flow)

    def test_the_check_on_windows_covers_the_ways_an_installation_can_stop(self):
        text = (ROOT / "tools" / "check_installer_update.ps1").read_text(encoding="utf-8")
        self.assertIn(f'Join-Path $place "{defined("OldName")}"', text)
        self.assertIn("Restored the former version.", text)
        self.assertIn(defined("MyOtherName") + ".lnk", text)
        self.assertIn(r"models\hub", text)
        for words in ("User Shell Folders", "Could not find autodesktop", "アイコンを作れませんでした", r"_internal\busy.bin", "The new version does not start.", "DisplayVersion",
                      "is not taken for a former version"):
            self.assertIn(words, text)

    def test_the_longest_path_fits_with_a_long_user_name(self):
        """利用者のフォルダーの名前（20 文字の名前と、同じ名前があったときに Windows が足す PC の名前など）と、更新中の控えを足しても、260 文字に届かない。"""
        for name in (defined("OldName"), defined("DoneName"), ".old-done"):  # 控えの名前を、ここまでは長くしてもよい
            place = "C:\\Users\\" + "x" * 40 + r"\AppData\Local\Programs\MovieMaker" + f"\\{name}\\{bundled_ai.FOLDER}\\"
            self.assertLess(len(place) + build_ai_python.LONGEST, 260, name)


class InstalledCheckTest(unittest.TestCase):
    """新しい版が起動できるかを、インストーラーが窓を出さずに聞く。"""

    def ask(self, *place, **modules):
        with mock.patch.object(sys, "argv", ["MovieMaker.exe", startup.INSTALLED_CHECK, *place]), \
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

    def test_the_reason_is_written_for_the_installer(self):
        with tempfile.TemporaryDirectory() as folder:
            place = Path(folder) / "答え.txt"
            self.assertEqual(self.ask(str(place)), 0)
            self.assertFalse(place.exists())
            self.assertNotEqual(self.ask(str(place), **{"moviemaker.desktop": None}), 0)
            self.assertRegex(place.read_text(encoding="utf-8-sig"), "^アプリの部品を読み込めませんでした（.+）。$")
            self.assertNotEqual(self.ask(str(Path(folder) / "無い" / "答え.txt"), **{"moviemaker.desktop": None}), 0)

    def test_an_app_that_never_finishes_loading_does_not_stop_the_installer(self):
        with tempfile.TemporaryDirectory() as folder:
            place = Path(folder) / "answer.txt"
            code = ("import sys, time, types\n"
                    "from moviemaker import startup\n"
                    "startup.CHECK_LIMIT = .3\n"
                    "startup.importlib.import_module = lambda *_: time.sleep(60)\n"
                    f"sys.argv = ['x', startup.INSTALLED_CHECK, {str(place)!r}]\n"
                    "sys.exit(startup.run())")
            self.assertEqual(subprocess.run([sys.executable, "-c", code], cwd=ROOT, timeout=30).returncode, 3)
            self.assertIn("終わりませんでした", place.read_text(encoding="utf-8-sig"))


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
        self.assertEqual(Path.cwd().resolve(), (self.documents / "MovieMaker").resolve())
        self.assertEqual(list((self.documents / "MovieMaker").iterdir()), [])

    def test_the_videos_folder_is_used_when_documents_cannot_be_written(self):
        self.documents.write_text("フォルダーではない")
        self.assertEqual(save_location.start_folder(), self.movies)

    def test_the_app_starts_even_if_no_folder_can_be_written(self):
        with mock.patch.object(save_location, "_writes", return_value=False):
            before = Path.cwd()
            self.assertIsNone(save_location.start_folder())
        self.assertEqual(Path.cwd(), before)

    def settings(self):
        return QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat)

    def test_a_folder_that_refuses_is_not_tried_at_every_start(self):
        """書き込みを止められるたびに、Windows が知らせを出す PC がある。"""
        self.documents.mkdir()
        tried, writes = [], save_location._writes

        def refuse(path):
            tried.append(Path(path).parent)
            return self.documents not in Path(path).parents and writes(path)
        with mock.patch.object(save_location, "_writes", refuse):
            self.assertEqual(save_location.start_folder(self.settings()), self.movies)
            self.assertIn(self.documents / "MovieMaker", tried)
            tried.clear()
            self.assertEqual(save_location.start_folder(self.settings()), self.movies)
            self.assertEqual(tried, [self.movies])
            with mock.patch.object(save_location, "__version__", "99.0"):  # 更新のあとは、もう一度試す
                save_location.start_folder(self.settings())
            self.assertIn(self.documents / "MovieMaker", tried)

    def test_a_remembered_folder_that_is_gone_is_not_made_again(self):
        self.documents.mkdir()
        gone = self.root / "取り外したドライブ"
        self.settings().setValue(save_location.START_FOLDER, [save_location.__version__, str(gone)])
        self.assertEqual(save_location.start_folder(self.settings()), self.documents / "MovieMaker")
        self.assertFalse(gone.exists())

    def test_a_shared_folder_that_does_not_answer_does_not_delay_the_window(self):
        answer, asked = threading.Event(), threading.Event()
        self.addCleanup(answer.set)

        def silent(_path):
            asked.set()
            answer.wait(30)
            return False
        with mock.patch.object(save_location, "_writes", silent), mock.patch.object(Path, "home", return_value=self.root):
            began = time.monotonic()
            work = save_location.start_folder_later(self.settings)
            self.assertLess(time.monotonic() - began, 1)
            self.assertTrue(asked.wait(10))
            self.assertTrue(work.daemon)  # 答えを待ったまま、アプリを閉じられる
            self.assertEqual(Path.cwd().resolve(), self.root.resolve())  # その間も、アプリの部品の隣には保存させない
            answer.set()
            work.join(10)

    def test_the_app_shows_its_window_first(self):
        order = []
        window = mock.MagicMock()
        window.show.side_effect = lambda: order.append("窓")
        with mock.patch.object(sys, "argv", ["MovieMaker"]), mock.patch.object(sys, "frozen", True, create=True), \
                mock.patch.object(desktop, "create_application"), mock.patch.object(desktop, "clear_unfinished_later"), \
                mock.patch("moviemaker.debuglog.start"), mock.patch("moviemaker.video_preflight.known_blocked"), \
                mock.patch("moviemaker.window_fit.keep_inside"), mock.patch("moviemaker.movie_player.end", return_value=0), \
                mock.patch("moviemaker.startup.open_editor", return_value=(window, "")), \
                mock.patch.object(save_location, "_writes", side_effect=AssertionError("画面のスレッドで書かない")), \
                mock.patch.object(save_location, "start_folder_later", side_effect=lambda _settings: order.append("場所")):
            self.assertEqual(desktop.main(), 0)
        self.assertEqual(order, ["窓", "場所"])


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
