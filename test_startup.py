"""起動の途中で失敗しても、窓が開くか、理由が伝わることの試験。"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QSettings
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox

from moviemaker import debuglog, desktop, startup


class StartupTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.logs = self.root / "logs"
        self.enterContext(patch.dict(os.environ, {"MOVIEMAKER_LOG_DIR": str(self.logs)}))
        self.enterContext(patch.object(sys, "excepthook", sys.excepthook))
        self.app = desktop.create_application()

    def settings(self, **values):
        settings = QSettings(str(self.root / "user.ini"), QSettings.Format.IniFormat)
        for key, value in values.items():
            settings.setValue(key.replace("__", "/"), value)
        settings.sync()
        return settings

    def log(self):
        return (self.logs / "moviemaker.log").read_text(encoding="utf-8")

    def backups(self):
        return list(self.logs.glob("settings-*.ini"))

    def open(self, settings):
        """main を、画面が出て案内が開くところまで動かし、画面と案内の文を返す。"""
        seen, others = [], self.app.topLevelWidgets()  # ほかの試験が残した画面を拾わない

        def run():
            QTest.qWait(50)
            window = next(w for w in self.app.topLevelWidgets() if isinstance(w, desktop.Editor) and w.isVisible() and w not in others)
            boxes = window.findChildren(QMessageBox)
            seen.append((window.isVisible(), [box.text() for box in boxes if box.isVisible()],
                         [entry["path"] for entry in window._history_records]))
            for box in boxes:
                box.close()
            window.close()
            window.deleteLater()
            QTest.qWait(10)
            return 0
        app = MagicMock()
        app.exec.side_effect = run
        with patch.object(sys, "argv", ["MovieMaker"]), patch.object(desktop, "create_application", return_value=app), \
                patch.object(desktop, "QSettings", side_effect=lambda *_: settings), patch.object(desktop, "clear_unfinished_later"), \
                patch("moviemaker.video_preflight.known_blocked"):
            self.assertEqual(desktop.main(), 0)
        return seen[0]

    def test_broken_settings_are_set_aside_and_the_window_opens(self):
        history = '[{"path": "/movies/a.mp4", "prompt": "海"}]'
        for key, broken in (("appearance__theme", ["a", "b"]), ("layouts__1__name", ["a", "b"])):
            with self.subTest(key):
                for old in self.backups():
                    old.unlink()
                settings = self.settings(**{key: broken, "create__history": history, "workspace__compact-timeline": True})
                before = (self.root / "user.ini").read_bytes()
                visible, notes, paths = self.open(settings)
                self.assertTrue(visible)
                self.assertEqual(paths, ["/movies/a.mp4"])  # 作った動画の一覧は、なくさない
                kept, = self.backups()
                self.assertEqual(kept.read_bytes(), before)
                self.assertEqual(notes, [startup.RESET_NOTE + str(kept)])
                self.assertIn("画面を作れませんでした", self.log())
                settings.clear()

    def test_a_file_that_is_not_settings_at_all(self):
        (self.root / "user.ini").write_bytes(b"\x00\xff[garbage\n%%%=\\x\n[appearance]\ntheme=a, b\n")
        visible, notes, _paths = self.open(QSettings(str(self.root / "user.ini"), QSettings.Format.IniFormat))
        self.assertTrue(visible)
        self.assertEqual(len(notes), 1)
        self.assertTrue(self.backups()[0].read_bytes().startswith(b"\x00\xff[garbage"))

    def test_good_settings_are_left_alone(self):
        visible, notes, _paths = self.open(self.settings(appearance__theme="標準"))
        self.assertTrue(visible)
        self.assertEqual((notes, self.backups()), ([], []))

    def test_settings_without_a_file_are_written_out(self):
        """Windows の設定はレジストリにあり、写すファイルが無い。"""
        settings = self.settings(create__history="[]", appearance__theme=["a", "b"])
        with patch.object(QSettings, "fileName", return_value="\\HKEY_CURRENT_USER\\Software\\Maguro-JP\\MovieMaker"):
            place = startup.set_aside(settings)
        copy = QSettings(str(place), QSettings.Format.IniFormat)
        self.assertEqual({key: copy.value(key) for key in copy.allKeys()},
                         {"create/history": "[]", "appearance/theme": ["a", "b"]})

    def test_the_kept_part_is_dropped_when_it_is_the_cause(self):
        settings, seen = self.settings(create__history="こわれた値", appearance__theme="標準"), []

        def make():
            seen.append(settings.allKeys())
            if seen[-1]:
                raise ValueError("設定が読めない")
            return "画面"
        window, note = startup.open_editor(make, lambda: settings)
        self.assertEqual((window, seen[1:]), ("画面", [["create/history"], []]))
        self.assertIn(str(self.backups()[0]), note)

    def test_settings_return_when_they_were_not_the_cause(self):
        settings = self.settings(create__history="[]", appearance__theme="標準")

        def make():
            raise RuntimeError("別の原因")
        with self.assertRaisesRegex(RuntimeError, "別の原因"):
            startup.open_editor(make, lambda: settings)
        self.assertEqual({key: settings.value(key) for key in settings.allKeys()},
                         {"create/history": "[]", "appearance/theme": "標準"})

    def test_settings_are_not_touched_when_they_cannot_be_copied(self):
        settings = self.settings(create__history="[]")
        self.logs.write_bytes(b"")  # 写す先のフォルダーを作れない
        with self.assertRaisesRegex(ValueError, "画面の失敗"):
            startup.open_editor(MagicMock(side_effect=ValueError("画面の失敗")), lambda: settings)
        self.assertEqual(settings.allKeys(), ["create/history"])

    def test_a_failure_before_the_window_is_logged_and_told(self):
        for failure, told in ((ImportError("DLL load failed while importing QtWidgets"), "セキュリティーソフト"),
                              (RuntimeError("別の原因"), "もう一度開いてください")):
            with self.subTest(type(failure)), patch.object(desktop, "main", side_effect=failure), \
                    patch.object(startup, "show") as show, patch.object(sys, "argv", ["MovieMaker"]):
                self.assertEqual(startup.run(), 1)
                message = show.call_args.args[0]
                for part in (told, str(failure), str(debuglog.log_file()), "消えません"):
                    self.assertIn(part, message)
                self.assertIn(str(failure), self.log())
                self.assertIn("Traceback", self.log())

    def test_the_log_starts_before_the_screen_parts_are_loaded(self):
        code = ("import sys; sys.modules['PySide6.QtWidgets'] = None; sys.argv = ['MovieMaker'];"
                "from moviemaker.startup import run; assert not any(name.startswith('PySide6.QtG') for name in sys.modules);"
                "raise SystemExit(run())")
        # Windows では窓を出して待つので、文を出す所だけを替える
        code = code.replace("raise SystemExit(run())",
                            "import moviemaker.startup as s; s.show = print; raise SystemExit(run())")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, cwd=ROOT, timeout=120,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.assertEqual(done.returncode, 1, done.stderr.decode(errors="replace"))
        self.assertIn("部品が欠けているか", done.stdout.decode("utf-8"))
        self.assertIn("起動できませんでした", self.log())

    def test_checks_fail_without_a_window(self):
        for flag in startup.CHECKS:
            with self.subTest(flag), patch.object(desktop, "main", side_effect=RuntimeError("だめ")), \
                    patch.object(startup, "show") as show, patch.object(sys, "argv", ["MovieMaker", flag, "x"]):
                with self.assertRaises(RuntimeError):
                    startup.run()
                show.assert_not_called()

    def test_the_log_is_started_once(self):
        debuglog.start("1")
        hook = sys.excepthook
        debuglog.start("1")
        self.assertIs(sys.excepthook, hook)
        self.assertEqual(self.log().count("] 起動"), 1)


if __name__ == "__main__":
    unittest.main()
