"""編集画面の、閉じるときの確認・確認の窓の言葉・プロジェクトの読み書きの確認。"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from moviemaker.desktop import FIELDS_REPLACED, Editor, create_application
    from moviemaker.instruction import Request
    from PySide6.QtCore import QLibraryInfo, QSettings, Qt, QTimer, QTranslator
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (QApplication, QDialogButtonBox, QFileDialog, QLineEdit, QMessageBox,
                                   QPlainTextEdit)
except ModuleNotFoundError as exc:
    if exc.name not in ("PySide6", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets"):
        raise
    Editor = None

from moviemaker.pipeline import find_ffmpeg
from moviemaker.pngcodec import write_png
from moviemaker.project import load_project


@unittest.skipIf(Editor is None, "Desktop UI requires PySide6")
def bytes_read():
    """このプロセスが、ここまでに読んだ量（バイト）。"""
    if sys.platform != "win32":
        return int(Path("/proc/self/io").read_text().split()[1])
    import ctypes
    from ctypes import wintypes
    counts = (ctypes.c_ulonglong * 6)()  # IO_COUNTERS。4 番目が、読んだ量
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessIoCounters.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    if not kernel.GetProcessIoCounters(kernel.GetCurrentProcess(), counts):
        raise ctypes.WinError(ctypes.get_last_error())
    return counts[3]


class EditorCase(unittest.TestCase):
    app = None

    @classmethod
    def setUpClass(cls):
        # アプリの見た目は 1 回だけ当てる（当て直すたびに、前の試験の窓の数だけ時間が掛かる）。
        EditorCase.app = EditorCase.app or create_application()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # 作成を始める試験が、動かす PC の AI の準備の有無に左右されないようにする。
        self.enterContext(patch("moviemaker.getting_started.needs_setup", return_value=False))
        self.w = self._editor()
        self.frames = [self._image(f"素材{i}", rgb) for i, rgb in enumerate(((240, 12, 22), (8, 170, 32)))]

    def _editor(self, name="editor.ini"):
        editor = Editor(settings=QSettings(str(self.root / name), QSettings.Format.IniFormat))
        # 終了時の「保存しますか」を出さずに閉じる。
        self.addCleanup(lambda: (setattr(editor, "dirty", False), editor.close()))
        editor.show()
        self.app.processEvents()
        return editor

    def _image(self, name, rgb, size=(96, 64)):
        path = self.root / (name + ".png")
        write_png(str(path), *size, bytes(rgb) * (size[0] * size[1]))
        return str(path)

    def _wait_for(self, check, seconds=30):
        deadline = time.monotonic() + seconds
        while not check() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(check())

    def _close_playback(self, window):
        """できた動画はその場で再生される。閉じてファイルを放させる。Windows では、開いたままのファイルを消せない。

        読み込みの途中で閉じると、ファイルは少しあとまで開いたままなので、読み込みが済んでから閉じる。"""
        player = window._preview_dialog.player
        self._wait_for(lambda: player.mediaStatus() != player.MediaStatus.LoadingMedia)
        window._preview_dialog.reject()

    def _create(self, name="作成.mp4", **options):
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        dest = str(self.root / name)
        self.w.start_instruction(Request("海辺で緑のボールが跳ねる", None, 1, 8, dest, seed=73, **options))
        self._wait_for(lambda: self.w._instruction_job is None)
        self.assertEqual(self.w._instruction_result, (dest, "", False))
        self._close_playback(self.w)
        return dest

    def _idle(self, name="待機.mp4", reference=None):
        """待機の画面で動画を 1 本作ったことにする（画面は開かない）。"""
        from moviemaker.story_view import StoryView
        video = self.root / name
        video.touch()

        def made(dialog):
            dialog.last_idle = video
            return 0

        with patch.object(StoryView, "exec", made), patch.object(StoryView, "portrait", lambda *a, **k: None):
            self.w.open_idle("待機", reference or self.frames[0])
        return str(video)

    def _close(self, answer="Cancel", save_path=""):
        """窓を閉じてみて、(閉じたか, 出た確認の数) を返す。"""
        asked = []

        def question(parent, title, text, *args, **kwargs):
            asked.append((title, text))
            return getattr(QMessageBox.StandardButton, answer)

        with patch.object(QMessageBox, "question", question), \
                patch.object(QFileDialog, "getSaveFileName", return_value=(save_path, "")):
            closed = self.w.close()
            self.app.processEvents()
        if not closed:
            return closed, len(asked)
        # 閉じた窓を、後片付けがもう一度閉じても確認が出ないようにしておく。
        self.w.dirty = False
        return closed, len(asked)

    def _saved(self, name="作品.json"):
        dest = str(self.root / name)
        self.w.save_to(dest)
        return dest

    def _import(self, video):
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(video)], "")), \
                patch.object(self.w, "open_studio"):
            self.assertEqual(self.w.chat_command("動画を追加"), "")

    def _lasts(self, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return {key: value for key, value in data.items() if key.startswith("last")}


class CloseQuestionTest(EditorCase):
    """閉じるときの「変更を保存しますか？」が出る場面。"""

    def test_creating_a_video_in_a_project_without_a_file_does_not_ask(self):
        self._create()
        self.assertFalse(self.w.dirty)
        self.assertNotIn("*", self.w.windowTitle())
        self.assertEqual(self._close(), (True, 0))

    def test_idle_video_in_a_project_without_a_file_does_not_ask(self):
        self._idle()
        self.assertFalse(self.w.dirty)
        self.assertEqual(self._close(), (True, 0))

    def test_video_made_without_a_file_is_still_written_when_saved(self):
        video = self._create()
        saved = load_project(self._saved(), allow_incomplete=True)
        self.assertEqual(saved.last_video, video)
        self.assertEqual(saved.last_request["prompt"], "海辺で緑のボールが跳ねる")

    def test_edited_frames_still_ask_after_a_video_is_made(self):
        self.w.add_frames(self.frames)
        self._create()
        self.assertTrue(self.w.dirty)
        self.assertEqual(self._close(), (False, 1))

    def test_frame_added_and_removed_still_asks(self):
        self.w.add_frames(self.frames[:1])
        self.w.timeline.setCurrentRow(0)
        self.w.remove_current()
        self.assertEqual(self._close(), (False, 1))

    def test_creating_a_video_in_a_saved_project_asks(self):
        self.w.add_frames(self.frames)
        dest = self._saved()
        self.assertFalse(self.w.dirty)
        video = self._create()
        self.assertTrue(self.w.dirty)
        self.assertIn("*", self.w.windowTitle())
        self.assertEqual(self._close("Save"), (True, 1))
        self.assertEqual(load_project(dest).last_video, video)

    def test_new_project_after_a_saved_one_does_not_ask_for_a_video_alone(self):
        self.w.add_frames(self.frames)
        self._saved()
        self.w.new_project()
        self._create()
        self.assertFalse(self.w.dirty)
        self.assertEqual(self._close(), (True, 0))


class JapaneseWordsTest(EditorCase):
    """Qt が自分で出す文（確認の窓のボタン、入力欄の右クリックのメニュー）が日本語で出る。"""

    B = QMessageBox.StandardButton if Editor is not None else None

    def _box(self, act):
        """次に開く確認の窓のボタンの文字を控え、act(窓) で答える。"""
        seen = {}
        until = time.monotonic() + 30

        def look():
            # ほかの試験が残した窓に答えると、いま開いた窓に答える物が無くなり、試験が終わらない。
            boxes = [x for x in (QApplication.activeModalWidget(),) if isinstance(x, QMessageBox)]
            if not boxes:
                # 遅い PC では、窓が出るまでに 100 ミリ秒より長くかかる。1 回であきらめると、窓に答える物が無くなり、試験が終わらない。
                if time.monotonic() < until:
                    QTimer.singleShot(50, look)
                return
            seen["texts"] = {boxes[0].standardButton(b).name: b.text() for b in boxes[0].buttons()}
            act(boxes[0])
            if boxes[0].isVisible():  # act が答えられなかったときに、試験を止めたままにしない。
                seen["stuck"] = True
                boxes[0].reject()

        QTimer.singleShot(100, look)
        return seen

    def test_save_question_shows_japanese_buttons_and_escape_cancels(self):
        self.w.add_frames(self.frames)
        seen = self._box(lambda box: QTest.keyClick(box, Qt.Key.Key_Escape))
        self.assertFalse(self.w._may_replace())
        self.assertEqual(seen, {"texts": {"Save": "保存", "Discard": "保存しない", "Cancel": "キャンセル"}})
        self.assertTrue(self.w.dirty)

    def test_enter_takes_the_default_button(self):
        self.w.add_frames(self.frames)
        seen = self._box(lambda box: QTest.keyClick(box, Qt.Key.Key_Return))
        # 既定のボタンは「キャンセル」。Enter で、保存も破棄もせずに戻る。
        self.assertFalse(self.w._may_replace())
        self.assertNotIn("stuck", seen)
        seen = self._box(lambda box: QTest.keyClick(box, Qt.Key.Key_Return))
        answer = QMessageBox.question(self.w, "確認", "続けますか？", self.B.Yes | self.B.No, self.B.Yes)
        self.assertEqual((answer, seen), (self.B.Yes, {"texts": {"Yes": "はい(&Y)", "No": "いいえ(&N)"}}))

    def test_alt_and_letter_shortcuts_are_kept(self):
        """「はい」「いいえ」は、英語のときと同じ Alt+Y・Alt+N で選べる。"""
        box = QMessageBox()
        box.setStandardButtons(self.B.Yes | self.B.No | self.B.YesToAll | self.B.NoToAll)
        keys = {box.standardButton(b).name: b.shortcut().toString() for b in box.buttons()}
        self.assertEqual(keys, {"Yes": "Alt+Y", "No": "Alt+N", "YesToAll": "Alt+A", "NoToAll": "Alt+O"})
        # 右クリックのメニューも、元の文と同じ文字で選べる。
        from moviemaker.qt_japanese import WORDS
        for context, words in WORDS.items():
            for source, text in words.items():
                if "&" in source and context != "QAbstractSpinBox":
                    letter = source[source.index("&") + 1].upper()
                    self.assertTrue(text.endswith(f"(&{letter})"), (context, source, text))

    def test_warning_and_dialog_buttons_are_japanese(self):
        seen = self._box(lambda box: QTest.keyClick(box, Qt.Key.Key_Return))
        QMessageBox.warning(self.w, "保存できません", "保存先のフォルダーに書き込めません。")
        self.assertEqual(seen, {"texts": {"Ok": "OK"}})
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel |
                                   QDialogButtonBox.StandardButton.Close | QDialogButtonBox.StandardButton.Apply)
        self.assertEqual(sorted(b.text() for b in buttons.buttons()), sorted(["OK", "キャンセル", "閉じる", "適用"]))

    def test_right_click_menu_of_input_fields_is_japanese(self):
        expected = ["元に戻す(&U)", "やり直す(&R)", "切り取り(&T)", "コピー(&C)", "貼り付け(&P)", "削除", "すべて選択"]
        fields = [QLineEdit("海辺"), QPlainTextEdit("海辺"), self.w.chat.input]
        for field in fields:
            with self.subTest(field=type(field).__name__):
                menu = field.createStandardContextMenu()
                # ショートカットの表示（タブのあと）は Qt に任せ、項目の名前だけを比べる。
                names = [a.text().split("\t")[0] for a in menu.actions() if not a.isSeparator()]
                self.assertEqual(names, expected)

    def test_words_do_not_need_qt_translation_files(self):
        """配布物に Qt の翻訳ファイルが無くても、同じ言葉が出る。"""
        from moviemaker import qt_japanese
        installed = self.app.findChild(qt_japanese.JapaneseWords)
        self.assertIsNotNone(installed)
        self.app.removeTranslator(installed)
        installed.setParent(None)
        self.addCleanup(qt_japanese.install, self.app)
        box = QMessageBox()
        box.setStandardButtons(self.B.Save | self.B.Cancel)
        self.assertEqual(sorted(b.text() for b in box.buttons()), ["Cancel", "Save"])

        def memory_only(translator, data):  # メモリーにある訳だけを渡してよい
            self.assertIsInstance(data, bytes, "翻訳ファイルを読もうとしました")
            return QTranslator.load(translator, data)
        with patch.object(QLibraryInfo, "path", return_value=str(self.root / "無い")), \
                patch.object(qt_japanese.JapaneseWords, "load", memory_only, create=True):
            qt_japanese.install(self.app)
            qt_japanese.install(self.app)  # 2 回呼んでも 1 つだけ入る
        self.assertEqual(len(self.app.findChildren(qt_japanese.JapaneseWords)), 1)
        box = QMessageBox()
        box.setStandardButtons(self.B.Save | self.B.Discard | self.B.Cancel)
        self.assertEqual(sorted(b.text() for b in box.buttons()), sorted(["保存", "保存しない", "キャンセル"]))

    def test_text_without_an_entry_is_left_to_qt(self):
        from moviemaker.qt_japanese import JapaneseWords
        words = JapaneseWords()
        self.assertFalse(words.isEmpty())
        self.assertEqual(words.translate("QPlatformTheme", "Save"), "保存")
        # 持っていない文に「訳がある」と答えると、Qt は空の文字で表示する。
        for context, text in (("QPlatformTheme", "No such words"), ("Editor", "Save")):
            self.assertEqual(self.app.translate(context, text), text)

    def test_every_entry_reaches_the_screen(self):
        from moviemaker.qt_japanese import WORDS
        for context, words in WORDS.items():
            for source, text in words.items():
                self.assertEqual(self.app.translate(context, source), text, context)

    def test_reading_a_picture_in_the_background_does_not_stop_the_screen(self):
        """Qt は、絵を読む部品の鍵を持ったまま文を引く。訳に Python が要ると、画面のスレッドと、互いに待ち合って止まる。"""
        script = """if True:
            import faulthandler, os, shutil, sys, threading, time
            faulthandler.dump_traceback_later(40, exit=True)
            from PySide6.QtGui import QIcon, QImageReader
            from moviemaker.chat_video import sample
            from moviemaker.desktop import create_application
            app, picture, over = create_application(), sys.argv[1], []
            shutil.copy(sample(), picture)
            def read():
                while not over:
                    QImageReader(picture).transformation()
            job = threading.Thread(target=read, daemon=True)
            job.start()
            end = time.monotonic() + 3
            while time.monotonic() < end:
                QIcon().addFile(picture)
            over.append(True)
            job.join()
            print("動き続けた", flush=True)
            os._exit(0)
        """
        done = subprocess.run([sys.executable, "-X", "utf8", "-c", script, str(self.root / "picture")], capture_output=True,
                              encoding="utf-8", errors="replace", timeout=90, cwd=Path(__file__).parent)
        self.assertIn("動き続けた", done.stdout, done.stderr)


class VideoLinkTest(EditorCase):
    """プロジェクトが覚える、動画と資料絵の場所。"""

    def test_idle_view_closed_after_choosing_other_art_keeps_the_video(self):
        from moviemaker.story_view import StoryView
        video = self._idle()
        Path(video).with_suffix(".motion.json").write_text("{}", encoding="utf-8")
        dest = self._saved()
        self.w.video_mode.setCurrentIndex(self.w.video_mode.findData("portrait"))

        def choose_again(dialog):  # 資料絵を選び直し、何も作らずに閉じる
            dialog.set_reference(self.frames[1])
            return 0

        with patch.object(StoryView, "exec", choose_again), patch.object(StoryView, "open_chat", lambda *a: None), \
                patch("moviemaker.chat.story_command", return_value="別案を作成中"):
            self.assertEqual(self.w.chat_command("右を見て"), "")
        self.assertEqual(self.w.last_video, video)
        self.assertFalse(self.w.dirty)
        self.w.save_to(dest)
        self.assertEqual(self._lasts(dest), {"last_video": "待機.mp4", "last_illustration": "素材0.png"})

    def test_imported_video_is_not_saved_with_the_art_of_the_previous_video(self):
        self._idle()
        self.assertEqual(self.w.last_illustration, self.frames[0])
        other = self.root / "取り込み.mp4"
        other.touch()
        self._import(other)
        self.assertEqual(self.w.last_illustration, "")
        self.assertEqual(self._lasts(self._saved()), {"last_video": "取り込み.mp4"})

    def test_imported_video_is_not_saved_with_the_art_of_the_previous_request(self):
        made = self.root / "作成.mp4"
        made.touch()
        self.w.last_video = str(made)
        self.w.last_request = Request("海辺", None, 2, 16, str(made), engine="wan22", reference=self.frames[0])
        self.w.last_illustration = self.w.artwork = self.frames[0]
        other = self.root / "取り込み.mp4"
        other.touch()
        self._import(other)
        self.assertEqual(self._lasts(self._saved()), {"last_video": "取り込み.mp4"})

    def test_importing_the_same_video_again_keeps_its_art(self):
        video = self._idle()
        dest = self._saved()
        self._import(video)
        self.assertEqual(self.w.last_illustration, self.frames[0])
        self.assertFalse(self.w.dirty)
        self.w.save_to(dest)
        self.assertEqual(self._lasts(dest), {"last_video": "待機.mp4", "last_illustration": "素材0.png"})


class MissingFileTest(EditorCase):
    """動画や資料絵が見つからないまま保存し直しても、場所を失わない。"""

    def _idle_project(self):
        """動画として読める待機の動画と、その資料絵を持つプロジェクトを保存する。"""
        folder = Path(tempfile.mkdtemp(dir=self.root))
        video = folder / "待機.mp4"
        shutil.copy(self._create(f"{folder.name}.mp4"), video)
        art = str(folder / "立ち絵.png")
        shutil.copy(self.frames[0], art)
        self.w.dirty = False  # 前の作品の「保存しますか」を出さずに、新しい作品を始める。
        self.w.new_project()
        self.w.add_frames(self.frames)
        self.w.last_video, self.w.last_illustration = str(video), art
        dest = str(folder / "作品.json")
        self.w.save_to(dest)
        return dest, str(video), art

    def _open_without(self, dest, *files):
        away = Path(dest).parent / "退避"
        away.mkdir()
        for file in files:
            shutil.move(file, away / Path(file).name)
        self.w.load_from(dest)
        self.app.processEvents()

    def _edit_and_save(self, dest):
        self.w.timeline.setCurrentRow(0)
        self.w.remove_current()
        self.w.save_to(dest)
        return self._lasts(dest)

    def test_missing_imported_video_keeps_its_place(self):
        video = self.root / "取り込み.mp4"
        video.touch()
        self.w.add_frames(self.frames)
        self._import(video)
        dest = self._saved()
        self._open_without(dest, video)
        self.assertEqual(self.w.last_video, "")
        self.assertFalse(self.w.dirty)
        self.assertEqual(self._edit_and_save(dest), {"last_video": "取り込み.mp4"})

    def test_missing_idle_video_or_art_keeps_both_places(self):
        for gone in ("動画", "資料絵", "両方"):
            with self.subTest(gone=gone):
                dest, video, art = self._idle_project()
                before = self._lasts(dest)
                self.assertEqual(before, {"last_video": "待機.mp4", "last_illustration": "立ち絵.png"})
                self._open_without(dest, *{"動画": [video], "資料絵": [art], "両方": [video, art]}[gone])
                self.assertEqual(self._edit_and_save(dest), before)
                # ファイルを戻して開き直すと、動画と資料絵が戻る。
                for file in (Path(dest).parent / "退避").iterdir():
                    shutil.move(file, Path(dest).parent / file.name)
                self.w.load_from(dest)
                self.assertEqual((self.w.last_video, self.w.last_illustration), (video, art))
                self.w.new_project()

    def test_new_video_replaces_the_missing_one(self):
        dest, video, art = self._idle_project()
        self._open_without(dest, video, art)
        other = Path(dest).parent / "取り込み.mp4"
        other.touch()
        self._import(other)
        self.w.save_to(dest)
        self.assertEqual(self._lasts(dest), {"last_video": "取り込み.mp4"})

    def test_missing_art_is_not_attached_to_another_video(self):
        dest, video, art = self._idle_project()
        self._open_without(dest, art)
        self.assertEqual(self.w.last_video, video)
        other = Path(dest).parent / "取り込み.mp4"
        other.touch()
        self._import(other)
        self.w.save_to(dest)
        self.assertEqual(self._lasts(dest), {"last_video": "取り込み.mp4"})

    def test_missing_places_are_not_carried_into_a_new_project(self):
        dest, video, art = self._idle_project()
        self._open_without(dest, video, art)
        self.w.new_project()
        self.assertEqual(self._lasts(self._saved("新規.json")), {})


class LaterVersionItemsTest(EditorCase):
    """後の版が足した項目のあるプロジェクトを、開いて保存し直す。"""

    LATER = {"zzz": 1, "future": {"a": [1, "二"], "場所": "素材/x.png"}}

    def _later_project(self, name="後の版.json", **more):
        dest = self.root / name
        dest.write_text(json.dumps({"frames": [Path(f).name for f in self.frames], "fps": 24,
                                    "segments": [{"seconds": 1.0, "transition": "inbetween"}],
                                    **self.LATER, **more}, ensure_ascii=False), encoding="utf-8")
        return str(dest)

    def test_items_of_a_later_version_survive_open_and_save(self):
        dest = self._later_project()
        self.w.load_from(dest)
        message = self.w.statusBar().currentMessage()
        self.assertIn("この版では使わない項目があります（保存しても残ります）", message)
        self.assertIn("future, zzz", message)
        self.w.fps.setValue(30)
        self.w.save_to(dest)
        saved = json.loads(Path(dest).read_text(encoding="utf-8"))
        self.assertEqual(saved["fps"], 30)
        self.assertEqual({key: saved[key] for key in self.LATER}, self.LATER)
        self.assertEqual(sorted(saved), ["fps", "frames", "future", "segments", "zzz"])
        # 開き直しても、同じ中身のまま残る。
        self.w.load_from(dest)
        self.w.save_to(dest)
        self.assertEqual(json.loads(Path(dest).read_text(encoding="utf-8")), saved)

    def test_items_go_with_the_project_when_saved_under_another_name(self):
        self.w.load_from(self._later_project())
        other = self._saved("別名.json")
        saved = json.loads(Path(other).read_text(encoding="utf-8"))
        self.assertEqual({key: saved[key] for key in self.LATER}, self.LATER)

    def test_items_are_not_carried_into_another_project(self):
        self.w.load_from(self._later_project())
        self.w.new_project()
        self.assertEqual(sorted(json.loads(Path(self._saved("新規.json")).read_text(encoding="utf-8"))),
                         ["fps", "frames", "segments"])
        self.w.load_from(self._later_project("別.json"))
        plain = self.root / "ふつう.json"
        plain.write_text(json.dumps({"frames": [], "fps": 24, "segments": []}), encoding="utf-8")
        self.w.load_from(str(plain))
        self.w.save_to(str(plain))
        self.assertEqual(sorted(json.loads(plain.read_text(encoding="utf-8"))), ["fps", "frames", "segments"])

    def test_loader_returns_the_skipped_items_with_their_values(self):
        dest = self._later_project()
        project = load_project(dest, allow_incomplete=True)
        self.assertEqual(project.ignored, ["future", "zzz"])
        self.assertEqual(project.extra, self.LATER)
        self.assertEqual(load_project(self._saved("なし.json"), allow_incomplete=True).extra, {})
        # 動画に組み立てる側（編集画面の外）は、今までどおり、分からない項目のあるファイルを断る。
        with self.assertRaisesRegex(ValueError, "分からない項目"):
            load_project(dest)


class OpenNoticeTest(EditorCase):
    """プロジェクトを開いたときの知らせを、幅 1100 の窓で最後まで読める。"""

    REQUEST = {"prompt": "海", "source": None, "seconds": 4, "fps": 24, "size": [640, 360], "crf": 18,
               "engine": "vace", "seed": 41, "motion": 0.55, "density": 4, "anchor": False, "plan": None,
               "reference": "素材/立ち絵_正面_最終版.png", "model_path": "", "model_profile": "", "stabilize": False}

    def setUp(self):
        super().setUp()
        self.w.resize(1100, 700)
        self.app.processEvents()
        # 利用者のフォルダーによくある深さの場所に、プロジェクトを置く。
        self.deep = self.root / "Users" / "yamada" / "Documents" / "MovieMaker" / "プロジェクト" / \
            "2026年12月の作品" / "海辺のボールの動画（依頼主に見せる版）" / "書き出しの前の作業用のフォルダー"
        self.deep.mkdir(parents=True)

    def _open(self, **items):
        dest = self.deep / "作品.json"
        dest.write_text(json.dumps({"frames": [], "fps": 24, "segments": [], **items}, ensure_ascii=False),
                        encoding="utf-8")
        self.w.load_from(str(dest))
        self.app.processEvents()
        bar = self.w.statusBar()
        message = bar.currentMessage()
        # 状態の欄は、収まらない文を右端で切る。欄の幅に収まっていることを確かめる。
        self.assertLessEqual(bar.fontMetrics().horizontalAdvance(message), bar.width() - 20, message)
        # 知らせの窓は、閉じると無くなる。残した窓は、編集画面を閉じるときに一緒に閉じる。
        return message, [box for box in self.w.findChildren(QMessageBox) if box.isVisible()]

    def test_one_notice_shows_the_file_name_first_in_the_status_bar(self):
        message, boxes = self._open(last_video="書き出し/海辺のボール_第2案.mp4")
        self.assertEqual(boxes, [])
        self.assertTrue(message.startswith("作成した動画が見つかりません: 海辺のボール_第2案.mp4（場所: "), message)
        self.assertTrue(message.endswith("書き出し）"), message)

    def test_short_place_is_shown_whole(self):
        dest = self.root / "作品.json"
        dest.write_text(json.dumps({"frames": [], "fps": 24, "segments": [], "last_video": "b.mp4"}), encoding="utf-8")
        self.w.load_from(str(dest))
        self.assertEqual(self.w.statusBar().currentMessage(), f"作成した動画が見つかりません: b.mp4（場所: {self.root}）")

    def test_two_or_three_notices_are_listed_in_a_window(self):
        for count, items in ((2, {}), (3, {"future_item": 1})):
            with self.subTest(count=count):
                message, boxes = self._open(last_video="書き出し/海辺のボール_第2案.mp4",
                                            last_request=self.REQUEST, **items)
                self.assertIn(f"{count} 件", message)
                self.assertEqual(len(boxes), 1)
                lines = boxes[0].text().split("\n")
                heads = [line for line in lines if line.startswith("・")]
                self.assertEqual(len(heads), count, lines)
                self.assertIn("・作成した動画が見つかりません: 海辺のボール_第2案.mp4", heads)
                self.assertIn("・資料絵が見つかりません: 立ち絵_正面_最終版.png", heads)
                if count == 3:
                    self.assertIn("・この版では使わない項目があります（保存しても残ります）: future_item", heads)
                # 窓は、幅 1100 の窓からはみ出さない。
                self.assertLessEqual(boxes[0].sizeHint().width(), 1100)
                boxes[0].close()

    def test_replaced_instructions_are_told_next_to_a_missing_file(self):
        """書きかけの指示を替えた知らせは、見つからない知らせと並べて出す。隠れると、書きかけを戻せると分からない。"""
        ball = {**self.REQUEST, "prompt": "赤いボール", "reference": "", "engine": "simple"}
        picture = {**ball, "reference": "立ち絵_正面_最終版.png"}
        for missing, items in (("作成した動画が見つかりません: 無い.mp4", dict(last_request=ball)),
                               ("資料絵が見つかりません: 立ち絵_正面_最終版.png", dict(last_request=picture))):
            with self.subTest(missing):
                self.w.new_project()
                self.w.instructions.prompt.setPlainText("書きかけの文")
                message, boxes = self._open(last_video="無い.mp4", **items)
                self.assertEqual(self.w.instructions.prompt.toPlainText(), "赤いボール")
                self.assertRegex(message, "[23] 件")
                self.assertEqual(len(boxes), 1)
                text = boxes[0].text()
                self.assertIn(missing, text)
                # 文の途中で切らない。戻し方が読めないと、知らせる意味が無い
                self.assertIn(FIELDS_REPLACED, "".join(text.replace("\n　", "\n").split("\n")))
                self.assertLessEqual(boxes[0].sizeHint().width(), 1100)
                boxes[0].close()
                self.w.new_project()
                self.assertEqual(self.w.instructions.prompt.toPlainText(), "書きかけの文")
                self.w.instructions.prompt.clear()

    def test_unchanged_instructions_are_not_told(self):
        """書きかけが無いときは、替えた知らせを足さない。"""
        ball = {**self.REQUEST, "prompt": "赤いボール", "reference": "", "engine": "simple"}
        self.w.instructions.prompt.clear()
        message, boxes = self._open(last_video="無い.mp4", last_request=ball)
        self.assertEqual(boxes, [])
        self.assertTrue(message.startswith("作成した動画が見つかりません: 無い.mp4"), message)

    def test_notice_window_does_not_stop_the_opening(self):
        """知らせの窓が出ていても、開く処理は最後まで進む（窓を閉じるまで待たない）。"""
        self._open(last_video="無い.mp4", last_illustration="無い.png")
        self.assertEqual(self.w.project_path, str(self.deep / "作品.json"))
        self.assertFalse(self.w.dirty)

    def test_very_long_name_does_not_run_off_the_status_bar(self):
        message, boxes = self._open(last_video="長い" * 2500 + ".mp4")
        self.assertEqual(boxes, [])
        self.assertTrue(message.startswith("作成した動画が見つかりません: 長い長い"), message[:40])


class PlaceCheckTest(EditorCase):
    """手で書き換えたプロジェクトの場所が、動画・資料絵として読める物だけを受け入れる。"""

    REQUEST = {"prompt": "海", "source": None, "seconds": 4, "fps": 24, "size": [640, 360], "crf": 18,
               "engine": "vace", "seed": 41, "motion": 0.55, "density": 4, "anchor": False, "plan": None,
               "reference": "", "model_path": "", "model_profile": "", "stabilize": False}

    def _open(self, **items):
        dest = self.root / "手書き.json"
        dest.write_text(json.dumps({"frames": [], "fps": 24, "segments": [], **items}, ensure_ascii=False),
                        encoding="utf-8")
        self.w.load_from(str(dest))
        self.app.processEvents()
        boxes = [box for box in self.w.findChildren(QMessageBox) if box.isVisible()]
        notice = self.w.statusBar().currentMessage() + "".join(box.text() for box in boxes)
        for box in boxes:
            box.close()
        return notice

    def _video(self):
        """動画として読めるファイル。この試験は ffmpeg の有無に頼らないよう、中身の確認を通す。"""
        video = self.root / "動画.mp4"
        video.touch()
        self.enterContext(patch("moviemaker.desktop.first_frame_png", return_value=b""))
        self.enterContext(patch("moviemaker.desktop._ffmpeg_found", return_value=False))
        return video

    def test_picture_is_not_taken_as_the_created_video(self):
        for name in ("絵.png", "絵.JPG", "絵.webp"):
            with self.subTest(name=name):
                shutil.copy(self.frames[0], self.root / name)
                notice = self._open(last_video=name)
                self.assertEqual(self.w.last_video, "")
                self.assertTrue(self.w._created_preview.isNull())
                self.assertIn(f"作成した動画を読み込めません: {name}", notice)

    def test_file_that_is_not_a_picture_is_not_taken_as_reference_art(self):
        video = self._video()
        text = self.root / "メモ.png"
        text.write_text("絵ではありません", encoding="utf-8")
        notice = self._open(last_video=video.name, last_illustration=text.name)
        self.assertEqual((self.w.last_video, self.w.last_illustration), (str(video), ""))
        self.assertIn("資料絵を読み込めません: メモ.png", notice)

        notice = self._open(last_video=video.name, last_request={**self.REQUEST, "reference": text.name})
        self.assertEqual((self.w.artwork, self.w.last_illustration), ("", ""))
        self.assertEqual(self.w.art_button.text(), "＋ 資料絵を選ぶ")
        self.assertIn("資料絵を読み込めません: メモ.png", notice)

    def test_real_picture_is_still_taken_as_reference_art(self):
        video = self._video()
        self.assertNotIn("資料絵", self._open(last_video=video.name, last_illustration=Path(self.frames[0]).name))
        self.assertEqual(self.w.last_illustration, self.frames[0])
        self._open(last_video=video.name, last_request={**self.REQUEST, "reference": Path(self.frames[1]).name})
        self.assertEqual(self.w.artwork, self.frames[1])

    def test_reference_art_is_checked_without_reading_the_whole_file(self):
        """大きさだけを読む。とても大きいファイルを指されても、全体を読み込まない。

        経過時間では見ない。ウイルス対策が、開くたびにファイルの全体を調べる PC では、アプリが読まなくても時間がかかる。"""
        video = self._video()
        big, size = self.root / "大きい.png", 512 * 1024 ** 2
        with open(big, "wb") as handle:
            handle.truncate(size)
        before = bytes_read()
        with open(big, "rb") as handle:
            handle.read(8 * 1024 ** 2)
        self.assertGreaterEqual(bytes_read() - before, 8 * 1024 ** 2)  # 読んだ量を、測れている
        before = bytes_read()
        notice = self._open(last_video=video.name, last_illustration=big.name)
        self.assertLess(bytes_read() - before, 32 * 1024 ** 2)
        self.assertEqual(self.w.last_illustration, "")
        self.assertIn("資料絵を読み込めません: 大きい.png", notice)


if __name__ == "__main__":
    unittest.main()
