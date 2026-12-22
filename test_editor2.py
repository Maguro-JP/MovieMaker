"""編集画面の、閉じるときの確認・確認の窓の言葉・プロジェクトの読み書きの確認。"""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from moviemaker.desktop import Editor, create_application
    from moviemaker.instruction import Request
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QFileDialog, QMessageBox
except ModuleNotFoundError as exc:
    if exc.name not in ("PySide6", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets"):
        raise
    Editor = None

from moviemaker.pipeline import find_ffmpeg
from moviemaker.pngcodec import write_png
from moviemaker.project import load_project


@unittest.skipIf(Editor is None, "Desktop UI requires PySide6")
class EditorCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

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

    def _create(self, name="作成.mp4", **options):
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        dest = str(self.root / name)
        self.w.start_instruction(Request("海辺で緑のボールが跳ねる", None, 1, 8, dest, seed=73, **options))
        self._wait_for(lambda: self.w._instruction_job is None)
        self.assertEqual(self.w._instruction_result, (dest, "", False))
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


if __name__ == "__main__":
    unittest.main()
