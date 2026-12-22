"""編集画面の普段の操作（書き出しの失敗、窓の大きさの復元、取り消し・やり直し）の確認。"""
import os
import sys
from pathlib import Path
import tempfile
import time
import unittest

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from moviemaker.desktop import Editor, create_application
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QWidget
except ModuleNotFoundError as exc:
    if exc.name not in ("PySide6", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets"):
        raise
    Editor = None

from moviemaker.pngcodec import write_png


@unittest.skipIf(Editor is None, "Desktop UI requires PySide6")
class EditorAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ini = str(self.root / "editor.ini")
        self.w = self._editor()
        self.paths = []
        for i, color in enumerate((b"\xf0\x10\x10", b"\x10\xa0\x20", b"\x20\x20\xf0")):
            path = str(self.root / f"素材{i}.png")
            write_png(path, 64, 36, color * (64 * 36))
            self.paths.append(path)

    def _editor(self):
        editor = Editor(settings=QSettings(self.ini, QSettings.Format.IniFormat))
        # 終了時の「保存しますか」を出さずに閉じる。
        self.addCleanup(lambda: (setattr(editor, "dirty", False), editor.close()))
        editor.show()
        self.app.processEvents()
        return editor

    def _export(self, destination):
        errors = []
        self.w.export_error = errors.append
        self.w.export_to(str(destination))
        limit = time.monotonic() + 60
        while self.w.job is not None and time.monotonic() < limit:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()
        return errors

    def test_export_to_missing_folder_explains_in_japanese_without_temp_name(self):
        self.w.add_frames(self.paths[:2])
        errors = self._export(self.root / "消えたフォルダー" / "動画.mp4")
        self.assertEqual(len(errors), 1)
        self.assertIn("保存先のフォルダーが見つかりません", errors[0])
        self.assertNotIn("Errno", errors[0])
        self.assertNotIn(".moviemaker-", errors[0])

    def test_export_after_frame_was_moved_names_the_frame(self):
        self.w.add_frames(self.paths[:2])
        os.remove(self.paths[1])
        errors = self._export(self.root / "動画.mp4")
        self.assertEqual(len(errors), 1)
        self.assertIn("素材が見つかりません: 素材1.png", errors[0])
        self.assertNotIn("Errno", errors[0])
        self.assertFalse((self.root / "動画.mp4").exists())

    def test_existing_file_message_is_kept(self):
        self.w.add_frames(self.paths[:2])
        target = self.root / "既存.mp4"
        target.write_bytes(b"old")
        errors = self._export(target)
        self.assertEqual(len(errors), 1)
        self.assertIn("同名の動画を上書きしません", errors[0])
        self.assertEqual(target.read_bytes(), b"old")

    def test_window_size_and_position_survive_restart(self):
        self.w.resize(760, 520)
        self.w.move(10, 20)
        self.app.processEvents()
        self.w.close()
        reopened = self._editor()
        self.assertEqual((reopened.width(), reopened.height()), (760, 520))
        self.assertEqual(reopened.pos().x(), 10)

    def test_undo_and_redo_restore_removed_frame_and_segment(self):
        w = self.w
        w.add_frames(self.paths)
        w.timeline.setCurrentRow(0)
        w.transition.setCurrentIndex(w.transition.findData("dissolve"))
        w.seconds.setValue(2.0)
        w.seconds.setValue(2.5)
        w.timeline.setCurrentRow(1)
        w.remove_current()
        self.assertEqual(len(w.paths), 2)
        self.assertTrue(w.undo_action.isEnabled())

        w.undo_action.trigger()
        self.assertEqual(w.paths, [os.path.abspath(p) for p in self.paths])
        self.assertEqual(w.segments[0].transition, "dissolve")
        self.assertEqual(w.segments[0].seconds, 2.5)
        self.assertEqual(w.timeline.currentRow(), 1)
        # 数値の連続入力は 1 回で戻る。
        w.undo_action.trigger()
        self.assertEqual(w.segments[0].seconds, 1.0)
        self.assertEqual(w.segments[0].transition, "dissolve")
        w.undo_action.trigger()
        self.assertEqual(w.segments[0].transition, "inbetween")
        w.undo_action.trigger()
        self.assertEqual(w.paths, [])
        self.assertFalse(w.undo_action.isEnabled())

        for _ in range(4):
            w.redo_action.trigger()
        self.assertEqual(len(w.paths), 2)
        self.assertEqual(w.segments[0].seconds, 2.5)
        self.assertFalse(w.redo_action.isEnabled())

    def test_undo_restores_fps_and_order_and_resets_on_new_project(self):
        w = self.w
        w.add_frames(self.paths[:2])
        w.fps.setValue(30)
        w.timeline.setCurrentRow(0)
        w.move_frame(1)
        w.undo()
        self.assertEqual(w.paths[0], os.path.abspath(self.paths[0]))
        w.undo()
        self.assertEqual(w.fps.value(), 24)
        w.dirty = False
        w.new_project()
        self.assertFalse(w.undo_action.isEnabled())
        self.assertFalse(w.redo_action.isEnabled())

    def test_ctrl_z_in_text_field_edits_text_not_timeline(self):
        w = self.w
        w.add_frames(self.paths[:2])
        w._show_editor_tab(0)
        prompt = w.instructions.prompt
        prompt.setFocus()
        self.app.processEvents()
        QTest.keyClicks(prompt, "sunset")
        QTest.keyClick(prompt, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.app.processEvents()
        self.assertEqual(len(w.paths), 2)
        self.assertNotEqual(prompt.toPlainText(), "sunset")


    def test_close_waits_for_export_then_closes(self):
        self.w.add_frames(self.paths[:2])
        self.w.dirty = False
        destination = self.root / "out.mp4"
        self.w.export_error = lambda e: None
        self.w.export_to(str(destination))
        self.assertIsNotNone(self.w.job)
        self.w.close()
        self.assertTrue(self.w.isVisible())
        self.assertIn("閉じます", self.w.statusBar().currentMessage())
        limit = time.monotonic() + 60
        while self.w.job is not None and time.monotonic() < limit:
            self.app.processEvents()
            time.sleep(0.01)
        self.app.processEvents()
        self.assertFalse(self.w.isVisible())
        self.assertTrue(destination.exists())

@unittest.skipIf(Editor is None, "Desktop UI requires PySide6")
class SaveAsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.w = Editor(settings=QSettings(str(self.root / "e.ini"), QSettings.Format.IniFormat))
        self.addCleanup(lambda: (setattr(self.w, "dirty", False), self.w.close()))

    def _add_frame(self):
        from moviemaker.pngcodec import write_png
        path = self.root / "frame.png"
        write_png(str(path), 4, 4, bytes(48))
        self.w.add_frames([str(path)])

    def test_save_as_writes_new_file_and_switches_target(self):
        from unittest import mock
        first, second = self.root / "a.json", self.root / "b"
        self._add_frame()  # 空のプロジェクトは保存しないため、1 枚入れておく。
        self.w.save_to(str(first))
        with mock.patch("moviemaker.desktop.QFileDialog.getSaveFileName",
                        return_value=(str(second), "")) as dialog:
            self.assertTrue(self.w.save_project_as())
        dialog.assert_called_once()
        self.assertTrue((self.root / "b.json").exists())
        self.assertTrue(self.w.project_path.endswith("b.json"))

    def test_save_as_cancel_keeps_target(self):
        from unittest import mock
        first = self.root / "a.json"
        self._add_frame()
        self.w.save_to(str(first))
        with mock.patch("moviemaker.desktop.QFileDialog.getSaveFileName", return_value=("", "")):
            self.assertFalse(self.w.save_project_as())
        self.assertEqual(self.w.project_path, str(first))

    def test_menu_has_save_as(self):
        titles = [a.text() for a in self.w.menuBar().actions()[0].menu().actions()]
        self.assertIn("名前を付けて保存", titles)


if __name__ == "__main__":
    unittest.main()
