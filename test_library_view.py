"""「作った動画」の窓: 開く、探す、選ぶ、消す、戻す、名前を変える、片付ける。本物のごみ箱と、利用者のファイルには触らない。"""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QRect, QSettings, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QInputDialog, QPushButton

from moviemaker import cleanup, disposal, getting_started, library, library_view, thumbnails
from moviemaker.desktop import Editor, create_application
from moviemaker.library_view import LibraryView, date_text, length_text
from moviemaker.media_check import first_frame_png
from moviemaker.pipeline import ffmpeg_run


class Case(unittest.TestCase):
    def setUp(self):
        self.app = create_application()
        self.root = Path(os.path.realpath(self.enterContext(tempfile.TemporaryDirectory(ignore_cleanup_errors=True))))
        self.enterContext(patch.dict(os.environ, {"MOVIEMAKER_LOG_DIR": str(self.root / "logs"), "LOCALAPPDATA": str(self.root / "local"),
                                                  "HF_HOME": str(self.root / "hf")}))
        self.enterContext(patch.object(getting_started, "needs_setup", return_value=False))
        self.enterContext(patch.object(getting_started, "available_area", return_value=QRect(0, 0, 1024, 560)))
        self.enterContext(patch.object(disposal, "to_trash", self.trash))
        self.picture = self.enterContext(patch.object(thumbnails, "picture_of", return_value=(QImage(16, 9, QImage.Format.Format_RGB32), 4.0)))
        self.ask = self.enterContext(patch.object(LibraryView, "ask", return_value=False))
        self.videos = self.root / "Videos"
        self.videos.mkdir()
        self.settings = QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat)
        self.settings.setValue("video/default-folder", str(self.videos))
        self.trashed, self.hides_place = [], False

    def trash(self, path):
        folder = self.root / "ごみ箱"
        folder.mkdir(exist_ok=True)
        kept = folder / f"{len(self.trashed)}-{Path(path).name}"
        os.rename(path, kept)
        self.trashed.append(str(path))
        return "" if self.hides_place else str(kept)

    def wait(self, ready, seconds=20):
        """別のスレッドの知らせを待つ。QTest.qWait は、GIL を持ったまま待つので使わない。"""
        end = time.monotonic() + seconds
        while not ready() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(.005)
        self.assertTrue(ready())

    def movie(self, name, prompt="海", size=10, made=None, **more):
        path = self.videos / name
        path.write_bytes(b"0" * size)
        library.restore(self.settings, {"path": str(path), "prompt": prompt, "made": made or time.time(), "size_bytes": size, **more})
        return str(path)

    def open(self, count=0):
        for i in range(count):
            self.movie(f"{i}.mp4", f"{i} 番の海", 10 + i, made=1000 + i, engine="turbo")
        self.editor = Editor(self.settings)
        self.addCleanup(self.editor.deleteLater)
        self.addCleanup(self.shut)
        self.editor.show()
        self.editor.library_action.trigger()
        view = self.editor.library
        self.wait(lambda: not view._lookers)
        return view

    def shut(self):
        self.editor._instruction_job = self.editor.job = None
        self.editor.dirty = False
        self.editor.close()

    def names(self, view):
        return [Path(entry["path"]).name for entry in view.model.rows]

    def idle(self, view):
        self.wait(lambda: view.task is None and not view._lookers)

    def pick(self, view, *names):
        view._select({str(self.videos / name) for name in names}, str(self.videos / names[0]))


class OpenTest(Case):
    def test_one_press_from_every_place(self):
        view = self.open(1)
        editor = self.editor
        for button in (editor.start_library, editor.history_all):
            view.close()
            button.click()
            self.assertTrue(view.isVisible())
        self.assertIs(editor.library, view)

    def test_five_hundred_movies_open_within_a_second(self):
        for i in range(500):
            self.movie(f"{i}.mp4", f"{i} 番の海", made=1000 + i, engine="turbo")
        self.editor = Editor(self.settings)
        self.addCleanup(self.editor.deleteLater)
        self.addCleanup(self.shut)
        self.editor.show()
        began = time.perf_counter()
        self.editor.library_action.trigger()
        view = self.editor.library
        view.view.viewport().grab()
        took = time.perf_counter() - began
        self.assertEqual(view.model.rowCount(), 500)
        self.assertLess(took, 1)
        asked = []
        with patch.object(view.thumbnails, "ask", asked.append):
            view.model.asked.clear()
            view.model.pictures.clear()
            view.view.verticalScrollBar().setValue(view.view.verticalScrollBar().maximum())
            began = time.perf_counter()
            view.view.viewport().grab()
            self.assertLess(time.perf_counter() - began, .3)
        self.wait(lambda: not view._lookers)
        self.assertLess(len(asked), 60)  # 見えている物の絵だけを作る

    def test_the_first_movies_and_the_words_when_there_are_none(self):
        view = self.open()
        self.assertEqual(view.pages.currentIndex(), 1)
        self.assertIn("動画を作る", view.empty.text())
        (self.videos / "MovieMaker_20261224_101112.mp4").write_bytes(b"x")  # 前の版で作り、記録が残っていない動画
        view.load()
        self.idle(view)
        self.assertEqual(self.names(view), ["MovieMaker_20261224_101112.mp4"])

    def test_search_order_and_selection(self):
        self.movie("a.mp4", "夕暮れの海", 500, made=3)
        self.movie("b.mp4", "雪の森", 900, made=2)
        self.movie("c.mp4", library.EXPORTED, 100, made=1)
        view = self.open()
        self.assertEqual(self.names(view), ["a.mp4", "b.mp4", "c.mp4"])
        view.order.setCurrentIndex(1)
        self.assertEqual(self.names(view), ["b.mp4", "a.mp4", "c.mp4"])
        self.pick(view, "a.mp4")
        view.search.setText("海")
        self.assertEqual(self.names(view), ["a.mp4"])
        self.assertEqual([e["prompt"] for e in view.selected()], ["夕暮れの海"])
        view.search.setText("書き出し")
        self.assertEqual(self.names(view), ["c.mp4"])
        view.search.setText("無い")
        self.assertIn("「無い」に合う動画はありません", view.empty.text())
        view.search.clear()
        view.every.click()
        self.assertEqual(len(view.selected()), 3)
        view.every.click()
        self.assertEqual(view.selected(), [])

    def test_nothing_is_cut_on_a_low_screen(self):
        view = self.open(3)
        self.pick(view, "0.mp4")
        for tab in (0, 1):
            view.tabs.setCurrentIndex(tab)
            self.wait(lambda: view.cleanup.task is None)
            self.assertLessEqual((view.width() <= 1024, view.height() <= 520), (True, True))
            for button in view.findChildren(QPushButton):
                if button.isVisible():
                    self.assertEqual(button.visibleRegion().boundingRect().size(), button.size(), button.text())
                    self.assertGreaterEqual(button.width(), button.minimumSizeHint().width(), button.text())

    def test_words_for_length_and_date(self):
        self.assertEqual([length_text(n) for n in (0, 4, 4.5, 12.2, 75)], ["", "4 秒", "4.5 秒", "12 秒", "1:15"])
        now = time.mktime((2026, 12, 25, 12, 0, 0, 0, 0, -1))
        self.assertEqual([date_text(None), date_text(now, now), date_text(now - 400 * 86400, now)], ["日付なし", "12/25 12:00", "2025/11/20"])


class DeleteTest(Case):
    def test_movies_go_to_the_trash_without_a_question_and_come_back(self):
        view = self.open(4)
        self.editor._add_history({"path": str(self.videos / "3.mp4"), "prompt": "3 番の海", "engine": "turbo"})
        self.idle(view)
        self.pick(view, "1.mp4", "3.mp4")
        QTest.keyClick(view.view, Qt.Key.Key_Delete)
        self.idle(view)
        self.ask.assert_not_called()
        self.assertEqual(self.names(view), ["2.mp4", "0.mp4"])
        self.assertEqual(self.editor._history_records, [])
        self.assertIn("2 本をごみ箱へ移しました", view.said.text())
        self.assertFalse(view.trash_button.isVisible())
        self.assertEqual(len(library.records(self.settings)), 2)
        QTest.keyClick(view.view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.idle(view)
        self.assertEqual(sorted(self.names(view)), ["0.mp4", "1.mp4", "2.mp4", "3.mp4"])
        self.assertTrue((self.videos / "3.mp4").is_file())
        self.assertEqual([Path(e["path"]).name for e in self.editor._history_records], ["3.mp4"])
        self.assertIn("2 本を元に戻しました", view.said.text())

    def test_delete_in_the_search_box_only_edits_the_words(self):
        view = self.open(2)
        self.pick(view, "0.mp4")
        view.search.setText("海")
        view.search.setCursorPosition(0)
        QTest.keyClick(view.search, Qt.Key.Key_Delete)
        self.assertEqual(view.search.text(), "")
        self.assertIsNone(view.task)
        self.assertEqual(self.trashed, [])
        QTest.keyClick(view.search, Qt.Key.Key_Return)
        self.assertTrue(view.isVisible())

    def test_the_way_to_the_trash_is_shown_when_it_cannot_be_put_back(self):
        view = self.open(1)
        self.hides_place = True
        self.pick(view, "0.mp4")
        view.delete()
        self.idle(view)
        self.assertTrue(view.trash_button.isVisible())
        view.undo_button.click()
        self.idle(view)
        self.assertIn("ごみ箱を開く", view.said.text())
        self.assertEqual(self.names(view), [])

    def test_a_movie_used_by_an_edit_is_asked_about(self):
        path = self.movie("a.mp4")
        from moviemaker.cutting import Clip, Movie
        Movie((Clip(path, 1000, 1000),)).save(self.videos / "旅の編集.movie.json")
        view = self.open()
        self.pick(view, "a.mp4")
        view.delete()
        self.idle(view)
        self.assertIn("旅の編集.movie.json", self.ask.call_args.args[1])
        self.assertTrue(Path(path).is_file())
        self.ask.return_value = True
        view.delete()
        self.idle(view)
        self.assertEqual(self.trashed, [path])

    def test_a_place_without_a_trash_is_asked_about_first(self):
        view = self.open(2)
        self.pick(view, "0.mp4", "1.mp4")
        with patch.object(disposal, "to_trash", side_effect=disposal.NoTrash("無い")):
            view.delete()
            self.idle(view)
            self.assertIn("元には戻せません", self.ask.call_args.args[1])
            self.assertEqual(len(self.names(view)), 2)
            self.assertIn("消していません", view.said.text())
            self.ask.return_value = True
            self.pick(view, "0.mp4")
            view.delete()
            self.idle(view)
        self.assertEqual(self.names(view), ["1.mp4"])
        self.assertFalse((self.videos / "0.mp4").exists())
        self.assertIn("完全に消しました", view.said.text())
        self.assertFalse(view.undo_button.isVisible())

    def test_missing_files_and_drives_only_leave_the_list(self):
        self.movie("無い.mp4")
        os.unlink(self.videos / "無い.mp4")
        library.restore(self.settings, {"path": str(self.root / "外したドライブ" / "a.mp4"), "prompt": "山", "made": 1})
        view = self.open()
        self.assertEqual({e["_state"] for e in view.model.rows}, {"gone", "away"})
        view.view.selectAll()
        view.delete()
        self.idle(view)
        self.assertEqual((self.names(view), self.trashed), ([], []))
        self.assertIn("ドライブにあるファイルは、消していません", view.said.text())
        view.undo()
        self.idle(view)
        self.assertEqual(len(self.names(view)), 2)

    def test_a_movie_being_used_stays(self):
        view = self.open(2)
        self.editor._instruction_job = MagicMock(request=MagicMock(destination="", source=str(self.videos / "0.mp4"), reference=""))
        self.pick(view, "0.mp4", "1.mp4")
        view.delete()
        self.idle(view)
        self.assertEqual(self.names(view), ["0.mp4"])
        self.assertIn("終わってから", view.said.text())

    def test_the_answer_arrives_on_the_screens_thread(self):
        view, seen = self.open(1), []
        with patch.object(LibraryView, "_discarded", lambda *_: seen.append(threading.current_thread() is threading.main_thread())), \
                patch.object(library, "discard", lambda *_, **__: seen.append(threading.current_thread() is threading.main_thread())):
            self.pick(view, "0.mp4")
            view.delete()
            self.idle(view)
        self.assertEqual(seen, [False, True])


class ActionTest(Case):
    def test_rename_updates_the_record_and_the_history(self):
        view = self.open(1)
        old = str(self.videos / "0.mp4")
        self.editor._add_history({"path": old, "prompt": "0 番の海", "engine": "turbo"})
        self.editor.last_video = old
        self.idle(view)
        self.pick(view, "0.mp4")
        with patch.object(QInputDialog, "getText", side_effect=[("a/b", True), ("朝の海", True)]) as asked:
            view.rename()
        self.assertIn("使えない文字", asked.call_args.args[2])
        self.idle(view)
        self.assertEqual(self.names(view), ["朝の海.mp4"])
        new = str(self.videos / "朝の海.mp4")
        self.assertEqual((self.editor._history_records[0]["path"], self.editor.last_video), (new, new))
        self.assertEqual([e["engine"] for e in library.records(self.settings)], ["turbo"])

    def test_the_request_goes_back_to_where_it_can_be_sent(self):
        self.movie("a.mp4", "夕暮れの海", engine="turbo", seconds=4)
        self.movie("b.mp4", "手を振る", engine="vace")
        self.movie("c.mp4", library.EXPORTED)
        view = self.open()
        self.pick(view, "a.mp4")
        view.reuse()
        self.assertEqual(self.editor.instructions.prompt.toPlainText(), "夕暮れの海")
        self.editor.open_library()
        self.pick(view, "b.mp4")
        view.reuse()
        self.assertEqual(self.editor.chat.input.toPlainText(), "手を振る")
        self.editor.open_library()
        self.pick(view, "c.mp4")
        self.assertFalse(view.actions_of["指示を再利用"].isEnabled())
        self.assertIn("記録がありません", view.actions_of["指示を再利用"].toolTip())

    def test_play_and_edit(self):
        view = self.open(3)
        self.pick(view, "1.mp4")
        with patch("moviemaker.playback.Playback") as player:
            QTest.keyClick(view.view, Qt.Key.Key_Return)
            self.assertEqual(player.call_args.args[0], str(self.videos / "1.mp4"))
            self.assertEqual(view._locked(), [str(player.return_value.source)])
            view._played(0, view.model.rows[0])
            player.return_value.player.setSource.assert_called_once()  # 閉じたあとに、ファイルを開いたままにしない
        self.pick(view, "0.mp4", "2.mp4")
        self.assertFalse(view.actions_of["再生"].isEnabled())
        with patch.object(self.editor, "open_studio") as studio:
            view.edit()
        self.assertEqual([Path(p).name for p in studio.call_args.kwargs["paths"]], ["2.mp4", "0.mp4"])

    def test_the_picture_of_a_removed_movie_leaves_the_first_screen(self):
        view = self.open(1)
        self.editor._created_video = str(self.videos / "0.mp4")
        self.pick(view, "0.mp4")
        view.delete()
        self.idle(view)
        self.assertEqual(self.editor._created_video, "")


class CleanupTest(Case):
    def junk(self):
        path = self.videos / ".moviemaker-ab12cd34.mp4"
        path.write_bytes(b"0" * 3_000_000)
        os.utime(path, (1, 1))
        return path

    def page(self):
        view = self.open(1)
        view.tabs.setCurrentIndex(1)
        self.wait(lambda: view.cleanup.task is None)
        return view.cleanup

    def test_safe_things_are_checked_and_removed_after_one_question(self):
        path = self.junk()
        page = self.page()
        self.assertEqual([item.kind for item in page.items(checked=True)], ["leftover"])
        self.assertIn("3 MB", page.remove.text())
        page.remove.click()
        self.assertTrue(path.is_file())  # 「やめる」を選んだ
        self.ask.return_value = True
        page.remove.click()
        self.wait(lambda: page.task is None)
        self.assertFalse(path.exists())
        self.assertIn("3 MB の空きを作りました", page.status.text())
        self.assertIn("元には戻せません", self.ask.call_args.args[1])

    def test_nothing_can_be_cleaned_while_a_movie_is_being_made(self):
        path = self.junk()
        page = self.page()
        self.editor._instruction_job = MagicMock()
        page._count()
        self.assertFalse(page.remove.isEnabled())
        self.assertIn("終わってから", page.remove.toolTip())
        self.ask.return_value = True
        page.start_removing()
        self.assertIsNone(page.task)
        self.assertTrue(path.is_file())

    def test_closing_the_app_waits_for_the_work(self):
        self.junk()
        page = self.page()
        with patch.object(cleanup, "scan", side_effect=lambda _w, _f, check: [check() or time.sleep(.01) for _ in range(500)]):
            page.look()
            self.assertIsNotNone(page.task)
            self.shut()
        self.assertIsNone(page.task)


class ThumbnailTest(unittest.TestCase):
    def test_a_real_movie_gives_a_picture_and_its_length_once(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "a.mp4"
        done = ffmpeg_run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=red:size=64x36:rate=8", "-t", "2", "-pix_fmt", "yuv420p", str(path)],
                          capture_output=True)
        self.assertEqual(done.returncode, 0)
        self.assertTrue(first_frame_png(path))
        maker = thumbnails.Thumbnails(folder=root / "絵")
        image, seconds = maker.make(str(path))
        self.assertEqual((image.width() / image.height() > 1.7, seconds), (True, 2))
        with patch.object(thumbnails, "picture_of") as again:
            self.assertEqual(maker.make(str(path))[1], 2)
            again.assert_not_called()
        self.assertTrue(maker.make(str(root / "無い.mp4"))[0].isNull())


if __name__ == "__main__":
    unittest.main()
