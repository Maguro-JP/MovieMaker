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
from PySide6.QtWidgets import QInputDialog, QLabel, QMessageBox, QPushButton

from moviemaker import cleanup, disposal, getting_started, library, library_view, thumbnails
from moviemaker.desktop import Editor, create_application
from moviemaker.library_view import LibraryView, date_text, length_text
from moviemaker.media_check import first_frame_png
from moviemaker.pipeline import ffmpeg_run

REAL_ASK = LibraryView.ask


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
            self.assertLess(time.perf_counter() - began, 1)  # 混んだ PC でも落ちない幅。全部を作っていないことは、下の数で見る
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

    def test_every_delete_comes_back_one_by_one_from_anywhere(self):
        view = self.open(5)
        view.activateWindow()
        for name in ("0.mp4", "1.mp4"):
            self.pick(view, name)
            view.findChild(QPushButton, "delete").setFocus()
            view.findChild(QPushButton, "delete").click()
            self.idle(view)
        self.pick(view, "2.mp4")
        with patch.object(QInputDialog, "getText", return_value=("朝の海", True)):
            view.rename()
        self.idle(view)
        self.assertIn("変えました", view.said.text())
        self.assertTrue(view.undo_button.isVisible())
        self.assertIn("前の削除", view.undo_button.text())
        for focus, name in ((view.tabs.tabBar(), "1.mp4"), (view.detail, "0.mp4")):
            focus.setFocus()
            QTest.keyClick(focus, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
            self.idle(view)
            self.assertIn(name, self.names(view))
        self.assertEqual(len(self.names(view)), 5)
        self.assertFalse(view.undo_button.isVisible())

    def test_undo_in_the_search_box_brings_back_the_words(self):
        view = self.open(1)
        view.activateWindow()
        self.pick(view, "0.mp4")
        view.delete()
        self.idle(view)
        view.search.setFocus()
        QTest.keyClicks(view.search, "a")
        QTest.keyClick(view.search, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual((view.search.text(), view.task, self.names(view)), ("", None, []))

    def test_a_failed_undo_can_be_pressed_again(self):
        view = self.open(3)
        for name in ("0.mp4", "1.mp4"):
            self.pick(view, name)
            view.delete()
            self.idle(view)
        other = self.videos / "1.mp4"
        other.write_bytes(b"another movie")
        view.undo_button.click()
        self.idle(view)
        self.assertIn("同じ名前", view.said.text())
        self.assertTrue(view.undo_action.isEnabled() and view.undo_button.isVisible())
        view.undo_button.click()  # どけずに押しても、次は、その前の削除に進める
        self.idle(view)
        view.undo_button.click()
        self.idle(view)
        self.assertIn("0.mp4", self.names(view))
        other.unlink()
        view.undo_button.click()
        self.idle(view)
        self.assertEqual(sorted(self.names(view)), ["0.mp4", "1.mp4", "2.mp4"])
        self.assertEqual({e["prompt"] for e in library.records(self.settings)}, {"0 番の海", "1 番の海", "2 番の海"})

    def test_undo_does_not_replace_the_record_of_another_movie(self):
        view = self.open(1)
        self.movie("a.mp4", "古い指示", 10)
        self.movie("b.mp4", "新しい指示", 20)
        os.unlink(self.videos / "a.mp4")
        view.load()
        self.idle(view)
        self.pick(view, "a.mp4")
        view.delete()
        self.idle(view)
        self.pick(view, "b.mp4")
        with patch.object(QInputDialog, "getText", return_value=("a", True)):
            view.rename()
        self.idle(view)
        view.undo()
        self.idle(view)
        entry, = (e for e in library.records(self.settings) if e["path"].endswith("a.mp4"))
        self.assertEqual((entry["prompt"], entry["size_bytes"]), ("新しい指示", 20))
        self.assertIn("a.mp4", view.said.text())
        self.assertNotIn("元に戻しました", view.said.text())
        self.assertFalse(view.undo_button.isVisible())

    def test_presses_during_an_undo_are_answered_in_order(self):
        view, real, order = self.open(5), library.bring_back, []
        for name in ("0.mp4", "1.mp4", "2.mp4", "3.mp4"):
            self.pick(view, name)
            view.delete()
            self.idle(view)

        def slow(result):
            order.append(Path(result.entry["path"]).name)
            time.sleep(.05)
            real(result)
        with patch.object(library, "bring_back", slow):
            for _ in range(3):
                QTest.keyClick(view.view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
            self.idle(view)
            self.assertEqual(order, ["3.mp4", "2.mp4", "1.mp4"])
            for name in order:
                self.assertIn(f"「{name}」", view.said.text())
            self.assertIn("3 本を元に戻しました", view.said.text())
            view.undo()
            self.idle(view)
        self.assertIn("「0.mp4」を元に戻しました", view.said.text())
        self.assertNotIn("1.mp4", view.said.text())
        self.assertEqual(len(self.names(view)), 5)
        self.assertFalse(view.undo_action.autoRepeat())  # 押し続けただけで、全部を戻さない

    def test_a_failed_undo_stops_the_presses_that_follow_and_says_so(self):
        view = self.open(3)
        for name in ("0.mp4", "1.mp4"):
            self.pick(view, name)
            view.delete()
            self.idle(view)
        (self.videos / "1.mp4").write_bytes(b"another movie")
        view.undo()
        view.undo()
        self.idle(view)
        self.assertIn("同じ名前", view.said.text())
        self.assertIn("続けて押した分", view.said.text())
        self.assertNotIn("0.mp4", self.names(view))
        self.assertTrue(view.undo_action.isEnabled())

    def test_the_search_taken_off_by_the_first_of_two_presses_is_told(self):
        view = self.open(4)
        for name in ("0.mp4", "1.mp4"):
            self.pick(view, name)
            view.delete()
            self.idle(view)
        view.search.setText("3 番")
        view.undo()
        view.undo()
        self.idle(view)
        self.assertIn("2 本を元に戻しました。見えるように、絞り込みを外しました。", view.said.text())

    def test_the_movie_that_came_back_is_seen(self):
        view = self.open(60)
        for name in ("2.mp4", "3.mp4"):
            self.pick(view, name)
            view.delete()
            self.idle(view)
        view.search.setText("40 番")
        view.undo()
        self.idle(view)
        self.assertEqual((view.search.text(), len(self.names(view))), ("", 59))
        self.assertIn("絞り込みを外しました", view.said.text())
        view.search.setText("番の海")  # 合う絞り込みは、そのまま残す
        view.view.verticalScrollBar().setValue(0)
        view.undo()
        self.idle(view)
        self.app.processEvents()
        self.assertEqual(view.search.text(), "番の海")
        entry, = view.selected()
        self.assertTrue(entry["path"].endswith("2.mp4"))
        shown = view.view.visualRect(view.model.index(view.model.rows.index(entry)))
        self.assertTrue(view.view.viewport().rect().contains(shown.adjusted(2, 2, -2, -2)))

    def test_a_choice_made_after_the_undo_stays(self):
        """戻した動画を選び直すと、あとから選んだ別の動画に使うつもりの「削除」が、戻した動画に効く。"""
        view = self.open(6)
        self.pick(view, "0.mp4")
        view.delete()
        self.idle(view)
        for number in range(3):  # 記録の無い動画は、調べ終わってから一覧に入る
            (self.videos / f"MovieMaker_20260101_00000{number}.mp4").write_bytes(b"x" * 30)
        gate, real = threading.Event(), library.discover

        def discover(*args, **options):
            gate.wait(10)
            return real(*args, **options)
        with patch.object(library, "discover", discover):
            view.undo()
            end = time.monotonic() + 10
            while not view._came and time.monotonic() < end:
                self.app.processEvents()
                time.sleep(.005)
            self.app.processEvents()  # 戻した動画を見える所に出し終えてから、選び直す
            self.pick(view, "5.mp4")
            gate.set()
            self.idle(view)
        self.assertEqual(len(view.model.rows), 9)
        self.assertEqual([Path(entry["path"]).name for entry in view.selected()], ["5.mp4"])

    def test_undo_does_not_give_the_record_to_an_unlisted_movie(self):
        view = self.open(1)
        path = self.videos / "0.mp4"
        path.unlink()
        view.load()
        self.idle(view)
        self.pick(view, "0.mp4")
        view.delete()
        self.idle(view)
        path.write_bytes(b"another movie of mine")
        view.undo()
        self.idle(view)
        self.assertEqual([e for e in library.records(self.settings) if e["path"].endswith("0.mp4")], [])
        self.assertNotIn("元に戻しました", view.said.text())

    def test_long_names_fit_in_the_question(self):
        view, seen = self.open(), []

        def look(box):
            label = box.findChild(QLabel, "qt_msgbox_label")
            box.show()
            self.app.processEvents()
            line = label.fontMetrics().horizontalAdvance("a" * 190)
            seen.append((label.sizeHint().width() < line, label.width() >= label.minimumSizeHint().width(), "a" * 190 in box.text().replace("\u200b", "")))
            box.hide()
            next(button for button in box.buttons() if button.text() == "やめる").click()
        with patch.object(QMessageBox, "exec", look):
            self.assertFalse(REAL_ASK(view, "題", f"・{'a' * 190}.mp4", "消す"))
        self.assertEqual(seen, [(True, True, True)])

    def test_a_replaced_movie_is_asked_about(self):
        view = self.open(1)
        path = self.videos / "0.mp4"
        path.write_bytes(b"another movie of mine")
        self.pick(view, "0.mp4")
        view.delete()
        self.idle(view)
        self.assertIn("0.mp4", self.ask.call_args.args[1])
        self.assertTrue(path.is_file())
        self.ask.return_value = True
        view.delete()
        self.idle(view)
        self.assertEqual(self.trashed, [str(path)])

    def test_an_edit_that_cannot_be_read_is_told(self):
        (self.videos / "旅.movie.json").write_text("{", encoding="utf-8")
        view = self.open(1)
        self.pick(view, "0.mp4")
        view.delete()
        self.idle(view)
        self.assertIn("旅.movie.json", view.said.text())

    def test_closing_the_app_while_deleting_keeps_the_result(self):
        view, real = self.open(2), self.trash
        with patch.object(disposal, "to_trash", lambda path: (time.sleep(.2), real(path))[1]):
            self.pick(view, "0.mp4")
            view._discard(view.selected())
            self.shut()
        self.assertEqual([Path(e["path"]).name for e in library.records(self.settings)], ["1.mp4"])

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

    def test_the_same_model_is_chosen_again(self):
        art = self.root / "猫.png"
        QImage(8, 8, QImage.Format.Format_RGB32).save(str(art))
        for engine in ("wan22", "ltx", "vace", "portrait"):
            self.movie(f"{engine}.mp4", f"{engine} の文", engine=engine, reference=str(art))
        view = self.open()
        for engine in ("wan22", "ltx", "vace", "portrait"):
            with self.subTest(engine=engine):
                self.editor.open_library()
                self.pick(view, f"{engine}.mp4")
                self.editor.chat.input.clear()
                view.reuse()
                self.assertEqual(self.editor.video_backend()[0], engine)
                self.assertEqual((self.editor.chat.input.toPlainText(), self.editor.artwork), (f"{engine} の文", str(art)))
        self.assertIn("切り替えられない", self.editor.reuse_request({"path": "x", "prompt": "海", "engine": "次の方式"}))
        self.assertIn("同じ作り方にはなりません", self.editor.conversation.entries[-1]["content"])

    def test_a_simple_animation_goes_back_to_the_request_tab(self):
        self.movie("a.mp4", "赤いボール")
        view = self.open()
        self.pick(view, "a.mp4")
        view.reuse()
        tab = self.editor.instructions
        self.assertEqual((tab.prompt.toPlainText(), tab.engine.currentData()), ("赤いボール", "simple"))

    def test_words_being_written_are_not_replaced_silently(self):
        self.movie("a.mp4", "手を振る", engine="vace")
        view = self.open()
        self.editor.chat.input.setPlainText("書きかけの大事な文")
        self.pick(view, "a.mp4")
        before = self.editor.video_mode.currentData()
        view.reuse()
        self.assertIn("書きかけの大事な文", self.ask.call_args.args[1])
        self.assertEqual((self.editor.chat.input.toPlainText(), self.editor.video_mode.currentData(), view.isVisible()), ("書きかけの大事な文", before, True))
        self.ask.return_value = True
        view.reuse()
        self.assertEqual(self.editor.chat.input.toPlainText(), "手を振る")

    def test_words_put_back_by_this_window_are_not_a_draft(self):
        for name, engine in (("a", "turbo"), ("b", "turbo"), ("c", "ltx"), ("d", "vace")):
            self.movie(f"{name}.mp4", f"{name} の文", engine=engine)
        view = self.open()
        for name in "abacdc":
            self.editor.open_library()
            self.idle(view)
            self.pick(view, f"{name}.mp4")
            view.reuse()
            field = self.editor.instructions.prompt if name in "ab" else self.editor.chat.input
            self.assertEqual(field.toPlainText(), f"{name} の文")
        self.editor.open_library()
        self.idle(view)
        self.pick(view, "a.mp4")
        view.delete()  # 記録が無くなっても、前に戻した文は書きかけではない
        self.idle(view)
        self.pick(view, "b.mp4")
        view.reuse()
        self.ask.assert_not_called()
        self.editor.instructions.prompt.setPlainText("b の文を直した")
        self.editor.open_library()
        self.idle(view)
        self.pick(view, "b.mp4")
        view.reuse()
        self.ask.assert_called_once()

    def test_the_picture_taken_off_by_a_simple_animation_is_told(self):
        self.movie("a.mp4", "赤いボール")
        art = self.root / "元.png"
        QImage(8, 8, QImage.Format.Format_RGB32).save(str(art))
        view = self.open()
        self.editor.instructions._use_source(str(art))
        self.pick(view, "a.mp4")
        view.reuse()
        self.assertIsNone(self.editor.instructions.reference)
        self.assertIn("元絵「元.png」を外しました", self.editor.statusBar().currentMessage())
        self.assertNotIn("元絵", self.editor.reuse_request({"path": "x", "prompt": "海"}))

    def test_recorded_values_beyond_the_fields_are_told(self):
        """B-231: 欄の範囲の外の秒数・fps・シードは、近い値にするか欄のままにして、そのことを伝える。"""
        self.open()
        tab = self.editor.instructions
        entry = {"path": "x", "prompt": "海", "engine": "turbo", "seconds": 200, "fps": 60, "seed": 2**31}
        tab.seconds.setValue(3)
        tab.fps.setValue(24)
        tab.seed.setValue(7)
        said = self.editor.reuse_request(entry)
        self.assertEqual((tab.seconds.value(), tab.fps.value(), tab.seed.value()), (180, 30, 7))
        for part in ("200 秒", "180 秒", "60 fps", "30 fps", str(2**31)):
            self.assertIn(part, said)

        self.editor.statusBar().clearMessage()
        self.editor._history_records = [entry]
        self.editor._refresh_history()
        self.editor.history_list.setCurrentRow(0)
        self.editor._reuse_history()
        self.assertIn("200 秒", self.editor.statusBar().currentMessage())

        self.assertIn(str(2**31), self.editor.reuse_request({**entry, "engine": "vace"}))  # 資料絵から作る方式は、シードだけを戻す
        said = self.editor.reuse_request({**entry, "seconds": 180, "fps": 30, "seed": 9})
        self.assertEqual((tab.seconds.value(), tab.fps.value(), tab.seed.value()), (180, 30, 9))
        self.assertNotIn("範囲", said)

    def test_opening_a_project_tells_the_fps_beyond_the_field(self):
        """B-231: プロジェクトの指示は 120 fps まで読めるが、欄は 30 fps まで。"""
        from moviemaker.desktop import _request_record
        from moviemaker.instruction import Request
        from moviemaker.project import Project
        made = self.movie("old.mp4")
        self.open()
        request = Request("灯台の波", None, 4, 60, str(made), size=(1280, 720), engine="turbo", seed=7)
        with patch.object(self.editor, "_show_open_notes") as notes:
            self.editor.set_project(Project([], last_video=str(made), last_request=_request_record(request)))
        self.assertEqual(self.editor.instructions.fps.value(), 30)
        self.assertIn("60 fps", "".join(text for text, _ in notes.call_args[0][0]))

    def test_the_reason_delete_waits_is_the_work_being_done(self):
        view, tip = self.open(1), lambda: view.actions_of["削除"].toolTip()
        self.pick(view, "0.mp4")
        with patch.object(QInputDialog, "getText", return_value=("朝", True)):
            view.rename()
            self.assertEqual(tip(), "使っている編集が無いかを確かめています。")
            self.idle(view)
        self.pick(view, "朝.mp4")
        view.delete()
        self.idle(view)
        view.undo()
        self.assertEqual(tip(), "元に戻しています。")
        self.idle(view)

    def test_long_names_and_words_do_not_widen_the_window(self):
        name = "a" * 190
        self.movie(f"{name}.mp4", "海の" * 300 + "終わり")
        view = self.open(1)
        width = view.width()
        self.pick(view, f"{name}.mp4")
        view.tell(f"名前を「{name}.mp4」に変えました。")
        self.app.processEvents()
        self.assertLessEqual((view.minimumSizeHint().width(), view.width()), (width, width))
        self.assertTrue(view.detail.toPlainText().endswith("終わり"))
        self.assertGreater(view.detail.verticalScrollBar().maximum(), 0)  # 続きがあると分かり、読める

    def test_the_screen_does_not_wait_while_edits_are_searched(self):
        view, threads = self.open(1), []
        self.pick(view, "0.mp4")
        with patch.object(QInputDialog, "getText", return_value=("朝", True)), \
                patch.object(library, "uses", lambda *_, **__: threads.append(threading.current_thread() is threading.main_thread()) or {}):
            view.rename()
            self.idle(view)
        self.assertEqual((threads, self.names(view)), ([False], ["朝.mp4"]))

    def test_the_colors_follow_the_theme_while_open(self):
        view, editor = self.open(1), self.editor
        view.tabs.setCurrentIndex(1)
        self.wait(lambda: view.cleanup.task is None)
        actions = {action.text(): action for action in editor.theme_group.actions()}
        for theme, light in (("ペーパー", True), ("標準", False)):
            actions[theme].trigger()
            self.app.processEvents()
            for tab, area in ((1, view.cleanup.tree), (0, view.view)):
                view.tabs.setCurrentIndex(tab)
                shot = area.viewport().grab().toImage()
                back = shot.pixelColor(shot.width() - 3, shot.height() - 3).lightness()
                self.assertEqual(back > 150, light, (theme, tab, back))
                self.assertGreater(abs(area.palette().color(area.foregroundRole()).lightness() - back), 100)

    def test_a_broken_record_does_not_hide_the_others(self):
        self.movie("a.mp4", "正しい")
        for i, more in enumerate(({"made": "昨日"}, {"made": 1e20}, {"engine": ["x"]}, {"size_bytes": "big"}, {"seconds": "4"})):
            self.movie(f"b{i}.mp4", "壊れた")
            library.restore(self.settings, {"path": str(self.videos / f"b{i}.mp4"), "prompt": "壊れた", **more})
        view = self.open()
        view.view.viewport().grab()
        self.assertEqual((view.isVisible(), len(self.names(view))), (True, 6))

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


class PictureTest(Case):
    def test_what_is_seen_now_is_made_first_from_the_top(self):
        view = self.open(60)
        self.wait(lambda: not view.thumbnails._waiting)
        asked = []
        with patch.object(view.thumbnails, "ask", asked.append):
            view.model.pictures.clear()
            bar = view.view.verticalScrollBar()
            for place in (0, bar.maximum(), 0):  # 送って、戻る
                bar.setValue(place)
                asked.clear()
                view.view.viewport().grab()
        self.assertEqual([Path(path).name for path in asked[::-1]][:3], self.names(view)[:3])

    def test_nothing_runs_after_the_app_is_closed(self):
        view = self.open(3)
        self.shut()
        self.assertFalse(view.isVisible())
        view.model.pictures.clear()
        view.view.viewport().grab()
        view._look()
        self.assertFalse(view.thumbnails.isRunning())
        self.assertEqual(view._lookers, [])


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

    def test_undo_after_cleaning_does_not_bring_back_a_movie(self):
        view = self.open(2)
        self.pick(view, "0.mp4")
        view.delete()
        self.idle(view)
        self.junk()
        view.tabs.setCurrentIndex(1)
        page = view.cleanup
        self.wait(lambda: page.task is None)
        self.ask.return_value = True
        page.remove.click()
        for _ in range(2):  # 消している間と、消したあと
            QTest.keyClick(page.tree, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
            self.wait(lambda: page.task is None)
            self.assertEqual((view.tabs.currentIndex(), view.task, self.names(view)), (1, None, ["1.mp4"]))
        self.assertIn("元に戻せません", page.status.text())
        view.tabs.setCurrentIndex(0)
        QTest.keyClick(view.view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        self.idle(view)
        self.assertIn("「0.mp4」を元に戻しました", view.said.text())

    def test_every_name_can_be_seen_before_it_goes(self):
        temp = self.root / "temp"
        for i in range(12):
            folder = temp / f"moviemaker-ab12cd{i:02d}"
            folder.mkdir(parents=True)
            (folder / "0001.png").write_bytes(b"0")
            disposal.own_work(folder)
            for path in (*folder.iterdir(), folder):
                os.utime(path, (1, 1))
        with patch.object(tempfile, "tempdir", str(temp)):
            page = self.page()
        row, = page._rows()
        self.assertEqual(sorted(row.child(i).text(0) for i in range(row.childCount())), sorted(os.listdir(temp)))
        page.tree.setCurrentItem(row.child(0))
        self.assertIn(row.child(0).text(0), page.detail.text())
        page.remove.click()
        self.assertIn(row.child(0).text(0), self.ask.call_args.args[1])
        self.assertIn("行を開くと", self.ask.call_args.args[1])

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
