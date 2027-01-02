"""最初の画面: 説明を読まない人が、文を入れてボタンを 1 つ押すだけで、動画を作り始められること。"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from html import escape
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt, QUrl
from PySide6.QtGui import QAction, QColor, QImage, QMouseEvent
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QPushButton

from moviemaker import desktop, fine_model_store, first_setup, getting_started, long_movie, minimax_h3, playback, video_preflight  # noqa: E402
from moviemaker.chat import Chat  # noqa: E402
from moviemaker.desktop import Editor, _request_from_record, _request_record, create_application  # noqa: E402
from moviemaker.instruction import Request  # noqa: E402
from moviemaker.pipeline import ffmpeg_run, find_ffmpeg  # noqa: E402
from moviemaker.playback import Playback  # noqa: E402
from moviemaker.project import Project  # noqa: E402
from moviemaker.scene_redo import SceneRedo  # noqa: E402
from moviemaker.studio import Studio  # noqa: E402

TEXT = "夕暮れの海岸に白い波が打ち寄せる 4秒"


class Case(unittest.TestCase):
    """AI の準備、GPU、モデルの有無、利用者の設定を、動かす PC に任せずに決める。"""
    H3 = False  # MiniMax H3 の動く PC か。動く PC では、初めの生成モデルが H3 に替わる

    def setUp(self):
        self.app = create_application()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ))
        for name in ("MOVIEMAKER_VIDEO_MODE", "MOVIEMAKER_AI_PYTHON", "MOVIEMAKER_WAN", "ATELIER_HOME"):
            os.environ.pop(name, None)
        self.gpu = self.enterContext(patch.object(getting_started, "gpu_ready", return_value=(False, "")))
        self.state = self.enterContext(patch.object(getting_started, "ai_state", return_value=("cpu", "")))
        self.needs = self.enterContext(patch.object(getting_started, "needs_setup", return_value=False))
        for name in ("model_ready", "translator_ready", "writer_ready"):
            self.enterContext(patch.object(first_setup, name, return_value=True))
        self.enterContext(patch.object(video_preflight, "nvidia_absent", return_value=False))
        # 「きれいな絵」の勧めと欄は、メモリーの大きさと取得の有無で変わる。勧めは test_fine_choice.py で確かめる
        self.enterContext(patch.object(fine_model_store, "total_memory", return_value=16 * 2 ** 30))
        self.enterContext(patch.object(minimax_h3, "WINDOWS", self.H3))
        self.enterContext(patch.object(video_preflight, "known_blocked", return_value=""))
        self.offer = self.enterContext(patch.object(getting_started, "offer_setup"))
        self.job = self.enterContext(patch("moviemaker.desktop.InstructionJob"))

    def settle(self):
        for _ in range(30):
            self.app.processEvents()

    def editor(self, size=(1280, 800), prepare=None):
        editor = Editor(QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(editor.deleteLater)
        self.addCleanup(self.shut, editor)
        if prepare:
            prepare(editor)
        editor.resize(*size)
        editor.show()
        self.settle()
        return editor

    @staticmethod
    def shut(editor):
        editor._instruction_job = None
        editor.dirty = False
        editor.close()

    def panels(self, editor):
        """出ている欄の名前。"""
        return {name for name, dock in (("素材", editor.assets_dock), ("制作", editor.editor_dock),
                                        ("タイムライン", editor.timeline_dock)) if not dock.isHidden()}

    def finish(self, editor, path="", error="", stopped=False):
        """裏の作成が終わったことにする。"""
        self.job.return_value.request = self.job.call_args.args[0]
        editor._instruction_result = (path, error, stopped)
        editor._instruction_finished()
        self.settle()

    def png(self, name):
        path = self.root / f"{name}.png"
        image = QImage(64, 36, QImage.Format.Format_RGB888)
        image.fill(QColor("#884422"))
        image.save(str(path))
        return str(path)

    def replies(self, editor):
        return [e["content"] for e in editor.conversation.entries if e["role"] == "assistant"]


class FirstScreenTest(Case):
    def test_only_the_question_and_one_main_button_are_shown(self):
        editor = self.editor()
        self.assertEqual(self.panels(editor), set())
        self.assertTrue(editor.start_input.isVisible() and editor.start_chat.isVisible())
        self.assertEqual(editor.start_chat.text(), "動画を作る")
        self.assertIn("どんな動画を作りますか", editor.start_title.text())
        main = [b for b in editor.start_actions.findChildren(QPushButton) if b.objectName() == "export"]
        self.assertEqual(main, [editor.start_chat])
        self.assertTrue(editor.start_input.hasFocus())  # 開いてすぐ書ける
        self.assertEqual(len(editor.start_examples), 3)

    def test_other_entries_stay_and_open_their_screens(self):
        editor = self.editor()
        order = [editor.start_chat, *editor.start_examples, editor.start_story]
        tops = [w.mapTo(editor, w.rect().topLeft()).y() for w in order]
        self.assertEqual(tops, sorted(tops))
        for button, name in ((editor.start_story, "open_story"), (editor.start_guide, "show_guide")):
            self.assertTrue(button.isVisible())
        with patch.object(editor, "open_story") as story:
            editor.start_story.click()
        story.assert_called_once()
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([], "")) as pick:
            editor.start_studio.click()
        pick.assert_called_once()
        self.assertEqual(self.panels(editor), set())  # 選ぶのをやめたら、最初の画面のまま

    def test_nothing_is_cut_or_overlapping(self):
        for size in ((1280, 800), (1024, 700), (700, 470)):
            for everything in (False, True):
                editor = self.editor(size)
                if everything:
                    editor._reset_workspace()
                    self.settle()
                shown = [w for w in (editor.start_title, editor.start_input, editor.start_note, *editor.start_examples,
                                     editor.start_chat, *editor.start_entries) if w.isVisible()]
                with self.subTest(size=size, everything=everything):
                    self.assertIn(editor.start_input, shown)
                    self.assertIn(editor.start_chat, shown)
                    if not everything and size[0] > 700:
                        self.assertEqual(len(shown), 13)
                    self.assertTrue(editor.preview.rect().contains(editor.start_actions.geometry()))
                    for w in shown:
                        self.assertEqual(w.visibleRegion().boundingRect().size(), w.size(), w.objectName())
                        if w is not editor.start_input:
                            self.assertGreaterEqual(w.height(), w.minimumSizeHint().height())
                            self.assertGreaterEqual(w.width(), w.minimumSizeHint().width(), w.text())
                    boxes = [w.rect().translated(w.mapTo(editor, w.rect().topLeft())) for w in shown]
                    for i, box in enumerate(boxes):
                        self.assertFalse([b for b in boxes[i + 1:] if box.intersects(b)])
                self.shut(editor)
                (self.root / "app.ini").unlink(missing_ok=True)

    def test_example_fills_the_box_and_can_be_undone(self):
        editor = self.editor()
        editor.start_input.setPlainText("書きかけの文")
        editor.start_examples[0].click()
        self.assertEqual(editor.start_input.toPlainText(), editor.start_examples[0].text())
        self.job.assert_not_called()
        editor.start_input.undo()
        self.assertEqual(editor.start_input.toPlainText(), "書きかけの文")  # 書いた文を失わせない

    def test_every_example_starts_a_movie_as_it_is(self):
        for ready in (False, True):
            self.gpu.return_value = (ready, "")
            editor = self.editor()
            for button in editor.start_examples:
                with self.subTest(ready=ready, text=button.text()), patch.object(editor, "start_instruction") as start:
                    button.click()
                    editor.start_chat.click()
                    start.assert_called_once()
                    self.assertEqual(start.call_args.args[0].engine, "wan14" if ready else "turbo")

    def test_first_run_does_not_put_a_window_over_the_question(self):
        """文を書く所が見えていれば始められる。準備は、要るときに「動画を作る」の続きで聞く。"""
        settings = QSettings(str(self.root / "first.ini"), QSettings.Format.IniFormat)
        app = MagicMock()
        app.exec.side_effect = lambda: self.settle() or 0
        with patch.object(sys, "argv", ["mm"]), patch.object(desktop, "create_application", return_value=app), \
                patch("moviemaker.debuglog.start"), patch.object(desktop, "QSettings", side_effect=lambda *_: settings), \
                patch.object(Editor, "show_guide") as guide:
            self.assertEqual(desktop.main(), 0)
        guide.assert_not_called()

    def test_first_time_note_goes_away_after_the_first_movie(self):
        editor = self.editor()
        self.assertIn("はじめて", editor.start_note.text())
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        with patch.object(editor, "_show_playback", side_effect=lambda *_a, **_k: setattr(editor, "_preview_dialog", MagicMock())):
            self.finish(editor, str(self.root / "a.mp4"))
        editor._preview_dialog = None
        self.shut(editor)
        self.assertNotIn("はじめて", self.editor().start_note.text())


class MakeTest(Case):
    def test_button_sends_the_text_through_the_chat(self):
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        with patch.object(editor.chat, "handler", wraps=editor.chat.handler) as handler:
            editor.start_chat.click()
        handler.assert_called_once_with(TEXT)
        self.job.assert_called_once()
        self.assertEqual(self.job.call_args.args[0].engine, "turbo")
        self.settle()
        self.assertEqual(self.panels(editor), {"制作"})  # 使わない空の欄は、まだ出さない
        self.assertIs(editor.edit_tabs.currentWidget(), editor.chat)
        self.assertTrue(editor.chat_stop.isVisible() and editor.work_progress.isVisible())
        self.assertEqual([e["content"] for e in editor.conversation.entries if e["role"] == "user"], [TEXT])

    def test_progress_replaces_the_question_while_making(self):
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        QTest.keyClick(editor.start_input, Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
        self.settle()
        self.assertFalse(editor.start_actions.isVisible())
        self.assertIn("作成しています", editor.preview.text())
        editor._instruction_stage("作画", "3 / 12 枚")
        self.assertIn("3 / 12 枚", editor.preview.text())

    def test_the_movie_is_played_and_the_box_is_emptied(self):
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        with patch.object(editor, "_show_playback", side_effect=lambda *_a, **_k: setattr(editor, "_preview_dialog", MagicMock())) as play:
            self.finish(editor, str(self.root / "a.mp4"))
        editor._preview_dialog = None
        play.assert_called_once()
        self.assertEqual(editor.start_input.toPlainText(), "")
        self.assertFalse(editor.history_dock.isHidden())
        self.assertEqual(editor.preview.text(), "")

    def test_empty_text_tells_what_to_do(self):
        editor = self.editor()
        for text in ("", "  \n "):
            editor.start_input.setPlainText(text)
            editor.start_chat.click()
            self.assertIn("書いて", editor.start_note.text())
        self.job.assert_not_called()
        self.assertEqual(editor.conversation.entries, [])
        self.assertEqual(self.panels(editor), set())

    def test_pressing_twice_makes_one_movie(self):
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        editor.start_chat.click()
        editor.create_from_start()
        self.job.assert_called_once()
        self.assertEqual(len([e for e in editor.conversation.entries if e["role"] == "user"]), 1)
        self.assertEqual(editor.start_input.toPlainText(), TEXT)

    def test_failed_text_stays_and_can_be_sent_again(self):
        for result in (dict(error="失敗しました"), dict(stopped=True)):
            with self.subTest(result):
                self.job.reset_mock()
                editor = self.editor()
                editor.start_input.setPlainText(TEXT)
                editor.start_chat.click()
                with patch.object(editor, "export_error"):
                    self.finish(editor, **result)
                self.assertTrue(editor.start_chat.isVisible())
                self.assertEqual(editor.start_input.toPlainText(), TEXT)
                self.assertIn("もう一度", editor.start_note.text())
                editor.start_chat.click()
                self.assertEqual(self.job.call_count, 2)
                self.assertEqual(editor.chat.input.toPlainText(), "")  # 同じ文を 2 か所に残さない

    def test_a_draft_in_the_chat_is_not_lost(self):
        editor = self.editor()
        editor.chat.input.setPlainText("チャットの書きかけ")
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        self.assertEqual(self.job.call_args.args[0].prompt, TEXT)
        self.assertEqual(editor.chat.input.toPlainText(), "チャットの書きかけ")

    def test_refused_text_stays_with_the_reason_in_the_chat(self):
        editor = self.editor()
        editor.start_input.setPlainText("猫が歩く 600秒")
        editor.start_chat.click()
        self.settle()
        self.job.assert_not_called()
        self.assertEqual(editor.start_input.toPlainText(), "猫が歩く 600秒")
        self.assertIn("チャット", editor.start_note.text())
        self.assertTrue(editor.chat.log.isVisible())
        self.assertIn("秒", self.replies(editor)[-1])

    def test_setup_is_asked_and_the_text_waits(self):
        self.needs.return_value = True
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        self.offer.assert_called_once()
        self.job.assert_not_called()
        self.assertEqual(editor.start_input.toPlainText(), TEXT)
        self.offer.call_args.args[2](getting_started.SETUP_LATER)
        self.assertEqual(editor.start_input.toPlainText(), TEXT)
        editor.start_chat.click()
        self.assertEqual(self.offer.call_count, 2)
        self.needs.return_value = False
        self.offer.call_args.args[1]()  # 準備が済んだら、押し直さなくても作り始める
        self.job.assert_called_once()


class BothScreensTest(Case):
    """最初の画面とチャットが、両方見えているとき。"""

    def fail(self, editor, text=TEXT):
        editor.start_input.setPlainText(text)
        editor.start_chat.click()
        with patch.object(editor, "export_error"):
            self.finish(editor, error="失敗しました")

    def test_ctrl_enter_sends_the_text_where_the_cursor_is(self):
        def failed(editor):
            self.fail(editor)
            editor.start_input.clear()

        def renewed(editor):
            editor._show_editor_tab(2)
        for name, reach in (("失敗のあと", failed), ("チャットを開いたあと", renewed)):
            for where, other in (("start_input", "chat"), ("chat", "start_input")):
                with self.subTest(name, where=where):
                    editor = self.editor()
                    reach(editor)
                    self.job.reset_mock()
                    self.settle()
                    boxes = {"start_input": editor.start_input, "chat": editor.chat.input}
                    self.assertTrue(all(box.isVisible() for box in boxes.values()))
                    boxes[where].setPlainText("雪の森を歩く 4秒")
                    boxes[other].setPlainText("送らない文")
                    boxes[where].setFocus()
                    QTest.keyClick(boxes[where], Qt.Key.Key_Return, Qt.KeyboardModifier.ControlModifier)
                    self.job.assert_called_once()
                    self.assertEqual(self.job.call_args.args[0].prompt, "雪の森を歩く 4秒")
                    self.assertEqual(boxes[other].toPlainText(), "送らない文")
                    self.shut(editor)

    def test_result_note_is_readable_in_narrow_windows(self):
        for size in ((1024, 700), (911, 472), (900, 650), (800, 600), (700, 470)):
            with self.subTest(size):
                editor = self.editor(size)
                self.fail(editor)
                for words, act in (("もう一度", lambda: None), ("書いて", lambda: (editor.start_input.clear(), editor.start_chat.click()))):
                    act()
                    self.settle()
                    note = editor.start_note
                    self.assertIn(words, note.text())
                    self.assertTrue(note.isVisible())
                    self.assertGreaterEqual(note.height(), note.heightForWidth(note.width()))
                    self.assertEqual(note.visibleRegion().boundingRect(), note.rect())
                    self.assertTrue(editor.start_chat.isVisible() and editor.preview.rect().contains(editor.start_actions.geometry()))
                self.assertIn("書いて", editor.statusBar().currentMessage())
                self.shut(editor)

    def test_failed_text_is_kept_in_one_place(self):
        editor = self.editor()
        self.fail(editor)
        self.assertEqual((editor.start_input.toPlainText(), editor.chat.input.toPlainText()), (TEXT, ""))
        self.assertTrue(editor.start_input.hasFocus())  # 文のある欄から、キーだけで送り直せる
        editor.start_input.setPlainText("猫が歩く 600秒")
        editor.start_chat.click()  # 始める前に断る文も、増やさない
        self.assertEqual((editor.start_input.toPlainText(), editor.chat.input.toPlainText()), ("猫が歩く 600秒", ""))

    def test_old_failed_text_goes_away_when_another_text_is_made_from_the_chat(self):
        for draft, left in (("", ""), ("まだ送っていない文", "まだ送っていない文")):
            with self.subTest(draft):
                editor = self.editor()
                self.fail(editor)
                if draft:
                    editor.start_input.setPlainText(draft)
                editor.chat.input.setPlainText("雪の森を歩く 4秒")
                editor.chat.send()
                with patch.object(editor, "_show_playback", side_effect=lambda *_a, **_k: setattr(editor, "_preview_dialog", MagicMock())):
                    self.finish(editor, str(self.root / "a.mp4"))
                editor._preview_dialog = None
                self.assertEqual(editor.start_input.toPlainText(), left)
                self.shut(editor)

    def test_setup_button_goes_on_with_the_text_of_the_first_screen(self):
        self.needs.return_value = True
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        self.offer.call_args.args[2](getting_started.SETUP_LATER)
        self.assertEqual(editor.chat.input.toPlainText(), "")
        editor.setup_button.click()
        self.assertEqual(self.offer.call_count, 2)
        self.assertEqual(editor.start_input.toPlainText(), TEXT)


class ChosenModelTest(Case):
    """前に選んだ生成モデルがある人も、文を書いて押すだけで作れる。"""

    def test_text_is_made_without_a_picture_and_the_choice_stays(self):
        for ready in (False, True):
            for engine in ("portrait", "wan14i"):
                with self.subTest(engine, ready=ready):
                    self.gpu.return_value = (ready, "")
                    self.state.return_value = ("gpu" if ready else "cpu", "")
                    self.job.reset_mock()
                    editor = self.editor(prepare=lambda e: e.video_mode.setCurrentIndex(e.video_mode.findData(engine)))
                    before = len(self.replies(editor))
                    editor._settings.setValue("video/nativeSelected", engine)
                    editor.start_examples[0].click()
                    editor.start_chat.click()
                    self.job.assert_called_once()
                    self.assertEqual(self.job.call_args.args[0].engine, "wan14" if ready else "turbo")
                    # 画面の「生成モデル」は、いま使う作り方と同じ物を出す。選んだ物は設定に残り、資料絵を選ぶと戻る
                    self.assertEqual(editor.video_mode.currentData(), "wan14" if ready else "turbo")
                    self.assertEqual(editor.video_backend()[0], editor.video_mode.currentData())
                    self.assertEqual(editor._settings.value("video/nativeSelected"), engine)
                    told = [r for r in self.replies(editor)[before:] if "資料絵が要る" in r and "戻ります" in r]
                    self.assertEqual(len(told), 1)
                    editor._instruction_job = None
                    with patch.object(QFileDialog, "getOpenFileName", return_value=(self.png("絵"), "")):
                        editor.art_button.click()
                    self.assertEqual(editor.video_mode.currentData(), engine)
                    self.assertEqual(editor.video_backend()[0], engine)
                    self.shut(editor)

    def test_the_next_text_in_the_chat_is_made_the_same_way(self):
        for ready in (False, True):
            for engine in ("portrait", "wan14i") + (() if ready else ("wan14",)):
                with self.subTest(engine, ready=ready):
                    self.gpu.return_value = (ready, "")
                    self.state.return_value = ("gpu" if ready else "cpu", "")
                    self.job.reset_mock()
                    editor = self.editor()
                    editor._settings.setValue("video/nativeSelected", engine)
                    editor._pick_default_model()
                    editor.start_input.setPlainText(TEXT)
                    editor.start_chat.click()
                    with patch.object(editor, "_show_playback", side_effect=lambda *_a, **_k: setattr(editor, "_preview_dialog", MagicMock())):
                        self.finish(editor, str(self.root / "1.mp4"))
                    editor._preview_dialog = None
                    self.assertNotIn("「指示」タブを使います", self.replies(editor)[-1])
                    self.assertEqual(editor.art_button.isVisible(), engine != "wan14")
                    editor._setup_changed()  # 「はじめに」を開いて閉じても変わらない
                    with patch.object(editor, "open_studio") as studio:
                        editor.chat.input.setPlainText("雪の森を小さなキツネが歩く 4秒")
                        editor.chat.send()
                    studio.assert_not_called()
                    self.assertEqual(self.job.call_count, 2)
                    made = self.job.call_args.args[0]
                    self.assertEqual((made.engine, made.reference), ("wan14" if ready else "turbo", ""))
                    self.assertEqual(editor.video_mode.currentData(), made.engine)
                    self.assertEqual(editor._settings.value("video/nativeSelected"), engine)
                    editor._instruction_job = None
                    editor.new_project()  # 新しく始めるときは、選んだ物に戻る
                    self.assertEqual(editor.video_mode.currentData(), engine)
                    self.shut(editor)
                    (self.root / "app.ini").unlink(missing_ok=True)

    def test_a_choice_made_after_the_first_movie_is_kept(self):
        editor = self.editor()
        editor._settings.setValue("video/nativeSelected", "wan14i")
        editor._pick_default_model()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        editor._instruction_job = None
        editor.video_mode.activated.emit(editor.video_mode.currentIndex())  # 出ている物を、自分で選ぶ
        self.assertEqual(editor._settings.value("video/nativeSelected"), "turbo")
        self.assertFalse(editor.art_button.isVisible())
        with patch.object(QFileDialog, "getOpenFileName", return_value=(self.png("絵"), "")):
            editor.choose_art()
        self.assertEqual(editor.video_mode.currentData(), "turbo")

    def test_a_declined_text_leaves_the_choice_shown(self):
        self.needs.return_value = True
        editor = self.editor()
        editor._settings.setValue("video/nativeSelected", "wan14i")
        editor._pick_default_model()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        self.offer.call_args.args[2](getting_started.SETUP_LATER)
        self.assertEqual(editor.video_mode.currentData(), "wan14i")

    def test_chosen_picture_uses_the_chosen_way(self):
        editor = self.editor(prepare=lambda e: e.video_mode.setCurrentIndex(e.video_mode.findData("wan14i")))
        editor.artwork = self.png("絵")
        with patch.object(editor, "start_instruction") as start:
            editor.start_input.setPlainText("ゆっくり手を振る 4秒")
            editor.start_chat.click()
        self.assertEqual(start.call_args.args[0].engine, "wan14i")
        self.assertEqual(start.call_args.args[0].reference, editor.artwork)

    def test_chosen_wan_that_this_pc_cannot_use_does_not_stop_the_text(self):
        editor = self.editor()
        editor._settings.setValue("video/nativeSelected", "wan14")
        editor._pick_default_model()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        self.assertEqual(self.job.call_args.args[0].engine, "turbo")
        self.assertEqual(editor._settings.value("video/nativeSelected"), "wan14")

    def test_setup_picks_the_way_for_the_first_movie(self):
        self.needs.return_value = True
        editor = self.editor(prepare=lambda e: e.video_mode.setCurrentIndex(e.video_mode.findData("portrait")))
        editor._settings.setValue("video/nativeSelected", "portrait")
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        self.assertEqual(self.offer.call_args.kwargs["plan"].asked, "turbo")  # この PC は CPU 用
        self.needs.return_value = False
        self.offer.call_args.args[1]()
        self.assertEqual(self.job.call_args.args[0].engine, "turbo")
        self.assertEqual(editor._settings.value("video/nativeSelected"), "portrait")


class ImportTest(Case):
    def test_giving_up_the_import_keeps_the_text(self):
        editor = self.editor()
        editor.start_input.setPlainText("動画を追加")
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([], "")):
            editor.start_chat.click()
        self.assertEqual(editor.start_input.toPlainText(), "動画を追加")
        self.assertIn("やめました", editor.statusBar().currentMessage())
        self.assertNotIn("まだ動画はできていません", editor.start_note.text())

    def test_imported_movie_is_shown_after_the_editing_window_closes(self):
        editor = self.editor()
        movie = str(self.root / "旅の記録.mp4")
        Path(movie).write_bytes(b"x")
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([movie], "")), patch.object(editor, "open_studio"):
            editor.start_studio.click()
        self.settle()
        self.assertEqual(self.panels(editor), {"制作"})
        self.assertIs(editor.edit_tabs.currentWidget(), editor.chat)
        self.assertIn("旅の記録", editor.chat.title.text() + editor.chat.title.toolTip())


class PanelTest(Case):
    def test_panels_reset_from_the_menu_stay_open(self):
        for title in ("欄の配置を初期化", "配置を標準に戻す"):
            with self.subTest(title):
                editor = self.editor()
                action = next(a for a in (*editor.findChildren(QAction), *editor.layouts_menu.actions()) if a.text() == title)
                action.trigger()
                self.settle()
                self.shut(editor)
                self.assertEqual(self.panels(self.editor()), {"素材", "制作", "タイムライン"})
                (self.root / "app.ini").unlink()

    def test_panels_come_out_when_they_have_something_to_do(self):
        paths = [self.png("a"), self.png("b")]
        everything = {"素材", "制作", "タイムライン"}
        for name, use, shown in (
                ("PNG", lambda e: e.start_frames.click(), everything),
                ("設定", lambda e: e.start_prompt.click(), {"制作"}),
                ("チャット", lambda e: e._show_editor_tab(2), {"制作"}),
                ("プロジェクト", lambda e: e.set_project(Project(paths)), everything)):
            with self.subTest(name):
                editor = self.editor()
                self.assertEqual(self.panels(editor), set())
                with patch.object(QFileDialog, "getOpenFileNames", return_value=(paths, "")):
                    use(editor)
                self.settle()
                self.assertEqual(self.panels(editor), shown)
                self.assertAlmostEqual(editor.editor_dock.width(), 350, delta=20)
                self.shut(editor)
                (self.root / "app.ini").unlink(missing_ok=True)

    def test_opening_a_project_shows_the_work_panel(self):
        editor = self.editor()
        target = str(self.root / "作品.json")
        editor.save_to(target)
        editor.load_from(target)
        self.assertIn("制作", self.panels(editor))

    def test_next_launch_starts_clean_and_keeps_the_arrangement(self):
        editor = self.editor()
        editor.add_frames([self.png("a"), self.png("b")])
        editor.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, editor.assets_dock)
        editor.resizeDocks([editor.timeline_dock], [260], Qt.Orientation.Vertical)
        editor.timeline_dock.close()  # 欄の × で閉じる
        self.settle()
        width = editor.editor_dock.width()
        self.shut(editor)
        again = self.editor()
        self.assertEqual(self.panels(again), set())
        again.add_frames([self.png("a"), self.png("b")])
        self.settle()
        self.assertEqual(self.panels(again), {"素材", "制作"})  # 自分で閉じた欄は、閉じたまま
        self.assertEqual(again.dockWidgetArea(again.assets_dock), Qt.DockWidgetArea.RightDockWidgetArea)
        self.assertAlmostEqual(again.editor_dock.width(), width, delta=4)

    def test_a_panel_opened_from_the_menu_stays_open(self):
        editor = self.editor()
        editor.panel_actions[editor.timeline_dock].trigger()
        self.settle()
        self.assertEqual(self.panels(editor), {"タイムライン"})
        self.shut(editor)
        again = self.editor()
        self.assertEqual(self.panels(again), {"タイムライン"})
        again.panel_actions[again.timeline_dock].trigger()
        again.add_frames([self.png("a"), self.png("b")])
        self.assertEqual(self.panels(again), {"素材", "制作"})
        self.shut(again)
        self.assertEqual(self.panels(self.editor()), set())

    def test_an_arrangement_from_an_older_version_comes_back_on_use(self):
        """欄を隠した印の無い、前の版の配置。最初は隠し、使い始めたら、覚えた場所に出す。"""
        def older(editor):
            for key in ("workspace/waiting", "workspace/pinned"):
                editor._settings.remove(key)
        editor = self.editor()
        editor._reset_workspace()
        editor.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, editor.editor_dock)
        self.settle()
        self.shut(editor)
        older(editor)
        again = self.editor()
        self.assertEqual(self.panels(again), set())
        again._show_editor_tab(2)
        self.assertEqual(again.dockWidgetArea(again.editor_dock), Qt.DockWidgetArea.LeftDockWidgetArea)

    def test_the_reply_is_readable_beside_the_history_after_a_restart(self):
        editor = self.editor()
        editor._show_editor_tab(2)
        editor._show_history(True)
        self.settle()
        height = editor.chat.log.height()
        self.shut(editor)
        again = self.editor()
        self.assertFalse(again.history_dock.isHidden())  # 前に作った動画は、開いてすぐ見られる
        again._show_editor_tab(2)
        self.settle()
        self.assertGreaterEqual(again.chat.log.height(), height - 4)

    def test_named_layout_is_opened_as_it_was_saved(self):
        editor = self.editor()
        editor._reset_workspace()
        with patch("moviemaker.desktop.QInputDialog.getText", return_value=("全部", True)):
            editor._save_layout()
        self.shut(editor)
        again = self.editor()
        self.assertEqual(self.panels(again), set())
        again.layouts_menu.actions()[0].trigger()
        self.settle()
        self.assertEqual(self.panels(again), {"素材", "制作", "タイムライン"})


class AfterSetupTest(Case):
    """準備の窓を通ったあとの 1 本目も、続けて作る 2 本目と同じに扱う。"""

    def start(self, text, asked="turbo"):
        """何も選んでいない人（AI 作画）か、GPU の PC で Wan 2.2 A14B を選んだ人が、準備の窓を通って 1 本目を頼むまで。"""
        self.needs.return_value = True

        def choose(editor):
            editor._settings.setValue("video/nativeSelected", asked if asked == "wan14" else "")
            editor._pick_default_model()
        editor = self.editor(prepare=choose)
        editor.start_input.setPlainText(text)
        editor.start_chat.click()
        self.assertEqual(self.offer.call_args.kwargs["plan"].asked, asked)
        self.needs.return_value = False
        kind = "gpu" if asked == "wan14" else "cpu"
        self.gpu.return_value, self.state.return_value = (kind == "gpu", ""), (kind, "")
        self.offer.call_args.args[1]()
        self.settle()
        return editor

    def setUp(self):
        super().setUp()
        self.state.return_value = ("", "")

    def test_first_and_second_movies_have_the_same_rate(self):
        for engine, rate in (("turbo", 24), ("wan14", 60)):
            with self.subTest(engine):
                self.state.return_value = ("", "")
                editor = self.start(TEXT, engine)
                first = self.job.call_args.args[0]
                editor._instruction_job = None
                editor.chat.input.setPlainText(TEXT)
                editor.chat.send()
                second = self.job.call_args.args[0]
                self.assertEqual((first.engine, first.fps), (engine, rate))
                self.assertEqual((second.engine, second.fps, second.size), (engine, first.fps, first.size))

    def test_the_rate_written_in_the_text_is_kept(self):
        self.start("雪の森を小さなキツネが歩く 30fps 4秒")
        self.assertEqual(self.job.call_args.args[0].fps, 30)

    def test_the_cursor_goes_to_the_chat(self):
        editor = self.start(TEXT)
        self.assertIs(editor.focusWidget(), editor.chat.input)


class EmptyTextTest(Case):
    def test_examples_are_named_only_when_they_are_shown(self):
        editor = self.editor()
        for size in ((1280, 800), (911, 472), (700, 470), (1280, 800)):
            with self.subTest(size=size):
                editor.resize(*size)
                self.settle()
                editor.start_chat.click()
                self.settle()
                note = editor.start_actions.note
                self.assertTrue(note.isVisible())
                self.assertIn("書いてください", note.text())
                self.assertEqual("例文" in note.text(), editor.start_examples[0].isVisible())
                self.assertEqual("例文" in editor.statusBar().currentMessage(), editor.start_examples[0].isVisible())


class PictureModelTest(Case):
    """資料絵が要る生成モデルを選んだまま開き直した人の、チャットの文だけの頼み。"""

    def refused(self, key="wan14i"):
        """絵を描けない間（AI の準備が済む前）に送って、断られた画面。絵を描ける PC では、断らずに、文章から最初の絵を描いて始める。"""
        state = self.state.return_value
        self.state.return_value = ("", "")
        try:
            return self.sent(key)
        finally:
            self.state.return_value = state

    def sent(self, key):
        editor = self.editor()
        editor._settings.setValue("video/nativeSelected", key)
        self.shut(editor)
        editor = self.editor()
        editor._show_editor_tab(2)
        editor.chat.input.setPlainText(TEXT)
        editor.chat.send()
        self.settle()
        return editor

    def test_a_movie_model_draws_its_first_picture_from_the_text(self):
        """資料絵を選んでいなければ、断らずに、文章から最初の絵を描いて、その絵から動画にする。"""
        self.state.return_value = ("gpu", "")
        self.gpu.return_value = (True, "")
        for key in ("wan14i",):
            with self.subTest(key):
                self.job.reset_mock()
                editor = self.sent(key)
                self.job.assert_called_once()
                request = self.job.call_args.args[0]
                self.assertEqual((request.engine, request.prompt, request.reference), (key, TEXT, ""))
                self.assertGreaterEqual(request.size[0], request.size[1])  # 絵を選んでいないときは、横長で作る
                told = "\n".join(entry["content"] for entry in editor.conversation.entries[-3:])
                self.assertIn("文章から最初の絵を描いて", told)
                self.assertNotIn("作成していません", told)
                self.assertEqual(editor.video_mode.currentData(), key)

    def test_the_refusal_tells_why_and_one_press_makes_it_from_the_text(self):
        for key, name in (("wan14i", "Wan 2.2 A14B"), ("portrait", "立ち絵の待機")):
            with self.subTest(key):
                self.job.reset_mock()
                editor = self.refused(key)
                self.job.assert_not_called()
                told = editor.conversation.entries[-1]["content"]
                for words in ("作成していません", name, "資料絵が要り", "「＋ 資料絵を選ぶ」", "「文章だけで作る」", "AI 作画"):
                    self.assertIn(words, told)
                self.assertTrue(editor.text_button.isVisible())
                editor.text_button.click()
                self.job.assert_called_once()
                self.assertEqual((self.job.call_args.args[0].engine, self.job.call_args.args[0].prompt), ("turbo", TEXT))
                self.assertEqual(editor.video_mode.currentData(), "turbo")
                self.assertEqual(editor.chat.input.toPlainText(), "")
                self.assertFalse(editor.text_button.isVisible())
                self.assertEqual(editor._settings.value("video/nativeSelected"), key)  # 選んであった物は、消さない
                self.shut(editor)

    def test_the_button_goes_away_when_it_no_longer_fits(self):
        picture = self.root / "a.png"
        image = QImage(64, 64, QImage.Format.Format_RGB32)
        image.fill(QColor("red"))
        image.save(str(picture))

        def pick(editor):
            with patch.object(QFileDialog, "getOpenFileName", return_value=(str(picture), "")):
                editor.choose_art()

        def change(editor):
            editor.video_mode.setCurrentIndex(editor.video_mode.findData("turbo"))
        for act in (pick, change, lambda editor: editor.chat_command("停止")):
            editor = self.refused()
            self.assertTrue(editor.text_button.isVisible())
            act(editor)
            self.assertFalse(editor.text_button.isVisible())
            self.shut(editor)

    def movie(self):
        path = self.root / "before.mp4"
        path.write_bytes(b"movie")
        return str(path)

    def test_the_button_always_starts_a_new_movie_whatever_the_words_are(self):
        """前の動画があると、直しや操作の言葉に読める文が、動画編集を開くだけで終わっていた。"""
        for text in ("左を向いて", "犬が走るように", "少し明るく", "字幕「朝」", "冒頭1秒カット", "元に戻す", "停止", "再生", "編集",
                     "動画を追加", "再生成 もっと楽しく", "別案", "同じ依頼で生成", "もっと速く", "生成: 左を向いて"):
            for ready in (False, True):
                with self.subTest(text, ready=ready):
                    self.job.reset_mock()
                    self.gpu.return_value = (ready, "")
                    self.state.return_value = ("gpu" if ready else "cpu", "")
                    editor = self.refused()
                    editor.last_video = self.movie()
                    editor.chat.input.setPlainText(text)  # 断られたあとに、文を書き直してから押しても同じ
                    with patch.object(editor, "open_studio") as studio, \
                            patch.object(QFileDialog, "getOpenFileNames", return_value=([], "")) as pick:
                        editor.text_button.click()
                    studio.assert_not_called()
                    pick.assert_not_called()
                    self.job.assert_called_once()
                    request = self.job.call_args.args[0]
                    self.assertEqual(request.engine, "wan14" if ready else "turbo")
                    self.assertEqual(request.prompt, text.removeprefix("生成: "))
                    self.assertFalse(request.reference)
                    self.shut(editor)

    def test_a_refused_change_of_the_movie_before_is_made_by_one_press(self):
        editor = self.editor()
        editor._settings.setValue("video/nativeSelected", "wan14i")
        self.shut(editor)
        editor = self.editor()
        editor.last_video = self.movie()
        editor._show_editor_tab(2)
        editor.chat.input.setPlainText("左を向いて")
        editor.chat.send()
        self.job.assert_not_called()
        with patch.object(editor, "open_studio") as studio:
            editor.text_button.click()
        studio.assert_not_called()
        self.job.assert_called_once()

    def test_numbers_the_model_cannot_use_are_fitted_and_told(self):
        for text, seconds, fps in (("犬が走る 200秒", 180, 24), ("犬が走る 0秒", 1, 24), ("犬が走る 4.6秒", 5, 24),
                                   ("犬が走る 12345678秒", 180, 24), ("犬が走る 25fps", 4, 24), ("犬が走る −3秒", 1, 24)):
            with self.subTest(text):
                self.job.reset_mock()
                editor = self.refused()
                editor.chat.input.setPlainText(text)
                editor.text_button.click()
                self.job.assert_called_once()
                request = self.job.call_args.args[0]
                self.assertEqual((request.seconds, request.fps), (seconds, fps))
                told = "\n".join(self.replies(editor))
                self.assertIn(f"{fps} fps にしました" if "fps" in text else f"{seconds} 秒にしました", told)
                self.shut(editor)

    def test_the_same_words_stay_a_new_movie_until_it_is_made(self):
        """準備を断ったあとや失敗のあとに、案内どおり「送信」を押した人の文も、前の動画への直しに読まない。"""
        editor = self.refused()
        editor.last_video = self.movie()
        editor.chat.input.setPlainText("左を向いて")
        self.needs.return_value = True
        self.offer.side_effect = lambda _parent, _proceed, declined, **_words: declined(getting_started.SETUP_LATER)
        with patch.object(editor, "open_studio") as studio:
            editor.text_button.click()
            self.job.assert_not_called()
            self.assertEqual(editor.chat.input.toPlainText(), "左を向いて")
            self.needs.return_value = False
            editor.chat.send()
            self.job.assert_called_once()
            with patch.object(editor, "export_error"):
                self.finish(editor, error="失敗しました")
            self.assertEqual(editor.chat.input.toPlainText(), "左を向いて")
            editor.chat.send()
            self.assertEqual(self.job.call_count, 2)
            studio.assert_not_called()
            editor._preview_dialog = object()  # 再生の窓は、別の試験で確かめる
            self.finish(editor, path=self.movie())
            editor._preview_dialog = None
            editor.chat.input.setPlainText("左を向いて")
            editor.chat.send()  # できたあとの同じ文は、いつもの読み方に戻る
            self.assertEqual(self.job.call_count, 2)
            studio.assert_called_once()

    def test_words_changed_a_little_after_a_failure_stay_a_new_movie(self):
        """失敗して戻った文を少し直して送った人に、前の動画の編集画面を開かない。"""
        editor = self.refused()
        editor.last_video = self.movie()
        editor.chat.input.setPlainText("犬が走るように")
        with patch.object(editor, "open_studio") as studio, patch.object(editor, "export_error"):
            editor.text_button.click()
            self.finish(editor, error="失敗しました")
            editor.chat.input.setPlainText("犬が左を向いて走るように")
            editor.chat.send()
            self.assertEqual(self.job.call_count, 2)
            studio.assert_not_called()

    def test_words_without_a_picture_are_not_offered_the_button(self):
        editor = self.refused()
        editor.chat.input.setPlainText("4秒")
        editor.chat.send()
        self.assertFalse(editor.text_button.isVisible())
        self.assertIn("何を映すか", self.replies(editor)[-1])

    def test_a_press_that_cannot_start_tells_why_and_keeps_the_button(self):
        editor = self.refused()
        editor.job = MagicMock()
        editor.text_button.click()
        self.job.assert_not_called()
        self.assertIn("終わってから", self.replies(editor)[-1])
        self.assertTrue(editor.text_button.isVisible())
        editor.job = None
        editor.text_button.click()
        self.job.assert_called_once()

    def test_the_refusal_is_read_from_its_first_line_in_a_low_window(self):
        for size in ((700, 470), (1024, 700)):
            for key in ("portrait", "wan14i"):
                with self.subTest(size=size, key=key):
                    self.state.return_value = ("", "")  # 絵を描ける PC では、断らずに、文章から最初の絵を描いて始める
                    editor = self.editor()
                    editor._settings.setValue("video/nativeSelected", key)
                    editor._history_records = [{"path": "movie.mp4", "prompt": TEXT, "engine": "turbo"}]
                    self.shut(editor)
                    editor = self.editor(size)
                    editor._refresh_history()
                    editor._show_editor_tab(2)
                    editor._show_history(True)
                    self.settle()
                    editor.chat.input.setPlainText(TEXT)
                    editor.chat.send()
                    self.settle()
                    log = editor.chat.log
                    block = log.document().lastBlock()
                    top = (log.document().documentLayout().blockBoundingRect(block).top() + block.layout().lineAt(1).y()
                           - log.verticalScrollBar().value())
                    self.assertIn("作成していません", block.text().split("\u2028")[1])
                    self.assertGreaterEqual(top, 0, log.toPlainText())
                    # 断った理由（2 行）が、全部見える
                    self.assertLessEqual(top + 2 * log.fontMetrics().lineSpacing(), log.viewport().height() + 1)
                    self.assertTrue(editor.text_button.isVisible())
                    self.shut(editor)


class PlaybackClosedTest(Case):
    def test_closing_the_playback_tells_where_the_movie_is(self):
        editor = self.editor()
        editor._history_records = [{"path": str(self.root / "a.mp4"), "prompt": TEXT}]
        with patch.object(desktop, "Playback"):
            editor._show_playback(str(self.root / "a.mp4"), temporary=False)
            editor._clear_preview()
        self.assertIn("「作成履歴」の「再生」", editor.statusBar().currentMessage())

    def test_a_movie_that_is_not_in_the_history_is_not_said_to_be_there(self):
        for temporary, path in ((True, "preview.mp4"), (False, "imported.mp4")):
            with self.subTest(path):
                editor = self.editor()
                editor._history_records = [{"path": str(self.root / "a.mp4"), "prompt": TEXT}]
                with patch.object(desktop, "Playback"):
                    editor._show_playback(str(self.root / path), temporary=temporary)
                    editor._clear_preview()
                self.assertEqual(editor.statusBar().currentMessage(), "")


class RedoSceneTest(Case):
    """場面をつないだ動画の、気に入らない場面だけを作り直せること。"""
    LONG = "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく 12秒"

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(desktop, "save_suggestion", side_effect=lambda *_a: str(self.root / f"{self.job.call_count}.mp4")))

    def made(self, size=(1366, 698), text=LONG):
        editor = self.editor(size)
        editor.start_input.setPlainText(text)
        editor.start_chat.click()
        request = self.job.call_args.args[0]
        colors = "".join(f"color={color}:s=256x144:r=16:d=4[{at}];" for at, color in enumerate(("red", "green", "blue")))
        ffmpeg_run(["-v", "error", "-y", "-filter_complex", colors + "[0][1][2]concat=n=3", "-pix_fmt", "yuv420p", request.destination],
                   check=True, timeout=60)
        self.done(editor, request.destination)
        return editor, request

    def done(self, editor, path):
        with patch.object(editor, "_show_playback", side_effect=lambda *_a, **_k: setattr(editor, "_preview_dialog", MagicMock())):
            self.finish(editor, path)
        editor._preview_dialog = None

    def test_the_window_shows_each_scene_and_makes_only_the_chosen_one(self):
        editor, before = self.made()
        self.assertTrue(editor.scene_button.isVisible())
        self.assertTrue(editor.chat.input.isVisible())
        self.assertIn("2場面目を作り直して", self.replies(editor)[-1])

        def choose(dialog):
            dialog.show()
            dialog._loader.wait()
            self.settle()
            self.assertEqual(len(dialog.buttons), 3)
            self.assertTrue(all(not picture.pixmap().isNull() for picture in dialog.pictures))
            green = dialog.pictures[1].pixmap().toImage().pixelColor(60, 30)
            self.assertGreater(green.green(), green.red() + 60)
            dialog.texts[1].setText("敵が逃げる")
            dialog.buttons[1].click()
            return True
        with patch.object(SceneRedo, "exec", choose):
            editor.scene_button.click()
        request = self.job.call_args.args[0]
        self.assertEqual((request.redo, request.made_from, request.parts[1][0]), (2, before.destination, "敵が逃げる"))
        self.assertNotEqual(request.destination, before.destination)
        self.assertFalse(editor.scene_button.isVisible())
        with patch.object(editor, "export_error"):
            self.finish(editor, error="GPU のメモリーが足りません。")
        self.assertEqual(editor.chat.input.toPlainText(), "2場面目を作り直して 敵が逃げる")
        self.assertTrue(editor.scene_button.isVisible())  # 前の動画は残っているので、もう一度選べる
        editor.chat.send()
        again = self.job.call_args.args[0]
        self.assertEqual((again.redo, again.seed, again.parts), (2, request.seed, request.parts))
        shutil.copy(before.destination, again.destination)
        self.done(editor, again.destination)
        self.assertEqual((editor.last_request.redo, editor.last_request.parts[1][0]), (0, "敵が逃げる"))
        self.assertTrue(editor.scene_button.isVisible())
        # 保存した記録からも、書き直した場面のまま戻せる
        entry = editor._history_records[0]
        self.assertEqual(_request_from_record(json.loads(json.dumps(entry)), entry["path"]).parts, request.parts)
        self.job.reset_mock()
        editor.chat.input.setPlainText("再生成 夜にして")
        editor.chat.send()
        whole = self.job.call_args.args[0]
        self.assertEqual((whole.redo, whole.parts[1][0]), (0, "敵が逃げる。夜にして"))

    def test_the_sample_lasts_until_the_whole_movie_is_made_again(self):
        """場面を作り直した動画は、見本の絵を覚える。「再生成」は別の動画の頼みなので、見本も新しくする。"""
        editor, before = self.made()
        self.assertEqual(before.sample, ())
        editor.redo_scene(2, "敵が逃げる")
        request = self.job.call_args.args[0]
        self.assertEqual(request.sample, (long_movie.parts_of(before)[0][0] + long_movie.style(before), before.seed))
        shutil.copy(before.destination, request.destination)
        self.done(editor, request.destination)
        self.assertEqual(editor.last_request.sample, request.sample)
        # アプリを閉じても、履歴から戻しても、次の場面は同じ見本で作る
        for record in (_request_record(editor.last_request), editor._history_records[0]):
            self.assertEqual(_request_from_record(json.loads(json.dumps(record)), request.destination).sample, request.sample)
        self.assertNotIn("sample", _request_record(before))
        editor.redo_scene(3)
        self.assertEqual(self.job.call_args.args[0].sample, request.sample)
        with patch.object(editor, "export_error"):
            self.finish(editor, error="GPU のメモリーが足りません。")
        self.assertEqual(self.send(editor, "再生成 夜にして").sample, ())

    def test_a_broken_sample_is_not_used(self):
        record = _request_record(Request("猫が歩く。犬が走る", None, 8, 24, "a.mp4", engine="turbo", sample=("猫が歩く", 3)))
        self.assertEqual(_request_from_record(json.loads(json.dumps(record)), "a.mp4").sample, ("猫が歩く", 3))
        for broken in (["猫が歩く"], ["猫が歩く", "3"], ["猫が歩く", -1], [3, 3], ["", 3], "猫が", 5, {"a": 1}, ["猫が歩く", True]):
            with self.subTest(broken), self.assertRaises(ValueError):
                _request_from_record({**record, "sample": broken}, "a.mp4")

    def test_a_new_length_keeps_the_rewritten_scene(self):
        editor, before = self.made()
        editor.redo_scene(2, "敵が逃げる")
        first = self.job.call_args.args[0]
        shutil.copy(before.destination, first.destination)
        self.done(editor, first.destination)
        editor.last_request, editor.last_video = before, before.destination  # 前の動画に戻って、もう一度
        editor.redo_scene(2)
        second = self.job.call_args.args[0]
        self.assertNotEqual(first.seed, second.seed)
        shutil.copy(before.destination, second.destination)
        self.done(editor, second.destination)
        editor.last_request, editor.last_video = long_movie.settled(first), first.destination
        editor.chat.input.setPlainText("再生成 20秒")
        editor.chat.send()
        request = self.job.call_args.args[0]
        self.assertEqual(request.seconds, 20)
        self.assertTrue(any(text.startswith("敵が逃げる") for text, _ in request.parts))

    def test_a_number_out_of_range_starts_nothing(self):
        editor, _request = self.made()
        self.job.reset_mock()
        editor.chat.input.setPlainText("5場面目を作り直して")
        editor.chat.send()
        self.settle()
        self.job.assert_not_called()
        self.assertIn("1〜3", self.replies(editor)[-1])

    def send(self, editor, text):
        """text を送り、始まった依頼（始まらなければ None）を返す。"""
        self.job.reset_mock()
        editor.chat.input.setPlainText(text)
        with patch.object(editor, "open_studio") as self.studio:
            editor.chat.send()
            self.settle()
        return self.job.call_args.args[0] if self.job.called else None

    def test_a_change_of_look_keeps_what_the_scene_shows(self):
        editor, before = self.made()
        self.assertEqual(self.send(editor, "2場面目を作り直して 夜にして").parts[1][0], long_movie.parts_of(before)[1][0] + "。夜にして")

    def test_words_that_cannot_be_read_do_not_start_another_movie(self):
        """場面のつもりの文から、何分も掛かる別の動画を作り始めない。"""
        editor, _before = self.made()
        self.assertIsNone(self.send(editor, "2場面目と3場面目を作り直して"))
        self.assertIn("1 つずつ", self.replies(editor)[-1])
        self.studio.assert_not_called()
        self.assertIsNone(self.send(editor, "2場面目を作り直して 5秒"))
        self.assertIn("長さは変えられません", self.replies(editor)[-1])
        editor, _before = self.made(text="猫が歩く 4秒")
        self.assertIsNone(self.send(editor, "2場面目を作り直して"))
        self.assertIn("場面に分けて作った動画ではありません", self.replies(editor)[-1])
        self.studio.assert_not_called()

    def test_a_scene_of_another_model_or_rate_is_not_mixed(self):
        """大きさやコマ数の違う場面を、変換せずにつなぐと、壊れた動画になる。"""
        editor, before = self.made()
        again = replace(long_movie.redo(before, before.destination, 2), engine="wan14", size=(832, 480), fps=16)
        plan = MagicMock(engine="turbo", asked="wan14", gpu_note="")
        self.assertEqual(editor._prepared_request(again, plan).redo, 0)
        self.job.reset_mock()
        editor._draw_request(again)
        self.assertEqual(self.job.call_args.args[0].redo, 0)
        with patch.object(editor, "export_error"):
            self.finish(editor, stopped=True)
        for changed in (replace(again, engine="turbo", size=before.size), replace(long_movie.redo(before, self.root / "gone.mp4", 2))):
            editor._last_order = changed  # 作り直しを止めたあとに、出力の fps を替えた。前の動画を消した
            self.job.reset_mock()
            editor.repeat_text_video()
            self.assertEqual(self.job.call_args.args[0].redo, 0)
            with patch.object(editor, "export_error"):
                self.finish(editor, stopped=True)
        editor._last_order = again = long_movie.redo(before, before.destination, 2)
        self.job.reset_mock()
        editor.repeat_text_video()
        self.assertEqual(self.job.call_args.args[0].redo, 2)

    def test_a_renamed_movie_can_still_be_made_again(self):
        editor, before = self.made()
        moved = str(self.root / "renamed.mp4")
        os.rename(before.destination, moved)
        editor.library_changed([{**editor._history_records[0], "path": moved}], {before.destination: moved})
        self.assertTrue(editor.scene_button.isVisible())
        self.assertEqual(self.send(editor, "2場面目を作り直して").made_from, moved)

    def test_a_deleted_movie_has_no_button(self):
        editor, before = self.made()
        os.remove(before.destination)
        editor.scene_button.click()  # 別のソフトで消したあと。押しても何も起きないままにしない
        self.assertFalse(editor.scene_button.isVisible())
        self.assertIn("見つかりません", self.replies(editor)[-1])
        editor, before = self.made()
        os.remove(before.destination)
        editor.library_changed([], {before.destination: ""})
        self.assertFalse(editor.scene_button.isVisible())

    def test_an_idle_picture_movie_keeps_its_way_in_the_history(self):
        """元の姿勢に戻る動画は、どの場面も資料絵から始まる。記録に無いと、選び直したあとに、後ろの場面まで作り直す。"""
        editor, before = self.made()
        request = Request("呼吸する。元の姿勢に戻る", None, 12, 24, str(self.root / "idle.mp4"), engine="wan14i", reference=self.png("art"), anchor=True,
                          size=(768, 512), stabilize=True)
        shutil.copy(before.destination, request.destination)
        self.job.reset_mock()
        with patch.object(getting_started, "video_model_blocked", return_value=""):
            editor.start_instruction(request, download_ok=True)
        self.done(editor, request.destination)
        entry = json.loads(json.dumps(editor._history_records[0]))
        back = _request_from_record(entry, entry["path"])
        self.assertEqual((back.anchor, back.stabilize), (True, True))

    def test_a_movie_of_one_scene_has_no_button(self):
        editor, _request = self.made(text="猫が歩く 4秒")
        self.assertFalse(editor.scene_button.isVisible())

    def test_the_way_to_a_long_movie_is_on_the_first_screen(self):
        """長い動画を作れることと、どう分かれるかが、作り始める前に分かる。"""
        editor = self.editor((1366, 698))
        self.assertTrue(any("場面に分けて" in long_movie.foretold(b.text(), "turbo") for b in editor.start_examples))
        editor.start_input.setPlainText(self.LONG)
        self.settle()
        self.assertIn("12 秒の動画を、3 場面に分けて作ります", editor.start_note.text())
        self.assertIn("2. 敵が現れて戦う", editor.start_note.text())
        self.assertTrue(editor.start_note.isVisible() and editor.start_chat.isVisible())
        editor.start_input.clear()
        self.assertNotIn("場面に分けて", editor.start_note.text())
        editor.last_video = "a.mp4"
        editor.start_input.setPlainText("少し明るくして")
        self.assertNotIn("秒の動画になります", editor.start_note.text())
        editor.start_input.setPlainText("再生成 夜にして")
        self.assertNotIn("秒の動画になります", editor.start_note.text())

    def test_everything_fits_in_a_low_window(self):
        editor, _request = self.made(size=(1024, 560))
        self.assertTrue(editor.scene_button.isVisible())
        chat = editor.chat
        send = next(button for button in chat.findChildren(QPushButton) if button.text() == "送信")
        self.assertLessEqual(send.mapTo(chat, send.rect().bottomLeft()).y(), chat.height())


class AfterFirstMovieTest(Case):
    """1 本できたあとに、見る・少し直す・作り直す・止めてからやり直す、を迷わずにできること。"""

    def made(self, name="a.mp4", size=(1366, 698)):
        editor = self.editor(size)
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        movie = self.root / name
        movie.write_bytes(b"mp4")
        with patch.object(editor, "_show_playback", side_effect=lambda *_a, **_k: setattr(
                editor, "_preview_dialog", MagicMock())):
            editor._instruction_poster(QImage(self.png("poster")))
            self.finish(editor, str(movie))
        editor._preview_dialog = None
        return editor, str(movie)

    def send(self, editor, text):
        self.job.reset_mock()
        editor.chat.input.setPlainText(text)
        editor.chat.send()
        self.settle()

    def test_a_stopped_text_from_the_chat_can_be_sent_again(self):
        editor, _ = self.made()
        self.send(editor, "雪の森を小さなキツネが歩く 4秒")
        self.job.assert_called_once()
        self.assertEqual(editor.chat.input.toPlainText(), "")
        self.finish(editor, stopped=True)
        self.assertEqual(editor.chat.input.toPlainText(), "雪の森を小さなキツネが歩く 4秒")
        self.job.reset_mock()
        editor.chat.send()
        self.assertEqual(self.job.call_args.args[0].prompt, "雪の森を小さなキツネが歩く 4秒")

    def test_a_text_written_while_making_is_not_replaced_by_the_stopped_one(self):
        editor, _ = self.made()
        self.send(editor, "雪の森を小さなキツネが歩く 4秒")
        editor.chat.input.setPlainText("夜の街")
        self.finish(editor, stopped=True)
        self.assertEqual(editor.chat.input.toPlainText(), "夜の街")

    def test_the_big_picture_plays_the_movie(self):
        editor, movie = self.made()
        with patch.object(editor, "_show_playback") as play:
            QTest.mouseClick(editor.preview, Qt.MouseButton.RightButton)
            play.assert_not_called()
            QTest.mouseClick(editor.preview, Qt.MouseButton.LeftButton)
        play.assert_called_once_with(movie, temporary=False)
        self.assertIn("押すと再生", editor.preview.toolTip())
        self.assertEqual(editor.preview.cursor().shape(), Qt.CursorShape.PointingHandCursor)

    def test_the_big_picture_shows_that_it_plays(self):
        """押せば再生できる絵には、再生の印を重ねる。指の形と説明だけでは、マウスを乗せるまで、押せると分からない。"""
        editor, _ = self.made()
        preview = editor.preview
        self.assertTrue(preview.plays)
        middle, corner = preview.rect().center(), preview.rect().center() + QPoint(0, preview.pixmap().height() // 2 - 6)
        marked = preview.grab().toImage()
        preview.plays = False
        plain = preview.grab().toImage()
        self.assertNotEqual(marked.pixelColor(middle), plain.pixelColor(middle))
        self.assertEqual(marked.pixelColor(corner), plain.pixelColor(corner))  # 印は真ん中だけで、絵を隠さない

    def test_a_picture_that_does_not_play_has_no_mark(self):
        editor, _ = self.made()
        editor.add_frames([self.png("one"), self.png("two")])
        self.settle()
        self.assertFalse(editor.preview.plays)
        editor.dirty = False
        editor.new_project()
        self.settle()
        self.assertFalse(editor.preview.plays)

    def test_a_picture_that_is_not_the_movie_does_not_play(self):
        editor, _ = self.made()
        with patch.object(editor, "_show_playback") as play:
            self.send(editor, "雪の森を小さなキツネが歩く 4秒")
            editor._instruction_draft(QImage(self.png("draft")))
            QTest.mouseClick(editor.preview, Qt.MouseButton.LeftButton)
            self.finish(editor, stopped=True)
            editor.add_frames([self.png("one"), self.png("two")])
            self.settle()
            QTest.mouseClick(editor.preview, Qt.MouseButton.LeftButton)
            self.assertNotEqual(editor.preview.cursor().shape(), Qt.CursorShape.PointingHandCursor)
            editor.dirty = False
            editor.new_project()
            self.settle()
            QTest.mouseClick(editor.preview, Qt.MouseButton.LeftButton)
        play.assert_not_called()
        self.assertTrue(editor.start_actions.isVisible())
        self.assertNotEqual(editor.start_input.cursor().shape(), Qt.CursorShape.PointingHandCursor)

    def test_a_movie_that_was_moved_away_is_told(self):
        editor, _ = self.made()
        editor._created_video = str(self.root / "moved.mp4")
        with patch.object(editor, "preview_error") as told, patch.object(editor, "_show_playback") as play:
            QTest.mouseClick(editor.preview, Qt.MouseButton.LeftButton)
        told.assert_called_once()
        play.assert_not_called()

    def test_remaking_goes_on_without_asking_for_a_file_name(self):
        editor, movie = self.made()
        with patch.object(QFileDialog, "getSaveFileName", side_effect=AssertionError("保存先を選ぶ窓が開きました")), \
                patch.object(desktop, "save_suggestion", return_value=str(self.root / "next.mp4")):
            self.send(editor, "再生成 夜にして")
        request = self.job.call_args.args[0]
        self.assertEqual(request.prompt, TEXT + "。夜にして")
        self.assertEqual(request.destination, str(self.root / "next.mp4"))
        self.assertNotEqual(request.destination, movie)

    def test_every_example_in_the_reply_works_as_it_is(self):
        import re
        editor, movie = self.made()
        reply = self.replies(editor)[-1]
        self.assertTrue(reply.startswith("作成しました"))
        self.assertNotIn("<", reply)  # 記号ごと送ると、記号が依頼の文に入る
        self.assertIn(editor.history_edit.text(), reply)
        examples = [text for text in re.findall("「(.+?)」", reply) if text != editor.history_edit.text()]
        self.assertEqual(len(examples), 2)
        with patch.object(editor, "open_studio") as studio:
            self.send(editor, examples[0])
        self.assertEqual((studio.call_args.kwargs["paths"], studio.call_args.kwargs["command"]), ([movie], examples[0]))
        self.job.assert_not_called()
        self.send(editor, examples[1])
        self.job.assert_called_once()

    def example(self, editor):
        import re
        found = re.search("「(再生成 .+?)」", self.replies(editor)[-1])
        return found and found.group(1)

    def test_an_example_that_was_used_is_not_offered_again(self):
        """返事の例をそのまま送り続けても、前と同じ動画だと断られず、同じ言葉も重ならない。"""
        for engine in ("turbo", "simple"):
            with self.subTest(engine=engine):
                editor, movie = self.made()
                editor.last_request = editor._last_order = Request(
                    "赤いボールが右へ", None, 4, 24, movie, engine=engine)
                sent = []
                editor.conversation.post(editor._how_to_go_on(editor.last_request))
                while example := self.example(editor):
                    self.assertNotIn(example, sent)
                    sent.append(example)
                    self.send(editor, example)
                    self.job.assert_called_once()
                    self.assertEqual(self.job.call_args.args[0].prompt.count(example.split(" ", 1)[1]), 1)
                    editor._preview_dialog = MagicMock()
                    self.finish(editor, movie)
                    editor._preview_dialog = None
                self.assertGreaterEqual(len(sent), 3)
                self.assertIn("「少し明るく」", self.replies(editor)[-1])

    def film(self, name="film.mp4"):
        path = self.root / name
        subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=blue:size=64x36:rate=24",
                        "-t", "3", "-pix_fmt", "yuv420p", str(path)], check=True, timeout=60)
        return str(path)

    def wait(self, ready):
        end = time.monotonic() + 20
        while not ready() and time.monotonic() < end:
            QTest.qWait(20)
        return ready()

    def test_the_movie_pressed_in_the_history_is_the_one_to_change(self):
        editor, newest = self.made()
        older, exported = self.film("older.mp4"), self.film("exported.mp4")
        recipe = {"engine": "turbo", "seconds": 6, "fps": 24, "size": [512, 288], "motion": .55, "density": 4, "crf": 18, "seed": 7}
        editor._add_history({"path": older, "prompt": "雪の森を狐が歩く", **recipe})
        editor.keep_exported(exported)
        self.settle()
        self.assertEqual(editor.last_video, newest)  # 並べ直しで選ばれただけの動画には、替えない

        def press(path):
            row = next(i for i, x in enumerate(editor._history_records) if x["path"] == path)
            box = editor.history_list
            box.scrollToItem(box.item(row))
            QTest.mouseClick(box.viewport(), Qt.MouseButton.LeftButton, pos=box.visualItemRect(box.item(row)).center())
            self.settle()
        press(older)
        self.assertEqual(editor.last_video, older)
        self.assertEqual(editor.chat.title.text(), "older.mp4")
        self.assertIn("older.mp4", editor.statusBar().currentMessage())
        self.assertFalse(editor.preview.pixmap().isNull())
        self.send(editor, "再生成")
        again = self.job.call_args.args[0]
        self.assertEqual((again.prompt, again.seconds, again.size, again.seed), ("雪の森を狐が歩く", 6, (512, 288), 8))
        editor._instruction_job = None
        with patch.object(editor, "open_studio") as studio:
            self.send(editor, "少し明るく")
        self.assertEqual(studio.call_args.kwargs["paths"], [older])
        press(exported)  # 指示の記録が無い動画。前に選んだ動画の指示で作り直さない
        self.send(editor, "再生成")
        self.job.assert_not_called()
        self.assertIn("指示の記録がありません", editor.conversation.entries[-1]["content"])

    def test_the_history_does_not_change_the_movie_while_making(self):
        editor, newest = self.made()
        editor._add_history({"path": self.film("older.mp4"), "prompt": "雪の森"})
        editor.artwork = chosen = self.png("chosen")
        editor._instruction_job = MagicMock()
        editor.history_list.setCurrentRow(0)
        editor._take_from_history()
        self.assertEqual(editor.last_video, newest)
        editor._instruction_job = None
        editor._take_from_history()
        self.assertEqual((Path(editor.last_video).name, editor.artwork), ("older.mp4", chosen))
        Path(newest).unlink()
        editor.history_list.setCurrentRow(1)
        editor._take_from_history()
        self.assertEqual(Path(editor.last_video).name, "older.mp4")
        self.assertIn("見つかりません", editor.statusBar().currentMessage())

    def test_the_movie_starts_with_one_press(self):
        """絵を押したときも「再生」を押したときも、開いた窓で、もう一度「再生」を押させない。"""
        editor, _ = self.made()
        editor._created_video = editor._history_records[0]["path"] = self.film()
        editor.history_list.setCurrentRow(0)
        for name, press in (("絵", lambda: QTest.mouseClick(editor.preview, Qt.MouseButton.LeftButton)),
                            ("作成履歴", editor.play_history)):
            with self.subTest(name):
                press()
                view = editor._preview_dialog
                self.assertIsNotNone(view)
                try:
                    self.assertTrue(self.wait(lambda: view.player.position() > 0), view.notice.text())
                    self.assertEqual(view.player.playbackState(), QMediaPlayer.PlaybackState.PlayingState)
                    self.assertEqual(view.play_button.text(), "一時停止")
                finally:
                    view.reject()  # 動画のファイルを手放す
                    self.settle()

    def test_the_playback_leads_to_the_editor(self):
        """できた動画の再生の窓から、閉じて履歴を探さずに、そのまま動画編集へ進める。"""
        editor, _ = self.made()
        movie = editor._history_records[0]["path"] = self.film()

        def shown(**how):
            """読み込みの途中で閉じると、動画のファイルがしばらく開いたままになり、Windows では後片付けで消せない。"""
            editor._show_playback(movie, **how)
            view = editor._preview_dialog
            self.assertTrue(self.wait(lambda: view.player.duration() > 0), view.notice.text())
            return view
        for press, opened in ((lambda view: view.following.click(), 1), (lambda view: view.dismiss.click(), 0)):
            view = shown(temporary=False)
            self.assertEqual(view.following.text(), "動画編集で開く")
            with patch.object(editor, "open_studio") as studio:
                press(view)
                self.assertIsNone(editor._preview_dialog)  # 動画編集は、再生の窓が動画のファイルを放したあとに開く
                self.settle()
            self.assertEqual(studio.call_count, opened)
            if opened:
                studio.assert_called_once_with(paths=[movie])
        editor._studios = 1  # 編集中にできた動画の窓からは、もう 1 つの動画編集を重ねない
        view = shown(temporary=False)
        self.assertIsNone(view.following)
        view.reject()
        editor._studios = 0
        view = shown()  # 一時的なプレビューは、閉じると消えるので、編集に渡さない
        self.assertIsNone(view.following)
        view.reject()

    def test_the_exported_movie_is_found_in_the_history(self):
        """書き出した動画を、動画編集を閉じたあとも、作成履歴の「再生」で見られる。"""
        editor, first = self.made()
        last = editor.last_video
        done = self.film("完成.mp4")
        editor._show_history(False)
        studio = Studio(editor._settings, editor)
        self.addCleanup(studio.deleteLater)
        for _ in range(2):  # 同じ動画を 2 つ並べない
            studio.job = MagicMock(error="", preview=False, path=done, movie=studio.movie, moved="")
            studio.finished_export()
        self.assertEqual([entry["path"] for entry in editor._history_records], [done, first])
        self.assertIn("動画編集で書き出し", editor.history_list.item(0).text())
        self.assertEqual(editor.history_list.currentRow(), 0)  # 「再生」などの対象を、いちばん上に見えている動画にそろえる
        self.assertTrue(editor.history_dock.isHidden())  # 閉じてある作成履歴を、書き出すたびに開かない
        self.assertEqual(editor.last_video, last)  # チャットの「少し明るく」は、今までどおり作った動画に効く
        again = Editor(QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(self.shut, again)
        self.assertEqual(again._history_records[0]["path"], done)
        for i in range(40):  # 書き出しを重ねても、指示を再利用できる記録を押し出さない
            editor.keep_exported(f"{i}.mp4")
        paths = [entry["path"] for entry in editor._history_records]
        self.assertEqual((len(paths), paths[0], paths[-1]), (30, "39.mp4", first))

    def test_letting_go_outside_the_picture_cancels(self):
        editor, _ = self.made()
        box, middle = editor.preview, editor.preview.rect().center()
        shown = box.pixmap().deviceIndependentSize()
        aside = QPoint(middle.x(), 1) if box.height() - shown.height() > 6 else QPoint(1, middle.y())
        left = Qt.MouseButton.LeftButton
        with patch.object(editor, "_show_playback") as play:
            for start, end in ((middle, QPoint(-30, -30)), (middle, aside), (aside, middle), (aside, aside)):
                with self.subTest(start=start, end=end):
                    QTest.mousePress(box, left, pos=start)
                    QTest.mouseRelease(box, left, pos=end)
                    play.assert_not_called()
            QTest.mousePress(box, left, pos=middle)
            QTest.mouseRelease(box, left, pos=middle + QPoint(3, 3))
            play.assert_called_once()
        for place, shape in ((aside, Qt.CursorShape.ArrowCursor), (middle, Qt.CursorShape.PointingHandCursor)):
            editor.eventFilter(box, QMouseEvent(QEvent.Type.MouseMove, QPointF(place), QPointF(box.mapToGlobal(place)),
                                                Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
            self.assertEqual(box.cursor().shape(), shape)

    def windows(self, editor, text):
        """text を送って開いた窓の種類。動画編集は、開いてすぐの頼みを終えてから閉じる。"""
        seen = []

        def dialogs():
            return [w for w in self.app.topLevelWidgets() if w.isVisible() and isinstance(w, QDialog)]

        before = dialogs()  # ほかの試験が残した窓は、数えない

        def opened(studio):
            self.settle()
            seen.extend(w for w in dialogs() if w is not studio and w not in before)
            seen.append(studio)
            self.tab = studio.tabs.currentWidget().widget()
            self.brightness = studio.movie.clips[0].brightness
            studio.player.setSource(QUrl())
            studio.other.setSource(QUrl())

        def show(studio):
            studio.show()
            opened(studio)
            studio.hide()

        with patch.object(Studio, "exec", show), patch.object(getting_started, "offer_setup") as offer, \
                patch("moviemaker.chat.Conversation.ask") as self.ask:
            self.send(editor, text)
        self.assertEqual(offer.call_count, 0)
        return [type(window).__name__ for window in seen]

    CANNOT = ("もう一回", "もう一度作って", "やり直して", "保存先を開いて", "もう一度", "やり直し", "いい感じにして")

    def test_words_that_cannot_be_done_open_no_window(self):
        """AI で読めない PC で、直しと読めない文を送っても、窓を開かず、次の 1 手を返事で伝える。"""
        editor, _ = self.made()
        editor.last_video = self.film()
        for needs, writer in ((False, False), (True, True)):
            self.needs.return_value = needs
            first_setup.writer_ready.return_value = writer
            for text in self.CANNOT:
                with self.subTest(text=text, needs=needs):
                    editor.chat.input.clear()
                    self.assertEqual(self.windows(editor, text), [])
                    self.job.assert_not_called()
                    for said in ("「同じ依頼で生成」", "「少し明るく」", "「作成履歴」の「保存先を開く」"):
                        self.assertIn(said, self.replies(editor)[-1])
                    if text != "やり直し":  # 履歴が無いための断りは、AI に読ませても変わらない
                        self.assertIn("「相談」", self.replies(editor)[-1])  # AI に読ませる準備の入口
                    self.assertEqual(editor.chat.input.toPlainText(), text)  # 直して送り直せる
                    # 残した編集画面が動画を開いたままだと、Windows では、その動画を消すことも名前を変えることもできない
                    self.assertEqual([s for s in editor.findChildren(Studio) if not s.player.source().isEmpty()], [])
        self.assertEqual(editor.history_folder_button.text(), "保存先を開く")
        self.needs.return_value = False
        self.send(editor, "同じ依頼で生成")
        self.assertEqual(self.job.call_args.args[0].prompt, TEXT)

    def test_a_change_opens_only_the_editing_window(self):
        editor, _ = self.made()
        editor.last_video = self.film()
        for text, brightness in (("少し明るく", 5), ("編集", 0)):
            with self.subTest(text=text):
                self.assertEqual(self.windows(editor, text), ["Studio"])
                self.assertIsInstance(self.tab, Chat)  # 返事と入力欄は、編集画面の中に見える
                self.assertEqual(self.brightness, brightness)
        self.assertEqual(self.windows(editor, "いい感じにして"), ["Studio"])  # AI が読める PC では、読ませる
        self.ask.assert_called_once()
        self.assertIn("「同じ依頼で生成」", self.replies(editor)[-1])

    def test_choosing_the_music_opens_the_editing_window_it_talks_about(self):
        editor, _ = self.made()
        editor.last_video = self.film()
        self.assertEqual(self.windows(editor, "BGMを付けて"), ["Studio"])
        self.assertIn("編集画面の右にある「BGM」", self.replies(editor)[-1])

    def test_escape_in_the_editing_chat_leaves_the_chat_only(self):
        studio = Studio(QSettings(str(self.root / "s.ini"), QSettings.Format.IniFormat), None)
        self.addCleanup(studio.deleteLater)
        studio.show()
        studio.open_chat()
        self.settle()
        studio.chat_panel.input.setPlainText("書きかけ")
        studio.chat_panel.input.setFocus()
        QTest.keyClick(studio.chat_panel.input, Qt.Key.Key_Escape)
        self.assertTrue(studio.isVisible())
        self.assertIsNot(studio.tabs.currentWidget(), studio.chat_window)
        self.assertEqual(studio.chat_panel.input.toPlainText(), "書きかけ")
        studio.setFocus()
        QTest.keyClick(studio, Qt.Key.Key_Escape)  # チャットの外では、今までどおり閉じる
        self.assertFalse(studio.isVisible())

    def test_a_change_to_a_lost_movie_opens_no_window(self):
        editor, _ = self.made()
        editor.last_video = str(self.root / "lost.mp4")
        with patch("moviemaker.studio.QMessageBox.warning") as told:
            self.assertEqual(self.windows(editor, "少し明るく"), [])
        told.assert_not_called()
        self.assertIn("「動画を追加」", self.replies(editor)[-1])


class BestModelTest(Case):
    """MiniMax H3 の動く PC。資料絵を選ばなければ、ほかの「文章から動画」と同じに、文だけで作り、作り直せる。"""
    H3 = True
    made, send = AfterFirstMovieTest.made, AfterFirstMovieTest.send

    def test_the_movie_can_be_made_again_from_the_chat(self):
        editor, _ = self.made()
        first = editor.last_request
        self.assertEqual((first.engine, first.reference), ("h3", ""))
        for text, prompt, seconds, size in (
                ("再生成", TEXT, 4, (864, 480)), ("再生成 夜にして", TEXT + "。夜にして", 4, (864, 480)),
                ("再生成 縦長にして", TEXT, 4, (480, 864)), ("再生成 12秒", TEXT, 12, (864, 480))):
            with self.subTest(text):
                editor._instruction_job = None
                self.send(editor, text)
                self.job.assert_called_once()
                made = self.job.call_args.args[0]
                self.assertEqual((made.engine, made.prompt, made.seconds, made.size, made.reference), ("h3", prompt, seconds, size, ""))
                self.assertNotEqual(made.seed, first.seed)

    def test_the_same_order_can_be_sent_again(self):
        editor, _ = self.made()
        first = editor.last_request
        self.assertTrue(editor.repeat_button.isEnabled())
        for act in (editor.repeat_button.click, lambda: self.send(editor, "同じ依頼で生成")):
            self.job.reset_mock()
            act()
            made = self.job.call_args.args[0]
            self.assertEqual((made.engine, made.prompt, made.seed, made.size), ("h3", first.prompt, first.seed, first.size))
            editor._instruction_job = None

    def test_the_mark_of_a_new_movie_asks_for_no_picture(self):
        editor, _ = self.made()
        with patch.object(QFileDialog, "getOpenFileName", side_effect=AssertionError("資料絵を聞きました")):
            self.send(editor, "生成: 猫が海辺を走る 4秒")
        made = self.job.call_args.args[0]
        self.assertEqual((made.engine, made.prompt, made.reference), ("h3", "猫が海辺を走る 4秒", ""))

    def test_the_way_to_go_on_fits_a_movie_made_from_a_sentence(self):
        editor, movie = self.made()
        self.assertIn("次の動画は、そのまま指示を送信します", self.replies(editor)[-1])
        self.assertTrue(editor.history_reuse.isVisibleTo(editor))
        told = editor.reuse_request({"engine": "h3", "prompt": TEXT, "path": movie, "seed": 5})
        self.assertNotIn("資料絵を選んで", told)

    def test_someone_who_wants_the_drawing_is_not_asked_every_time(self):
        """MiniMax H3 の取得をせずに「AI 作画で作る」を選んだ人に、次の文でも同じ取得を勧めない。"""
        editor = self.editor()
        self.assertEqual(editor.video_backend()[0], "h3")
        editor._use_drawing()
        self.assertEqual(editor.video_backend()[0], "turbo")
        self.shut(editor)
        self.assertEqual(self.editor().video_backend()[0], "turbo")

    def test_a_model_that_needs_a_picture_gives_way_for_the_next_text_too(self):
        editor = self.editor()
        editor._settings.setValue("video/nativeSelected", "portrait")
        editor._pick_default_model()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        self.finish(editor, str(self.root / "1.mp4"))
        editor._preview_dialog = None
        with patch.object(editor, "open_studio") as studio:
            self.send(editor, "雪の森を小さなキツネが歩く 4秒")
        studio.assert_not_called()
        self.assertEqual(self.job.call_args.args[0].engine, "h3")
        self.assertEqual(editor._settings.value("video/nativeSelected"), "portrait")


class AfterFirstBestMovieTest(AfterFirstMovieTest):
    """同じ所を、初めの生成モデルが MiniMax H3 の PC でも確かめる。"""
    H3 = True


class BestModelScreensTest(BothScreensTest):
    """同じ所を、初めの生成モデルが MiniMax H3 の PC でも確かめる。"""
    H3 = True


class FetchNoteTest(Case):
    """「指示」タブの、取得の量の文。"""

    def test_it_is_told_anew_when_the_tab_opens_and_when_the_model_list_closes(self):
        editor = self.editor()
        form = editor.instructions
        editor._show_editor_tab(0)
        with patch.object(first_setup, "fetch_note", return_value="") as note:
            form.engine.setCurrentIndex(form.engine.findData("turbo"))
            self.assertIn("初回は約", form.explanation.text())
            form.samples.setCurrentIndex(2)
            editor._show_editor_tab(2)
            note.return_value = "途中まで取得済みで、残りは約 1.0 GB です。"
            editor._show_editor_tab(0)
            self.assertIn("残りは約 1.0 GB", form.explanation.text())
            self.assertEqual(form.samples.currentIndex(), 2)  # 選んである物は、そのまま
            note.return_value = "モデルは取得済みです。"
            with patch.object(desktop, "ModelCatalogView"):
                editor.show_model_catalog()
            self.assertIn("取得済みです", form.explanation.text())
            self.assertNotIn("残りは約", form.explanation.text())

    def test_it_is_told_anew_after_a_movie_fetched_the_model(self):
        editor = self.editor()
        form = editor.instructions
        editor._show_editor_tab(0)
        with patch.object(first_setup, "fetch_note", return_value="") as note:
            form.engine.setCurrentIndex(form.engine.findData("turbo"))
            editor.chat.input.setPlainText(TEXT)
            editor.chat.send()
            editor._show_editor_tab(0)
            note.return_value = "モデルは取得済みです。"
            with patch.object(editor, "export_error"):
                self.finish(editor, error="失敗しました")
            self.assertIn("取得済みです", form.explanation.text())

    def test_a_small_rest_is_not_told_as_zero(self):
        with patch.object(first_setup, "model_ready", return_value=False), \
                patch.object(first_setup.model_download_view, "remaining", return_value=1234):
            self.assertIn("残りは約 1,234 バイト", first_setup.fetch_note("turbo"))
        with patch.object(first_setup, "model_ready", return_value=False), \
                patch.object(first_setup.model_download_view, "remaining", return_value=1_200_000_000):
            self.assertIn("残りは約 1.2 GB", first_setup.fetch_note("turbo"))


class WaitTest(Case):
    """作っている間、止まって見えないこと。"""

    def test_time_goes_on_and_the_old_picture_is_not_taken_for_the_new_one(self):
        editor = self.editor()
        editor._created_preview = desktop.QPixmap(64, 36)
        editor.select(-1)
        editor.chat.input.setPlainText(TEXT)
        editor.chat.send()
        self.settle()
        self.assertTrue(editor.work_clock.isVisible())
        self.assertIn("0 分 0 秒", editor.work_clock.text())
        editor._work_began -= 65
        editor._tell_time()
        self.assertIn("1 分 5 秒", editor.work_clock.text())
        self.assertIn("前に作成した動画", editor.metadata.text())
        with patch.object(editor, "export_error"):
            self.finish(editor, error="失敗しました")
        self.assertFalse(editor.work_clock.isVisible())
        self.assertEqual(editor.metadata.text(), "作成した動画のサムネイル")

    def test_the_time_does_not_lie_on_a_long_notice(self):
        editor = self.editor((700, 470))
        editor.chat.input.setPlainText(TEXT)
        editor.chat.send()
        self.settle()
        bar, clock = editor.statusBar(), editor.work_clock
        for text in ("短い知らせ", "あ" * 38, "あ" * 48, "あ" * 90, "短い知らせ"):
            editor._instruction_stage("素材", text)
            self.settle()
            with self.subTest(text):
                right = 6 + bar.fontMetrics().horizontalAdvance(bar.currentMessage())
                self.assertTrue(clock.isHidden() or right < clock.x(), (right, clock.x(), clock.text()))
        self.assertTrue(clock.isVisible())
        self.assertIn("作成を始めてから", clock.text())


class LongWaitTest(Case):
    """動画ができるまでの長い待ちと、できたあと: どれだけ待つか、いつ終わったか、どこにあるかが分かること。"""

    def test_a_movie_drawn_smaller_is_told_in_the_conversation(self):
        from moviemaker.wan_a14b import DREW_SMALL
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        with patch.object(editor.conversation, "post") as post:
            editor._instruction_stage(DREW_SMALL, "480×272 で描きました。")
        post.assert_called_once_with("480×272 で描きました。")

    def test_the_time_left_is_shown_while_the_pictures_are_made(self):
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        with patch.object(desktop.time, "monotonic", return_value=1000.0) as now:
            editor.start_chat.click()

            def after(seconds, title, detail):
                now.return_value = 1000.0 + seconds
                editor._instruction_stage(title, detail)
                self.assertIn(f"{title}：{detail}", editor.work_stage.text())
                return editor.work_stage.text()
            self.assertNotIn("残り時間", after(0, "AI", "生成環境を起動しています。"))
            self.assertNotIn("残り時間", after(100, "動画生成", "1 / 30 ステップ"))  # 起動の時間を、速さに数えない
            self.assertNotIn("残り時間", after(105, "動画生成", "2 / 30 ステップ"))  # 短すぎて、まだ当てにならない
            self.assertIn("この段の残り時間の目安　8 分", after(200, "動画生成", "6 / 30 ステップ"))
            self.assertIn(editor.work_stage.text(), editor.preview.text())
            self.assertNotIn("残り時間", after(210, "AI作画", "5 / 33 枚"))  # 段が替わったら、測り直す
            self.assertNotIn("残り時間", after(240, "RIFE", "補間モデルを確認しています。"))
            self.assertNotIn("残り時間", after(300, "AI作画", "1 / 33 枚"))
            now.return_value = 1500.0
            self.finish(editor, stopped=True)
            editor.start_chat.click()
            self.assertNotIn("残り時間", after(900, "AI作画", "20 / 33 枚"))  # 前の動画の速さを、次に持ち越さない

    def test_the_time_left_is_shown_for_what_each_model_really_sends(self):
        """LTX-Video と Wan 2.2 は、単位の無い「n / N」を送る。文字列を写さずに、それぞれの処理から受け取って確かめる。"""
        from test_ltx_presets import worker_modules
        from moviemaker import ltx_video, wan_idle

        def steps(_pipe, **kwargs):
            for index in range(kwargs["num_inference_steps"]):
                kwargs["callback_on_step_end"](None, index, None, {})
            return MagicMock(frames=[[object()] * kwargs["num_frames"]])
        sent = {"ltx": [], "wan22": []}
        picture = MagicMock(width=64, height=36)
        (self.root / "model_index.json").write_text("{}", encoding="utf8")
        with worker_modules([]), patch.dict(os.environ, {"MOVIEMAKER_LTX": str(self.root)}):
            wan_idle.sample(lambda **kwargs: steps(None, **kwargs), picture, "x", 5, 1, lambda *note: sent["wan22"].append(note))
            with patch.object(sys.modules["diffusers"].LTXImageToVideoPipeline, "__call__", steps):
                from PIL import Image
                ltx_video.infer(dict(size=(224, 352), count=25, seed=1, anchor=False, model_profile=""),
                                Image.new("RGB", (224, 352)), "x", lambda *note: sent["ltx"].append(note))
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        for name, notes in sent.items():
            with self.subTest(name=name), patch.object(desktop.time, "monotonic", return_value=0.0) as now:
                editor._pace = None
                shown = []
                for note in notes:
                    now.return_value += 20
                    editor._instruction_stage(*note)
                    shown.append(editor.work_stage.text())
                counted = [text for text in shown if " / " in text]
                self.assertEqual(len(counted), 50)
                self.assertNotIn("残り時間", counted[0])
                self.assertIn("この段の残り時間の目安　16 分", counted[1])
                self.assertTrue(all("残り時間" in text for text in counted[1:]))
                self.assertFalse(any("残り時間" in text for text in shown if text not in counted))

    def test_the_taskbar_tells_the_end_only_to_a_person_who_is_away(self):
        for active, times in ((None, 1), (MagicMock(), 0)):
            for result in ({"path": str(self.root / "a.mp4")}, {"error": "作れませんでした。"}):
                with self.subTest(active=active, result=result):
                    editor = self.editor()
                    editor.start_input.setPlainText(TEXT)
                    editor.start_chat.click()
                    with patch.object(QApplication, "activeWindow", return_value=active), \
                            patch.object(QApplication, "alert") as alert, \
                            patch.object(editor, "_show_playback", side_effect=lambda *_a, **_k: setattr(editor, "_preview_dialog", MagicMock())), \
                            patch.object(editor, "export_error"):
                        self.finish(editor, **result)
                    self.assertEqual([call.args[0] for call in alert.call_args_list], [editor] * times)
                    editor._preview_dialog = None
                    self.shut(editor)

    def test_the_playback_tells_that_the_file_is_there_and_opens_its_folder(self):
        name = "夕暮れ <b>&amp; 海.mp4"
        view = Playback(str(self.root / name), None, temporary=False, in_history=True)
        self.addCleanup(view.deleteLater)
        view._status(QMediaPlayer.MediaStatus.LoadedMedia)
        self.assertIn(escape(name), view.notice.text())  # 名前の記号を、書式として読ませない
        with patch.object(playback.QDesktopServices, "openUrl", return_value=True) as opened:
            view.notice.linkActivated.emit("folder")
        self.assertEqual(Path(opened.call_args.args[0].toLocalFile()), self.root)
        with patch.object(playback.QDesktopServices, "openUrl", return_value=False):
            view.notice.linkActivated.emit("folder")
        self.assertIn("開けませんでした", view.notice.text())
        view._status(QMediaPlayer.MediaStatus.LoadedMedia)  # 繰り返しの再生で届いても、もう一度押せる
        self.assertIn(escape(name), view.notice.text())
        with patch.object(playback.QDesktopServices, "openUrl", return_value=True) as opened:
            view.notice.linkActivated.emit("folder")
        opened.assert_called_once()
        self.assertIn('href="folder"', view.notice.text())
        self.assertNotIn("開けませんでした", view.notice.text())
        view._error(None, "<b>壊れています</b>")
        self.assertEqual(view.notice.textFormat(), Qt.TextFormat.PlainText)
        view.reject()
        preview = Playback(str(self.root / name), None)  # 一時的なプレビューは、保存していない
        self.addCleanup(preview.deleteLater)
        preview._status(QMediaPlayer.MediaStatus.LoadedMedia)
        self.assertNotIn("保存先", preview.notice.text())
        preview.reject()

    def test_the_folder_link_is_reached_by_the_keyboard(self):
        view = Playback(str(self.root / "a.mp4"), None, temporary=False, in_history=True)
        self.addCleanup(view.deleteLater)
        view.player.blockSignals(True)  # 動画のファイルは作らない。読めない知らせで、文を替えさせない
        view.show()
        view._status(QMediaPlayer.MediaStatus.LoadedMedia)
        self.settle()
        with patch.object(playback.QDesktopServices, "openUrl", return_value=True) as opened:
            for _ in range(8):
                QTest.keyClick(view.focusWidget() or view, Qt.Key.Key_Tab)
                if view.focusWidget() is view.notice:  # 文の全体に移ってから、次の Tab でリンクに移る
                    QTest.keyClick(view.notice, Qt.Key.Key_Return)
                if opened.called:
                    break
        opened.assert_called_once()
        self.assertTrue(view.isVisible())  # 同じ Enter で、窓まで閉じない
        view.reject()

    def test_a_long_name_does_not_squeeze_the_picture(self):
        """空白の無い長い名前でも、説明を 1 行に収め、全体はツールチップで見せる。"""
        name = "long_" + "a" * 150 + "_end.mp4"
        view = Playback(str(self.root / name), None, temporary=False, in_history=True)
        self.addCleanup(view.deleteLater)
        view.player.blockSignals(True)
        view.show()
        view._status(QMediaPlayer.MediaStatus.LoadedMedia)
        for width in (800, 460, 1000):
            with self.subTest(width=width):
                view.resize(width, 540)
                self.settle()
                text = view.notice.text()
                self.assertNotIn(name, text)
                self.assertIn("…", text)
                self.assertIn("long_", text)
                self.assertIn(".mp4", text)
                self.assertIn("保存先を開く", text)
                self.assertLess(view.notice.heightForWidth(view.notice.width()), 2 * view.notice.fontMetrics().height())
        self.assertIn(name, view.notice.toolTip())
        view.reject()

    def test_the_exported_movie_is_in_sight_after_the_editor_closes(self):
        """低い履歴では 1 行しか見えない。見えている動画と、ボタンの対象を、必ず同じにする。"""
        editor = self.editor((1366, 698))
        editor._history_records = [{"path": str(self.root / f"{i}.mp4"), "prompt": TEXT, "engine": "turbo"} for i in range(6)]
        editor._refresh_history()
        editor._show_editor_tab(2)
        editor._show_history(True)
        self.settle()
        editor.history_list.setFixedHeight(58)
        self.settle()
        for row in (0, 5):
            with self.subTest(row=row):
                editor.history_list.setCurrentRow(row)
                self.settle()
                editor.keep_exported(str(self.root / f"完成{row}.mp4"))
                self.settle()
                box = editor.history_list
                made = str(self.root / f"完成{row}.mp4")
                self.assertEqual(box.currentRow(), 0)
                self.assertTrue(box.viewport().rect().contains(box.visualItemRect(box.item(0)).center()))
                self.assertIn(Path(made).name, box.item(0).text())
                self.assertIn("いちばん上", editor.statusBar().currentMessage())
                with patch.object(editor, "_play_file") as play, patch.object(editor, "open_studio") as studio, \
                        patch.object(desktop.QDesktopServices, "openUrl", return_value=True) as folder:
                    editor.history_button.click()
                    editor.history_edit.click()
                    editor.history_folder_button.click()
                play.assert_called_once_with(made)
                studio.assert_called_once_with(paths=[made])
                self.assertEqual(Path(folder.call_args.args[0].toLocalFile()), self.root)
                # 作った動画の指示は、その動画を選び直せば使える
                self.assertTrue(editor.history_reuse.isHidden())
                before = next(i for i, entry in enumerate(editor._history_records) if entry.get("engine") == "turbo")
                box.setCurrentRow(before)
                self.settle()
                self.assertTrue(box.viewport().rect().contains(box.visualItemRect(box.item(before)).center()))
                self.assertFalse(editor.history_reuse.isHidden())
                editor.instructions.prompt.clear()
                editor.history_reuse.click()
                self.assertEqual(editor.instructions.prompt.toPlainText(), TEXT)
        editor._show_history(False)
        editor.keep_exported(str(self.root / "別.mp4"))
        self.assertNotIn("作成履歴", editor.statusBar().currentMessage())  # 閉じてある欄を案内しない
        self.assertIn("別.mp4", editor.statusBar().currentMessage())

    def test_the_pc_does_not_sleep_while_a_movie_is_made_or_exported(self):
        from moviemaker import gpu_setup, instruction, studio
        request = Request(TEXT, None, 4, 24, str(self.root / "a.mp4"), engine="turbo")
        job = instruction.InstructionJob(request, None)
        for run, inside in ((job.run, "moviemaker.instruction.save_video"),
                            (studio.Encode(None, "a.mp4", False, None).run, "moviemaker.studio.render"),
                            (desktop.ExportJob(Project(["a.png", "b.png"]), "a.mp4", None).run, "moviemaker.desktop.load_original_frames")):
            for error in (None, RuntimeError("x")):  # 失敗したときも、眠れるように戻す
                with self.subTest(inside=inside, error=error), patch.object(gpu_setup, "keep_awake") as awake, \
                        patch(inside, side_effect=lambda *_a, **_k: self.assertEqual(
                            [call.args for call in awake.call_args_list], [(True,)]) or self.fail_with(error)):
                    run()
                    self.assertEqual([call.args for call in awake.call_args_list], [(True,), (False,)])

    def test_the_taskbar_tells_the_end_of_an_export_of_pictures(self):
        editor = self.editor()
        for error in ("", "書けませんでした。"):
            with self.subTest(error=error), patch.object(QApplication, "activeWindow", return_value=None), \
                    patch.object(QApplication, "alert") as alert, patch.object(editor, "export_error"):
                editor.job = MagicMock(is_preview=False, moved="")
                editor._result = (str(self.root / "a.mp4"), error)
                editor._finish_export()
                alert.assert_called_once_with(editor)

    @staticmethod
    def fail_with(error):
        if error:
            raise error


if __name__ == "__main__":
    unittest.main()
