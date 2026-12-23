"""最初の画面: 説明を読まない人が、文を入れてボタンを 1 つ押すだけで、動画を作り始められること。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QPushButton

from moviemaker import desktop, getting_started, video_preflight  # noqa: E402
from moviemaker.desktop import Editor, create_application  # noqa: E402
from moviemaker.project import Project  # noqa: E402

TEXT = "夕暮れの海岸に白い波が打ち寄せる 4秒"


class Case(unittest.TestCase):
    """AI の準備、GPU、モデルの有無、利用者の設定を、動かす PC に任せずに決める。"""

    def setUp(self):
        self.app = create_application()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ))
        for name in ("MOVIEMAKER_VIDEO_MODE", "MOVIEMAKER_AI_PYTHON", "MOVIEMAKER_WAN", "ATELIER_HOME"):
            os.environ.pop(name, None)
        self.gpu = self.enterContext(patch.object(getting_started, "gpu_ready", return_value=(False, "")))
        self.enterContext(patch.object(getting_started, "ai_state", return_value=("cpu", "")))
        self.needs = self.enterContext(patch.object(getting_started, "needs_setup", return_value=False))
        self.enterContext(patch.object(getting_started, "wan_download", return_value=None))
        self.enterContext(patch.object(video_preflight, "nvidia_absent", return_value=False))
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
                        self.assertEqual(len(shown), 12)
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
                    self.assertEqual(start.call_args.args[0].engine, "wan" if ready else "turbo")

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
        editor.start_input.setPlainText("猫が歩く 60秒")
        editor.start_chat.click()
        self.settle()
        self.job.assert_not_called()
        self.assertEqual(editor.start_input.toPlainText(), "猫が歩く 60秒")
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


class PanelTest(Case):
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


if __name__ == "__main__":
    unittest.main()
