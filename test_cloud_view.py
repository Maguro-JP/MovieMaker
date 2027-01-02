"""MiniMax H3 オンライン版の画面: 料金を見て押すまで、何も頼まない。AI の準備もモデルも無い PC で始められる。"""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication, QComboBox, QFileDialog, QLabel, QMessageBox, QPushButton

from moviemaker import cloud_view, desktop, first_setup, getting_started, kept_key, long_movie, minimax_cloud as cloud, minimax_h3, pc_memory
from moviemaker.cutting import Clip, Movie
from moviemaker.instruction import Request
from moviemaker.story import ENGINES, Shot, visual_path
from moviemaker.story_view import StoryView
from moviemaker.studio import Studio

KEY = "dummy-key-for-test"


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        env = {name: value for name, value in os.environ.items() if name != cloud.KEY}
        self.hold(patch.dict(os.environ, {**env, "LOCALAPPDATA": folder.name}, clear=True))
        self.hold(patch.dict(pc_memory._kept, clear=True))
        self.hold(patch.dict(kept_key._open, clear=True))

    def hold(self, held):
        made = held.start()
        self.addCleanup(held.stop)
        return made

    def online(self, name="きれい"):
        kept_key._open[cloud.KEY] = KEY
        cloud.choose(name)

    def press(self, words):
        """料金の窓で、words の入ったボタンを押す。出た文を self.asked に残す。"""
        self.asked = []

        def show(box):
            self.asked.append(box.text() + box.informativeText())
            self.default = box.defaultButton().text()
            next(button for button in box.buttons() if words in button.text()).click()
            return 0
        return self.hold(patch.object(QMessageBox, "exec", show))


class DialogTest(Base):
    def dialog(self):
        dialog = cloud_view.CloudDialog()
        self.addCleanup(dialog.deleteLater)
        return dialog

    def test_nothing_is_kept_until_the_key_and_the_consent_are_given(self):
        dialog = self.dialog()
        self.assertFalse(dialog.use_button.isEnabled())
        dialog.key.setText(KEY)
        self.assertFalse(dialog.use_button.isEnabled())
        dialog.consent.setChecked(True)
        self.assertTrue(dialog.use_button.isEnabled())
        dialog.reject()
        self.assertEqual((kept_key.read(cloud.KEY), cloud.quality()), ("", ""))

    def test_the_chosen_quality_is_used_and_the_key_is_not_shown(self):
        dialog = self.dialog()
        dialog.key.setText(KEY)
        dialog.consent.setChecked(True)
        dialog.choices.buttons()[1].click()
        dialog.use_button.click()
        self.assertEqual((kept_key.read(cloud.KEY), cloud.quality()), (KEY, "ふつう"))
        self.assertNotIn(KEY, dialog.told)
        again = self.dialog()
        self.assertEqual(again.key.echoMode(), again.key.EchoMode.Password)
        self.assertEqual(again.choices.checkedButton().property("quality"), "ふつう")

    def test_no_words_are_cut_off(self):
        dialog = self.dialog()
        dialog.show()
        self.app.processEvents()
        for label in dialog.findChildren(QLabel):
            if label.isVisible() and label.wordWrap():
                self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()), label.text())

    def test_a_key_that_cannot_be_sent_is_told_in_place(self):
        dialog = self.dialog()
        dialog.key.setText("鍵です")
        dialog.consent.setChecked(True)
        dialog.use_button.click()
        self.assertIn("使えない文字", dialog.note.text())
        self.assertFalse(dialog.note.isHidden())
        self.assertEqual(cloud.quality(), "")

    def test_it_can_be_stopped_and_the_key_leaves(self):
        self.online()
        dialog = self.dialog()
        self.assertFalse(dialog.stop_button.isHidden())
        dialog.stop_button.click()
        self.assertEqual((kept_key.read(cloud.KEY), cloud.quality()), ("", ""))


class PriceTest(Base):
    def test_the_price_is_told_and_stopping_is_the_default(self):
        self.online()
        self.press("やめる")
        self.assertEqual(cloud_view.budget_for(None, "h3", [5, 5]), (False, None))
        self.assertIn("$0.80", self.asked[0])
        self.assertIn("10 秒分", self.asked[0])
        self.assertEqual(self.default, "やめる")

    def test_short_scenes_are_told_at_what_they_cost(self):
        self.online("ふつう")
        self.press("で作る")
        agreed, budget = cloud_view.budget_for(None, "h3", [2])
        self.assertTrue(agreed)
        self.assertEqual(budget.left, 160)
        self.assertIn("$0.16", self.asked[0])
        self.assertIn("4 秒分から", self.asked[0])

    def test_work_without_a_price_is_not_asked(self):
        self.press("やめる")
        self.assertEqual(cloud_view.budget_for(None, "h3", [5]), (True, None))  # オンライン版を使わない設定
        self.online()
        for engine, lengths in (("turbo", [5]), ("wan14", [5]), ("h3", [])):
            self.assertEqual(cloud_view.budget_for(None, engine, lengths), (True, None))
        self.assertEqual(self.asked, [])


class AnyPcTest(Base):
    def test_a_pc_without_a_gpu_is_told_about_it_and_can_use_it(self):
        with patch.object(minimax_h3, "unusable_here", return_value="GPU がありません。"):
            self.assertIn(cloud_view.MENU, minimax_h3.blocked())
            self.online()
            self.assertEqual(getting_started.engine_blocked("h3"), "")
            self.assertTrue(getting_started.h3_first())
            self.assertEqual(getting_started.first_engine(), "h3")
            self.assertEqual(getting_started.recommended_model(), "wan22-a14b")  # 取得を勧める物は、この PC で動く物のまま

    def test_nothing_is_installed_for_it(self):
        self.online()
        with patch.object(getting_started, "needs_setup", return_value=True), patch.object(getting_started, "ai_state", return_value=("", "")):
            for engine in ("h3", None):
                plan = first_setup.Plan(engine, japanese=True)
                self.assertEqual((plan.engine, plan.setup, plan.items), ("h3", False, []))

    def test_only_the_scenes_that_are_made_are_charged(self):
        req = Request("海。山。空", None, 15, 24, "a.mp4", engine="h3", parts=(("海", 5), ("山", 4), ("空", 5)))
        self.assertEqual(long_movie.made_lengths(req), [5, 4, 5])
        from dataclasses import replace
        self.assertEqual(long_movie.made_lengths(replace(req, redo=2, made_from="a.mp4")), [4, 5])  # 続きの場面も作り直す


class EditorTest(Base):
    def setUp(self):
        super().setUp()
        self.job = self.hold(patch.object(desktop, "InstructionJob"))
        for name, value in (("needs_setup", True), ("ai_state", ("", "")), ("video_model_blocked", "GPU がありません。")):
            self.hold(patch.object(getting_started, name, return_value=value))
        self.hold(patch.object(minimax_h3, "unusable_here", return_value="GPU がありません。"))
        self.online()
        settings = QSettings(str(self.folder / "a.ini"), QSettings.Format.IniFormat)
        self.editor = desktop.Editor(settings)
        self.addCleanup(self.editor.deleteLater)
        self.offer = self.hold(patch.object(getting_started, "offer_setup"))

    def start(self):
        self.editor.start_instruction(Request("夕暮れの海", None, 5, 24, str(self.folder / "a.mp4"), size=(864, 480), engine="h3"))

    def test_a_pc_with_nothing_starts_after_the_price(self):
        self.press("で作る")
        self.start()
        self.offer.assert_not_called()
        request = self.job.call_args.args[0]
        self.assertEqual((request.engine, min(request.size)), ("h3", 768))
        self.assertEqual(self.job.return_value.budget.left, 400)
        self.job.return_value.start.assert_called_once()

    def test_nothing_starts_when_the_price_is_refused(self):
        self.press("やめる")
        self.start()
        self.job.assert_not_called()

    def test_the_menu_opens_the_setting(self):
        self.assertEqual(self.editor.cloud_action.text(), cloud_view.MENU)
        with patch.object(cloud_view, "CloudDialog") as dialog:
            dialog.return_value.exec.return_value = 0
            self.editor.cloud_action.trigger()
        dialog.assert_called_once_with(self.editor)


class StoryTest(Base):
    """短編と動画編集も、料金を見て押すまで始めない。払うのは、新しく作る場面だけ。"""

    def setUp(self):
        super().setUp()
        for name, value in (("needs_setup", False), ("ai_state", ("cpu", "")), ("video_model_blocked", "GPU がありません。")):
            self.hold(patch.object(getting_started, name, return_value=value))
        self.hold(patch.object(minimax_h3, "unusable_here", return_value="GPU がありません。"))
        self.hold(patch.object(first_setup.Plan, "_models", return_value=[]))
        self.online()

    def story(self):
        view = StoryView(None)
        self.addCleanup(view.deleteLater)
        view.path = self.folder / "旅.story.json"
        view.brief.setPlainText("港を船が進む")
        view.set_rows([Shot("港を船が進む", seconds=4), Shot("船が港に着く", seconds=5)], refresh=False)
        view.engine.setCurrentText(ENGINES["h3"])
        self.run_job = self.hold(patch.object(view, "run"))
        return view

    def test_all_the_scenes_are_charged_and_refusing_starts_nothing(self):
        view = self.story()
        self.press("やめる")
        view.start_render()
        self.run_job.assert_not_called()
        self.assertEqual(view.status.text(), cloud_view.LEFT)
        self.assertIn("$0.72", self.asked[0])

    def test_made_scenes_are_not_charged_again(self):
        view = self.story()
        story = view.snapshot()
        made = visual_path(story, story.shots[0], self.folder)
        made.parent.mkdir(exist_ok=True)
        made.write_bytes(b"made")
        self.press("で作る")
        with patch("moviemaker.story_view.produce", side_effect=lambda *_a: cloud._budget.get().left) as produce:
            view.start_render()
            left = self.run_job.call_args.args[0](MagicMock())
        produce.assert_called_once()
        self.assertEqual(left, 400)
        self.assertIsNone(cloud._budget.get())  # 作り終えたあとに、払う約束を残さない
        self.assertIn("$0.40", self.asked[0])

    def test_a_movie_between_two_clips_is_asked_too(self):
        studio = Studio(QSettings(str(self.folder / "b.ini"), QSettings.Format.IniFormat), None)
        self.addCleanup(studio.deleteLater)
        studio.commit(Movie((Clip("前.mp4", 0, 2000),)), 0)
        start = self.hold(patch.object(studio, "start_job"))
        self.hold(patch.object(QFileDialog, "getSaveFileName", return_value=(str(self.folder / "続き.mp4"), "")))
        for words, called in (("やめる", 0), ("で作る", 1)):
            with self.subTest(words):
                self.press(words)

                def look():
                    dialog = QApplication.activeModalWidget()
                    dialog.findChildren(QComboBox)[0].setCurrentIndex(0)
                    next(b for b in dialog.findChildren(QPushButton) if b.text() == "保存先を選んで生成").click()
                    if dialog.isVisible():
                        dialog.reject()
                QTimer.singleShot(0, look)
                studio.motion(False, prompt="振り向く", seconds=2)
                self.assertEqual(start.call_count, called)
        self.assertEqual(start.call_args.args[0].budget.left, 320)  # 2 秒でも、4 秒分からの料金


if __name__ == "__main__":
    unittest.main()
