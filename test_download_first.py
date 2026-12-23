"""短編の Wan 2.1 と、動画編集の「続き」「間を生成」が、始める前に準備と取得の量を伝えること。"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings, QTimer
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QLabel, QMessageBox, QPlainTextEdit, QPushButton

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import getting_started, gpu_setup, video_preflight  # noqa: E402
from moviemaker.cutting import Clip, Movie  # noqa: E402
from moviemaker.story import ENGINES, Shot, visual_path  # noqa: E402
from moviemaker.story_view import StoryView  # noqa: E402
from moviemaker.studio import Studio  # noqa: E402

GB = 10 ** 9


def press(box, title):
    next(b for b in box.findChildren(QPushButton) if b.text() == title).click()
    APP.processEvents()


class Case(unittest.TestCase):
    """AI の準備、GPU、取得済みのモデルの有無を、動かす PC に任せずに決める。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat)
        self.pin(patch.dict(os.environ))
        for name in ("MOVIEMAKER_AI_PYTHON", "MOVIEMAKER_WAN", "ATELIER_HOME"):
            os.environ.pop(name, None)
        os.environ["LLM_HOME"] = str(self.root / "models")
        self.state = self.pin(patch.object(getting_started, "ai_state", return_value=("gpu", "")))
        self.needs = self.pin(patch.object(getting_started, "needs_setup", return_value=False))
        self.no_gpu = self.pin(patch.object(video_preflight, "nvidia_absent", return_value=False))
        self.disk = self.pin(patch.object(getting_started.shutil, "disk_usage",
                                          return_value=SimpleNamespace(free=100 * GB)))

    def pin(self, fixed):
        value = fixed.start()
        self.addCleanup(fixed.stop)
        return value


class StoryDownloadTest(Case):
    """短編で「Wan 2.1 動画」を選んだとき（B-199）。"""

    def setUp(self):
        super().setUp()
        self.view = StoryView(None)
        self.addCleanup(self.view.deleteLater)
        self.view.path = self.root / "旅.story.json"
        self.view.brief.setPlainText("港を船が進む")
        self.view.set_rows([Shot("港を船が進む", seconds=4)], refresh=False)
        self.view.engine.setCurrentText(ENGINES["wan"])
        self.run_job = self.pin(patch.object(self.view, "run"))
        self.where = self.pin(patch.object(self.view, "choose_path", return_value=self.root / "新しい旅.story.json"))
        self.pin(patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes))

    def ask(self, start):
        self.view._setup_offer = None
        start()
        self.run_job.assert_not_called()
        self.where.assert_not_called()
        box = self.view._setup_offer
        self.assertIsInstance(box, QMessageBox)
        return box, box.text() + box.informativeText()

    def starts(self):
        return (("全場面", self.view.start_render), ("この場面", lambda: self.view.start_render(True)),
                ("脚本から続けて", lambda: self.view.plan(True)))

    def test_size_and_free_space_are_told_and_the_work_goes_on(self):
        self.view.table.setCurrentCell(0, 1)
        for name, start in self.starts():
            with self.subTest(name):
                box, text = self.ask(start)
                self.assertIn("28.9 GB", text)
                self.assertIn("100.0 GB", text)
                press(box, "取得して作成する")
                self.run_job.assert_called_once()
                self.run_job.reset_mock()
                self.where.reset_mock()

    def test_scenes_that_cannot_be_made_are_refused_before_asking(self):
        """空の指示と長すぎる場面は、取得や準備をさせる前に断る。"""
        for shots, words in (([Shot("港を船が進む", seconds=4), Shot("  ", seconds=4)], "場面 2"),
                             ([Shot("港を船が進む", seconds=4), Shot("船が港に着く", seconds=8)], "場面 2 が長すぎます")):
            for needs in (False, True):
                with self.subTest(words, needs=needs), patch.object(getting_started, "offer_setup") as offer:
                    self.needs.return_value = needs
                    self.view.set_rows(shots, refresh=False)
                    self.view.table.setCurrentCell(1, 1)
                    self.view._setup_offer = None
                    for single in (False, True):
                        self.view.status.setText("")
                        self.view.start_render(single)
                        self.assertIn(words, self.view.status.text())
                    self.assertIsNone(self.view._setup_offer)
                    offer.assert_not_called()
                    self.run_job.assert_not_called()
                    self.where.assert_not_called()

    def test_a_long_scene_does_not_stop_another_scene(self):
        self.view.set_rows([Shot("港を船が進む", seconds=4), Shot("船が港に着く", seconds=8)], refresh=False)
        self.view.table.setCurrentCell(0, 1)
        box, _ = self.ask(lambda: self.view.start_render(True))
        press(box, "取得して作成する")
        self.run_job.assert_called_once()

    def test_agreement_before_the_script_is_not_asked_again(self):
        box, _ = self.ask(lambda: self.view.plan(True))
        press(box, "取得して作成する")
        finish = self.run_job.call_args.args[1]
        self.run_job.reset_mock()
        self.view._setup_offer = None
        finish([Shot("船が港に着く", seconds=4)])
        self.assertIsNone(self.view._setup_offer)
        self.run_job.assert_called_once()

    def test_declining_keeps_the_story(self):
        self.view.table.setCurrentCell(0, 1)
        before = self.view.snapshot()
        for name, start in self.starts():
            with self.subTest(name):
                box, _ = self.ask(start)
                press(box, "やめる")
                self.run_job.assert_not_called()
                self.where.assert_not_called()
                self.assertEqual(self.view.snapshot(), before)
                self.assertIn("取得しなかった", self.view.status.text())
                self.assertIn(ENGINES["turbo"], self.view.status.text())

    def test_not_enough_space_does_not_start(self):
        self.disk.return_value = SimpleNamespace(free=10 * GB)
        self.view.start_render()
        self.run_job.assert_not_called()
        self.assertIn("28.9 GB", self.view.status.text())
        self.assertIn("10.0 GB", self.view.status.text())

    def test_setup_is_followed_by_the_size(self):
        self.needs.return_value = True
        with patch.object(getting_started, "offer_setup") as offer:
            self.view.start_render()
        self.needs.return_value = False
        box, _ = self.ask(offer.call_args.args[1])
        self.assertNotIn("AI の準備がまだ", self.view.status.text())
        press(box, "取得して作成する")
        self.run_job.assert_called_once()

    def test_nothing_is_asked_when_no_download_follows(self):
        def goes_on(start):
            self.run_job.reset_mock()
            self.view._setup_offer = None
            start()
            self.assertIsNone(self.view._setup_offer)
            self.run_job.assert_called_once()
        for engine in ("turbo", "vace"):
            self.view.engine.setCurrentText(ENGINES[engine])
            goes_on(self.view.start_render)
        self.view.engine.setCurrentText(ENGINES["wan"])
        goes_on(self.view.plan)  # 脚本だけなら、動画モデルは要らない
        with patch.object(getting_started, "wan_download", return_value=None):
            goes_on(self.view.start_render)
        # 映像のそろった脚本は、モデルを使わずに書き出せる
        story = self.view.snapshot()
        made = visual_path(story, story.shots[0], self.root)
        made.parent.mkdir(exist_ok=True)
        made.write_bytes(b"made")
        goes_on(self.view.start_render)


class MotionSetupTest(Case):
    """動画編集の「続きを生成」「次との間を生成」（B-200）。"""

    def setUp(self):
        super().setUp()
        self.studio = Studio(self.settings, None)
        self.addCleanup(self.studio.deleteLater)
        clips = tuple(Clip(str(self.root / name), 0, 2000) for name in ("前.mp4", "次.mp4"))
        self.studio.commit(Movie(clips), 0)
        self.jobs = self.pin(patch.object(self.studio, "start_job"))
        self.where = self.pin(patch.object(QFileDialog, "getSaveFileName",
                                           return_value=(str(self.root / "できた.mp4"), "")))

    def motion(self, act, bridge=False):
        """窓を実際に開き、act(窓) で操作する。閉じずに残った窓は、取り消して閉じる。"""
        failed = []

        def look():
            dialog = QApplication.activeModalWidget()
            try:
                act(dialog)
            except BaseException as exc:
                failed.append(exc)
            finally:
                for box in dialog.findChildren(QDialog):
                    box.close()
                if dialog.isVisible():
                    dialog.reject()
        QTimer.singleShot(0, look)
        self.studio.motion(bridge, prompt="ゆっくり振り向く", seconds=2)
        if failed:
            raise failed[0]

    def generate(self, dialog, engine=0):
        dialog.findChildren(QComboBox)[0].setCurrentIndex(engine)
        press(dialog, "保存先を選んで生成")

    def told(self, dialog):
        return "".join(label.text() for label in dialog.findChildren(QLabel) if not isinstance(label.parent(), QMessageBox))

    def test_setup_is_asked_first_and_the_work_goes_on(self):
        self.needs.return_value = True
        for bridge in (False, True):
            for engine, gpu in ((0, True), (1, False)):
                with self.subTest(bridge=bridge, engine=engine), \
                        patch.object(getting_started, "offer_setup") as offer:
                    self.needs.return_value = True
                    self.jobs.reset_mock()
                    self.where.reset_mock()

                    def act(dialog):
                        self.generate(dialog, engine)
                        offer.assert_called_once()
                        self.where.assert_not_called()
                        self.assertIs(offer.call_args.args[0], dialog)
                        self.assertEqual(offer.call_args.kwargs, {"gpu": gpu})
                        self.needs.return_value = False
                        offer.call_args.args[1]()
                        self.assertFalse(dialog.isVisible())
                    self.motion(act, bridge)
                    self.jobs.assert_called_once()
                    options = self.jobs.call_args.args[0].options
                    self.assertEqual(options[:5], (0, bridge, "ゆっくり振り向く", 2, ("vace", "vace_cpu")[engine]))

    def test_declining_returns_to_the_filled_window(self):
        self.needs.return_value = True
        before = self.studio.movie

        def act(dialog):
            self.generate(dialog)
            press(dialog.findChildren(QMessageBox)[0], "あとで")
            self.assertTrue(dialog.isVisible())
            self.assertEqual(dialog.findChildren(QPlainTextEdit)[0].toPlainText(), "ゆっくり振り向く")
            self.assertIn("AI の準備がまだのため", self.told(dialog))
            self.assertNotIn("ヘルプメニュー", self.told(dialog))  # 編集画面には無い
        self.motion(act)
        self.jobs.assert_not_called()
        self.where.assert_not_called()
        self.assertEqual(self.studio.movie, before)

    def test_no_gpu_is_told_and_the_cpu_model_can_be_chosen(self):
        for kind, needs in (("cpu", False), ("", True)):
            with self.subTest(kind), patch.object(getting_started, "offer_setup") as offer:
                self.state.return_value = (kind, "")
                self.needs.return_value = needs
                self.no_gpu.return_value = True
                self.jobs.reset_mock()
                self.where.reset_mock()

                def act(dialog):
                    self.generate(dialog)
                    offer.assert_not_called()
                    self.where.assert_not_called()
                    self.assertTrue(dialog.isVisible())
                    self.assertIn("NVIDIA の GPU", self.told(dialog))
                    self.assertIn("Wan VACE / CPU 試作", self.told(dialog))
                    self.generate(dialog, 1)
                    self.assertNotIn("NVIDIA の GPU", self.told(dialog))
                    if needs:
                        self.needs.return_value = False
                        offer.call_args.args[1]()
                self.motion(act)
                self.jobs.assert_called_once()

    def test_setup_that_ended_for_the_cpu_does_not_start_the_gpu_model(self):
        self.needs.return_value = True

        def act(dialog):
            with patch.object(getting_started, "offer_setup") as offer:
                self.generate(dialog)
            self.needs.return_value = False
            self.state.return_value = ("cpu", "")
            offer.call_args.args[1]()
            self.assertTrue(dialog.isVisible())
            self.assertIn("CPU 用", self.told(dialog))
        self.motion(act)
        self.jobs.assert_not_called()

    def test_real_windows_go_on_after_the_setup(self):
        """準備の画面を閉じると、入力した内容のまま保存先へ進む。"""
        self.needs.return_value = True
        self.pin(patch.object(gpu_setup.GpuSetupDialog, "_autostart"))

        def act(dialog):
            self.generate(dialog)
            box = dialog.findChildren(QMessageBox)[0]
            press(box, "準備を始める")
            box.setup_dialog.result = "ok"
            self.needs.return_value = False
            box.setup_dialog.close()
            APP.processEvents()
            self.assertFalse(dialog.isVisible())
        self.motion(act)
        self.jobs.assert_called_once()

    def moving(self, same):
        """前後の動画の端のコマを決める。same は、同じ動きが重なるか。"""
        import moviemaker.cutting as cutting
        frames = [bytes([i * 4]) * 1536 for i in range(20)]
        shown = iter((frames, frames if same else [bytes([255 - i * 4]) * 1536 for i in range(20)]) * 5)

        def write(args, cancelled):
            Path(args[-1]).write_bytes(b"".join(next(shown)))
        return patch.object(cutting, "run_ffmpeg", side_effect=write)

    def test_the_same_motion_is_joined_without_ai_or_gpu(self):
        for kind, needs, no_gpu in (("", True, True), ("cpu", False, True), ("", True, False)):
            with self.subTest(kind, needs=needs, no_gpu=no_gpu), self.moving(True), \
                    patch.object(getting_started, "offer_setup") as offer:
                self.state.return_value = (kind, "")
                self.needs.return_value, self.no_gpu.return_value = needs, no_gpu
                before = self.studio.movie

                def act(dialog):
                    self.generate(dialog)
                    self.assertFalse(dialog.isVisible())
                self.motion(act, True)
                offer.assert_not_called()
                self.where.assert_not_called()  # 新しい動画は作らない
                self.jobs.assert_not_called()
                self.assertEqual([clip.join for clip in self.studio.movie.clips], ["カット", "動作を合わせる"])
                self.assertIn("重複動作を検出", self.studio.status.text())
                self.studio.commit(before, 0)

    def test_setup_is_told_only_after_no_same_motion_is_found(self):
        self.needs.return_value = True
        with self.moving(False) as ffmpeg, patch.object(getting_started, "offer_setup") as offer:
            def act(dialog):
                self.generate(dialog)
                self.assertTrue(dialog.isVisible())
                self.assertEqual(dialog.findChildren(QPlainTextEdit)[0].toPlainText(), "ゆっくり振り向く")
                self.assertTrue(dialog.findChildren(QPlainTextEdit)[0].isEnabled())
                offer.assert_called_once()
                offer.call_args.args[2](getting_started.SETUP_LATER)
                self.assertIn("AI の準備がまだのため", self.told(dialog))
                self.generate(dialog)
                self.assertEqual(offer.call_count, 2)
                self.assertEqual(ffmpeg.call_count, 2)  # 確かめるのは、前後の 1 回ずつだけ
                self.needs.return_value = False
                offer.call_args.args[1]()
                self.assertFalse(dialog.isVisible())
            self.motion(act, True)
        self.jobs.assert_called_once()

    def test_same_motion_is_not_checked_when_the_box_is_off(self):
        self.needs.return_value = True
        with self.moving(True) as ffmpeg, patch.object(getting_started, "offer_setup") as offer:
            def act(dialog):
                dialog.findChildren(QCheckBox)[0].setChecked(False)
                self.generate(dialog)
                offer.assert_called_once()
            self.motion(act, True)
        ffmpeg.assert_not_called()

    def test_closing_the_window_stops_the_check(self):
        self.needs.return_value = True
        import moviemaker.cutting as cutting
        stopped = []

        def wait(args, cancelled):
            limit = time.monotonic() + 10
            while not cancelled() and time.monotonic() < limit:
                time.sleep(.01)
            stopped.append(cancelled())
            raise InterruptedError("中止しました。")
        before = self.studio.movie
        with patch.object(cutting, "run_ffmpeg", side_effect=wait), \
                patch.object(getting_started, "offer_setup") as offer:
            def act(dialog):
                QTimer.singleShot(50, dialog.reject)
                self.generate(dialog)
            self.motion(act, True)
        self.assertEqual(stopped, [True])
        offer.assert_not_called()
        self.jobs.assert_not_called()
        self.assertEqual(self.studio.movie, before)

    def test_ready_pc_goes_on_as_before(self):
        self.motion(self.generate)
        self.jobs.assert_called_once()


if __name__ == "__main__":
    unittest.main()
