"""短編と、動画編集の「続き」「間を生成」が、要る物の全部を、始める前に 1 つの窓で 1 回だけ聞くこと。"""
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

from moviemaker import fine_model_store, first_setup, getting_started, minimax_h3, minimax_h3_model_store  # noqa: E402
from moviemaker import video_preflight, wan_i2v_model_store  # noqa: E402
from moviemaker import writer_model_store  # noqa: E402
from moviemaker.cutting import Clip, Movie  # noqa: E402
from moviemaker.story import ENGINES, Shot, visual_path  # noqa: E402
from moviemaker.story_view import StoryView  # noqa: E402
from moviemaker.studio import Studio  # noqa: E402
from moviemaker.video_model_store import format_size  # noqa: E402

GB = 10 ** 9
MOVIE = format_size(wan_i2v_model_store.TOTAL_BYTES).removeprefix("約 ")
FINE = format_size(fine_model_store.TOTAL_BYTES).removeprefix("約 ")
H3 = format_size(minimax_h3_model_store.TOTAL_BYTES).removeprefix("約 ")


def press(box, title):
    next(b for b in box.findChildren(QPushButton) if b.text() == title).click()
    APP.processEvents()


class Case(unittest.TestCase):
    """AI の準備、GPU、取得済みのモデルの有無を、動かす PC に任せずに決める。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # MiniMax H3 の動かない PC にする。動く PC では、初めの生成モデルが H3 に替わる（動かす PC の OS とメモリーに任せない）
        self.pin(patch.object(minimax_h3, "WINDOWS", False))
        self.settings = QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat)
        self.pin(patch.dict(os.environ))
        for name in ("MOVIEMAKER_AI_PYTHON", "MOVIEMAKER_WAN", "MOVIEMAKER_VACE", "MOVIEMAKER_WAN22", "MOVIEMAKER_TURBO",
                     "MOVIEMAKER_WRITER", "MOVIEMAKER_TRANSLATOR", "OPENAI_API_KEY", "HF_HOME", "HF_HUB_CACHE", "ATELIER_HOME"):
            os.environ.pop(name, None)
        os.environ["LLM_HOME"] = str(self.root / "models")
        self.state = self.pin(patch.object(getting_started, "ai_state", return_value=("gpu", "")))
        self.needs = self.pin(patch.object(getting_started, "needs_setup", return_value=False))
        self.no_gpu = self.pin(patch.object(video_preflight, "nvidia_absent", return_value=False))
        self.disk = self.pin(patch.object(getting_started.shutil, "disk_usage",
                                          return_value=SimpleNamespace(free=100 * GB)))
        # 生成モデルは、取得の窓を通った物だけがある。翻訳と脚本のモデルは、確かめる試験だけで無いことにする
        self.have, self.other = set(), set()
        self.pin(patch.object(first_setup, "model_ready", side_effect=lambda engine: engine in self.have | self.other or not engine))
        self.translator = self.pin(patch.object(first_setup, "translator_ready", return_value=True))
        self.writer = self.pin(patch.object(first_setup, "writer_ready", return_value=True))

    def told_by(self, box):
        self.assertIsInstance(box, first_setup.FirstSetup)
        return "\n".join(label.text() for label in box.findChildren(QLabel)).replace("\u200b", "")

    def agree(self, box):
        """窓の同意のボタンを 1 回押し、並んでいた物が全部入ったことにする。"""
        def install(dialog):
            self.have.add(dialog.plan.engine)
            self.needs.return_value = False
            self.translator.return_value = self.writer.return_value = True
            dialog.outcome = "ok"
            dialog.accept()
        title = "まとめて準備して作る" if box.plan.setup else "取得して作る"
        if "h3" == box.plan.engine:  # 利用条件のあるモデルは、確かめた印を付けるまで始められない
            self.assertFalse(next(b for b in box.findChildren(QPushButton) if b.text() == title).isEnabled())
            box.consent.setChecked(True)
        with patch.object(first_setup.FirstSetup, "_next", install):
            press(box, title)

    def pin(self, fixed):
        value = fixed.start()
        self.addCleanup(fixed.stop)
        return value


class StoryDownloadTest(Case):
    """短編で「Wan 2.2 A14B 動画」を選んだとき（B-199）。場面の最初の絵を描く「きれいな絵」は、取得してある。"""

    def setUp(self):
        super().setUp()
        self.other = {"turbo"}
        self.view = StoryView(None)
        self.addCleanup(self.view.deleteLater)
        self.view.path = self.root / "旅.story.json"
        self.view.brief.setPlainText("港を船が進む")
        self.view.set_rows([Shot("港を船が進む", seconds=4)], refresh=False)
        self.view.engine.setCurrentText(ENGINES["wan14i"])
        self.run_job = self.pin(patch.object(self.view, "run"))
        self.where = self.pin(patch.object(self.view, "choose_path", return_value=self.root / "新しい旅.story.json"))
        self.pin(patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes))

    def ask(self, start):
        self.view._setup_offer = None
        start()
        self.run_job.assert_not_called()
        self.where.assert_not_called()
        box = self.view._setup_offer
        return box, self.told_by(box)

    def starts(self):
        return (("全場面", self.view.start_render), ("この場面", lambda: self.view.start_render(True)),
                ("脚本から続けて", lambda: self.view.plan(True)))

    def test_size_and_free_space_are_told_and_the_work_goes_on(self):
        self.view.table.setCurrentCell(0, 1)
        for name, start in self.starts():
            with self.subTest(name):
                box, text = self.ask(start)
                self.assertIn(MOVIE, text)
                self.assertIn("100.0 GB", text)
                self.assertIn(str(self.root / "models"), text)
                self.agree(box)
                self.run_job.assert_called_once()
                self.have.clear()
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
        self.agree(box)
        self.run_job.assert_called_once()

    def test_agreement_before_the_script_is_not_asked_again(self):
        box, _ = self.ask(lambda: self.view.plan(True))
        self.agree(box)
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
                press(box, "あとで")
                self.run_job.assert_not_called()
                self.where.assert_not_called()
                self.assertEqual(self.view.snapshot(), before)
                self.assertIn("取得しなかった", self.view.status.text())
                self.assertIn(ENGINES["fine"], self.view.status.text())
                self.assertFalse(self.view.draw_button.isHidden())

    def test_not_enough_space_does_not_start(self):
        self.disk.return_value = SimpleNamespace(free=10 * GB)
        box, text = self.ask(self.view.start_render)
        self.assertIn(MOVIE, text)
        self.assertIn("10.0 GB", text)
        self.assertIn("足りません", text)
        press(box, first_setup.CHECK_SPACE)
        self.assertFalse(box.running())
        press(box, "あとで")
        self.run_job.assert_not_called()

    def test_setup_and_the_model_are_agreed_to_in_one_window(self):
        """準備のあとに、もう 1 度聞かない。大きさは、最初の窓の合計に全部入れる。"""
        self.needs.return_value = True
        self.state.return_value = ("", "")
        self.writer.return_value = self.translator.return_value = False
        for start, script in ((self.view.start_render, False), (lambda: self.view.plan(True), True)):
            with self.subTest(script=script):
                self.needs.return_value = True
                self.writer.return_value = self.translator.return_value = False
                self.have.clear()
                box, text = self.ask(start)
                names = [item.name for item in box.plan.items]
                self.assertEqual(len(names), 4 if script else 3)
                self.assertEqual("脚本・相談用のモデル（Qwen3 0.6B）" in names, script)
                self.assertIn(format_size(sum(item.size for item in box.plan.items)), text)
                self.state.return_value = ("gpu", "")
                self.agree(box)
                self.assertIs(self.view._setup_offer, box)
                self.assertNotIn("AI の準備がまだ", self.view.status.text())
                self.run_job.assert_called_once()
                self.run_job.reset_mock()
                self.where.reset_mock()
                self.state.return_value = ("", "")

    def test_script_alone_asks_for_the_writer_only(self):
        self.writer.return_value = False
        for start in (self.view.plan, self.view.revise):
            self.view.table.setCurrentCell(0, 1)
            box, text = self.ask(start)
            self.assertEqual([item.size for item in box.plan.items], [writer_model_store.TOTAL_BYTES])
            self.assertIn("1.5 GB", text)
            press(box, "あとで")

    def test_every_way_to_make_tells_its_own_model(self):
        """どの作り方でも、断りなしに数 GB の取得を始めない。"""
        self.other = set()
        with patch.object(minimax_h3, "blocked", return_value=""):
            for engine, reference, sizes in (("fine", "", (FINE,)), ("h3", "", (H3, FINE)), ("wan14i", "", (MOVIE, FINE)),
                                             ("h3", "資料.png", (H3,)), ("wan14i", "資料.png", (MOVIE,))):
                with self.subTest(engine, reference=reference):
                    self.view.reference = str(self.root / reference) if reference else ""
                    (self.root / "資料.png").write_bytes(b"png")
                    self.view.engine.setCurrentText(ENGINES[engine])
                    box, text = self.ask(self.view.start_render)
                    self.assertEqual(len(box.plan.items), len(sizes))
                    for size in sizes:
                        self.assertIn(size, text)
                    press(box, "あとで")
        with self.subTest("全身の待機"):
            box, text = self.ask(self.view.wan_idle)
            self.assertIn("Wan 2.2", text)
            press(box, "あとで")
            self.assertIn("「表情・待機」", self.view.status.text())

    def test_lost_picture_is_refused_before_asking(self):
        """選んだ資料絵が無くなっているときは、取得と脚本のあとではなく、先に断る。"""
        self.view.table.setCurrentCell(0, 1)
        self.view.set_reference(str(self.root / "消した絵.png"))
        self.view.engine.setCurrentText(ENGINES["wan14i"])
        for name, start in self.starts():
            with self.subTest(start=name):
                self.view._setup_offer = None
                self.view.status.setText("")
                start()
                self.assertIsNone(self.view._setup_offer)
                self.assertIn("「資料絵を選ぶ」", self.view.status.text())
                self.run_job.assert_not_called()
                self.where.assert_not_called()
        # 用意した映像だけの脚本は、資料絵が無くなっていても書き出せる
        (self.root / "素材.mp4").write_bytes(b"x")
        self.have = {"wan14i"}
        self.view.set_rows([Shot("港", seconds=4, source=str(self.root / "素材.mp4"))], refresh=False)
        self.view.start_render()
        self.run_job.assert_called_once()

    def test_idle_window_does_not_announce_a_fetch_that_is_done(self):
        from PySide6.QtGui import QPixmap
        picture = QPixmap(64, 64)
        picture.fill()
        picture.save(str(self.root / "絵.png"))
        self.have = {"wan14i"}
        self.view.reference = str(self.root / "絵.png")
        seen = []
        def look():
            dialog = QApplication.activeModalWidget()
            seen.append("".join(label.text() for label in dialog.findChildren(QLabel)))
            dialog.reject()
        QTimer.singleShot(0, look)
        self.view.wan_idle()
        self.assertIn("24 fps", seen[0])
        self.assertNotIn("取得", seen[0])

    def test_paid_service_does_not_need_the_local_model_until_it_is_chosen(self):
        os.environ["OPENAI_API_KEY"] = "test"
        self.view._setup_offer = None
        with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")):
            self.view.model_drawings()
        self.assertIsNone(self.view._setup_offer)
        self.assertIn("資料絵", self.view.status.text())

    def test_a_pc_that_turns_out_to_have_no_gpu_fetches_nothing(self):
        self.needs.return_value = True
        self.state.return_value = ("", "")
        self.writer.return_value = False
        box, _ = self.ask(lambda: self.view.plan(True))
        self.assertIn("NVIDIA の GPU が要ります", self.told_by(box))
        box.plan.settle("cpu")
        self.assertEqual([item.profile for item in box.plan.items], [None])
        self.state.return_value = ("cpu", "")
        self.agree(box)
        self.run_job.assert_not_called()
        self.assertIn("CPU 用", self.view.status.text())
        self.assertIn(ENGINES["fine"], self.view.status.text())
        self.assertFalse(self.view.draw_button.isHidden())

    def test_worker_reads_what_was_agreed_to(self):
        """同意して入れた物を、作業の処理に渡す。渡さないと、同じ物をもう 1 度取りに行く。"""
        from moviemaker import ai_movie, vace_model_store, wan21_model_store, wan22_model_store
        for module, engines, key in ((wan_i2v_model_store, ("wan14i",), "MOVIEMAKER_WAN14_PICTURE"),
                                     (wan21_model_store, ("wan",), "MOVIEMAKER_WAN"),
                                     (vace_model_store, ("vace", "vace_cpu"), "MOVIEMAKER_VACE"),
                                     (wan22_model_store, ("wan22",), "MOVIEMAKER_WAN22")):
            for engine in engines:
                with self.subTest(engine), patch.object(module, "require_complete"), \
                        patch.object(ai_movie.subprocess, "Popen", side_effect=RuntimeError("ここまで")) as start:
                    with self.assertRaises(RuntimeError):
                        ai_movie.run_process(["python"], self.root, lambda: None, lambda *_: None, {"engine": engine})
                    self.assertEqual(start.call_args.kwargs["env"][key], str(module.snapshot_root()))
                    self.assertNotIn(key, os.environ)  # 作成済みの場面の見分けを変えない
        with patch.object(writer_model_store, "fetched_root", return_value=self.root / "qwen"), \
                patch.object(ai_movie.subprocess, "Popen", side_effect=RuntimeError("ここまで")) as start:
            with self.assertRaises(RuntimeError):
                ai_movie.run_process(["python"], self.root, lambda: None, lambda *_: None, {"task": "scenario"})
            self.assertEqual(start.call_args.kwargs["env"]["MOVIEMAKER_WRITER"], str(self.root / "qwen"))

    def test_nothing_is_asked_when_no_download_follows(self):
        def goes_on(start):
            self.run_job.reset_mock()
            self.view._setup_offer = None
            start()
            self.assertIsNone(self.view._setup_offer)
            self.run_job.assert_called_once()
        self.view.reference = str(self.root / "資料.png")
        Path(self.view.reference).write_bytes(b"png")
        for engine in ("fine", "wan14i"):
            self.have = {engine}
            self.view.engine.setCurrentText(ENGINES[engine])
            goes_on(self.view.start_render)
        self.view.engine.setCurrentText(ENGINES["wan14i"])
        goes_on(self.view.plan)  # 脚本だけなら、動画モデルは要らない
        self.have = {"wan14i"}
        goes_on(self.view.start_render)
        self.have = set()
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
        self.have = {"h3", "wan14i"}
        self.pin(patch.object(minimax_h3, "blocked", side_effect=lambda: "NVIDIA の GPU が要ります。" if self.no_gpu() else ""))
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
            for engine in (0, 1):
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
                        self.assertTrue(offer.call_args.kwargs["gpu"])
                        self.assertEqual(offer.call_args.kwargs["plan"].engine, ("h3", "wan14i")[engine])
                        self.needs.return_value = False
                        offer.call_args.args[1]()
                        self.assertFalse(dialog.isVisible())
                    self.motion(act, bridge)
                    self.jobs.assert_called_once()
                    options = self.jobs.call_args.args[0].options
                    self.assertEqual(options[:5], (0, bridge, "ゆっくり振り向く", 2, ("h3", "wan14i")[engine]))

    def test_declining_returns_to_the_filled_window(self):
        self.needs.return_value = True
        before = self.studio.movie

        def act(dialog):
            self.generate(dialog)
            press(self.studio._setup_offer, "あとで")
            self.assertTrue(dialog.isVisible())
            self.assertEqual(dialog.findChildren(QPlainTextEdit)[0].toPlainText(), "ゆっくり振り向く")
            self.assertIn("AI の準備がまだのため", self.told(dialog))
            self.assertNotIn("ヘルプメニュー", self.told(dialog))  # 編集画面には無い
        self.motion(act)
        self.jobs.assert_not_called()
        self.where.assert_not_called()
        self.assertEqual(self.studio.movie, before)

    def test_no_gpu_is_told_with_every_model(self):
        for kind, needs in (("cpu", False), ("", True)):
            for engine in (0, 1):
                with self.subTest(kind, engine=engine), patch.object(getting_started, "offer_setup") as offer:
                    self.state.return_value = (kind, "")
                    self.needs.return_value = needs
                    self.no_gpu.return_value = True

                    def act(dialog):
                        self.generate(dialog, engine)
                        offer.assert_not_called()
                        self.assertTrue(dialog.isVisible())
                        self.assertIn("GPU", self.told(dialog))
                    self.motion(act)
                    self.jobs.assert_not_called()
                    self.where.assert_not_called()

    def test_setup_that_ended_for_the_cpu_does_not_start_the_gpu_model(self):
        self.needs.return_value = True

        def act(dialog):
            with patch.object(getting_started, "offer_setup") as offer:
                self.generate(dialog, 1)  # MiniMax H3 は別の道具で動くので、止まらない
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
        self.have = set()

        def act(dialog):
            self.generate(dialog)
            box = self.studio._setup_offer
            self.assertIs(box.parent(), dialog)
            self.assertIn(H3, self.told_by(box))
            self.agree(box)
            self.assertFalse(dialog.isVisible())
        self.motion(act)
        self.jobs.assert_called_once()

    def test_model_size_is_told_on_a_prepared_pc(self):
        for engine in (0, 1):
            with self.subTest(engine):
                self.have = set()
                self.jobs.reset_mock()

                def act(dialog):
                    self.generate(dialog, engine)
                    self.where.assert_not_called()
                    self.assertIn((H3, MOVIE)[engine], self.told_by(self.studio._setup_offer))
                    press(self.studio._setup_offer, "あとで")
                    self.assertTrue(dialog.isVisible())
                    self.assertIn("取得しなかった", self.told(dialog))
                    self.assertEqual(dialog.findChildren(QPlainTextEdit)[0].toPlainText(), "ゆっくり振り向く")
                self.motion(act)
                self.jobs.assert_not_called()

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


class ReadingTest(Case):
    """動画編集のチャットの、決まった言い方で読めない頼み。"""

    TEXT = "この動画をもっとエモくして"

    def setUp(self):
        super().setUp()
        self.writer.return_value = False
        self.studio = Studio(self.settings, None)
        self.addCleanup(self.studio.deleteLater)
        self.studio.commit(Movie((Clip(str(self.root / "前.mp4"), 0, 2000),)), 0)
        self.studio.open_chat()
        self.addCleanup(self.studio.chat_window.close)
        self.chat = self.studio.chat_panel
        self.asked = self.pin(patch.object(self.chat.session, "ask"))

    def send(self):
        self.chat._setup_offer = None
        self.chat.input.setPlainText(self.TEXT)
        self.chat.send()
        return self.chat._setup_offer

    def replies(self):
        return [e["content"] for e in self.chat.session.entries if e["role"] == "assistant"]

    def test_the_size_is_told_before_the_model_is_fetched(self):
        box = self.send()
        self.asked.assert_not_called()
        self.assertIn("1.5 GB", self.told_by(box))
        def install(dialog):
            self.writer.return_value = True
            dialog.outcome = "ok"
            dialog.accept()
        with patch.object(first_setup.FirstSetup, "_next", install):
            press(box, "取得して相談する")
        self.asked.assert_called_once()
        self.assertIs(self.asked.call_args.args[1], self.studio)  # 相談ではなく、この動画の編集として読ませる
        self.assertIn("まだ変更していません", self.replies()[-1])
        self.assertEqual(self.chat.session.entries[-2], dict(role="user", content=self.TEXT))

    def test_declining_tells_what_can_be_read(self):
        press(self.send(), "あとで")
        self.asked.assert_not_called()
        self.assertIn("読み取れませんでした", self.replies()[-1])
        self.assertIn("少し明るく", self.replies()[-1])
        self.assertIn("相談用のモデルを取得しなかった", self.replies()[-1])
        self.assertEqual(self.chat.input.toPlainText(), self.TEXT)

    def test_nothing_is_asked_when_the_model_is_here_or_the_text_is_read(self):
        self.writer.return_value = True
        self.assertIsNone(self.send())
        self.asked.assert_called_once()
        self.asked.reset_mock()
        self.writer.return_value = False
        self.TEXT = "少し明るく"
        self.assertIsNone(self.send())
        self.asked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
