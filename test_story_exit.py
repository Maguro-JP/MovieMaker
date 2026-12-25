"""短編の画面でも、GPU 用の準備、生成モデルの取得、GPU の都合で止まらずに、AI 作画で続けられること。

GPU、空き、取得済みのモデルは、動かす PC に頼らず、ここで決める。映像の作成は差し替える。
"""
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import test_setup_exit
from test_setup_exit import APP, DRAW

from moviemaker import first_setup, getting_started, story_view
from moviemaker.story import ENGINES, Shot, Story, visual_path

BROKEN = "GPU のメモリが足りません。"
SHOTS = (Shot("黒猫が路地を歩く", "夕暮れ。"), Shot("カモメを見る"), Shot("灯台を見上げる"))


class Case(test_setup_exit.Case):
    def setUp(self):
        super().setUp()
        self.ready["writer_ready"] = self.pin(mock.patch.object(first_setup, "writer_ready", return_value=True))
        self.pin(mock.patch.object(story_view, "call_attention"))
        self.produce = self.pin(mock.patch.object(story_view, "produce", side_effect=self.make))
        self.pin(mock.patch.object(story_view.ProductionJob, "board"))
        self.error = ""  # GPU の要る生成モデルで、2 つ目の場面が失敗する理由
        self.runs = []

    def make(self, story, folder, check, progress, row, board):
        """映像のファイルを置くだけの作成。"""
        self.runs.append(story)
        for i, shot in enumerate(story.shots):
            if row not in (None, i):
                continue
            progress(f"場面 {i+1} / {len(story.shots)}")
            if shot.source:
                continue
            if self.error and story.engine in ("wan", "vace") and (i == 1 or row is not None):
                raise RuntimeError(self.error)
            path = visual_path(story, shot, folder)
            path.parent.mkdir(exist_ok=True)
            if not path.exists():
                path.write_bytes(story.engine.encode())
            if row is not None:
                return path
        movie = folder / "作品-01.mp4"
        movie.write_bytes(b"movie")
        return movie

    def view(self, engine="", shots=SHOTS, picture=False):
        folder = Path(tempfile.mkdtemp(dir=self.root))
        view = story_view.StoryView(self.editor())
        self.addCleanup(lambda: (setattr(view, "saved", view.snapshot()), view.reject(), view.deleteLater()))
        view.path = folder / "旅.story.json"
        view.brief.setPlainText("夕暮れの港町を黒猫が歩くアニメ")
        if picture:
            view.reference = str(folder / "資料.png")
            Path(view.reference).write_bytes(b"png")
        if engine:
            view.engine.setCurrentText(ENGINES[engine])
        view.set_rows(shots, refresh=False)
        view.show()
        APP.processEvents()
        return view

    def wait(self, view):
        limit = time.monotonic() + 30
        while view.job and time.monotonic() < limit:
            APP.processEvents()
            time.sleep(.005)
        self.assertIsNone(view.job)

    def offered(self, view, shown=True):
        self.assertEqual(DRAW in self.shown(view), shown, view.status.text())
        if shown:
            self.assertIn(DRAW, view.status.text())
            self.assertIn(ENGINES["standard"], view.status.text())  # 何で作るかを、押す前に見せる

    def drawn(self, view):
        self.wait(view)
        self.assertEqual(view.engine.currentText(), ENGINES["standard"])
        self.assertTrue(view.output, view.status.text())


class BeforeTest(Case):
    """作り始める前に止まる所。"""

    def test_the_window_has_the_exit_and_one_press_makes_the_movie(self):
        for gpu_done in (False, True):  # GPU 用の準備から残っている PC と、モデルの取得だけが残っている PC
            with self.subTest(gpu_done=gpu_done):
                self.runs.clear()
                if gpu_done:
                    self.environment("gpu-1.4", ready=True)
                self.ready["model_ready"].side_effect = lambda name: name in ("turbo", "standard")
                view = self.view("wan")
                view.export_button.click()
                window = self.window(view)
                self.assertIn(ENGINES["standard"], window.exit.label.text())
                self.assertEqual(self.runs, [])
                self.press(window, DRAW)
                self.drawn(view)

    def test_someone_who_closed_the_window_can_still_draw(self):
        self.ready["model_ready"].side_effect = lambda name: name in ("turbo", "standard")
        view = self.view("wan")
        view.export_button.click()
        self.window(view).reject()
        self.offered(view)
        self.press(view, DRAW)
        self.drawn(view)
        self.offered(view, False)

    def test_a_pc_that_cannot_use_the_gpu(self):
        self.absent.return_value = True
        view = self.view("wan")
        view.export_button.click()
        self.assertIn("NVIDIA の GPU", view.status.text())
        self.offered(view)
        self.assertEqual([b.text() for b in (view.export_button, view.draw_button) if b.objectName() == "export"], [DRAW])
        self.press(view, DRAW)
        self.drawn(view)

    def test_the_picture_is_not_dropped_silently(self):
        self.absent.return_value = True
        view = self.view("vace", picture=True)
        view.export_button.click()
        self.assertIn("資料絵は使わず", view.status.text())
        self.press(view, DRAW)
        self.drawn(view)
        self.assertTrue(view.reference)  # 選んだ絵は残し、あとで Wan VACE に戻せる

    def test_making_everything_from_the_request_continues(self):
        self.absent.return_value = True
        view = self.view("wan", ())
        with mock.patch.object(story_view, "write_plan", return_value=SHOTS) as plan, \
                mock.patch.object(view, "choose_path", return_value=view.path):
            view.plan(True)
            self.offered(view)
            plan.assert_not_called()
            self.press(view, DRAW)
            self.wait(view)
        self.assertEqual(plan.call_args.kwargs["engine"], "standard")
        self.drawn(view)

    def test_one_scene_from_a_picture_continues(self):
        self.absent.return_value = True
        view = self.view("vace", (), picture=True)
        with mock.patch.object(view, "choose_path", return_value=view.path):
            view.single_take()
            self.assertIn(ENGINES["vace_cpu"], view.status.text())  # 資料絵を動かす道も残す
            self.offered(view)
            self.press(view, DRAW)
        self.drawn(view)

    def test_a_length_for_a_model_that_is_not_ready_does_not_stop_the_work(self):
        self.absent.return_value = True
        long = (Shot("海辺を歩く", seconds=8),)
        view = self.view("wan", long)
        view.export_button.click()
        self.assertIn("5 秒まで", view.status.text())
        self.offered(view)
        self.press(view, DRAW)
        self.drawn(view)
        self.assertEqual(self.runs[-1].shots[0].seconds, 8)
        # いま使える生成モデルなら、今までどおり、直し方だけを伝える
        self.absent.return_value = False
        self.environment("gpu-1.4", ready=True)
        view = self.view("wan", long)
        view.export_button.click()
        self.offered(view, False)

    def test_the_exit_leaves_with_its_text(self):
        self.absent.return_value = True
        view = self.view("wan")
        view.export_button.click()
        self.offered(view)
        view.engine.setCurrentText(ENGINES["turbo"])
        self.offered(view, False)
        self.assertNotIn(DRAW, view.status.text())
        view.engine.setCurrentText(ENGINES["wan"])
        view.export_button.click()
        view.status.setText("別の知らせ")
        self.offered(view, False)

    def test_the_exit_is_only_shown_where_it_can_draw(self):
        self.absent.return_value = True
        view = self.view("wan")
        with mock.patch.object(getting_started, "can_draw", return_value=False):
            view.export_button.click()
        self.offered(view, False)
        self.assertIn(ENGINES["turbo"], view.status.text())


class FailedTest(Case):
    """作り始めたあとに、GPU の理由で場面の作成が失敗した所。"""

    def setUp(self):
        super().setUp()
        self.environment("gpu-1.4", ready=True)
        self.error = BROKEN

    def test_made_scenes_are_kept(self):
        view = self.view("wan")
        view.export_button.click()
        self.wait(view)
        self.assertIn("場面 2 / 3 で止まりました。" + BROKEN, view.status.text())
        self.offered(view)
        self.assertIn("できている 1 場面の映像は、そのまま使います。", view.status.text())
        made = view.location(0)
        self.press(view, DRAW)
        self.drawn(view)
        self.assertEqual(view.location(0), made)
        self.assertEqual(made.read_bytes(), b"wan")
        self.assertEqual([view.location(i).read_bytes() for i in (1, 2)], [b"standard"] * 2)
        saved = Story.load(view.path)  # 別のフォルダーへ移しても見つかるように、脚本からの場所で書く
        self.assertEqual([shot.source for shot in saved.shots], [f"素材/{made.name}", "", ""])

    def test_the_scene_that_was_being_remade_is_drawn_and_can_be_undone(self):
        self.error = ""
        view = self.view("wan")
        view.export_button.click()
        self.wait(view)
        before = [view.location(i) for i in range(3)]
        self.error = BROKEN
        view.table.setCurrentCell(1, 1)
        view.make_scene.click()
        self.wait(view)
        self.offered(view)
        view.table.setCurrentCell(2, 1)  # 押す前に別の場面を選んでも、作り直すのは頼んだ場面
        self.press(view, DRAW)
        self.wait(view)
        self.assertEqual(view.location(1).read_bytes(), b"standard")
        self.assertEqual([view.location(i) for i in (0, 2)], [before[0], before[2]])
        view.undo_button.click()
        self.wait(view)
        self.assertEqual(view.location(1), before[1])
        view.undo_button.click()
        self.wait(view)
        self.assertEqual(view.location(1).read_bytes(), b"standard")

    def test_the_earlier_video_is_not_lost_when_the_drawing_also_stops(self):
        self.error = ""
        view = self.view("wan", SHOTS[:1])
        view.make_scene.click()
        self.wait(view)
        before = view.location(0)
        self.error = BROKEN
        view.make_scene.click()
        self.wait(view)
        self.offered(view)
        self.produce.side_effect = RuntimeError("空き容量が足りません。")
        self.press(view, DRAW)
        self.wait(view)
        self.offered(view, False)
        view.undo_button.click()
        self.wait(view)
        self.assertEqual(view.location(0), before)

    def test_a_deleted_scene_comes_back_with_its_video(self):
        self.error = ""
        view = self.view("wan")
        view.export_button.click()
        self.wait(view)
        before = view.location(0)
        view.table.setCurrentCell(0, 1)
        view.delete()
        self.wait(view)
        view.use_drawing()
        view.undo_button.click()
        self.wait(view)
        self.assertEqual(view.location(0), before)

    def test_other_reasons_do_not_offer_the_drawing(self):
        for engine, error in (("wan", "空き容量が足りません。"), ("turbo", BROKEN)):
            with self.subTest(engine):
                self.produce.side_effect = lambda story, folder, check, progress, row, board: (progress("場面 1 / 3"), self.fail_with(error))
                view = self.view(engine)
                view.export_button.click()
                self.wait(view)
                self.assertIn(error, view.status.text())
                self.offered(view, False)

    def test_a_failure_outside_the_scenes_is_not_blamed_on_the_model(self):
        """音声や、まとめる処理の失敗は、映像の作り方を替えても直らない。"""
        self.produce.side_effect = RuntimeError(BROKEN)
        view = self.view("wan")
        view.export_button.click()
        self.wait(view)
        self.offered(view, False)

    def test_a_stopped_job_does_not_offer_the_drawing(self):
        def stop(story, folder, check, progress, row, board):
            progress("場面 1 / 3")
            raise InterruptedError("作成を中止しました。")
        self.produce.side_effect = stop
        view = self.view("wan")
        view.export_button.click()
        self.wait(view)
        self.offered(view, False)

    def fail_with(self, error):
        raise RuntimeError(error)


class WordsTest(Case):
    """初めての人が、次に何を押すかが分かること。"""

    def test_buttons_that_cannot_be_pressed_say_why(self):
        for shots in ((), SHOTS[:1], SHOTS):
            view = self.view("", shots)
            with self.subTest(len(shots)):
                buttons = [*view.row_buttons, view.up, view.down, view.undo_button, view.make_scene, view.play_scene,
                           view.play, view.edit, view.export_button, view.clear_reference]
                self.assertEqual([b.text() for b in buttons if not b.isEnabled() and not b.toolTip()], [])

    def test_the_name_used_in_the_texts_is_on_the_screen(self):
        view = self.view()
        self.assertIn("生成モデル", [each.text() for each in view.findChildren(test_setup_exit.QLabel) if each.isVisible()])
        self.assertFalse(view.anchor.isVisible())
        view.engine.setCurrentText(ENGINES["vace"])
        self.assertTrue(view.anchor.isVisible())

    def test_everything_fits_a_small_window(self):
        for engine in ("turbo", "vace"):
            self.assertLessEqual(self.view(engine).minimumSizeHint().width(), 1024)


class TabTest(Case):
    def test_the_tab_starts_like_the_chat(self):
        self.environment("gpu-1.4", ready=True)
        self.assertEqual(self.editor().instructions.engine.currentData(), "wan")
        self.ready["model_ready"].side_effect = lambda name: name != "wan"
        self.assertEqual(self.editor().instructions.engine.currentData(), "turbo")

    def test_an_answer_that_comes_late_changes_the_tab_too(self):
        self.environment("gpu-1.4", ready=True)
        editor = self.editor()
        self.blocked.return_value = "old_driver"
        editor._learned_gpu()
        self.assertEqual(editor.instructions.engine.currentData(), "turbo")


if __name__ == "__main__":
    unittest.main()
