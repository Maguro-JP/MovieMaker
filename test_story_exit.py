"""短編の画面でも、GPU 用の準備、生成モデルの取得、GPU の都合で止まらずに、AI 作画で続けられること。

GPU、空き、取得済みのモデルは、動かす PC に頼らず、ここで決める。映像の作成は差し替える。
"""
import json
import shutil
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import test_setup_exit
from test_setup_exit import APP, DRAW

from moviemaker import cutting, first_setup, getting_started, story, story_view
from moviemaker.cutting import Movie
from moviemaker.story import ENGINES, Shot, Story, finished_movie, visual_path
from moviemaker.studio import Studio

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
        movie = folder / f"作品-{len(list(folder.glob('作品-*.mp4')))+1:02d}.mp4"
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

    def written(self, view):
        """脚本のファイルに書いた、場面の映像の場所。"""
        return [shot["source"] for shot in json.loads(view.path.read_text(encoding="utf8"))["shots"]]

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
        # 別のフォルダーへ移しても見つかるように、脚本からの場所で書く
        self.assertEqual(self.written(view), [f"素材/{made.name}", "", ""])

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


class EarlierModelTest(Case):
    """AI 作画に替えたあとも、前の生成モデルで作った場面を、差し替えた素材ではなく、生成した場面として扱うこと。"""

    def setUp(self):
        super().setUp()
        self.environment("gpu-1.4", ready=True)

    def make(self, story, folder, check, progress, row, board):
        path = super().make(story, folder, check, progress, row, board)
        if row is None:  # 完成版を開き直せるように、揃いのファイルも置く
            path.with_suffix(".movie.json").write_text("{}")
            story.save(path.with_suffix(".story.json"))
        return path

    def drawn_view(self, engine="wan", picture=False):
        """3 場面を作り、場面 2 の作り直しに失敗して、AI 作画で作った画面。"""
        self.error = ""
        view = self.view(engine, picture=picture)
        view.export_button.click()
        self.wait(view)
        self.fail_remake(view)
        self.press(view, DRAW)
        self.wait(view)
        self.assertEqual(self.models(view), [engine, "standard", engine])
        return view

    def fail_remake(self, view):
        self.error = BROKEN
        view.table.setCurrentCell(1, 1)
        view.make_scene.click()
        self.wait(view)
        self.offered(view)

    def models(self, view):
        """場面ごとに、今の映像を作った生成モデル。映像が無ければ空。"""
        paths = [view.location(i) for i in range(len(view.sources))]
        return [path.read_text() if path.is_file() else "" for path in paths]

    def reopen(self, path):
        view = self.view(shots=())
        view.saved = view.snapshot()  # 空の画面なので、入れ替えてよいかを聞かせない
        view.open_file(path)
        self.wait(view)
        return view

    def moved(self, view):
        """作品のフォルダーを移し、移した先の脚本を開いた画面。"""
        view.save()
        folder = view.path.parent.rename(self.root / "移した先")
        return self.reopen(folder / view.path.name)

    def export(self, view):
        self.runs.clear()
        view.export_button.click()
        self.wait(view)
        self.assertTrue(view.output, view.status.text())

    def test_a_kept_scene_can_be_made_again_and_undone(self):
        view = self.drawn_view()
        view.table.setCurrentCell(0, 1)
        self.assertTrue(view.make_scene.isEnabled())
        self.assertEqual(view.make_scene.text(), story_view.REMAKE_SCENE)
        self.assertNotIn("差し替え", view.make_scene.toolTip())
        view.make_scene.click()
        self.wait(view)
        self.assertEqual(self.models(view), ["standard", "standard", "wan"])
        view.undo_button.click()
        self.wait(view)
        self.assertEqual(self.models(view), ["wan", "standard", "wan"])
        view.undo_button.click()
        self.wait(view)
        self.assertEqual(self.models(view), ["wan", "wan", "wan"])

    def test_a_kept_scene_does_not_look_unmade(self):
        view = self.view("wan")
        view.export_button.click()
        self.wait(view)
        view.table.cellWidget(0, 0).setPixmap(story_view.QPixmap(126, 72))
        view.use_drawing()
        self.assertFalse(view.table.cellWidget(0, 0).pixmap().isNull())
        self.assertEqual(view.table.cellWidget(1, 0).text(), "作成済み")

    def test_a_changed_setting_makes_the_kept_scenes_again(self):
        changes = (lambda v: v.style.setText("水彩画"), lambda v: v.cast.setText("白い犬"), lambda v: v.seed.setValue(7),
                   lambda v: v.canvas.setCurrentText("縦 9:16"))
        for change in changes:
            view = self.drawn_view()
            before = view.location(0)
            change(view)
            with self.subTest(change):
                self.assertEqual(self.models(view), ["", "", ""])
                self.assertEqual(view.table.cellWidget(0, 0).text(), "未生成")
                self.export(view)
                self.assertEqual(self.models(view), ["standard"] * 3)
                self.assertTrue(before.is_file())

    def test_going_back_to_the_first_model_uses_its_videos(self):
        view = self.drawn_view()
        view.engine.setCurrentText(ENGINES["wan"])
        self.assertEqual(self.models(view), ["wan"] * 3)
        view.cast.setText("白い犬")
        self.assertEqual(self.models(view), [""] * 3)

    def test_another_model_makes_every_scene(self):
        view = self.drawn_view()
        view.engine.setCurrentText(ENGINES["turbo"])
        self.assertEqual(self.models(view), [""] * 3)

    def test_the_folder_can_be_moved(self):
        for undo in (False, True):
            with self.subTest(undo=undo):
                view = self.drawn_view()
                self.export(view)
                if undo:
                    view.undo_button.click()
                    self.wait(view)
                    view.save()
                models = ["wan", "wan" if undo else "standard", "wan"]
                self.assertEqual(self.models(view), models)
                self.assertEqual([bool(Path(source).is_absolute()) for source in self.written(view)], [False] * 3)
                view = self.moved(view)
                self.assertEqual(self.models(view), models)
                self.assertTrue(all(path.is_relative_to(self.root / "移した先") for path in map(view.location, range(3))))
                self.assertEqual(bool(view.output), not undo)  # 完成版は、書き出したときの内容のときだけ出す
                view.table.setCurrentCell(0, 1)
                self.assertTrue(view.make_scene.isEnabled())
                self.export(view)
                self.assertEqual(self.models(view), models)
                shutil.rmtree(self.root / "移した先")

    def test_an_edited_copy_still_finds_its_movie(self):
        """書き出したときの写しを開いて変えても、元の内容の控えから、動画が何で作られたかが分かる。"""
        view = self.drawn_view()
        self.export(view)
        video = view.output
        copy = video.with_suffix(".story.json")
        now = view.snapshot()
        now.save(copy)
        self.assertEqual(finished_movie(copy, Story.load(copy)), video)
        Story.load(copy).save(copy)
        self.assertFalse(story.edited_since(video))
        story.replace(now, brief="別の話").save(copy)
        self.assertIsNone(finished_movie(copy, Story.load(copy)))
        now.save(copy)
        self.assertEqual(finished_movie(copy, Story.load(copy)), video)

    def test_a_scene_made_from_a_picture_is_kept_too(self):
        view = self.drawn_view("vace", picture=True)
        self.assertEqual(self.models(self.reopen(view.path)), ["vace", "standard", "vace"])

    def save_as(self, view, name="別の場所"):
        """別のフォルダーに「別名で保存」する。"""
        folder = self.root / name
        folder.mkdir()
        self.addCleanup(shutil.rmtree, folder, True)
        with mock.patch.object(view, "choose_path", return_value=folder / view.path.name):
            self.assertTrue(view.save(copy=True))

    def test_kept_scenes_stay_after_saving_in_another_folder(self):
        for engine in ("wan", "vace"):
            with self.subTest(engine=engine):
                view = self.drawn_view(engine, picture=engine == "vace")
                self.export(view)
                self.save_as(view, engine)
                self.assertEqual(self.models(view), [engine, "", engine])
                self.assertEqual([view.table.cellWidget(i, 0).text() for i in (0, 1)], ["作成済み", "未生成"])
                self.assertTrue(view.finished_is_current())
                other = self.reopen(view.path)
                self.assertEqual(self.models(other), [engine, "", engine])
                self.assertTrue(other.make_scene.isEnabled())
                view.undo_button.click()
                self.wait(view)
                self.assertEqual(self.models(view), [engine] * 3)
                view.undo_button.click()
                self.wait(view)
                self.export(view)
                self.assertEqual(self.models(view), [engine, "standard", engine])
                self.assertTrue(view.finished_is_current())
                self.assertEqual(self.models(self.reopen(view.path)), [engine, "standard", engine])

    def test_a_kept_scene_in_another_folder_can_be_made_again(self):
        for engine in ("standard", "wan"):
            with self.subTest(engine=engine):
                view = self.drawn_view()
                self.save_as(view, engine)
                self.error = ""
                view.engine.setCurrentText(ENGINES[engine])
                self.assertEqual(self.models(view), ["wan", "", "wan"])
                before = view.location(0)
                view.table.setCurrentCell(0, 1)
                view.make_scene.click()
                self.wait(view)
                self.assertEqual(self.models(view), [engine, "", "wan"])
                self.assertNotEqual(view.location(0).name, before.name)  # 同じ映像を作り直さない
                view.undo_button.click()
                self.wait(view)
                self.assertEqual(view.location(0), before)

    def test_kept_scenes_come_back_after_reopening_with_another_setting(self):
        changes = ((lambda v: v.style.setText("水彩画"), lambda v, old: v.style.setText(old.style)),
                   (lambda v: v.engine.setCurrentText(ENGINES["turbo"]), lambda v, _: v.engine.setCurrentText(ENGINES["standard"])),
                   (lambda v: v.table.item(0, 1).setText("別の指示"), lambda v, old: v.table.item(0, 1).setText(old.shots[0].action)))
        for at, (change, restore) in enumerate(changes):
            for elsewhere in (False, True):
                with self.subTest(at, elsewhere=elsewhere):
                    view = self.drawn_view()
                    old = view.snapshot()
                    if elsewhere:
                        self.save_as(view, f"別-{at}")
                    change(view)
                    self.assertEqual(self.models(view)[0], "")
                    self.export(view)
                    view = self.reopen(view.path)
                    self.assertNotEqual(self.models(view)[0], "wan")
                    restore(view, old)
                    models = ["wan", "standard", "wan"]
                    if elsewhere:
                        self.assertEqual(self.models(view)[::2], models[::2])
                    else:
                        self.assertEqual(self.models(view), models)

    def test_a_picture_in_the_folder_moves_with_it(self):
        view = self.drawn_view("vace", picture=True)
        self.export(view)
        view = self.moved(view)
        self.assertEqual(self.models(view), ["vace", "standard", "vace"])
        self.assertEqual(Path(view.reference), (self.root / "移した先" / "資料.png").resolve())
        self.assertEqual(view.sources[0][0], "")
        self.assertTrue(view.output)
        view.engine.setCurrentText(ENGINES["vace"])
        self.assertEqual(self.models(view), ["vace"] * 3)

    def test_a_picture_written_with_its_full_path_is_found_after_the_move(self):
        """前の版は、資料絵の場所を絶対パスで書いていた。"""
        view = self.drawn_view("vace", picture=True)
        view.save()
        data = json.loads(view.path.read_text(encoding="utf8"))
        data["reference"] = view.reference
        folder = view.path.parent.rename(self.root / "移した先")
        self.addCleanup(shutil.rmtree, folder)
        path = folder / view.path.name
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
        view = self.reopen(path)
        self.assertEqual(Path(view.reference), (folder / "資料.png").resolve())
        self.assertEqual(self.models(view), ["vace", "standard", "vace"])

    def test_kept_scenes_stay_when_the_picture_is_gone(self):
        view = self.drawn_view("vace", picture=True)
        view.save()
        Path(view.reference).unlink()
        view = self.reopen(view.path)
        self.assertEqual(self.models(view), ["vace", "standard", "vace"])
        view.table.setCurrentCell(0, 1)
        self.assertTrue(view.make_scene.isEnabled())
        other = view.path.parent / "別の絵.png"
        other.write_bytes(b"other")
        view.set_reference(str(other))
        view.engine.setCurrentText(ENGINES["standard"])
        self.assertEqual(self.models(view)[0], "")

    def test_another_picture_of_the_same_name_is_not_taken(self):
        """脚本の隣にある、名前だけが同じ別の絵を、黙って資料絵にしない。"""
        view = self.drawn_view("vace", picture=True)
        view.save()
        data = json.loads(view.path.read_text(encoding="utf8"))
        gone = data["reference"] = str(self.root / "前の場所" / "資料.png")
        view.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
        Path(view.reference).write_bytes(b"other")
        view = self.reopen(view.path)
        self.assertEqual(view.reference, gone)
        self.assertEqual(self.models(view), ["vace", "standard", "vace"])

    def test_the_version_before_can_save_the_script_and_give_it_back(self):
        """前の版は output の項目を読み飛ばし、書かない。場面の項目が増えると開けない。"""
        view = self.drawn_view()
        data = json.loads(view.path.read_text(encoding="utf8"))
        self.assertEqual({tuple(shot) for shot in data["shots"]}, {("action", "words", "seconds", "fx", "take", "source")})
        self.assertEqual(list(data), ["story_version", "brief", "shots", "style", "cast", "mood", "engine", "seed",
                                      "voice", "subtitles", "reference", "join", "canvas", "anchor", "output"])
        del data["output"]
        view.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
        view = self.reopen(view.path)
        self.assertEqual(self.models(view), ["wan", "standard", "wan"])
        self.assertEqual(view.sources[0][0], "")

    def test_a_kept_scene_joined_by_blending_moves_to_the_smooth_one(self):
        """重ね合わせで作った場面を引き継いだあと、補間で作り直した物ができたら、そちらを使う。"""
        view = self.drawn_view()
        smooth = view.location(0)
        blend = smooth.rename(story.blended_path(smooth))
        self.assertEqual(view.location(0), blend)
        view.save()
        self.assertEqual(self.written(view)[0], f"素材/{blend.name}")
        for reopened in (view, self.reopen(view.path)):
            self.assertEqual(reopened.location(0), blend)
        shot = replace(view.snapshot().shots[0], made=replace(view.snapshot().shots[0].made, path=str(blend)))
        smooth.write_bytes(b"wan")
        self.assertEqual(visual_path(view.snapshot(), shot, view.path.parent), smooth)

    def test_a_record_that_cannot_be_read_does_not_stop_the_script(self):
        view = self.drawn_view()
        data = json.loads(view.path.read_text(encoding="utf8"))
        for broken in ("作品-01.mp4", None, {}, {"made": None}, {"made": [None]}, {"made": [1, {"engine": "x"}, {"engine": "wan", "path": 3}]}):
            with self.subTest(broken):
                view.path.write_text(json.dumps(dict(data, output=broken), ensure_ascii=False), encoding="utf8")
                self.assertEqual(self.models(self.reopen(view.path)), ["wan", "standard", "wan"])

    def test_the_script_opens_in_the_version_before(self):
        """前の版は、知らない項目のある脚本を開けない。前の版では、作った映像を使う場面として開く。"""
        view = self.drawn_view()
        shots = json.loads(view.path.read_text(encoding="utf8"))["shots"]
        self.assertEqual({tuple(shot) for shot in shots}, {("action", "words", "seconds", "fx", "take", "source")})
        self.assertTrue((view.path.parent / shots[0]["source"]).is_file())

    def test_a_script_of_the_version_before_opens_as_it_was(self):
        folder = Path(tempfile.mkdtemp(dir=self.root))
        (folder / "素材").mkdir()
        (folder / "素材/scene-0123456789abcdef0123.mp4").write_bytes(b"mine")
        shot = dict(words="", seconds=5, fx="なし", take=0)
        path = folder / "前.story.json"
        path.write_text(json.dumps(dict(story_version=1, brief="話", engine="standard", shots=[
            dict(shot, action="歩く", source="素材/scene-0123456789abcdef0123.mp4"), dict(shot, action="走る", source="")])), encoding="utf8")
        view = self.reopen(path)
        self.assertEqual(self.models(view), ["mine", ""])
        self.assertTrue(view.sources[0][0])  # 今の設定で作った映像ではないので、差し替えた素材のまま
        self.assertFalse(view.make_scene.isEnabled())

    def test_the_text_follows_a_change_made_before_the_press(self):
        view = self.view("wan")
        view.export_button.click()
        self.wait(view)
        self.fail_remake(view)
        note = "できている 2 場面の映像は、そのまま使います。"
        self.assertIn(note, view.status.text())
        style = view.style.text()
        view.style.setText("水彩画")
        self.offered(view)
        self.assertNotIn("そのまま使います", view.status.text())
        view.style.setText(style)
        self.offered(view)
        self.assertIn(note, view.status.text())
        view.style.setText("水彩画")
        self.press(view, DRAW)
        self.wait(view)
        self.assertNotIn("wan", self.models(view))

    def test_the_editor_puts_the_kept_scenes_with_the_generated_ones(self):
        view = self.drawn_view()
        def write(args, _check):
            Path(args[-1]).write_bytes(b"clip")
        def sound(config, _check, _progress):
            for item in config["items"]:
                Path(item["path"]).write_bytes(b"wav")
        def finish(_movie, output, *_):
            output.write_bytes(b"movie")
            return output
        mine = view.path.parent / "撮った物.mp4"
        mine.write_bytes(b"mine")
        shots = view.snapshot().shots
        told = story.replace(view.snapshot(), mood="なし", shots=shots + (Shot("撮った海", source=str(mine)),))
        with mock.patch.object(story, "worker", side_effect=sound), mock.patch.object(story, "run_ffmpeg", side_effect=write), \
                mock.patch.object(story, "require_decodable_video"), mock.patch.object(story, "source_codec", return_value="h264"), \
                mock.patch.object(cutting, "render", side_effect=finish), mock.patch.object(story, "generate") as generate:
            output = story.produce(told, view.path.parent, lambda: None, lambda *_: None)
        generate.assert_not_called()
        clips = Movie.load(output.with_suffix(".movie.json")).clips
        self.assertEqual([clip.origin for clip in clips], ["生成", "生成", "生成", "元動画"])
        studio = Studio(view.parent()._settings, view)
        self.addCleanup(studio.deleteLater)
        lanes = [studio.timeline.verticalHeaderItem(studio.lane(clip)).text() for clip in clips]
        self.assertEqual(lanes, ["生成動画"] * 3 + ["元動画"])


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
        self.assertEqual(self.editor().instructions.engine.currentData(), "wan14")
        self.ready["model_ready"].side_effect = lambda name: name not in ("wan14", "wan")
        self.assertEqual(self.editor().instructions.engine.currentData(), "turbo")

    def test_an_answer_that_comes_late_changes_the_tab_too(self):
        self.environment("gpu-1.4", ready=True)
        editor = self.editor()
        self.blocked.return_value = "old_driver"
        editor._learned_gpu()
        self.assertEqual(editor.instructions.engine.currentData(), "turbo")


if __name__ == "__main__":
    unittest.main()
