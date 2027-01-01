"""文章から作る Wan 2.2 A14B の長い動画は、2 場面目からを、前の場面の最後のコマから続けて作ること。

場面ごとに文章から作ると、場面が替わるたびに、人と場所が別の物になる。続きは、絵から作るモデルで、前の場面の終わりから作る。
そのモデルが無い PC では、作り始める前に、大きさを見せて取得を確かめる。
"""
from dataclasses import replace
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import first_setup, getting_started, instruction, long_movie, scene_redo  # noqa: E402
from moviemaker.instruction import InstructionJob, Request  # noqa: E402
from moviemaker.pipeline import ffmpeg_run  # noqa: E402

EVENTS = "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく"


def request(text=EVENTS, seconds=12, **more):
    return Request(text, None, seconds, 16, "a.mp4", engine="wan14", **more)


class SplitTest(unittest.TestCase):
    def test_one_event_is_not_cut_into_other_views(self):
        """続きは、前の場面の終わりから作る。カメラを替える言葉を足すと、そこでつながらなくなる。"""
        parts = long_movie.split("海に波が打ち寄せる", 23, "wan14")
        self.assertEqual([text for text, _ in parts], ["海に波が打ち寄せる"] * 5)
        self.assertEqual(sum(seconds for _, seconds in parts), 23)
        # 場面ごとに文章から作る生成モデルは、同じ映像を繰り返さないように、これまでどおりカメラを替える
        self.assertEqual(len({text for text, _ in long_movie.split("海に波が打ち寄せる", 23, "wan")}), 5)

    def test_only_a_movie_of_several_scenes_goes_on_with_the_picture_model(self):
        self.assertEqual(long_movie.follower(request()), "wan14i")
        self.assertEqual(long_movie.follower(request("侍が歩く", 5)), "")  # 1 場面の動画は、文章だけで作る
        for engine in ("wan", "turbo", "wan22", "ltx"):
            self.assertEqual(long_movie.follower(replace(request(), engine=engine)), "", engine)

    def test_a_scene_that_goes_on_cannot_be_made_again_alone(self):
        self.assertTrue(long_movie.goes_on(request()))
        self.assertFalse(long_movie.goes_on(replace(request(), engine="wan")))
        again = long_movie.redo(request(), "a.mp4", 2)
        self.assertIn("2 場面目から後ろ", long_movie.plan_note(again))

    def test_no_look_is_added(self):
        """続きの場面は、最初の場面の画風のまま続く。足すと、同じ文でも、5 秒の動画と 10 秒の動画で絵が変わる。"""
        self.assertEqual(long_movie.style(request()), "")
        self.assertNotIn(long_movie.LOOK, long_movie.plan_note(request()))
        self.assertEqual(long_movie.style(replace(request(), engine="wan")), "、実写風")

    def test_the_plan_tells_that_the_scenes_go_on(self):
        self.assertIn("前の場面の終わりから続けて作ります", long_movie.plan_note(request()))
        self.assertNotIn("人や場所が替わる", long_movie.plan_note(request()))
        # 場面ごとに文章から作る生成モデルでは、何分も待つ前に、絵が替わることと、替わらない作り方を伝える
        told = long_movie.plan_note(replace(request(), engine="wan"))
        self.assertNotIn("前の場面の終わりから", told)
        self.assertIn("場面が替わると、人や場所が替わることがあります", told)
        self.assertIn("「文章から動画 / Wan 2.2 A14B」", told)
        self.assertNotIn("人や場所が替わる", long_movie.plan_note(replace(request(), engine="wan22")))


class MakeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(long_movie, "system_temp", return_value=str(self.root)))
        self.enterContext(patch.object(long_movie, "ready_work_folder", return_value=str(self.root)))
        self.ready = self.enterContext(patch.object(long_movie, "follower_ready", return_value=True))
        self.made = []

        def generate(req, destination, check, stage, preview=None):
            self.made.append(SimpleNamespace(engine=req.engine, prompt=req.prompt, seconds=req.seconds, model=(req.model_path, req.model_profile),
                                             reference=Path(req.reference).name if req.reference else ""))
            color = ("red", "green", "blue", "white")[len(self.made) % 4]
            ffmpeg_run(["-v", "error", "-y", "-f", "lavfi", "-i", f"color={color}:s=64x36:r={req.fps}", "-t", str(req.seconds),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-f", "mp4", str(destination)], capture_output=True, timeout=60, check=True)
            return SimpleNamespace(data=bytes(64 * 36 * 3), width=64, height=36)
        self.enterContext(patch.object(long_movie, "generate", generate))
        self.enterContext(patch.object(instruction, "generate", generate))  # 1 場面の動画は、分けずに作る
        self.request = replace(request(model_path="D:/models/a14b", model_profile="wan22-a14b"), destination=str(self.root / "out.mp4"))

    def run_job(self, req=None):
        job, ended = InstructionJob(req or self.request, None), []
        job.outcome.connect(lambda *result: ended.append(result))
        job.run()
        return ended[0]

    def test_later_scenes_start_from_the_last_frame_of_the_one_before(self):
        path, error, stopped = self.run_job()
        self.assertEqual((error, stopped), ("", False))
        self.assertEqual([scene.engine for scene in self.made], ["wan14", "wan14i", "wan14i"])
        self.assertEqual([scene.reference for scene in self.made], ["", "last-01.png", "last-02.png"])
        self.assertEqual([scene.prompt for scene in self.made], ["侍が歩く", "敵が現れて戦う", "侍が夕日へ歩いていく"])
        # 最初の場面は、選んだ文章のモデルで作る。続きのモデルは、アプリの置き場の物を、作成の処理が探す
        self.assertEqual([scene.model for scene in self.made], [("D:/models/a14b", "wan22-a14b"), ("", ""), ("", "")])
        done = ffmpeg_run(["-nostdin", "-i", path, "-map", "0:v", "-f", "null", "-"], capture_output=True, timeout=60)
        self.assertEqual(int(re.findall(rb"frame=\s*(\d+)", done.stderr)[-1]), 12 * 16)

    def test_nothing_is_made_without_the_model_that_goes_on(self):
        """最初の場面を何分も掛けて作ってから、続きを作れないと分かるのを避ける。"""
        self.ready.return_value = False
        _, error, _ = self.run_job()
        self.assertEqual(self.made, [])
        self.assertIn("画像から動画 / Wan 2.2 A14B", error)
        self.assertIn("モデル一覧", error)
        self.assertIn("5 秒までの動画は、このモデルなしで作れます", error)
        self.assertEqual(self.run_job(replace(self.request, prompt="侍が歩く", seconds=5))[1], "")
        self.assertEqual([scene.engine for scene in self.made], ["wan14"])

    def test_a_scene_made_again_is_followed_by_the_ones_after_it(self):
        self.assertEqual(self.run_job()[1], "")
        self.made.clear()
        again = replace(long_movie.redo(self.request, self.request.destination, 2), destination=str(self.root / "b.mp4"))
        self.assertEqual(self.run_job(again)[1], "")
        self.assertEqual([(scene.engine, scene.reference) for scene in self.made], [("wan14i", "last-01.png"), ("wan14i", "last-02.png")])

    def test_scenes_left_by_the_way_before_are_not_mixed_in(self):
        """場面ごとに文章から作った場面が残っていても、続きの場面と混ぜない（そこで絵が替わる）。"""
        styled = replace(self.request, prompt="アニメ風。侍が歩く。敵が現れて戦う", seconds=10)
        parts = long_movie.parts_of(styled)
        with patch.dict(long_movie.FOLLOWERS, clear=True):
            self.assertEqual(long_movie.parts_of(styled), parts)
            before = long_movie._keep(styled, parts)
        self.assertNotEqual(long_movie._keep(styled, parts), before)


class PlanTest(unittest.TestCase):
    """続きのモデルが無ければ、作る前に、大きさを見せて取得を確かめる。"""

    def setUp(self):
        for name, value in (("needs_setup", False), ("needs_gpu_setup", False), ("ai_state", ("gpu", ""))):
            self.enterContext(patch.object(getting_started, name, return_value=value))
        self.have = {"wan14"}
        self.enterContext(patch.object(first_setup, "model_ready", side_effect=lambda engine: engine in self.have))
        self.enterContext(patch.object(first_setup, "translator_ready", return_value=True))
        self.enterContext(patch.object(first_setup, "hub_folder", return_value=Path(self.enterContext(tempfile.TemporaryDirectory()))))

    def plan(self, req=None):
        return getting_started.request_plan(req or request())

    def test_the_model_that_goes_on_is_listed_with_its_size(self):
        plan = self.plan()
        self.assertEqual([item.name for item in plan.items], ["続きの場面を作るモデル（Wan 2.2 I2V A14B）"])
        self.assertGreater(plan.size, 20 * 10 ** 9)
        self.assertIn("前の場面の終わりから", first_setup.notes(plan))
        self.assertIn("5 秒までの動画は、このモデルなしで作れます", first_setup.notes(plan))

    def test_a_short_movie_asks_for_nothing(self):
        plan = self.plan(request("侍が歩く", 5))
        self.assertEqual(plan.items, [])
        self.assertNotIn("前の場面の終わりから", first_setup.notes(plan))

    def test_a_model_that_is_there_is_not_asked_for(self):
        self.have.add("wan14i")
        self.assertEqual(self.plan().items, [])

    def test_a_model_of_ones_own_still_needs_the_one_that_goes_on(self):
        plan = self.plan(request(model_path="D:/my/wan-t2v"))
        self.assertEqual([item.name for item in plan.items], ["続きの場面を作るモデル（Wan 2.2 I2V A14B）"])

    def test_models_that_make_every_scene_from_the_text_ask_for_nothing_more(self):
        self.have.update(("wan", "turbo"))
        for engine in ("wan", "turbo"):
            self.assertEqual(self.plan(replace(request(seconds=30), engine=engine)).items, [], engine)

    def test_it_is_not_fetched_once_the_gpu_turns_out_to_be_unusable(self):
        """GPU を使えないと分かって AI 作画に替わったら、GPU の要るモデルを取りに行かない。"""
        self.have.add("turbo")
        for req, engine in ((request(), "turbo"), (request(model_path="D:/my/wan-t2v"), "")):
            with self.subTest(model=req.model_path):
                plan = self.plan(req)
                self.assertEqual(len(plan.items), 1)
                plan.settle("cpu")
                self.assertEqual((plan.engine, plan.items), (engine, []))


class ScreenTest(unittest.TestCase):
    def setUp(self):
        from moviemaker.desktop import Editor
        folder = self.enterContext(tempfile.TemporaryDirectory())
        for name, value in (("needs_setup", False), ("needs_gpu_setup", False), ("ai_state", ("gpu", "")), ("video_model_blocked", ""),
                            ("wan_download", None), ("can_draw", False)):
            self.enterContext(patch.object(getting_started, name, return_value=value))
        self.have = {"wan14", "turbo"}  # 取得済みのモデルの有無を、動かす PC に任せない
        self.enterContext(patch.object(first_setup, "model_ready", side_effect=lambda engine: engine in self.have))
        self.enterContext(patch.object(first_setup, "translator_ready", return_value=True))
        self.editor = Editor(QSettings(str(Path(folder) / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(self.editor.close)
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan14"))

    def send(self, text):
        with patch.object(getting_started, "offer_setup") as offer:
            self.editor.chat.input.setPlainText(text)
            self.editor.chat.send()
        return offer

    def test_a_long_movie_asks_for_the_model_before_it_starts(self):
        offer = self.send("侍が歩く。敵が現れて戦う 12秒")
        self.assertIsNone(self.editor._instruction_job)
        names = [item.name for item in offer.call_args.kwargs["plan"].items]
        self.assertEqual(names, ["続きの場面を作るモデル（Wan 2.2 I2V A14B）"])

    def test_a_short_movie_starts_without_asking(self):
        with patch("moviemaker.desktop.InstructionJob") as job:
            offer = self.send("侍が歩く 5秒")
        offer.assert_not_called()
        self.assertEqual(job.call_args.args[0].engine, "wan14")

    def test_the_way_to_go_on_says_that_the_scenes_after_it_are_made_again(self):
        told = self.editor._how_to_go_on(request())
        self.assertIn("「2場面目を作り直して」でその場面から作り直し", told)
        self.assertIn("その場面だけを作り直し", self.editor._how_to_go_on(replace(request(), engine="wan")))

    def test_the_window_of_scenes_says_the_same(self):
        self.assertIn("前の場面の終わりから続けて作った動画なので、選んだ場面から後ろを作り直します。", scene_redo.note(request()))
        self.assertIn("ほかの場面は、そのまま使います。", scene_redo.note(replace(request(), engine="wan")))


if __name__ == "__main__":
    unittest.main()
