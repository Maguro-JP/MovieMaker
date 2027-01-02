"""AI 作画の、出来事がいくつかある動画は、2 場面目からの絵を、前の場面の最後のコマを元に描くこと。

出来事ごとに文章から描き直すと、場面が替わるたびに、人と場所と画風が別の物になる。
前の場面の終わりの絵にノイズを足して描き直せば、構図と色を残したまま、出来事だけが替わる。
"""
from dataclasses import replace
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication  # noqa: E402

APP = QApplication.instance() or QApplication(["mm"])

import test_ai_worker_e2e  # noqa: E402
from moviemaker import ai_movie, fine_choice, fine_model_store, generate_ai, instruction, long_movie, own_picture, pc_memory, scene_redo  # noqa: E402
from moviemaker.instruction import InstructionJob, Request  # noqa: E402
from moviemaker.pipeline import ffmpeg_run  # noqa: E402
from moviemaker.pngcodec import write_png  # noqa: E402

EVENTS = "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく"


def request(text=EVENTS, seconds=12, **more):
    return Request(text, None, seconds, 16, "a.mp4", engine="turbo", **more)


class PlanTest(unittest.TestCase):
    def test_a_scene_goes_on_from_the_one_before(self):
        """前の場面の絵から描き継ぐので、1 つを替えると、その後ろも合わなくなる。"""
        self.assertTrue(long_movie.goes_on(request()))
        again = long_movie.redo(request(), "a.mp4", 2)
        self.assertIn("2 場面目から後ろ", long_movie.plan_note(again))
        self.assertIn("選んだ場面から後ろを作り直します", scene_redo.note(request()))

    def test_the_plan_tells_how_the_pictures_stay_the_same(self):
        told = long_movie.plan_note(request())
        self.assertIn(long_movie.DRAWN, told)
        self.assertIn("前の場面の終わりの絵を元に", told)
        # 出来事が 1 つの長い動画は、同じ絵のまま続く。描き継ぐ絵が無いので、伝えない
        self.assertNotIn(long_movie.DRAWN, long_movie.plan_note(request("猫が歩く", 18)))
        # ほかの生成モデルの文には、出さない
        for engine in ("wan", "wan14", "wan22"):
            self.assertNotIn(long_movie.DRAWN, long_movie.plan_note(replace(request(), engine=engine)), engine)

    def test_the_plan_tells_which_pictures_are_the_fine_ones(self):
        """「きれいな絵」は、文章からしか描けない。続きの絵が標準の絵になることを、何分も待つ前に伝える。"""
        fine = replace(request(), density=fine_choice.FINE)
        with patch.object(fine_choice, "missing", return_value=""):
            self.assertIn(long_movie.DRAWN_FINE, long_movie.plan_note(fine))
            self.assertIn("最初の絵", long_movie.plan_note(fine))
            self.assertNotIn(long_movie.DRAWN_FINE, long_movie.plan_note(request()))
            self.assertNotIn(long_movie.DRAWN_FINE, long_movie.plan_note(replace(fine, prompt="猫が歩く", seconds=18)))
        with patch.object(fine_choice, "missing", return_value=fine_choice.ABSENT):  # 使えない PC では、初めから標準の絵で描く
            self.assertNotIn(long_movie.DRAWN_FINE, long_movie.plan_note(fine))
        # メモリーが足りずに止まったあとの休みの間も、最初の絵から標準の絵で描く
        with patch.object(fine_choice, "missing", return_value=""), patch.object(long_movie, "fine_resting", return_value="止まりました"):
            self.assertNotIn(long_movie.DRAWN_FINE, long_movie.plan_note(fine))

    def test_scenes_drawn_from_the_words_alone_are_not_mixed_in(self):
        """前の版で途中まで作った場面（文章から描いた絵）を、描き継ぐ場面の間に混ぜない。"""
        parts = long_movie.parts_of(request())
        with tempfile.TemporaryDirectory() as root, patch.object(long_movie, "system_temp", return_value=root), \
                patch.object(long_movie, "ready_work_folder", return_value=root):
            now = long_movie._keep(request(), parts)
            with patch.object(long_movie, "DRAWN_ON", ()):
                before = long_movie._keep(request(), parts)
        self.assertNotEqual(now.name, before.name)


class MakeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(long_movie, "system_temp", return_value=str(self.root)))
        self.enterContext(patch.object(long_movie, "ready_work_folder", return_value=str(self.root)))
        self.made = []

        def generate(req, destination, check, stage, preview=None):
            self.made.append(SimpleNamespace(engine=req.engine, prompt=req.prompt.split("、")[0], seconds=req.seconds, seed=req.seed,
                                             reference=Path(req.reference).name if req.reference else "",
                                             there=bool(req.reference) and Path(req.reference).stat().st_size > 0))
            color = ("red", "green", "blue", "white")[len(self.made) % 4]
            ffmpeg_run(["-v", "error", "-y", "-f", "lavfi", "-i", f"color={color}:s=64x36:r={req.fps}", "-t", str(req.seconds),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-f", "mp4", str(destination)], capture_output=True, timeout=60, check=True)
            return SimpleNamespace(data=bytes(64 * 36 * 3), width=64, height=36)
        self.enterContext(patch.object(long_movie, "generate", generate))
        self.enterContext(patch.object(instruction, "generate", generate))  # 1 場面の動画は、分けずに作る
        self.request = replace(request(), destination=str(self.root / "out.mp4"))

    def run_job(self, req=None):
        job, ended = InstructionJob(req or self.request, None), []
        job.outcome.connect(lambda *result: ended.append(result))
        job.run()
        return ended[0]

    def frames(self, path):
        done = ffmpeg_run(["-nostdin", "-i", str(path), "-map", "0:v", "-f", "null", "-"], capture_output=True, timeout=60)
        return int(re.findall(rb"frame=\s*(\d+)", done.stderr)[-1])

    def test_the_next_picture_is_drawn_from_the_last_frame_of_the_scene_before(self):
        path, error, stopped = self.run_job()
        self.assertEqual((error, stopped), ("", False))
        self.assertEqual([scene.prompt for scene in self.made], ["侍が歩く", "敵が現れて戦う", "侍が夕日へ歩いていく"])
        self.assertEqual([scene.engine for scene in self.made], ["turbo"] * 3)
        # 最初の絵だけを、文章から描く
        self.assertEqual([scene.reference for scene in self.made], ["", "last-01.png", "last-02.png"])
        self.assertEqual([scene.there for scene in self.made], [False, True, True])
        self.assertEqual(self.frames(path), 12 * 16)
        self.assertEqual([item.name for item in self.root.iterdir()], ["out.mp4"])  # 作業用の物を残さない

    def test_each_picture_has_its_own_noise(self):
        """前の絵に足すノイズが毎回同じだと、その模様が溜まって、後ろの場面ほど形が崩れる。"""
        self.assertEqual(self.run_job()[1], "")
        seeds = [scene.seed for scene in self.made]
        self.assertEqual(seeds[0], self.request.seed)
        self.assertEqual(len(set(seeds)), 3, seeds)
        self.made.clear()
        self.assertEqual(self.run_job(replace(self.request, destination=str(self.root / "b.mp4")))[1], "")
        self.assertEqual([scene.seed for scene in self.made], seeds, "同じ数字では、同じ動画を作り直せます。")

    def test_a_movie_of_one_event_is_drawn_once(self):
        """出来事が 1 つなら、今までどおり、同じ絵のままカメラを折り返して続ける。"""
        path, error, _ = self.run_job(replace(self.request, prompt="猫が歩く", seconds=18))
        self.assertEqual(error, "")
        self.assertEqual([(scene.prompt, scene.reference) for scene in self.made], [("猫が歩く", "")])
        self.assertEqual(self.frames(path), 18 * 16)

    def test_an_event_after_a_turned_scene_is_drawn_from_that_scene(self):
        """同じ出来事が続く場面（同じ絵の折り返し）の次の出来事も、その終わりの絵から描く。"""
        wanted = replace(self.request, prompt="猫が歩く。犬が走る", seconds=20)
        parts = long_movie.parts_of(wanted)
        texts = [text for text, _ in parts]
        first = next(at for at, text in enumerate(texts, 1) if text != texts[0])  # 2 つ目の出来事の、最初の場面
        self.assertGreater(first, 2, parts)  # この指示では、同じ出来事が 2 場面より長く続く
        self.assertEqual(self.run_job(wanted)[1], "")
        self.assertEqual([(scene.prompt, scene.reference) for scene in self.made], [("猫が歩く", ""), ("犬が走る", f"last-{first - 1:02d}.png")])

    def test_making_a_turned_scene_again_draws_it_anew(self):
        """折り返しの場面を「作り直して」と言われたら、折り返し直さない（同じ映像がもう一度できるだけで、頼んだ人には何も変わらない）。"""
        wanted = replace(self.request, prompt="猫が歩く。犬が走る", seconds=20)
        self.assertEqual([text for text, _ in long_movie.parts_of(wanted)], ["猫が歩く", "猫が歩く", "犬が走る", "犬が走る"])
        self.assertEqual(self.run_job(wanted)[1], "")
        first = self.made[0].seed
        self.made.clear()
        again = replace(long_movie.redo(wanted, wanted.destination, 2), destination=str(self.root / "b.mp4"))
        path, error, _ = self.run_job(again)
        self.assertEqual(error, "")
        # 2 場面目は、1 場面目の終わりの絵から描き直す（同じ人、同じ場所のまま、別の絵になる）。次の出来事は、その終わりの絵から描く。
        # 4 場面目は、今までどおり、3 場面目の折り返し
        self.assertEqual([(scene.prompt, scene.reference) for scene in self.made], [("猫が歩く", "last-01.png"), ("犬が走る", "last-02.png")])
        self.assertNotEqual(self.made[0].seed, first)
        self.assertEqual(self.frames(path), 20 * 16)

    def test_making_a_scene_again_draws_the_ones_after_it_again(self):
        self.assertEqual(self.run_job()[1], "")
        self.made.clear()
        again = replace(long_movie.redo(self.request, self.request.destination, 2, "敵が逃げる"), destination=str(self.root / "b.mp4"))
        path, error, _ = self.run_job(again)
        self.assertEqual(error, "")
        # 作り直す場面は、その前の場面（そのまま使う）の終わりの絵から描く。その後ろも、続けて描き直す
        self.assertEqual([(scene.prompt, scene.reference) for scene in self.made], [("敵が逃げる", "last-01.png"), ("侍が夕日へ歩いていく", "last-02.png")])
        self.assertEqual(self.frames(path), 12 * 16)

    def test_the_first_scene_made_again_is_drawn_from_the_words(self):
        self.assertEqual(self.run_job()[1], "")
        self.made.clear()
        again = replace(long_movie.redo(self.request, self.request.destination, 1), destination=str(self.root / "b.mp4"))
        self.assertEqual(self.run_job(again)[1], "")
        self.assertEqual([scene.reference for scene in self.made], ["", "last-01.png", "last-02.png"])
        self.assertNotEqual(self.made[0].seed, self.request.seed)  # 前と同じ絵を描かない


class Case(unittest.TestCase):
    """ai_movie.generate で、絵を描く段だけを差し替えて、本物の動画を作る。描く段に渡った依頼を確かめる。"""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": str(self.root)}))
        self.enterContext(patch.object(pc_memory, "_kept", {}))
        self.enterContext(patch.object(ai_movie, "_fine_stopped_at", None))
        self.enterContext(patch.object(fine_choice, "ready", return_value=True))
        self.enterContext(patch.object(fine_model_store, "total_memory", return_value=16 * 2 ** 30))
        self.enterContext(patch.object(fine_choice.os, "cpu_count", return_value=16))
        self.enterContext(patch.object(ai_movie, "_uses_gpu", return_value=False))
        self.movie, self.drawn, self.told = self.root / "out.mp4", [], []
        self.enterContext(patch.object(ai_movie, "run_on_cpu", side_effect=self.on_cpu))
        self.enterContext(patch.object(ai_movie, "run_drawing", side_effect=self.standard))
        self.before = self.root / "前の場面 の絵.png"
        write_png(str(self.before), 64, 36, bytes((200, 60, 40)) * (64 * 36))

    def picture(self, folder, size, tell):
        write_png(str(Path(folder) / "0000.png"), *size, bytes((90, 140, 200)) * (size[0] * size[1]))
        tell("preview", 0)

    def on_cpu(self, folder, check, stage, config):
        if config["engine"] not in ("fine", "own"):
            raise RuntimeError("この試験では、奥行きの処理を使わない")
        self.drawn.append(config)
        self.picture(folder, config.get("drawn") or (1024, 576), stage)

    def standard(self, folder, check, stage, config):
        self.drawn.append(config)
        self.picture(folder, (1024, 576), stage)

    def make(self, density=fine_choice.STANDARD, reference=""):
        self.movie.unlink(missing_ok=True)
        req = Request("カメラが右に動く。夕暮れの海 2秒", None, 1, 8, str(self.movie), size=(640, 360), engine="turbo", density=density,
                      reference=reference)
        ai_movie.generate(req, self.movie, lambda: None, lambda *each: self.told.append(each))
        self.assertTrue(self.movie.stat().st_size)
        return self.drawn


class DrawTest(Case):
    def test_the_picture_before_reaches_the_drawing(self):
        config, = self.make(reference=str(self.before))
        self.assertEqual((config["engine"], config["prompt"]), ("turbo", "夕暮れの海 2秒"))
        self.assertEqual(Path(config["start"]), self.before.resolve())

    def test_a_first_scene_is_drawn_from_the_words(self):
        config, = self.make()
        self.assertNotIn("start", config)

    def test_the_fine_picture_is_not_drawn_in_place_of_the_scene_before(self):
        """「きれいな絵」は、文章からしか描けない。続きの場面を文章から描くと、人と場所が替わる。"""
        self.assertEqual([config["engine"] for config in self.make(fine_choice.FINE)], ["fine"])  # 最初の場面は、今までどおり
        self.drawn.clear()
        self.told.clear()
        config, = self.make(fine_choice.FINE, str(self.before))
        self.assertEqual(config["engine"], "turbo")
        self.assertEqual(Path(config["start"]), self.before.resolve())
        # 使えなかったときの文（取得の案内、止まった理由）は出さない。使える PC で、わざと使っていない。
        # チャットに残る知らせなので、場面の数だけ同じ文が並ばないように、作り始めるときに 1 回だけ伝える（long_movie.plan_note）
        self.assertEqual([detail for title, detail in self.told if title == fine_choice.NAME], [])
        self.assertFalse(ai_movie.fine_resting())

    def test_the_own_model_draws_on_the_picture_before(self):
        model = self.root / "自分の モデル.safetensors"
        model.write_bytes(b"x")
        with patch.object(own_picture, "chosen", return_value=str(model)), patch.object(own_picture, "examine", return_value=("sdxl", "")):
            first, = self.make(own_picture.OWN)
            self.assertNotIn("start", first)
            self.drawn.clear()
            config, = self.make(own_picture.OWN, str(self.before))
        self.assertEqual((config["engine"], config["checkpoint"]), ("own", str(model)))
        self.assertEqual(Path(config["start"]), self.before.resolve())


class WorkerTest(unittest.TestCase):
    """作画の処理（generate_ai.turbo_picture）が、前の絵を元に描くこと。モデルは差し替える。"""

    def pictures(self, refined, size=(1280, 720), **options):
        pipe, notes = MagicMock(), []
        pipe.return_value.images = [MagicMock(size=generate_ai.turbo_size(size))]
        with (patch.dict(sys.modules, {"torch": MagicMock()}), patch.object(generate_ai, "stage", side_effect=lambda *a: notes.append(a)),
              patch.object(generate_ai, "turbo_model", return_value=(pipe, "cpu", None)),
              patch.object(generate_ai, "turbo_enlarger", return_value=None),
              patch.object(generate_ai, "turbo_refine", side_effect=refined) as refine):
            pictures = list(generate_ai.turbo_picture("sea", size, 41, **options))
        return pictures, notes, refine, pipe

    def test_the_picture_is_drawn_on_the_one_before(self):
        before = MagicMock(size=(1280, 720))
        next_one, best = MagicMock(size=(768, 432)), MagicMock(size=(1024, 576))
        pictures, notes, refine, pipe = self.pictures([next_one, best], start=before)
        self.assertEqual(pictures, [next_one, best])
        self.assertEqual(pipe.call_count, 0)  # 文章からの下絵は描かない。描くと、別の人と場所になる
        first, last = refine.call_args_list
        # 文章から描くときの 1 回目の描き直しと同じ寸法で、前の絵を描き直す。仕上げは、今までと同じ
        self.assertIs(first.args[2], before)
        self.assertEqual((first.args[3], first.args[5]), ((768, 432), generate_ai.CHAIN_STEP))
        self.assertIs(last.args[2], next_one)
        self.assertEqual((last.args[3], last.args[5]), ((1024, 576), generate_ai.REFINE_STEP))
        self.assertIn(("AI作画", generate_ai.DRAWING_ON), notes)
        self.assertNotIn(("AI作画", "下絵を描いています"), notes)

    def test_a_small_or_draft_picture_is_drawn_on_in_one_step(self):
        for size, options, shape in (((1280, 720), dict(draft=True), (512, 288)), ((640, 360), {}, (640, 360)), ((320, 180), {}, (512, 288))):
            with self.subTest(size=size, options=options):
                before, next_one = MagicMock(size=size), MagicMock(size=shape)
                pictures, _, refine, pipe = self.pictures([next_one], size, start=before, **options)
                self.assertEqual((pictures, pipe.call_count), ([next_one], 0))
                self.assertEqual([(call.args[2], call.args[3], call.args[5]) for call in refine.call_args_list],
                                 [(before, shape, generate_ai.CHAIN_STEP)])

    def test_a_pc_short_of_memory_still_draws_on(self):
        """描き直しの寸法ではメモリーが足りない PC でも、続きの場面で止めない。文章からの下絵と同じ、いちばん小さい寸法で描く。

        文章から描く最初の場面は、描き直せなくても下絵で先へ進む。続きの場面だけが止まると、その PC では長い動画を作れなくなる。"""
        before, small = MagicMock(size=(1280, 720)), MagicMock(size=(512, 288))
        pictures, notes, refine, pipe = self.pictures([MemoryError("no memory"), small, MemoryError("no memory")], start=before)
        self.assertEqual(pictures, [small])
        self.assertEqual(pipe.call_count, 0)  # 小さく描くときも、文章からは描かない
        self.assertEqual([(call.args[2], call.args[3], call.args[5]) for call in refine.call_args_list],
                         [(before, (768, 432), generate_ai.CHAIN_STEP), (before, (512, 288), generate_ai.CHAIN_STEP),
                          (small, (1024, 576), generate_ai.REFINE_STEP)])
        self.assertTrue(any(title == generate_ai.LOGGED and "MemoryError" in detail for title, detail in notes), notes)
        self.assertIn(("AI作画", generate_ai.REFINE_STOPPED.format(512, 288)), notes)

    def test_a_pc_that_cannot_draw_at_all_tells_why(self):
        """いちばん小さい寸法でも描けないときは、理由を付けて止まる（黙って文章から描くと、人と場所が替わる）。"""
        with self.assertRaisesRegex(MemoryError, "no memory"):
            self.pictures([MemoryError("no memory"), MemoryError("no memory")], start=MagicMock(size=(1280, 720)))

    def test_the_step_keeps_the_place_and_changes_the_event(self):
        """小さいと出来事が替わらず、大きいと人と場所が替わる。実物の絵で比べて決めた範囲から、出ない。"""
        self.assertGreaterEqual(generate_ai.CHAIN_STEP, 550)
        self.assertLessEqual(generate_ai.CHAIN_STEP, 700)

    def test_without_a_picture_before_nothing_changes(self):
        better, best = MagicMock(size=(768, 432)), MagicMock(size=(1024, 576))
        pictures, notes, refine, pipe = self.pictures([better, best])
        self.assertEqual((len(pictures), pipe.call_count), (3, 1))
        self.assertEqual([(call.args[3], call.args[5]) for call in refine.call_args_list],
                         [((768, 432), generate_ai.REDRAW_STEP), ((1024, 576), generate_ai.REFINE_STEP)])
        self.assertIn(("AI作画", "下絵を描いています"), notes)


class EndToEndTest(unittest.TestCase):
    """依頼から動画のファイルまでを、別のプロセスを含めて通す。"""

    # 代役の部品（torch、diffusers）を並べる土台だけを借りる。継ぐと、元の試験をここでもう一度動かすことになる
    setUp = test_ai_worker_e2e.WorkerEndToEndTest.setUp
    make = test_ai_worker_e2e.WorkerEndToEndTest.make
    calls = test_ai_worker_e2e.WorkerEndToEndTest.calls

    def test_the_worker_draws_on_the_last_frame(self):
        stages = self.make("続き", fps=8, size=(1280, 720), engine="turbo", reference=str(self.reference))
        self.assertIn(("AI作画", generate_ai.DRAWING_ON), stages)
        self.assertNotIn(("AI作画", "下絵を描いています"), stages)
        self.assertEqual([call for call in self.calls() if "call" in call], [])  # 文章からの下絵を描いていない

    def test_a_first_scene_still_starts_from_the_words(self):
        stages = self.make("最初", fps=8, size=(1280, 720), engine="turbo")
        self.assertIn(("AI作画", "下絵を描いています"), stages)
        self.assertEqual(len([call for call in self.calls() if "call" in call]), 1)


if __name__ == "__main__":
    unittest.main()
