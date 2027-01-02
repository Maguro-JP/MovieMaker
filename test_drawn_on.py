"""AI 作画の、出来事がいくつかある動画は、どの場面の絵も、最初の場面の絵を見本にして描くこと。

文章だけから描くと、場面が替わるたびに、人と場所と画風が別の物になる。
前の場面の終わりの絵にノイズを足して描き直すと、構図が残って、書いた出来事が絵に出ない（1.8.9 と 1.8.10）。
最初の場面の絵と並べて描き、そちらの人と場所と画風だけを写せば、出来事が替わっても、同じ動画のまま続く。
"""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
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
    def test_only_the_scene_asked_for_is_made_again(self):
        """どの場面も、最初の場面の絵を見本にして描く。1 つを替えても、ほかの場面は合ったまま。"""
        self.assertFalse(long_movie.goes_on(request()))
        again = long_movie.redo(request(), "a.mp4", 2)
        self.assertIn("2 場面目だけを作り直します", long_movie.plan_note(again))
        self.assertIn("ほかの場面は、そのまま使います", scene_redo.note(request()))

    def test_the_scenes_turned_from_the_picture_are_made_again_with_it(self):
        """同じ出来事が続く場面は、前の場面の絵を折り返して作ってある。元の絵を替えたら、折り返しも替える。"""
        cats = request("猫が歩く。犬が走る", 20)
        self.assertEqual([text for text, _ in long_movie.parts_of(cats)], ["猫が歩く", "猫が歩く", "犬が走る", "犬が走る"])
        for at, told in ((1, "1〜2 場面目を作り直します"), (2, "2 場面目だけを作り直します"), (3, "3 場面目から後ろを作り直します"),
                         (4, "4 場面目だけを作り直します")):
            self.assertIn(told, long_movie.plan_note(long_movie.redo(cats, "a.mp4", at)))

    def test_the_plan_tells_how_the_pictures_stay_the_same(self):
        told = long_movie.plan_note(request())
        self.assertIn(long_movie.SAME, told)
        self.assertIn("最初の場面の絵を見本に", told)
        # 出来事が 1 つの長い動画は、同じ絵のまま続く。見本が要らないので、伝えない
        self.assertNotIn(long_movie.SAME, long_movie.plan_note(request("猫が歩く", 18)))
        # ほかの生成モデルの文には、出さない
        for engine in ("wan", "wan14", "wan22"):
            self.assertNotIn(long_movie.SAME, long_movie.plan_note(replace(request(), engine=engine)), engine)

    def test_scenes_of_the_former_ways_are_not_mixed_in(self):
        """前の版で途中まで作った場面（文章だけの絵と、描き継いだ絵）を、見本のある場面の間に混ぜない。"""
        parts = long_movie.parts_of(request())
        with tempfile.TemporaryDirectory() as root, patch.object(long_movie, "system_temp", return_value=root), \
                patch.object(long_movie, "ready_work_folder", return_value=root):
            now = long_movie._keep(request(), parts)
            with patch.object(long_movie, "SAME_LOOK", ()):
                words_only = long_movie._keep(request(), parts)
        self.assertNotEqual(now.name, words_only.name)
        # 1.8.10 が、この依頼の場面を置いた所の名前
        marks = {name: value for name, value in vars(request()).items() if name != "destination" and (value or name not in
                                                                                                    ("parts", "redo", "made_from", "sample"))}
        marks.update(look=long_movie.style(request()), drawn_on=True)
        former = sha256(json.dumps([marks, parts], ensure_ascii=False, default=str, sort_keys=True).encode()).hexdigest()[:8]
        self.assertNotEqual(now.name, f"moviemaker-long-{former}")

    def test_a_movie_of_one_event_goes_on_where_it_stopped_before_the_update(self):
        """出来事が 1 つの動画は、作り方が変わっていない。前の版で途中まで作った場面から続けられる。"""
        cat = request("猫が歩く", 18)
        marks = {name: value for name, value in vars(cat).items() if name != "destination" and (value or name not in
                                                                                             ("parts", "redo", "made_from", "sample"))}
        marks.update(look=long_movie.style(cat), drawn_on=True)
        former = sha256(json.dumps([marks, long_movie.parts_of(cat)], ensure_ascii=False, default=str, sort_keys=True).encode()).hexdigest()[:8]
        with tempfile.TemporaryDirectory() as root, patch.object(long_movie, "system_temp", return_value=root), \
                patch.object(long_movie, "ready_work_folder", return_value=root):
            self.assertEqual(long_movie._keep(cat, long_movie.parts_of(cat)).name, f"moviemaker-long-{former}")


class MakeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(long_movie, "system_temp", return_value=str(self.root)))
        self.enterContext(patch.object(long_movie, "ready_work_folder", return_value=str(self.root)))
        self.made = []

        def generate(req, destination, check, stage, preview=None):
            self.made.append(SimpleNamespace(engine=req.engine, prompt=req.prompt.split("、")[0], whole=req.prompt, seconds=req.seconds,
                                             seed=req.seed, reference=req.reference, sample=req.sample))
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

    def again(self, request, at, text="", name="b.mp4"):
        """at 番目の場面を作り直し、その間に描いた場面を返す。"""
        self.made.clear()
        self.last = replace(long_movie.redo(request, request.destination, at, text), destination=str(self.root / name))
        path, error, _ = self.run_job(self.last)
        self.assertEqual(error, "")
        self.assertEqual(self.frames(path), request.seconds * 16)
        return self.made

    def test_every_picture_has_the_first_scene_as_its_sample(self):
        path, error, stopped = self.run_job()
        self.assertEqual((error, stopped), ("", False))
        self.assertEqual([scene.prompt for scene in self.made], ["侍が歩く", "敵が現れて戦う", "侍が夕日へ歩いていく"])
        self.assertEqual([scene.engine for scene in self.made], ["turbo"] * 3)
        self.assertEqual({scene.sample for scene in self.made}, {("侍が歩く、実写風", self.request.seed)})
        self.assertEqual(self.made[0].whole, "侍が歩く、実写風", "見本の文は、最初の場面を描く文と同じです。")
        self.assertEqual({scene.reference for scene in self.made}, {""}, "前の場面の絵は渡しません。構図が残って、出来事が出なくなります。")
        self.assertEqual(self.frames(path), 12 * 16)
        self.assertEqual([item.name for item in self.root.iterdir()], ["out.mp4"])  # 作業用の物を残さない

    def test_the_pictures_start_from_the_same_noise(self):
        """場面ごとに違うノイズから描くと、構図ごと別の絵になって、人と場所も替わる。"""
        self.assertEqual(self.run_job()[1], "")
        self.assertEqual([scene.seed for scene in self.made], [self.request.seed] * 3)

    def test_the_same_event_coming_back_is_another_picture(self):
        """同じ出来事に戻る場面を、前と同じ絵にしない。"""
        wanted = replace(self.request, parts=(("猫が歩く", 4), ("犬が走る", 4), ("猫が歩く", 4)))
        self.assertEqual(self.run_job(wanted)[1], "")
        first, second, third = self.made
        self.assertEqual(first.seed, second.seed)
        self.assertNotEqual(first.seed, third.seed)
        self.assertEqual(third.sample, first.sample)

    def test_a_movie_of_one_event_is_drawn_once(self):
        """出来事が 1 つなら、今までどおり、同じ絵のままカメラを折り返して続ける。"""
        path, error, _ = self.run_job(replace(self.request, prompt="猫が歩く", seconds=18))
        self.assertEqual(error, "")
        self.assertEqual([(scene.prompt, scene.sample) for scene in self.made], [("猫が歩く", ())])
        self.assertEqual(self.frames(path), 18 * 16)

    def test_an_event_after_a_turned_scene_is_drawn_from_the_sample(self):
        """同じ出来事が続く場面（同じ絵の折り返し）の次の出来事も、折り返した絵ではなく、最初の場面の絵を見本にして描く。"""
        wanted = replace(self.request, prompt="猫が歩く。犬が走る", seconds=20)
        texts = [text for text, _ in long_movie.parts_of(wanted)]
        self.assertGreater(next(at for at, text in enumerate(texts) if text != texts[0]), 1, texts)  # この指示では、同じ出来事が 2 場面続く
        self.assertEqual(self.run_job(wanted)[1], "")
        sample = ("猫が歩く、実写風", wanted.seed)
        self.assertEqual([(scene.prompt, scene.sample, scene.reference) for scene in self.made], [("猫が歩く", sample, ""), ("犬が走る", sample, "")])

    def test_making_a_turned_scene_again_draws_it_anew(self):
        """折り返しの場面を「作り直して」と言われたら、折り返し直さない（同じ映像がもう一度できるだけで、頼んだ人には何も変わらない）。"""
        wanted = replace(self.request, prompt="猫が歩く。犬が走る", seconds=20)
        self.assertEqual(self.run_job(wanted)[1], "")
        self.assertEqual([scene.prompt for scene in self.made], ["猫が歩く", "犬が走る"])
        sample = self.made[0].sample
        scene, = self.again(wanted, 2)  # 犬の場面は、そのまま使う
        self.assertEqual((scene.prompt, scene.sample), ("猫が歩く", sample))
        self.assertNotEqual(scene.seed, wanted.seed)

    def test_making_a_scene_again_keeps_the_others(self):
        self.assertEqual(self.run_job()[1], "")
        sample = self.made[0].sample
        scene, = self.again(self.request, 2, "敵が逃げる")
        self.assertEqual((scene.prompt, scene.sample, scene.reference), ("敵が逃げる", sample, ""))
        self.assertNotEqual(scene.seed, self.request.seed)  # 前と同じ絵を描かない

    def test_a_turned_scene_follows_the_picture_made_again(self):
        """元の絵だけを替えて、その折り返しを前の絵のまま残すと、同じ出来事の途中で絵が替わる。"""
        wanted = replace(self.request, prompt="猫が歩く。犬が走る", seconds=20)
        self.assertEqual(self.run_job(wanted)[1], "")
        scene, = self.again(wanted, 1)
        self.assertEqual(scene.prompt, "猫が歩く")

        def color(at):
            done = ffmpeg_run(["-nostdin", "-v", "error", "-ss", str(at), "-i", self.last.destination, "-frames:v", "1", "-vf", "scale=1:1",
                               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, timeout=60)
            return max(range(3), key=lambda part: done.stdout[part])
        self.assertEqual(color(2), color(7), "1 場面目と 2 場面目は、同じ絵です。")
        self.assertNotEqual(color(2), color(12))

    def test_the_first_scene_made_again_keeps_the_look_of_the_movie(self):
        """1 場面目を替えても、見本は替えない。替えると、そのまま使うほかの場面と、人と場所が合わなくなる。"""
        self.assertEqual(self.run_job()[1], "")
        sample = self.made[0].sample
        scene, = self.again(self.request, 1, "侍が座る")
        self.assertEqual((scene.prompt, scene.sample), ("侍が座る", sample))
        self.assertNotEqual(scene.seed, self.request.seed)
        # そのあとに別の場面を作り直しても、見本は、最初に作ったときのまま
        made = long_movie.settled(self.last)
        scene, = self.again(made, 3, name="c.mp4")
        self.assertEqual((scene.prompt, scene.sample), ("侍が夕日へ歩いていく", sample))

    def test_other_models_have_no_sample(self):
        """AI 作画の動画を作り直したあとに、生成モデルを替えても、使わない見本を渡さない。"""
        made = long_movie.settled(long_movie.redo(self.request, "a.mp4", 2))
        self.assertTrue(long_movie.sample_of(made))
        for engine in ("wan", "wan14", "wan22"):
            self.assertEqual(long_movie.sample_of(replace(made, engine=engine)), (), engine)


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

    def make(self, density=fine_choice.STANDARD, **more):
        self.movie.unlink(missing_ok=True)
        req = Request("カメラが右に動く。夕暮れの海 2秒", None, 1, 8, str(self.movie), size=(640, 360), engine="turbo", density=density, **more)
        ai_movie.generate(req, self.movie, lambda: None, lambda *each: self.told.append(each))
        self.assertTrue(self.movie.stat().st_size)
        return self.drawn


class DrawTest(Case):
    def test_the_sample_reaches_the_drawing(self):
        config, = self.make(sample=("カメラが左に動く。朝の砂浜", 7))
        self.assertEqual((config["engine"], config["prompt"], config["seed"]), ("turbo", "夕暮れの海 2秒", 41))
        self.assertEqual((config["look"], config["look_seed"]), ("朝の砂浜", 7), "カメラの言葉は、見本の絵の指示にも入れません。")

    def test_the_scene_that_is_the_sample_is_drawn_as_before(self):
        """最初の場面は、見本その物。並べて描いても同じ絵になるので、1 枚だけを描く。"""
        for sample in ((), ("カメラが左に動く。夕暮れの海 2秒", 41)):
            self.drawn.clear()
            config, = self.make(sample=sample)
            self.assertNotIn("look", config, sample)
        self.drawn.clear()
        self.assertIn("look", self.make(sample=("夕暮れの海 2秒", 7))[0], "シードを替えた作り直しは、見本と別の絵です。")

    def test_a_picture_is_never_passed_to_the_drawing(self):
        """前の場面の絵を元に描くと、構図が残って、書いた出来事が絵に出ない。"""
        config, = self.make(reference=str(self.before), sample=("朝の砂浜", 7))
        self.assertNotIn("start", config)

    def test_the_own_model_draws_with_the_sample(self):
        model = self.root / "自分の モデル.safetensors"
        model.write_bytes(b"x")
        with patch.object(own_picture, "chosen", return_value=str(model)), patch.object(own_picture, "examine", return_value=("sdxl", "")):
            first, = self.make(own_picture.OWN)
            self.assertNotIn("look", first)
            self.drawn.clear()
            config, = self.make(own_picture.OWN, sample=("朝の砂浜", 7))
        self.assertEqual((config["engine"], config["checkpoint"]), ("own", str(model)))
        self.assertEqual((config["look"], config["look_seed"]), ("朝の砂浜", 7))


class WorkerTest(unittest.TestCase):
    """作画の処理（generate_ai.turbo_picture）が、見本を見ながら描くこと。モデルは差し替える。"""

    def pictures(self, refined, size=(1280, 720), **options):
        pipe, notes, torch, self.order = MagicMock(), [], MagicMock(), []
        pipe.encode_prompt.side_effect = lambda words, *_: (words,)

        def draw(**told):
            self.order.append(("描く", told["prompt_embeds"], told.get("output_type")))
            return SimpleNamespace(images=[SimpleNamespace(size=(told["width"], told["height"]), of=told["prompt_embeds"])])
        pipe.side_effect = draw
        torch.Generator.side_effect = lambda device: SimpleNamespace(manual_seed=lambda seed: seed)
        torch.randn.side_effect = lambda shape, generator, device, dtype: Noise({generator: 1.})

        @contextmanager
        def same_look(unet):
            self.assertIs(unet, pipe.unet)
            yield lambda turn: self.order.append(("見本", turn))
            self.order.append(("終わり",))
        with (patch.dict(sys.modules, {"torch": torch}), patch.object(generate_ai, "stage", side_effect=lambda *a: notes.append(a)),
              patch.object(generate_ai, "turbo_model", return_value=(pipe, "cpu", None)),
              patch.object(generate_ai, "turbo_enlarger", return_value=None), patch.object(own_picture, "same_look", same_look),
              patch.object(generate_ai, "turbo_refine", side_effect=refined) as refine):
            pictures = list(generate_ai.turbo_picture("a cat runs", size, 41, **options))
        return pictures, notes, refine, pipe

    def test_the_picture_is_drawn_while_looking_at_the_sample(self):
        better, best = MagicMock(size=(768, 432)), MagicMock(size=(1024, 576))
        pictures, notes, refine, pipe = self.pictures([better, best], look=("a cat sleeps", 41))
        self.assertEqual(self.order, [("見本", True), ("描く", "a cat sleeps", "latent"), ("見本", False), ("描く", "a cat runs", None), ("終わり",)])
        drawn = pictures[0]
        self.assertEqual((drawn.of, pictures[1:]), ("a cat runs", [better, best]))  # 見本は、動画に使わない
        self.assertEqual([call.kwargs["latents"] for call in pipe.call_args_list], [{41: 1.}] * 2, "見本と同じノイズから描きます。")
        self.assertEqual([(call.args[1], call.args[2], call.args[3], call.args[5]) for call in refine.call_args_list],
                         [("a cat runs", drawn, (768, 432), generate_ai.REDRAW_STEP), ("a cat runs", better, (1024, 576), generate_ai.REFINE_STEP)])
        self.assertIn(("AI作画", generate_ai.DRAWING_LIKE), notes)
        self.assertNotIn(("AI作画", "下絵を描いています"), notes)

    def test_making_a_scene_again_changes_only_a_part_of_the_noise(self):
        """全部を替えると、構図ごと別の絵になって、人と場所も替わる。"""
        _, _, _, pipe = self.pictures([MagicMock(size=(1024, 576))] * 2, look=("a cat sleeps", 7))
        sample, own = (call.kwargs["latents"] for call in pipe.call_args_list)
        self.assertEqual(sample, {7: 1.})
        self.assertEqual(set(own), {7, 41})
        self.assertAlmostEqual(own[7] ** 2 + own[41] ** 2, 1, msg="ノイズの強さは、変えません。")
        self.assertTrue(.3 <= own[41] <= .7, own)

    def test_the_sample_is_shown_only_where_the_look_is_decided(self):
        """前半の層にも見せると、構図が見本に引かれる。描き終えたら、層を元に戻す。"""
        names = ("down_blocks.0.attentions.0.transformer_blocks.0.attn1", "mid_block.attentions.0.transformer_blocks.0.attn1",
                 "up_blocks.1.attentions.0.transformer_blocks.0.attn1", "up_blocks.1.attentions.0.transformer_blocks.0.attn2")
        layers = {name: MagicMock() for name in names}
        with patch.dict(sys.modules, {"torch": MagicMock()}), own_picture.same_look(SimpleNamespace(named_modules=lambda: list(layers.items()))):
            for name, layer in layers.items():
                self.assertEqual(layer.register_forward_pre_hook.call_count, int(name.startswith("up_blocks") and name.endswith("attn1")), name)
        for layer in layers.values():
            self.assertEqual(layer.register_forward_pre_hook.return_value.remove.call_count, layer.register_forward_pre_hook.call_count)

    def test_the_picture_sees_its_own_points_and_those_of_the_sample(self):
        hooks, layer = [], MagicMock()
        layer.register_forward_pre_hook.side_effect = lambda hook, with_kwargs: hooks.append(hook) or MagicMock()
        unet = SimpleNamespace(named_modules=lambda: [("up_blocks.1.x.attn1", layer)])
        torch = SimpleNamespace(cat=lambda parts, axis: ["+".join(parts), axis])
        with patch.dict(sys.modules, {"torch": torch}), own_picture.same_look(unet) as showing:
            share, = hooks
            self.assertIsNone(share(layer, ("絵だけ",), {}), "見本を見せる前は、何も変えません。")
            showing(True)
            self.assertIsNone(share(layer, ("見本",), {}), "見本は、1 枚だけで描いたときと同じ絵になります。")
            showing(False)
            self.assertEqual(share(layer, ("絵",), {"attention_mask": None}), (("絵",), {"attention_mask": None, "encoder_hidden_states": ["絵+見本", 1]}))
            self.assertIsNone(share(layer, ("次の絵",), {}), "使い終えた見本の点で、メモリーをふさぎません。")

    def test_the_room_over_the_head_is_kept_for_each_picture(self):
        """頭の上を空ける工夫は、その指示の絵だけに効かせる。"""
        for look, plain in (("a storm", [None, generate_ai.HEADROOM_PROMPT]), ("a cat runs", [generate_ai.HEADROOM_PROMPT] * 2)):
            with patch.object(generate_ai, "headroom") as room:
                self.pictures([MagicMock(size=(1024, 576))] * 2, look=(look, 41))
            self.assertEqual([call.args[1] for call in room.call_args_list], plain)

    def test_without_a_sample_nothing_changes(self):
        better, best = MagicMock(size=(768, 432)), MagicMock(size=(1024, 576))
        pictures, notes, refine, pipe = self.pictures([better, best])
        self.assertEqual(self.order, [("描く", "a cat runs", None)])
        self.assertEqual(pictures[1:], [better, best])
        self.assertEqual(pipe.call_args.kwargs["latents"], {41: 1.})
        self.assertEqual([(call.args[3], call.args[5]) for call in refine.call_args_list],
                         [((768, 432), generate_ai.REDRAW_STEP), ((1024, 576), generate_ai.REFINE_STEP)])
        self.assertIn(("AI作画", "下絵を描いています"), notes)


class Noise(dict):
    """ノイズの代役。シードごとの割合を持つ。"""

    def __mul__(self, by):
        return Noise({seed: part * by for seed, part in self.items()})

    __rmul__ = __mul__

    def __add__(self, other):
        return Noise({seed: self.get(seed, 0) + other.get(seed, 0) for seed in {*self, *other}})


class EndToEndTest(unittest.TestCase):
    """依頼から動画のファイルまでを、別のプロセスを含めて通す。"""

    # 代役の部品（torch、diffusers）を並べる土台だけを借りる。継ぐと、元の試験をここでもう一度動かすことになる
    setUp = test_ai_worker_e2e.WorkerEndToEndTest.setUp
    make = test_ai_worker_e2e.WorkerEndToEndTest.make
    calls = test_ai_worker_e2e.WorkerEndToEndTest.calls

    def test_the_worker_draws_beside_the_sample(self):
        stages = self.make("続き", fps=8, size=(1280, 720), engine="turbo", sample=("朝の砂浜", 41))
        self.assertIn(("AI作画", generate_ai.DRAWING_LIKE), stages)
        self.assertEqual(len([call for call in self.calls() if "call" in call]), 2)  # 見本の下絵と、この場面の下絵
        told = [text for name, text in stages if name == "英訳"]
        self.assertEqual((len(told), told[-1]), (2, "sea sea, sunset"), "画面に残る英訳は、この場面の物にします。")

    def test_a_first_scene_still_starts_from_the_words(self):
        stages = self.make("最初", fps=8, size=(1280, 720), engine="turbo", prompt="朝の砂浜", seed=41, sample=("朝の砂浜", 41))
        self.assertIn(("AI作画", "下絵を描いています"), stages)
        self.assertEqual(len([call for call in self.calls() if "call" in call]), 1)


if __name__ == "__main__":
    unittest.main()
