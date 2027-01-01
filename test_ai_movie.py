"""AI 動画の画面、生成と書き出しの境界を検査する。"""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from dataclasses import replace
from urllib.error import URLError
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from moviemaker.desktop import create_application
    from moviemaker.instruction import Instructions, InstructionJob, Request
    from PySide6.QtWidgets import QFileDialog
except ModuleNotFoundError as exc:
    if not exc.name.startswith("PySide6"):
        raise
    Instructions = None

from moviemaker import ai_movie
from moviemaker.ai_movie import frame_count, generate
from moviemaker.generate_ai import translate


class GenerationOptionsTest(unittest.TestCase):
    def test_english_does_not_load_translation_model(self):
        self.assertEqual(translate("A river"), "A river")

    def test_wan_frame_counts_and_invalid_engine(self):
        for seconds in range(1, 11):
            self.assertEqual(frame_count("wan", seconds) % 4, 1)
        with self.assertRaises(ValueError):
            frame_count("unknown", 1)

    def test_turbo_drawing_size(self):
        from moviemaker.generate_ai import turbo_size
        self.assertEqual(turbo_size((1280, 720)), (512, 288))
        self.assertEqual(turbo_size((1080, 1080)), (512, 512))
        self.assertEqual(turbo_size((720, 1280)), (288, 512))

    def test_turbo_worker_draws_at_displayed_size(self):
        # 画面に出す寸法と、ワーカーがモデルに渡す寸法が食い違わないことを確かめる。
        from moviemaker import generate_ai
        for draft in (False, True):
            pipe = MagicMock()
            with (patch.dict(sys.modules, {"torch": MagicMock()}), patch.object(generate_ai, "stage"),
                  # 本物を呼ぶと、試験のたびに超解像モデルを取りに行き、リポジトリの直下にフォルダーが残る。
                  patch.object(generate_ai, "turbo_enlarger", return_value=None), patch.object(generate_ai, "turbo_refine"),
                  patch.object(generate_ai, "turbo_model", return_value=(pipe, "cpu", None))):
                list(generate_ai.turbo_picture("sea", [1920, 1080], 41, draft))
            args = pipe.call_args_list[0].kwargs  # 初めに描く下絵
            self.assertEqual((args["width"], args["height"]), generate_ai.turbo_size((1920, 1080)))

    def test_the_top_of_a_picture_with_a_head_reads_a_plain_background(self):
        # 絵の上端でも「人」の語を読ませると、頭が画面の外へ出た絵になる。描く間だけ、上端の行の読む指示を替える。
        from moviemaker import generate_ai

        class Row(list):
            """1 行 1 画素の出力の代わり。torch の無い所でも、混ぜ方を確かめる。"""
            device = dtype = None
            shape = property(lambda self: (1, len(self), 1))
            reshape = lambda self, *_: self
            __add__ = lambda self, other: Row(a + b for a, b in zip(self, other))
            __sub__ = lambda self, other: Row(a - b for a, b in zip(self, other))
            __mul__ = lambda self, other: Row(a * b for a, b in zip(self, other))

        class Attention:
            hooks = ()

            def forward(self, hidden, encoder_hidden_states=None):
                return Row([{"指示": 1.0, "無地": 0.0}[encoder_hidden_states]] * hidden)

            def register_forward_hook(self, hook, with_kwargs):
                self.hooks = (hook,)
                return MagicMock(remove=lambda: setattr(self, "hooks", ()))

            def __call__(self, *args, **kwargs):
                output = self.forward(*args, **kwargs)
                for hook in self.hooks:
                    output = hook(self, args, kwargs, output)
                return output

        def drawn(prompt, size):
            cross, own, seen = Attention(), Attention(), []
            width, height = generate_ai.turbo_size(size)
            pipe = MagicMock()
            pipe.unet.named_modules.return_value = [("mid.attn1", own), ("mid.attn2", cross)]
            pipe.encode_prompt.side_effect = lambda text, *_: ("無地" if text == generate_ai.HEADROOM_PROMPT else "指示",)

            def draw(**_):
                seen.extend((cross(pixels, encoder_hidden_states="指示"), len(own.hooks))
                            for pixels in (width * height // 64, 7))
                return MagicMock()
            pipe.side_effect = draw
            torch = MagicMock(tensor=lambda values, **_: Row(values))
            with (patch.dict(sys.modules, {"torch": torch}), patch.object(generate_ai, "stage"),
                  patch.object(generate_ai, "turbo_enlarger", return_value=None), patch.object(generate_ai, "turbo_refine"),
                  patch.object(generate_ai, "turbo_model", return_value=(pipe, "cpu", None))):
                list(generate_ai.turbo_picture(prompt, size, 41))
            self.assertEqual(cross.hooks, ())  # 描き直しや次の作成に残さない
            self.assertEqual((len(seen), {hooks for _, hooks in seen}), (2, {0}))
            self.assertEqual(seen[1][0], [1.0] * 7)  # 縦横の分からない大きさには触らない
            return seen[0][0], width // 8

        for size in ([1280, 720], [720, 1280], [1080, 1080]):
            pixels, columns = drawn("A man standing in a suit", size)
            rows = [pixels[at:at + columns] for at in range(0, len(pixels), columns)]
            self.assertTrue(all(len(set(row)) == 1 for row in rows))
            levels = [row[0] for row in rows]
            self.assertEqual(levels, sorted(levels))
            self.assertEqual((levels[0], levels[len(levels) // 2], levels[-1]), (1 - generate_ai.HEADROOM_AMOUNT, 1.0, 1.0))
            self.assertLess(levels.count(1.0), len(levels) * .9)
            self.assertGreater(levels.count(1.0), len(levels) * .7)
        # 風景の空は、頼まれたとおりに描く
        for scenery in ("Mt. Fuji at dawn", "A rainbow over the city", "A manhole on the street"):
            self.assertEqual(set(drawn(scenery, [1280, 720])[0]), {1.0})
        # 上端に見せる物がある場面と、どんな場面か読み切れない指示も、頼まれたとおりに描く
        for scene in ("A boy is looking up at the fireworks in the night sky", "Singers on stage", "Robots in a spaceship"):
            self.assertEqual(set(drawn(scene, [1280, 720])[0]), {1.0})

    def test_only_plain_or_open_daytime_scenes_leave_room_above_the_head(self):
        # 上端で別の語を読むと、夜空や天井やゴールの代わりに、茶色のむらが出る。使う場面を、知っている語だけの指示に限る。
        from moviemaker.generate_ai import wants_headroom
        for prompt in ("A man standing in a suit", "A boy with a sword", "A girl with a smile", "The giraffe stands on the grass",
                       "The white horse on the grass", "A soccer player kicks a ball", "A boy playing soccer",
                       "A dog running through the park", "The woman playing the guitar",
                       "Cows that eat grass on the ranch", "A dog that runs on the beach.", "The boy's dog is sitting on a bench"):
            self.assertTrue(wants_headroom(prompt), prompt)
        for prompt in (
                # 夜、暗い場所、空に見せる物
                "A boy is looking up at the fireworks in the night sky", "A couple standing under the starry sky",
                "The wolf that barks on the full moon night", "Witch flying in the night in a broom", "A man who looks up at Aurora",
                "Cats that walk in the streets at night", "A man exploring a cave", "A man walking on the beach at sunset",
                "A dog running in the dark", "A dog in the park at midnight", "A dog running under the rainbow",
                # 屋内
                "Singers on stage", "Robots in a spaceship", "A child looking up at the big whale shark at the aquarium",
                "The basketball player does a dash", "Students reading books in the library", "My grandfather cooks in the kitchen",
                "A boy playing soccer in the gym", "A man standing in a room", "The girl who sings in karaoke",
                # 頭の上の物
                "The boy who shoots under basketball goal", "A girl has a red balloon", "A boy is flying kites in the blue sky",
                "The girl standing apart from her umbrella", "The woman in clothes who dances under the cherry blossoms",
                # 上に旗が立つ絵、上端のむらが目に付く無地の壁
                "Knights on horses", "The woman standing before the white wall",
                # 人のいない絵、頭の無い絵
                "A quiet beach without people", "A beach with no people", "Snowy snow View with snowmen", "A park", "",
                # 知らない語、英語でない語
                "A man standing in a zorbium", "A man standing in 渋谷", "A man, café", "A man standing in a 3D world"):
            self.assertFalse(wants_headroom(prompt), prompt)

    def test_one_picture_is_drawn_for_the_whole_movie(self):
        """何枚も描いてつなぐと、間で形が溶ける。長さを変えても、描くのは 1 枚だけにする。"""
        self.assertEqual([frame_count("turbo", seconds) for seconds in (1, 3, 10)], [1, 1, 1])

    def test_refined_size_keeps_the_shape_and_the_limit(self):
        from moviemaker.generate_ai import REFINE_AREA, turbo_refined_size, turbo_size
        self.assertEqual(turbo_refined_size((1280, 720)), (1024, 576))
        self.assertEqual(turbo_refined_size((1920, 1080)), (1024, 576))
        self.assertEqual(turbo_refined_size((720, 1280)), (576, 1024))
        self.assertEqual(turbo_refined_size((1080, 1080)), (768, 768))
        self.assertEqual(turbo_refined_size((640, 360)), (640, 360))
        for size in ((1280, 720), (1080, 1080), (1080, 1920), (320, 320), (512, 512)):
            self.assertEqual(turbo_refined_size(size, draft=True), turbo_size(size))
            width, height = turbo_refined_size(size)
            self.assertEqual((width % 8, height % 8), (0, 0))
            self.assertLessEqual(width * height, REFINE_AREA)
        self.assertEqual(turbo_refined_size((320, 320)), turbo_size((320, 320)))

    def test_refining_keeps_the_colors_and_the_new_detail(self):
        from PIL import Image, ImageDraw
        from moviemaker.generate_ai import keep_colors
        original = Image.new("RGB", (512, 288), (200, 60, 40))
        paler = Image.new("RGB", (512, 288), (170, 90, 80))
        ImageDraw.Draw(paler).line((256, 0, 256, 288), fill=(20, 20, 20))
        fixed = keep_colors(paler, original)
        self.assertEqual(fixed.getpixel((40, 144)), (200, 60, 40))
        self.assertLess(fixed.getpixel((256, 144))[0], 60)

    def test_only_the_last_redraw_sharpens_the_edges(self):
        """仕上げの描き直しは、線と毛並みを軽く立てる。途中の描き直しで立てると、次の描き直しで線が荒れる。"""
        from PIL import Image, ImageFilter
        from moviemaker import generate_ai
        size = (256, 144)
        drawn = Image.new("RGB", size, (90, 90, 90))
        drawn.paste((160, 160, 160), (128, 0, 256, 144))
        drawn = drawn.filter(ImageFilter.GaussianBlur(1.5))
        pipe = MagicMock()
        pipe.image_processor.postprocess.return_value = [drawn]
        def steepest(step):
            image = generate_ai.turbo_refine(pipe, MagicMock(), drawn, size, MagicMock(), step).convert("L")
            row = [image.getpixel((x, 72)) for x in range(100, 156)]
            return max(b - a for a, b in zip(row, row[1:]))
        plain = steepest(generate_ai.REDRAW_STEP)
        self.assertGreater(steepest(generate_ai.REFINE_STEP), plain * 1.1)

    def _pictures(self, refined, enlarge=None, size=(1280, 720), device="cpu", **options):
        """下絵（"small"）と描き直し（refined の結果）を差し替えて、出てくる絵と知らせを返す。"""
        from moviemaker import generate_ai
        pipe, notes, small = MagicMock(), [], MagicMock(size=generate_ai.turbo_size(size))
        pipe.return_value.images = [small]
        with (patch.dict(sys.modules, {"torch": MagicMock()}), patch.object(generate_ai, "stage", side_effect=lambda *a: notes.append(a)),
              patch.object(generate_ai, "turbo_model", return_value=(pipe, device, None)),
              patch.object(generate_ai, "turbo_enlarger", return_value=enlarge) as self.enlarger,
              patch.object(generate_ai, "turbo_refine", side_effect=refined) as refine):
            pictures = list(generate_ai.turbo_picture("sea", size, 41, **options))
        self.assertIs(pictures[0], small)
        self.assertEqual(pipe.call_count, 1)
        return pictures[1:], notes, refine

    def test_the_picture_is_redrawn_in_two_steps_on_any_pc(self):
        """GPU の無い PC でも、小さい下絵の構図のまま、形と細部を描き直す。"""
        from moviemaker.generate_ai import REDRAW_STEP, REFINE_STEP
        better, best = MagicMock(size=(768, 432)), MagicMock(size=(1024, 576))
        for device in ("cpu", "cuda"):
            pictures, _, refine = self._pictures([better, best], device=device)
            self.assertEqual(pictures, [better, best])
            self.assertEqual([(call.args[3], call.args[5]) for call in refine.call_args_list],
                             [((768, 432), REDRAW_STEP), ((1024, 576), REFINE_STEP)])
            self.enlarger.assert_not_called()
        pictures, _, refine = self._pictures([], draft=True)
        self.assertEqual((pictures, refine.call_count), ([], 0))

    def test_redrawing_never_shrinks_the_first_drawing(self):
        from moviemaker.generate_ai import redraws, turbo_refined_size, turbo_size
        for size in ((1280, 720), (720, 1280), (1080, 1080), (1920, 1080), (640, 360), (360, 640), (512, 768), (320, 320)):
            small, large = turbo_size(size), turbo_refined_size(size)
            shapes = [shape for shape, _ in redraws(small, large)]
            self.assertEqual(shapes[-1:], [] if small == large else [large])
            for before, after in zip([small, *shapes], shapes):
                self.assertGreater(after[0] * after[1], before[0] * before[1], (size, before, after))

    def test_without_enough_memory_the_last_good_picture_is_used(self):
        better = MagicMock(size=(768, 432))
        for error in (type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory"), ArithmeticError("nan"),
                      MemoryError(), ValueError("別の失敗")):
            for results, left in (([error], []), ([better, error], [better])):
                pictures, notes, refine = self._pictures(results)
                self.assertEqual((pictures, refine.call_count), (left, len(results)))
                self.assertEqual(len([note for title, note in notes if title == "AI作画" and "描き直せない" in note]), 1)
                # 英語の理由は、画面でなくログに残す
                self.assertEqual([title for title, note in notes if type(error).__name__ in note], ["logged"])

    def test_a_picture_that_cannot_be_redrawn_is_enlarged_by_the_sharp_model(self):
        sharp, better = (lambda image, size: (image, size)), MagicMock(size=(768, 432))
        for results in ([MemoryError()], [better, MemoryError()]):
            pictures, _, _ = self._pictures(results, sharp)
            self.assertEqual(pictures[-1][1], (1024, 576))
        self.assertIs(pictures[-1][0], better)
        # 下書きは速さを優先し、描き直せたときは要らないので、モデルを取りに行かない。
        self._pictures([], sharp, draft=True)
        self.enlarger.assert_not_called()

    def test_a_broken_enlarger_does_not_stop_the_movie(self):
        pictures, notes, _ = self._pictures([MemoryError()], MagicMock(side_effect=RuntimeError("壊れた")))
        self.assertEqual(pictures, [])
        self.assertEqual(len([note for title, note in notes if title == "AI作画" and "超解像モデル" in note]), 1)

    def test_a_missing_model_is_told_and_does_not_stop_the_movie(self):
        from moviemaker import generate_ai
        notes = []
        with (patch("moviemaker.portrait.enlarger", side_effect=OSError("offline")), patch.dict(sys.modules, {"portrait": None}),
              patch.object(generate_ai, "stage", side_effect=lambda *a: notes.append(a[1]))):
            self.assertIsNone(generate_ai.turbo_enlarger((512, 288)))
        self.assertIn("512×288 の絵をそのまま拡大", notes[-1])



@unittest.skipUnless(Instructions, "PySide6 required")
class FirstPictureTest(unittest.TestCase):
    """資料絵を選んでいない依頼は、文章から最初の絵を 1 枚描いて、その絵から動画にする。"""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.request = Request("猫が草原を歩く、ゆっくりズームイン", None, 4, 16, str(self.root / "out.mp4"), size=(832, 480), engine="wan22", seed=7)

    def test_the_picture_is_drawn_from_the_words(self):
        drawn = []

        def draw(folder, check, stage, config):
            drawn.append(config)
            (Path(folder) / "0001.png").write_bytes(b"picture")
        with patch.object(ai_movie, "draw_picture", draw):
            told = []
            ai_movie.first_picture(self.request, self.root / "first.png", lambda: None, lambda *said: told.append(said))
        self.assertEqual((self.root / "first.png").read_bytes(), b"picture")
        self.assertEqual((drawn[0]["engine"], drawn[0]["size"], drawn[0]["seed"]), ("turbo", (832, 480), 7))
        self.assertIn("猫が草原を歩く", drawn[0]["prompt"])
        self.assertNotIn("ズームイン", drawn[0]["prompt"])  # カメラの言葉は、絵の指示にしない
        self.assertEqual(told[0], ("絵", ai_movie.FIRST_PICTURE))

    def test_the_movie_starts_from_the_drawn_picture(self):
        seen = []

        def picture(req, destination, check, stage):
            Path(destination).write_bytes(b"picture")

        def process(args, folder, check, stage, config=None):
            seen.append((config["reference"], Path(config["reference"]).read_bytes()))
            raise RuntimeError("ここまで")
        with patch.object(ai_movie, "first_picture", picture), patch.object(ai_movie, "run_process", process), \
                patch.object(ai_movie, "ai_python", return_value="python"), self.assertRaisesRegex(RuntimeError, "ここまで"):
            ai_movie.generate(self.request, self.request.destination, lambda: None, lambda *_: None)
        self.assertEqual(seen[0][1], b"picture")
        self.assertFalse(Path(seen[0][0]).exists())  # 描いた絵は、作業用の物として片付ける

    def test_a_chosen_picture_is_used_as_it_is(self):
        chosen = self.root / "chosen.png"
        chosen.write_bytes(b"chosen")
        seen = []

        def process(args, folder, check, stage, config=None):
            seen.append(config["reference"])
            raise RuntimeError("ここまで")
        with patch.object(ai_movie, "first_picture") as picture, patch.object(ai_movie, "run_process", process), \
                patch.object(ai_movie, "ai_python", return_value="python"), self.assertRaisesRegex(RuntimeError, "ここまで"):
            ai_movie.generate(replace(self.request, reference=str(chosen)), self.request.destination, lambda: None, lambda *_: None)
        picture.assert_not_called()
        self.assertEqual(seen, [str(chosen.resolve())])


class AIInterfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "結果.mp4")

    def test_ai_ignores_previous_reference_and_preserves_it_on_return(self):
        form = Instructions()
        self.assertTrue(form.select_canvas((640, 360)))
        with patch.object(QFileDialog, "getOpenFileName", return_value=("ref.png", "")):
            form.choose_source()
        form.engine.setCurrentIndex(1)
        form.prompt.setPlainText("星空の下の海")
        form.seed.setValue(123)
        requests = []
        form.requested.connect(requests.append)
        with patch.object(QFileDialog, "getSaveFileName", return_value=(self.path, "")):
            form.choose_output()
        request = requests[0]
        self.assertEqual(request.engine, "turbo")
        self.assertEqual(request.seed, 123)
        self.assertEqual(request.size, (640, 360))
        self.assertIsNone(request.source)
        form.engine.setCurrentIndex(0)
        self.assertEqual(form.reference, "ref.png")
        self.assertFalse(form.canvas.isEnabled())

    def test_turbo_estimate_shows_drawing_size(self):
        form = Instructions()
        form.engine.setCurrentIndex(form.engine.findData("turbo"))
        form.select_canvas((1280, 720))
        self.assertIn("作画 1024×576 → 出力 1280×720 に拡大", form.estimate.text())
        form.density.setCurrentIndex(form.density.findData(1))
        self.assertIn("作画 512×288 → 出力 1280×720 に拡大", form.estimate.text())
        form.select_canvas((1080, 1080))
        self.assertIn("作画 512×512 → 出力 1080×1080 に拡大", form.estimate.text())
        form.select_canvas((320, 320))
        self.assertIn("作画 512×512 → 出力 320×320 に縮小", form.estimate.text())
        form.density.setCurrentIndex(form.density.findData(4))
        self.assertIn("作画 512×512 → 出力 320×320 に縮小", form.estimate.text())
        form.engine.setCurrentIndex(form.engine.findData("wan"))
        self.assertNotIn("作画", form.estimate.text())

    def test_estimate_says_when_frames_are_interpolated(self):
        form = Instructions()
        form.engine.setCurrentIndex(form.engine.findData("turbo"))
        form.seconds.setValue(3)
        form.fps.setValue(24)
        form.density.setCurrentIndex(form.density.findData(4))
        self.assertIn("AI 生成 1 枚  →  カメラの動き  →  出力 72 フレーム", form.estimate.text())
        self.assertNotIn("補間", form.estimate.text())
        form.engine.setCurrentIndex(form.engine.findData("wan"))
        form.fps.setValue(24)
        self.assertIn("AI 生成 49 枚  →  補間  →  出力 72 フレーム", form.estimate.text())

    def test_reuse_restores_seed_and_ai_settings(self):
        form = Instructions()
        form.restore_ai({"prompt": "夕暮れ", "engine": "turbo", "seed": 97, "density": 1,
                         "size": [360, 640], "motion": .25, "crf": 14, "seconds": 2, "fps": 24})
        self.assertEqual(form.canvas.currentData(), (360, 640))
        self.assertEqual(form.seed.value(), 97)
        self.assertEqual(form.quality.currentData(), 14)
        self.assertEqual(form.motion.currentData(), .25)
        self.assertEqual(form.prompt.toPlainText(), "夕暮れ")
        self.assertIn("作画 288×512", form.estimate.text())
        self.assertIn("48 フレーム", form.estimate.text())

    def test_cancel_stops_worker(self):
        from moviemaker.ai_movie import run_process
        from moviemaker.instruction import Stopped
        import sys
        job = InstructionJob(Request("星空", None, 1, 8, self.path, engine="turbo"), None)
        def cancel(title, detail):
            job.stop()
        worker = "import time; print('[\"ready\", \"ok\"]', flush=True); time.sleep(10)"
        with self.assertRaises(Stopped):
            run_process([sys.executable, "-c", worker], Path(self.tmp.name), job._check, cancel)
        self.assertTrue(job.cancelled.is_set())

    def test_the_worker_does_not_get_the_python_settings_of_the_pc(self):
        """準備のコマンドに渡さない設定を作成のときだけ渡すと、準備は通るのに、作成が起動の所で落ちる。"""
        from moviemaker import ai_movie
        user = {"PYTHONHOME": "C:\\gone", "PythonPath": "C:\\other", "PYTHONSAFEPATH": "1", "PYTORCH_CUDA_ALLOC_CONF": "x"}
        with patch.dict(os.environ, {**user, "MOVIEMAKER_AI_PYTHON": "own-python"}), \
                patch.object(ai_movie.subprocess, "Popen", side_effect=OSError("止める")) as started:
            for python, kept in (("managed-python.exe", {"PYTORCH_CUDA_ALLOC_CONF"}),
                                 ("own-python", set(user) - {"PYTHONHOME"}), (sys.executable, set(user) - {"PYTHONHOME"})):
                with self.subTest(python=python):
                    with self.assertRaises(OSError):
                        ai_movie.run_process([python, "worker.py"], Path(self.tmp.name), lambda: None, lambda *_: None)
                    env = started.call_args.kwargs["env"]
                    given = {name.upper() for name in env}  # Windows は、環境変数の名前を大文字にそろえて渡す
                    self.assertEqual({name for name in user if name.upper() in given}, kept)
                    self.assertEqual(env["PYTHONUTF8"], "1")

    def run_unreachable(self, body, answer, **environ):
        """AI 用の Python の代わりに body を動かす。body は、使う中継サーバー（proxy）と、知らせる関数（tell）を使える。"""
        from moviemaker import ai_movie, net_route
        runs = Path(self.tmp.name) / "runs.txt"
        runs.unlink(missing_ok=True)
        head = ("import json, os, sys, time; proxy = os.environ.get('HTTPS_PROXY', '')\n"
                f"open({str(runs)!r}, 'a').write((proxy or 'なし').encode('unicode_escape').decode() + ' ')\n"
                "def tell(name, text): print(json.dumps([name, text]), flush=True)\n")
        shown = []
        clean = {name: value for name, value in os.environ.items()
                 if name.upper() not in (*net_route.PROXIES, *net_route.CERTIFICATES)}
        with patch.dict(os.environ, {**clean, **environ}, clear=True), patch.object(net_route, "WINDOWS", True), \
                patch.object(net_route, "_kept", {}), patch.object(net_route, "ask", return_value=answer) as ask, \
                patch.object(net_route.urllib.request, "getproxies", return_value={}):
            try:
                ai_movie.run_process([sys.executable, "-c", head + body], Path(self.tmp.name), lambda: None,
                                     lambda *said: shown.append(said), {"engine": "test"})
                failed = None
            except RuntimeError as error:
                failed = str(error)
            return len(runs.read_text().split()), shown, failed, ask.call_count, net_route._kept

    def test_the_worker_runs_again_through_the_proxy_that_only_windows_knows(self):
        """代わりの作り方に進んだ子も、知らせずに例外で終わった子も、つなぎ方を替えて動かし直す。"""
        answer = ["ROUTE http://px01.corp.example:8080/"]
        gives_up = "if not proxy: tell('network_failed', 'line'); time.sleep(60)\ntell('ok', proxy)"
        crashes = "if not proxy: raise ConnectionError('Max retries exceeded')\ntell('ok', proxy)"
        for body in (gives_up, crashes):
            with self.subTest(body=body):
                runs, shown, failed, asked, kept = self.run_unreachable(body, answer)
                self.assertEqual((runs, failed, asked), (2, None, 1))
                self.assertEqual(shown[-1], ("ok", "http://px01.corp.example:8080"))
                self.assertNotIn("network_failed", [name for name, _ in shown])
                self.assertEqual(kept["HTTPS_PROXY"], "http://px01.corp.example:8080")

    def test_a_worker_that_no_way_helps_goes_on_as_before(self):
        body = "tell('network_failed', 'line'); tell('ok', '代わりの作り方')"
        for answer, runs in (([], 1), (["ROUTE direct"], 1), (["ROUTE http://px01.corp.example:8080/"], 2)):
            with self.subTest(answer=answer):
                count, shown, failed, asked, kept = self.run_unreachable(body, answer)
                self.assertEqual((count, shown[-1], failed, asked, kept), (runs, ("ok", "代わりの作り方"), None, 1, {}))

    def test_a_worker_that_connects_or_fails_otherwise_is_not_run_again(self):
        for body in ("tell('ok', '')", "raise ValueError('絵が黒い')", "tell('エラー', '絵が黒い'); sys.exit(1)",
                     "print('ConnectionError: Max retries', file=sys.stderr); sys.exit(1)"):
            with self.subTest(body=body):
                runs, _, _, asked, _ = self.run_unreachable(body, ["ROUTE http://px01.corp.example:8080/"])
                self.assertEqual((runs, asked), (1, 0))

    def run_scenes(self, reaches, answer="http://px01.corp.example:8080", scenes=3, used="", times=None):
        """場面ごとに、モデル（main）と超解像モデル（sharp）を取る子を動かす。reaches は、つなぎ方ごとに届く配布元。

        場面ごとの (子を動かした回数, Windows に聞いた回数, 失敗の文) と、最後に覚えているつなぎ方を返す。
        """
        from moviemaker import ai_movie, generate_ai, net_route
        body = (f"import json, os; ok = {reaches!r}.get(os.environ.get('HTTPS_PROXY', ''), '')\n"
                "def tell(name, text): print(json.dumps([name, text]), flush=True)\n"
                f"if 'main' not in ok: tell({generate_ai.NETWORK_FAILED!r}, 'line'); tell('エラー', 'モデルなし'); raise SystemExit(1)\n"
                f"if 'sharp' not in ok: tell({generate_ai.NETWORK_FAILED!r}, 'line sharpen')\n")
        clean = {name: value for name, value in os.environ.items()
                 if name.upper() not in (*net_route.PROXIES, *net_route.CERTIFICATES)}
        real, runs, told = ai_movie._run_once, [], []

        def run(*args):
            runs.append(args)
            return real(*args)
        with patch.dict(os.environ, {**clean, **({"HTTPS_PROXY": used} if used else {})}, clear=True), \
                patch.object(net_route, "WINDOWS", True), patch.object(net_route, "_kept", {}), \
                patch.object(net_route, "_failed", {}), patch.object(net_route, "_now") as now, \
                patch.object(net_route, "ask", return_value=[f"ROUTE {answer or 'direct'}"]) as ask, \
                patch.object(net_route.urllib.request, "getproxies", return_value={"https": used} if used else {}), \
                patch.object(net_route.urllib.request, "proxy_bypass", return_value=False), \
                patch("moviemaker.debuglog.write"), patch.object(ai_movie, "_run_once", run):
            for scene in range(scenes):
                now.return_value = times[scene] if times else 1000.
                before, failed = (len(runs), ask.call_count), None
                try:
                    ai_movie.run_process([sys.executable, "-c", body], Path(self.tmp.name), lambda: None,
                                         lambda *_: None, {"engine": "test"})
                except RuntimeError as error:
                    failed = str(error)
                told.append((len(runs) - before[0], ask.call_count - before[1], failed))
            return told, net_route._kept.get("HTTPS_PROXY")

    def test_a_sharpening_model_out_of_reach_is_not_asked_for_in_every_scene(self):
        px = "http://px01.corp.example:8080"
        self.assertEqual(self.run_scenes({"": "main", px: "main"}), ([(2, 1, None), (1, 0, None), (1, 0, None)], None))
        self.assertEqual(self.run_scenes({"": "main"}, answer=""), ([(1, 1, None), (1, 0, None), (1, 0, None)], None))

    def test_the_sharpening_model_is_tried_again_after_a_few_minutes(self):
        from moviemaker import net_route
        later = 1000 + net_route.RETRY_SECONDS
        told, _ = self.run_scenes({"": "main"}, times=[1000, later - 1, later])
        self.assertEqual([asked for _, asked, _ in told], [1, 0, 1])

    def test_a_way_that_reaches_the_sharpening_model_is_kept(self):
        px = "http://px01.corp.example:8080"
        self.assertEqual(self.run_scenes({"": "main", px: "main sharp"}), ([(2, 1, None), (1, 0, None), (1, 0, None)], px))

    def test_the_sharpening_model_does_not_spoil_the_way_to_the_other_models(self):
        """超解像モデルだけに届かなくても、ほかのモデルに届いたつなぎ方を覚え、届かないつなぎ方では終わらない。"""
        px = "http://px01.corp.example:8080"
        # 直接では何も取れず、Windows の答えでモデルだけが取れる
        self.assertEqual(self.run_scenes({px: "main"}), ([(2, 1, None), (1, 0, None), (1, 0, None)], px))
        # 今のつなぎ方でモデルが取れ、Windows の答えでは何も取れない
        self.assertEqual(self.run_scenes({"": "main"}), ([(3, 1, None), (1, 0, None), (1, 0, None)], None))

    def test_the_other_models_are_tried_again_even_when_the_sharpening_model_was_given_up(self):
        from moviemaker import net_route
        with patch.object(net_route, "_kept", {}), patch.object(net_route, "_failed", {"sharpen": net_route._now()}), \
                patch.object(net_route, "WINDOWS", True), patch.object(net_route, "ask", return_value=[]) as ask:
            self.assertFalse(net_route.Ways().other("line", source="sharpen"))
            ask.assert_not_called()
            for _ in range(2):  # モデルの失敗は覚えない。押し直したら、すぐに試す
                self.assertFalse(net_route.Ways().other("line"))
        self.assertEqual(ask.call_count, 2)

    def test_the_sharpening_model_tells_its_own_source(self):
        from moviemaker import generate_ai
        with patch("moviemaker.portrait.enlarger", side_effect=URLError("down")), patch.dict(sys.modules, {"portrait": None}), \
                patch.object(generate_ai, "stage") as stage:
            self.assertIsNone(generate_ai.turbo_enlarger((512, 288)))
        self.assertIn(("network_failed", "line sharpen"), [call.args for call in stage.call_args_list])

    def test_the_certificate_left_on_the_pc_is_given_up_when_it_does_not_match(self):
        body = "if 'REQUESTS_CA_BUNDLE' in os.environ: tell('network_failed', 'tls'); time.sleep(60)"
        runs, _, failed, asked, kept = self.run_unreachable(body, [], REQUESTS_CA_BUNDLE=str(Path(__file__).resolve()))
        self.assertEqual((runs, failed, asked, kept), (2, None, 0, {"REQUESTS_CA_BUNDLE": None}))

    def test_the_name_of_the_proxy_is_not_written_down(self):
        from moviemaker import debuglog
        body = "raise ConnectionError('Max retries exceeded ' + (proxy or 'direct'))"
        with patch.object(debuglog, "write") as written:
            runs, _, failed, _, _ = self.run_unreachable(body, ["ROUTE http://px01.corp.example:8080/"])
        self.assertEqual(runs, 2)
        text = written.call_args.args[1] + failed
        self.assertIn("（中継サーバー）", text)
        self.assertNotIn("px01", text)

    def test_only_a_model_that_cannot_be_reached_is_told(self):
        from moviemaker import generate_ai

        class SSLError(OSError): pass

        class OfflineModeIsEnabled(ConnectionError): pass

        def hidden():
            try:
                raise URLError("timed out")
            except URLError:
                raise ValueError("画像の依頼の失敗") from None

        def wrapped():
            try:
                raise SSLError("[SSL: CERTIFICATE_VERIFY_FAILED]")
            except SSLError as error:
                raise RuntimeError("x") from error

        def raises(error):
            raise error
        for run, told in ((hidden, []), (wrapped, ["tls"]), (lambda: raises(URLError("down")), ["line"]),
                          (lambda: raises(ConnectionError("cut")), ["line"]), (lambda: raises(ValueError("x")), []),
                          (lambda: raises(OfflineModeIsEnabled("x")), [])):
            with self.subTest(told=told), patch.object(generate_ai, "stage") as stage:
                try:
                    run()
                except Exception as error:
                    generate_ai.tell_unreachable(error)
                self.assertEqual([call.args for call in stage.call_args_list], [("network_failed", cause) for cause in told])

    def test_missing_frames_never_fall_back_to_simple(self):
        job = InstructionJob(Request("星空", None, 1, 8, self.path, engine="turbo"), None)
        results = []
        job.outcome.connect(lambda *args: results.append(args))
        with patch("moviemaker.ai_movie.run_process"), patch("moviemaker.instruction.make_animation") as simple:
            job.run()
        simple.assert_not_called()
        self.assertIn("不足", results[0][1])
        self.assertFalse(Path(self.path).exists())

    def test_mp4_carries_bt709_and_keeps_drawn_colors(self):
        import subprocess
        from moviemaker import ai_movie
        from moviemaker.pipeline import find_ffmpeg
        from moviemaker.pngcodec import write_png
        width, height = 1280, 720
        colors = [(230, 40, 40), (40, 200, 60), (40, 60, 230), (240, 200, 40)]
        rgb = b"".join(bytes(c) * (width // 4) for c in colors) * height
        real = ai_movie.run_process

        def run(command, folder, check, stage, config=None):
            # AI の処理だけを 4 色の帯の絵に置き換え、動画への書き出しは本物の FFmpeg で行う。
            if config is None:
                return real(command, folder, check, stage)
            # 補間モデルの確認（rife_check）は枚数を持たないので、何も書かない。
            for i in range(config.get("count") or len(config.get("path", ()))):
                write_png(str(Path(folder) / f"{i:04d}.png"), width, height, rgb)

        # turbo は 1 枚の絵にカメラの動きを付けて、wan は補間なしで動画になる。
        for engine in ("turbo", "wan"):
            with self.subTest(engine=engine):
                req = Request("帯", None, 1, 8, self.path, engine=engine, size=(width, height))
                with patch.object(ai_movie, "run_process", run), \
                        patch.object(ai_movie, "ai_python", return_value="unused"):
                    generate(req, self.path, lambda: None, lambda *_: None)
                info = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", self.path],
                                      capture_output=True, encoding="utf-8", errors="replace").stderr
                # 行列・原色・伝達特性の 3 つがそろって bt709 のとき、FFmpeg は 1 つにまとめて書く。
                self.assertRegex(info, r"yuv420p\(tv, bt709[,)]")
                raw = subprocess.run([find_ffmpeg(), "-v", "error", "-i", self.path,
                                      "-vf", "scale=in_color_matrix=bt709", "-frames:v", "1",
                                      "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                     capture_output=True, check=True).stdout
                for k, color in enumerate(colors):
                    at = (height // 2 * width + width // 8 + k * width // 4) * 3
                    for got, want in zip(raw[at:at + 3], color):
                        self.assertAlmostEqual(got, want, delta=3, msg=f"{color} -> {tuple(raw[at:at + 3])}")

    @unittest.skipUnless(os.getenv("MOVIEMAKER_RUN_MODEL_TEST"), "Requires local weights")
    def test_japanese_prompt_to_mp4(self):
        from moviemaker.media_check import require_decodable_video
        req = Request("夕焼けの海に白い灯台", None, 1, 8, self.path, engine="turbo")
        poster = generate(req, self.path, lambda: None, lambda *_: None)
        self.assertEqual((poster.width, poster.height), req.size)
        require_decodable_video(self.path)
