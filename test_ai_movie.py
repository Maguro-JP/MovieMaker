"""AI 動画の画面、生成と書き出しの境界を検査する。"""
import os
from pathlib import Path
import sys
import tempfile
import unittest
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
        self.assertEqual(turbo_size((1280, 720), draft=True), (320, 176))
        self.assertEqual(turbo_size((720, 1280), draft=True), (176, 320))

    def test_turbo_worker_draws_at_displayed_size(self):
        # 画面に出す寸法と、ワーカーがモデルに渡す寸法が食い違わないことを確かめる。
        from moviemaker import generate_ai
        for draft in (False, True):
            pipe = MagicMock()
            with (patch.dict(sys.modules, {"torch": MagicMock()}), patch.object(generate_ai, "stage"),
                  # 本物を呼ぶと、試験のたびに超解像モデルを取りに行き、リポジトリの直下にフォルダーが残る。
                  patch.object(generate_ai, "turbo_enlarger", return_value=None),
                  patch.object(generate_ai, "turbo_model", return_value=(pipe, "cpu", None))):
                list(generate_ai.turbo_frames("sea", [1920, 1080], 3, 41, .55, draft))
            args = pipe.call_args.kwargs
            self.assertEqual((args["width"], args["height"]), generate_ai.turbo_size((1920, 1080), draft))

    def test_the_standard_change_keeps_the_same_scene(self):
        # 海の絵では、ノイズの離れ具合が 0.13 ラジアンで空が現れた。画面の「標準」はその手前にとどめる。
        from moviemaker.generate_ai import TURBO_CHANGE
        from moviemaker.instruction import Request
        self.assertLess(Request("海", None, 3, 24, "").motion * TURBO_CHANGE, .13)
        self.assertGreater(1.1 * TURBO_CHANGE, .2)  # 「大きく」は、はっきり変わる
        self.assertEqual([frame_count("turbo", 3, density) for density in (1, 4, 8)], [4, 7, 13])

    def test_refined_size_keeps_the_shape_and_the_limit(self):
        from moviemaker.generate_ai import REFINE_AREA, turbo_refined_size, turbo_size
        self.assertEqual(turbo_refined_size((1280, 720)), (1024, 576))
        self.assertEqual(turbo_refined_size((1920, 1080)), (1024, 576))
        self.assertEqual(turbo_refined_size((720, 1280)), (576, 1024))
        self.assertEqual(turbo_refined_size((1080, 1080)), (768, 768))
        self.assertEqual(turbo_refined_size((640, 360)), (640, 360))
        for size in ((1280, 720), (1080, 1080), (1080, 1920), (320, 320), (512, 512)):
            self.assertEqual(turbo_refined_size(size, draft=True), turbo_size(size, draft=True))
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

    def _frames(self, device, refined, enlarge=None, **options):
        """作画（"small"）と描き足し（refined の結果）を差し替えて、出てくる絵と知らせを返す。"""
        from moviemaker import generate_ai
        pipe, notes = MagicMock(), []
        pipe.return_value.images = ["small"]
        with (patch.dict(sys.modules, {"torch": MagicMock()}), patch.object(generate_ai, "stage", side_effect=lambda *a: notes.append(a[1])),
              patch.object(generate_ai, "turbo_model", return_value=(pipe, device, None)),
              patch.object(generate_ai, "turbo_enlarger", return_value=enlarge) as self.enlarger,
              patch.object(generate_ai, "turbo_refine", side_effect=refined) as refine):
            frames = list(generate_ai.turbo_frames("sea", [1280, 720], 3, 41, .55, **options))
        return frames, notes, refine

    def test_only_a_gpu_adds_detail_with_the_same_noise_for_every_frame(self):
        frames, _, refine = self._frames("cuda", ["large"] * 3)
        self.assertEqual(frames, ["large"] * 3)
        self.assertEqual({call.args[3] for call in refine.call_args_list}, {(1024, 576)})
        self.assertEqual(len({id(call.args[4]) for call in refine.call_args_list}), 1)
        for device, options in (("cpu", {}), ("cuda", {"draft": True})):
            frames, _, refine = self._frames(device, ["large"] * 3, **options)
            self.assertEqual((frames, refine.call_count), (["small"] * 3, 0))

    def test_without_enough_memory_every_frame_stays_small(self):
        for error in (type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory"), ArithmeticError("nan")):
            frames, notes, refine = self._frames("cuda", [error])
            self.assertEqual((frames, refine.call_count), (["small"] * 3, 1))
            self.assertEqual(len([note for note in notes if "描き足せない" in note]), 1)

    def test_without_a_gpu_every_frame_is_enlarged_by_the_sharp_model(self):
        sharp = lambda image, size: (image, size)
        frames, _, refine = self._frames("cpu", [], sharp)
        self.assertEqual((frames, refine.call_count), ([("small", (1024, 576))] * 3, 0))
        # GPU のメモリーが足りず描き足せないときも、ただの拡大に戻さない。
        frames, _, _ = self._frames("cuda", [type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory")], sharp)
        self.assertEqual(frames, [("small", (1024, 576))] * 3)
        # 下書きは速さを優先し、GPU で描き足せたときは要らないので、モデルを取りに行かない。
        for device, options in (("cpu", {"draft": True}), ("cuda", {})):
            self._frames(device, ["large"] * 3, sharp, **options)
            self.enlarger.assert_not_called()

    def test_a_broken_enlarger_does_not_stop_the_movie(self):
        frames, notes, _ = self._frames("cpu", [], MagicMock(side_effect=RuntimeError("壊れた")))
        self.assertEqual(frames, ["small"] * 3)
        self.assertEqual(len([note for note in notes if "超解像モデル" in note]), 1)

    def test_an_enlarger_that_breaks_midway_keeps_one_size(self):
        small = MagicMock()
        small.resize.side_effect = lambda size, _: ("plain", size)
        calls = [("sharp", (1024, 576)), RuntimeError("メモリー不足")]
        from moviemaker import generate_ai
        pipe = MagicMock()
        pipe.return_value.images = [small]
        with (patch.dict(sys.modules, {"torch": MagicMock()}), patch.object(generate_ai, "stage"),
              patch.object(generate_ai, "turbo_model", return_value=(pipe, "cpu", None)),
              patch.object(generate_ai, "turbo_enlarger", return_value=MagicMock(side_effect=calls))):
            frames = list(generate_ai.turbo_frames("sea", [1280, 720], 3, 41, .55))
        self.assertEqual(frames, [("sharp", (1024, 576)), ("plain", (1024, 576)), ("plain", (1024, 576))])

    def test_a_missing_model_is_told_and_does_not_stop_the_movie(self):
        from moviemaker import generate_ai
        notes = []
        with (patch("moviemaker.portrait.enlarger", side_effect=OSError("offline")), patch.dict(sys.modules, {"portrait": None}),
              patch.object(generate_ai, "stage", side_effect=lambda *a: notes.append(a[1]))):
            self.assertIsNone(generate_ai.turbo_enlarger((512, 288)))
        self.assertIn("512×288 の絵をそのまま拡大", notes[-1])

    def test_a_later_failure_does_not_mix_two_kinds_of_frames(self):
        error = type("OutOfMemoryError", (RuntimeError,), {})
        with self.assertRaises(error):
            self._frames("cuda", ["large", error("CUDA out of memory")])
        with self.assertRaises(ValueError):
            self._frames("cuda", [ValueError("別の失敗")])


@unittest.skipUnless(Instructions, "PySide6 required")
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
        self.assertIn("作画 320×176 → 出力 1280×720 に拡大", form.estimate.text())
        form.select_canvas((1080, 1080))
        self.assertIn("作画 320×320 → 出力 1080×1080 に拡大", form.estimate.text())
        form.select_canvas((320, 320))
        self.assertIn("作画 320×320 → 出力 320×320", form.estimate.text())
        self.assertNotIn("拡大", form.estimate.text())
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
        self.assertIn("AI 生成 7 枚  →  補間  →  出力 72 フレーム", form.estimate.text())
        # 作画の枚数が出力の枚数に足りるときは補間を通らないので、書かない。
        form.fps.setRange(4, 30)
        form.fps.setValue(4)
        form.density.setCurrentIndex(form.density.findData(8))
        self.assertIn("AI 生成 13 枚  →  出力 12 フレーム", form.estimate.text())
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
        self.assertIn("3 枚", form.estimate.text())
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
            for i in range(config.get("count", 0)):
                write_png(str(Path(folder) / f"{i:04d}.png"), width, height, rgb)

        # turbo は RIFE の補間を通ってから、wan は補間なしで動画になる。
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
