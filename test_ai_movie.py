"""AI 動画の画面、生成と書き出しの境界を検査する。"""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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

    def test_rife_setup_failure_stops_before_generation_at_60fps(self):
        with tempfile.TemporaryDirectory() as root:
            reference = Path(root) / "reference.png"
            output = Path(root) / "out.mp4"
            reference.touch()
            for engine in ("ltx", "wan22", "wan", "vace", "vace_cpu"):
                with self.subTest(engine=engine):
                    req = SimpleNamespace(source=None, reference=str(reference), engine=engine,
                                          seconds=2, fps=60, density=4, prompt="idle",
                                          size=(64, 64), motion=1, seed=1)
                    calls = []
                    def worker(args, folder, check, stage, config):
                        calls.append((config["engine"], config.get("phase")))
                        raise RuntimeError("補間モデルが取得できません")
                    with patch("moviemaker.ai_movie.ai_python", return_value="python"), \
                         patch("moviemaker.ai_movie.run_process", side_effect=worker):
                        with self.assertRaisesRegex(RuntimeError, "補間モデルが取得できません"):
                            generate(req, output, lambda: None, lambda *_: None)
                    self.assertEqual(calls, [("rife", "preflight")])
                    self.assertFalse(output.exists())

    def test_native_24fps_does_not_wait_for_rife(self):
        with tempfile.TemporaryDirectory() as root:
            reference = Path(root) / "reference.png"
            reference.touch()
            req = SimpleNamespace(source=None, reference=str(reference), engine="ltx",
                                  seconds=2, fps=24, density=4, prompt="idle",
                                  size=(64, 64), motion=1, seed=1)
            with patch("moviemaker.ai_movie.ai_python", return_value="python"), \
                 patch("moviemaker.ai_movie.run_process", side_effect=RuntimeError("モデル側")) as worker:
                with self.assertRaisesRegex(RuntimeError, "モデル側"):
                    generate(req, Path(root) / "out.mp4", lambda: None, lambda *_: None)
            self.assertEqual(worker.call_args.args[-1]["engine"], "ltx")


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
        form.canvas.setCurrentIndex(3)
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

    def test_missing_frames_never_fall_back_to_simple(self):
        job = InstructionJob(Request("星空", None, 1, 8, self.path, engine="turbo"), None)
        results = []
        job.outcome.connect(lambda *args: results.append(args))
        with patch("moviemaker.ai_movie.run_process"), patch("moviemaker.instruction.make_animation") as simple:
            job.run()
        simple.assert_not_called()
        self.assertIn("不足", results[0][1])
        self.assertFalse(Path(self.path).exists())

    @unittest.skipUnless(os.getenv("MOVIEMAKER_RUN_MODEL_TEST"), "Requires local weights")
    def test_japanese_prompt_to_mp4(self):
        from moviemaker.media_check import require_decodable_video
        req = Request("夕焼けの海に白い灯台", None, 1, 8, self.path, engine="turbo")
        poster = generate(req, self.path, lambda: None, lambda *_: None)
        self.assertEqual((poster.width, poster.height), req.size)
        require_decodable_video(self.path)
