import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
from unittest import TestCase, mock, skipUnless

import numpy as np
from PIL import Image

from tools.kandinsky6_dev import render_worker as worker

FFMPEG, FFPROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")


@skipUnless(FFMPEG and FFPROBE, "FFmpeg and FFprobe required")
class WorkerTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.root / "表示.mp4"
        self.command = ["--cache", str(self.root / "models"), "--output", str(self.out),
                        "--ffmpeg", FFMPEG, "--ffprobe", FFPROBE]
        self.pipe = mock.Mock(audio_sample_rate=24000, side_effect=self.infer)
        self.load = self.enterContext(mock.patch.object(worker, "load_pipeline", return_value=self.pipe))

    def infer(self, **spec):
        spec["callback_on_step_end"](self.pipe, 0, None, {})
        size = spec["width"], spec["height"]
        frames = [Image.new("RGB", size, "navy")] * 60 + [Image.new("RGB", size, "orange")] * 61
        return SimpleNamespace(frames=[frames], audio=np.zeros((1, 121000)))

    def cli(self, *args, prompt="指示だけ"):
        output = io.StringIO()
        rc = worker.main([*self.command, *args], stdin=io.BytesIO(prompt.encode()), stdout=output)
        messages = [json.loads(l) for l in output.getvalue().splitlines()]
        self.assertNotIn(prompt, output.getvalue())
        return rc, messages

    def test_text_and_video_with_audio(self):
        code, events = self.cli()
        self.assertEqual(code, 0)
        self.assertEqual([m["event"] for m in events], ["loading", "rendering", "progress", "saving", "complete"])
        self.assertIsNone(self.pipe.call_args.kwargs["image"])
        self.assertTrue(self.pipe.call_args.kwargs["sample_audio"])
        self.assertGreater(self.out.stat().st_size, 0)

    def test_portrait_reference_and_no_audio(self):
        img = self.root / "画像.png"
        reference = Image.new("RGB", (137, 191), (9, 86, 143))
        reference.putpixel((4, 7), (255, 10, 60))
        reference.save(img)
        code, _ = self.cli("--reference", str(img), "--portrait", "--no-audio")
        self.assertEqual(code, 0)
        opts = self.pipe.call_args.kwargs
        self.assertFalse(opts["sample_audio"])
        x, y = (480 - 137) // 2, (864 - 191) // 2
        self.assertEqual(opts["image"].crop((x, y, x + 137, y + 191)).tobytes(), reference.tobytes())

    def test_overwrite_and_invalid_reference_do_not_load(self):
        self.out.write_bytes(b"existing")
        self.assertEqual(self.cli()[0], 2)
        self.assertEqual(self.out.read_bytes(), b"existing")
        self.out.unlink()
        img = self.root / "wrong.png"
        Image.new("RGBA", (16, 16)).save(img)
        self.assertEqual(self.cli("--reference", str(img))[0], 2)
        self.load.assert_not_called()

    def test_cancel_before_save_never_publishes(self):
        self.pipe.side_effect = KeyboardInterrupt
        rc, messages = self.cli()
        self.assertEqual(rc, 130)
        self.assertEqual(messages[-1], {"event": "cancelled"})
        self.assertFalse(self.out.exists())

    def test_loading_error_has_stage_and_no_paths(self):
        self.load.side_effect = RuntimeError("internal/path/private name")
        self.assertEqual(self.cli(), (10, [{"event": "loading"}, {"event": "failed", "phase": "loading"}]))
        self.assertFalse(self.out.exists())
