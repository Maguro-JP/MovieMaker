from types import SimpleNamespace
import unittest

from PIL import Image
from tools.kandinsky6_dev.render_request import render, RenderCancelled


class FakePipeline:
    audio_sample_rate = 44100

    def __init__(self, *, audio=True, bad_count=False, bad_size=False, bad_mode=False):
        self.audio = audio
        self.bad_count = bad_count
        self.bad_size = bad_size
        self.bad_mode = bad_mode
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        for step in range(10):
            self.assert_empty(kwargs["callback_on_step_end"](self, step, None, {}))
        frame = Image.new("RGBA" if self.bad_mode else "RGB",
                          (1, 1) if self.bad_size else (kwargs["width"], kwargs["height"]))
        return SimpleNamespace(
            frames=[[frame] * (120 if self.bad_count else 121)],
            audio=AudioBatch() if self.audio else None,
        )

    def assert_empty(self, value):
        assert value == {}


class AudioBatch:
    shape = (1, 220500)

    def __getitem__(self, index):
        assert index == 0
        return "waveform"


class RenderContractTest(unittest.TestCase):
    def test_text_and_audio_profile(self):
        p = FakePipeline()
        steps = []
        result = render(p, prompt=" test ", progress=lambda n, end: steps.append((n, end)))
        args = p.calls[0]
        self.assertEqual((args["prompt"], args["image"], args["guidance_scale"], args["num_inference_steps"]),
                         ("test", None, 1.0, 10))
        self.assertEqual((len(result.frames), result.fps, result.audio, result.audio_sample_rate),
                         (121, 24, "waveform", 44100))
        self.assertEqual(steps, [(n, 10) for n in range(1, 11)])

    def test_image_receipt_matches_original_pixels_and_silent_output(self):
        p = FakePipeline(audio=False)
        ref = Image.new("RGB", (277, 213), (11, 72, 219))
        result = render(p, prompt="move", canvas_size=(480, 864), reference=ref, with_audio=False)
        self.assertEqual(p.calls[0]["image"].crop(result.source_box).tobytes(), ref.tobytes())
        self.assertFalse(p.calls[0]["sample_audio"])
        self.assertIsNone(result.audio)
        self.assertIsNone(result.audio_sample_rate)

    def test_invalid_output_rejected(self):
        for p in (FakePipeline(audio=False), FakePipeline(bad_count=True), FakePipeline(bad_size=True),
                  FakePipeline(bad_mode=True)):
            with self.subTest(p=p), self.assertRaises(ValueError):
                render(p, prompt="test")

    def test_cancel_before_start_or_during_steps(self):
        before = FakePipeline()
        with self.assertRaises(RenderCancelled):
            render(before, prompt="move", cancel=lambda: True)
        self.assertEqual(before.calls, [])
        during = FakePipeline()
        checks = iter((False, False, True))
        with self.assertRaises(RenderCancelled):
            render(during, prompt="move", cancel=lambda: next(checks))

    def test_invalid_request_does_not_invoke_pipeline(self):
        p = FakePipeline()
        with self.assertRaises(ValueError):
            render(p, prompt="")
        with self.assertRaises(ValueError):
            render(p, prompt="move", reference=Image.new("RGB", (865, 1)))
        self.assertEqual(p.calls, [])
