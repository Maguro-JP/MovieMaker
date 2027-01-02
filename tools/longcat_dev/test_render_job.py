from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from tools.longcat_dev.render_job import render
from tools.longcat_dev.reference_canvas import pad_reference
from tools.longcat_dev.video_output import ExportCancelled


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg missing")
class RenderJobTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "video.mp4"
        self.pipe = Mock(vae_scale_factor_temporal=4)
        self.pipe.generate_t2v.return_value = np.zeros((1, 5, 480, 832, 3), dtype=np.float32)
        self.pipe.generate_i2v.return_value = np.zeros((1, 5, 48, 64, 3), dtype=np.float32)

    def confirm_video(self, w, h):
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(self.out),
                                       "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        self.assertEqual(len(raw), 5*w*h*3)

    def test_text_only_routes_to_t2v(self):
        self.assertEqual(render(self.pipe, prompt=" walk ", destination=self.out, num_frames=5), self.out)
        self.pipe.generate_t2v.assert_called_once_with(
            prompt="walk", width=832, height=480, num_frames=5, num_inference_steps=50,
            generator=None, output_type="np")
        self.pipe.generate_i2v.assert_not_called()
        self.confirm_video(832, 480)

    def test_reference_routes_to_i2v_with_original_pixels_in_place(self):
        src = Image.new("RGB", (33, 21), (11, 23, 47))
        prepared = pad_reference(src, bucket_config={"sample": ([48, 64], 1)},
                                 condition_shape=lambda _: (48, 64))
        with patch("tools.longcat_dev.render_job.for_pipeline", return_value=prepared):
            render(self.pipe, prompt="walk", destination=self.out, reference=src, num_frames=5)
        self.pipe.generate_t2v.assert_not_called()
        args = self.pipe.generate_i2v.call_args.kwargs
        self.assertEqual(args["resolution"], "480p")
        self.assertEqual(args["image"].crop(prepared.source_box).tobytes(), src.tobytes())
        self.confirm_video(64, 48)

    def test_wrong_frame_count_does_not_save(self):
        self.pipe.generate_t2v.return_value = self.pipe.generate_t2v.return_value[:, :4]
        with self.assertRaisesRegex(ValueError, "did not match"):
            render(self.pipe, prompt="walk", destination=self.out, num_frames=5)
        self.assertFalse(self.out.exists())

    def test_pre_cancel_never_calls_inference(self):
        with self.assertRaises(ExportCancelled):
            render(self.pipe, prompt="walk", destination=self.out, num_frames=5, cancel=lambda: True)
        self.pipe.generate_t2v.assert_not_called()
        self.assertFalse(self.out.exists())
