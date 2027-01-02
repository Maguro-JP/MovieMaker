import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.longcat_dev.video_output import ExportCancelled, save_model_frames


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe missing")
class LongCatVideoOutputTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "clip.mp4"
        self.frames = np.zeros((5, 48, 64, 3), dtype=np.float32)
        self.frames[:, :, :, 2] = 0.2
        for i, fr in enumerate(self.frames):
            fr[10:22, 8+i*4:18+i*4, 0] = 0.9

    def test_preserves_frame_count_dimensions_and_motion(self):
        save_model_frames(self.frames, self.dest)
        p = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
            "-count_frames", "-show_entries",
            "stream=width,height,codec_name,nb_read_frames,avg_frame_rate",
            "-of", "json", str(self.dest)])
        self.assertEqual(json.loads(p)["streams"][0],
                         dict(width=64,height=48,codec_name="h264",nb_read_frames="5",avg_frame_rate="15/1"))
        decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(self.dest),
                                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        frames = np.frombuffer(decoded, dtype=np.uint8).reshape(5, 48, 64, 3)
        xs = [np.where(fr[:, :, 0] > 135)[1].mean() for fr in frames]
        self.assertTrue(all(b > a for a, b in zip(xs, xs[1:])))

    def test_bad_second_frame_or_cancellation_leaves_no_file(self):
        bad = self.frames.copy()
        bad[1, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            save_model_frames(bad, self.dest)
        checks = iter((False, False, True))
        with self.assertRaises(ExportCancelled):
            save_model_frames(self.frames, self.dest, cancel=lambda: next(checks))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_existing_output_is_never_replaced(self):
        self.dest.write_bytes(b"existing")
        with self.assertRaises(FileExistsError):
            save_model_frames(self.frames, self.dest)
        self.assertEqual(self.dest.read_bytes(), b"existing")

    def test_new_competing_output_survives_publication(self):
        def competing_writer(_):
            self.dest.write_bytes(b"won the race")

        with patch("tools.longcat_dev.video_output.require_decodable_video", competing_writer):
            with self.assertRaises(FileExistsError):
                save_model_frames(self.frames, self.dest)
        self.assertEqual(self.dest.read_bytes(), b"won the race")
        self.assertEqual(list(self.root.iterdir()), [self.dest])
