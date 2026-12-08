"""Exercise the CLI startup and both source-image camera paths."""
import os
import subprocess
import sys
import tempfile
import unittest

from moviemaker.frames import Frame, zoom_crop
from moviemaker.pipeline import find_ffmpeg, make_animation
from moviemaker.pngcodec import write_png
from moviemaker.provider import source_camera_frame, source_camera_frames


def source_image():
    return Frame(32, 24, bytes((index * 17) % 251 for index in range(32 * 24 * 3)))


class StartupTest(unittest.TestCase):
    def test_help_accepts_literal_percentages(self):
        run = subprocess.run([sys.executable, "-m", "moviemaker", "--help"],
                             capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                             encoding="utf-8", timeout=15)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("12〜15%", "".join(run.stdout.split()))
        self.assertIn("−50〜−64%", "".join(run.stdout.split()))

    def test_camera_frame_matches_previous_crops_and_preserves_final(self):
        source = source_image()
        batch = source_camera_frames(source, 100)
        for i in (0, 1, 95, 96, 98):
            ease = 1 - (1 - i / 99) ** 2
            old = zoom_crop(source, 1.28 - 0.28 * ease,
                            source.width * (0.40 + 0.10 * ease),
                            source.height * (0.42 + 0.08 * ease))
            self.assertEqual(batch[i].data, old.data)
            self.assertEqual(source_camera_frame(source, i, 100).data, old.data)
        self.assertIsNot(batch[-1], source)
        self.assertEqual(batch[-1].data, source.data)

    def test_source_image_encodes_before_and_after_chunk_boundary(self):
        find_ffmpeg()
        source = source_image()
        with tempfile.TemporaryDirectory() as tmp:
            png = os.path.join(tmp, "source.png")
            write_png(png, source.width, source.height, source.data)
            for segmented in (False, True):
                with self.subTest(segmented=segmented):
                    out = os.path.join(tmp, f"{segmented}.mp4")
                    result = make_animation(
                        "元絵を動かす", out, source_path=png, width=source.width,
                        height=source.height, fps=25, seconds=4, segmented=segmented)
                    self.assertEqual(result.total_frames, 100)
                    self.assertEqual(result.segmented, segmented)
                    with open(out, "rb") as fp:
                        self.assertEqual(fp.read(8)[4:], b"ftyp")
