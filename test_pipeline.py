import os
import shutil
import subprocess
import tempfile
import unittest

from moviemaker.frames import Frame, solid
from moviemaker.pipeline import make_animation

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


class FakeProvider:
    """決まった 2 枚を返すだけの偽プロバイダ（配線の確認用）。"""

    def __init__(self):
        self.seen: list[str] = []

    def thumbnail(self, instruction, width, height, source):
        self.seen.append(instruction)
        return source.copy() if source is not None else solid(width, height, (9, 9, 9))

    def keyframes(self, instruction, count, width, height, source):
        self.seen.append(instruction)
        return [solid(width, height, (0, 0, 0)),
                solid(width, height, (250, 250, 250))][:count]


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe が必要")
class PipelineTest(unittest.TestCase):
    def test_instruction_reaches_provider_and_video_is_made(self):
        fake = FakeProvider()
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v.mp4")
            result = make_animation("テストの指示", out, seconds=1.0, fps=10,
                                    width=64, height=48, keyframe_count=2,
                                    provider=fake, block=8)
            self.assertTrue(os.path.isfile(out))
            self.assertIn("テストの指示", fake.seen)
            self.assertEqual(result.total_frames, 10)
            self.assertGreater(result.total_frames, len(result.keyframes))
            probe = subprocess.run(
                [FFPROBE, "-v", "error", "-count_frames",
                 "-show_entries", "stream=nb_read_frames,r_frame_rate",
                 "-of", "csv=p=0", out],
                capture_output=True, text=True)
            self.assertIn("10", probe.stdout)

    def test_stage_names_follow_atelier_flow(self):
        fake = FakeProvider()
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v.mp4")
            result = make_animation("x", out, seconds=1.0, fps=10,
                                    width=64, height=48, keyframe_count=2,
                                    provider=fake, block=8)
            names = [s.name for s in result.stages]
            self.assertEqual(names, ["サムネイル", "キーフレーム", "補完", "書き出し"])


class PipelineValidationTest(unittest.TestCase):
    def test_empty_instruction_rejected(self):
        with self.assertRaises(ValueError):
            make_animation("  ", "x.mp4")

    def test_missing_source_rejected(self):
        with self.assertRaises(ValueError):
            make_animation("x", "x.mp4", source_path="/nonexistent/a.png")

    def test_odd_size_rejected(self):
        with self.assertRaises(ValueError):
            make_animation("x", "x.mp4", width=63, height=48)

    def test_one_keyframe_rejected(self):
        with self.assertRaises(ValueError):
            make_animation("x", "x.mp4", keyframe_count=1)


if __name__ == "__main__":
    unittest.main()
