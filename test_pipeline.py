import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from moviemaker import pipeline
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

    def test_infinite_seconds_rejected(self):
        # JSON の Infinity が float('inf') になって素通りしていた
        with self.assertRaises(ValueError):
            make_animation("x", "x.mp4", seconds=float("inf"),
                           width=64, height=48, provider=FakeProvider())

    def test_infinite_fps_rejected(self):
        with self.assertRaises(ValueError):
            make_animation("x", "x.mp4", seconds=1.0, fps=float("inf"),
                           width=64, height=48, provider=FakeProvider())

    def test_too_long_seconds_rejected(self):
        with self.assertRaises(ValueError):
            make_animation("x", "x.mp4", seconds=3601.0, fps=1,
                           width=64, height=48, provider=FakeProvider())

    def test_huge_width_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                make_animation("x", os.path.join(td, "v.mp4"), seconds=0.1, fps=10,
                               width=8192, height=48, keyframe_count=2,
                               provider=FakeProvider(), block=8)


class WrongSizeThumbnailProvider:
    """サムネイルだけ要求と違う大きさで返すプロバイダ。"""

    def thumbnail(self, instruction, width, height, source):
        return solid(width // 2, height // 2, (9, 9, 9))

    def keyframes(self, instruction, count, width, height, source):
        return [solid(width, height, (0, 0, 0)) for _ in range(count)]


class WrongCountProvider:
    """要求枚数を無視して 2 枚だけ返すプロバイダ。"""

    def thumbnail(self, instruction, width, height, source):
        return solid(width, height, (9, 9, 9))

    def keyframes(self, instruction, count, width, height, source):
        return [solid(width, height, (0, 0, 0)),
                solid(width, height, (250, 250, 250))]


class ProviderContractTest(unittest.TestCase):
    """プロバイダの返した物の形違いを、黙って受理せず ValueError にする（#15）。

    サムネイルの大きさ違いと、要求と違うキーフレーム枚数が素通りしていた。
    """

    def test_wrong_thumbnail_size_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                make_animation("x", os.path.join(td, "v.mp4"), seconds=0.2, fps=10,
                               width=64, height=48, keyframe_count=2,
                               provider=WrongSizeThumbnailProvider(), block=8)

    def test_wrong_keyframe_count_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                make_animation("x", os.path.join(td, "v.mp4"), seconds=0.2, fps=10,
                               width=64, height=48, keyframe_count=3,
                               provider=WrongCountProvider(), block=8)


class EncodeTimeoutTest(unittest.TestCase):
    """ffmpeg には時間制限を付け、ぶら下がったら RuntimeError で返す。"""

    def test_timeout_is_passed_and_timeout_becomes_runtime_error(self):
        seen = {}

        def fake_run(cmd, **kw):
            seen.update(kw)
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

        frame = solid(16, 16, (1, 2, 3))
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(pipeline.subprocess, "run", fake_run):
                with self.assertRaises(RuntimeError):
                    pipeline._encode([frame], 10, os.path.join(td, "v.mp4"), td)
        self.assertIn("timeout", seen)
        self.assertGreater(seen["timeout"], 0)


class EncodeOutputTest(unittest.TestCase):
    def test_failed_encoding_keeps_previous_output_and_cleans_partial_file(self):
        frame = solid(16, 16, (1, 2, 3))
        for failure in ("exit", "timeout"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as td:
                output = Path(td) / "video.mp4"
                output.write_bytes(b"existing video")
                def fake_run(cmd, **kwargs):
                    Path(cmd[-1]).write_bytes(b"partial output")
                    if failure == "timeout":
                        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])
                    return subprocess.CompletedProcess(cmd, 1, stderr="simulated disk error")
                with mock.patch.object(pipeline.shutil, "which", return_value="ffmpeg"), \
                     mock.patch.object(pipeline.subprocess, "run", side_effect=fake_run):
                    with self.assertRaises(RuntimeError):
                        pipeline._encode([frame], 10, str(output), td)
                self.assertEqual(output.read_bytes(), b"existing video")
                self.assertEqual(list(Path(td).iterdir()), [output])

    def test_success_replaces_previous_output_only_after_encoding(self):
        frame = solid(16, 16, (1, 2, 3))
        with tempfile.TemporaryDirectory() as td:
            output = Path(td) / "video.mp4"
            output.write_bytes(b"existing video")
            def fake_run(cmd, **kwargs):
                self.assertEqual(output.read_bytes(), b"existing video")
                Path(cmd[-1]).write_bytes(b"new video")
                self.assertEqual(output.read_bytes(), b"existing video")
                return subprocess.CompletedProcess(cmd, 0)
            with mock.patch.object(pipeline.shutil, "which", return_value="ffmpeg"), \
                 mock.patch.object(pipeline.subprocess, "run", side_effect=fake_run):
                pipeline._encode([frame], 10, str(output), td)
            self.assertEqual(output.read_bytes(), b"new video")
            self.assertEqual(list(Path(td).iterdir()), [output])


if __name__ == "__main__":
    unittest.main()
