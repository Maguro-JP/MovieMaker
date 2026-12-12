import os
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
    """プロバイダの返した物の形違いを、黙って受理せず ValueError にする。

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


def _solid_keys():
    return [solid(32, 24, (0, 0, 0)),
            solid(32, 24, (100, 100, 100)),
            solid(32, 24, (250, 250, 250))]


@unittest.skipUnless(FFMPEG, "ffmpeg が必要")
class MakeFromKeyframesTest(unittest.TestCase):
    """make_from_keyframes: 区間ごとの長さ・つなぎ方で組み立てる。"""

    def test_segment_allocation_dissolve_and_cut(self):
        from moviemaker.pipeline import make_from_keyframes
        keys = _solid_keys()
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v.mp4")
            result = make_from_keyframes(
                keys, out, fps=10, segment_seconds=[1.0, 0.5],
                transitions=["dissolve", "cut"], label="試験")
            self.assertTrue(os.path.isfile(out))
            # 区間1: round(1.0*10)-1 = 9 枚、区間2: cut は 0 枚。
            self.assertEqual(result.total_frames, 3 + 9)
            self.assertEqual(result.keyframes, keys)
            self.assertEqual(bytes(result.thumbnail.data), bytes(keys[0].data))
            self.assertIsNot(result.thumbnail, keys[0])
            details = {s.name: s.detail for s in result.stages}
            self.assertIn("3 枚", details["キーフレーム"])
            self.assertIn("dissolve", details["区間1"])
            self.assertIn("補完 9 枚", details["区間1"])
            self.assertIn("cut", details["区間2"])
            self.assertIn("補完 0 枚", details["区間2"])

    def test_defaults_are_one_second_inbetween(self):
        from moviemaker.pipeline import make_from_keyframes
        keys = _solid_keys()[:2]
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v.mp4")
            result = make_from_keyframes(keys, out, fps=10)
            self.assertEqual(result.total_frames, 2 + 9)
            details = {s.name: s.detail for s in result.stages}
            self.assertIn("inbetween", details["区間1"])

    def test_cut_ignores_seconds(self):
        from moviemaker.pipeline import make_from_keyframes
        keys = _solid_keys()[:2]
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v.mp4")
            result = make_from_keyframes(
                keys, out, fps=10, segment_seconds=[100.0],
                transitions=["cut"])
            self.assertEqual(result.total_frames, 2)

    def test_inbetween_fill_count(self):
        from moviemaker.pipeline import make_from_keyframes
        keys = _solid_keys()[:2]
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v.mp4")
            result = make_from_keyframes(
                keys, out, fps=10, segment_seconds=[0.5],
                transitions=["inbetween"])
            self.assertEqual(result.total_frames, 2 + 4)

    def test_dissolve_blends_linearly(self):
        from moviemaker.pipeline import _dissolve
        a = solid(16, 16, (0, 0, 0))
        b = solid(16, 16, (250, 100, 40))
        mid = _dissolve(a, b, 0.5)
        self.assertEqual(mid.pixel(0, 0), (125, 50, 20))
        quarter = _dissolve(a, b, 0.25)
        self.assertEqual(quarter.pixel(0, 0), (62, 25, 10))


class MakeFromKeyframesValidationTest(unittest.TestCase):
    def _call(self, keys, **kw):
        from moviemaker.pipeline import make_from_keyframes
        kw.setdefault("fps", 10)
        return make_from_keyframes(keys, "x.mp4", **kw)

    def test_one_keyframe_rejected(self):
        with self.assertRaises(ValueError):
            self._call(_solid_keys()[:1])

    def test_mismatched_sizes_rejected(self):
        keys = [solid(32, 24, (0, 0, 0)), solid(16, 24, (0, 0, 0))]
        with self.assertRaises(ValueError):
            self._call(keys)

    def test_odd_size_rejected(self):
        keys = [solid(33, 24, (0, 0, 0)), solid(33, 24, (9, 9, 9))]
        with self.assertRaises(ValueError):
            self._call(keys)

    def test_segment_count_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self._call(_solid_keys(), segment_seconds=[1.0])

    def test_transition_count_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self._call(_solid_keys(), transitions=["cut"])

    def test_negative_seconds_rejected(self):
        with self.assertRaises(ValueError):
            self._call(_solid_keys()[:2], segment_seconds=[-1.0])

    def test_infinite_seconds_rejected(self):
        with self.assertRaises(ValueError):
            self._call(_solid_keys()[:2], segment_seconds=[float("inf")])

    def test_unknown_transition_rejected(self):
        with self.assertRaises(ValueError):
            self._call(_solid_keys()[:2], transitions=["warp"])

    def test_bad_fps_rejected(self):
        for bad in (0, -1, float("inf"), 241):
            with self.assertRaises(ValueError):
                self._call(_solid_keys()[:2], fps=bad)

    def test_too_long_total_rejected(self):
        with self.assertRaises(ValueError):
            self._call(_solid_keys()[:2], segment_seconds=[3601.0],
                       transitions=["dissolve"])

    def test_wrong_thumbnail_size_rejected(self):
        with self.assertRaises(ValueError):
            self._call(_solid_keys()[:2], thumbnail=solid(16, 16, (0, 0, 0)))


if __name__ == "__main__":
    unittest.main()


class OriginalCanvasTest(unittest.TestCase):
    def test_smaller_requested_width_never_reduces_original(self):
        from pathlib import Path
        from moviemaker.pngcodec import write_png

        # Uneven high-frequency colors prove the interior did not get
        # resampled. One requested axis is smaller and the other is larger.
        w, h = 65, 49
        raw = bytes((13 * x + 61 * y + 29 * c) % 256
                    for y in range(h) for x in range(w) for c in range(3))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "native.png"
            out = Path(tmp) / "video.mp4"
            write_png(str(path), w, h, raw)
            before = path.read_bytes()
            result = make_animation("元絵のカメラを動かす", str(out),
                                    source_path=str(path), width=31, height=72,
                                    seconds=1, fps=8)
            self.assertEqual(path.read_bytes(), before)
            self.assertTrue(out.read_bytes())
            f = result.thumbnail
            self.assertEqual((f.width, f.height), (66, 72))
            # Left edge stays x=0; extra width is fully outside the original.
            top = (f.height - h) // 2
            interior = b"".join(bytes(f.data[y*f.width*3:(y*f.width+w)*3])
                                for y in range(top, top+h))
            self.assertEqual(interior, raw)
            self.assertEqual(f.pixel(0, 0), f.pixel(0, top))
            self.assertEqual(f.pixel(w, top), f.pixel(w-1, top))
            self.assertEqual(f.pixel(w, 71), f.pixel(w-1, top+h-1))
