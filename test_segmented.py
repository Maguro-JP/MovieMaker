"""分割生成経路（pipeline.make_animation の segmented）の試験。

長い動画では全フレームをメモリに抱えず、区間ごとに部分ファイルへ
書き出して最後に連結する。従来経路とフレーム列が同一であること、
長い指定で自動的に分割経路が選ばれること、部分ファイル方式に
なっていることを確かめる。
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from moviemaker import pipeline
from moviemaker.frames import solid
from moviemaker.pipeline import make_animation

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


class SolidProvider:
    """要求枚数だけ単色のキーフレームを返す偽プロバイダ。"""

    def thumbnail(self, instruction, width, height, source):
        return source.copy() if source is not None else solid(width, height, (9, 9, 9))

    def keyframes(self, instruction, count, width, height, source):
        return [solid(width, height, (i * 80, i * 40, 10))
                for i in range(count)]


class EncodeCapture:
    """_encode と _concat_parts を差し替え、渡されたフレーム列と
    部分ファイルの使われ方を記録する。"""

    def __init__(self):
        self.encoded = []       # _encode ごとに渡されたフレーム列
        self.concat_calls = []  # _concat_parts ごとに渡された部分ファイル列

    def fake_encode(self, frames, fps, out_path, workdir):
        self.encoded.append([bytes(f.data) for f in frames])

    def fake_concat(self, part_paths, out_path, workdir):
        self.concat_calls.append(list(part_paths))

    def patch(self):
        return mock.patch.multiple(
            pipeline, _encode=self.fake_encode, _concat_parts=self.fake_concat)

    def flattened(self):
        return [data for frames in self.encoded for data in frames]


def run_captured(segmented, **kw):
    cap = EncodeCapture()
    kw.setdefault("seconds", 1.0)
    kw.setdefault("fps", 10)
    kw.setdefault("width", 64)
    kw.setdefault("height", 48)
    kw.setdefault("keyframe_count", 3)
    kw.setdefault("provider", SolidProvider())
    kw.setdefault("block", 8)
    with tempfile.TemporaryDirectory() as td:
        with cap.patch():
            result = make_animation("テストの指示", os.path.join(td, "v.mp4"),
                                    segmented=segmented, **kw)
    return cap, result


class SegmentedIdentityTest(unittest.TestCase):
    def test_frame_sequence_matches_single_path(self):
        cap_single, res_single = run_captured(False)
        cap_split, res_split = run_captured(True)
        self.assertEqual(res_single.total_frames, res_split.total_frames)
        self.assertEqual(cap_single.flattened(), cap_split.flattened())
        self.assertFalse(res_single.segmented)
        self.assertTrue(res_split.segmented)
        # 従来経路は 1 回の書き出し、分割経路は区間ごと＋連結。
        self.assertEqual(len(cap_single.encoded), 1)
        self.assertEqual(cap_single.concat_calls, [])
        self.assertEqual(len(cap_split.encoded), 2)  # キーフレーム 3 枚 = 2 区間
        self.assertEqual(len(cap_split.concat_calls), 1)
        self.assertEqual(len(cap_split.concat_calls[0]), 2)


class SegmentedAutoSelectTest(unittest.TestCase):
    def test_long_video_uses_segmented_path(self):
        # 60 秒・24fps・320x240: 推定 1440 枚 × 230400 バイト ≈ 332MB で
        # SPLIT_THRESHOLD_BYTES（256MiB）を超えるため自動で分割になる。
        # 補完そのものは本題ではないので空に差し替え、経路の選択と
        # 部分ファイル方式の形だけを見る。
        with mock.patch.object(pipeline.inbetween, "fill_segment",
                               lambda a, b, n, block=16: []):
            cap, result = run_captured(None, seconds=60.0, fps=24,
                                       width=320, height=240)
        self.assertTrue(result.segmented)
        self.assertEqual(len(cap.concat_calls), 1)
        self.assertEqual(len(cap.encoded), 2)
        # 部分ファイル方式: 1 回の書き出しが抱えるフレームは全体より少なく、
        # 合計は従来経路と同じ総フレーム数になる。
        self.assertEqual(sum(len(f) for f in cap.encoded), result.total_frames)
        self.assertTrue(all(len(f) < result.total_frames for f in cap.encoded))

    def test_short_video_stays_single_path(self):
        cap, result = run_captured(None)
        self.assertFalse(result.segmented)
        self.assertEqual(len(cap.encoded), 1)
        self.assertEqual(cap.concat_calls, [])


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe が必要")
class SegmentedRealEncodeTest(unittest.TestCase):
    def test_segmented_video_has_same_frame_count(self):
        with tempfile.TemporaryDirectory() as td:
            counts = {}
            for label, segmented in (("single", False), ("split", True)):
                out = os.path.join(td, f"{label}.mp4")
                result = make_animation(
                    "テストの指示", out, seconds=1.0, fps=10, width=64,
                    height=48, keyframe_count=3, provider=SolidProvider(),
                    block=8, segmented=segmented)
                probe = subprocess.run(
                    [FFPROBE, "-v", "error", "-count_frames",
                     "-show_entries", "stream=nb_read_frames",
                     "-of", "csv=p=0", out],
                    capture_output=True, text=True)
                counts[label] = (result.total_frames, int(probe.stdout.strip()))
            self.assertEqual(counts["single"], counts["split"])


if __name__ == "__main__":
    unittest.main()
