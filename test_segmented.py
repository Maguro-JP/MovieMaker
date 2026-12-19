"""分割生成経路（pipeline.make_animation の segmented）の試験。

長い動画では全フレームをメモリに抱えず、区間ごとに生成して
1 本のエンコードの流れへ流す。従来経路とフレーム列が同一である
こと、長い指定で自動的に分割経路が選ばれること、通しエンコード
方式（部分ファイルの連結ではない）になっていることを確かめる。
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
    """_encode（従来経路）と _open_sink（分割経路）を差し替え、
    書き出しへ渡されたフレーム列を記録する。"""

    class _Sink:
        def __init__(self, cap):
            self.cap = cap

        def write(self, frames):
            self.cap.encoded.append([bytes(f.data) for f in frames])

        def close(self):
            pass

    def __init__(self):
        self.encoded = []    # 書き出し 1 回ごとに渡されたフレーム列
        self.sink_opens = 0  # 分割経路のエンコードの流れを開いた回数

    def fake_encode(self, frames, fps, out_path, workdir, crf=18):
        # crf は統合班が _encode に足した引数。フレーム列の記録が目的
        # なので値は使わないが、呼び出し側の形に合わせて受ける。
        self.encoded.append([bytes(f.data) for f in frames])

    def fake_open_sink(self, out_path, width, height, fps, crf=18):
        self.sink_opens += 1
        return EncodeCapture._Sink(self)

    def patch(self):
        return mock.patch.multiple(
            pipeline, _encode=self.fake_encode,
            _open_sink=self.fake_open_sink)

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
        # 従来経路は全フレームを 1 回の書き出しへ渡す。分割経路は
        # エンコードの流れを 1 本だけ開き、区間ごとに分けて流す
        # （部分ファイルの連結はしないので継ぎ目ができない）。
        self.assertEqual(cap_single.sink_opens, 0)
        self.assertEqual(len(cap_single.encoded), 1)
        self.assertEqual(cap_split.sink_opens, 1)
        self.assertEqual(len(cap_split.encoded), 2)  # キーフレーム 3 枚 = 2 区間


class SegmentedAutoSelectTest(unittest.TestCase):
    def test_long_video_uses_segmented_path(self):
        # 60 秒・24fps・320x240: 推定 1440 枚 × 230400 バイト ≈ 332MB で
        # SPLIT_THRESHOLD_BYTES（256MiB）を超えるため自動で分割になる。
        # 補完そのものは本題ではないので空に差し替え、経路の選択と
        # 分割生成の形だけを見る。
        with mock.patch.object(pipeline, "_fill_segment_auto_converged",
                               return_value=([], "inbetween")):
            cap, result = run_captured(None, seconds=60.0, fps=24,
                                       width=320, height=240)
        self.assertTrue(result.segmented)
        self.assertEqual(cap.sink_opens, 1)
        self.assertEqual(len(cap.encoded), 2)
        # 分割生成: 1 回に流すフレームは全体より少なく、合計は
        # 従来経路と同じ総フレーム数になる。
        self.assertEqual(sum(len(f) for f in cap.encoded), result.total_frames)
        self.assertTrue(all(len(f) < result.total_frames for f in cap.encoded))

    def test_short_video_stays_single_path(self):
        cap, result = run_captured(None)
        self.assertFalse(result.segmented)
        self.assertEqual(cap.sink_opens, 0)
        self.assertEqual(len(cap.encoded), 1)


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
