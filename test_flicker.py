"""ちらつき補正（フレーム平均のゲイン補正、moviemaker/flicker.py）の試験。

- 移動平均が第11班の物差し（端を端の値で埋める移動平均）と同じ定義
  であること。
- 明暗が交互に振れる系列で、第11班の物差し（移動平均で detrending
  した残差 RMS）が下がること。
- 空間方向は無加工であること: 同じ絵柄にゲインだけ変えた系列は、
  補正後に元の絵柄へほぼ一致する（ぼかしではこうならない）。
- 一定の明るさの系列・2 枚以下の列は無補正と等しいこと。入力の
  フレームを書き換えないこと。
- pipeline の配線: 既定で補正がかかり、flicker_fix=False で切れる
  こと。ステージの説明に補正が記録されること。
"""
from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock

from moviemaker import flicker, pipeline
from moviemaker.frames import Frame, mean_abs_diff, solid
from moviemaker.pipeline import make_animation, make_from_keyframes


def _brute_moving_average(values, win):
    """試験側の素直な実装（端埋め＋窓ごとの平均）との突き合わせ用。"""
    n = len(values)
    if n < 3:
        return list(values)
    pad = win // 2
    padded = [values[0]] * pad + list(values) + [values[-1]] * pad
    return [sum(padded[i:i + win]) / win for i in range(n)]


def _luma_flicker_rms(frames) -> float:
    """第11班の物差し: フレーム平均輝度を移動平均で detrending した残差 RMS。"""
    series = []
    for fr in frames:
        r, g, b = flicker.channel_means(fr)
        series.append(0.299 * r + 0.587 * g + 0.114 * b)
    trend = flicker.moving_average(series, flicker.DEFAULT_WINDOW)
    resid = [v - t for v, t in zip(series, trend)]
    return (sum(v * v for v in resid) / len(resid)) ** 0.5


def _pattern_frame(width: int, height: int, gain: float) -> Frame:
    """勾配＋市松の絵柄を gain 倍した絵（画素の並びは gain に依らない）。"""
    data = bytearray()
    for y in range(height):
        for x in range(width):
            base = 70 + (x * 60 // max(1, width - 1)) + ((x + y) % 2) * 25
            data += bytes(min(255, int(base * gain)) for _ in range(3))
    return Frame(width, height, data)


class MovingAverageTest(unittest.TestCase):
    def test_matches_brute_force(self):
        values = [3.0, 10.0, 4.0, 40.0, 41.0, 39.0, 90.0, 12.0, 11.0, 13.0]
        for win in (1, 3, 5, 13):
            got = flicker.moving_average(values, win)
            exp = _brute_moving_average(values, win)
            self.assertEqual(len(got), len(values))
            for g, e in zip(got, exp):
                self.assertAlmostEqual(g, e, places=9)

    def test_short_series_is_identity_copy(self):
        values = [5.0, 9.0]
        got = flicker.moving_average(values, 13)
        self.assertEqual(got, values)
        self.assertIsNot(got, values)


class GainCorrectionTest(unittest.TestCase):
    def test_alternating_gain_flicker_is_reduced(self):
        frames = [_pattern_frame(32, 24, 1.25 if t % 2 == 0 else 0.75)
                  for t in range(24)]
        before = _luma_flicker_rms(frames)
        fixed = flicker.correct_frames(frames)
        after = _luma_flicker_rms(fixed)
        self.assertGreater(before, 5.0)
        # 実測では −50〜−64%。合成した交互ゲインでも半分以下になること。
        self.assertLess(after, before * 0.5)

    def test_spatial_pattern_is_preserved(self):
        plain = _pattern_frame(32, 24, 1.0)
        frames = [_pattern_frame(32, 24, 1.25 if t % 2 == 0 else 0.75)
                  for t in range(48)]
        fixed = flicker.correct_frames(frames)
        # 補正後は内側のフレームが「ゲイン 1.0 の元の絵柄」にほぼ
        # 一致する。ぼかし等の空間加工では市松が潰れて差が大きく
        # なる。端の数フレームは移動平均の端埋めの影響が残るため
        # 対象から外す（第11班の留保どおり、窓の端は目標が寄る）。
        for fr in fixed[12:-12]:
            self.assertLess(mean_abs_diff(fr, plain), 4.0)

    def test_constant_series_is_unchanged(self):
        frames = [solid(16, 16, (80, 90, 100)) for _ in range(10)]
        fixed = flicker.correct_frames(frames)
        for src, out in zip(frames, fixed):
            self.assertEqual(bytes(out.data), bytes(src.data))
            self.assertIsNot(out, src)

    def test_inputs_are_not_mutated(self):
        frames = [_pattern_frame(16, 16, 1.25 if t % 2 == 0 else 0.75)
                  for t in range(12)]
        snapshot = [bytes(fr.data) for fr in frames]
        flicker.correct_frames(frames)
        self.assertEqual([bytes(fr.data) for fr in frames], snapshot)

    def test_black_channel_does_not_break(self):
        frames = [solid(16, 16, (0, 100, 0) if t % 2 == 0 else (0, 60, 0))
                  for t in range(12)]
        fixed = flicker.correct_frames(frames)
        for fr in fixed:
            self.assertEqual(set(fr.data[0::3]), {0})
            self.assertEqual(set(fr.data[2::3]), {0})

    def test_strength_zero_is_identity(self):
        frames = [_pattern_frame(16, 16, 1.25 if t % 2 == 0 else 0.75)
                  for t in range(12)]
        fixed = flicker.correct_frames(frames, strength=0.0)
        for src, out in zip(frames, fixed):
            self.assertEqual(bytes(out.data), bytes(src.data))

    def test_strength_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            flicker.correct_frames([solid(16, 16, (1, 2, 3))], strength=1.5)

    def test_two_frames_or_less_unchanged(self):
        frames = [solid(16, 16, (10, 10, 10)), solid(16, 16, (200, 200, 200))]
        fixed = flicker.correct_frames(frames)
        for src, out in zip(frames, fixed):
            self.assertEqual(bytes(out.data), bytes(src.data))
        self.assertEqual(flicker.correct_frames([]), [])


class _FakeProvider:
    """黒→白の 2 枚を返すだけの偽プロバイダ（test_pipeline と同じ形）。"""

    def thumbnail(self, instruction, width, height, source):
        return solid(width, height, (9, 9, 9))

    def keyframes(self, instruction, count, width, height, source):
        return [solid(width, height, (0, 0, 0)),
                solid(width, height, (250, 250, 250))][:count]


def _capture_encode():
    """pipeline._encode を、渡されたフレーム列を記録する物に差し替える。"""
    captured = []

    def fake_encode(frames, fps, out_path, workdir, crf=None):
        captured.append([bytes(fr.data) for fr in frames])
        with open(out_path, "wb") as fh:
            fh.write(b"fake")

    return captured, fake_encode


class PipelineWiringTest(unittest.TestCase):
    def _run_animation(self, **kw):
        captured, fake = _capture_encode()

        def fake_concat(part_paths, out_path, workdir):
            with open(out_path, "wb") as fh:
                fh.write(b"fake")

        class _FakeSink:
            """分割経路の通しエンコード（_FrameSink）の差し替え。

            境界統合で分割経路は部分ファイル＋連結から 1 本の流れへの
            書き出しに変わったため、捕捉も _open_sink 側で行う。
            write されたフレーム列を _encode と同じ captured へ積む。
            """

            def __init__(self, out_path):
                self.out_path = out_path

            def write(self, frames):
                captured.append([bytes(fr.data) for fr in frames])

            def close(self):
                with open(self.out_path, "wb") as fh:
                    fh.write(b"fake")

        def fake_open_sink(out_path, width, height, fps, crf=None):
            return _FakeSink(out_path)

        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v.mp4")
            with mock.patch.object(pipeline, "_encode", fake), \
                    mock.patch.object(pipeline, "_concat_parts", fake_concat), \
                    mock.patch.object(pipeline, "_open_sink", fake_open_sink):
                result = make_animation(
                    "x", out, seconds=1.0, fps=10, width=64, height=48,
                    keyframe_count=2, provider=_FakeProvider(), block=8, **kw)
        return result, captured

    def test_default_applies_and_records_correction(self):
        result, captured = self._run_animation()
        details = {s.name: s.detail for s in result.stages}
        self.assertIn("ちらつき補正", details["補完"])
        self.assertEqual(len(captured), 1)
        self.assertEqual(len(captured[0]), 10)

    def test_opt_out_skips_correction(self):
        on, captured_on = self._run_animation()
        off, captured_off = self._run_animation(flicker_fix=False)
        details_off = {s.name: s.detail for s in off.stages}
        self.assertNotIn("ちらつき補正", details_off["補完"])
        self.assertEqual(len(captured_on[0]), len(captured_off[0]))
        # 補正ありの列は、補正なしの列とどこかで違うこと。
        self.assertNotEqual(captured_on[0], captured_off[0])

    def test_segmented_path_also_corrects(self):
        result, captured = self._run_animation(segmented=True)
        details = {s.name: s.detail for s in result.stages}
        self.assertIn("ちらつき補正", details["補完"])
        self.assertTrue(captured)
        total = sum(len(part) for part in captured)
        self.assertEqual(total, 10)

    def test_segmented_matches_single_path_with_correction(self):
        # 補正比を部分ごとに決めると一括経路とフレーム列がずれる
        # （test_segmented の同一性試験が落ちた）。全編の平均から
        # 決めることで、補正ありでも両経路が一致することの回帰試験。
        _r1, cap_single = self._run_animation()
        _r2, cap_split = self._run_animation(segmented=True)
        flat_single = [b for part in cap_single for b in part]
        flat_split = [b for part in cap_split for b in part]
        self.assertEqual(flat_single, flat_split)

    def test_from_keyframes_pulls_means_together(self):
        keys = [solid(32, 24, (20, 20, 20)),
                solid(32, 24, (230, 230, 230)),
                solid(32, 24, (20, 20, 20))]
        key_bytes = [bytes(k.data) for k in keys]
        captured, fake = _capture_encode()
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v.mp4")
            with mock.patch.object(pipeline, "_encode", fake):
                result = make_from_keyframes(
                    keys, out, fps=10, transitions=["cut", "cut"])
        self.assertEqual(len(captured), 1)
        frames = captured[0]
        self.assertEqual(len(frames), 3)
        n = 32 * 24
        means = [sum(f[0::3]) / n for f in frames]
        # 明るいキーは暗く、暗いキーは明るく、目標（移動平均）へ寄る。
        self.assertLess(means[1], 100.0)
        self.assertGreater(means[0], 20.0)
        self.assertGreater(means[2], 20.0)
        # 渡されたキーフレーム自体は書き換えられていない。
        self.assertEqual([bytes(k.data) for k in result.keyframes], key_bytes)
        details = {s.name: s.detail for s in result.stages}
        self.assertIn("ちらつき補正", details["書き出し"])

    def test_from_keyframes_opt_out_keeps_frames_identical(self):
        keys = [solid(32, 24, (20, 20, 20)),
                solid(32, 24, (230, 230, 230)),
                solid(32, 24, (20, 20, 20))]
        captured, fake = _capture_encode()
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v.mp4")
            with mock.patch.object(pipeline, "_encode", fake):
                make_from_keyframes(keys, out, fps=10,
                                    transitions=["cut", "cut"],
                                    flicker_fix=False)
        self.assertEqual(captured[0], [bytes(k.data) for k in keys])


class CliToggleTest(unittest.TestCase):
    def test_cli_passes_flicker_flag(self):
        from moviemaker import __main__ as mm_main

        def run(argv):
            captured = {}

            def fake_make(instruction, out, **kw):
                captured.update(kw)

                class R:
                    stages = []
                    video_path = out
                    total_frames = 0
                return R()

            with tempfile.TemporaryDirectory() as td:
                with mock.patch.object(mm_main, "make_animation", fake_make):
                    rc = mm_main.main([*argv, "-o", os.path.join(td, "v.mp4")])
            self.assertEqual(rc, 0)
            return captured

        self.assertTrue(run(["指示"])["flicker_fix"])
        self.assertFalse(run(["指示", "--no-flicker-fix"])["flicker_fix"])


if __name__ == "__main__":
    unittest.main()
