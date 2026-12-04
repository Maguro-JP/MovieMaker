import unittest

from moviemaker import inbetween
from moviemaker.frames import (Frame, color_centroid, fill_circle,
                               mean_abs_diff, solid)

W, H = 96, 64
BLACK = (10, 10, 10)


def disc(cx: float) -> Frame:
    frame = solid(W, H, (255, 255, 255))
    fill_circle(frame, cx, H / 2, 9, BLACK)
    return frame


class InbetweenTest(unittest.TestCase):
    def setUp(self):
        self.a = disc(30)
        self.b = disc(62)

    def test_mid_frame_object_is_between(self):
        mid = inbetween.interpolate(self.a, self.b, 0.5, block=8)
        centroid = color_centroid(mid, BLACK)
        self.assertIsNotNone(centroid)
        # 物体は両端の間（真ん中付近）に来る。ディゾルブなら重心は
        # 両端の二山になって真ん中には来ない。
        self.assertAlmostEqual(centroid[0], 46, delta=6)

    def test_mid_frame_is_closer_to_both_than_they_are_to_each_other(self):
        mid = inbetween.interpolate(self.a, self.b, 0.5, block=8)
        base = mean_abs_diff(self.a, self.b)
        self.assertLess(mean_abs_diff(mid, self.a), base)
        self.assertLess(mean_abs_diff(mid, self.b), base)

    def test_fill_segment_count_and_order(self):
        frames = inbetween.fill_segment(self.a, self.b, 4, block=8)
        self.assertEqual(len(frames), 4)
        xs = [color_centroid(f, BLACK)[0] for f in frames]
        self.assertEqual(xs, sorted(xs))
        self.assertTrue(30 < xs[0] < xs[-1] < 62)

    def test_large_motion_still_lands_between(self):
        # 直径を超える大きな動きでも、物体は両端の間に現れる。
        a, b = disc(20), disc(76)
        mid = inbetween.interpolate(a, b, 0.5, block=8)
        centroid = color_centroid(mid, BLACK)
        self.assertIsNotNone(centroid)
        self.assertAlmostEqual(centroid[0], 48, delta=6)

    def test_fill_segment_zero(self):
        self.assertEqual(inbetween.fill_segment(self.a, self.b, 0), [])

    def test_size_mismatch_rejected(self):
        small = solid(32, 32, (0, 0, 0))
        with self.assertRaises(ValueError):
            inbetween.interpolate(self.a, small, 0.5)

    def test_bad_t_rejected(self):
        with self.assertRaises(ValueError):
            inbetween.interpolate(self.a, self.b, 1.5)


def band_signal(frame, x0, x1):
    """帯の中の「色の濃さ」(r - max(g, b)) の内訳 (濃い, 薄い, 合計)。"""
    strong = faint = signal = 0
    d = frame.data
    for y in range(frame.height):
        base = y * frame.width * 3
        for x in range(x0, x1):
            i = base + x * 3
            s = d[i] - max(d[i + 1], d[i + 2])
            if s > 130:
                strong += 1
                signal += s
            elif s > 40:
                faint += 1
                signal += s
    return strong, faint, signal


class GhostTest(unittest.TestCase):
    """大きな変形・消滅で薄い残像（二重像）が出ないことの試験。"""

    W2, H2 = 160, 120
    RED = (220, 40, 40)

    def keyframe(self, cx, r):
        frame = solid(self.W2, self.H2, (255, 255, 255))
        fill_circle(frame, cx, self.H2 / 2, r, self.RED)
        return frame

    def test_large_move_and_grow_leaves_no_ghost(self):
        # 70px 移動しながら半径 9→15 に拡大する大きな変形。
        a, b = self.keyframe(25, 9), self.keyframe(95, 15)
        mid = inbetween.interpolate(a, b, 0.5, block=8)
        left = band_signal(mid, 13, 37)    # a の位置
        center = band_signal(mid, 46, 74)  # 真の中間位置
        right = band_signal(mid, 78, 112)  # b の位置
        self.assertGreater(center[0], 400, "中間に実体の円が無い")
        self.assertLess(left[2] + right[2], center[2] * 0.2,
                        "両端位置に残像が残っている")

    def test_disappearing_object_leaves_no_ghost(self):
        # a にだけあり b では消えている物は、中間では近い方にだけ
        # 姿があり、半分の濃さで居座ったりしない。
        a = self.keyframe(25, 9)
        empty = solid(self.W2, self.H2, (255, 255, 255))
        mid = inbetween.interpolate(a, empty, 0.5, block=8)
        self.assertLess(band_signal(mid, 13, 37)[2], 2000,
                        "消えた物が中間に残像で残っている")
        near = inbetween.interpolate(a, empty, 0.25, block=8)
        self.assertGreater(band_signal(near, 13, 37)[0], 150,
                           "a に近い時刻では物が実体で残っていない")


class ReliableTest(unittest.TestCase):
    """前後一致（forward-backward）の判定の試験。"""

    def test_consistent_fields_are_reliable(self):
        field_ab = [(10, 0), (10, 0)]
        field_ba = [(-10, 0), (-10, 0)]
        ok = inbetween._reliable(2, 1, 16, field_ab, [0.0, 0.0], field_ba)
        self.assertEqual(ok, [True, True])

    def test_contradictory_fields_are_unreliable(self):
        field_ab = [(10, 0), (10, 0)]
        field_ba = [(10, 0), (10, 0)]  # 逆向きになっていない
        ok = inbetween._reliable(2, 1, 16, field_ab, [0.0, 0.0], field_ba)
        self.assertEqual(ok, [False, False])

    def test_bad_match_is_unreliable_even_if_consistent(self):
        field_ab = [(10, 0), (10, 0)]
        field_ba = [(-10, 0), (-10, 0)]
        ok = inbetween._reliable(2, 1, 16, field_ab, [50.0, 50.0], field_ba)
        self.assertEqual(ok, [False, False])


class ParameterValidationTest(unittest.TestCase):
    """block と step の不正な値は、ゼロ除算や無意味な場でなく ValueError。"""

    def setUp(self):
        self.a = disc(30)
        self.b = disc(62)

    def test_zero_block_estimate(self):
        with self.assertRaises(ValueError):
            inbetween.estimate_motion(self.a, self.b, block=0)

    def test_negative_block_estimate(self):
        with self.assertRaises(ValueError):
            inbetween.estimate_motion(self.a, self.b, block=-4)

    def test_zero_step_estimate(self):
        with self.assertRaises(ValueError):
            inbetween.estimate_motion(self.a, self.b, block=8, step=0)

    def test_negative_step_estimate(self):
        with self.assertRaises(ValueError):
            inbetween.estimate_motion(self.a, self.b, block=8, step=-1)

    def test_zero_block_interpolate(self):
        with self.assertRaises(ValueError):
            inbetween.interpolate(self.a, self.b, 0.5, block=0)

    def test_zero_block_fill_segment(self):
        with self.assertRaises(ValueError):
            inbetween.fill_segment(self.a, self.b, 1, block=0)


class MotionGridValidationTest(unittest.TestCase):
    """interpolate に渡す motion の格子が絵と合わなければ ValueError。

    格子の小さい motion を渡すと、計画表の参照がはみ出して IndexError に
    なっていた。推定の結果（_estimate の返す格子）以外を受け付けない。
    """

    def setUp(self):
        self.a = disc(30)
        self.b = disc(62)

    def test_mismatched_grid_rejected(self):
        bad = ((1, 1, [(0, 0)], [0.0]), (1, 1, [(0, 0)], [0.0]))
        with self.assertRaises(ValueError):
            inbetween.interpolate(self.a, self.b, 0.5, bad, block=16)

    def test_short_field_rejected(self):
        cols = (self.a.width + 15) // 16
        rows = (self.a.height + 15) // 16
        short = ((cols, rows, [(0, 0)], [0.0] * (cols * rows)),
                 (cols, rows, [(0, 0)] * (cols * rows), [0.0] * (cols * rows)))
        with self.assertRaises(ValueError):
            inbetween.interpolate(self.a, self.b, 0.5, short, block=16)

    def test_estimated_motion_still_accepted(self):
        motion = (inbetween._estimate(self.a, self.b, 16, 10, 2),
                  inbetween._estimate(self.b, self.a, 16, 10, 2))
        out = inbetween.interpolate(self.a, self.b, 0.5, motion, block=16)
        self.assertEqual((out.width, out.height), (self.a.width, self.a.height))


if __name__ == "__main__":
    unittest.main()
