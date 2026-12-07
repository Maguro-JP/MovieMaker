"""colorgrade（色の一致）の試験。"""
import unittest

from moviemaker import colorgrade
from moviemaker.frames import Frame, solid


def gradient(w: int, h: int, top: int, bottom: int) -> Frame:
    data = bytearray(w * h * 3)
    for y in range(h):
        v = top + (bottom - top) * y // max(1, h - 1)
        for x in range(w):
            i = (y * w + x) * 3
            data[i] = data[i + 1] = data[i + 2] = v
    return Frame(w, h, bytes(data))


class MeanStdTest(unittest.TestCase):
    def test_stats_of_solid(self):
        mean, std = colorgrade.frame_stats(solid(8, 8, (100, 150, 200)))
        self.assertEqual(mean, (100.0, 150.0, 200.0))
        self.assertEqual(std, (0.0, 0.0, 0.0))

    def test_match_moves_stats_to_target(self):
        src = gradient(16, 16, 40, 120)
        out = colorgrade.match_mean_std(src, (180.0, 180.0, 180.0),
                                        (20.0, 20.0, 20.0))
        mean, std = colorgrade.frame_stats(out)
        for c in range(3):
            self.assertAlmostEqual(mean[c], 180.0, delta=2.0)
            self.assertAlmostEqual(std[c], 20.0, delta=2.0)

    def test_stabilize_lands_on_keyframe_stats(self):
        a = solid(16, 16, (60, 60, 60))
        b = solid(16, 16, (200, 200, 200))
        fill = [solid(16, 16, (90, 90, 90)) for _ in range(3)]
        out = colorgrade.stabilize(fill, a, b, "mean_std")
        self.assertEqual(len(out), 3)
        mean0, _ = colorgrade.frame_stats(out[0])
        mean2, _ = colorgrade.frame_stats(out[2])
        # t=1/4 → 95, t=3/4 → 165 の近傍に乗る。
        self.assertAlmostEqual(mean0[0], 95.0, delta=3.0)
        self.assertAlmostEqual(mean2[0], 165.0, delta=3.0)

    def test_stabilize_empty(self):
        a = solid(4, 4, (0, 0, 0))
        self.assertEqual(colorgrade.stabilize([], a, a), [])


class HistogramTest(unittest.TestCase):
    def test_match_histogram_shifts_distribution(self):
        dark = gradient(16, 16, 10, 60)
        bright = gradient(16, 16, 190, 240)
        cdf_a, cdf_b = colorgrade.keyframe_cdfs(dark, bright)
        mid = colorgrade.match_histogram(dark, cdf_a, cdf_b, 1.0)
        mean, _ = colorgrade.frame_stats(mid)
        target, _ = colorgrade.frame_stats(bright)
        self.assertAlmostEqual(mean[0], target[0], delta=6.0)


class BlendLinearTest(unittest.TestCase):
    def test_midpoint_is_brighter_than_srgb_blend(self):
        black = solid(8, 8, (0, 0, 0))
        white = solid(8, 8, (255, 255, 255))
        out = colorgrade.blend_linear(black, white, 0.5)
        mean, _ = colorgrade.frame_stats(out)
        # 線形光の中点は sRGB で約 188 (単純混合の 127 より明るい)。
        self.assertGreater(mean[0], 170.0)

    def test_endpoints_exact(self):
        a = solid(8, 8, (30, 60, 90))
        b = solid(8, 8, (200, 210, 220))
        self.assertEqual(bytes(colorgrade.blend_linear(a, b, 0.0).data),
                         bytes(a.data))
        self.assertEqual(bytes(colorgrade.blend_linear(a, b, 1.0).data),
                         bytes(b.data))


if __name__ == "__main__":
    unittest.main()
