"""境目対策（統合候補C）の回帰試験。

第15班（区間の境目）と第4班（色の一致）の実測に基づく手当てが
pipeline に入っていることを固定する。

- dissolve の時刻への smoothstep（境目の速度段差対策）
- 動き補完の末尾収束（終端キーフレームへの最後の 1 歩の段差対策）
- 動き補完区間への色の安定化（平均・標準偏差方式）の配線
- ディゾルブ区間には色の安定化を掛けないこと
"""
import os
import tempfile
import unittest
from unittest import mock

from moviemaker import colorgrade, inbetween, pipeline
from moviemaker.frames import fill_circle, solid
from moviemaker.pipeline import (_dissolve, _fill_segment_auto_converged,
                                 _smoothstep, make_from_keyframes)


def mad(x, y):
    return sum(abs(p - q) for p, q in zip(x.data, y.data)) / len(x.data)


class SmoothstepTest(unittest.TestCase):
    def test_endpoints_and_midpoint(self):
        self.assertEqual(_smoothstep(0.0), 0.0)
        self.assertEqual(_smoothstep(1.0), 1.0)
        self.assertEqual(_smoothstep(0.5), 0.5)

    def test_symmetric_and_slower_at_ends(self):
        for t in (0.1, 0.25, 0.4):
            self.assertAlmostEqual(_smoothstep(t) + _smoothstep(1.0 - t), 1.0)
        # 両端では線形よりゆっくり進む（境目で速度が段にならない）。
        self.assertLess(_smoothstep(0.2), 0.2)
        self.assertGreater(_smoothstep(0.8), 0.8)


class TailConvergenceTest(unittest.TestCase):
    """動きの取れない絵では素の補完は終端キーに一致せず、残差が
    最後の 1 歩に集中する。末尾収束で最終フレームが b へ寄ること。"""

    def _pair(self):
        a = solid(64, 48, (10, 20, 30))
        b = solid(64, 48, (10, 20, 30))
        fill_circle(a, 16, 24, 8, (240, 240, 240))
        fill_circle(b, 48, 24, 8, (240, 240, 240))
        return a, b

    def test_last_frame_approaches_keyframe(self):
        a, b = self._pair()
        plain, mode = inbetween.fill_segment_auto(a, b, 60, block=8)
        conv, cmode = _fill_segment_auto_converged(a, b, 60, block=8)
        self.assertEqual(mode, "inbetween")
        self.assertEqual(cmode, "inbetween")
        self.assertEqual(len(plain), len(conv))
        self.assertLess(mad(conv[-1], b), mad(plain[-1], b))
        # 先頭側はほぼ素の補完のまま（末尾だけを寄せる。色の安定化の
        # 丸めで ±1 段程度は動くので、平均差の小ささで見る）。
        self.assertLess(mad(conv[0], plain[0]), 1.0)

    def test_short_fill_has_no_tail_blend(self):
        # 補完が少ない区間では末尾収束を掛けない（色の安定化だけが
        # 掛かる）。安定化は補完フレームのコントラストを戻すため
        # 素の補完とは一致しないが、末尾収束まで含めた結果とは
        # 末尾フレームが b へ寄っていない点で区別できる。
        a, b = self._pair()
        plain, mode = inbetween.fill_segment_auto(a, b, 10, block=8)
        conv, _ = _fill_segment_auto_converged(a, b, 10, block=8)
        if mode == "inbetween":
            expected = colorgrade.stabilize(plain, a, b, "mean_std")
            self.assertEqual([bytes(f.data) for f in conv],
                             [bytes(f.data) for f in expected])


class StabilizeWiringTest(unittest.TestCase):
    """色の安定化は動き補完の区間にだけ掛かり、ディゾルブには
    掛からないこと（第4班の申し送り）。配線だけを見るため
    fill_segment_auto は差し替える。"""

    def test_inbetween_frames_are_stabilized(self):
        a = solid(16, 16, (60, 60, 60))
        b = solid(16, 16, (200, 200, 200))
        off_line = [solid(16, 16, (90, 90, 90)) for _ in range(3)]
        with mock.patch.object(inbetween, "fill_segment_auto",
                               lambda x, y, n, block=16: (list(off_line),
                                                          "inbetween")):
            out, mode = _fill_segment_auto_converged(a, b, 3)
        self.assertEqual(mode, "inbetween")
        means = [colorgrade.frame_stats(f)[0][0] for f in out]
        # t=1/4, 2/4, 3/4 の直線上の値（95 / 130 / 165）に乗る。
        for got, want in zip(means, (95.0, 130.0, 165.0)):
            self.assertAlmostEqual(got, want, delta=3.0)

    def test_dissolve_frames_are_not_stabilized(self):
        a = solid(16, 16, (60, 60, 60))
        b = solid(16, 16, (200, 200, 200))
        frames = [solid(16, 16, (90, 90, 90)) for _ in range(3)]
        with mock.patch.object(inbetween, "fill_segment_auto",
                               lambda x, y, n, block=16: (list(frames),
                                                          "dissolve")):
            out, mode = _fill_segment_auto_converged(a, b, 3)
        self.assertEqual(mode, "dissolve")
        self.assertEqual([bytes(f.data) for f in out],
                         [bytes(f.data) for f in frames])


class DissolveSmoothstepTest(unittest.TestCase):
    """make_from_keyframes の dissolve 区間が、線形ではなく
    smoothstep の時刻で混合されること。"""

    def test_dissolve_uses_smoothstep_time(self):
        a = solid(16, 16, (0, 0, 0))
        b = solid(16, 16, (250, 250, 250))
        captured = {}

        def fake_encode(frames, fps, out_path, workdir, crf=18):
            captured["frames"] = frames

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(pipeline, "_encode", fake_encode):
                # ちらつき補正（統合で既定になった別機能）は、混合の
                # 時刻そのものを見るこの試験の対象外なので切る。
                make_from_keyframes(
                    [a, b], os.path.join(td, "v.mp4"), fps=10,
                    segment_seconds=[0.5], transitions=["dissolve"],
                    flicker_fix=False)
        frames = captured["frames"]
        self.assertEqual(len(frames), 6)  # キー 2 枚 + 補完 4 枚
        # 補完 1 枚目: 線形なら t=0.2 で 50、smoothstep では
        # t=0.104 で 26 になる。
        self.assertEqual(frames[1].pixel(0, 0),
                         _dissolve(a, b, _smoothstep(0.2)).pixel(0, 0))
        self.assertNotEqual(frames[1].pixel(0, 0),
                            _dissolve(a, b, 0.2).pixel(0, 0))


if __name__ == "__main__":
    unittest.main()
