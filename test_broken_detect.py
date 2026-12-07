"""壊れ検出（moviemaker/broken_detect.py）の試験。

第21班の実測（runs/quality-tuning/broken-detect/）で 13 件の実物を
分けた指標と閾値を、本体へ移した実装でも保つことを合成フレームで
確かめる。実物との照合（判定・理由・指標が全件一致）は統合時に
実施済みで、記録は PROGRESS.md の「統合候補B 検出＋黒対策」節。
"""
import os
import random
import tempfile
import unittest

from moviemaker.broken_detect import is_black_frame, judge, judge_frame
from moviemaker.frames import Frame, solid
from moviemaker.pngcodec import write_png
from moviemaker.provider import _scene


class JudgeFrameTest(unittest.TestCase):
    def test_solid_black_is_broken_blank_black(self):
        r = judge_frame(solid(64, 48, (0, 0, 0)))
        self.assertEqual(r["verdict"], "broken")
        self.assertIn("blank_black", r["reasons"])
        self.assertEqual(r["metrics"]["black_ratio"], 1.0)

    def test_solid_white_is_broken_blank_white(self):
        r = judge_frame(solid(64, 48, (255, 255, 255)), "none")
        self.assertEqual(r["verdict"], "broken")
        self.assertIn("blank_white", r["reasons"])

    def test_flat_gray_is_broken_flat(self):
        r = judge_frame(solid(64, 48, (128, 128, 128)), "none")
        self.assertEqual(r["verdict"], "broken")
        self.assertIn("flat_no_content", r["reasons"])

    def test_noise_is_broken_unstructured(self):
        rng = random.Random(3)
        frame = Frame(64, 48,
                      bytes(rng.randrange(256) for _ in range(64 * 48 * 3)))
        r = judge_frame(frame, "none")
        self.assertEqual(r["verdict"], "broken")
        self.assertIn("noise_or_unstructured", r["reasons"])

    def test_scenery_scene_is_ok(self):
        frame = _scene("青い空の下、赤いボールが左から右へ転がる",
                       320, 240, 0.0)
        r = judge_frame(frame)
        self.assertEqual(r["verdict"], "ok")
        self.assertEqual(r["reasons"], [])

    def test_missing_elements_flagged_with_scenery_profile(self):
        # 青一色: 空はあるが、草と赤いボールが無い。
        r = judge_frame(solid(64, 48, (40, 90, 220)))
        self.assertEqual(r["verdict"], "broken")
        self.assertIn("missing_element:green_low", r["reasons"])
        self.assertIn("missing_element:red_any", r["reasons"])
        self.assertNotIn("missing_element:sky_blue_top", r["reasons"])

    def test_profile_none_skips_element_checks(self):
        r = judge_frame(solid(64, 48, (40, 90, 220)), "none")
        self.assertFalse(
            any(x.startswith("missing_element") for x in r["reasons"]))

    def test_metrics_keys_present(self):
        r = judge_frame(solid(64, 48, (10, 20, 30)), "none")
        for key in ("white_ratio", "black_ratio", "lum_std", "hf_ratio",
                    "block_cv", "elements"):
            self.assertIn(key, r["metrics"])
        for key in ("sky_blue_top", "green_low", "red_any"):
            self.assertIn(key, r["metrics"]["elements"])


class IsBlackFrameTest(unittest.TestCase):
    def test_solid_black(self):
        self.assertTrue(is_black_frame(solid(64, 48, (0, 0, 0))))

    def test_solid_white_is_not_black(self):
        self.assertFalse(is_black_frame(solid(64, 48, (250, 250, 250))))

    def test_dark_gray_is_not_black(self):
        # 黒の定義は各チャンネル 0.04 未満。グレー 30 は黒ではない。
        self.assertFalse(is_black_frame(solid(64, 48, (30, 30, 30))))

    def test_mostly_black(self):
        w, h = 100, 100
        data = bytearray(bytes((0, 0, 0)) * (w * 90))
        data += bytearray(bytes((255, 255, 255)) * (w * 10))
        self.assertTrue(is_black_frame(Frame(w, h, bytes(data))))

    def test_half_black_is_not_black_frame(self):
        w, h = 100, 100
        data = bytearray(bytes((0, 0, 0)) * (w * 50))
        data += bytearray(bytes((255, 255, 255)) * (w * 50))
        self.assertFalse(is_black_frame(Frame(w, h, bytes(data))))


class JudgeFileTest(unittest.TestCase):
    def test_judge_reads_png(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "x.png")
            frame = solid(32, 24, (0, 0, 0))
            write_png(path, frame.width, frame.height, bytes(frame.data))
            r = judge(path)
            self.assertEqual(r["file"], path)
            self.assertEqual(r["verdict"], "broken")
            self.assertIn("blank_black", r["reasons"])


if __name__ == "__main__":
    unittest.main()
