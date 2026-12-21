"""The simple scene keeps proportions at HD and starts from HD defaults."""
import os
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker.provider import _scene


def white_pixels(frame, top):
    return sum(1 for y in range(top) for x in range(frame.width) if frame.pixel(x, y) == (255, 255, 255))


class SceneProportionTest(unittest.TestCase):
    def test_clouds_cover_the_same_share_of_the_sky_at_hd(self):
        small = _scene("夕焼けの空で赤いボールが右へ進む", 320, 180, 0.5)
        large = _scene("夕焼けの空で赤いボールが右へ進む", 1280, 720, 0.5)
        share_small = white_pixels(small, 45) / (320 * 45)
        share_large = white_pixels(large, 180) / (1280 * 180)
        self.assertAlmostEqual(share_large, share_small, delta=share_small * 0.35)

    def test_ball_casts_a_shadow_on_the_ground(self):
        frame = _scene("赤いボールが右へ進む", 1280, 720, 0.0)
        ground_top = int(720 * 0.75)
        under = frame.pixel(int(1280 * 0.12), ground_top + 4)
        beside = frame.pixel(int(1280 * 0.5), ground_top + 4)
        self.assertLess(sum(under), sum(beside) * 0.8)


class InstructionDefaultsTest(unittest.TestCase):
    def test_new_videos_default_to_hd_and_24_fps(self):
        sys.argv = ["mm"]
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from moviemaker.instruction import Instructions
        panel = Instructions()
        self.assertEqual(panel.canvas.currentData(), (1280, 720))
        self.assertEqual(panel.fps.value(), 24)
        panel.deleteLater()

    def test_saved_small_canvases_can_still_be_restored(self):
        sys.argv = ["mm"]
        from PySide6.QtWidgets import QApplication
        app = QApplication.instance() or QApplication([])
        from moviemaker.instruction import Instructions
        panel = Instructions()
        for size in ((320, 180), (180, 320), (320, 320), (640, 360), (360, 640)):
            self.assertTrue(panel.select_canvas(size), size)
        panel.deleteLater()
