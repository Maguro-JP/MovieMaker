"""Messages that tell the user how to fix input the pipeline cannot use."""
import unittest

import os
import tempfile

from moviemaker.frames import solid
from moviemaker.pipeline import MIN_SIDE, make_from_keyframes, too_small_message


class TooSmallMessageTest(unittest.TestCase):
    def test_names_current_size_and_minimum(self):
        message = too_small_message(7, 240)
        self.assertIn("幅 7", message)
        self.assertIn("高さ 240", message)
        self.assertIn(f"{MIN_SIDE} ピクセル以上", message)


class MismatchedKeyframeMessageTest(unittest.TestCase):
    def test_names_which_frame_and_both_sizes(self):
        keys = [solid(32, 24, (0, 0, 0)), solid(32, 24, (9, 9, 9)), solid(40, 24, (5, 5, 5))]
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError) as cm:
                make_from_keyframes(keys, os.path.join(d, "o.mp4"))
        message = str(cm.exception)
        self.assertIn("32×24", message)
        self.assertIn("3 枚目は 40×24", message)
        self.assertIn("同じ大きさにそろえて", message)


if __name__ == "__main__":
    unittest.main()
