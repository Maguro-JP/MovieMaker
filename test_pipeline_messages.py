"""Messages that tell the user how to fix input the pipeline cannot use."""
import unittest

from moviemaker.pipeline import MIN_SIDE, too_small_message


class TooSmallMessageTest(unittest.TestCase):
    def test_names_current_size_and_minimum(self):
        message = too_small_message(7, 240)
        self.assertIn("幅 7", message)
        self.assertIn("高さ 240", message)
        self.assertIn(f"{MIN_SIDE} ピクセル以上", message)


if __name__ == "__main__":
    unittest.main()
