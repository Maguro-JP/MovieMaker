import unittest

from moviemaker.frames import solid


class PixelRangeTest(unittest.TestCase):
    """pixel() は範囲外を黙って別の画素に化けさせない。

    set_pixel は範囲外を無視するが、読み取る側は「違う画素を返す」のが
    一番悪い。負の座標が末尾の画素を返していたのを IndexError にする。
    """

    def setUp(self):
        self.frame = solid(4, 3, (10, 20, 30))
        self.frame.set_pixel(3, 2, (1, 2, 3))

    def test_in_range(self):
        self.assertEqual(self.frame.pixel(0, 0), (10, 20, 30))
        self.assertEqual(self.frame.pixel(3, 2), (1, 2, 3))

    def test_negative_x(self):
        with self.assertRaises(IndexError):
            self.frame.pixel(-1, 0)

    def test_negative_y(self):
        with self.assertRaises(IndexError):
            self.frame.pixel(0, -1)

    def test_x_too_large(self):
        with self.assertRaises(IndexError):
            self.frame.pixel(4, 0)

    def test_y_too_large(self):
        with self.assertRaises(IndexError):
            self.frame.pixel(0, 3)


if __name__ == "__main__":
    unittest.main()
