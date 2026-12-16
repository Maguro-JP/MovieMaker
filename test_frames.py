import unittest

from moviemaker.frames import Frame, resize, solid, zoom_crop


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


class ResizeZoomValidationTest(unittest.TestCase):
    """大きさ 0 や scale=0 は、ゼロ除算でなく ValueError で理由を言う。

    resize の幅・高さ 0、zoom_crop の scale=0 が ZeroDivisionError で
    落ちていた。呼び出し側が捕捉する例外（ValueError）にそろえる。
    """

    def setUp(self):
        self.frame = solid(16, 16, (10, 20, 30))

    def test_resize_zero_width(self):
        with self.assertRaises(ValueError):
            resize(self.frame, 0, 16)

    def test_resize_zero_height(self):
        with self.assertRaises(ValueError):
            resize(self.frame, 16, 0)

    def test_resize_negative_width(self):
        with self.assertRaises(ValueError):
            resize(self.frame, -4, 16)

    def test_zoom_crop_zero_scale(self):
        with self.assertRaises(ValueError):
            zoom_crop(self.frame, 0, 8, 8)

    def test_zoom_crop_negative_scale(self):
        with self.assertRaises(ValueError):
            zoom_crop(self.frame, -1, 8, 8)

    def test_zoom_crop_normal_still_works(self):
        out = zoom_crop(self.frame, 1.5, 8, 8)
        self.assertEqual((out.width, out.height), (16, 16))


if __name__ == "__main__":
    unittest.main()


class TestPadOriginal(unittest.TestCase):
    def test_outer_fill_never_touches_native_pixels_or_source(self):
        from moviemaker.frames import Frame, pad_original
        native = Frame(3, 2, bytes(range(18)))
        for edge in (False, True):
            with self.subTest(edge=edge):
                before = bytes(native.data)
                work = pad_original(native, 8, 5, edge=edge)
                self.assertEqual((work.width, work.height), (8, 5))
                for x in range(8):
                    for y in range(5):
                        if 2 <= x < 5 and 1 <= y < 3:
                            self.assertEqual(work.pixel(x, y), native.pixel(x-2, y-1))
                        elif edge:
                            self.assertEqual(work.pixel(x, y),
                                             native.pixel(max(0, min(2, x-2)), max(0, min(1, y-1))))
                        else:
                            self.assertEqual(work.pixel(x, y), (0, 0, 0))
                self.assertEqual(bytes(native.data), before)
        with self.assertRaisesRegex(ValueError, "縮小"):
            pad_original(native, 2, 5)


class FrameDimensionValidationTest(unittest.TestCase):
    """Frame は 0 や負の寸法を、生成した時点で弾く（N-32）。

    従来は len(data) との一致しか見ていなかったため、0 寸法や、
    負×負で積が一致する寸法が通ってしまい、下流でゼロ除算や
    範囲外アクセスになっていた。
    """

    def test_zero_width_rejected(self):
        with self.assertRaises(ValueError):
            Frame(0, 3, b"")

    def test_zero_height_rejected(self):
        with self.assertRaises(ValueError):
            Frame(3, 0, b"")

    def test_negative_dimensions_rejected(self):
        with self.assertRaises(ValueError):
            Frame(-2, -3, bytes(18))

    def test_solid_zero_rejected(self):
        with self.assertRaises(ValueError):
            solid(0, 3, (1, 2, 3))
