"""描いた絵の端に付いた、白や黒の一色の帯を切り落とす。"""
import unittest

try:
    import numpy
    from PIL import Image
except ImportError:  # pragma: no cover
    numpy = None

from moviemaker.generate_ai import without_margins


def scene(width=320, height=180, sky=170):
    """上が空、下が地面の、少しざらついた絵。"""
    made = numpy.random.default_rng(3).normal(0, 10, (height, width, 3))
    made += numpy.linspace(sky, 90, height)[:, None, None]
    return made.clip(0, 255)


def picture(pixels):
    return Image.fromarray(pixels.round().astype("uint8"))


@unittest.skipIf(numpy is None, "numpy と Pillow が要ります")
class MarginTest(unittest.TestCase):
    def test_a_plain_band_at_the_edge_is_cut_off(self):
        for color in (248, 3):
            for side in ("上", "下", "左", "右", "上下"):
                with self.subTest(side, color=color):
                    pixels = scene()
                    for rows, name in ((slice(0, 6), "上"), (slice(-5, None), "下")):
                        if name in side:
                            pixels[rows] = color
                    for columns, name in ((slice(0, 9), "左"), (slice(-8, None), "右")):
                        if name in side:
                            pixels[:, columns] = color
                    made = without_margins(picture(pixels))
                    self.assertEqual(made.size, (320, 180))
                    inside = numpy.asarray(made.convert("L"), dtype=float)
                    for line in (inside[0], inside[-1], inside[:, 0], inside[:, -1]):
                        self.assertGreater(abs(line.mean() - color), 40)

    def test_the_shape_of_things_is_kept(self):
        """上だけを切って引き伸ばすと、人が縦に伸びる。切った分だけ、横も切る。"""
        pixels = scene()
        pixels[:18] = 250  # 1 割
        pixels[90:130, 140:180] = 255, 0, 0  # 40×40 の赤い四角
        made = numpy.asarray(without_margins(picture(pixels)), dtype=float)
        red = (made[..., 0] > 200) & (made[..., 1] < 80)
        high, wide = red.any(1).sum(), red.any(0).sum()
        self.assertAlmostEqual(high, wide, delta=2)
        self.assertGreater(high, 42)

    def test_a_picture_without_a_band_is_not_touched(self):
        snow = scene(sky=252)  # 白い空から、だんだん暗くなる
        snow[:30] = 250
        snow[30:60] = numpy.linspace(250, 200, 30)[:, None, None]
        face = numpy.full((180, 320, 3), 250.)  # 白い背景の前の、丸い頭
        rows, columns = numpy.mgrid[:180, :320]
        face[(rows - 100) ** 2 + (columns - 160) ** 2 < 90 ** 2] = 40
        night = scene(sky=5)
        night[:60] = 4
        box = numpy.full((180, 320, 3), 250.)  # 白い背景の前の箱
        box[10:150, 60:200] = 90
        for name, pixels in (("景色", scene()), ("雪空", snow), ("顔", face), ("夜空", night), ("箱", box), ("白一色", numpy.full((180, 320, 3), 255.))):
            with self.subTest(name):
                image = picture(pixels)
                self.assertIs(without_margins(image), image)


if __name__ == "__main__":
    unittest.main()
