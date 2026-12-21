import unittest

from PIL import Image

from tools.kandinsky6_dev.reference_canvas import prepare_reference


class ReferenceCanvasTest(unittest.TestCase):
    def test_aspect_and_all_source_pixels_survive_padding(self):
        for source_size in ((7, 15), (17, 9), (32, 16), (1, 1)):
            with self.subTest(source_size=source_size):
                count = source_size[0] * source_size[1] * 3
                data = bytes((i % 241 + 1 for i in range(count)))
                source = Image.frombytes("RGB", source_size, data)
                canvas, box = prepare_reference(source, canvas_size=(32, 16))
                self.assertEqual(canvas.size, (32, 16))
                self.assertEqual(canvas.crop(box).size, source.size)
                self.assertEqual(canvas.crop(box).tobytes(), data)
                self.assertEqual(source.tobytes(), data)
                for y in range(canvas.height):
                    for x in range(canvas.width):
                        if not (box[0] <= x < box[2] and box[1] <= y < box[3]):
                            self.assertEqual(canvas.getpixel((x, y)), (0, 0, 0))

    def test_oversized_source_is_not_scaled(self):
        with self.assertRaisesRegex(ValueError, "縮小しません"):
            prepare_reference(Image.new("RGB", (33, 5)), canvas_size=(32, 16))

    def test_invalid_canvas_is_rejected(self):
        for size in ((31, 16), (32, 0), (32.0, 16)):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "16の倍数"):
                prepare_reference(Image.new("RGB", (5, 5)), canvas_size=size)

    def test_transparent_source_requires_explicit_background_choice(self):
        with self.assertRaisesRegex(ValueError, "透過画像"):
            prepare_reference(Image.new("RGBA", (5, 5)), canvas_size=(32, 16))
