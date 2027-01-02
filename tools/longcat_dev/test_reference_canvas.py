import unittest

from PIL import Image

from tools.longcat_dev.reference_canvas import pad_reference


class TestReferenceCanvas(unittest.TestCase):
    def test_fits_original_pixels_and_rejected_unstable_bucket(self):
        rgb = bytes(i % 251 for i in range(15 * 13 * 3))
        image = Image.frombytes("RGB", (15, 13), rgb)
        prepared = pad_reference(
            image, bucket_config={"a": ([16, 16], 1), "b": ([20, 24], 1)},
            condition_shape=lambda im: (20, 24))
        self.assertEqual(prepared.image.size, (24, 20))
        self.assertEqual(prepared.source_box, (4, 3, 19, 16))
        self.assertEqual(prepared.image.crop(prepared.source_box).tobytes(), rgb)
        self.assertEqual(image.tobytes(), rgb)

    def test_never_scales_oversized_inputs(self):
        with self.assertRaisesRegex(ValueError, "without resizing"):
            pad_reference(Image.new("RGB", (17, 16)),
                          bucket_config={"a": ([16, 16], 1)},
                          condition_shape=lambda im: (16, 16))

    def test_alpha_is_not_discarded(self):
        with self.assertRaisesRegex(ValueError, "RGB"):
            pad_reference(Image.new("RGBA", (16, 16)), bucket_config={}, condition_shape=None)
