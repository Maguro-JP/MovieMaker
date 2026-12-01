import os
import tempfile
import unittest

from moviemaker.frames import Frame, solid
from moviemaker.pngcodec import read_png, write_png


class PngCodecTest(unittest.TestCase):
    def test_roundtrip(self):
        frame = solid(17, 9, (0, 0, 0))
        for y in range(9):
            for x in range(17):
                frame.set_pixel(x, y, (x * 15 % 256, y * 28 % 256, (x + y) * 7 % 256))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.png")
            write_png(path, frame.width, frame.height, bytes(frame.data))
            w, h, rgb = read_png(path)
        self.assertEqual((w, h), (17, 9))
        self.assertEqual(rgb, bytes(frame.data))

    def test_rejects_non_png(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.png")
            with open(path, "wb") as fh:
                fh.write(b"not a png")
            with self.assertRaises(ValueError):
                read_png(path)


if __name__ == "__main__":
    unittest.main()
