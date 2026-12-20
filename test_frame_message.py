"""Messages shown when a dropped image cannot become a frame."""
import os
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.argv = ["mm"]

from moviemaker.desktop import unreadable_frame_message  # noqa: E402


class UnreadableFrameMessageTest(unittest.TestCase):
    def test_jpeg_says_only_png_and_how_to_convert(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "photo.jpg")
            open(path, "wb").write(b"\xff\xd8\xff")
            message = unreadable_frame_message(path)
        self.assertIn("PNG 画像だけ", message)
        self.assertIn("JPG", message)
        self.assertIn("書き出して", message)

    def test_broken_png_suggests_resaving(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "broken.png")
            open(path, "wb").write(b"not a png")
            message = unreadable_frame_message(path)
        self.assertIn("PNG として読めませんでした", message)
        self.assertIn("保存し直して", message)

    def test_missing_file_says_not_found(self):
        message = unreadable_frame_message(os.path.join(tempfile.gettempdir(), "nope-xyz.png"))
        self.assertIn("見つかりません", message)


if __name__ == "__main__":
    unittest.main()
