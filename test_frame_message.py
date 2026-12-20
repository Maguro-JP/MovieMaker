"""Messages shown when a dropped image cannot become a frame."""
import os
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.argv = ["mm"]

from moviemaker.desktop import save_error_message, unreadable_frame_message  # noqa: E402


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


class SaveErrorMessageTest(unittest.TestCase):
    def test_missing_folder(self):
        exc = FileNotFoundError(2, "No such file or directory", "/x/.moviemaker-tmp.json")
        message = save_error_message("/x/a.json", exc)
        self.assertIn("フォルダーが見つかりません", message)
        self.assertNotIn(".moviemaker-tmp", message)
        self.assertNotIn("Errno", message)

    def test_permission(self):
        message = save_error_message("/x/a.json", PermissionError(13, "Permission denied"))
        self.assertIn("権限がありません", message)

    def test_disk_full(self):
        message = save_error_message("/x/a.json", OSError(28, "No space left on device"))
        self.assertIn("空きがありません", message)

    def test_value_error_kept(self):
        self.assertEqual(save_error_message("/x/a.json", ValueError("範囲外")), "範囲外")


if __name__ == "__main__":
    unittest.main()
