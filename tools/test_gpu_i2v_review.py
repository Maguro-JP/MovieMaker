"""Real H.264 positive and negative acceptance-test controls, no model."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from PIL import Image, ImageDraw

from tools import gpu_i2v_review as tool


class I2VReviewTest(unittest.TestCase):
    def test_actual_h264_decode_rejects_ignored_image_and_static_video(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            tool.fixtures(root / "fixtures")
            for filename in ("a.png", "b.png"):
                with Image.open(root / "fixtures" / filename) as image:
                    self.assertEqual(image.size, (277, 213))

            def encode(path, colors, *, motion=True, size=tool.OUTPUT):
                w, h = size
                buffer = bytearray()
                for f in range(25):
                    image = Image.new("RGB", size, (232, 231, 222))
                    draw = ImageDraw.Draw(image)
                    for (x0, y0, x1, y1), color in zip(tool.BOXES, colors):
                        draw.rectangle((x0 + 5, y0 + 5, x1 + 5, y1 + 5), fill=color)
                    x = (18 + f * 8) if motion else 18
                    draw.ellipse((x, 92, x + 52, 144), fill=(76, 78, 84))
                    buffer += image.tobytes()
                subprocess.run(
                    [tool.find_ffmpeg(), "-nostdin", "-v", "error", "-f", "rawvideo",
                     "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "12", "-i", "pipe:0",
                     "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                    input=buffer, check=True, capture_output=True, timeout=30)

            a, b, wrong, static = (root / f"{name}.mp4" for name in ("a", "b", "size", "static"))
            encode(a, tool.COLORS["a"])
            encode(b, tool.COLORS["b"])
            encode(wrong, tool.COLORS["b"], size=(320, 224))
            encode(static, tool.COLORS["b"], motion=False)
            self.assertTrue(tool.review(a, b, root / "pass"))
            self.assertFalse(tool.review(a, a, root / "ignored_b"))
            self.assertFalse(tool.review(a, static, root / "still"))
            self.assertFalse(tool.review(a, wrong, root / "wrong_size"))
            self.assertFalse(tool.review(b, a, root / "swapped"))
            report = json.loads((root / "pass" / "review.json").read_text())
            self.assertFalse(report["release_qualified"])
            self.assertTrue((root / "pass" / "first-middle-last.png").exists())


if __name__ == "__main__":
    unittest.main()
