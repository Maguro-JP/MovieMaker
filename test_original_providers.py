"""Original RGB is preserved for mixed native file sizes."""
import tempfile
import unittest
from pathlib import Path

from moviemaker import atelier, provider
from moviemaker.pngcodec import write_png


def rgb(width, height, seed):
    return bytes((index * 37 + seed) % 256 for index in range(width * height * 3))


def crop(frame, width, height):
    left, top = (frame.width - width) // 2, (frame.height - height) // 2
    row = frame.width * 3
    return b"".join(bytes(frame.data[(top + y) * row + left * 3:
                                    (top + y) * row + (left + width) * 3])
                    for y in range(height))


class OriginalProvidersTest(unittest.TestCase):
    def test_mixed_sources_grow_each_axis_without_resampling_or_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp, "a.png"), Path(tmp, "b.png")]
            originals = [(65, 33, rgb(65, 33, 3)), (33, 51, rgb(33, 51, 13))]
            for path, pixels in zip(paths, originals):
                write_png(path, *pixels)
            files = [p.read_bytes() for p in paths]
            for order in ([0, 1], [1, 0]):
                frames = provider.load_original_frames([paths[i] for i in order], 32, 48)
                for frame, index in zip(frames, order):
                    w, h, pixels = originals[index]
                    self.assertEqual((frame.width, frame.height), (66, 52))
                    self.assertEqual(crop(frame, w, h), pixels)
            self.assertEqual([p.read_bytes() for p in paths], files)
            self.assertEqual(provider.native_canvas([(65, 33), (33, 51)], 80, 48), (80, 52))
            with self.assertRaises(ValueError):
                provider.native_canvas([(4097, 33)])

    def test_atelier_rejects_claimed_dimension_mismatch_and_preserves_valid_stages(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp, "a.png"), Path(tmp, "b.png")]
            originals = [rgb(65, 49, 3), rgb(65, 49, 13)]
            for p, pixels in zip(paths, originals):
                write_png(p, 65, 49, pixels)
            manifest_path = Path(tmp, "manifest.json")
            record = {"format": atelier.FORMAT, "size": [65, 49], "final": "b.png",
                      "stages": [{"file": p.name} for p in paths]}
            manifest_path.write_text(json.dumps(record), encoding="utf-8")
            adapter = atelier.AtelierProvider(tmp, preserve_originals=True)
            canvas = adapter.canvas(64, 64)
            self.assertEqual(canvas, (66, 64))
            frames = adapter.keyframes("工程", 2, *canvas, None)
            self.assertEqual([crop(f, 65, 49) for f in frames], originals)
            record["size"] = [64, 49]
            manifest_path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "一致"):
                atelier.AtelierProvider(tmp, preserve_originals=True)
