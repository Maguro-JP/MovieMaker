"""ffmpeg の解決（find_ffmpeg）の試験。

優先順位は、同梱できる imageio-ffmpeg → システムの ffmpeg →
理由の分かるエラーの順。この順序が崩れると、exe で「ffmpeg が
無いので書き出せない」が再発する。
"""
from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from moviemaker import pipeline
from moviemaker.frames import Frame


def _fake_imageio_ffmpeg(path: str) -> types.ModuleType:
    mod = types.ModuleType("imageio_ffmpeg")
    mod.get_ffmpeg_exe = lambda: path  # type: ignore[attr-defined]
    return mod


class FindFfmpegTest(unittest.TestCase):
    def setUp(self):
        self._saved = sys.modules.get("imageio_ffmpeg", _MISSING)

    def tearDown(self):
        if self._saved is _MISSING:
            sys.modules.pop("imageio_ffmpeg", None)
        else:
            sys.modules["imageio_ffmpeg"] = self._saved

    def test_bundled_imageio_ffmpeg_wins_over_system(self):
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "ffmpeg")
            with open(fake, "wb") as f:
                f.write(b"fake")
            sys.modules["imageio_ffmpeg"] = _fake_imageio_ffmpeg(fake)
            with mock.patch.object(pipeline.shutil, "which",
                                   return_value="/usr/bin/ffmpeg"):
                self.assertEqual(pipeline.find_ffmpeg(), fake)

    def test_falls_back_to_system_when_bundled_path_missing(self):
        sys.modules["imageio_ffmpeg"] = _fake_imageio_ffmpeg(
            "/no/such/ffmpeg-binary")
        with mock.patch.object(pipeline.shutil, "which",
                               return_value="/usr/bin/ffmpeg"):
            self.assertEqual(pipeline.find_ffmpeg(), "/usr/bin/ffmpeg")

    def test_falls_back_to_system_when_imageio_ffmpeg_absent(self):
        sys.modules["imageio_ffmpeg"] = None  # import が ImportError になる
        with mock.patch.object(pipeline.shutil, "which",
                               return_value="/usr/bin/ffmpeg"):
            self.assertEqual(pipeline.find_ffmpeg(), "/usr/bin/ffmpeg")

    def test_error_explains_what_is_missing(self):
        sys.modules["imageio_ffmpeg"] = None
        with mock.patch.object(pipeline.shutil, "which", return_value=None):
            with self.assertRaises(RuntimeError) as ctx:
                pipeline.find_ffmpeg()
        message = str(ctx.exception)
        self.assertIn("ffmpeg", message)
        self.assertIn("imageio-ffmpeg", message)


class _Missing:
    pass


_MISSING = _Missing()


class EncodeUsesResolutionTest(unittest.TestCase):
    def test_encode_uses_find_ffmpeg(self):
        # この VM にはシステム ffmpeg がある前提で、解決経由でも
        # 実際に mp4 が書けることを確かめる。
        if pipeline.shutil.which("ffmpeg") is None:
            self.skipTest("システム ffmpeg の無い環境")
        frame = Frame(16, 16, bytes(16 * 16 * 3))
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out.mp4")
            pipeline._encode([frame, frame], 24, out, d)
            self.assertTrue(os.path.getsize(out) > 0)

    def test_encode_propagates_resolution_error(self):
        frame = Frame(16, 16, bytes(16 * 16 * 3))
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(
                    pipeline, "find_ffmpeg",
                    side_effect=RuntimeError("ffmpeg が見つかりません")):
                with self.assertRaises(RuntimeError):
                    pipeline._encode([frame], 24, os.path.join(d, "o.mp4"), d)


if __name__ == "__main__":
    unittest.main()
