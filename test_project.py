"""プロジェクトファイル（moviemaker/project.py）と、CLI の
--project / --frames の通しを確認する。
"""
import contextlib
import io
import json
import os
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from moviemaker import __main__ as mm_main
from moviemaker.frames import solid
from moviemaker.pipeline import find_ffmpeg
from moviemaker.pngcodec import read_png, write_png
from moviemaker.project import load_project

try:
    FFMPEG = find_ffmpeg()
except RuntimeError:
    FFMPEG = None


def _write_png(path, width=32, height=24, color=(10, 20, 30)):
    fr = solid(width, height, color)
    write_png(path, width, height, bytes(fr.data))


def _write_project(td, data, name="project.json"):
    path = os.path.join(td, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    return path


class LoadProjectTest(unittest.TestCase):
    def test_valid_project_with_relative_paths(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"))
            _write_png(os.path.join(td, "b.png"))
            _write_png(os.path.join(td, "c.png"))
            path = _write_project(td, {
                "frames": ["a.png", "b.png", "c.png"],
                "fps": 12,
                "segments": [{"seconds": 2.0, "transition": "inbetween"},
                             {"seconds": 1.0, "transition": "dissolve"}],
            })
            project = load_project(path)
            self.assertEqual(project.fps, 12)
            self.assertEqual(len(project.frame_paths), 3)
            self.assertTrue(all(os.path.isabs(p) for p in project.frame_paths))
            self.assertEqual(project.segment_seconds, [2.0, 1.0])
            self.assertEqual(project.transitions, ["inbetween", "dissolve"])

    def test_defaults_when_segments_omitted(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"))
            _write_png(os.path.join(td, "b.png"))
            _write_png(os.path.join(td, "c.png"))
            path = _write_project(td, {"frames": ["a.png", "b.png", "c.png"]})
            project = load_project(path)
            self.assertEqual(project.fps, 24)
            self.assertEqual(project.segment_seconds, [1.0, 1.0])
            self.assertEqual(project.transitions, ["inbetween", "inbetween"])

    def test_missing_project_file_rejected(self):
        with self.assertRaises(ValueError):
            load_project("/nonexistent/project.json")

    def test_broken_json_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "project.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("{not json")
            with self.assertRaises(ValueError):
                load_project(path)

    def test_one_frame_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"))
            path = _write_project(td, {"frames": ["a.png"]})
            with self.assertRaises(ValueError):
                load_project(path)

    def test_missing_frame_file_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"))
            path = _write_project(td, {"frames": ["a.png", "gone.png"]})
            with self.assertRaises(ValueError):
                load_project(path)

    def test_segment_count_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"))
            _write_png(os.path.join(td, "b.png"))
            _write_png(os.path.join(td, "c.png"))
            path = _write_project(td, {
                "frames": ["a.png", "b.png", "c.png"],
                "segments": [{"seconds": 1.0, "transition": "cut"}],
            })
            with self.assertRaises(ValueError):
                load_project(path)

    def test_negative_seconds_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"))
            _write_png(os.path.join(td, "b.png"))
            path = _write_project(td, {
                "frames": ["a.png", "b.png"],
                "segments": [{"seconds": -0.5, "transition": "cut"}],
            })
            with self.assertRaises(ValueError):
                load_project(path)

    def test_unknown_transition_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"))
            _write_png(os.path.join(td, "b.png"))
            path = _write_project(td, {
                "frames": ["a.png", "b.png"],
                "segments": [{"seconds": 1.0, "transition": "warp"}],
            })
            with self.assertRaises(ValueError):
                load_project(path)

    def test_bad_fps_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"))
            _write_png(os.path.join(td, "b.png"))
            for bad in (0, -24, 24.5, "24"):
                path = _write_project(td, {"frames": ["a.png", "b.png"],
                                           "fps": bad})
                with self.assertRaises(ValueError):
                    load_project(path)


@unittest.skipUnless(FFMPEG, "ffmpeg が必要")
class CliProjectAndFramesTest(unittest.TestCase):
    def _run(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = mm_main.main(argv)
        return rc, buf.getvalue()

    def test_project_end_to_end(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"), color=(0, 0, 0))
            _write_png(os.path.join(td, "b.png"), color=(120, 120, 120))
            _write_png(os.path.join(td, "c.png"), color=(250, 250, 250))
            path = _write_project(td, {
                "frames": ["a.png", "b.png", "c.png"],
                "fps": 10,
                "segments": [{"seconds": 0.5, "transition": "dissolve"},
                             {"seconds": 5.0, "transition": "cut"}],
            })
            out = os.path.join(td, "v.mp4")
            rc, text = self._run(["--project", path, "-o", out])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out))
            # 区間1: 補完 4 枚、区間2: cut で 0 枚 → 合計 7 フレーム。
            self.assertIn("7 フレーム", text)
            self.assertIn("区間1", text)

    def _assert_project_originals_are_padded(self, td, overrides):
        width, height = 33, 25
        paths = [os.path.join(td, name) for name in ("a.png", "b.png")]
        for i, source_path in enumerate(paths):
            source = solid(width, height, (60, 90, 120 + i))
            source.set_pixel(0, 0, (243, 28, i))
            source.set_pixel(16, 12, (0, 0, 0))
            source.set_pixel(32, 24, (i, 92, 235))
            write_png(source_path, width, height, bytes(source.data))
        originals = [read_png(p)[2] for p in paths]
        project = _write_project(td, {
            "frames": ["a.png", "b.png"], "fps": 10,
            "segments": [{"seconds": 0.2, "transition": "cut"}],
        })
        out = os.path.join(td, "v.mp4")
        with patch.object(mm_main, "make_from_keyframes",
                          wraps=mm_main.make_from_keyframes) as export:
            rc, _text = self._run(["--project", project, "-o", out, *overrides])
        self.assertEqual(rc, 0)
        export.assert_called_once()
        for submitted, original in zip(export.call_args.args[0], originals, strict=True):
            self.assertEqual((submitted.width, submitted.height), (34, 26))
            for y in range(height):
                expected = original[y * width * 3:(y + 1) * width * 3]
                start = y * 34 * 3
                self.assertEqual(submitted.data[start:start + 34 * 3],
                                 expected + expected[-3:])
            self.assertEqual(submitted.data[-34 * 3:], submitted.data[-2 * 34 * 3:-34 * 3])
        decoded = subprocess.run(
            [FFMPEG, "-nostdin", "-v", "error", "-i", out, "-frames:v", "1",
             "-c:v", "png", "-threads", "1", "-f", "image2pipe", "pipe:1"],
            check=True, capture_output=True, timeout=20,
        ).stdout
        self.assertEqual(decoded[:16], b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")
        self.assertEqual(struct.unpack(">II", decoded[16:24]), (34, 26))
        self.assertEqual([read_png(p)[2] for p in paths], originals)

    def test_project_odd_native_size_pads_only_outside_the_originals(self):
        with tempfile.TemporaryDirectory() as td:
            self._assert_project_originals_are_padded(td, [])

    def test_project_smaller_requested_size_does_not_shrink_originals(self):
        with tempfile.TemporaryDirectory() as td:
            self._assert_project_originals_are_padded(
                td, ["--width", "32", "--height", "24"]
            )

    def test_frames_end_to_end_seconds_split_evenly(self):
        with tempfile.TemporaryDirectory() as td:
            a = os.path.join(td, "a.png")
            b = os.path.join(td, "b.png")
            c = os.path.join(td, "c.png")
            _write_png(a, color=(0, 0, 0))
            _write_png(b, color=(120, 120, 120))
            _write_png(c, color=(250, 250, 250))
            out = os.path.join(td, "v.mp4")
            rc, text = self._run(["手動ラベル", "--frames", a, b, c,
                                  "--seconds", "2.0", "--fps", "10",
                                  "-o", out])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out))
            # 全体 2.0 秒を 2 区間へ均等に配る: 各 1.0 秒 → 補完 9 枚ずつ。
            self.assertIn("21 フレーム", text)

    def test_frames_missing_file_fails(self):
        with tempfile.TemporaryDirectory() as td:
            a = os.path.join(td, "a.png")
            _write_png(a)
            out = os.path.join(td, "v.mp4")
            rc, _text = self._run(["--frames", a, os.path.join(td, "gone.png"),
                                   "-o", out])
            self.assertEqual(rc, 1)
            self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
