"""プロジェクトファイル（moviemaker/project.py）と、CLI の
--project / --frames の通しを確認する。
"""
import contextlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest

from moviemaker import __main__ as mm_main
from moviemaker.frames import solid
from moviemaker.pngcodec import write_png
from moviemaker.project import load_project

FFMPEG = shutil.which("ffmpeg")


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

    def test_project_odd_native_size_is_padded_for_mp4(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"), width=33, height=24)
            _write_png(os.path.join(td, "b.png"), width=33, height=24)
            path = _write_project(td, {"frames": ["a.png", "b.png"]})
            out = os.path.join(td, "v.mp4")
            rc, text = self._run(["--project", path, "-o", out])
            self.assertEqual(rc, 0, text)
            frame = subprocess.check_output([FFMPEG, "-v", "error", "-i", out, "-frames:v", "1",
                                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
            self.assertEqual(len(frame), 34 * 24 * 3)

    def test_project_resize_with_width_height(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"), width=33, height=24)
            _write_png(os.path.join(td, "b.png"), width=33, height=24)
            path = _write_project(td, {"frames": ["a.png", "b.png"], "fps": 10})
            out = os.path.join(td, "v.mp4")
            rc, _text = self._run(["--project", path, "-o", out,
                                   "--width", "32", "--height", "24"])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out))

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




class UnknownKeyTest(unittest.TestCase):
    """未知のキーは黙って無視せず、理由つきの ValueError にする（N-15）。

    load_project の docstring は「形式の誤りは理由つきの ValueError
    にする（黙って既定に落としたりしない）」と約束している。綴りを
    間違えたキーが無言で消えると、指定したつもりの設定が効かない
    まま動画が組み上がってしまう。
    """

    def _project(self, td, data):
        _write_png(os.path.join(td, "a.png"))
        _write_png(os.path.join(td, "b.png"))
        return _write_project(td, data)

    def test_unknown_top_level_key_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._project(td, {
                "frames": ["a.png", "b.png"],
                "fps": 12,
                "widht": 640,
            })
            with self.assertRaises(ValueError):
                load_project(path)

    def test_unknown_segment_key_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._project(td, {
                "frames": ["a.png", "b.png"],
                "segments": [{"seconds": 1.0, "transition": "cut", "speed": 2}],
            })
            with self.assertRaises(ValueError):
                load_project(path)

    def test_editor_reads_past_unknown_top_level_key_and_names_it(self):
        """編集画面は、後の版が足した項目があっても開き、読み飛ばした名前を返す。"""
        with tempfile.TemporaryDirectory() as td:
            path = self._project(td, {"frames": ["a.png", "b.png"], "future": 1})
            project = load_project(path, allow_incomplete=True)
            self.assertEqual(len(project.frame_paths), 2)
            self.assertEqual(project.ignored, ["future"])


class LastVideoTest(unittest.TestCase):
    """最後に作った動画と指示は任意の項目。無い今までのファイルも同じに読む。"""

    def test_old_file_without_video_still_loads(self):
        with tempfile.TemporaryDirectory() as td:
            project = load_project(_write_project(td, {"frames": []}), allow_incomplete=True)
            self.assertEqual((project.last_video, project.last_request), ("", None))

    def test_strict_reader_accepts_video_items_and_resolves_paths(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"))
            _write_png(os.path.join(td, "b.png"))
            project = load_project(_write_project(td, {
                "frames": ["a.png", "b.png"], "last_video": "v.mp4",
                "last_request": {"prompt": "海", "reference": "a.png", "source": None}}))
            self.assertEqual(project.last_video, os.path.join(td, "v.mp4"))
            self.assertEqual(project.last_request["reference"], os.path.join(td, "a.png"))

    def test_reference_art_path_is_resolved_and_checked(self):
        with tempfile.TemporaryDirectory() as td:
            _write_png(os.path.join(td, "a.png"))
            _write_png(os.path.join(td, "b.png"))
            project = load_project(_write_project(td, {
                "frames": ["a.png", "b.png"], "last_video": "v.mp4", "last_illustration": "a.png"}))
            self.assertEqual(project.last_illustration, os.path.join(td, "a.png"))
            self.assertEqual(load_project(_write_project(td, {"frames": ["a.png", "b.png"]})).last_illustration, "")
            with self.assertRaisesRegex(ValueError, "last_illustration は資料絵のパスで指定"):
                load_project(_write_project(td, {"frames": [], "last_illustration": ["a.png"]}),
                             allow_incomplete=True)

    def test_wrong_types_are_rejected_with_reason(self):
        with tempfile.TemporaryDirectory() as td:
            # 項目の名前だけでなく直し方まで確かめる（「分からない項目」の文にも名前は入るため）。
            for item, reason in (({"last_video": 3}, "last_video は動画のパスで指定"),
                                 ({"last_request": "海"}, "last_request はオブジェクトで指定")):
                with self.subTest(item=item), self.assertRaisesRegex(ValueError, reason):
                    load_project(_write_project(td, {"frames": [], **item}), allow_incomplete=True)


class BrokenProjectMessageTest(unittest.TestCase):
    def test_broken_json_names_position_and_next_step_in_japanese(self):
        import tempfile
        from moviemaker.project import load_project
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "broken.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write('{"fps": 30,\n  ')
            with self.assertRaises(ValueError) as cm:
                load_project(path, allow_incomplete=True)
        message = str(cm.exception)
        self.assertIn("2 行目", message)
        self.assertIn("控え", message)
        self.assertNotIn("Expecting", message)

    def test_non_utf8_project_explains_encoding_fix_in_japanese(self):
        import tempfile
        from moviemaker.project import load_project
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sjis.json")
            with open(path, "wb") as fh:
                fh.write('{"fps": 30, "name": "テスト"}'.encode("shift_jis"))
            with self.assertRaises(ValueError) as cm:
                load_project(path, allow_incomplete=True)
        message = str(cm.exception)
        self.assertIn("UTF-8", message)
        self.assertIn("保存し直して", message)
        self.assertNotIn("codec", message)


if __name__ == "__main__":
    unittest.main()
