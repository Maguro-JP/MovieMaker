"""コマンドライン入口（moviemaker/__main__.py）。

AtelIer原画の奇数寸法は切り捨てず、出力に外側の1画素だけを足す。
"""
import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from moviemaker import __main__ as mm_main
from moviemaker import atelier as atelier_mod
from moviemaker.ai_provider import ModelLoadError


class _FakePackage:
    size = (65, 49)
    request = "テストの指示"
    stages = [("サムネイル", "p1"), ("線画", "p2"), ("仕上げ", "p3")]


class _FakeProvider:
    def __init__(self, folder, *, preserve_originals):
        assert preserve_originals
        self.package = _FakePackage()

    def canvas(self, width, height):
        from moviemaker.provider import native_canvas
        return native_canvas((self.package.size,), width, height)


class AtelierSizePassthroughTest(unittest.TestCase):
    def test_odd_package_size_is_not_silently_truncated(self):
        captured = {}

        def fake_make(instruction, out, **kw):
            captured.update(kw)

            class R:
                stages = []
                video_path = out
                total_frames = 0
            return R()

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(atelier_mod, "AtelierProvider", _FakeProvider), \
                    mock.patch.object(mm_main, "make_animation", fake_make):
                rc = mm_main.main(["--atelier", td, "-o", os.path.join(td, "v.mp4")])
        self.assertEqual(rc, 0)
        self.assertEqual(captured.get("width"), 66)
        self.assertEqual(captured.get("height"), 50)
        self.assertFalse(captured.get("flicker_fix"))

    def test_odd_package_size_pads_and_does_not_write_to_the_package(self):
        from pathlib import Path
        from moviemaker.pipeline import find_ffmpeg
        from test_atelier import write_package
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "pkg"
            write_package(str(pkg), size=(65, 49))
            before = {f.name: f.read_bytes() for f in pkg.iterdir()}
            out = Path(td) / "v.mp4"
            rc = mm_main.main(["--atelier", str(pkg), "-o", str(out), "--seconds", "1", "--fps", "8"])
            self.assertEqual(rc, 0)
            decoded = subprocess.run([find_ffmpeg(), "-nostdin", "-v", "error", "-i", str(out),
                                      "-frames:v", "1", "-threads:v", "1", "-f", "rawvideo",
                                      "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True)
            self.assertEqual(len(decoded.stdout), 66*50*3)
            self.assertEqual({f.name: f.read_bytes() for f in pkg.iterdir()}, before)


class AiOnlyOptionsTest(unittest.TestCase):
    """--ai 専用の指定は、--ai 無しでは黙って無視せず使い方の誤りにする。"""

    def test_ai_only_options_without_ai_are_errors(self):
        for extra in (["--model", "some/model"], ["--prompt", "上書き"],
                      ["--negative", "ぼやけた絵"], ["--seed", "5"],
                      ["--steps", "9"]):
            with self.assertRaises(SystemExit, msg=extra):
                mm_main.main(["指示の文", *extra])

    def test_model_load_error_is_a_reason_not_a_traceback(self):
        class BrokenProvider:
            name = "diffusers"

            def __init__(self, **kw):
                raise ModelLoadError("モデル x はまだ取得できていません")

        err = io.StringIO()
        with mock.patch("moviemaker.ai_provider.DiffusersProvider",
                        BrokenProvider):
            with contextlib.redirect_stderr(err):
                rc = mm_main.main(["指示の文", "--ai"])
        self.assertEqual(rc, 1)
        self.assertIn("失敗: モデル x はまだ取得できていません",
                      err.getvalue())


class OutputPathCheckTest(unittest.TestCase):
    """書き出し先の誤りは、生成を始める前に原因と次の一手を出して止める。"""

    def _run(self, argv):
        err = io.StringIO()
        made = mock.Mock(side_effect=AssertionError("生成まで進んではいけない"))
        with mock.patch.object(mm_main, "make_animation", made), \
                mock.patch.object(mm_main, "make_from_keyframes", made), \
                contextlib.redirect_stderr(err):
            rc = mm_main.main(argv)
        return rc, err.getvalue(), made

    def test_missing_output_folder_stops_before_generating(self):
        with tempfile.TemporaryDirectory() as td:
            folder = os.path.join(td, "まだ無い")
            rc, err, made = self._run(["指示の文", "-o", os.path.join(folder, "v.mp4")])
        self.assertEqual(rc, 1)
        made.assert_not_called()
        self.assertIn("-o の保存先フォルダーがありません", err)
        self.assertIn(folder, err)
        self.assertIn("先にフォルダーを作るか", err)
        self.assertNotIn("ffmpeg", err)

    def test_output_that_is_a_folder_asks_for_a_file_name(self):
        with tempfile.TemporaryDirectory() as td:
            rc, err, made = self._run(["指示の文", "-o", td])
        self.assertEqual(rc, 1)
        made.assert_not_called()
        self.assertIn("-o にフォルダーが指定されています", err)
        self.assertIn(os.path.join(td, "movie.mp4"), err)

    def test_frames_route_does_not_read_images_when_output_folder_is_missing(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(mm_main, "_load_file_frames") as load:
                rc, err, _made = self._run(
                    ["--frames", "a.png", "b.png",
                     "-o", os.path.join(td, "無い", "v.mp4")])
        self.assertEqual(rc, 1)
        load.assert_not_called()
        self.assertIn("保存先フォルダーがありません", err)

    def test_missing_manifest_folder_stops_before_loading_the_model(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("moviemaker.ai_provider.DiffusersProvider") as provider:
                rc, err, made = self._run(
                    ["指示の文", "--ai", "-o", os.path.join(td, "v.mp4"),
                     "--ai-manifest", os.path.join(td, "無い", "m.json")])
        self.assertEqual(rc, 1)
        provider.assert_not_called()
        made.assert_not_called()
        self.assertIn("--ai-manifest の保存先フォルダーがありません", err)

    def test_existing_folder_and_bare_file_name_still_generate(self):
        class Result:
            stages = []
            video_path = "v.mp4"
            total_frames = 0

        with tempfile.TemporaryDirectory() as td:
            for out in (os.path.join(td, "v.mp4"), "movie.mp4"):
                made = mock.Mock(return_value=Result())
                with mock.patch.object(mm_main, "make_animation", made), \
                        contextlib.redirect_stdout(io.StringIO()):
                    rc = mm_main.main(["指示の文", "-o", out])
                self.assertEqual(rc, 0, out)
                self.assertEqual(made.call_args.args[1], out)


if __name__ == "__main__":
    unittest.main()


class HelpTextTest(unittest.TestCase):
    """--help が落ちずに使い方を表示すること（help 文の % は %% で書く）。"""

    def test_help_exits_cleanly(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as cm:
            mm_main.main(["--help"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("12〜15%", out.getvalue())
