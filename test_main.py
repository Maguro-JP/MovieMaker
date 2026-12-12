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


if __name__ == "__main__":
    unittest.main()
