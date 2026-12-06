"""コマンドライン入口（moviemaker/__main__.py）。

AtelIer 経路の大きさの扱いを確かめる。一式の大きさが奇数のとき、
黙って 1 画素切り捨てて偶数化せず、そのまま pipeline に渡す
（偶数でない大きさは pipeline が理由つきの ValueError で弾く。
他の経路と同じ扱いにそろえる）。
"""
import contextlib
import io
import os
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
    def __init__(self, folder):
        self.package = _FakePackage()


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
        self.assertEqual(captured.get("width"), 65)
        self.assertEqual(captured.get("height"), 49)

    def test_odd_package_size_fails_with_reason_not_silent_shrink(self):
        # 実物の pipeline は偶数でない大きさを ValueError で弾く。
        # CLI はそれを「失敗: 理由」として返し、黙って縮めた動画は作らない。
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            from test_atelier import write_package
            write_package(pkg_dir, size=(65, 49))
            out = os.path.join(td, "v.mp4")
            rc = mm_main.main(["--atelier", pkg_dir, "-o", out])
            self.assertEqual(rc, 1)
            self.assertFalse(os.path.exists(out))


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
