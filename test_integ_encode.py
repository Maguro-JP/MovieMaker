"""統合候補D（符号化と既定値）の回帰試験。

実測で確定した既定値を本線へ入れた変更の確認:
- 拡大の既定は LANCZOS（第23班）。縮小は従来の双線形のまま。
- 書き出しに deblock=2:2（第24班）。nr / hqdn3d は入れない。
- pipeline.DEFAULT_CRF はプリセット（standard）から引く（第6班）。
- 元絵の経路は大きさ未指定なら元寸を保つ（第12班）。
- 動き推定の探索半径 12 を選べる（第3班）。既定は従来どおり。
"""
import os
import tempfile
import unittest
from unittest import mock

from moviemaker import __main__ as mm_main
from moviemaker import inbetween, pipeline
from moviemaker.frames import Frame, resize, solid
from moviemaker.pngcodec import write_png
from moviemaker.presets import DEFAULT_PRESET, resolve_preset


def _gradient_frame(w: int, h: int) -> Frame:
    """滑らかなグラデーション＋斜めの模様の絵（リサンプルの物差し用）。"""
    data = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 3
            data[i] = (x * 255) // max(1, w - 1)
            data[i + 1] = (y * 255) // max(1, h - 1)
            data[i + 2] = ((x + y) * 255) // max(1, w + h - 2)
    return Frame(w, h, bytes(data))


def _mean_abs_diff(a: Frame, b: Frame) -> float:
    total = sum(abs(x - y) for x, y in zip(a.data, b.data))
    return total / len(a.data)


class ResizeLanczosTest(unittest.TestCase):
    def test_downscale_default_matches_bilinear(self):
        # 縮小だけの場合は従来どおり（双線形とバイト単位で一致）。
        frame = _gradient_frame(32, 24)
        self.assertEqual(resize(frame, 16, 12).data,
                         resize(frame, 16, 12, resample="bilinear").data)

    def test_same_size_is_identity(self):
        frame = _gradient_frame(16, 12)
        self.assertEqual(resize(frame, 16, 12).data, frame.data)

    def test_upscale_default_is_more_faithful_than_bilinear(self):
        # 第23班の実測の再現: 縮小→拡大の往復で、既定（LANCZOS）の
        # 方が双線形より参照へ忠実。
        ref = _gradient_frame(32, 24)
        low = resize(ref, 16, 12, resample="bilinear")
        auto = resize(low, 32, 24)
        bili = resize(low, 32, 24, resample="bilinear")
        self.assertLess(_mean_abs_diff(auto, ref),
                        _mean_abs_diff(bili, ref))
        self.assertNotEqual(auto.data, bili.data)

    def test_upscale_constant_frame_stays_constant(self):
        frame = solid(8, 8, (120, 30, 200))
        out = resize(frame, 24, 20)
        self.assertEqual(set(out.data[0::3]), {120})
        self.assertEqual(set(out.data[1::3]), {30})
        self.assertEqual(set(out.data[2::3]), {200})

    def test_forced_lanczos_downscale_works(self):
        frame = _gradient_frame(32, 24)
        out = resize(frame, 16, 12, resample="lanczos")
        self.assertEqual((out.width, out.height), (16, 12))

    def test_unknown_resample_rejected(self):
        with self.assertRaises(ValueError):
            resize(solid(8, 8, (0, 0, 0)), 16, 16, resample="cubic2000")


class SearchRadiusTest(unittest.TestCase):
    def setUp(self):
        # 平行移動する手続き場面（実の動きのあるペア）。
        self.a = solid(64, 48, (255, 255, 255))
        self.b = solid(64, 48, (255, 255, 255))
        for fr, cx in ((self.a, 20), (self.b, 32)):
            for y in range(20, 28):
                for x in range(cx - 4, cx + 4):
                    fr.set_pixel(x, y, (220, 40, 40))

    def test_default_radius_matches_explicit_6(self):
        default = inbetween.fill_segment(self.a, self.b, 1)
        explicit = inbetween.fill_segment(self.a, self.b, 1, search_radius=6)
        self.assertEqual([f.data for f in default],
                         [f.data for f in explicit])

    def test_radius_12_selectable(self):
        cols, rows, field = inbetween.estimate_motion(
            self.a, self.b, search_radius=12)
        self.assertGreater(cols * rows, 0)
        frames, mode = inbetween.fill_segment_auto(
            self.a, self.b, 1, search_radius=12)
        self.assertEqual(len(frames), 1)
        self.assertIn(mode, ("inbetween", "dissolve"))

    def test_invalid_radius_rejected(self):
        for fn in (lambda: inbetween.estimate_motion(self.a, self.b,
                                                     search_radius=0),
                   lambda: inbetween.fill_segment(self.a, self.b, 1,
                                                  search_radius=-1),
                   lambda: inbetween.fill_segment_auto(self.a, self.b, 1,
                                                       search_radius=0),
                   lambda: inbetween.assess_motion(self.a, self.b,
                                                   search_radius=0)):
            with self.assertRaises(ValueError):
                fn()


class EncodeDefaultsTest(unittest.TestCase):
    def test_default_crf_comes_from_preset(self):
        self.assertEqual(pipeline.DEFAULT_CRF,
                         resolve_preset(DEFAULT_PRESET)["crf"])

    def test_encode_command_has_deblock_and_no_nr(self):
        captured = {}

        class Proc:
            returncode = 0
            stderr = b""

        def fake_run(cmd, **kw):
            captured["cmd"] = cmd
            return Proc()

        frames = [solid(16, 16, (10, 20, 30))]
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(pipeline.subprocess, "run", fake_run):
                pipeline._encode(frames, 24, os.path.join(td, "v.mp4"), td)
        cmd = captured["cmd"]
        self.assertIn("-x264-params", cmd)
        # x264-params は ":" 区切りなので deblock の値は "\:" で
        # 逃がした形で渡る（X264_PARAMS がその文字列そのもの）。
        self.assertEqual(cmd[cmd.index("-x264-params") + 1],
                         pipeline.X264_PARAMS)
        self.assertEqual(pipeline.X264_PARAMS, "deblock=2\\:2")
        self.assertEqual(pipeline.X264_DEBLOCK, "2:2")
        joined = " ".join(cmd)
        self.assertNotIn("nr=", joined)
        self.assertNotIn("hqdn3d", joined)
        self.assertIn("-crf", cmd)
        self.assertEqual(cmd[cmd.index("-crf") + 1],
                         str(pipeline.DEFAULT_CRF))


class MotionRadiusPipelineTest(unittest.TestCase):
    def test_invalid_motion_radius_rejected(self):
        keys = [solid(32, 24, (255, 255, 255)), solid(32, 24, (200, 200, 200))]
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                pipeline.make_from_keyframes(
                    keys, os.path.join(td, "v.mp4"), motion_radius=0)

    def test_motion_radius_12_accepted(self):
        a = solid(64, 48, (255, 255, 255))
        b = solid(64, 48, (255, 255, 255))
        for fr, cx in ((a, 20), (b, 32)):
            for y in range(20, 28):
                for x in range(cx - 4, cx + 4):
                    fr.set_pixel(x, y, (220, 40, 40))
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v.mp4")
            result = pipeline.make_from_keyframes(
                [a, b], out, segment_seconds=[1.0], motion_radius=12)
            self.assertTrue(os.path.isfile(out))
            # 1.0 秒・24fps の区間: 両端 2 枚＋補完 23 枚。
            self.assertEqual(result.total_frames, 25)


class SourceNativeSizeCliTest(unittest.TestCase):
    def _capture(self, argv_extra, source_size=(64, 48)):
        captured = {}

        def fake_make(instruction, out, **kw):
            captured.update(kw)

            class R:
                stages = []
                video_path = out
                total_frames = 0
            return R()

        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "src.png")
            frame = solid(source_size[0], source_size[1], (90, 160, 240))
            write_png(src, frame.width, frame.height, bytes(frame.data))
            argv = ["赤いボール", "--source", src, "-o",
                    os.path.join(td, "v.mp4")] + argv_extra
            with mock.patch.object(mm_main, "make_animation", fake_make):
                rc = mm_main.main(argv)
        self.assertEqual(rc, 0)
        return captured

    def test_source_without_size_keeps_native(self):
        captured = self._capture([])
        self.assertEqual(captured.get("width"), 64)
        self.assertEqual(captured.get("height"), 48)

    def test_source_with_explicit_width_keeps_native_height(self):
        captured = self._capture(["--width", "32"])
        self.assertEqual(captured.get("width"), 32)
        self.assertEqual(captured.get("height"), 48)

    def test_cli_motion_radius_passed_through(self):
        captured = self._capture(["--motion-radius", "12"])
        self.assertEqual(captured.get("motion_radius"), 12)


if __name__ == "__main__":
    unittest.main()
