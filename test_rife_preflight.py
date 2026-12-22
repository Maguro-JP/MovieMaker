"""補間（RIFE）が要る AI 生成で、補間モデルを本生成の前に確かめることの試験。"""
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
import zlib
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker.ai_movie import generate, needs_interpolation, run_process
from moviemaker.instruction import Request
from moviemaker.pipeline import find_ffmpeg


def _png(path, w=16, h=16, gray=0x80):
    raw = b"".join(b"\x00" + bytes([gray]) * (w * 3) for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class RifePreflightTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ref = os.path.join(self.tmp.name, "ref.png")
        _png(self.ref)
        self.out = os.path.join(self.tmp.name, "out.mp4")

    def tearDown(self):
        self.tmp.cleanup()

    def _engines(self, calls):
        return [cfg.get("engine") for _args, _folder, _check, _stage, cfg in calls]

    def test_missing_rife_stops_before_main_generation(self):
        req = Request("海", None, 2, 60, self.out, engine="ltx", reference=self.ref)
        calls = []
        def fake(args, folder, check, stage, config=None):
            calls.append((args, folder, check, stage, config))
            if config.get("engine") == "rife_check":
                raise RuntimeError("RIFE 4.22 Lite のモデルが一致しません。")
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            with self.assertRaises(RuntimeError):
                generate(req, self.out, lambda: None, lambda *_: None)
        self.assertEqual(self._engines(calls), ["rife_check"])
        self.assertFalse(Path(self.out).exists())

    def test_no_interpolation_skips_preflight(self):
        req = Request("星空", None, 1, 8, self.out, engine="turbo", density=8)  # 作画の枚数＝出力の枚数
        calls = []
        def fake(args, folder, check, stage, config=None):
            calls.append((args, folder, check, stage, config))
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            with self.assertRaises(RuntimeError):  # 偽物なのでコマが無く「不足」で止まる
                generate(req, self.out, lambda: None, lambda *_: None)
        self.assertNotIn("rife_check", self._engines(calls))

    def test_needs_interpolation_matches_engines(self):
        ltx = Request("海", None, 2, 60, self.out, engine="ltx", reference=self.ref)
        self.assertTrue(needs_interpolation(ltx, 49, None))
        self.assertFalse(needs_interpolation(ltx, 49, {"x": 1}))
        turbo = Request("海", None, 2, 60, self.out, engine="turbo")
        self.assertTrue(needs_interpolation(turbo, 9, None))
        self.assertFalse(needs_interpolation(turbo, 121, None))

    def test_turbo_checks_rife_before_drawing(self):
        req = Request("海", None, 2, 24, self.out, engine="turbo")
        calls = []
        def fake(args, folder, check, stage, config=None):
            calls.append((args, folder, check, stage, config))
            if config.get("engine") == "rife_check":
                raise RuntimeError("RIFE 4.22 Lite のモデルが一致しません。")
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            with self.assertRaises(RuntimeError):
                generate(req, self.out, lambda: None, lambda *_: None)
        self.assertEqual(self._engines(calls), ["rife_check"])

    def test_turbo_video_has_no_crossfaded_frames(self):
        """暗い絵と明るい絵を交互に置き、動画に「混ぜた明るさ」のコマが出ないことを見る（B-021）。"""
        w, h = 64, 64
        req = Request("海", None, 1, 24, self.out, size=(w, h), engine="turbo")
        def fake(args, folder, check, stage, config=None):
            if config is None:  # 動画化は本物の FFmpeg で行う
                return run_process(args, folder, check, stage)
            if config["engine"] == "turbo":
                for i in range(config["count"]):
                    _png(folder / f"{i:04d}.png", w, h, 200 if i % 2 else 40)
            elif config["engine"] == "rife":  # 代役の補間は、絵を混ぜずに近い方を置く
                keys = config["drawings"]
                for i in range(config["count"]):
                    near = round(i * (len(keys) - 1) / config["count"])
                    (folder / f"{i:04d}.png").write_bytes(Path(keys[near]).read_bytes())
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            generate(req, self.out, lambda: None, lambda *_: None)
        raw = subprocess.run([find_ffmpeg(), "-v", "error", "-i", self.out, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             check=True, capture_output=True).stdout
        size = w * h * 3
        means = [sum(raw[i:i + size]) / size for i in range(0, len(raw), size)]
        self.assertEqual(len(means), 24)
        mixed = [round(m) for m in means if 60 < m < 180]
        self.assertEqual(mixed, [], "前後の絵を重ね合わせたコマがあります。")


if __name__ == "__main__":
    unittest.main()
