"""補間（RIFE）が要る AI 生成で、補間モデルを本生成の前に確かめることの試験。"""
import os
from pathlib import Path
import struct
import tempfile
import unittest
import zlib
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker.ai_movie import generate, needs_interpolation
from moviemaker.instruction import Request


def _png(path, w=16, h=16):
    raw = b"".join(b"\x00" + b"\x80" * (w * 3) for _ in range(h))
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
        req = Request("星空", None, 1, 8, self.out, engine="turbo")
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
        self.assertFalse(needs_interpolation(turbo, 10, None))


if __name__ == "__main__":
    unittest.main()
