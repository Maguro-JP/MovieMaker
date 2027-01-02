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

from moviemaker.ai_movie import forget_rife_failure, generate, needs_interpolation, run_process
from moviemaker.instruction import Request
from moviemaker.pipeline import find_ffmpeg
from moviemaker.pngcodec import read_png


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
        # 補間モデルを取得できなかった記憶は、同じプロセスの次の生成に効く。試験どうしで持ち越さない。
        forget_rife_failure()
        self.addCleanup(forget_rife_failure)
        # 絵を描くモデルの有無を、動かす PC に任せない
        self.enterContext(patch("moviemaker.fine_choice.missing", return_value=""))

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
        req = Request("星空", None, 1, 16, self.out, engine="wan")  # 作画の枚数が、出力の枚数に足りる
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
        self.assertFalse(needs_interpolation(turbo, 1, None))  # 1 枚の絵をカメラの動きで動かすので、間の絵は要らない

    def test_turbo_never_needs_the_interpolation_model(self):
        """補間モデルを取得できない PC でも、AI 作画の動画は同じ作り方で最後までできる。"""
        size = (64, 64)
        req = Request("海", None, 2, 24, self.out, engine="turbo", size=size)
        calls = []
        def fake(args, folder, check, stage, config=None):
            if config is None:
                return run_process(args, folder, check, stage)
            calls.append((args, folder, check, stage, config))
            self.assertNotIn(config["engine"], ("rife_check", "rife"))
            for i in range(config.get("count") or len(config.get("path", "1"))):
                _png(folder / f"{i:04d}.png", *size)
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            poster = generate(req, self.out, lambda: None, lambda *_: None)
        self.assertEqual(self._engines(calls), ["fine", "parallax"])
        self.assertEqual((poster.width, poster.height), size)

    def test_turbo_video_has_no_crossfaded_frames(self):
        """暗いコマと明るいコマを交互に置き、動画に「混ぜた明るさ」のコマが出ないことを見る（B-021）。"""
        w, h = 64, 64
        req = Request("海", None, 1, 24, self.out, size=(w, h), engine="turbo")
        def fake(args, folder, check, stage, config=None):
            if config is None:  # 動画化は本物の FFmpeg で行う
                return run_process(args, folder, check, stage)
            if config["engine"] == "fine":
                _png(folder / "0000.png", w, h)
            elif config["engine"] == "parallax":
                for i in range(len(config["path"])):
                    _png(folder / f"{i:04d}.png", w, h, 200 if i % 2 else 40)
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            generate(req, self.out, lambda: None, lambda *_: None)
        raw = subprocess.run([find_ffmpeg(), "-v", "error", "-i", self.out, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             check=True, capture_output=True).stdout
        size = w * h * 3
        means = [sum(raw[i:i + size]) / size for i in range(0, len(raw), size)]
        self.assertEqual(len(means), 24)
        mixed = [round(m) for m in means if 60 < m < 180]
        self.assertEqual(mixed, [], "前後の絵を重ね合わせたコマがあります。")

    def test_turbo_moves_the_drawn_picture_at_the_output_size(self):
        """描いた絵を先に出力の寸法へ合わせると、2 回拡大して粗くなる。描いた大きさのまま、動きを付ける処理へ渡す。"""
        for drawn in ((512, 288), (1024, 576)):
            with self.subTest(drawn=drawn):
                self._moves_from(drawn, (1280, 720))

    def _moves_from(self, drawn, size):
        req = Request("海", None, 1, 24, self.out, size=size, engine="turbo")
        seen = []
        def fake(args, folder, check, stage, config=None):
            if config is None:
                return run_process(args, folder, check, stage)
            if config["engine"] == "fine":
                _png(folder / "0000.png", *drawn)
            elif config["engine"] == "parallax":
                seen.append((read_png(config["picture"])[:2], tuple(config["size"]), len(config["path"])))
                for i in range(len(config["path"])):
                    _png(folder / f"{i:04d}.png", *size)
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            poster = generate(req, self.out, lambda: None, lambda *_: None)
        self.assertEqual(seen, [(drawn, size, 24)])
        self.assertEqual((poster.width, poster.height), size)

    def test_other_engines_keep_interpolating_at_output_size(self):
        req = Request("海", None, 1, 24, self.out, size=(640, 360), engine="wan")
        configs = []
        def fake(args, folder, check, stage, config=None):
            if config is None:
                return run_process(args, folder, check, stage)
            configs.append(config)
            if config["engine"] in ("wan", "rife"):
                for i in range(config["count"]):
                    _png(folder / f"{i:04d}.png", 640, 360)
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            generate(req, self.out, lambda: None, lambda *_: None)
        by_engine = {c["engine"]: c for c in configs}
        self.assertNotIn("drawn_size", by_engine["wan"])
        self.assertEqual(tuple(by_engine["rife"]["size"]), (640, 360))
        self.assertNotIn("output", by_engine["rife"])
        self.assertFalse(by_engine["rife_check"].get("optional"))


if __name__ == "__main__":
    unittest.main()
