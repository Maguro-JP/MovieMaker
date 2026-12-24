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
from moviemaker.generate_ai import turbo_size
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
        # 補間モデルを取得できなかった記憶は、同じプロセスの次の生成に効く。試験どうしで持ち越さない。
        forget_rife_failure()
        self.addCleanup(forget_rife_failure)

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
        req = Request("星空", None, 1, 4, self.out, engine="turbo", density=8)  # 作画の枚数＝出力の枚数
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
            with self.assertRaisesRegex(RuntimeError, "画像が不足"):  # 補間の失敗では止まらず、作画まで進む（偽物なのでコマが無い）
                generate(req, self.out, lambda: None, lambda *_: None)
        self.assertEqual(self._engines(calls), ["rife_check", "turbo"])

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

    def test_turbo_interpolates_at_drawn_size_then_enlarges(self):
        """補間は作画の寸法で行い、出力の寸法への拡大はそのあとにする（補間の時間は画素数に比例する）。"""
        self.assertEqual(turbo_size((1280, 720)), (512, 288))
        # 作画の寸法は、GPU で描き足したかどうかで変わる。どちらでも、描かれた絵の寸法で補間する。
        for drawn in ((512, 288), (1024, 576)):
            with self.subTest(drawn=drawn):
                self._interpolates_at(drawn, (1280, 720))

    def _interpolates_at(self, drawn, size):
        req = Request("海", None, 1, 24, self.out, size=size, engine="turbo")
        configs = []
        def fake(args, folder, check, stage, config=None):
            if config is None:
                return run_process(args, folder, check, stage)
            configs.append(config)
            if config["engine"] == "turbo":
                for i in range(config["count"]):
                    _png(folder / f"{i:04d}.png", *drawn)
            elif config["engine"] == "rife":
                for i in range(config["count"]):
                    _png(folder / f"{i:04d}.png", *config["output"])
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            poster = generate(req, self.out, lambda: None, lambda *_: None)
        by_engine = {c["engine"]: c for c in configs}
        self.assertTrue(by_engine["turbo"]["drawn_size"])
        self.assertEqual(tuple(by_engine["rife"]["size"]), drawn)
        self.assertEqual(tuple(by_engine["rife"]["output"]), size)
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

    def test_turbo_blends_when_rife_cannot_be_downloaded(self):
        """補間モデルが手元に無く取得もできないとき、SD-Turbo は絵の重ね合わせで作り、その旨を 1 回知らせる。"""
        w, h = 64, 64
        req = Request("海", None, 1, 24, self.out, size=(w, h), engine="turbo")
        configs, commands, stages = [], [], []
        def fake(args, folder, check, stage, config=None):
            if config is None:
                commands.append(args)
                return run_process(args, folder, check, stage)
            configs.append(config)
            if config["engine"] == "rife_check":
                self.assertTrue(config["optional"])
                stage("rife_missing", "")  # worker が「取得できない」と知らせる
            elif config["engine"] == "turbo":
                for i in range(config["count"]):
                    _png(folder / f"{i:04d}.png", w, h, 200 if i % 2 else 40)
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            poster = generate(req, self.out, lambda: None, lambda *a: stages.append(a))
        self.assertEqual([c["engine"] for c in configs], ["rife_check", "turbo"])
        self.assertFalse(configs[1].get("drawn_size"), "補間を通らないときは、出力の寸法で受け取る")
        self.assertEqual((poster.width, poster.height), (w, h))
        notices = [detail for title, detail in stages if "補間モデル" in str(detail) and "重ね合わせ" in str(detail)]
        self.assertEqual(len(notices), 1, stages)
        self.assertIn("約 19 MB", notices[0])
        self.assertNotIn("rife_missing", [title for title, _ in stages])
        vf = commands[0][commands[0].index("-vf") + 1]
        self.assertIn("framerate=fps=24", vf)
        raw = subprocess.run([find_ffmpeg(), "-v", "error", "-i", self.out, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             check=True, capture_output=True).stdout
        self.assertEqual(len(raw), 24 * w * h * 3)
        info = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", self.out],
                              capture_output=True, encoding="utf-8", errors="replace").stderr
        self.assertRegex(info, r"yuv420p\(tv, bt709[,)]")

    def test_turbo_with_rife_does_not_mention_blending(self):
        req = Request("海", None, 1, 24, self.out, size=(64, 64), engine="turbo")
        commands, stages = [], []
        def fake(args, folder, check, stage, config=None):
            if config is None:
                commands.append(args)
                return run_process(args, folder, check, stage)
            if config["engine"] in ("turbo", "rife"):
                for i in range(config["count"]):
                    _png(folder / f"{i:04d}.png", 64, 64)
        with patch("moviemaker.ai_movie.run_process", side_effect=fake):
            generate(req, self.out, lambda: None, lambda *a: stages.append(a))
        self.assertFalse([s for s in stages if "重ね合わせ" in str(s[1])])
        self.assertNotIn("framerate=", commands[0][commands[0].index("-vf") + 1])


if __name__ == "__main__":
    unittest.main()
