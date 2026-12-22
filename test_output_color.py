"""アプリが書き出す MP4 の色が、どの経路でも BT.709 にそろうことを確かめる。

経路ごとに行列が違うと、動画編集でつないだ境目で色が変わる。素材は、色空間の情報が無い
BT.601 の動画（前の版の書き出しと同じ形）、情報つきの BT.709 の動画、静止画の 3 種類を使う。
"""
import os
import subprocess
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from moviemaker import cutting, pipeline
from moviemaker.frames import Frame
from moviemaker.pipeline import find_ffmpeg
from moviemaker.pngcodec import write_png

COLORS = [(230, 40, 40), (40, 200, 60), (40, 60, 230), (128, 128, 128)]
WIDTH, HEIGHT, FPS = 320, 180, 8


def bars(width=WIDTH, height=HEIGHT):
    return b"".join(bytes(c) * (width // 4) for c in COLORS) * height


def stream_line(path):
    """FFmpeg が読み取った映像の行（画素形式と色空間の情報が入る）。"""
    info = subprocess.run([find_ffmpeg(), "-hide_banner", "-i", str(path)],
                          capture_output=True, encoding="utf-8", errors="replace").stderr
    return next(line for line in info.splitlines() if "Video:" in line), info


def colors_at(path, seconds, width=WIDTH, height=HEIGHT):
    """指定の時刻のコマを BT.709 として復号し、4 色の帯の中心の色を返す。"""
    raw = subprocess.run([find_ffmpeg(), "-v", "error", "-ss", str(seconds), "-i", str(path),
                          "-vf", "scale=in_color_matrix=bt709", "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return [tuple(raw[(height // 2 * width + width // 8 + k * width // 4) * 3:][:3]) for k in range(4)], raw


class OutputColorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.still = self.root / "still.png"
        write_png(str(self.still), WIDTH, HEIGHT, bars())

    def tearDown(self):
        self.tmp.cleanup()

    def assert_bt709(self, path):
        line, _ = stream_line(path)
        # 行列・原色・伝達特性の 3 つがそろって bt709 のとき、FFmpeg は 1 つにまとめて書く。
        self.assertRegex(line, r"yuv420p\(tv, bt709[,)]")

    def assert_colors(self, path, seconds, width=WIDTH, height=HEIGHT):
        got, _ = colors_at(path, seconds, width, height)
        for color, want in zip(got, COLORS):
            for a, b in zip(color, want):
                self.assertAlmostEqual(a, b, delta=3, msg=f"{seconds} 秒: {want} -> {color}")

    def encode(self, name, *options):
        """静止画から 1 秒の動画を作る。options で行列と色空間の情報を決める。"""
        path = self.root / name
        subprocess.run([find_ffmpeg(), "-v", "error", "-y", "-loop", "1", "-framerate", str(FPS),
                        "-i", str(self.still), "-t", "1", *options, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(path)], check=True)
        return path

    def untagged_bt601(self, name="old.mp4"):
        return self.encode(name)

    def tagged_bt709(self, name="new.mp4"):
        return self.encode(name, "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                           "setparams=color_primaries=bt709:color_trc=bt709",
                           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                           "-color_range", "tv")

    def movie(self, paths, join="カット", size="素材  320 × 180", **first):
        clips = [replace(cutting.probe(str(p)), end=1000) for p in paths]
        clips = [replace(clips[0], **first)] + [replace(c, join=join) for c in clips[1:]]
        return cutting.Movie(tuple(clips), size=size, fps=FPS)

    def test_simple_animation_output_is_bt709(self):
        out = self.root / "simple.mp4"
        pipeline._encode([Frame(WIDTH, HEIGHT, bars())] * FPS, FPS, str(out), str(self.root))
        self.assert_bt709(out)
        self.assert_colors(out, 0.5)

    def test_chunked_output_is_bt709(self):
        out = self.root / "sink.mp4"
        sink = pipeline._open_sink(str(out), WIDTH, HEIGHT, FPS)
        sink.write([Frame(WIDTH, HEIGHT, bars())] * FPS)
        sink.close()
        self.assert_bt709(out)
        self.assert_colors(out, 0.5)

    def test_sources_without_color_info_are_read_as_bt601(self):
        # 試験の前提: 色空間の情報が無い素材は、既定の復号（BT.601）で元の色になる。
        old = self.untagged_bt601()
        line, _ = stream_line(old)
        self.assertNotIn("bt709", line)
        raw = subprocess.run([find_ffmpeg(), "-v", "error", "-i", str(old), "-frames:v", "1",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        red = tuple(raw[(HEIGHT // 2 * WIDTH + WIDTH // 8) * 3:][:3])
        for a, b in zip(red, COLORS[0]):
            self.assertAlmostEqual(a, b, delta=3)

    def test_cut_keeps_colors_across_mixed_sources(self):
        # 静止画 → 前の版の動画（BT.601・情報なし） → 新しい AI 動画（BT.709）を、切り替えでつなぐ。
        out = self.root / "cut.mp4"
        cutting.render(self.movie([self.still, self.untagged_bt601(), self.tagged_bt709()]), str(out))
        self.assert_bt709(out)
        for seconds in (0.5, 1.5, 2.5):
            self.assert_colors(out, seconds)

    def test_cut_starting_with_bt709_keeps_colors(self):
        # 新しい AI 動画が先頭のとき、後ろの素材（BT.601・静止画）の色が変わらない。
        out = self.root / "cut.mp4"
        cutting.render(self.movie([self.tagged_bt709(), self.untagged_bt601(), self.still]), str(out))
        self.assert_bt709(out)
        for seconds in (0.5, 1.5, 2.5):
            self.assert_colors(out, seconds)

    def test_crossfade_keeps_colors(self):
        out = self.root / "fade.mp4"
        movie = self.movie([self.tagged_bt709(), self.untagged_bt601(), self.still], join="クロスフェード")
        cutting.render(movie, str(out))
        self.assert_bt709(out)
        # 重なり（0.35 秒ずつ）の分だけ短くなる。各素材の重なりの外を読む。
        for seconds in (0.25, 1.0, 1.9):
            self.assert_colors(out, seconds)

    def test_small_material_in_hd_movie_with_sound(self):
        # HD でない寸法の素材を HD の動画に入れても、音声つきの素材でも、色がそろう。
        tone = self.root / "tone.wav"
        with wave.open(str(tone), "wb") as sound:
            sound.setparams((2, 2, 48000, 0, "NONE", ""))
            sound.writeframes(bytes(48000 * 4))
        old = self.untagged_bt601()
        voiced = self.root / "voiced.mp4"
        subprocess.run([find_ffmpeg(), "-v", "error", "-y", "-i", str(old), "-i", str(tone),
                        "-c:v", "copy", "-c:a", "aac", str(voiced)], check=True)
        out = self.root / "hd.mp4"
        movie = self.movie([voiced, self.tagged_bt709()], size=next(iter(cutting.SIZES)))
        self.assertTrue(movie.clips[0].audio)
        cutting.render(movie, str(out))
        line, info = stream_line(out)
        self.assertRegex(line, r"yuv420p\(tv, bt709[,)]")
        self.assertIn("1280x720", line)
        self.assertIn("Audio:", info)
        for seconds in (0.5, 1.5):
            self.assert_colors(out, seconds, 1280, 720)

    def test_caption_keeps_its_color(self):
        yellow = QColor(cutting.COLORS["黄"])

        def caption(clip, width, height):
            # 字の形は環境のフォントで変わるため、字幕の色の四角を置いて色だけを確かめる。
            image = QImage(width, height, QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.transparent)
            for y in range(height // 4, height * 3 // 4):
                for x in range(width // 4, width * 3 // 4):
                    image.setPixelColor(x, y, yellow)
            return image

        out = self.root / "caption.mp4"
        with patch.object(cutting, "caption_image", caption):
            cutting.render(self.movie([self.still, self.tagged_bt709()], caption="字幕"), str(out))
        self.assert_bt709(out)
        _, raw = colors_at(out, 0.5)
        got = tuple(raw[(HEIGHT // 2 * WIDTH + WIDTH // 2) * 3:][:3])
        for a, b in zip(got, (yellow.red(), yellow.green(), yellow.blue())):
            self.assertAlmostEqual(a, b, delta=4, msg=f"字幕の黄 {yellow.name()} -> {got}")
        # 字幕の無い 2 本目は、元の色のまま。
        self.assert_colors(out, 1.5)


if __name__ == "__main__":
    unittest.main()
