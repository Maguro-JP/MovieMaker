"""手ぶれの補正と、終わりで小さくなる音。書き出した物の動きと音の大きさを測って確かめる。"""
from array import array
from dataclasses import replace
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PySide6.QtGui import QColor, QImage, QPainter

from moviemaker import cutting
from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import Clip, Movie, render
from moviemaker.pipeline import ffmpeg_run
from test_edit_orders import OrderCase


class RenderTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def made(self, name, *args):
        path = self.folder / name
        ffmpeg_run(["-y", "-v", "error", *args, str(path)], capture_output=True, check=True)
        return path

    def loudness(self, movie):
        """0.1 秒ごとの音の大きさ。"""
        out = Path(tempfile.mkdtemp(dir=self.folder)) / "o.mp4"
        render(movie, out, preview=True)
        raw = array("h", ffmpeg_run(["-v", "error", "-i", str(out), "-f", "s16le", "-ac", "1", "-ar", "8000", "-"], capture_output=True, check=True).stdout)
        return [(sum(v * v for v in raw[at:at + 800]) / 800) ** .5 for at in range(0, len(raw) - 799, 800)]

    def test_a_shaken_picture_stands_almost_still(self):
        picture = QImage(480, 300, QImage.Format.Format_RGB32)
        picture.fill(QColor(90, 90, 90))
        painter, chance = QPainter(picture), random.Random(1)
        for _ in range(250):
            painter.fillRect(chance.randrange(470), chance.randrange(290), chance.randrange(6, 30), chance.randrange(6, 30), QColor(*(chance.randrange(256) for _ in range(3))))
        painter.end()
        self.assertTrue(picture.save(str(self.folder / "p.png")))
        shaken = self.made("s.mp4", "-loop", "1", "-framerate", "30", "-i", str(self.folder / "p.png"), "-t", "2", "-vf",
                           "crop=432:244:'24+5*sin(2*PI*1.7*t)+3*sin(2*PI*3.9*t)':'28+5*sin(2*PI*1.3*t+2)',format=yuv420p", "-crf", "12")

        def moved(steady):
            out = self.folder / f"{steady}.mp4"
            render(Movie((Clip(str(shaken), 2000, 2000, steady=steady),)), out, preview=True)
            raw = ffmpeg_run(["-v", "error", "-i", str(out), "-vf", "scale=160:90,format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
            shots = [raw[at:at + 14400] for at in range(0, len(raw), 14400)]
            self.assertEqual(len(shots), 60)
            return sum(sum(abs(a - b) for a, b in zip(one[::7], two[::7])) for one, two in zip(shots, shots[1:]))

        self.assertLess(moved(True), moved(False) * .5)

    def test_an_ffmpeg_without_the_part_says_what_to_do(self):
        with mock.patch.object(cutting, "run_ffmpeg", side_effect=ValueError("No such filter: 'vidstabdetect'")):
            with self.assertRaisesRegex(ValueError, "「手ぶれを補正」を外して"):
                cutting.steadying([], ["null"], 640, 360, 30, self.folder, lambda: False)

    def test_the_music_and_the_faded_sound_end_quietly(self):
        tone = self.made("t.wav", "-f", "lavfi", "-i", "sine=440", "-t", "2")
        plain = self.made("v.mp4", "-f", "lavfi", "-i", "color=gray:s=64x64:r=30", "-t", "6", "-pix_fmt", "yuv420p")
        heard = self.loudness(Movie((Clip(str(plain), 6000, 6000),), music=str(tone), level=100))  # 2 秒の曲も、繰り返して終わりまで流れる
        self.assertGreater(min(heard[:39]), heard[10] * .7)
        self.assertLess(heard[-1], heard[10] * .1)
        voiced = self.made("a.mp4", "-f", "lavfi", "-i", "color=gray:s=64x64:r=30", "-f", "lavfi", "-i", "sine=440", "-t", "3", "-pix_fmt", "yuv420p")
        clip = Clip(str(voiced), 3000, 3000, True)
        for side, first, last in (("", True, True), ("in", True, False), ("out", False, True)):
            with self.subTest(side):
                heard = self.loudness(Movie((replace(clip, fade=True, fade_side=side),)))
                self.assertEqual((heard[0] < heard[15] * .6, heard[-1] < heard[15] * .6), (first, last), heard)


class WordTests(OrderCase):
    def test_the_words_put_it_on_and_take_it_off(self):
        clip = Clip("a.mp4", 4000, 4000, True)
        for text in ("手ブレを直して", "手ぶれを補正して", "手ブレがひどいので直して", "画面の揺れを抑えて", "手ブレをなくして"):
            with self.subTest(text):
                self.sent(text, (clip,))
                self.assertTrue(self.studio.movie.clips[0].steady)
                self.assertTrue(edit_reading(text))
        self.sent("手ぶれ補正をやめて", (replace(clip, steady=True),))
        self.assertFalse(self.studio.movie.clips[0].steady)
        self.refused((Clip("a.png", 4000, 4000),), ((("手ブレを直して",), "写真には"),))
        for text in ("手ブレのある映像の中を走る男", "地震で建物が揺れる"):
            with self.subTest(text):
                self.assertEqual(edit_reading(text), "")

    def test_a_request_about_the_sound_does_not_darken_the_picture(self):
        clips = (Clip("a.mp4", 4000, 4000, True),)
        self.refused(clips, ((("最後は音をフェードアウトして",), "音だけを"), (("BGMをフェードアウトして",), "自動で小さくなって")))


if __name__ == "__main__":
    unittest.main()
