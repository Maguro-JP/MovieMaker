"""絵を止める頼み。止めた前後と、止まっている間の絵を、書き出した動画で測って確かめる。"""
from dataclasses import replace
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from PySide6.QtWidgets import QApplication

from moviemaker import freeze
from moviemaker.chat import studio_command
from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import GLIDES, Clip, Movie, render
from moviemaker.pipeline import BT709_FILTER, BT709_TAGS, ffmpeg_run
from test_edit_orders import OrderCase

FPS, W, H = 30, 320, 180
app = QApplication.instance() or QApplication([])  # 字幕を描くのに要る


class HoldTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        keep = mock.patch("moviemaker.gpu_setup.data_root", lambda: self.folder / "app")
        keep.start()
        self.addCleanup(keep.stop)

    def clip(self, seconds=2):
        """白い棒が左から右へ動き続ける、色の付いた映像。"""
        path = self.folder / "動く棒.mp4"
        ffmpeg_run(["-y", "-v", "error", "-f", "lavfi", "-i", f"color=0x3060c0:s={W}x{H}:r={FPS}", "-f", "lavfi", "-i", f"color=white:s=20x{H}:r={FPS}",
                    "-f", "lavfi", "-i", "sine=300", "-filter_complex", "[0][1]overlay=x=t*120:y=0", "-map", "2:a", "-t", str(seconds),
                    "-crf", "12", "-pix_fmt", "yuv420p", str(path)], capture_output=True, check=True)
        return Clip(str(path), seconds*1000, seconds*1000, True)

    def frames(self, movie):
        out = self.folder / f"o{time.monotonic_ns()}.mp4"
        render(replace(movie, fps=FPS), out, preview=True)
        raw = ffmpeg_run(["-v", "error", "-i", str(out), "-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        return [raw[at:at+W*H] for at in range(0, len(raw), W*H)]

    def moved(self, a, b):
        return sum(abs(x-y) for x, y in zip(a[::7], b[::7]))/len(a[::7])

    def held(self, movie, point, hold, row=0):
        with_hold, told, chosen = freeze.add(replace(movie, fps=FPS), row, point, hold)
        return with_hold, told, chosen

    def test_the_picture_stands_still_and_goes_on_without_a_jump(self):
        movie, told, chosen = self.held(Movie((self.clip(),)), 1000, freeze.Hold(here=True, seconds=1))
        shown = self.frames(movie)
        steps = [self.moved(a, b) for a, b in zip(shown, shown[1:])]
        self.assertEqual((len(shown), chosen, len(movie.clips)), (90, 1, 3))
        usual = sorted(steps[5:25])[10]
        self.assertGreater(usual, 1)
        self.assertLess(max(steps[31:59]), usual/3)  # 止まっている間
        self.assertLess(max(steps[28:31]+steps[58:62]), usual*1.6)  # 止まる所と動き出す所で、絵が飛ばない
        self.assertIn("1.0 秒の所で、絵を 1 秒", told)

    def test_the_last_picture_stays(self):
        movie, _, _ = self.held(Movie((self.clip(),)), 0, freeze.Hold(-1, seconds=1))
        shown = self.frames(movie)
        self.assertEqual(len(shown), 90)
        self.assertLess(max(self.moved(shown[59], one) for one in shown[60:]), 1)
        self.assertGreater(self.moved(shown[45], shown[59]), 3)

    def test_look_and_slow_approach_go_on_while_it_stands(self):
        clip = replace(self.clip(), effect="セピア", turn="左右反転", glide=GLIDES[1], caption="春")
        movie, _, _ = self.held(Movie((clip,)), 1000, freeze.Hold(here=True, seconds=1))
        shown = self.frames(movie)
        steps = [self.moved(a, b) for a, b in zip(shown, shown[1:])]
        self.assertLess(max(steps[28:32]+steps[58:62]), sorted(steps[5:25])[10]*1.8)
        self.assertTrue(all(c.caption == "春" for c in movie.clips))

    def test_every_look_keeps_its_brightness_where_it_stops(self):
        """白黒や明るさの効果は、色の持ち方で掛かり方が変わる。HD の動画でも、止まる所で明るさが跳ねないこと。"""
        plain = self.folder / "色.mp4"
        ffmpeg_run(["-y", "-v", "error", "-f", "lavfi", "-i", "color=0xd03030:s=1280x720:r=30:d=1", "-vf", BT709_FILTER, *BT709_TAGS, "-crf", "12", str(plain)],
                   capture_output=True, check=True)
        untagged = self.folder / "色2.mp4"
        ffmpeg_run(["-y", "-v", "error", "-f", "lavfi", "-i", "color=0xd03030:s=320x180:r=30:d=1", "-pix_fmt", "yuv420p", "-crf", "12", str(untagged)],
                   capture_output=True, check=True)
        for path in (plain, untagged):
            for look in ({"effect": "なし"}, {"effect": "モノクロ"}, {"effect": "明るく"}, {"effect": "セピア"}, {"effect": "鮮やか", "contrast": 130}):
                with self.subTest(path=path.name, **look):
                    shown = self.frames(self.held(Movie((Clip(str(path), 1000, 1000, **look),)), 1000, freeze.Hold(here=True, seconds=.5))[0])
                    self.assertLess(self.moved(shown[28], shown[35]), 1.5)

    def test_fades_stay_at_the_two_ends(self):
        clip = replace(self.clip(), fade=True)
        for point, wanted in ((1000, [(True, "in"), (False, ""), (True, "out")]), (2000, [(True, "in"), (True, "out")]), (0, [(True, "in"), (True, "out")])):
            with self.subTest(point):
                movie, _, _ = self.held(Movie((clip,)), point, freeze.Hold(here=True))
                self.assertEqual([(c.fade, c.fade_side) for c in movie.clips], wanted)

    def test_the_same_place_makes_one_picture_and_a_saved_edit_opens(self):
        movie = Movie((self.clip(),))
        first = self.held(movie, 1000, freeze.Hold(here=True))[0]
        self.held(movie, 1000, freeze.Hold(here=True))
        self.assertEqual(len(list((self.folder / "app").rglob("*.png"))), 1)
        first.save(self.folder / "e.json")
        self.assertEqual(Movie.load(self.folder / "e.json").clips[1].duration, freeze.SECONDS)

    def test_where_it_cannot_be_held_is_told(self):
        movie = Movie((self.clip(),))
        for hold, part in ((freeze.Hold(3), "3番のクリップはありません"), (freeze.Hold(second=9, whole=True), "2.0 秒です"), (freeze.Hold(1, 5), "2.0 秒です"),
                           (freeze.Hold(1, seconds=99), "0.1〜60 秒")):
            with self.subTest(part), self.assertRaisesRegex(ValueError, part+".*何も変更していません"):
                self.held(movie, 0, hold)

    def test_stopping_is_told_as_stopping(self):
        with self.assertRaises(InterruptedError):
            freeze.add(Movie((self.clip(),)), 0, 1000, freeze.Hold(here=True), lambda: True)

    def test_a_picture_just_lasts_longer(self):
        still = Clip("a.png", 600000, 3000)
        movie, told, _ = freeze.add(Movie((still,)), 0, 0, freeze.Hold(1, seconds=2))
        self.assertEqual((len(movie.clips), movie.clips[0].end), (1, 5000))
        self.assertIn("5.0 秒", told)


class ReadTests(unittest.TestCase):
    def test_the_place_and_the_length_are_read(self):
        end = lambda n, s=freeze.SECONDS: freeze.Hold(n, seconds=s)
        for text, wanted in {"2番の最後を3秒止めて": end(2, 3), "最後の絵を3秒止めて": end(-1, 3), "2番を止めて": end(2), "最後だけ止めてください": end(-1),
                             "5秒のところで絵を3秒止めて": freeze.Hold(second=5, whole=True, seconds=3), "5秒で止めて": freeze.Hold(second=5, whole=True),
                             "2番の1.5秒のところで止めて": freeze.Hold(2, 1.5), "3秒止めて": freeze.Hold(here=True, seconds=3), "ここで止めて": freeze.Hold(here=True),
                             "ここで3秒静止させて": freeze.Hold(here=True, seconds=3)}.items():
            with self.subTest(text):
                self.assertEqual(freeze.read(text), wanted)
                self.assertEqual(edit_reading(text), "exact")

    def test_stopping_something_else_is_not_read(self):
        for text in ("止めて", "動画を止めて", "再生を止めて", "生成を止めて", "音楽を止めて", "車を止めて", "手を止めて振り向く少女", "最後に止まって振り返る", "一時停止して"):
            with self.subTest(text):
                self.assertIsNone(freeze.read(text))
        start = time.process_time()
        freeze.read("最後の絵を3秒"*2000)
        self.assertLess(time.process_time()-start, .2)


class ScreenTests(OrderCase):
    def test_the_chat_and_the_button_hold_the_picture(self):
        with mock.patch.object(freeze, "picture", return_value="s.png") as shot, mock.patch.object(type(self.studio), "start_job", lambda _, job: (job.run(), setattr(self, "job", job))):
            self.sent("2番の最後を3秒止めて", (Clip("a.mp4", 4000, 4000, True), Clip("b.mp4", 4000, 4000, True)))
            movie, _, chosen = self.job.result
            self.assertEqual(([Path(c.path).name for c in movie.clips], movie.clips[2].duration, chosen), (["a.mp4", "b.mp4", "s.png"], 3, 2))
            self.assertLess(shot.call_args[0][1], 4000)  # 終わりの時刻のコマは映らないので、その前のコマ
            self.studio.hold_picture()
            self.assertEqual(self.job.result[0].clips[0].path, "s.png")  # 再生位置は、始め

    def test_the_offered_way_to_change_the_length_works(self):
        pair = (Clip("a.mp4", 4000, 4000, True), Clip("s.png", 600000, 2000))
        for text, wanted in (("2番を3秒にして", 3), ("2番を1秒にして", 1)):
            self.sent(text, pair)
            self.assertEqual([c.duration for c in self.studio.movie.clips], [4, wanted], text)
        self.assertIn("「1番の最後を2秒止めて」", self.sent("1番を6秒にして", pair))

    def test_a_hold_beside_other_edits_is_not_dropped(self):
        for text in ("2番を3秒止めて明るくして", "明るくして、最後の絵を2秒止めて"):
            with self.subTest(text):
                self.assertIn("分けて送ってください", self.sent(text, (Clip("a.mp4", 4000, 4000, True),)*2))
                self.assertEqual(self.studio.movie, self.before)
        self.assertIn("2秒止めて", self.sent("途中で止めて", (Clip("a.mp4", 4000, 4000, True),)))


if __name__ == "__main__":
    unittest.main()
