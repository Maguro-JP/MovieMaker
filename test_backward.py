"""逆再生と往復。コマの順番と、つなぎ目と、色を、書き出した動画で測って確かめる。"""
from dataclasses import replace
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

from PySide6.QtWidgets import QApplication

from moviemaker import backward
from moviemaker.backward import Turn
from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import GLIDES, Clip, Movie, probe, render
from moviemaker.pipeline import BT709_FILTER, BT709_TAGS, ffmpeg_run
from test_edit_orders import OrderCase

FPS, W, H = 30, 320, 180
app = QApplication.instance() or QApplication([])


class PictureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        keep = mock.patch("moviemaker.gpu_setup.data_root", lambda: self.folder / "app")
        keep.start()
        self.addCleanup(keep.stop)

    def clip(self, seconds=2, name="動く棒", rate=FPS, speed=120):
        """白い棒が左から右へ動き続ける、音の付いた映像。"""
        path = self.folder / f"{name}.mp4"
        ffmpeg_run(["-y", "-v", "error", "-f", "lavfi", "-i", f"color=0x3060c0:s={W}x{H}:r={rate}", "-f", "lavfi", "-i", f"color=white:s=20x{H}:r={rate}",
                    "-f", "lavfi", "-i", "sine=300", "-filter_complex", f"[0][1]overlay=x=t*{speed}:y=0", "-map", "2:a", "-t", str(seconds),
                    "-crf", "12", "-pix_fmt", "yuv420p", str(path)], capture_output=True, check=True)
        return probe(str(path))

    def frames(self, movie):
        out = self.folder / f"o{time.monotonic_ns()}.mp4"
        render(replace(movie, fps=FPS), out, preview=True)
        raw = ffmpeg_run(["-v", "error", "-i", str(out), "-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
        return [raw[at:at+W*H] for at in range(0, len(raw), W*H)]

    def bars(self, movie):
        """コマごとの、白い棒の真ん中の場所。"""
        found = []
        for one in self.frames(movie):
            line = one[W*90:W*91]
            bright = [x for x in range(W) if line[x] > 190]
            found.append(sum(bright)/len(bright) if bright else None)
        return found

    def turn(self, movie, *args, row=0, **options):
        return backward.apply(replace(movie, fps=FPS), row, Turn(*args, **options))

    def test_every_frame_comes_in_the_other_order(self):
        clip = self.clip(3, speed=90)
        with mock.patch.object(backward, "_MEMORY", W*H*1.5*20):  # 分けて並べる所も通す
            movie, told, _ = self.turn(Movie((clip,)))
        go, back = self.bars(Movie((clip,))), self.bars(movie)
        self.assertEqual(len(back), 90)
        self.assertLess(max(abs(a-b) for a, b in zip(reversed(go), back)), 2)
        self.assertFalse(movie.clips[0].audio)
        self.assertIn("音は入りません", told)

    def test_only_the_used_part_is_turned_and_speed_stays(self):
        clip = replace(self.clip(3), start=1000, end=2000, speed=2)
        movie, _, _ = self.turn(Movie((clip,)))
        self.assertEqual((movie.clips[0].duration, movie.clips[0].speed), (.5, 2))
        shown = self.bars(movie)
        self.assertAlmostEqual(shown[0], 246, delta=10)
        self.assertAlmostEqual(shown[-1], 134, delta=10)

    def test_there_and_back_turns_without_standing_still(self):
        movie, told, _ = self.turn(Movie((replace(self.clip(1), fade=False),)), there_and_back=True)
        steps = [b-a for a, b in zip(self.bars(movie), self.bars(movie)[1:])]
        self.assertIn(len(steps), (58, 59))
        self.assertGreater(min(steps[2:26]), 2)
        self.assertLess(max(steps[31:56]), -2)
        self.assertLessEqual(sum(abs(step) < 2 for step in steps), 1)
        self.assertIn("1.0 秒から 2.0 秒", told)

    def test_fades_and_slow_approach_go_on_over_the_turn(self):
        movie, _, _ = self.turn(Movie((replace(self.clip(1), fade=True, glide=GLIDES[1]),)), there_and_back=True)
        self.assertEqual([(c.fade, c.fade_side, c.glide) for c in movie.clips], [(True, "in", GLIDES[1]), (True, "out", GLIDES[2])])

    def test_the_whole_movie_runs_from_the_end(self):
        a, b, c = (replace(self.clip(1, name), caption=name) for name in "abc")
        movie = Movie((a, replace(b, join="クロスフェード", overlap_ms=200), c))
        turned, told, _ = self.turn(movie, whole=True)
        self.assertEqual([(one.caption, one.join) for one in turned.clips], [("c", "カット"), ("b", "カット"), ("a", "クロスフェード")])
        self.assertEqual(turned.clips[2].overlap_ms, 200)
        self.assertIn("動画の全体", told)
        both, _, _ = self.turn(movie, whole=True, there_and_back=True)
        self.assertEqual([one.caption for one in both.clips], list("abccba"))
        self.assertEqual([one.join for one in both.clips], ["カット", "クロスフェード", "カット", "カット", "カット", "クロスフェード"])

    def test_colors_stay_the_same(self):
        for name, extra in (("付き", ["-vf", BT709_FILTER, *BT709_TAGS]), ("無し", ["-pix_fmt", "yuv420p"])):
            path = self.folder / f"{name}.mp4"
            ffmpeg_run(["-y", "-v", "error", "-f", "lavfi", "-i", "color=0xd03030:s=1280x720:r=30:d=1", *extra, "-crf", "12", str(path)], capture_output=True, check=True)
            for look in ({}, {"effect": "モノクロ"}, {"effect": "セピア"}):
                with self.subTest(name, **look):
                    clip = replace(probe(str(path)), **look)
                    a, b = (self.frames(movie)[10] for movie in (Movie((clip,)), self.turn(Movie((clip,)))[0]))
                    self.assertLess(abs(sum(a)-sum(b))/len(a), 1.5)

    def test_slow_motion_keeps_the_fine_frames(self):
        clip = replace(self.clip(1, "細かい", 60), speed=.5)
        steps = [b-a for a, b in zip(self.bars(self.turn(Movie((clip,)))[0]), self.bars(self.turn(Movie((clip,)))[0])[1:])]
        self.assertLess(sum(abs(step) < 1 for step in steps[3:-3]), 3)

    def test_the_same_part_is_made_once_and_a_saved_edit_opens(self):
        clip = self.clip(1)
        first, _, _ = self.turn(Movie((clip,)))
        with mock.patch.object(backward, "run_ffmpeg", side_effect=AssertionError):
            self.assertEqual(self.turn(Movie((clip,)))[0], first)
        first.save(self.folder / "e.json")
        self.assertEqual(Movie.load(self.folder / "e.json").clips[0].duration, 1)

    def test_what_cannot_be_turned_is_told(self):
        still = Clip("a.png", 600000, 3000)
        for clip, turn, part in ((still, Turn(), "動きがない"), (still, Turn(3), "3番のクリップはありません"), (Clip("a.mp4", 500000, 500000), Turn(), "120 秒まで")):
            with self.subTest(part), self.assertRaisesRegex(ValueError, part+".*何も変更していません"):
                backward.apply(Movie((clip,)), 0, turn)

    def test_stopping_is_followed_and_leaves_no_file(self):
        with self.assertRaises(InterruptedError):
            backward.apply(Movie((self.clip(),)), 0, Turn(), lambda: True)
        self.assertEqual([p for p in (self.folder / "app").rglob("*") if p.is_file()], [])


class ReadTests(unittest.TestCase):
    def test_requests_are_read(self):
        for text, wanted in {"逆再生にして": Turn(), "2番を逆再生してください": Turn(2), "最後の場面を逆回しにして": Turn(-1), "動画全体を逆再生して": Turn(whole=True),
                             "全部の場面を逆再生にして": Turn(whole=True), "巻き戻しのように見せて": Turn(), "巻き戻しみたいに逆から再生して": Turn(), "後ろから再生して": Turn(),
                             "往復させて": Turn(there_and_back=True), "2番を行ったり来たりさせて": Turn(2, there_and_back=True), "行って戻るようにして": Turn(there_and_back=True),
                             "ブーメランみたいにして": Turn(there_and_back=True)}.items():
            with self.subTest(text):
                self.assertEqual(backward.read(text), wanted)
                self.assertEqual(edit_reading(text), "exact")

    def test_scenes_and_other_requests_are_left_alone(self):
        for text in ("逆再生する滝", "巻き戻して", "ブーメランを投げる少年", "部屋を行ったり来たりする男", "行って戻る船", "最初の1秒を逆再生して", "往復する電車", "最後から切って", "犬が行って戻ってくる"):
            with self.subTest(text):
                self.assertIsNone(backward.read(text))
        start = time.process_time()
        backward.read("動画を逆"*50000)
        backward.read("行って"*19)
        self.assertLess(time.process_time()-start, .2)


class ScreenTests(OrderCase):
    PAIR = (Clip("a.mp4", 4000, 4000, True), Clip("b.mp4", 4000, 4000, True))

    def test_the_chat_and_the_buttons_turn_the_scene(self):
        with mock.patch.object(backward, "file", return_value="r.mp4"), mock.patch.object(type(self.studio), "start_job", lambda _, job: (job.run(), setattr(self, "job", job))):
            self.sent("2番を逆再生して", self.PAIR)
            self.assertEqual([c.path for c in self.job.result[0].clips], ["a.mp4", "r.mp4"])
            self.sent("往復させて", self.PAIR[:1])
            self.assertEqual([c.path for c in self.job.result[0].clips], ["a.mp4", "r.mp4"])
            self.studio.play_backward(Turn())
            self.assertEqual([c.path for c in self.job.result[0].clips], ["r.mp4"])

    def test_a_part_or_a_mix_gets_a_way(self):
        for text in ("最初の1秒を逆再生して", "巻き戻して"):
            with self.subTest(text):
                self.assertIn("逆再生", self.sent(text, self.PAIR))
                self.assertEqual(self.studio.movie, self.before)

    def test_little_by_little_means_a_fade(self):
        for text, at, side in (("だんだん暗くして", 1, "out"), ("徐々に明るくしてください", 0, "in"), ("最後にだんだん暗くして", 1, "out"), ("最後だけだんだん暗くして", 1, "out"), ("1番をだんだん暗くして", 0, "out"), ("2番を次第に明るくなるようにして", 1, "in")):
            with self.subTest(text):
                self.sent(text, self.PAIR)
                self.assertEqual([(c.fade, c.fade_side, c.brightness) for c in self.studio.movie.clips], [(i == at, side if i == at else "", 0) for i in range(2)])
        for text, words in (("だんだん速くして", "場面ごとに"), ("2番を徐々にゆっくりにして", "場面ごとに"), ("最初をだんだん暗くして", "フェードイン")):
            with self.subTest(text):
                self.assertIn(words, self.sent(text, self.PAIR))
                self.assertEqual(self.studio.movie, self.before)

    def test_number_zero_is_not_the_chosen_scene(self):
        for text in ("0番を逆再生して", "0番の動画を往復させて"):
            with self.subTest(text):
                self.assertIn("0番のクリップはありません", self.sent(text, self.PAIR))
                self.assertEqual(self.studio.movie, self.before)

    def test_the_same_length_is_not_an_error_of_stretching(self):
        pair = (Clip("s.png", 600000, 2000), Clip("a.mp4", 4000, 4000, True))
        self.assertNotIn("伸ばせません", self.sent("1番を2秒にして", pair))
        self.assertIn("もう 4 秒です", self.sent("2番を4秒にして", pair))
        self.assertIn("往復させて", self.sent("2番を8秒にして", pair))


if __name__ == "__main__":
    unittest.main()
