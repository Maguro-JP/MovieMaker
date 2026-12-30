"""場面ごとに違う明るさと色の濃さを、そろえる。"""
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from PySide6.QtWidgets import QApplication

from moviemaker import scene_tone
from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import Clip, Movie, probe, render
from moviemaker.pipeline import ffmpeg_run
from test_edit_orders import OrderCase

app = QApplication.instance() or QApplication([])


class ToneTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def clip(self, name, gain=1, color=1, seconds=1):
        """同じ絵を、黒からの明るさ gain 倍、色の濃さ color 倍にした動画。"""
        path = self.root / f"{name}.mp4"
        ffmpeg_run(["-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=160x90:r=10:d={seconds}", "-vf",
                    f"format=yuv420p,lutyuv=y=16+(val-16)*{.5*gain}:u=128+(val-128)*{.4*color}:v=128+(val-128)*{.4*color}", str(path)], check=True)
        return probe(str(path))

    def tones(self, movie):
        return [scene_tone._measured(clip, lambda: False) for clip in movie.clips]

    def test_different_scenes_come_closer_and_the_written_movie_too(self):
        movie = Movie((self.clip("a"), self.clip("b", .8), self.clip("c", 1.2)), fps=10)
        even, told = scene_tone.even(movie)
        def spread(values):
            return max(values)/min(values)
        self.assertGreater(spread([tone.light for tone in self.tones(movie)]), 1.4)
        self.assertLess(spread([tone.light for tone in self.tones(even)]), 1.06)
        self.assertEqual(even.clips[0], movie.clips[0])
        self.assertIn("2番を明るく", told)
        self.assertIn("3番を暗く", told)
        out = self.root / "out.mp4"
        render(even, str(out), preview=True)
        whole = probe(str(out))
        parts = [scene_tone._measured(replace(whole, start=at, end=at+800), lambda: False).light for at in (100, 1100, 2100)]
        self.assertLess(spread(parts), 1.06)

    def test_black_stays_black(self):
        lit = scene_tone._lit(Clip("a.mp4", 1000, 1000), 1.3, 1)
        black = 16/255
        self.assertAlmostEqual(lit.contrast/100*(black-.5)+.5+lit.brightness/100, black, delta=.006)

    def test_own_settings_are_kept_as_the_starting_point(self):
        dim = replace(self.clip("a"), brightness=-10, contrast=80)
        even, _ = scene_tone.even(Movie((dim, self.clip("b"), self.clip("c"))))
        self.assertLess(abs(self.tones(even)[0].light/self.tones(even)[1].light-1), .06)

    def test_colors_come_closer(self):
        movie = Movie((self.clip("a"), self.clip("b", color=.85), self.clip("c")))
        even, told = scene_tone.even(movie)
        before, after = ([tone.rich for tone in self.tones(each)] for each in (movie, even))
        self.assertLess(abs(after[1]/after[0]-1), abs(before[1]/before[0]-1)/2)
        self.assertIn("2番を色を濃く", told)

    def test_a_night_scene_is_only_moved_a_little_and_told(self):
        movie = Movie((self.clip("a"), self.clip("b"), self.clip("night", .3)))
        even, told = scene_tone.even(movie)
        self.assertLessEqual(even.clips[2].contrast, 130)
        self.assertIn("3番は、差が大きいので", told)

    def test_one_shot_cut_in_two_does_not_jump(self):
        source = self.clip("a", .8, seconds=2)
        pieces = replace(source, end=1000), replace(source, start=1000)
        even, _ = scene_tone.even(Movie((*pieces, self.clip("b"), self.clip("c"))))
        look = [(clip.brightness, clip.contrast, clip.saturation) for clip in even.clips]
        self.assertEqual(look[0], look[1])
        self.assertNotEqual(look[0], (0, 100, 100))

    def test_gray_and_black_scenes_are_left_alone(self):
        gray = replace(self.clip("a"), effect="モノクロ")
        dark = self.clip("d", .01, 0)
        even, _ = scene_tone.even(Movie((self.clip("b", .8), self.clip("c"), gray, dark)))
        self.assertAlmostEqual(even.clips[2].saturation, even.clips[2].contrast, delta=1)
        self.assertEqual(even.clips[3], dark)

    def test_nothing_to_do_is_told(self):
        with self.assertRaisesRegex(ValueError, "2 つ以上"):
            scene_tone.even(Movie((self.clip("a"),)))
        with self.assertRaisesRegex(ValueError, "もうそろっています"):
            scene_tone.even(Movie((self.clip("a"), self.clip("b"))))

    def test_stopping_is_followed(self):
        with self.assertRaisesRegex(RuntimeError, "中止"):
            scene_tone.even(Movie((self.clip("a"), self.clip("b"))), lambda: True)


class WordTests(OrderCase):
    PAIR = (Clip("a.mp4", 4000, 4000, True), Clip("b.mp4", 3000, 3000, True), Clip("c.mp4", 2000, 2000, True))

    def test_the_words_start_the_measuring(self):
        for text in ("明るさをそろえて", "場面ごとの色味を統一してください", "場面ごとに明るさがバラバラなのでそろえて", "明るさと色をそろえて", "全部の場面の明るさを同じにして"):
            with self.subTest(text), mock.patch.object(self.studio, "even_tone") as even:
                self.sent(text, self.PAIR)
                even.assert_called_once_with()
                self.assertEqual(edit_reading(text), "exact")

    def test_other_sentences_are_left_alone(self):
        for text in ("明るくして", "色をそろえた服の二人が歩く", "音量をそろえて", "声を合わせて歌う", "明るい色の花が咲く", "明るさをそろえて字幕を付けて"):
            with self.subTest(text):
                self.assertFalse(scene_tone.asks(text))
        start = time.process_time()
        self.assertFalse(scene_tone.asks("場面の明るさ"*50000) or scene_tone.asks("場面の"*19))
        self.assertLess(time.process_time()-start, .2)

    def test_the_button_measures_and_the_result_can_be_undone(self):
        self.sent("明るくして", self.PAIR)
        with mock.patch.object(scene_tone, "_measured", side_effect=lambda clip, stopped: scene_tone.Tone(
                {"a.mp4": 80, "b.mp4": 100, "c.mp4": 100}[clip.path], 150, 10, np.zeros((3, 2, 2)), np.zeros((3, 2, 2)))):
            before = self.studio.movie
            self.studio.even_tone()
            end = time.time()+20
            while self.studio.job and time.time() < end:
                app.processEvents()
                time.sleep(.01)
        self.assertIn("1番を明るく", self.studio.status.text())
        self.assertGreater(self.studio.movie.clips[0].contrast, 110)
        self.studio.history(self.studio.undo_stack, self.studio.redo_stack)
        self.assertEqual(self.studio.movie, before)

    def test_a_scene_goes_last_or_is_shown_again_at_the_end(self):
        for text, wanted in (("1番を最後にもう一度入れて", "abca"), ("2番をもう一度最後に入れて", "abcb"), ("1番を最後に入れて", "bca")):
            with self.subTest(text):
                self.sent(text, self.PAIR)
                self.assertEqual("".join(clip.path[0] for clip in self.studio.movie.clips), wanted)
        self.assertIn("9番のクリップはありません", self.sent("9番を最後にもう一度入れて", self.PAIR))

    def test_what_cannot_be_done_gets_a_way(self):
        for text, words in (("4秒の動画にして", "10秒に収めて"), ("前半を2回繰り返して", "2つに分ける"), ("全部の場面を同じ長さにして", "2番を3秒にして")):
            with self.subTest(text):
                self.assertIn(words, self.sent(text, self.PAIR))
                self.assertEqual(self.studio.movie, self.before)


if __name__ == "__main__":
    unittest.main()
