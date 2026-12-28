"""音の無い所を切り取る頼み。声の代わりに、強弱のある音と、静かな間を並べた素材で確かめる。"""
from dataclasses import replace
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

from PySide6.QtCore import QUrl

from moviemaker import silence
from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import Clip, Movie
from moviemaker.pipeline import ffmpeg_run
from test_edit_orders import OrderCase

VOICE = "0.3*sin(2*PI*220*t)*(0.55+0.45*sin(2*PI*4*t))*(between(t,1,3)+between(t,5,8))"


class SilenceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def sound(self, name, wave):
        path = self.folder / f"{name}.wav"
        ffmpeg_run(["-y", "-v", "error", "-f", "lavfi", "-i", wave, "-t", "10", str(path)], capture_output=True, check=True)
        return Clip(str(path), 10000, 10000, True)

    def test_only_the_voice_is_kept_whatever_the_loudness_and_the_hiss(self):
        for name, wave in (("clean", VOICE), ("hiss", f"{VOICE}+0.05*(random(0)-0.5)*2"), ("small", f"0.05*({VOICE})")):
            with self.subTest(name):
                movie, told = silence.tighten(Movie((replace(self.sound(name, f"aevalsrc='{wave}'"), fade=True),)))
                for clip, (start, end) in zip(movie.clips, ((850, 3150), (4850, 8150)), strict=True):
                    self.assertAlmostEqual(clip.start, start, delta=100)
                    self.assertAlmostEqual(clip.end, end, delta=100)
                self.assertEqual([(c.fade, c.fade_side) for c in movie.clips], [(True, "in"), (True, "out")])
                self.assertIn("3 か所", told)

    def test_music_and_an_empty_track_are_left_as_they_are(self):
        for name, wave, told in (("music", "sine=440", "ありませんでした"), ("empty", "anullsrc", "音がほとんど入っていない")):
            with self.subTest(name), self.assertRaisesRegex(ValueError, told):
                silence.tighten(Movie((self.sound(name, wave),)))
        with self.assertRaisesRegex(ValueError, "音の入ったクリップがありません"):
            silence.tighten(Movie((Clip("a.png", 4000, 4000),)))

    def test_a_silent_clip_beside_a_voice_is_kept_and_the_source_time_is_used(self):
        voice = replace(self.sound("voice", f"aevalsrc='{VOICE}'"), start=2000, end=7000, speed=2)
        empty = self.sound("empty", "anullsrc")
        movie, _ = silence.tighten(Movie((voice, empty)))
        self.assertEqual(movie.clips[-1], empty)
        self.assertEqual([round(t, -2) for c in movie.clips[:-1] for t in (c.start, c.end)], [2000, 3200, 4800, 7000])

    def test_the_longest_gaps_are_cut_when_there_are_too_many(self):
        found = []
        for i in range(300):
            found += [5000]*20+[0]*(20+i % 3*10)
        clip = Clip("a.mp4", len(found)*50, len(found)*50, True)
        with mock.patch.object(silence, "levels", return_value=found):
            movie, told = silence.tighten(Movie((clip,)))
        self.assertEqual(len(movie.clips), silence.MOST)
        self.assertIn("残しました", told)
        self.assertTrue(all(b.start-a.end > 1000 for a, b in zip(movie.clips, movie.clips[1:])))


class SilenceChatTests(OrderCase):
    def test_the_words_start_the_search_and_never_mute_the_movie(self):
        for text in ("無音のところを消して", "音がない部分をカットして", "しゃべってないところを切って", "話していない部分を全部カットしてください", "無音部分を自動でカット"):
            with self.subTest(text), mock.patch.object(type(self.studio), "cut_silence") as cut:
                self.sent(text, (Clip("a.mp4", 4000, 4000, True),))
                cut.assert_called_once_with()
                self.assertEqual(self.studio.movie.clips[0].volume, 100)
                self.assertEqual(edit_reading(text), "exact")
        self.refused((Clip("a.mp4", 4000, 4000, True),), ((("無音のところを消して明るくして",), "だけで送って"),))
        for text in ("無音の雪原", "静かな部屋", "静かな所で話す男", "声を大きくして叫ぶ男", "写真を見て笑う"):
            with self.subTest(text):
                self.assertEqual(edit_reading(text), "")

    def test_the_result_is_one_step_that_can_be_undone(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            path = Path(folder) / "a.wav"
            ffmpeg_run(["-y", "-v", "error", "-f", "lavfi", "-i", f"aevalsrc='{VOICE}'", "-t", "10", str(path)], capture_output=True, check=True)
            before = (Clip(str(path), 10000, 10000, True),)
            self.sent("無音のところを消して", before)
            job, end = self.studio.job, time.monotonic()+30
            self.assertIsNotNone(job)
            job.wait(30000)
            while self.studio.job and time.monotonic() < end:
                self.app.processEvents()
            self.assertEqual(len(self.studio.movie.clips), 2, self.studio.status.text())
            self.assertIn("切り取り", self.studio.status.text())
            self.studio.history(self.studio.undo_stack, self.studio.redo_stack)
            self.assertEqual(self.studio.movie.clips, before)
            for player in (self.studio.player, self.studio.other):  # 開いたままの素材は、Windows では消せない
                player.stop()
                player.setSource(QUrl())

    def test_open_seconds_are_counted_over_the_whole_movie(self):
        four = tuple(Clip(f"{name}.mp4", 2000, 2000, True) for name in "abcd")
        for text, seconds, names in (("5秒以降を消して", 5, "abc"), ("5秒から7秒だけ残して", 2, "cd"), ("最初の5秒だけ残して", 5, "abc"), ("最後の3秒を消して", 5, "abc"), ("最初の3秒を消して", 5, "bcd")):
            with self.subTest(text):
                reply = self.sent(text, four)
                clips = self.studio.movie.clips
                self.assertAlmostEqual(sum(c.duration for c in clips), seconds, delta=.01, msg=reply)
                self.assertEqual("".join(Path(c.path).stem for c in clips), names)

    def test_voice_photo_and_margin_words(self):
        clip = (Clip("a.mp4", 4000, 4000, True),)
        self.sent("声が小さいので大きくして", clip)
        self.assertEqual(self.studio.movie.clips[0].volume, 110)
        self.sent("写真をゆっくりズームして", clip)
        self.assertEqual(self.studio.movie.clips[0].glide, "ゆっくり近づく")
        for text in ("上下の黒い帯を消して", "余白を付けずに縦長にして"):
            with self.subTest(text):
                self.sent(text, clip)
                self.assertTrue(self.studio.movie.fill)
        self.assertTrue(self.studio.movie.size.startswith("縦"))


if __name__ == "__main__":
    unittest.main()
