"""音量をそろえる頼み。大きさの違う音を書き出して、測って確かめる。"""
from array import array
from dataclasses import replace
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from moviemaker import loudness
from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import Clip, Movie, render
from moviemaker.pipeline import ffmpeg_run
from test_edit_orders import OrderCase


class LoudnessTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def clip(self, size, wave="sin(2*PI*220*t)", seconds=3):
        path = self.folder / f"{len(list(self.folder.iterdir()))}.mp4"
        ffmpeg_run(["-y", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=64x64:r=30", "-f", "lavfi", "-i", f"aevalsrc='{size}*{wave}'",
                    "-t", str(seconds), "-pix_fmt", "yuv420p", str(path)], capture_output=True, check=True)
        return Clip(str(path), seconds*1000, seconds*1000, True)

    def heard(self, movie):
        """書き出した動画の、1 秒ごとの音の大きさと、いちばん大きい波。"""
        out = Path(tempfile.mkdtemp(dir=self.folder)) / "o.mp4"
        render(movie, out, preview=True)
        raw = array("h", ffmpeg_run(["-v", "error", "-i", str(out), "-f", "s16le", "-ac", "1", "-ar", "8000", "-"], capture_output=True, check=True).stdout)
        return [(sum(v*v for v in raw[at:at+8000])/8000)**.5 for at in range(0, len(raw)-7999, 8000)], max(map(abs, raw))

    def test_the_exported_sounds_come_out_alike(self):
        movie = Movie((self.clip(.1), self.clip(.4), self.clip(.2)))
        before, _ = self.heard(movie)
        even, told = loudness.even(movie)
        after, _ = self.heard(even)
        self.assertGreater(max(before[1::3])/min(before[1::3]), 3.5)
        self.assertLess(max(after[1::3])/min(after[1::3]), 1.1)
        self.assertEqual(even.clips[2].volume, 100)  # まん中の大きさのクリップは動かさない
        self.assertIn("1番 200%", told)

    def test_pauses_do_not_count_and_the_sound_never_breaks(self):
        talk = self.clip(.2, "sin(2*PI*220*t)*between(mod(t,3),0,1)", 9)
        with self.assertRaisesRegex(ValueError, "もうそろっています"):
            loudness.even(Movie((talk, self.clip(.2))))
        spiky = self.clip(.05, "sin(2*PI*220*t)*(1+17*between(t,1,1.02))")  # 小さい声の中に、大きい音が 1 つある
        even, _ = loudness.even(Movie((spiky, self.clip(.4), self.clip(.4))))
        self.assertLess(self.heard(replace(even, clips=even.clips[:1]))[1], 32700)

    def test_a_faint_clip_does_not_pull_everything_down(self):
        even, told = loudness.even(Movie((self.clip(.01), self.clip(.4), self.clip(.4))))
        self.assertEqual([c.volume for c in even.clips], [200, 50, 50])
        self.assertIn("1番は、元の音が小さい", told)

    def test_short_pieces_of_one_recording_share_a_volume(self):
        source = self.clip(1, "sin(2*PI*220*t)*(0.1+0.1*gt(t,1))", 2)
        pieces = [replace(source, start=0, end=1000), replace(source, start=1000, end=2000)]
        even, _ = loudness.even(Movie((*pieces, self.clip(.4), self.clip(.4), self.clip(.4))))
        self.assertEqual(even.clips[0].volume, even.clips[1].volume)

    def test_nothing_to_compare_is_told(self):
        for clips in ((self.clip(.2),), (self.clip(.2), Clip("a.png", 4000, 4000)), (self.clip(.2), replace(self.clip(.2), volume=0))):
            with self.subTest(clips), self.assertRaisesRegex(ValueError, "2 つ以上"):
                loudness.even(Movie(clips))


class WordTests(OrderCase):
    def advised(self, cases):
        """できない頼みに、代わりにできることを答え、何も変えない。"""
        for text, words in cases:
            with self.subTest(text):
                self.assertIn(words, self.sent(text, (Clip("a.mp4", 4000, 4000, True),)*2))
                self.assertEqual(self.studio.movie, self.before)

    def test_the_words_start_the_measuring(self):
        clips = (Clip("a.mp4", 4000, 4000, True),)*2
        for text in ("音量をそろえて", "音の大きさをそろえてください", "クリップごとに音量がバラバラなので揃えて", "全部のクリップの音量を同じにして", "音量の差をなくして"):
            with self.subTest(text), mock.patch.object(self.studio, "even_volume") as even:
                self.sent(text, clips)
                even.assert_called_once_with()
                self.assertEqual(edit_reading(text), "exact")
        self.advised((("BGMと声の音量をそろえて", "音楽を小さくして"), ("1番と2番の音量をそろえて", "全部のクリップで")))
        for text in ("音量をそろえて明るくして", "字幕の大きさをそろえて", "声をそろえて歌う子供たち"):
            with self.subTest(text):
                self.assertFalse(loudness.asks(text))

    def test_other_ways_to_say_the_same_thing_are_read(self):
        clip = Clip("a.mp4", 4000, 4000, True)
        for text in ("ぼんやりしてるのをくっきりさせて", "くっきりさせて", "画面がぼやけてるのでくっきりさせて"):
            with self.subTest(text):
                self.sent(text, (clip,))
                self.assertEqual(self.studio.movie.clips[0].effect, "シャープ")
        self.sent("くっきりさせて明るくして", (clip,))
        self.assertEqual((self.studio.movie.clips[0].effect, self.studio.movie.clips[0].brightness > 0), ("シャープ", True))
        self.sent("2番のざらつきを消して", (clip, clip))
        self.assertEqual([c.denoise for c in self.studio.movie.clips], [False, True])
        self.sent("ショート動画にして", (clip,))
        self.assertTrue(self.studio.movie.size.startswith("縦"))
        self.advised((("見やすくして", "明るくして"), ("字幕を太くして", "太さ"), ("サムネイルを作って", "サムネイル"), ("1番と2番を並べて表示して", "並べたり")))
        for text in ("くっきりした影の中を歩く猫", "ショート動画に出る犬", "ザラザラした壁に触れる"):
            with self.subTest(text):
                self.assertEqual(edit_reading(text), "")


if __name__ == "__main__":
    unittest.main()
