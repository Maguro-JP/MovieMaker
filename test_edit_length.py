"""編集のチャットから、動画全体の長さを決める試験（収める、縮める、伸ばす、繰り返す、真ん中だけ残す）。"""
from dataclasses import replace
from pathlib import Path
import time
import unittest

from moviemaker import edit_advice, edit_length
from moviemaker.chat_commands import Halves, edit_reading
from moviemaker.cutting import BLACK_NAME, Clip, Movie
from test_edit_orders import OrderCase as _OrderCase

THREE = (Clip("a.mp4", 4000, 4000, True), Clip("b.mp4", 2000, 2000, True), Clip("c.mp4", 8000, 8000, True, start=4000, speed=2))  # 4 + 2 + 2 秒


class LengthTests(_OrderCase):
    def lengths(self):
        return [round(c.duration, 2) for c in self.studio.movie.clips]

    def names(self):
        return "".join(Path(c.path).stem for c in self.studio.movie.clips)

    def test_every_scene_is_kept_when_the_whole_is_made_shorter(self):
        for texts, wanted in ((("全体を4秒に収めて", "4秒以内にして", "全部で4秒にして", "動画を4秒に縮めて", "4秒にまとめて", "4秒に収まるようにして", "半分の長さにして"), [2, 1, 1]),
                              (("もっと短くして", "全体を短くして", "尺を短くして"), [3, 1.5, 1.5]), (("もう少し短くして",), [3.6, 1.8, 1.8])):
            for text in texts:
                with self.subTest(text):
                    reply = self.sent(text, THREE)
                    self.assertEqual(self.lengths(), wanted, reply)
                    self.assertIn("8.0 秒から", reply)
                    self.assertEqual([c.start for c in self.studio.movie.clips], [0, 0, 4000])  # 始まりは変えない
                    self.assertEqual(edit_reading(text), "exact")
                    self.assertEqual(len(self.studio.undo_stack), 1)

    def test_the_whole_is_made_longer_by_playing_slowly(self):
        reply = self.sent("12秒に伸ばして", THREE)
        self.assertEqual(self.lengths(), [6, 3, 3], reply)
        self.assertIn("ゆっくり", reply)
        self.refused(THREE, ((("1分に伸ばして", "20秒にして"), "16.0 秒まで"),))

    def test_a_length_and_another_request_are_both_done(self):
        for text in ("全体を4秒に収めて、2番を明るくして", "2番を明るくして全体を4秒に収めて"):
            with self.subTest(text):
                self.sent(text, THREE)
                self.assertEqual((self.lengths(), [c.brightness for c in self.studio.movie.clips]), ([2, 1, 1], [0, 5, 0]))
                self.assertEqual(len(self.studio.undo_stack), 1)
        self.refused(THREE, ((("明るくして全体を100秒に伸ばして", "全体を100秒に伸ばして、2番を明るくして"), "何も変更していません"),))
        self.assertEqual(len(self.studio.undo_stack), 0)

    def test_the_middle_is_taken_out(self):
        reply = self.sent("真ん中の2秒を切り取って", (Clip("a.mp4", 6000, 6000, True, fade=True),))
        self.assertEqual([(c.start, c.end, c.fade_side) for c in self.studio.movie.clips], [(0, 2000, "in"), (4000, 6000, "out")], reply)

    def test_the_middle_of_a_joined_movie_is_its_own_middle(self):
        self.studio.scene_seconds = (6, 4, 2)
        self.addCleanup(setattr, self.studio, "scene_seconds", ())
        self.sent("真ん中の2秒だけ使って", (Clip("a.mp4", 12000, 12000, True),))
        self.assertEqual([(c.start, c.end) for c in self.studio.movie.clips], [(5000, 7000)])

    def test_a_piece_too_short_to_open_again_is_not_made(self):
        self.refused((Clip("a.mp4", 10000, 10000, True, speed=.5),), ((("真ん中の0.07秒だけ使って",), "短すぎます"),))

    def test_a_scene_that_was_already_short_is_left_as_it_is(self):
        self.sent("8.4秒に収めて", (Clip("a.mp4", 10000, 10000, True), Clip("b.mp4", 400, 400, True)))
        self.assertEqual(self.lengths(), [8, .4])

    def test_the_end_still_fades_when_the_second_half_is_gone(self):
        self.sent("後半を明るくして", (Clip("a.mp4", 6000, 6000, True, fade=True),))
        halves = self.studio.movie.clips
        self.sent("2.9秒に収めて", halves)
        self.assertEqual([(c.fade, c.fade_side) for c in self.studio.movie.clips], [(True, "")])

    def test_a_length_that_cannot_be_made_is_told(self):
        self.refused(THREE, ((("1秒に収めて",), "2.0 秒以上"), (("30秒に収めて", "1分以内にして"), "もう"), (("3秒に伸ばして",), "収めて"),
                             (("100回繰り返して", "1回繰り返して"), "2 回から"), (("5番をもっと短くして",), "3 番まで"), (("真ん中の9秒だけ使って",), "4.00 秒")))
        self.refused(THREE[:1], ((("最初の場面に戻って終わるようにして",), "2回繰り返して"),))
        self.sent("2秒に収めて", THREE)
        self.assertEqual(self.lengths(), [1, .5, .5])  # 断りで伝えた長さは、そのまま通る

    def test_the_time_lost_by_a_crossfade_is_counted(self):
        for text, wanted in (("5秒に収めて", 5), ("12秒に伸ばして", 12)):
            with self.subTest(text):
                self.sent(text, (THREE[0], *(replace(c, join="クロスフェード", overlap_ms=600) for c in THREE[1:])))
                self.assertAlmostEqual(edit_length.seconds_of(self.studio.movie), wanted, delta=.03)
                self.assertGreater(sum(c.duration for c in self.studio.movie.clips), wanted + .5)

    def test_one_clip_and_its_middle(self):
        self.sent("2番をもっと短くして", THREE)
        self.assertEqual(self.lengths(), [4, 1.5, 2])
        self.sent("真ん中の2秒だけ使って", THREE)
        self.assertEqual((self.studio.movie.clips[0].start, self.studio.movie.clips[0].end), (1000, 3000))
        self.sent("3番の真ん中の1秒を残して", THREE)
        self.assertEqual((self.studio.movie.clips[2].start, self.studio.movie.clips[2].end), (5000, 7000))

    def test_it_is_played_again(self):
        for text, wanted in (("2回繰り返して", "abcabc"), ("全体を三回ループして", "abcabcabc"), ("2番を3回繰り返して", "abbbc"),
                             ("最初の場面に戻って終わるようにして", "abca"), ("最初の場面を最後にもう一度入れて", "abca")):
            with self.subTest(text):
                self.sent(text, THREE)
                self.assertEqual(self.names(), wanted)

    def test_scenes_of_one_made_movie_are_kept(self):
        self.reset()
        self.studio.commit(Movie((Clip("a.mp4", 12000, 12000, True, fade=True),)), 0)
        self.studio.scene_seconds = (6, 4, 2)
        self.addCleanup(setattr, self.studio, "scene_seconds", ())
        from moviemaker.chat import studio_command
        studio_command(self.studio, "6秒に収めて")
        clips = self.studio.movie.clips
        self.assertEqual([(c.start, c.end) for c in clips], [(0, 3000), (6000, 8000), (10000, 11000)])
        self.assertEqual([(c.fade, c.fade_side) for c in clips], [(True, "in"), (False, ""), (True, "out")])  # 切れ目では暗くしない

    def test_a_pair_of_halves_has_no_hole(self):
        whole = Clip("a.mp4", 6000, 6000, True)
        pair = Halves.mark(*whole.split(3000), False)
        self.sent("4秒に収めて", (*pair, THREE[1]))
        self.assertEqual([(c.start, c.end) for c in self.studio.movie.clips], [(0, 3000), (0, 1000)])
        self.sent("6秒に収めて", (*pair, THREE[1]))
        self.assertEqual([(c.start, c.end) for c in self.studio.movie.clips], [(0, 3000), (3000, 4500), (0, 1500)])

    def test_a_black_screen_with_words_stays_readable(self):
        self.sent("5秒に収めて", (Clip(BLACK_NAME, 600000, 3000, caption="夏"), THREE[0]))
        self.assertEqual(self.lengths(), [3, 2])

    def test_a_scene_or_another_wish_is_not_read(self):
        for text in ("猫が2回繰り返して跳ぶ", "髪を短くして", "字幕を短くして", "少女が髪をもっと短くして笑う", "短くして", "手を3回たたいて", "腕を伸ばして",
                     "最初の場面を消して", "カップ麺を3分にして食べる", "10秒の動画にして", "最初の場面をもう少し明るく", "BGMを短くして", "", "2回繰り返して" * 5000):
            with self.subTest(text[:20]):
                before = time.process_time()
                self.assertIsNone(edit_length.read(text))
                self.assertLess(time.process_time() - before, .2)

    def test_a_vague_wish_for_a_longer_movie_is_told_how(self):
        for text in ("全体を長くして", "もっと伸ばして"):
            self.assertIn("10秒に伸ばして", edit_advice.advice(text))


if __name__ == "__main__":
    unittest.main()
