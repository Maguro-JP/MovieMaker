"""まとめて指したクリップ（2番から4番まで、2番以外、最後の2つ、1つおき）と、拡大、余白なしの試験。"""
from array import array
from pathlib import Path
import tempfile
import unittest

from PySide6.QtGui import QColor, QImage, QPainter

from moviemaker import edit_targets
from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import Clip, Movie, render
from moviemaker.pipeline import ffmpeg_run
from test_edit_orders import OrderCase as _OrderCase

FOUR = tuple(Clip(f"{name}.mp4", 2000, 2000, True) for name in "abcd")


class TargetTests(_OrderCase):
    def test_groups_are_read_as_numbers(self):
        for said, wanted in (("2番から4番まで", "2番と3番と4番"), ("2番〜3番", "2番と3番"), ("2番以外", "1番と3番と4番"), ("1番と3番以外", "2番と4番"),
                             ("3番以降", "3番と4番"), ("3番より前", "1番と2番"), ("最後の2つ", "3番と4番"), ("最初の3場面", "1番と2番と3番"),
                             ("奇数番", "1番と3番"), ("偶数番目の場面", "2番と4番")):
            with self.subTest(said):
                self.assertEqual(edit_targets.expand(said + "を消して", 4), wanted + "を消して")
        for text in ("最後の2秒を消して", "字幕「最後の2つ」を入れて", "全部明るくして、3番以外", "2番を消して"):
            with self.subTest(text):
                self.assertEqual(edit_targets.expand(text, 4), text)

    def test_only_the_named_clips_change(self):
        for text, wanted in (("場面を1つおきに白黒にして", (1, 3)), ("2番以降を白黒にして", (2, 3, 4)), ("2番から3番を白黒にして", (2, 3)),
                             ("2番はそのままで全部白黒にして", (1, 3, 4)), ("最後の2つを白黒にして", (3, 4))):
            with self.subTest(text):
                reply = self.sent(text, FOUR)
                self.assertEqual(tuple(n for n, c in enumerate(self.studio.movie.clips, 1) if c.effect == "モノクロ"), wanted, reply)
        for text, wanted in (("2番から4番まで消して", "a"), ("2番以外を消して", "b"), ("最後の2つを消して", "ab"), ("最初の3つを残して", "abc")):
            with self.subTest(text):
                self.sent(text, FOUR)
                self.assertEqual("".join(Path(c.path).stem for c in self.studio.movie.clips), wanted)

    def test_a_group_that_does_not_exist_changes_nothing(self):
        self.refused(FOUR, ((("2番から9番まで消して",), "4 番まで"), (("4番より後を消して",), "当たるクリップがありません"), (("次の場面を白黒にして",), "番号で")))

    def test_a_long_paste_is_left_alone(self):
        text = "2番以外を消して" * 1000
        self.assertIs(edit_targets.expand(text, 4), text)


class FrameTests(_OrderCase):
    def test_the_words_make_the_picture_larger(self):
        for text, zoom in (("ズームして", 130), ("もう少しズームして", 130), ("1.5倍に拡大して", 150), ("真ん中を拡大して", 130), ("120%に拡大して", 120)):
            with self.subTest(text):
                self.sent(text, FOUR)
                self.assertEqual([c.zoom for c in self.studio.movie.clips], [zoom, 100, 100, 100])
                self.assertEqual(edit_reading(text), "exact")
        large = (Clip("a.mp4", 4000, 4000, True, zoom=150),)
        for text, zoom in (("拡大をやめて", 100), ("ズームアウトして", 120)):
            with self.subTest(text):
                self.sent(text, large)
                self.assertEqual(self.studio.movie.clips[0].zoom, zoom)
        for text in ("顔をアップにして", "右側を拡大して"):
            self.assertIn("真ん中だけ", self.sent(text, FOUR))
            self.assertIs(self.studio.movie, self.before)
        self.refused(FOUR, ((("5倍に拡大して",), "100〜300%"),))

    def test_a_slow_zoom_is_put_on_and_taken_off(self):
        for text, glides in (("ゆっくりズームインして", ("ゆっくり近づく", "なし", "なし", "なし")), ("2番をだんだん縮小して", ("なし", "ゆっくり離れる", "なし", "なし")),
                             ("全部をゆっくりズームインして", ("ゆっくり近づく",) * 4)):
            with self.subTest(text):
                reply = self.sent(text, FOUR)
                self.assertEqual(tuple(c.glide for c in self.studio.movie.clips), glides, reply)
                self.assertEqual({c.zoom for c in self.studio.movie.clips}, {100})
        for text in ("カメラの動きをやめて", "ゆっくりズームインするのをやめて"):
            with self.subTest(text):
                self.sent(text, (Clip("a.mp4", 4000, 4000, True, glide="ゆっくり近づく"),))
                self.assertEqual(self.studio.movie.clips[0].glide, "なし")
        self.assertEqual(edit_reading("カメラがゆっくりズームインして、少女が笑う"), "")

    def test_grouped_words_reach_only_the_named_clips(self):
        five = tuple(Clip(f"{name}.mp4", 4000, 4000, True) for name in "abcde")
        for text, rows in (("2番以降を全部モノクロにして", "bcde"), ("2番から4番は全部モノクロにして", "bcd"), ("最後の2つを全部モノクロにして", "de"),
                           ("2番以降は全体的にモノクロにして", "bcde"), ("2番から4番をモノクロにして、3番はそのままで", "bd"),
                           ("2番から4番をモノクロにして、3番はモノクロにしないで", "bd"), ("後ろから2番目をモノクロにして", "d"), ("最後の一つをモノクロにして", "e"),
                           ("2つおきにモノクロにして", "ad"), ("2番目から最後までモノクロにして", "bcde"), ("2番を明るくして、それ以外はモノクロにして", "acde")):
            with self.subTest(text):
                reply = self.sent(text, five)
                self.assertEqual("".join(Path(c.path).stem for c in self.studio.movie.clips if c.effect == "モノクロ"), rows, reply)
        for text in ("3番の後ろに1番を移動して", "1番を3番の後ろに移動して"):
            with self.subTest(text):
                self.sent(text, five)
                self.assertEqual("".join(Path(c.path).stem for c in self.studio.movie.clips), "bcade")

    def test_a_number_after_the_order_changed_is_refused(self):
        self.refused(FOUR, ((("2番の真ん中の1秒を消して3番を明るくして", "2番を2回繰り返して、4番を消して", "真ん中の1秒を消して最後の1つを明るくして"), "番号が変わります"),
                            (("書き出して全体を6秒に収めて",), "ほかの直しのあと")))

    def test_a_length_between_other_requests_is_kept(self):
        for text, seconds in (("明るくして、全体を6秒に収めて、モノクロにして", 6), ("音を消して、もう少し短くして、縦長にして", 7.2), ("字幕を「旅」にして2番だけもっと短くして", 7.5)):
            with self.subTest(text):
                reply = self.sent(text, FOUR)
                self.assertAlmostEqual(sum(c.duration for c in self.studio.movie.clips), seconds, delta=.1, msg=reply)
        self.sent("ゆっくりズームしながら明るくして", FOUR)
        clip = self.studio.movie.clips[0]
        self.assertEqual((clip.glide, clip.brightness > 0), ("ゆっくり近づく", True))

    def test_the_hiss_setting_is_taken_off_by_words(self):
        for text in ("音のノイズ軽減をやめて", "雑音の軽減をやめて"):
            with self.subTest(text):
                self.sent(text, (Clip("a.mp4", 4000, 4000, True, hush=True),))
                self.assertFalse(self.studio.movie.clips[0].hush)
        for text in ("音のノイズを軽減して", "音声ノイズを軽減して"):
            with self.subTest(text):
                self.sent(text, FOUR)
                self.assertEqual((self.studio.movie.clips[0].hush, self.studio.movie.clips[0].denoise), (True, False))

    def test_a_hiss_is_not_taken_for_the_whole_sound(self):
        for text in ("ザーという音を消して", "雑音を消して", "音のノイズを減らして", "サーっていう音を小さくして"):
            with self.subTest(text):
                self.sent(text, FOUR)
                clip = self.studio.movie.clips[0]
                self.assertEqual((clip.hush, clip.volume, clip.denoise), (True, 100, False))
        self.sent("ノイズを消して", FOUR)
        self.assertEqual((self.studio.movie.clips[0].hush, self.studio.movie.clips[0].denoise), (False, True))
        self.refused((Clip("a.mp4", 4000, 4000),), ((("雑音を消して",), "音が入っていません"),))

    def test_seconds_beyond_the_chosen_clip_are_counted_from_the_start(self):
        reply = self.sent("3秒から5秒を白黒にして", FOUR)
        clips = self.studio.movie.clips
        self.assertEqual([(Path(c.path).stem, c.start, c.end) for c in clips if c.effect == "モノクロ"], [("b", 1000, 2000), ("c", 0, 1000)])
        self.assertIn("動画の頭から数えて", reply)
        self.sent("3秒から5秒を消して", FOUR)
        self.assertEqual(sum(c.duration for c in self.studio.movie.clips), 6)
        self.sent("1秒から2秒を白黒にして", FOUR)  # 選んでいるクリップに収まる秒は、その中で数える
        self.assertEqual([(Path(c.path).stem, c.start, c.end) for c in self.studio.movie.clips if c.effect == "モノクロ"], [("a", 1000, 2000)])
        self.refused(FOUR, ((("3秒から20秒を白黒にして",), "8.00 秒"),))

    def test_the_margins_are_taken_away_and_put_back(self):
        for text in ("画面いっぱいにして", "余白を無くして", "黒い帯を消して", "余白なしにして"):
            with self.subTest(text):
                self.sent(text, FOUR)
                self.assertTrue(self.studio.movie.fill)
                self.assertTrue(self.studio.fill_box.isChecked())
        self.sent("余白を付けて", FOUR, fill=True)
        self.assertFalse(self.studio.movie.fill)
        reply = self.sent("縦長にして画面いっぱいにして", FOUR)
        self.assertEqual((self.studio.movie.fill, self.studio.movie.size), (True, "縦  720 × 1280"))
        self.assertNotIn("余白を付けて収めます", reply)

    def test_scenes_are_not_read_as_edits(self):
        for text in ("海が画面いっぱいに広がる", "カメラがズームインして、少女がアップになる", "黒い枠の窓から猫が見ている", "最後の2人が手を振る", "奇数番の車が走る"):
            with self.subTest(text):
                self.assertEqual(edit_reading(text), "")

    def test_the_written_movie_is_filled_and_enlarged(self):
        with tempfile.TemporaryDirectory() as folder:
            picture = QImage(320, 180, QImage.Format.Format_RGB32)  # 灰色の絵の真ん中に、白い四角
            picture.fill(QColor(128, 128, 128))
            painter = QPainter(picture)
            painter.fillRect(140, 70, 40, 40, QColor(255, 255, 255))
            painter.end()
            source = Path(folder) / "a.png"
            self.assertTrue(picture.save(str(source)))

            def shown(name, zoom, fill):
                out = Path(folder) / f"{name}.mp4"
                render(Movie((Clip(str(source), 500, 500, zoom=zoom),), size="正方形  1080 × 1080", fill=fill), out, preview=True)
                raw = ffmpeg_run(["-v", "error", "-i", str(out), "-frames:v", "1", "-vf", "scale=90:90:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                                 capture_output=True, check=True).stdout
                return raw[5 * 90 + 45], sum(value > 200 for value in raw)

            edge, white = shown("plain", 100, False)
            self.assertLess(edge, 40)
            self.assertGreater(shown("fill", 100, True)[0], 100)
            self.assertAlmostEqual(shown("zoom", 200, False)[1] / white, 4, delta=.8)

    def test_the_slow_zoom_goes_on_over_a_cut(self):
        with tempfile.TemporaryDirectory() as folder:
            picture = QImage(320, 180, QImage.Format.Format_RGB32)
            picture.fill(QColor(60, 60, 60))
            painter = QPainter(picture)
            painter.fillRect(110, 40, 100, 100, QColor(255, 255, 255))
            painter.end()
            source = Path(folder) / "a.png"
            self.assertTrue(picture.save(str(source)))
            whole = Clip(str(source), 1000, 1000, glide="ゆっくり近づく")

            def white(name, *clips):
                out = Path(folder) / f"{name}.mp4"
                render(Movie(clips), out, preview=True)
                raw = ffmpeg_run(["-v", "error", "-i", str(out), "-vf", "scale=320:180:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                                 capture_output=True, check=True).stdout
                size = 320 * 180
                return [sum(value > 160 for value in raw[at:at + size]) for at in range(0, len(raw), size)]

            one, two = white("one", whole), white("two", *whole.split(500))
            self.assertEqual((len(one), len(two)), (30, 30))
            self.assertAlmostEqual(one[-1] / one[0], 1.44, delta=.06)
            self.assertTrue(all(b >= a - 60 for a, b in zip(two, two[1:])), two)  # 切れ目で、動きが初めに戻らない
            self.assertLess(max(abs(a - b) for a, b in zip(one, two)), 200)
            back = white("back", Clip(str(source), 1000, 1000, glide="ゆっくり離れる"))
            self.assertAlmostEqual(back[0] / back[-1], 1.44, delta=.06)

    def test_the_hiss_gets_quieter_and_the_voice_stays(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "a.mp4"  # 前の 2 秒は「サー」だけ、後ろの 2 秒は高さの決まった音も鳴る
            ffmpeg_run(["-y", "-f", "lavfi", "-i", "color=gray:s=64x64:d=4:r=10", "-f", "lavfi", "-i", "sine=440:d=4", "-f", "lavfi", "-i", "anoisesrc=d=4:a=0.03:seed=1",
                        "-filter_complex", "[1]volume=enable='lt(t,2)':volume=0[s];[s][2]amix=2:normalize=0[a]", "-map", "0:v", "-map", "[a]",
                        "-pix_fmt", "yuv420p", str(source)], capture_output=True, check=True)

            def loud(hush):
                out = Path(folder) / f"{hush}.mp4"
                render(Movie((Clip(str(source), 4000, 4000, True, hush=hush),)), out, preview=True)
                raw = array("h", ffmpeg_run(["-v", "error", "-i", str(out), "-f", "s16le", "-ac", "1", "-ar", "8000", "-"], capture_output=True, check=True).stdout)
                return [(sum(v * v for v in part) / len(part)) ** .5 for part in (raw[6000:14000], raw[20000:28000])]

            (hiss, voice), (less, kept) = loud(False), loud(True)
            self.assertLess(less, hiss / 2)
            self.assertGreater(kept, voice * .8)


if __name__ == "__main__":
    unittest.main()
