"""まとめて指したクリップ（2番から4番まで、2番以外、最後の2つ、1つおき）と、拡大、余白なしの試験。"""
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
        self.refused(FOUR, ((("5倍に拡大して",), "100〜300%"), (("ゆっくりズームインして",), "少しずつ")))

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


if __name__ == "__main__":
    unittest.main()
