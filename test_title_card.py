"""編集のチャットから、黒い画面だけの場面（題名、終わりの文字、間）を足す試験。"""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtGui import QImage

from moviemaker import scene_words, title_card
from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import BLACK_NAME, Clip, Movie, render
from moviemaker.pipeline import ffmpeg_run
from test_edit_orders import OrderCase as _OrderCase

TWO = (Clip("a.mp4", 4000, 4000), Clip("b.mp4", 6000, 6000))


def places(movie):
    return [(c.caption or "黒") + f" {c.duration:g}" if Path(c.path).name == BLACK_NAME else Path(c.path).stem for c in movie.clips]


class TitleCardTests(_OrderCase):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        root = patch("moviemaker.gpu_setup.data_root", return_value=self.folder / "data")
        root.start()
        self.addCleanup(root.stop)

    def test_a_black_picture_with_words_is_put_where_it_was_asked(self):
        for text, wanted in {
            "最初にタイトル「夏の思い出」を入れて": ["夏の思い出 3", "a", "b"],
            "タイトル画面「夏の思い出」を付けてください": ["夏の思い出 3", "a", "b"],
            "「夏の思い出」というタイトルを最初に5秒入れて": ["夏の思い出 5", "a", "b"],
            "オープニングに「旅」を出して": ["旅 3", "a", "b"],
            "最後に「おわり」と出して": ["a", "b", "おわり 3"],
            "最後に黒い画面で「完」": ["a", "b", "完 3"],
            "エンディングに「Fin」": ["a", "b", "Fin 3"],
            "エンドロールつけて": ["a", "b", "おわり 3"],
            "エンドロールに「監督 山田」を流して": ["a", "b", "監督 山田 3"],
            "最後に真っ黒な画面を2秒入れて": ["a", "b", "黒 2"],
            "最初に黒い画面を入れて": ["黒 1", "a", "b"],
            "最初と最後に黒い画面を入れて": ["黒 1", "a", "b", "黒 1"],
            "1番と2番の間に黒い画面を1.5秒入れて": ["a", "黒 1.5", "b"],
            "場面の間に黒い画面を入れて": ["a", "黒 1", "b"],
            "2番の前に「その後」と書いた黒い画面を入れて": ["a", "その後 3", "b"],
            "最初にタイトル「旅」を入れて、最後に「おわり」と出して": ["旅 3", "a", "b", "おわり 3"],
        }.items():
            with self.subTest(text):
                reply = self.sent(text, TWO)
                self.assertEqual(places(self.studio.movie), wanted, reply)
                self.assertEqual(edit_reading(text), "exact")
                self.assertEqual(len(self.studio.undo_stack), 1)
                self.assertEqual(Path(self.studio.current().path).stem, "a")

    def test_the_answer_names_ways_that_work(self):
        reply = self.sent("最後に「おわり」と出して", TWO)
        self.assertIn("3番の字幕を「…」に変えて", reply)
        from moviemaker.chat import studio_command
        studio_command(self.studio, "3番の字幕を「完」に変えて")
        self.assertEqual(places(self.studio.movie), ["a", "b", "完 3"])
        studio_command(self.studio, "3番を消して")
        self.assertEqual(places(self.studio.movie), ["a", "b"])

    def test_a_card_is_added_with_other_changes_in_one_step(self):
        reply = self.sent("明るくして、最後に「おわり」と出して", TWO)
        self.assertEqual(places(self.studio.movie), ["a", "b", "おわり 3"], reply)
        self.assertEqual(self.studio.movie.clips[0].brightness, 5)
        self.assertEqual(len(self.studio.undo_stack), 1)
        self.studio.history(self.studio.undo_stack, self.studio.redo_stack)
        self.assertEqual(self.studio.movie, self.before)
        reply = self.sent("画面を45度回転して、最後に「おわり」と出して", TWO)
        self.assertEqual(places(self.studio.movie), ["a", "b", "おわり 3"])
        self.assertIn("「画面を45度回転して」は掛けていません", reply)
        self.assertEqual(edit_reading("明るくして、最後に「おわり」と出して"), "exact")
        self.assertEqual(edit_reading("猫が海辺を歩いて、最後に「おわり」と出して"), "")

    def test_the_added_card_is_changed_by_its_name(self):
        from moviemaker.chat import studio_command
        self.sent("最初にタイトル「夏」を入れて、最後に「おわり」と出して", TWO)
        for text, wanted in (("タイトルを「旅」に変えて", ["旅 3", "a", "b", "おわり 3"]), ("おわりの画面を5秒にして", ["旅 3", "a", "b", "おわり 5"]),
                             ("さっきのタイトル消して", ["a", "b", "おわり 5"]), ("エンドロールを消して", ["a", "b"])):
            reply = studio_command(self.studio, text)
            self.assertEqual(places(self.studio.movie), wanted, reply)
            self.assertEqual(Path(self.studio.current().path).stem, "a")
        self.sent("最初にタイトル「夏」を入れて", TWO)
        studio_command(self.studio, "タイトルの文字を大きくして")
        self.assertEqual(self.studio.movie.clips[0].font, 90)
        # 黒い画面が無いときは、いままでどおり字幕の頼みとして読む
        self.sent("タイトルを「旅」に変えて", TWO)
        self.assertEqual(self.studio.movie.clips[0].caption, "旅")

    def test_each_scene_gets_its_own_words(self):
        """最後の 1 件だけが付き、残りが黙って落ちていた。"""
        for text in ("1番に「春」、2番に「夏」と字幕を付けて", "1番目の場面に字幕「春」、2番目に「夏」", "最初の場面に字幕「春」、最後の場面に「夏」を入れて",
                     "最初に「春」、次に「夏」という字幕を出して", "字幕を順番に「春」「夏」と付けて", "場面ごとに字幕「春」「夏」を入れて", "1番の字幕を「春」、2番の字幕を「夏」にして"):
            with self.subTest(text):
                reply = self.sent(text, TWO)
                self.assertEqual([c.caption for c in self.studio.movie.clips], ["春", "夏"], reply)
                self.assertEqual(edit_reading(text), "exact")
                self.assertEqual(len(self.studio.undo_stack), 1)
        self.assertIn("3 番目はありません", self.sent("字幕を順番に「春」「夏」「秋」と付けて", TWO))
        self.assertEqual(self.studio.movie, self.before)
        for text in ("1番に「春」、2番に「夏」", "字幕「春」と「夏」", "「春」という字幕を付けて", "1番に「春」と字幕を付けて、2番を消して"):
            with self.subTest(text):
                self.assertEqual(scene_words.read(text), ())

    def test_missing_words_and_wrong_places_are_told(self):
        for text, part in {"タイトル画面を付けて": "「」に入れて", "オープニングを付けて": "「」に入れて",
                           "5番の後に黒い画面を入れて": "クリップは 2 つ", "最後に黒い画面を100秒入れて": "60 秒"}.items():
            with self.subTest(text):
                self.assertIn(part, self.sent(text, TWO))
                self.assertEqual(places(self.studio.movie), ["a", "b"])
        self.assertIn("間がありません", self.sent("場面の間に黒い画面を入れて", TWO[:1]))

    def test_other_sentences_are_left_alone(self):
        for text in ("黒い画面から猫が現れる", "最後に黒い画面になる", "タイトルを入れて", "オープニングを作って", "最後に字幕「おわり」", "字幕「おわり」",
                     "最後に「ありがとう」と言う", "黒い画面を入れないで", "エンディングの曲", "最初に「夏」", "最後に猫が「おわり」と出して"):
            with self.subTest(text):
                self.assertEqual(title_card.read(text), ())

    def test_a_saved_edit_opens_after_the_picture_is_gone(self):
        movie, _, _ = title_card.add(Movie(), 0, title_card.read("最後に「おわり」と出して"))
        movie.save(self.folder / "edit.json")
        Path(movie.clips[0].path).unlink()
        opened = Movie.load(self.folder / "edit.json")
        self.assertFalse(QImage(opened.clips[0].path).isNull())
        self.assertEqual(opened.clips[0].caption, "おわり")

    def test_the_picture_is_kept_elsewhere_when_the_usual_place_cannot_be_written(self):
        (self.folder / "data").write_text("")
        with patch("tempfile.gettempdir", return_value=str(self.folder)):
            self.assertFalse(QImage(title_card.black_picture()).isNull())

    def test_the_written_video_is_black_with_the_words(self):
        source = self.folder / "a.mp4"
        ffmpeg_run(["-y", "-f", "lavfi", "-i", "color=white:s=320x180:d=1:r=10", "-pix_fmt", "yuv420p", str(source)],
                   capture_output=True, check=True)
        movie, _, _ = title_card.add(Movie((Clip(str(source), 1000, 1000),)), 0, title_card.read("最後に「おわり」と出して"))
        out = self.folder / "out.mp4"
        render(movie, out, preview=True)

        def lights(second):
            raw = ffmpeg_run(["-ss", str(second), "-i", str(out), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                             capture_output=True, check=True).stdout
            return sum(raw) / len(raw), max(raw)
        self.assertGreater(lights(.5)[0], 240)
        average, brightest = lights(2.5)
        self.assertLess(average, 40)
        self.assertGreater(brightest, 200)


del _OrderCase

if __name__ == "__main__":
    unittest.main()
