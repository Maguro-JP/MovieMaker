"""字幕の黒い縁取りと、映画のような上下の黒い帯。"""
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from moviemaker import movie_looks
from moviemaker.chat import studio_command
from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import LETTERS, Clip, Movie, bar_height, caption_image, probe, render
from moviemaker.pipeline import ffmpeg_run
from test_edit_orders import OrderCase

app = QApplication.instance() or QApplication([])


def rows(image):
    """字のある行の、始めと終わり。"""
    found = [y for y in range(image.height()) if any(image.pixelColor(x, y).alpha() for x in range(0, image.width(), 2))]
    return found[0], found[-1]


class PictureTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def movie(self, size="640x360"):
        path = self.root / "gray.mp4"
        ffmpeg_run(["-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=0xa0a0a0:s={size}:r=10:d=1", "-pix_fmt", "yuv420p", str(path)], check=True)
        return Movie((probe(str(path)),), fps=10)

    def frame(self, movie):
        out, png = self.root / "out.mp4", self.root / "out.png"
        out.unlink(missing_ok=True)
        render(movie, str(out), preview=True)
        ffmpeg_run(["-v", "error", "-y", "-i", str(out), "-frames:v", "1", str(png)], check=True)
        return QImage(str(png))

    def test_an_outline_has_no_plate_and_a_dark_edge(self):
        clip = Clip("a.mp4", 1000, 1000, caption="春")
        plate, edge = caption_image(clip, 1280, 720), caption_image(replace(clip, letters=LETTERS[1]), 1280, 720)
        def clear(image):
            top, bottom = rows(image)
            return sum(image.pixelColor(x, y).alpha() > 0 for x in range(600, 680) for y in range(top, bottom + 1))
        self.assertLess(clear(edge), clear(plate) * .8)
        colors = {edge.pixelColor(x, y).name() for x in range(600, 680) for y in range(edge.height()) if edge.pixelColor(x, y).alpha() == 255}
        self.assertLessEqual({"#000000", "#ffffff"}, colors)

    def test_bars_cover_the_top_and_bottom_and_the_caption_stays_inside(self):
        movie = self.movie()
        bar = bar_height(640, 360)
        self.assertAlmostEqual(640 / (360 - bar * 2), 2.39, delta=.03)
        image = self.frame(replace(movie, bars=True))
        self.assertEqual((image.width(), image.height()), (640, 360))
        for y, dark in ((2, True), (bar - 3, True), (bar + 3, False), (180, False), (360 - bar - 4, False), (360 - bar + 3, True), (357, True)):
            self.assertEqual(image.pixelColor(320, y).lightness() < 20, dark, y)
        for position in ("上", "下"):
            top, bottom = rows(caption_image(Clip("a.mp4", 1000, 1000, caption="春\n夏", position=position), 640, 360, bar))
            self.assertGreater(top, bar)
            self.assertLess(bottom, 360 - bar)

    def test_bars_suit_every_shape(self):
        for w, h in ((1280, 720), (720, 1280), (720, 720), (2560, 1080), (3000, 1000)):
            bar = bar_height(w, h)
            self.assertTrue(0 < bar <= h * .15 and bar % 2 == 0, (w, h, bar))

    def test_a_saved_edit_keeps_the_looks_and_plain_edits_open_in_older_versions(self):
        movie, path = self.movie(), self.root / "edit.json"
        looks = replace(movie, bars=True, clips=(replace(movie.clips[0], letters=LETTERS[1]),))
        for each in (looks, movie):
            each.save(path)
            self.assertEqual(Movie.load(path), each)
        data = json.loads(path.read_text(encoding="utf8"))
        self.assertNotIn("bars", data)
        self.assertNotIn("letters", data["clips"][0])


class ReadingTests(unittest.TestCase):
    def test_asked_looks(self):
        edge, plate = LETTERS[1], LETTERS[0]
        for text, wanted in {
                "字幕を縁取りして": ("letters", edge, 0), "2番の字幕を縁取りにしてください": ("letters", edge, 2), "字幕の縁を黒くして": ("letters", edge, 0),
                "字幕の背景を消して": ("letters", edge, 0), "テロップに黒いふちを付けて": ("letters", edge, 0), "字幕に黒い背景を付けて": ("letters", plate, 0),
                "字幕の背景を半透明の黒にして": ("letters", plate, 0), "字幕の縁取りをやめて": ("letters", plate, 0),
                "上下に黒い帯を付けて": ("bars", True, 0), "シネスコにして": ("bars", True, 0), "映画みたいな横長にして": ("bars", True, 0),
                "映画っぽく黒い帯を付けて": ("bars", True, 0), "上下の帯を外して": ("bars", False, 0), "シネスコをやめて": ("bars", False, 0)}.items():
            with self.subTest(text):
                look = movie_looks.read(text)
                self.assertEqual((look.kind, look.value, look.number, look.tint), (*wanted, ""))
                self.assertEqual(edit_reading(text), "exact")

    def test_other_sentences_are_left_alone(self):
        for text in ("横長にして", "字幕を黄色にして", "字幕を消して", "2番の字幕を消して", "黒い帯を締めた柔道家が立つ", "映画みたいにして",
                     "字幕の縁取りを太くして", "少女が帯を外して笑う", "背景を黒くして", "黒い帯の空手家が上下に動く"):
            with self.subTest(text):
                self.assertIsNone(movie_looks.read(text))

    def test_long_paste_is_quick(self):
        for text in ("字幕の" * 50000, "上下に黒い帯を" * 20000, "字" + "の" * 58):
            start = time.process_time()
            self.assertIsNone(movie_looks.read(text))
            self.assertLess(time.process_time() - start, .2)


class ScreenTests(OrderCase):
    PAIR = (Clip("a.mp4", 4000, 4000, True, caption="春"), Clip("b.mp4", 4000, 4000, True, caption="夏"))

    def test_chat_changes_all_or_one_and_undoes(self):
        self.sent("字幕を縁取りして", self.PAIR)
        self.assertEqual([c.letters for c in self.studio.movie.clips], [LETTERS[1]] * 2)
        self.assertEqual(self.studio.fields["letters"].currentText(), LETTERS[1])
        studio_command(self.studio, "元に戻して")
        self.assertEqual(self.studio.movie.clips, self.PAIR)
        self.sent("2番の字幕を縁取りして", self.PAIR)
        self.assertEqual([c.letters for c in self.studio.movie.clips], list(LETTERS))

    def test_refusals_change_nothing_and_say_what_to_send(self):
        for text, said in (("字幕を白で縁取りして", "黒だけ"), ("9番の字幕を縁取りして", "9番の場面はありません"), ("字幕を読みやすくして", "黒い背景")):
            with self.subTest(text):
                self.assertIn(said, self.sent(text, self.PAIR))
                self.assertEqual(self.studio.movie.clips, self.PAIR)
        self.assertIn("字幕がありません", self.sent("字幕を縁取りして", (Clip("a.mp4", 4000, 4000, True),)))

    def test_number_zero_does_not_mean_all(self):
        captioned = tuple(replace(clip, caption="春") for clip in self.PAIR)
        self.assertIn("0番の場面はありません", self.sent("0番の字幕を縁取りして", captioned))
        self.assertEqual(self.studio.movie, self.before)

    def test_bars_from_chat_and_from_the_box(self):
        self.sent("上下に黒い帯を付けて", self.PAIR)
        self.assertTrue(self.studio.movie.bars and self.studio.bars_box.isChecked())
        studio_command(self.studio, "黒い帯を消して")
        self.assertFalse(self.studio.movie.bars or self.studio.movie.fill)
        studio_command(self.studio, "黒い帯を消して")  # 付けた帯が無いときは、余白を無くす頼み
        self.assertTrue(self.studio.movie.fill)
        self.studio.bars_box.setChecked(True)
        self.assertTrue(self.studio.movie.bars)


if __name__ == "__main__":
    unittest.main()
