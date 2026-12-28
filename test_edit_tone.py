"""編集のチャットから、色の雰囲気（暖かい、夜、古い映画）と、映像の向きを変える試験。"""
from pathlib import Path
import tempfile
import unittest

from PySide6.QtGui import QColor, QImage, QPainter

from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import EFFECTS, TURNS, Clip, Movie, render, turned
from moviemaker.pipeline import ffmpeg_run
from test_edit_orders import OrderCase as _OrderCase

TWO = (Clip("a.mp4", 4000, 4000), Clip("b.mp4", 6000, 6000))
ASKED = {
    "暖かい色": ("暖かい色にして", "色味を暖かくして", "もう少し赤みを足して", "オレンジっぽくして"),
    "冷たい色": ("冷たい色にして", "寒そうな色にして", "青っぽくして"),
    "夕方の色": ("夕方っぽくして", "夕焼けっぽい色にして", "夕方の雰囲気にして"),
    "夜の色": ("夜っぽくして", "夜の感じにして", "真夜中みたいにして"),
    "古い映画": ("古い映画みたいにして", "昔の映画っぽくして"),
    "上下反転": ("上下反転して", "上下をひっくり返して"),
    "右回転": ("90度回して", "右に90度回転して", "時計回りに回して"),
    "左回転": ("左に90度回転して", "反時計回りに90度回して"),
    "半回転": ("180度回転して", "上下逆になってるから直して", "さかさまになってるから直して"),
}


class ToneTests(_OrderCase):
    def effects(self):
        return [c.effect for c in self.studio.movie.clips]

    def looks(self):
        """色のエフェクトが無ければ、映像の向き。どちらも無ければ「なし」。"""
        return [c.effect if c.effect != "なし" else c.turn if c.turn != "そのまま" else "なし" for c in self.studio.movie.clips]

    def test_the_words_choose_the_effect(self):
        for name, texts in ASKED.items():
            for text in texts:
                with self.subTest(text):
                    reply = self.sent(text, TWO)
                    self.assertEqual(self.looks(), [name, "なし"], reply)
                    self.assertEqual(edit_reading(text), "exact")
                    self.assertEqual(len(self.studio.undo_stack), 1)

    def test_a_clip_or_all_of_them_can_be_named(self):
        self.sent("2番だけ夜っぽくして", TWO)
        self.assertEqual(self.effects(), ["なし", "夜の色"])
        self.sent("全部を暖かい色にして", TWO)
        self.assertEqual(self.effects(), ["暖かい色"] * 2)

    def test_the_effect_is_taken_off(self):
        for name, text in (("暖かい色", "暖かい色をやめて"), ("古い映画", "古い映画風をやめて"), ("左回転", "回転をやめて"), ("半回転", "回転をやめて"),
                           ("夜の色", "夜っぽいのをやめて")):
            with self.subTest(text):
                reply = self.sent(text, (Clip("a.mp4", 4000, 4000, **{"turn" if name in TURNS else "effect": name}),))
                self.assertEqual(self.looks(), ["なし"], reply)

        self.sent("回転をやめて", (Clip("a.mp4", 4000, 4000, effect="セピア"),))
        self.assertEqual(self.effects(), ["セピア"])  # 掛けていない効果をやめる頼みで、ほかの効果を外さない

    def test_the_direction_and_the_color_are_kept_together(self):
        for text, effect, turn in (("左に回して夜っぽくして", "夜の色", "左回転"), ("セピアにして右に回して", "セピア", "右回転"), ("左右反転して上下反転して", "なし", "半回転")):
            with self.subTest(text):
                self.sent(text, TWO)
                self.assertEqual((self.studio.movie.clips[0].effect, self.studio.movie.clips[0].turn), (effect, turn))
        self.sent("右に90度回して", (Clip("a.mp4", 4000, 4000, turn="右回転"),))
        self.assertEqual(self.studio.movie.clips[0].turn, "半回転")  # 2 回頼めば、2 回分回る

    def test_directions_add_up(self):
        for name in TURNS:
            now = name
            for _ in range(4):
                now = turned(now, "右回転")
            self.assertEqual(now, name)
            self.assertEqual(turned(turned(name, "左右反転"), "左右反転"), name)
        self.assertEqual(turned("右回転", "左回転"), "そのまま")

    def test_a_color_that_is_not_wanted_is_not_put_on(self):
        for text in ("赤っぽいのを直して", "青っぽいのを直して", "夜っぽいのを直して", "暖かい色は嫌だ", "暖かい色が好きじゃない", "冷たい色なのが気になる",
                     "暖かい色を弱くして", "字幕を暖かい色にして", "暖かい色の字幕を入れて", "BGMを古い映画みたいにして"):
            with self.subTest(text):
                self.sent(text, TWO)
                self.assertIs(self.studio.movie, self.before)
                self.assertEqual(self.looks(), ["なし", "なし"])

    def test_an_edit_saved_with_the_direction_as_an_effect_still_opens(self):
        with tempfile.TemporaryDirectory() as folder:
            source, path = Path(folder) / "a.png", Path(folder) / "e.json"
            QImage(8, 8, QImage.Format.Format_RGB32).save(str(source))
            Movie((Clip(str(source), 4000, 4000, turn="右回転", zoom=150),), fill=True).save(path)
            opened = Movie.load(path)
            self.assertEqual((opened.clips[0].turn, opened.clips[0].zoom, opened.fill), ("右回転", 150, True))
            Movie((Clip(str(source), 4000, 4000),)).save(path)
            text = path.read_text(encoding="utf-8")
            for name in ("zoom", "turn", "fill"):  # 使っていない項目は書かず、前の版でも開けるようにする
                self.assertNotIn(f'"{name}"', text)
            path.write_text(text.replace('"なし"', '"右回転"'), encoding="utf-8")
            self.assertEqual((Movie.load(path).clips[0].effect, Movie.load(path).clips[0].turn), ("なし", "右回転"))

    def test_what_is_still_not_possible_is_told(self):
        self.refused(TWO, ((("45度回転して",), "90 度ずつ"), (("緑っぽくして", "シネマ風にして"), "選べるのは")))

    def test_a_scene_is_not_read_as_an_edit(self):
        for text in ("夜の街を歩く猫", "夕方の海を歩く女性", "暖かい部屋で眠る猫", "昔の映画みたいな街を歩く", "夕焼けの海にして", "夜の雰囲気", "猫を右に回して"):
            with self.subTest(text):
                self.assertEqual(edit_reading(text), "")

    def test_a_strong_word_changes_the_brightness_more(self):
        for text, value in (("明るくして", 5), ("すごく明るくして", 15), ("かなり暗くして", -15), ("思いっきり明るく", 15)):
            with self.subTest(text):
                self.sent(text, TWO)
                self.assertEqual(self.studio.movie.clips[0].brightness, value)

    def test_the_change_of_scenes_and_the_place_to_show(self):
        self.sent("ふわっと切り替えて", TWO)
        self.assertEqual(self.studio.movie.clips[1].join, "クロスフェード")
        self.sent("YouTube用にして", TWO, size="縦  720 × 1280")
        self.assertEqual(self.studio.movie.size, "横  1280 × 720")

    def test_the_written_movie_has_the_color_and_the_direction(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        folder = Path(folder.name)
        picture = QImage(320, 180, QImage.Format.Format_RGB32)  # 左上だけが白い、灰色の絵
        picture.fill(QColor(128, 128, 128))
        painter = QPainter(picture)
        painter.fillRect(0, 0, 160, 90, QColor(255, 255, 255))
        painter.end()
        source = folder / "絵.png"
        self.assertTrue(picture.save(str(source)))

        def shown(effect):
            out = folder / f"{effect}.mp4"
            out.unlink(missing_ok=True)
            render(Movie((Clip(str(source), 500, 500, **{"turn" if effect in TURNS else "effect": effect}),), size="正方形  1080 × 1080"), out, preview=True)
            raw = ffmpeg_run(["-v", "error", "-i", str(out), "-frames:v", "1", "-vf", "scale=90:90:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
            return lambda x, y: tuple(raw[(y * 90 + x) * 3:(y * 90 + x) * 3 + 3])

        plain = shown("なし")(70, 60)
        for effect, warm in (("暖かい色", True), ("夕方の色", True), ("古い映画", True), ("冷たい色", False), ("夜の色", False)):
            with self.subTest(effect):
                red, _, blue = shown(effect)(70, 60)
                self.assertGreater((red - blue) * (1 if warm else -1), 8)
                if effect == "夜の色":
                    self.assertLess(red, plain[0] - 30)
        # 余白を除いた絵の四隅。横長の絵は上下に、縦長になった絵は左右に余白が付く
        wide, tall = ((22, 32), (67, 32), (22, 57), (67, 57)), ((32, 22), (57, 22), (32, 67), (57, 67))
        for effect, corners, white in (("なし", wide, 0), ("上下反転", wide, 2), ("半回転", wide, 3), ("右回転", tall, 1), ("左回転", tall, 2)):
            with self.subTest(effect):
                at = shown(effect)
                light = [sum(at(*corner)) for corner in corners]
                self.assertEqual(light.index(max(light)), white, light)
                self.assertGreater(min(light), 300)  # 余白の黒ではなく、絵が映っている

    def test_every_effect_is_offered_on_the_screen(self):
        self.assertTrue(set(ASKED) < {*EFFECTS, *TURNS})


if __name__ == "__main__":
    unittest.main()
