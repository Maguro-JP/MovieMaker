"""編集のチャットから、色の雰囲気（暖かい、夜、古い映画）と、映像の向きを変える試験。"""
from pathlib import Path
import tempfile
import unittest

from PySide6.QtGui import QColor, QImage, QPainter

from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import EFFECTS, Clip, Movie, render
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

    def test_the_words_choose_the_effect(self):
        for name, texts in ASKED.items():
            for text in texts:
                with self.subTest(text):
                    reply = self.sent(text, TWO)
                    self.assertEqual(self.effects(), [name, "なし"], reply)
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
                reply = self.sent(text, (Clip("a.mp4", 4000, 4000, effect=name),))
                self.assertEqual(self.effects(), ["なし"], reply)

        self.sent("回転をやめて", (Clip("a.mp4", 4000, 4000, effect="セピア"),))
        self.assertEqual(self.effects(), ["セピア"])  # 掛けていない効果をやめる頼みで、ほかの効果を外さない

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
            render(Movie((Clip(str(source), 500, 500, effect=effect),), size="正方形  1080 × 1080"), out, preview=True)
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
        self.assertTrue(set(ASKED) < set(EFFECTS))


if __name__ == "__main__":
    unittest.main()
