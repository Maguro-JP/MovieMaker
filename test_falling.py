"""絵の中に降らせる雪、雨、花びらなどの試験。"""
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from moviemaker import ai_movie, generate_ai
from moviemaker.camera import FREE, path as camera_path
from moviemaker.falling import KINDS, in_english

try:
    import numpy
    from PIL import Image
except ImportError:  # アプリだけの環境では、絵の計算をする部品が無い
    numpy = None
try:
    import torch
except ImportError:
    torch = None


class AskedTest(unittest.TestCase):
    def test_what_the_words_ask_to_fall(self):
        for text, kind in (("雪が降る森にたたずむ小さなキツネ", "snow"), ("吹雪の中の山小屋", "snow"), ("しんしんと雪が降り続く村", "snow"),
                           ("桜が舞う並木道", "petals"), ("桜吹雪の中の少女", "petals"), ("花びらが舞う庭", "petals"), ("落ち葉が舞う公園", "leaves"),
                           ("雨が降る夜の東京", "rain"), ("雨の降る東京", "rain"), ("雨の中で傘をさす少女", "rain"), ("土砂降りの交差点", "rain"),
                           ("蛍が飛ぶ川辺", "fireflies"), ("火の粉が舞う焚き火", "sparks"),
                           ("雪の中を走る犬", "snow"), ("傘をさす女性 雨", "rain"), ("雪、狐", "snow"), ("狐が森を歩く。雪", "snow"), ("大雨の高速道路を走る車", "rain"),
                           ("小雨の石畳を歩く舞妓", "rain"), ("雨の高速道路を走る車", "rain"), ("にわか雨に降られて走る人", "rain"), ("雨に打たれながら歩く侍", "rain"),
                           ("蛍を追いかける少年", "fireflies"), ("しんしんと降る雪の中を歩く猫", "snow"), ("雪降る夜の街", "snow"), ("雪が、しんしんと降る", "snow"),
                           ("雪がちらつく温泉街", "snow"), ("雪の中を走る電車", "snow"), ("雪が降るクリスマスの街、窓の明かりが灯る", "snow"),
                           ("舞い散る桜の中で微笑む少女", "petals"), ("風に舞う花びらと白いドレスの女性", "petals"), ("桜舞う並木道", "petals"), ("桜が舞う中、着物の女性が歩く", "petals"),
                           ("枯葉が舞う並木道", "leaves"), ("雨の京都", "rain"), ("春の雨が降る庭", "rain"), ("夕立の中を走る子供たち", "rain"), ("オフィス街に雨が降る", "rain"),
                           ("A dog running through the snow", "snow"), ("Snow is gently falling on Kyoto", "snow"), ("A car driving through the rain at night", "rain"),
                           ("Cherry blossoms falling over a river", "petals"), ("Autumn leaves blowing in the wind", "leaves"),
                           ("a fox in a snowy forest, snow falling", "snow"), ("a street in the rain at night", "rain"),
                           ("a girl under falling cherry blossom petals", "petals")):
            with self.subTest(text):
                self.assertEqual(generate_ai.falling_asked(text), kind)

    def test_nothing_falls_unless_it_is_asked_and_in_view(self):
        for text in ("雪の森にたたずむキツネ", "雪が降り積もった朝の村", "雪が降らない冬", "雨上がりの虹", "雨がやんだ街", "雨が降る前の空", "明日は雪が降る",
                     "窓の外で雪が降る部屋", "カフェの外は雨が降る", "桜の木の下の少女", "落ち葉の積もった道", "花柄の着物で舞う舞妓", "雪だるまと子供",
                     "蛍が好きな少女", "ホタルが大好きな猫", "蛍が苦手な男の子", "大雨の翌朝の街", "大雨の被害を伝えるアナウンサー", "雨に降られた後の街", "雨 なし 街を歩く女性",
                     "雨に打たれた花", "雪、溶けた春の野原", "大雨のニュースを読む女性", "蛍光灯の光る廊下", "ホタルイカの料理", "「雪が降る町」という看板", "夕暮れの海岸", "桜が散った後の公園", "",
                     "雪が降る夜、こたつでみかんを食べる猫", "雪が降る夜、暖炉の前でくつろぐ犬", "雪の降る夜にバーでお酒を飲む男", "雪の降る中、電車の座席で眠る少女",
                     "雨の日のバスの中の少女", "雨が降る夜、車の中から見た街", "雨の日の地下鉄のホーム", "雨の夜、ソファで本を読む女性",
                     "吹雪がおさまった山小屋", "雨が降らず乾いた大地", "雨が降って濡れた道", "雨の中止になった運動会", "桜が舞う季節を待つ少女", "雪の中に埋もれた車",
                     "桜の舞う柄の着物を着た女性", "桜が舞うワンピース", "桜吹雪が描かれた屏風", "雪の降る街のスノードームを持つ手", "お札の雨が降る街", "流れ星の雨が降る夜空",
                     "蛍の墓のような戦時中の町", "蝶が舞う花畑", "A cat sleeping on a sofa on a rainy day", "A bar at night, rain falling outside", "The snowstorm is over, blue sky",
                     "A sweater with a snowflake pattern", "A blizzard of confetti at a concert", 'Movie poster titled "Falling Snow"', "Rose petals floating in a bathtub",
                     "a fox standing in a snowy forest", "a city before the rain", "no snow falling", "a woman in snow boots", "a cat by the window, snow falling outside"):
            with self.subTest(text):
                self.assertEqual(generate_ai.falling_asked(text), "")

    def test_english_kinds_are_known(self):
        for text in ("fireflies over a river", "leaves drifting", "embers rising", "blizzard"):
            self.assertIn(in_english(text), KINDS)

    def test_an_example_on_the_first_screen_moves(self):
        try:
            from moviemaker import welcome
        except ImportError:
            self.skipTest("画面の部品が無い環境です。")
        self.assertTrue(any(generate_ai.falling_asked(text) for text in welcome.EXAMPLES))


class RequestTest(unittest.TestCase):
    def test_the_words_reach_the_process_that_moves_the_picture(self):
        from moviemaker.pngcodec import write_png
        seen = []
        with tempfile.TemporaryDirectory() as tmp:
            write_png(str(Path(tmp) / "0000.png"), 4, 4, bytes(range(48)))

            def run(folder, check, stage, config):
                seen.append(json.loads(json.dumps(config)))
                for number in range(3):
                    write_png(str(Path(folder) / f"{number:04d}.png"), 4, 4, bytes(48))
            with patch.object(ai_movie, "run_on_cpu", side_effect=run):
                ai_movie.move_picture(tmp, lambda: None, lambda *_: None,
                                      dict(size=[4, 4], motion=.55, seed=41, prompt="雪が降る森"), FREE, 3, 24)
        self.assertEqual((seen[0]["prompt"], seen[0]["seed"], seen[0]["fps"]), ("雪が降る森", 41, 24))


@unittest.skipIf(numpy is None, "numpy と Pillow が無い環境です。")
class PaintTest(unittest.TestCase):
    SIZE = (320, 180)
    STILL = (0., 0., 0., .45)

    def frame(self, flakes, time, near=.45, value=60.):
        image = numpy.full((self.SIZE[1], self.SIZE[0], 3), value, numpy.float32)
        flakes.paint(image, time, self.STILL, 1., numpy.full((18, 32), near, numpy.float32))
        return image

    def make(self, kind, seed=3):
        from moviemaker.falling import Falling
        return Falling(kind, self.SIZE, seed)

    def test_every_kind_moves_and_keeps_the_colors_in_range(self):
        for kind in KINDS:
            with self.subTest(kind):
                flakes = self.make(kind)
                first, later = self.frame(flakes, 0), self.frame(flakes, .5)
                self.assertGreater(abs(first - 60).max(), 5)
                self.assertGreater(abs(first - later).max(), 5)
                self.assertTrue(numpy.isfinite(later).all() and later.min() >= 0 and later.max() <= 255)

    def test_a_tall_screen_is_not_crowded(self):
        from moviemaker.falling import Falling
        wide, tall = (len(Falling("snow", size, 3).x) for size in ((1280, 720), (720, 1280)))
        self.assertLess(tall, wide * .7)
        self.assertGreater(tall, wide * .4)

    def test_the_same_seed_gives_the_same_frame(self):
        self.assertTrue((self.frame(self.make("snow"), 1.) == self.frame(self.make("snow"), 1.)).all())
        self.assertFalse((self.frame(self.make("snow"), 1.) == self.frame(self.make("snow", 4), 1.)).all())

    def test_things_in_front_hide_what_falls_behind_them(self):
        flakes = self.make("snow")
        open_sky, close = (abs(self.frame(flakes, 1., near) - 60).max(-1) > 5 for near in (.45, 1.))
        self.assertLess(close.sum(), open_sky.sum() * .8)
        self.assertGreater(close.sum(), 0)

    def test_snow_falls_down_and_sparks_go_up(self):
        for kind, way in (("snow", 1), ("rain", 1), ("petals", 1), ("leaves", 1), ("sparks", -1)):
            with self.subTest(kind):
                flakes = self.make(kind)
                moved = flakes.places(.05)[1] - flakes.places(0)[1]
                self.assertGreater(numpy.median(moved) * way, 0)

    def test_snow_is_darker_at_night(self):
        from moviemaker.falling import Falling
        day, night = (Falling("snow", self.SIZE, 3, Image.new("RGB", (64, 64), (v, v, v))).color.max() for v in (230, 10))
        self.assertLess(night, day * .6)

    @unittest.skipIf(torch is None, "PyTorch が無い環境です。")
    def test_the_worker_paints_and_goes_on_when_it_cannot(self):
        from moviemaker import parallax
        results = []
        for broken in (False, True):
            notes = []
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "source.png"
                Image.new("RGB", self.SIZE, (60, 60, 60)).save(source)
                config = dict(picture=str(source), size=list(self.SIZE), path=camera_path(FREE, 3, 24), folder=tmp, falling="snow", seed=1, fps=24)
                paint = patch("moviemaker.falling.Falling.paint", side_effect=ValueError("壊れ")) if broken else nullcontext()
                with patch.object(parallax, "measure", side_effect=ValueError("無し")), paint, \
                        patch.dict(sys.modules, {"falling": sys.modules["moviemaker.falling"]}):
                    parallax.draw(config, lambda *note: notes.append(note))
                frames = [numpy.asarray(Image.open(Path(tmp) / f"{i:04d}.png")).astype(int) for i in range(3)]
            results.append((abs(frames[2] - 60).max(), [note for note in notes if note[0] == "logged"]))
        self.assertGreater(results[0][0], 5)
        self.assertLessEqual(results[1][0], 1)
        self.assertTrue(any("落ちる物" in note[1] for note in results[1][1]))


if __name__ == "__main__":
    unittest.main()
