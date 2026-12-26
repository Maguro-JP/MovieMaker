"""翻訳モデルが知らない物の名前を、よく知られた物で訳して戻す処理。訳の英文は、本物の翻訳モデルの出力。"""
from pathlib import Path
import unittest
from unittest.mock import patch

from moviemaker import generate_ai
from moviemaker.named_things import give_back, lend


class NamedThingsTest(unittest.TestCase):
    def there_and_back(self, text, lent, translated, expected):
        with self.subTest(text):
            made, names = lend(text)
            self.assertEqual(made, lent)
            self.assertEqual(give_back(translated, names), expected)

    def test_the_name_comes_back_in_its_place(self):
        for case in (("鳥居の横に立つ少女", "門の横に立つ少女", "The girl standing by the gate", "The girl standing by the torii gate"),
                     ("障子を開ける女性", "窓を開ける女性", "The woman who opens the window", "The woman who opens the shoji paper screen"),
                     ("柿を食べるカラス", "りんごを食べるカラス", "A crow eating an apple", "A crow eating a persimmon"),
                     ("銀杏の横に立つ少女", "松の横に立つ少女", "A girl standing beside a pine", "A girl standing beside a ginkgo"),
                     ("蛍が飛ぶ", "蝶が飛ぶ", "Butterflies fly", "Fireflies fly"),
                     ("手裏剣を投げる忍者", "ナイフを投げる忍者", "A ninja throwing knives", "A ninja throwing shuriken throwing stars"),
                     ("浴衣の女性がかき氷を食べる", "着物の女性がアイスクリームを食べる", "A woman in a kimono eats ice cream", "A woman in a yukata eats shaved ice")):
            self.there_and_back(*case)

    def test_names_of_everyday_things_come_back(self):
        """そのまま訳すと、いちごは fox、やかんは steam、サラリーマンは Salalyman、お坊さんは boy になる。"""
        for case in (("赤いいちごを摘む女の子", "赤いりんごを摘む女の子", "The girl who picks the red apple", "The girl who picks the red strawberry"),
                     ("ストーブの上でやかんから湯気が立つ", "ストーブの上でティーポットから湯気が立つ", "The steam comes from the teapot on the stove",
                      "The steam comes from the kettle on the stove"),
                     ("夜の街を歩くサラリーマン", "夜の街を歩く医者", "A doctor walking through the city at night", "A businessman walking through the city at night"),
                     ("サラリーマンたち", "医者たち", "Doctors", "Businessmen"), ("池を泳ぐ錦鯉", "池を泳ぐ金魚", "Goldfish swimming in the pond", "Koi carp swimming in the pond"),
                     ("バスを待つ少女と軽トラ", "バスを待つ少女とトラクター", "A girl waiting for a bus and a tractor", "A girl waiting for a bus and a small white pickup truck"),
                     ("山道を走る軽トラ", "山道を走るバス", "A bus running on a mountain road", "A small white pickup truck running on a mountain road"),
                     ("砂時計が光る", "ランプが光る", "A lamp glows", "An hourglass glows"), ("りんごとみかん", "りんごとぶどう", "Apples and grapes", "Apples and mandarin oranges"),
                     ("大きなパフェを食べる猫", "大きなアイスクリームを食べる猫", "Cats that eat big ice cream", "Cats that eat big parfait")):
            self.there_and_back(*case)

    def test_a_lost_name_is_added(self):
        self.there_and_back("観覧車の夜景", "風車の夜景", "The night view", "The night view, Ferris wheel")

    def test_two_names_do_not_share_one_thing(self):
        """見分けられなくなるので、別の物に置き換えるか、置き換えない。"""
        self.assertEqual(lend("紫陽花とコスモス")[0], "チューリップとバラ")
        self.assertEqual(lend("チューリップとコスモスの花畑")[0], "チューリップとバラの花畑")
        self.assertEqual(lend("テーブルとこたつ"), ("テーブルとこたつ", []))

    def test_other_words_are_left_alone(self):
        for text in ("雪だるまを作る子ども", "椿油の瓶", "セミナーを受ける学生", "抹茶色の壁", "猫が窓辺で眠る", "大柿市の街並み", "駅のそばを歩く女性", "トビウオが跳ねる海", "蓮司が走る", "コマ送りの映像",
                     "いちごケーキの箱", "弁当箱を開ける男の子", "カツオ節の袋", "栗色の髪の少女"):
            with self.subTest(text):
                self.assertEqual(lend(text), (text, []))

    def test_the_translation_uses_the_names(self):
        table = {"門の前に立つ猫": "A cat standing in front of the gate"}

        class Words:
            def encode(self, text, out_type=str):
                return [text]

        with patch.object(generate_ai, "lend", wraps=lend) as lent, patch.object(generate_ai, "give_back", wraps=give_back) as back, \
                patch.object(generate_ai, "translator_assets", return_value=("", "")), patch.object(generate_ai, "stage"), \
                patch.object(generate_ai, "scored_beam_search", return_value=(0.0, [0])), \
                patch.object(generate_ai, "_load_translator") as load:
            vocab = dict.fromkeys(("門の前に立つ猫。", "鳥居の前に立つ猫", "</s>", "<pad>"), 0)
            decoder = type("Target", (), {"decode": lambda _self, _pieces: table["門の前に立つ猫"]})()
            encoder = type("Encoder", (), {"run": lambda *_args: [None]})()
            load.return_value = (vocab, {0: ""}, Words(), decoder, encoder, None)
            self.assertEqual(generate_ai.translate("鳥居の前に立つ猫"), "A cat standing in front of the torii gate")
        lent.assert_called_once()
        back.assert_called_once()

    def test_the_part_is_in_the_app(self):
        self.assertIn('("moviemaker/named_things.py", "moviemaker")', (Path(__file__).parent / "MovieMaker.spec").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
