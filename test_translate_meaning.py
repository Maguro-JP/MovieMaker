"""日本語の指示の英訳（moviemaker/generate_ai.py）で、動画の指示によく出る物と動きが、英文に残るか。

表の英文は、本物の翻訳モデルが返す訳。訳の良し悪しの全体は tools/mt_eval/score.py で数える。
"""
import unittest

import test_translate2
from moviemaker import generate_ai


class MeaningTest(test_translate2._FakeTranslator):
    TABLE = {
        # 言い換えたあとの文
        "蒸気の立つラーメン。": "The steamy ramen.", "ラーメンから蒸気が立ちのぼる。": "The steam rises from the ramen.",
        "蒸気が立つ味噌汁とご飯。": "steamy.",
        "アニメスタイルの少女が微笑む。": "A girl in an anime style smiles.", "桜の下に立つアニメスタイルの女の子。": "The anime-style girl standing under the cherry blossoms.",
        "青い髪のアニメスタイルの少女。": "A girl with blue hair animations.", "アニメスタイルの美少女が歌う。": "A beautiful girl with animism style sings.",
        "アニメのポスターを貼る男性。": "The man who wears the cartoon poster.", "アニメーションの教科書。": "An animation textbook.",
        "桜の花びらが落ちる。": "The cherry blossoms fall.", "花びらが風に飛ぶ。": "The petals fly in the wind.",
        "花びらが落ちる草原。": "The grass with the petals falling.", "桜の花びらの中を歩く女性。": "The woman walking in the cherry blossoms.",
        "桜の花びらが落ちて、川が流れる。": "The cherry blossoms fall and the river flows.",
        "落ち葉が風に乗って石畳に落ちる。": "The leaves fall on the wind and fall on the stone.",
        "蝶が舞う花畑。": "The flower garden where butterflies fly.", "舞妓が舞う。": "The maiko dances.",
        "滝が流れ落ちる。": "The falls fall.", "森の中の滝。": "The waterfall in the woods.", "紅葉の滝。": "Autumn colors.",
        "雪が舞う街。": "The city of snow.",
        # 訳から語が落ちる文と、足してはいけない文
        "女の子が笑いながら公園を走る。": "The girl is in the park.", "夜の街を走る車。": "The city at night.",
        "傘を持たずに歩く男性。": "A man walking alone.", "雨がやんだ街。": "The city after the storm.", "花のように笑う女性。": "A smiling woman.",
        "猫背の男性。": "A man with a bent back.", "犬二匹が眠る。": "They sleep.", "空を見る。": "Look up.", "葉の落ちた木。": "A bare tree with no leaves.",
        "海と車の歌。": "A season to care.",
        "少女と犬と馬と鳥と魚と船。": "Many friends."}
    EXTRA = "湯気散舞い降吹雪調風うっって"

    def expect(self, *cases):
        for text, expected in cases:
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)

    def test_steam_is_not_hot_water(self):
        self.expect(("ラーメンから湯気が立ちのぼる", "The steam rises from the ramen"), ("湯気の立つラーメン", "The steamy ramen, rising steam"))

    def test_an_anime_girl_is_not_a_cartoon_girl(self):
        self.expect(("アニメの少女が微笑む", "A girl in an anime style smiles"), ("アニメっぽい少女が微笑む", "A girl in an anime style smiles"),
                    ("桜の下に立つアニメの女の子", "The anime-style girl standing under the cherry blossoms"))

    def test_the_anime_look_is_added_when_it_was_lost(self):
        self.expect(("青い髪のアニメの少女", "A girl with blue hair anime"), ("アニメの美少女が歌う", "A beautiful girl with animism style sings, anime style"))

    def test_an_anime_work_is_not_rewritten_as_a_style(self):
        self.expect(("アニメのポスターを貼る男性", "The man who wears the anime poster"), ("アニメーションの教科書", "An animation textbook"))

    def test_petals_and_leaves_flutter_down(self):
        self.expect(("桜が舞い散る", "The cherry blossoms fall"), ("桜の花びらが舞う", "The cherry blossoms fall"), ("花びらが風に舞う", "The petals fly in the wind"),
                    ("花が舞う草原", "The grass with the petals falling"), ("桜が舞い散って、川が流れる", "The cherry blossoms fall and the river flows"),
                    ("落ち葉が風に乗って石畳に舞い落ちる", "The leaves fall on the wind and fall on the stone"),
                    ("桜吹雪の中を歩く女性", "The woman walking in the cherry blossoms, falling cherry blossom petals"), ("雪が舞う街", "The city of snow, falling snow"))

    def test_other_things_that_dance_are_kept(self):
        self.expect(("蝶が舞う花畑", "The flower garden where butterflies fly"), ("舞妓が舞う", "The maiko dances"))

    def test_a_waterfall_is_named(self):
        self.expect(("滝が流れ落ちる", "The waterfall falls"), ("森の中の滝", "The waterfall in the woods"), ("紅葉の滝", "Autumn colors, waterfall"))

    def test_things_and_acts_lost_in_translation_are_added(self):
        self.expect(("湯気が立つ味噌汁とご飯", "steamy, rising steam, miso soup, rice"), ("夜の街を走る車", "The city at night, car"),
                    ("女の子が笑いながら公園を走る", "The girl is in the park, smiling, running"), ("犬二匹が眠る", "They sleep, dog"))

    def test_things_that_are_absent_or_only_compared_are_not_added(self):
        self.expect(("傘を持たずに歩く男性", "A man walking alone"), ("雨がやんだ街", "The city after the storm"), ("花のように笑う女性", "A smiling woman"),
                    ("猫背の男性", "A man with a bent back"), ("空を見る", "Look up"), ("葉の落ちた木", "A bare tree with no leaves"))

    def test_other_words_with_the_same_beginning_do_not_count(self):
        self.expect(("海と車の歌", "A season to care, car, sea"))

    def test_the_number_of_added_words_is_limited(self):
        self.expect(("少女と犬と馬と鳥と魚と船", "Many friends, girl, dog, horse, bird"))


if __name__ == "__main__":
    unittest.main()
