"""服の書かれていない人に、どの場面でも同じ服を書き足すことを確かめる。"""
import time
import unittest

from moviemaker.scene_clothes import chosen, dress
from moviemaker.scene_split import scenes


class SceneClothesTest(unittest.TestCase):
    def dressed(self, text, seed=0):
        events = scenes(text)
        worn = chosen(events, seed)
        return [dress(event, worn) for event in events]

    def test_the_same_clothes_are_added_to_every_scene(self):
        for text, told in (
                ("森の中を少女が歩く。少女が草原を走る", ["森の中を白いワンピースの少女が歩く", "白いワンピースの少女が草原を走る"]),
                ("海辺を歩く女性。貝殻を拾う", ["海辺を歩く赤いワンピースの女性", "海辺で赤いワンピースの女性が貝殻を拾う"]),
                ("少年と少女が公園で遊ぶ。二人で家に帰る", ["赤いシャツの少年と白いワンピースの少女が公園で遊ぶ", "赤いシャツの少年と白いワンピースの少女が二人で家に帰る"]),
                ("若い女性が歩く。女性が座る", ["赤いワンピースの若い女性が歩く", "赤いワンピースの若い女性が座る"]),
                ("雪の街を女性が歩く。女性が振り返る", ["雪の街を赤いコートの女性が歩く", "雪の街で赤いコートの女性が振り返る"]),
                ("A girl walks in the forest. The girl runs in the field", ["A girl in a white dress walks in the forest", "The girl in a white dress runs in the field"])):
            with self.subTest(text):
                self.assertEqual(self.dressed(text), told)

    def test_two_people_do_not_wear_the_same(self):
        for seed in range(12):
            worn = chosen(scenes("男性と少年が公園で遊ぶ。二人で家に帰る"), seed)
            self.assertEqual(len(set(worn.values())), 2, worn)

    def test_nothing_is_added_when_it_is_not_sure(self):
        for text in ("赤いドレスの女性が歩く。女性が踊る", "女性が海で泳ぐ。女性が浜で休む", "魔法少女が空を飛ぶ。少女が笑う", "侍が歩く。敵と戦う", "猫が歩く。猫が眠る",
                     "もう一人の少女が来る。少女が笑う", "消防士の男性が走る。男性が火を消す", "若い女性と年老いた女性が会う。女性が笑う", "江戸の町を男が歩く。男が笑う",
                     "少女が部屋に入る。少女が着替える。少女が出かける", "猫が歩く。少女が猫をなでる", "少女が歩く", "少女たちが歩く。少女が笑う",
                     "A girl in a red hat walks. The girl runs", "Two girls walk. The girl runs", "A woman swims. The woman rests", "A cat walks. The cat sleeps"):
            with self.subTest(text):
                self.assertEqual(self.dressed(text), scenes(text))

    def test_a_long_text_does_not_keep_the_screen_waiting(self):
        for text in ("少女が歩く。" * 2000, "あ" * 50000, "a girl " * 7000, "の" * 3900 + "少女"):
            started = time.process_time()
            chosen([text, "少女が笑う"], 1)
            dress(text[:4000], {"少女": "赤いシャツ", "girl": "red shirt"})
            self.assertLess(time.process_time() - started, 1.5)


if __name__ == "__main__":
    unittest.main()
