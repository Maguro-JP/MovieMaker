"""長い動画の場面に、前の場面で書かれた人や動物の見た目が残ることを確かめる。"""
import unittest

from moviemaker.named_things import give_back, lend
from moviemaker.scene_split import scenes


class SceneLookTests(unittest.TestCase):
    def check(self, cases):
        for text, told in cases:
            with self.subTest(text):
                self.assertEqual(scenes(text), told)

    def test_the_look_is_kept_in_the_later_scenes(self):
        self.check((
            ("赤いドレスを着た金髪の女性が海辺を歩く。女性が貝殻を拾う。夕日を見て微笑む",
             ["赤いドレスを着た金髪の女性が海辺を歩く", "海辺で赤いドレスを着た金髪の女性が貝殻を拾う", "海辺で赤いドレスを着た金髪の女性が夕日を見て微笑む"]),
            ("白い子猫が目を覚ます。猫は窓から外を見る。蝶を追いかける",
             ["白い子猫が目を覚ます", "白い子猫は窓から外を見る", "白い子猫が蝶を追いかける"]),
            ("赤いスポーツカーが走る。車がトンネルに入る", ["赤いスポーツカーが走る", "赤いスポーツカーがトンネルに入る"]),
            ("白い猫と黒い犬が遊ぶ。猫が逃げる。犬が追いかける", ["白い猫と黒い犬が遊ぶ", "白い猫が逃げる", "黒い犬が追いかける"]),
            ("着物の女性が神社に来る。その女性が手を合わせる", ["着物の女性が神社に来る", "神社で着物の女性が手を合わせる"])))

    def test_no_look_is_guessed(self):
        """どちらのことか決められないときと、見た目が変わったあとは、足さない。"""
        self.check((
            ("赤い服の女性と青い服の女性が会う。女性が笑う", ["赤い服の女性と青い服の女性が会う", "女性が笑う"]),
            ("白い子猫が目を覚ます。もう一匹の猫が来る。猫が鳴く", ["白い子猫が目を覚ます", "もう一匹の猫が来る", "猫が鳴く"]),
            ("黒い服の少女が踊る。少女が変身する。少女が空を飛ぶ", ["黒い服の少女が踊る", "黒い服の少女が変身する", "少女が空を飛ぶ"]),
            ("傘をさして歩く男が転ぶ。男が笑う", ["傘をさして歩く男が転ぶ", "男が笑う"])))

    def test_a_sentence_about_the_look_is_not_a_scene(self):
        self.check((
            ("少女は青い髪で、白い服を着ている。少女が歩く。少女が笑う", ["青い髪の白い服を着た少女が歩く", "青い髪の白い服を着た少女が笑う"]),
            ("女性は赤いドレスを着ている。海辺を歩く。貝殻を拾う", ["赤いドレスを着た女性が海辺を歩く", "海辺で赤いドレスを着た女性が貝殻を拾う"]),
            ("少女は赤い靴を履いている", ["少女は赤い靴を履いている"])))

    def test_the_first_picture_named_by_a_person_with_a_look_is_a_scene(self):
        self.check((("夜の海辺を歩く赤い帽子の少年。少年が石を投げる", ["夜の海辺を歩く赤い帽子の少年", "夜の海辺で赤い帽子の少年が石を投げる"]),))

    def test_long_text_returns_quickly(self):
        import time
        for text in ("少女は" + "白い服を着て、" * 1500, "少女は赤い服を着ている。" * 800, "白い服を着た" * 1600 + "少女。", "の女性が" * 2500, "少女は" + "カ" * 10000):
            with self.subTest(text[:12]):
                started = time.process_time()
                scenes(text)
                self.assertLess(time.process_time() - started, 1)

    def test_a_kimono_after_a_place_or_a_color_stays_a_kimono(self):
        for text in ("神社で着物を着た女性が振り返る", "神社で着物の女性が振り返る", "赤い着物を着た女性が踊る"):
            with self.subTest(text):
                self.assertIn("スーツ", lend(text)[0])
        _, back = lend("赤い着物を着た女性が踊る")
        self.assertEqual(give_back("A woman in a red suit dances", back), "A woman in a red kimono dances")


if __name__ == "__main__":
    unittest.main()
