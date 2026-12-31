import time
import unittest
from pathlib import Path

from moviemaker.plain_ending import before_a_look, now


class PlainEndingTest(unittest.TestCase):
    """場面の文の終わりの「て」を言い切りにする。「て」のままだと、済んだこと（cut the vegetables）に訳される。"""

    def test_each_kind_of_verb(self):
        for said, told in (("料理人が野菜を切って", "料理人が野菜を切る"), ("男性が写真を撮って", "男性が写真を撮る"), ("二人が笑って", "二人が笑う"), ("犬が待って", "犬が待つ"),
                           ("猫が犬と遊んで", "猫が犬と遊ぶ"), ("男性が水を飲んで", "男性が水を飲む"), ("犬が跳んで", "犬が跳ぶ"), ("少年が海で泳いで", "少年が海で泳ぐ"),
                           ("子供がはしゃいで", "子供がはしゃぐ"), ("男の子が海に着いて", "男の子が海に着く"), ("人が駅に行って", "人が駅に行く"), ("船が進んでいって", "船が進んでいく"),
                           ("猫が膝に乗ってきて", "猫が膝に乗ってくる"), ("友達が来て", "友達が来る"), ("女性が傘を差し出して", "女性が傘を差し出す"), ("飛行士が着陸して", "飛行士が着陸する"),
                           ("猫がジャンプして", "猫がジャンプする"), ("子犬がびっくりして", "子犬がびっくりする"), ("猫が魚を食べて", "猫が魚を食べる"), ("ペンギンが歩いていて", "ペンギンが歩いている"),
                           ("魚が死んで", "魚が死ぬ"), ("桜が咲いて", "桜が咲く")):
            with self.subTest(said):
                self.assertEqual(now(said), told)

    def test_what_is_not_a_verb_or_has_nobody_stays(self):
        for said in ("手を振って", "イルカが水中で", "長さは1分くらいで", "空が青くて", "猫は二人で", "猫が走る", "彼は一人で", "動画は5分で", ""):
            with self.subTest(said):
                self.assertEqual(now(said), said)

    def test_a_look_after_an_action(self):
        self.assertEqual(before_a_look("サンタが家に入って、クリスマスの雰囲気。犬が吠えて、夜"), "サンタが家に入る、クリスマスの雰囲気。犬が吠える、夜")
        for said in ("猫が起きて、伸びをする", "彼が走って、翌日、寝る", "犬が走って、猫が笑う夜"):
            with self.subTest(said):
                self.assertEqual(before_a_look(said), said)

    def test_long_text_returns_quickly(self):
        for text in ("が" * 2000, "猫がて" * 600, "猫が走って、夜" * 280, "猫が走って、夜" * 5000):
            started = time.process_time()
            before_a_look(text)
            self.assertLess(time.process_time() - started, 0.2)

    def test_the_installer_has_the_file(self):
        root = Path(__file__).parent
        self.assertIn('("moviemaker/plain_ending.py", "moviemaker")', (root / "MovieMaker.spec").read_text(encoding="utf-8"))
        self.assertIn('"moviemaker/plain_ending.py"', (root / "moviemaker" / "desktop.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
