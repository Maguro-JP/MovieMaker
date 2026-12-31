import unittest
from pathlib import Path

from moviemaker.unseen_people import shown


class UnseenPeopleTest(unittest.TestCase):
    """訳に紛れた「私」と「あなた」は、画面にいない人なので、映る人に直す。文は、翻訳モデルが実際に出した物。"""

    def test_whoever_is_left_out_is_someone_on_the_screen(self):
        for source, translated, expected in (
                ("先生が褒める", "The teacher praises me", "The teacher praises someone"),
                ("警察がパトカーで追いかける", "The police chase us in a police car", "The police chase someone in a police car"),
                ("男性が花束を渡す", "A man gives you a bunch of flowers", "A man gives a bunch of flowers to someone"),
                ("母が迎えに来る", "The mother is coming to pick me up", "The mother is coming to pick someone up"),
                ("恋人が待っている", "A lover is waiting for you", "A lover is waiting"),
                ("犬が飛びついてくる", "The dog is coming for you", "The dog is coming closer"),
                ("男が睨む", "A man looks at me", "A man looks at the camera"),
                ("子犬がおそるおそる触って", "The puppy touched me gently", "The puppy touched it gently"),
                ("二人が抱き合う", "The two of us hug each other", "Two people hug each other"),
                ("飛行機の窓から見た雲", "The clouds I saw from the plane window", "The clouds seen from the plane window"),
                ("海の中を泳いでいくとだんだん深くなって", "getting deeper and deeper as I swim in the sea", "getting deeper and deeper while swimming in the sea"),
                ("友達が駆け寄る", "A friend of mine rushed in", "A friend rushed in")):
            with self.subTest(source):
                self.assertEqual(shown(source, translated), expected)

    def test_a_speaker_in_the_instruction_stays(self):
        for source, translated in (("猫が私を見る", "The cat looks at me"), ("I love you と書いた手紙", "A letter that says I love you"),
                                   ("少年が「助けて」と叫ぶ", "The boy shouts, Help me"), ("自分の顔を描く", "draw your face"),
                                   ("ゾンビがカメラに襲いかかる", "Zombies attack you"), ("猫が走る", "A cat runs"), ("嫌なのはなぜ", "Why don't you like it"), ("USの旗", "The flag of the US")):
            with self.subTest(source):
                self.assertEqual(shown(source, translated), translated)

    def test_the_installer_has_the_file(self):
        """無いと、AI 用の Python で翻訳が始まらない。"""
        root = Path(__file__).parent
        self.assertIn('("moviemaker/unseen_people.py", "moviemaker")', (root / "MovieMaker.spec").read_text(encoding="utf-8"))
        self.assertIn('"moviemaker/unseen_people.py"', (root / "moviemaker" / "desktop.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
