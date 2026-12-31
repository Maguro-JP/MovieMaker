import time
import unittest
from pathlib import Path

from moviemaker.camera_words import directed


class CameraWordsTest(unittest.TestCase):
    """写し方だけの句は、決めた英語にする。そのまま訳すと、カメラが走る絵や、無い人の増えた絵になる。"""

    def test_what_the_camera_does(self):
        for said, english in (("カメラが後ろから追いかける", "the camera follows from behind"), ("カメラがゆっくり近づいていく", "the camera slowly moves closer"),
                              ("カメラが引いていく", "the camera pulls back"), ("カメラが右にゆっくりパンする", "the camera slowly pans right"),
                              ("カメラが上に動く", "the camera moves up"), ("カメラが周りを回る", "the camera circles around"), ("カメラが回り込んで", "the camera circles around"),
                              ("カメラがゆっくりズームインする", "the camera slowly zooms in"), ("カメラは固定", "static camera"), ("固定カメラで", "static camera"),
                              ("手持ちカメラで撮る", "handheld camera"), ("下から見上げる構図", "low angle shot"), ("構図は手元のアップで", "close-up of the hands"),
                              ("足元のアップ", "close-up of the feet"), ("背景はぼかす", "blurred background")):
            with self.subTest(said):
                self.assertEqual(directed(said), english)

    def test_what_is_shown_is_kept_beside_the_camera(self):
        for said, told in (("犬が走る、カメラが横から追いかける。猫が寝る", "犬が走る、the camera follows from the side。猫が寝る"),
                           ("カメラが少女にゆっくり近づく", "少女、the camera slowly moves closer"), ("カメラが城の周りを回る", "城、the camera circles around"),
                           ("カメラが車を追いかける", "車、the camera follows"), ("ローアングルで車が走る", "車が走る、low angle shot"),
                           ("引きの映像で街を見せる", "街を見せる、wide shot"), ("女の子が顔のアップで泣く", "女の子が泣く、head and shoulders"),
                           ("逆光の中に立つ女性", "立つ女性、backlit")):
            with self.subTest(said):
                self.assertEqual(directed(said), told)

    def test_a_person_or_a_real_camera_stays(self):
        for said in ("カメラを持つ少女", "カメラが壊れる", "後ろから追いかける", "犬が後ろから追いかける", "前に動く", "カメラに近づく猫", "上から見下ろす", "カメラマンが走る", "猫が歩く", ""):
            with self.subTest(said):
                self.assertEqual(directed(said), said)

    def test_long_text_returns_quickly(self):
        for text in ("カメラが" * 480, "カメラがゆっくり" * 240, "女の子が顔のアップで、" * 180, "カメラが少女に" * 5000):
            started = time.process_time()
            directed(text)
            self.assertLess(time.process_time() - started, 0.2)

    def test_the_installer_has_the_file(self):
        root = Path(__file__).parent
        self.assertIn('("moviemaker/camera_words.py", "moviemaker")', (root / "MovieMaker.spec").read_text(encoding="utf-8"))
        self.assertIn('"moviemaker/camera_words.py"', (root / "moviemaker" / "desktop.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
