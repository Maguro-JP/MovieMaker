"""AI 作画のカメラの動きを、指示の言葉どおりに決めて、滑らかに動かす試験。"""
import unittest

from moviemaker.camera import DEFAULT, MOVES, boxes, plan


class PlanTests(unittest.TestCase):
    def test_camera_words_choose_the_move_and_leave_the_picture_words(self):
        for text, move, rest in (
                ("夕焼けの海。カメラが右に動く", "right", "夕焼けの海。"), ("星空、右にパン", "right", "星空"),
                ("固定カメラで猫が寝ている", "still", "猫が寝ている"), ("カメラは固定。猫", "still", "猫"),
                ("カメラを動かさないで、猫が寝ている", "still", "猫が寝ている"),
                ("ズームアウトしながら街を映す", "out", "街を映す"), ("カメラが引いていく、山の鉄橋", "out", "山の鉄橋"),
                ("カメラがゆっくり街に寄っていく。雨の街", "in", "雨の街"), ("カメラを上に振る。塔", "up", "塔")):
            with self.subTest(text):
                self.assertEqual(plan(text), (move, rest))

    def test_the_movement_of_the_subject_is_not_a_camera_move(self):
        for text in ("夕焼けの海", "少女が右に動く", "カメラを構えた少女", "カメラを持った人が右に歩く", "遠ざかる汽車",
                     "カメラから遠ざかる少女", "カメラに向かって走る犬"):
            with self.subTest(text):
                self.assertEqual(plan(text), (DEFAULT, text))

    def test_only_camera_words_still_leave_something_to_draw(self):
        self.assertEqual(plan("カメラが右に動く"), ("right", "カメラが右に動く"))


class BoxTests(unittest.TestCase):
    def test_every_move_stays_inside_the_picture_and_keeps_the_shape(self):
        for name in MOVES:
            for left, top, right, bottom in boxes(name, (1024, 576), 72):
                self.assertGreaterEqual(min(left, top), 0)
                self.assertLessEqual(right, 1024 + 1e-6)
                self.assertLessEqual(bottom, 576 + 1e-6)
                self.assertAlmostEqual((right - left) / (bottom - top), 1024 / 576, places=6)

    def test_moves_go_the_asked_way_at_an_even_pace(self):
        lefts = [box[0] for box in boxes("right", (1024, 576), 72)]
        steps = [b - a for a, b in zip(lefts, lefts[1:])]
        self.assertGreater(min(steps), 0)
        self.assertLess(max(steps) - min(steps), 1e-6)
        self.assertEqual(set(boxes("still", (1024, 576), 5)), {(0, 0, 1024, 576)})
        tops = [box[1] for box in boxes("up", (1024, 576), 5)]
        self.assertEqual(tops, sorted(tops, reverse=True))


if __name__ == "__main__":
    unittest.main()
