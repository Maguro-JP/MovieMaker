"""AI 作画のカメラの動きを、指示の言葉どおりに決めて、滑らかに動かす試験。"""
import unittest

from moviemaker.camera import DEFAULT, MOVES, boxes, plan


class PlanTests(unittest.TestCase):
    def test_camera_words_choose_the_move_and_leave_the_picture_words(self):
        for text, move, rest in (
                ("夕焼けの海。カメラが右に動く", "right", "夕焼けの海。"), ("星空、右にパンする", "right", "星空"),
                ("固定カメラで猫が寝ている", "still", "猫が寝ている"), ("カメラは固定。猫", "still", "猫"),
                ("カメラを動かさないで、猫が寝ている", "still", "猫が寝ている"),
                ("ズームアウトしながら街を映す", "out", "街を映す"), ("カメラが引いていく、山の鉄橋", "out", "山の鉄橋"),
                ("カメラが左から右にゆっくり移動する。森", "right", "森"), ("右方向にパンする。海", "right", "海"), ("カメラを左から右へパン。海", "right", "海"),
                ("カメラが上昇する。塔", "up", "塔"), ("カメラが後ろに下がる。街", "out", "街"), ("カメラの位置を固定。海", "still", "海"),
                ("カメラを上に振る。塔", "up", "塔")):
            with self.subTest(text):
                self.assertEqual(plan(text), (move, rest))

    def test_the_movement_of_the_subject_is_not_a_camera_move(self):
        for text in ("夕焼けの海", "少女が右に動く", "カメラを構えた少女", "カメラを持った人が右に歩く", "遠ざかる汽車",
                     "カメラから遠ざかる少女", "カメラに向かって走る犬"):
            with self.subTest(text):
                self.assertEqual(plan(text), (DEFAULT, text))

    def test_the_subject_in_the_same_clause_is_not_lost(self):
        for text, move, rest in (
                ("赤いマントの少女。カメラが右に動いて夕焼けの海と灯台が見える。映画風", "right", "赤いマントの少女。夕焼けの海と灯台が見える。映画風"),
                ("カメラを引いて街全体を映す", "out", "街全体を映す"), ("カメラが右に動いて左に向かって走る犬", "right", "左に向かって走る犬"),
                ("カメラが右に動きながら海を映す", "right", "海を映す"),
                ("カメラを動かさずに海を映す", "still", "海を映す"), ("固定カメラから見た海", "still", "海")):
            with self.subTest(text):
                self.assertEqual(plan(text), (move, rest))

    def test_bread_pandas_and_cameras_in_the_picture_are_kept(self):
        for text in ("皿の上にパンが並ぶ", "木の上にパンダが座る", "左にパン、右にコーヒーが置かれた朝食", "左にパン屋がある商店街",
                     "防犯カメラが右に動く", "カメラマンが左に動く", "三脚にカメラを固定する写真家", "固定カメラのある廊下",
                     "カメラを持った少年が猫に近づく", "カメラの前を右に流れる川", "少女がいる、カメラに近づく", "カメラがねこに寄る。公園",
                     "カメラがくじらに寄る。海", "カメラを下げて歩く旅人", "カメラを固定して笑う写真家", "左にパン、牛乳が並ぶ朝食", "左にコーヒー、右にパン", "朝食の机。右にパン",
                     "カメラを右に、花瓶を左に置いた机", "カメラを固定して星を撮る男", "カメラを右に動かしたいな。海", "カメラが右に動いてもぶれない。海"):
            with self.subTest(text):
                self.assertEqual(plan(text), (DEFAULT, text))

    def test_a_refused_move_is_not_made(self):
        for text, move in (("カメラは右に動かさない。海", "still"), ("右にパンしない。海", "still"), ("ズームアウトしない。海", "still"),
                           ("ズームインもズームアウトもしない。海", "still"), ("カメラは動かない。海", "still"), ("カメラの動きなし。海", "still"),
                           ("ズームインせず、カメラを右に動かす。海", "right"),
                           ("カメラを引くな。海", "still"), ("カメラは離れず。海", "still")):
            with self.subTest(text):
                self.assertEqual(plan(text), (move, "海"))

    def test_the_movement_after_a_refusal_is_kept(self):
        self.assertEqual(plan("ズームなし、右に進む、白い船"), ("still", "右に進む、白い船"))

    def test_the_opposite_move_after_a_refusal_is_made(self):
        for text, move, rest in (
                ("カメラを引かず、少女に寄る", "in", "少女に寄る"), ("カメラは離れず、灯台にゆっくり近づいていく。夜", "in", "灯台にゆっくり近づいていく。夜"),
                ("夕暮れの公園、カメラを引かないで、少女に寄って", "in", "夕暮れの公園、少女に寄って"),
                ("カメラは寄らず、灯台から離れていく", "out", "灯台から離れていく")):
            with self.subTest(text):
                self.assertEqual(plan(text), (move, rest))

    def test_the_subject_moving_after_a_refusal_does_not_move_the_camera(self):
        for text, rest in (
                ("カメラを引かず、猫が少女に寄る", "猫が少女に寄る"), ("カメラを引かず、少女に寄る猫", "少女に寄る猫"),
                ("カメラを引かず。少女に寄る", "少女に寄る"), ("カメラを動かさず、窓に近づく", "窓に近づく"),
                ("カメラを引かず、灯台から離れる", "灯台から離れる"), ("少女が走る、カメラを引かず、犬に近づく", "少女が走る、犬に近づく"),
                ("カメラを引かず、猫が歩いて、少女に寄る", "猫が歩いて、少女に寄る")):
            with self.subTest(text):
                self.assertEqual(plan(text), ("still", rest))

    def test_a_camera_move_after_the_subject_is_still_a_camera_move(self):
        # 主語と読点のあとに書いた、普通の撮り方の指示。人が持つカメラと区別できないので、いつもカメラの動きと読む
        for text, move, rest in (
                ("少女が、カメラを引いて、街の全景", "out", "少女が、街の全景"), ("少女が、カメラを引いて、夕焼け", "out", "少女が、夕焼け"),
                ("少女が、カメラを引いて、全景になる", "out", "少女が、全景になる"), ("少女が、カメラを右に動かして、海", "right", "少女が、海"),
                ("猫が、カメラを引いて、丘の上を走る", "out", "猫が、丘の上を走る"), ("少女が、カメラを上に動かして、空を見上げる", "up", "少女が、空を見上げる"),
                ("記者が、カメラを引いて、街を映す", "out", "記者が、街を映す"), ("記者が、カメラを引いて、走り出す", "out", "記者が、走り出す"),
                ("カメラを引いて、記者が走り出す", "out", "記者が走り出す"), ("少女が、カメラを動かさず、歩く", "still", "少女が、歩く"),
                ("少女が、カメラを固定して、歩く", "still", "少女が、歩く")):
            with self.subTest(text):
                self.assertEqual(plan(text), (move, rest))

    def test_long_and_repeated_words_do_not_hang(self):
        import time
        start = time.monotonic()
        for word in ("右方向に動かして左方向に動かして", "静止", "ゆっくり", "少し", "カメラが右に", "ズームアウト", "海、", "引かず、少女に寄る、カメラを"):
            plan("カメラを" + word * 300 + "海を映す")
        self.assertLess(time.monotonic() - start, 5)

    def test_the_time_grows_no_faster_than_the_text(self):
        # 句の数の 2 乗の時間が掛かると、長い文で止まる。動かす PC の速さに頼らないよう、4 倍の長さとの比で見る
        import time
        def cost(count):
            text = "".join(f"カメラを引かず、{i}番、" for i in range(count))
            best = float("inf")
            for _ in range(3):
                # Windows の時計は約 16 ミリ秒ずつしか進まないので、それより十分長くなるまで繰り返す
                start, times, spent = time.process_time(), 0, 0
                while spent < 0.2:
                    plan(text)
                    times += 1
                    spent = time.process_time() - start
                best = min(best, spent / times)
            return best
        self.assertLess(cost(4000), cost(1000) * 9)

    def test_only_the_length_left_is_not_a_picture(self):
        self.assertEqual(plan("カメラが右に動く。5秒、24fps"), ("right", "カメラが右に動く。5秒、24fps"))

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
