"""指示の文を、長さ・画面の比・頼む言い方・カメラと、絵の内容に切り分ける所の試験。翻訳モデルは使わない。"""
import time
import unittest
from pathlib import Path

from moviemaker import generate_ai
from moviemaker.camera import plan
from moviemaker.chat_video import added_length, output_fps, require_picture, video_prompt

SAMPLES = Path(__file__).resolve().parent / "tools" / "mt_eval" / "reading.tsv"


def samples():
    for line in SAMPLES.read_text(encoding="utf8").splitlines():
        if line.strip() and not line.startswith("#"):
            yield line.split("\t")


def units(text):
    return [source for source, _ in generate_ai.translation_units(text)]


class SampleTest(unittest.TestCase):
    """普通の人が書きそうな指示の一覧（tools/mt_eval/reading.tsv）を、作成と同じ順（秒数、カメラ、訳す文）で読む。"""

    def test_every_sample_is_read_as_written(self):
        rows = list(samples())
        self.assertGreaterEqual(len(rows), 300)
        for text, seconds, camera, content in rows:
            with self.subTest(text):
                read, prompt = video_prompt(text, 9999, None, fit=True)
                move, rest = plan(prompt)
                self.assertEqual(read, None if seconds == "-" else max(1, round(float(seconds))))
                self.assertEqual(move, camera)
                self.assertEqual(" / ".join(units(rest)), content)

    def test_samples_without_a_length_start_with_the_usual_length(self):
        """長さを頼んでいない文を、「1〜5秒で指定してください」と断らない。"""
        for text, seconds, _, _ in samples():
            if seconds == "-":
                with self.subTest(text):
                    self.assertEqual(video_prompt(text, 5)[0], 4)


class NamesTest(unittest.TestCase):
    def test_a_pattern_is_not_replaced_by_another_of_the_same_name(self):
        """長いファイルの後ろで同じ名前を使うと、前の決まりが黙って別の物に替わり、指示の読み方が変わる。"""
        import ast
        from pathlib import Path
        for path in sorted((Path(__file__).parent / "moviemaker").glob("*.py")):
            seen = set()
            for line in ast.parse(path.read_text(encoding="utf-8")).body:
                if isinstance(line, ast.Assign):
                    names = {target.id for target in line.targets if isinstance(target, ast.Name)}
                    # 自分の元の値から作り直すのは、置き換えではない
                    names -= {part.id for part in ast.walk(line.value) if isinstance(part, ast.Name)}
                else:
                    names = {line.name} if isinstance(line, (ast.FunctionDef, ast.ClassDef)) else set()
                with self.subTest(path.name, line=getattr(line, "lineno", 0)):
                    self.assertFalse(names & seen)
                seen |= names


class LengthTest(unittest.TestCase):
    def test_change_for_remaking_reads_the_same_spellings(self):
        """「再生成」に足した長さも、初めの依頼と同じ書き方を読む。"""
        for text, expected in (("五秒", (5, "")), ("もっと明るく 5 seconds", (5, "もっと明るく")), ("もっと速く 5s", (5, "もっと速く")),
                               ("もっとゆっくり、五秒", (5, "もっとゆっくり")), ("五秒。夜にして", (5, "夜にして")), ("三秒で", (3, ""))):
            with self.subTest(text):
                self.assertEqual(added_length(text, 10), expected)
        for text in ("1分", "もっと明るく 1分", "1分30秒", "夜にして。1分", "1分で作って", "1分。夜にして", "百二十秒"):
            with self.subTest(text), self.assertRaises(ValueError) as caught:
                added_length(text, 10)
            self.assertEqual(str(caught.exception), "この方式は1〜10秒で指定してください。")
        for text in ("お湯を入れて 3分", "制限時間は 5分", "駅から徒歩5分", "1分後に振り向く", "5 seconds later", "最後の 五秒", "看板に 5 min", "五秒ごとに光る",
                     "二、三秒", "もっと明るく 二、三秒", "お湯を入れて。3分"):
            with self.subTest(text):
                self.assertEqual(added_length(text, 10), (None, text))

    def test_minutes_and_other_spellings_are_not_made_with_another_length(self):
        """「1分3秒」を 3 秒、「1分」や「8 seconds」を既定の 4 秒で作り始めず、作れない長さとして断る。"""
        for text in ("猫が歩く 1分3秒", "猫が歩く 1分", "猫が歩く 8 seconds", "猫が歩く 八秒", "猫が歩く 二十秒", "二分三十秒の動画。猫が歩く", "猫が歩く 百二十秒", "猫が1分3秒歩く", "猫が歩く 2 min"):
            with self.subTest(text), self.assertRaises(ValueError) as caught:
                video_prompt(text, 5)
            self.assertEqual(str(caught.exception), "この方式は1〜5秒で指定してください。")
        self.assertEqual(video_prompt("猫が歩く 1分3秒", 5, fit=True)[0], 5)
        self.assertEqual(video_prompt("猫が歩く 4-5秒", 5)[0], 5)

    def test_numbers_in_the_picture_are_not_a_length(self):
        for text in ("1分後に閉まる扉", "iPhone 5s を持つ少女", "a cat walks for 2 seconds", "少女が立つ 2 seconds, then blink", "80s anime styleの街", "1分1秒を争うレース", "五分咲きの桜", "一秒ごとに色が変わるネオン"):
            with self.subTest(text):
                self.assertEqual(video_prompt(text, 5), (4, text))

    def test_rate_before_the_number_is_read(self):
        self.assertEqual(output_fps("猫が歩く fps:24"), 24)
        self.assertEqual(output_fps("猫が歩く fps: 60秒", 30), 30)


class ContentTest(unittest.TestCase):
    def test_words_of_the_picture_survive(self):
        for text in ("サッカーの試合は 3:2", "16:9のモニターが並ぶ部屋", "9:16に鳴る目覚まし時計", "[重要]と書かれた箱", "母に電話をお願いします",
                     "12時30分の駅", "30分ごとに鳴る鐘", "9秒台で走る選手", "5 seconds later と書かれた字幕", "動画を撮る観光客", "だいたい丸い石", "80s anime styleの街", "この動画を",
                     "宿題は 10秒でできる", "5秒で朝の街が夜の街に変わる", "スマホで撮った動画を", "全部で遊ぶ子供", "少女が母にお願いします"):
            with self.subTest(text):
                self.assertEqual(units(text), [text])

    def test_other_spellings_of_the_settings_are_removed(self):
        for words in ("1分三十秒", "二分三十秒の動画", "百二十秒くらい", "二〜三秒", "正方形 1:1", "16:9 60fps", "長さは最大5秒"):
            with self.subTest(words):
                self.assertEqual(units("猫が歩く " + words), ["猫が歩く"])
        self.assertEqual(units("16:9 で猫が歩く"), ["猫が歩く"])
        self.assertEqual(units("大きさを見せて、笑う少女"), ["大きさを見せて、笑う少女"])

    def test_request_alone_is_not_a_picture(self):
        for text in ("お願いします", "動画を作ってください", "16:9", "4秒 16:9でお願いします", "【4秒】"):
            with self.subTest(text):
                self.assertEqual(units(text), [])
                with self.assertRaises(ValueError):
                    require_picture(text, "turbo", marked=True)

    def test_wool_is_not_written_as_one_word(self):
        self.assertEqual(generate_ai.kana_names("子猫が毛糸玉で遊ぶ"), "子猫が毛糸の玉で遊ぶ")

    def test_initials_stay_in_one_clause(self):
        self.assertEqual(units("U.S. の街を歩く少女"), ["U.S. の街を歩く少女"])

    def test_broken_last_word_of_a_name_is_repaired_in_place(self):
        self.assertEqual(generate_ai.restore_ascii("Tokyo Station の夜", "Tokyo Stage Night"), "Tokyo Station Night")
        self.assertEqual(generate_ai.restore_ascii("Tokyo Station の夜", "Tokyo at night"), "Tokyo at night, Tokyo Station")

    def test_long_inputs_finish_quickly(self):
        size = 8000
        for part in ("1分", "1分3秒", "16:9 ", "16:9で", "4〜", "【4秒】", "【4秒", "5 seconds ", "5s ", "一二三", "長さは最大", "長さ： ",
                     "お願いします", "動画を", "fps:", "カメラ固定 ", "1", "一",
                     "5秒の動画をお願いします ", "カメラを引いて ", "9:16 ", "（1分）", "歩く少女", "見る動画を", "十分", "3 min "):
            repeated = (part * size)[:size]
            for text in (repeated, "猫" + repeated + "x", "5秒" + repeated, "猫 " + repeated + "fps", "猫 " + repeated + " seconds"):
                for read in (generate_ai.translation_units, generate_ai.written_seconds, plan, lambda t: video_prompt(t, 5, fit=True), lambda t: added_length(t, 999999)):
                    with self.subTest(part=part, start=text[:4]):
                        started = time.process_time()
                        read(text)
                        self.assertLess(time.process_time() - started, 2)


class CameraTest(unittest.TestCase):
    def test_people_with_cameras_are_kept(self):
        for text in ("カメラを止めて泣く監督", "カメラ 固定 の三脚を運ぶ男", "ズームレンズを持つ記者", "カメラが好きな少年", "カメラを引かずに歩く記者"):
            with self.subTest(text):
                self.assertEqual(plan(text), ("in", text))

    def test_refusals_in_other_words_keep_the_camera_still(self):
        for words in ("カメラは近づかないように", "カメラは止めたままで", "パンしないで", "カメラは動かさなくていいです", "ズームは不要", "カメラの動きは要りません"):
            with self.subTest(words):
                self.assertEqual(plan("海辺の灯台、" + words), ("still", "海辺の灯台"))


if __name__ == "__main__":
    unittest.main()
