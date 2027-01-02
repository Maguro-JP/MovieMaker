import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import unittest
import wave
from dataclasses import replace
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from moviemaker.story import (ENGINES, Story, Shot, SAMPLE, anchors, parse_plan, direction, duration, visual,
                                  shared_design, visual_path, visual_prompt, produce, write_plan)
    from moviemaker.chat import story_command
    from moviemaker.story_view import StoryView
    from moviemaker.desktop import Editor, create_application
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QMessageBox
except ModuleNotFoundError as exc:
    if not exc.name.startswith("PySide6"):
        raise
    Story = None

from moviemaker.generate_ai import split_clauses
from moviemaker.pipeline import find_ffmpeg

try:
    FFMPEG = find_ffmpeg()
except RuntimeError:
    FFMPEG = None


def setUpModule():
    """取得済みのモデルの有無を、動かす PC に任せない（無い PC では、作成の代わりに取得の窓が出る）。"""
    for name in ("model_ready", "translator_ready", "writer_ready"):
        ready = patch(f"moviemaker.first_setup.{name}", return_value=True)
        ready.start()
        unittest.addModuleCleanup(ready.stop)


def ffmpeg(*args):
    subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-y", *map(str, args)], check=True)


def silent_worker(config, check, progress):
    """音声の AI 処理の代わりに、指定の長さの無音を書く。"""
    for item in config["items"]:
        with wave.open(item["path"], "wb") as f:
            f.setnchannels(2)
            f.setsampwidth(2)
            f.setframerate(48000)
            f.writeframes(bytes(4 * 48000 * item["seconds"]))


BRIEF = "雨の降る東京を舞台に、黒猫が路地裏を歩き、最後に少女と出会う10秒のアニメを作って。"
# 脚本のモデルの代役が返す文
WRITERS = {"まともな出力": "黒猫が濡れた路地裏を歩く | 雨だ。\n傘を差した少女が立ち止まる | だれ？",
           "舞台や人物を書かない出力": "ゆっくりと歩いていく | 静かだ。\nふと立ち止まって見上げる | あ。",
           "形式が崩れた出力": "はい、台本を書きます。\nカット1\nカット2"}


@unittest.skipUnless(Story, "Needs PySide6")
class StoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()  # Windows では、短い名前（RUNNER~1）で返ることがある
        # この PC の AI の準備の有無に、試験の結果を左右させない
        gpu = patch("moviemaker.getting_started.video_model_blocked", return_value="")
        gpu.start()
        self.addCleanup(gpu.stop)
        setup = patch("moviemaker.getting_started.needs_setup", return_value=False)
        setup.start()
        self.addCleanup(setup.stop)

    def test_script_timing(self):
        shots = parse_plan("|猫が歩く | 雨だ。|\n2. 猫が止まる｜誰だろう。", SAMPLE, 9, 2)
        self.assertEqual([s.seconds for s in shots], [5, 4])
        self.assertEqual(shots[0].fx, "雨と足音")
        self.assertEqual(shots[1].words, "誰だろう。")
        self.assertEqual(duration("１分のアニメ"), 60)
        self.assertEqual(direction("無音で字幕なし"), dict(mood="なし", voice=False, subtitles=False))
        with self.assertRaises(ValueError):
            parse_plan("", SAMPLE, 30, 6)

    def test_unusable_rows_use_requested_scene(self):
        shots = parse_plan("朝の海 | 朝です。\n短い台詞 | 遠くへ",
                           "夕暮れの海。白い灯台が光る4秒の映像。", 4, 2)
        self.assertIn("夕暮れ",shots[0].action)
        self.assertIn("灯台",shots[1].action)
        self.assertTrue(all(s.words for s in shots))

    def test_duration_adds_minutes_and_seconds(self):
        for brief, seconds in (("1分30秒の動画。犬が海で遊ぶ", 90), ("１分 ３０秒の旅", 90), ("2分半のアニメ", 150),
                               ("2分の動画", 120), ("45秒", 45), ("5分後に雨が降る10秒の動画", 10),
                               ("1分30秒後に雨が降る20秒の動画", 20), ("旅", 30),
                               ("1.5分の動画", 90), ("0.5分", 30), ("2.5分のアニメ", 150), ("１．５分の旅", 90),
                               ("一分半の動画", 90), ("四十五秒", 45), ("二分三十秒のアニメ", 150), ("二分の動画", 120),
                               ("百二十秒", 120), ("十五秒間の映像", 15), ("一分30秒", 90), ("三分間の旅", 180),
                               ("長さは四十五秒くらいで、犬が走る", 45),
                               # 「十分に」「五分五分」「三分の一」「一秒でも」は長さではない
                               ("十分に遊んだ犬", 30), ("これで十分。", 30), ("勝負は五分五分", 30), ("三分の一の確率", 30),
                               ("十秒後に光る", 30), ("一秒でも早く走る犬", 30), ("数十秒の動画", 30)):
            with self.subTest(brief):
                self.assertEqual(duration(brief), seconds)

    def test_typing_a_length_that_is_not_a_length_restores_seconds(self):
        view = self.story_window()
        def type_in(text):
            for end in range(1, len(text) + 1):
                view.brief.setPlainText(text[:end])
            return view.duration.value()
        self.assertEqual(type_in("ロボットが5分後に起動する"), 30)
        self.assertEqual(type_in("犬が走る1分の動画"), 60)
        self.assertEqual(type_in("犬が走る1分30秒の動画"), 90)
        # 長さの語句を消したら、語句を打つ前の秒数に戻す
        self.assertEqual(type_in("犬が走る"), 30)
        # 利用者が欄で決めた秒数は、長さの無い依頼文では変えない
        view.duration.setValue(45)
        self.assertEqual(type_in("猫が3分の1だけ振り向く"), 45)
        self.assertEqual(type_in("猫が歩く20秒の動画"), 20)
        view.duration.setValue(50)
        self.assertEqual(type_in("猫が歩く"), 50)
        view.saved = view.snapshot()

    def test_length_words_stay_out_of_scenes(self):
        cases = {
            "1分30秒の動画。犬が海で遊ぶ": ["犬が海で遊ぶ"],
            "2分半のアニメを作ってください。犬が海で遊ぶ": ["犬が海で遊ぶ"],
            "15秒で犬が走る動画を作って": ["犬が走る動画"],
            "3分の動画 桜": ["桜"],
            "犬が10秒間走る": ["犬が走る"],
            "長さは30秒です。犬が走る": ["犬が走る"],
            "犬が走る。15秒でお願いします": ["犬が走る"],
            "海で犬が走る動画を30秒で作って": ["海で犬が走る動画"],
            "30秒はしる犬": ["はしる犬"],
            "5分後に雨が降る": ["5分後に雨が降る"],
            "30秒の動画を作って": ["動画"],
            "30秒": ["映像"],
            "1.5分の動画。犬が海で遊ぶ": ["犬が海で遊ぶ"],
            "一分半のアニメを作って。犬が海で遊ぶ": ["犬が海で遊ぶ"],
            "犬が十分に遊ぶ": ["犬が十分に遊ぶ"],
            SAMPLE: ["雨の降る東京を舞台に", "黒猫が路地裏を歩き", "少女と出会う"],
        }
        for brief, parts in cases.items():
            with self.subTest(brief):
                self.assertEqual(anchors(brief), parts)
        # 音の指定と、つなぎの語だけの区切りは、場面にしない
        long = ("雪の積もった北国の小さな駅が舞台。駅員のケンジが朝のホームで雪かきをしている。"
                "その後、ユキは手を振って町へ歩いていき、最後にケンジが空を見上げると雪がやんで朝日が差す。"
                "長さは45秒くらいで、軽快な音楽を付けて、字幕は不要。")
        self.assertEqual(anchors(long), ["雪の積もった北国の小さな駅が舞台", "駅員のケンジが朝のホームで雪かきをしている",
                                         "ユキは手を振って町へ歩いていき", "ケンジが空を見上げると雪がやんで朝日が差す"])
        self.assertEqual(anchors("音楽室で少女がピアノを弾く。そして、窓の外で雪が降る"),
                         ["音楽室で少女がピアノを弾く", "窓の外で雪が降る"])
        for shot in parse_plan("承知しました。", "1分30秒の動画。犬が海で遊ぶ", 90, 18):
            self.assertNotRegex(shot.action + shot.words, r"秒|分|動画")
        shots = parse_plan("15秒で犬が走る | 15秒で犬が走る\n1分の動画、犬が座る | あと5分だよ",
                           "15秒で犬が走る動画を作って", 15, 2)
        self.assertEqual([(s.action, s.words) for s in shots],
                         [("犬が走る", "犬が走る"), ("犬が座る", "あと5分だよ")])

    def test_numbers_in_lines_are_kept(self):
        """依頼文の長さと同じ数字でも、台詞や場面の中の数字は消さない。消すのは依頼文の写しだけ。"""
        cases = (
            ("10秒の動画。ロケットの発射", "カウントダウンが進む | あと10秒で発射！", ("カウントダウンが進む", "あと10秒で発射！")),
            ("30秒の動画。走る少年", "少年が走る | 30秒しかない！", ("少年が走る", "30秒しかない！")),
            ("1分30秒の動画。待つ犬", "犬が待つ | もう1分30秒たった", ("犬が待つ", "もう1分30秒たった")),
            ("60秒の動画。爆弾", "時計が進む | 残り60秒！", ("時計が進む", "残り60秒！")),
            ("5秒の動画。発射", "ロケットが揺れる | あと5秒", ("ロケットが揺れる", "あと5秒")),
            ("30秒の動画。時計", "時計が30秒を指す | 静かだ", ("時計が30秒を指す", "静かだ")),
            ("1分の動画。少年", "少年が1分走る | 速い", ("少年が1分走る", "速い")),
            # 依頼文をそのまま返した行からは、長さを除く。前後に「。」を残さない
            ("1分30秒の動画。犬が海で遊ぶ", "1分30秒の動画。犬が海で遊ぶ | 犬が海で遊ぶ", ("犬が海で遊ぶ", "犬が海で遊ぶ")),
            ("犬が海で遊ぶ。1分30秒の動画。夕方まで", "犬が海で遊ぶ。1分30秒の動画。夕方まで | わん", ("犬が海で遊ぶ。夕方まで", "わん")),
            ("犬が10秒間走る", "犬が10秒間走る | 犬が10秒間走る", ("犬が走る", "犬が走る")),
            ("30秒の動画。犬", "犬が歩く | 30秒", ("犬が歩く", "")),
        )
        for brief, answer, expected in cases:
            with self.subTest(answer):
                shot = parse_plan(answer, brief, 20, 2)[0]
                self.assertEqual((shot.action, shot.words), expected)

    def test_scenes_with_seconds_in_the_story_are_kept(self):
        """「あと10秒の命」のような、動画の長さではない秒数のある場面は捨てない。長さだけの行は、場面にしない。"""
        cases = (("あと10秒の命と知った少年が走る話", "あと10秒の命と知った少年が走る"),
                 ("砂時計を見つめる少女", "30秒の砂時計が机で光る"),
                 ("短距離走の選手", "選手が10秒の壁を破って両手を上げる"),
                 ("爆弾を止める刑事", "残り5秒のタイマーを刑事が見つめる"),
                 ("侍の静かな決闘", "3秒の沈黙のあと、侍が刀を抜く"),
                 ("20秒の動画。電話を待つ女", "女が5秒の着信に気づいて振り向く"))
        for brief, action in cases:
            with self.subTest(action):
                shots = parse_plan(f"{action} | 行くぞ\n空を見上げる | 静かだ", brief, 10, 2)
                self.assertEqual([(s.action, s.words) for s in shots], [(action, "行くぞ"), ("空を見上げる", "静かだ")])
        for line in ("5秒のカット", "各5秒の場面", "30秒のアニメ", "10秒の短い映像", "5秒の長さ", "合計30秒の台本",
                     "5秒の導入", "合計20秒の構成", "5秒のショット", "30秒のストーリー", "10秒のクリップ", "10秒のタイトル",
                     "20秒の予告編", "20秒の縦型ショート", "犬が走る5秒の導入", "10秒のタイトルが出る", "犬が走る5秒の導入です"):
            with self.subTest(line):
                shots = parse_plan(f"{line} | 台本\n犬が走る | わん\n犬が眠る | すう", "犬の一日", 10, 2)
                self.assertEqual([s.action for s in shots], ["犬が走る", "犬が眠る"])

    def test_rows_without_words_are_kept(self):
        shots = parse_plan("| 犬が海で遊ぶ | |\n2. 犬が砂浜で眠る |", "犬の一日", 10, 2)
        self.assertEqual([(s.action, s.words) for s in shots], [("犬が海で遊ぶ", ""), ("犬が砂浜で眠る", "")])

    def test_revision_does_not_leak_instructions(self):
        def revise(answer, words, note="猫を白くして"):
            brief = f"この一場面のみを修正。元の映像：夜の路地を黒猫が歩く。修正内容：{note}。台詞：{words}"
            shot = parse_plan(answer, brief, 5, 1)[0]
            return shot.action, shot.words
        new = "夜の路地を白い猫が歩く"
        long = "これは五秒の場面には長すぎるけれど利用者が自分で書いた大切な台詞なので残す"
        self.assertEqual(revise(new + " |", ""), (new, ""))
        self.assertEqual(revise(new + " |", "静かな夜"), (new, "静かな夜"))
        self.assertEqual(revise(new + " |", long), (new, long))
        self.assertEqual(revise(new + " | あと5分だ", "あと5分だ"), (new, "あと5分だ"))
        self.assertEqual(revise(new + " | 修正内容：猫を白くして", "静かな夜"), (new, "静かな夜"))
        # 使える行が無いときは、待たせたあとで断らず、元の映像に修正内容をつないだ案を出す。台詞は元のまま。
        for answer in ("承知しました。", "朝の路地を白い猫が歩く | おはよう",
                       "この一場面のみを修正 | 夜", "元の映像：夜の路地 | 夜"):
            with self.subTest(answer):
                self.assertEqual(revise(answer, "静かな夜"), ("夜の路地を黒猫が歩く。猫を白くして", "静かな夜"))
                self.assertEqual(revise(answer, ""), ("夜の路地を黒猫が歩く。猫を白くして", ""))
                self.assertEqual(revise(answer, long), ("夜の路地を黒猫が歩く。猫を白くして", long))

    def test_revision_without_usable_rows_joins_scene_and_note(self):
        """脚本のモデルが実際に返した、| の行が無い答え。"""
        cases = (
            ("犬が海で遊ぶ。遠景", "もっと明るく", "犬が海で遊ぶ",
             "画面：海の広がりが明るく見える。犬が海の上で遊ぶ。  \n2. 画面：海の上に犬がいて、天気が明るく見える。"),
            ("雨の降る東京を舞台に。遠景", "傘をさした少女を入れて", "雨の降る東京を舞台に",
             "画面：雨の降る東京の街を描写。  \n映像の描写 | 雨の降る東京の街を描写。  \n\n2. 画面：東京"),
            ("猫が寝る。クローズアップ", "猫を起こして伸びをさせる", "",
             "画面：猫が寝る。  \n映像の描写 | 短い台詞  \n猫が寝る"),
            ("白い灯台が光る。", "空を暗くして", "きれい。", "わかりました。"),
        )
        for action, note, words, answer in cases:
            with self.subTest(action):
                brief = f"この一場面のみを修正。元の映像：{action}。修正内容：{note}。台詞：{words}"
                shot, = parse_plan(answer, brief, 5, 1)
                self.assertEqual((shot.action, shot.words), (action.rstrip("。") + "。" + note, words))
                self.assertNotRegex(shot.action + shot.words, "この一場面|元の映像|修正内容|台詞：")

    def test_length_only_row_is_not_a_revision(self):
        brief = "この一場面のみを修正。元の映像：犬が走る。修正内容：もっと速く。台詞：わん"
        for answer in ("5秒の導入 | ワン", "10秒のタイトル | ワン"):
            shot, = parse_plan(answer, brief, 5, 1)
            self.assertEqual((shot.action, shot.words), ("犬が走る。もっと速く", "わん"))

    def test_revision_uses_answers_in_other_forms(self):
        """「映像 | 台詞」の形を外した答えも、元の場面と同じ述語で終わる一文で、修正内容を映していれば案に使う。"""
        dog = ("犬が海で遊ぶ。遠景", "もっと明るく", "楽しい")
        cat = ("夜の路地を黒猫が歩く", "猫を白くして", "静かな夜")
        bright = "犬が明るい海で遊ぶ"
        cases = (
            (dog, bright, bright, "楽しい"),
            (dog, f"{bright}。\n", bright, "楽しい"),
            (dog, f"映像の描写：{bright} | まぶしい", bright, "まぶしい"),
            (dog, f"映像の描写 | {bright} | まぶしい", bright, "まぶしい"),
            (dog, f"映像の描写 | {bright}。", bright, "楽しい"),
            (dog, f"映像の描写 | 短い台詞\n{bright} | まぶしい", bright, "まぶしい"),
            (dog, f"映像：{bright}", bright, "楽しい"),
            (dog, f"**修正後の映像**：{bright}", bright, "楽しい"),
            (dog, "画面：波が輝く明るい海で犬が遊ぶ。", "波が輝く明るい海で犬が遊ぶ", "楽しい"),
            (dog, f"承知しました。\n\n{bright}様子を描写。", bright, "楽しい"),
            (dog, f"犬が海で遊ぶシーンを、もっと明るい雰囲気に仕上げました。\n{bright}", bright, "楽しい"),
            (cat, "夜の路地を白い猫が歩く", "夜の路地を白い猫が歩く", "静かな夜"),
            (("少年が走る", "もっとゆっくり", ""), "少年がゆっくり走る", "少年がゆっくり走る", ""),
        )
        for (scene, note, words), answer, action, said in cases:
            with self.subTest(answer):
                brief = f"この一場面のみを修正。元の映像：{scene}。修正内容：{note}。台詞：{words}"
                shot, = parse_plan(answer, brief, 5, 1)
                self.assertEqual((shot.action, shot.words), (action, said))

    def test_revision_does_not_use_answers_that_are_not_a_scene(self):
        """断り、作業の説明、お願い、修正内容を映していない答え、台詞の混ざった行は、案にしない。"""
        dog = ("犬が海で遊ぶ。遠景", "もっと明るく", "楽しい")
        cat = ("夜の路地を黒猫が歩く", "猫を白くして", "静かな夜")
        bright = "犬が明るい海で遊ぶ"
        talk = ("犬が海で遊ぶ映像を明るくすることはできません。", "申し訳ありませんが、犬が海で遊ぶ明るい映像は作れません。",
                "犬が海で遊ぶ映像を明るくすることはできない", "犬が海で遊ぶ場面をもっと明るくしました。", "犬が海で遊ぶ場面を明るくした",
                "犬が海で遊ぶ場面を明るくしてください", "以下は犬が海で遊ぶ明るい場面の案です。", "犬が海で遊ぶ場面を、もっと明るく修正しました。",
                "犬が海で遊ぶ場面をもっと明るくする", "犬が海で遊ぶ映像を明るくするのは無理がある", "明るくしました。犬が海で遊ぶ",
                f"以下は{bright}", f"わかりました、{bright}", "明るくするなら、犬が海で遊ぶ", f"{bright}？", f"{bright}「わん」", f"{bright} - わん", f"{bright} 台詞：わん")
        cases = [(dog, head+line) for line in talk for head in ("", "画面：", "映像の描写：", "映像の描写 | ")]
        cases += [(("少女が考える", "もっと明るく", ""), "少女を明るくするのが難しいと考える"), (dog, "画面：犬が海で遊ぶ。"), (dog, "映像の描写 | 犬が海で遊ぶ。"), (dog, "明るい教室で先生が話す。"),
                  (dog, f"台詞：{bright}"), (dog, "修正内容：犬が海で遊ぶ。もっと明るく"),
                  (cat, "朝の路地を白い猫が歩く"), (cat, "猫が路地を歩く")]
        for (scene, note, words), answer in cases:
            with self.subTest(answer):
                brief = f"この一場面のみを修正。元の映像：{scene}。修正内容：{note}。台詞：{words}"
                shot, = parse_plan(answer, brief, 5, 1)
                self.assertEqual((shot.action, shot.words), (f"{scene}。{note}", words))

    def test_revision_in_the_asked_form_is_not_rewritten(self):
        for scene in ("夜の場面：犬が", "雨のシーン：犬が", "回想シーン：犬が", "画面：犬が"):
            with self.subTest(scene):
                brief = f"この一場面のみを修正。元の映像：{scene}走る。修正内容：もっと速く。台詞：わん"
                shot, = parse_plan(f"{scene}全力で走る | 急げ", brief, 5, 1)
                self.assertEqual((shot.action, shot.words), (f"{scene}全力で走る", "急げ"))

    def test_revise_button_offers_a_proposal_when_model_has_no_rows(self):
        view = self.story_window()
        view.set_rows((Shot("犬が海で遊ぶ。遠景", "犬が海で遊ぶ", 5),), refresh=False)
        asked = []
        def worker(config, check, progress):
            Path(config["output"]).write_text("画面：海の広がりが明るく見える。犬が海の上で遊ぶ。", encoding="utf8")
        def question(parent, title, text, *args):
            asked.append(text)
            return QMessageBox.StandardButton.Yes
        with patch("moviemaker.story.worker", worker), patch.object(view, "refresh_boards"), \
                patch("moviemaker.story_view.QInputDialog.getText", return_value=("もっと明るく", True)), \
                patch("moviemaker.story_view.QMessageBox.question", question):
            view.revise()
            self.wait(view)
        self.assertEqual(len(asked), 1, view.status.text())
        self.assertIn("犬が海で遊ぶ。遠景。もっと明るく", asked[0])
        shot, = view.snapshot().shots
        self.assertEqual((shot.action, shot.words), ("犬が海で遊ぶ。遠景。もっと明るく", "犬が海で遊ぶ"))
        self.assertIn("修正案を反映しました", view.status.text())
        view.saved = view.snapshot()

    def test_revise_one_scene(self):
        first = Shot("東京", "朝")
        second = Shot("大阪", "夜")
        story = Story("旅", (first,second))
        written = []
        def generate(req, filename, check, stage):
            written.append(req.prompt)
            Path(filename).write_bytes(b"fixture")
        with patch("moviemaker.story.generate", generate), patch("moviemaker.story.require_decodable_video"):
            def make(s):
                return [visual(s, item, self.folder, lambda:None, lambda _:None) for item in s.shots]
            a = make(story)
            b = make(replace(story, shots=(replace(first,words="夕方"),replace(second,action="京都"))))
            self.assertEqual(len(written),3)
            self.assertEqual(a[0],b[0])
            self.assertNotEqual(a[1],b[1])
            self.assertTrue(a[1].exists())

    def test_narration_is_checked_before_visuals(self):
        story = Story("旅", (Shot("東京", "長い台詞", 1),))
        called = []
        def worker(config, check, progress):
            called.append("音声")
            raise ValueError("場面 1 の読み上げが長すぎます。")
        with patch("moviemaker.story.worker", worker), \
                patch("moviemaker.story.visual", lambda *_: called.append("映像") or self.folder):
            with self.assertRaisesRegex(ValueError, "場面 1"):
                produce(story, self.folder, lambda: None, lambda _: None)
        self.assertEqual(called, ["音声"])

    def test_old_sped_up_narration_is_not_reused(self):
        from moviemaker.story import key
        shot = Shot("東京", "長い台詞", 1)
        (self.folder/"素材").mkdir()
        (self.folder/"素材"/f"voice-{key(shot.words, shot.fx, shot.seconds)}.wav").write_bytes(b"old")
        with patch("moviemaker.story.worker", side_effect=RuntimeError("合成")) as worker, \
                patch("moviemaker.story.visual", return_value=self.folder):
            with self.assertRaisesRegex(RuntimeError, "合成"):
                produce(Story("旅", (shot,), mood="なし"), self.folder, lambda: None, lambda _: None)
        self.assertEqual(len(worker.call_args.args[0]["items"]), 1)

    def test_story_roundtrip_and_invalid_duration(self):
        story = Story(SAMPLE,(Shot("夜"),))
        path = self.folder/"短編.story.json"
        story.save(path)
        self.assertEqual(story, Story.load(path))
        with self.assertRaises(ValueError):
            replace(story,shots=(Shot("朝", seconds=0),)).save(path)
        self.assertEqual(story, Story.load(path))

    def test_old_turbo_scene_is_preserved_without_starting_generation(self):
        # 旧モデルの脚本を開くだけで生成モデルを変更・再生成しない。
        from moviemaker.story import key, visual_prompt
        shot = Shot("海辺を歩く猫")
        for engine in ("turbo", "standard"):
            with self.subTest(engine=engine):
                saved = self.folder / f"{engine}.story.json"
                Story("test", (shot,), engine="fine").save(saved)
                saved.write_text(saved.read_text(encoding="utf8").replace('"fine"', f'"{engine}"'), encoding="utf8")
                story = Story.load(saved)
                self.assertEqual(story.engine, engine)
                with patch("moviemaker.story.generate") as generate:
                    with self.assertRaisesRegex(ValueError, "旧生成モデル"):
                        visual(story, shot, self.folder, lambda: None, lambda _: None)
                    generate.assert_not_called()
                old = key(visual_prompt(story, shot), engine, story.seed, shot.take, shot.seconds)
                self.assertNotEqual(visual_path(replace(story, engine="fine"), shot, self.folder).name, f"scene-{old}.mp4")
        # 作り方が変わっていない方式の場面は、今までの名前のまま再利用する。
        story = Story("test", (shot,), engine="wan14i")
        old = key(visual_prompt(story, shot), story.engine, story.seed, shot.take, shot.seconds)
        self.assertEqual(visual_path(story, shot, self.folder).name, f"scene-{old}.mp4")

    def test_reference_shot(self):
        from moviemaker.ai_movie import frame_count
        self.assertEqual(frame_count("wan14i", 5), 81)
        ref = self.folder / "資料.png"
        shot = Shot("横を向いて微笑む")
        story = Story("test", (shot,), engine="wan14i", reference=str(ref))
        with self.assertRaisesRegex(ValueError, "資料絵"):
            visual(story, shot, self.folder, lambda: None, print)
        ref.write_bytes(b"first")
        path = visual_path(story, shot, self.folder)
        ref.write_bytes(b"second")
        self.assertNotEqual(path, visual_path(story, shot, self.folder))
        with patch("moviemaker.story.generate", side_effect=RuntimeError("worker")) as gen:
            with self.assertRaisesRegex(RuntimeError, "worker"):
                visual(story, shot, self.folder, lambda: None, print)
            req = gen.call_args.args[0]
            self.assertEqual((req.engine, req.reference), ("wan14i", str(ref.resolve())))
        dest = self.folder / "test.story.json"
        story.save(dest)
        self.assertEqual(Story.load(dest), story)

    def test_first_download_size_of_the_script_model_comes_from_its_definition(self):
        from moviemaker import chat_worker
        from moviemaker.video_model_store import format_size
        d = StoryView(None)
        self.addCleanup(d.deleteLater)
        self.assertIn(f"AI 脚本の初回は約 {format_size(chat_worker.DEFAULT_BYTES)} を取得します。", d.status.text())
        self.assertIn("約 1.5 GB", d.status.text())
        with patch.object(chat_worker, "DEFAULT_BYTES", 2_600_000_000):
            other = StoryView(None)
            self.addCleanup(other.deleteLater)
            self.assertIn("約 2.6 GB", other.status.text())

    def test_the_drawing_size_is_shown(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        self.enterContext(patch("moviemaker.fine_choice.missing", return_value=""))  # モデルの有無を、動かす PC に任せない
        d = StoryView(w)
        d.engine.setCurrentText(ENGINES["fine"])
        self.assertFalse(d.engine_info.isHidden())
        self.assertIn("作画 1024×576 → 出力 1280×720 に拡大", d.engine_info.text())
        d.canvas.setCurrentText("縦 9:16")
        self.assertIn("作画 576×1024 → 出力 720×1280 に拡大", d.engine_info.text())
        d.engine.setCurrentText(ENGINES["wan14i"])
        self.assertTrue(d.engine_info.isHidden())
        d.saved = d.snapshot()

    def test_editor_rows(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.brief.setPlainText("12秒の旅")
        self.assertEqual(d.duration.value(),12)
        d.set_rows([Shot("沖縄"),Shot("東京")])
        d.move_row(1)
        self.assertEqual(d.snapshot().shots[0].action, "東京")
        d.delete()
        d.add()
        self.assertEqual(d.summary.text(), "2 場面  /  10 秒")
        d.saved = d.snapshot()
        d.reject()

    def make_source(self, name, codec, size="320x180"):
        path = self.folder/name
        ffmpeg("-f", "lavfi", "-i", f"testsrc=size={size}:rate=24:duration=0.5", *codec, path)
        return path

    @unittest.skipUnless(FFMPEG, "ffmpeg が必要")
    def test_replacement_formats_can_be_exported(self):
        # 選択画面で選べる形式は、どれも最後まで書き出せる
        cases = (
            ("vp8.webm", ("-c:v", "libvpx", "-pix_fmt", "yuv420p"), "320x180"),
            ("prores.mov", ("-c:v", "prores_ks"), "320x180"),
            ("theora.mkv", ("-c:v", "libtheora", "-pix_fmt", "yuv420p"), "320x180"),
            ("h264.mp4", ("-c:v", "libx264", "-pix_fmt", "yuv420p"), "320x180"),
            ("odd.webm", ("-c:v", "libvpx", "-pix_fmt", "yuv420p"), "321x181"),
        )
        for name, codec, size in cases:
            with self.subTest(name), patch("moviemaker.story.worker", silent_worker):
                source = self.make_source(name, codec, size)
                story = Story("test", (Shot("a", seconds=1, source=str(source)),), mood="なし", voice=False)
                output = produce(story, self.folder/source.stem, lambda: None, lambda _: None)
                # 1 秒 × 24 コマ。素材は 0.5 秒なので、繰り返しも確かめる
                raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(output), "-map", "0:v:0", "-map", "0:a:0",
                                      "-f", "framecrc", "-"], capture_output=True, text=True, check=True).stdout
                frames = [line for line in raw.splitlines() if line.startswith("0,")]
                self.assertEqual(len(frames), 24)
                self.assertIn("\n1,", raw)

    @unittest.skipUnless(FFMPEG, "ffmpeg が必要")
    def test_only_formats_mp4_cannot_hold_are_converted(self):
        """mp4 に入る形式は写すだけにする。変換は場面の秒数ぶんの符号化で、大きい素材では十数秒かかる。"""
        from moviemaker.cutting import run_ffmpeg
        cases = (
            ("vp9.webm", ("-c:v", "libvpx-vp9", "-pix_fmt", "yuv420p"), "copy"),
            ("mjpeg.mov", ("-c:v", "mjpeg", "-pix_fmt", "yuvj420p"), "copy"),
            ("mpeg4.mp4", ("-c:v", "mpeg4",), "copy"),
            ("h264.mp4", ("-c:v", "libx264", "-pix_fmt", "yuv420p"), "copy"),
            ("vp8.webm", ("-c:v", "libvpx", "-pix_fmt", "yuv420p"), "libx264"),
            ("theora.mkv", ("-c:v", "libtheora", "-pix_fmt", "yuv420p"), "libx264"),
        )
        calls = []
        def spy(args, *rest):
            calls.append(args)
            return run_ffmpeg(args, *rest)
        for name, codec, expected in cases:
            calls.clear()
            with self.subTest(name), patch("moviemaker.story.worker", silent_worker), \
                    patch("moviemaker.story.run_ffmpeg", spy):
                source = self.make_source(name, codec)
                story = Story("test", (Shot("a", seconds=1, source=str(source)),), mood="なし", voice=False)
                output = produce(story, self.folder/source.stem, lambda: None, lambda _: None)
                self.assertTrue(output.is_file())
                mux, = calls
                self.assertEqual(mux[mux.index("-c:v") + 1], expected)

    @unittest.skipUnless(FFMPEG, "ffmpeg が必要")
    def test_one_pixel_replacement_can_be_exported(self):
        for name, codec, size in (("dot.mov", ("-c:v", "mjpeg", "-pix_fmt", "yuvj420p"), "1x1"),
                                  ("line.mkv", ("-c:v", "ffv1", "-level", "1"), "1x16"),  # ffmpeg 9 の ffv1 は、既定の版だと幅 1 を断る
                                  ("bar.mkv", ("-c:v", "ffv1", "-level", "1"), "16x1")):
            with self.subTest(name), patch("moviemaker.story.worker", silent_worker):
                source = self.make_source(name, codec, size)
                story = Story("test", (Shot("a", seconds=1, source=str(source)),), mood="なし", voice=False)
                self.assertTrue(produce(story, self.folder/source.stem, lambda: None, lambda _: None).is_file())

    @unittest.skipUnless(FFMPEG, "ffmpeg が必要")
    def test_replacement_without_video_stops_before_generating(self):
        audio = self.folder/"音声だけ.mp4"
        ffmpeg("-f", "lavfi", "-i", "sine=duration=0.5", "-c:a", "aac", audio)
        story = Story("test", (Shot("a", seconds=1), Shot("b", seconds=1, source=str(audio))),
                      mood="なし", voice=False)
        with patch("moviemaker.story.generate", side_effect=AssertionError("生成を始めた")), \
                patch("moviemaker.story.worker", silent_worker):
            with self.assertRaisesRegex(ValueError, "音声だけ.mp4.*映像"):
                produce(story, self.folder/"out", lambda: None, lambda _: None)

    @unittest.skipUnless(FFMPEG, "ffmpeg が必要")
    def test_pick_refuses_file_without_video(self):
        audio = self.folder/"音声だけ.mp4"
        ffmpeg("-f", "lavfi", "-i", "sine=duration=0.5", "-c:a", "aac", audio)
        video = self.make_source("vp8.webm", ("-c:v", "libvpx", "-pix_fmt", "yuv420p"))
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.set_rows([Shot("沖縄")])
        with patch("moviemaker.story_view.QFileDialog.getOpenFileName", return_value=(str(audio), "")):
            d.pick()
        self.assertEqual(d.sources[0], ("", 0))
        self.assertIn("映像", d.status.text())
        with patch("moviemaker.story_view.QFileDialog.getOpenFileName", return_value=(str(video), "")):
            d.pick()
        self.assertEqual(d.sources[0], (str(video), 0))


    def test_wan_scene_over_five_seconds_is_refused_before_work(self):
        """81 コマ（16 fps で 5 秒分）を超える場面は、引き伸ばさずに断る。"""
        (self.folder/"資料.png").write_bytes(b"ref")
        shots = (Shot("歩く"), Shot("走る", seconds=6), Shot("跳ぶ", seconds=10))
        started = AssertionError("生成が始まりました")
        for engine in ("wan14i", "h3"):
            with self.subTest(engine=engine), patch("moviemaker.story.generate", side_effect=started) as gen:
                story = Story("旅", shots, engine=engine, reference=str(self.folder/"資料.png"))
                with self.assertRaisesRegex(ValueError, "場面 2、3 .*5 秒まで"):
                    produce(story, self.folder/"out", lambda: None, lambda _: None)
                with self.assertRaisesRegex(ValueError, "場面 2 .*5 秒まで"):
                    produce(story, self.folder/"out", lambda: None, lambda _: None, selected=1)
                gen.assert_not_called()
                # 以前に保存した長い場面の脚本は、直せるように開ける
                path = self.folder/f"{engine}.story.json"
                story.save(path)
                self.assertEqual(Story.load(path), story)

    def test_scene_length_limit_keeps_allowed_scenes(self):
        source = self.folder/"素材.mp4"
        source.write_bytes(b"fixture")
        def generate(req, filename, check, stage):
            Path(filename).write_bytes(b"fixture")
        with patch("moviemaker.story.generate", generate), patch("moviemaker.story.require_decodable_video"), \
                patch("moviemaker.story.source_codec", return_value="h264"):
            for engine, shot in (("wan14i", Shot("歩く")), ("fine", Shot("歩く", seconds=10)),
                                 ("wan14i", Shot("歩く", seconds=10, source=str(source)))):
                with self.subTest(engine=engine, seconds=shot.seconds):
                    # 長い場面がほかにあっても、選んだ場面だけを作れる
                    story = Story("旅", (shot, Shot("走る", seconds=8)), engine=engine)
                    self.assertTrue(produce(story, self.folder, lambda: None, lambda _: None, selected=0).is_file())

    @unittest.skipUnless(FFMPEG, "ffmpeg が必要")
    def test_finished_long_scenes_can_be_exported_again(self):
        """映像が素材に残っている場面は作り直さないので、上限より長くても書き出せる。"""
        started = AssertionError("生成が始まりました")
        for engine in ("wan14i", "h3"):
            folder = self.folder/engine
            folder.mkdir()
            (folder/"資料.png").write_bytes(b"ref")
            story = Story("旅", (Shot("歩く", "行こう", seconds=8), Shot("走る", seconds=5)), engine=engine,
                          reference="資料.png", mood="なし", voice=False)
            made = [visual_path(story, shot, folder) for shot in story.shots]
            for shot, path in zip(story.shots, made):
                path.parent.mkdir(exist_ok=True)
                ffmpeg("-f", "lavfi", "-i", f"color=blue:s=64x64:r=24:d={shot.seconds}", "-pix_fmt", "yuv420p", path)
            with self.subTest(engine=engine), patch("moviemaker.story.generate", side_effect=started) as gen, \
                    patch("moviemaker.story.worker", silent_worker):
                # 字幕・つなぎだけを変えた書き出し直し
                for changed in (story, replace(story, subtitles=False), replace(story, join="クロスフェード")):
                    output = produce(changed, folder, lambda: None, lambda _: None)
                    self.assertTrue(output.is_file())
                # 「この場面を生成」は、作成済みの映像をそのまま返す
                self.assertEqual(produce(story, folder, lambda: None, lambda _: None, selected=0), made[0].resolve())
                # 映像がまだ無い長い場面（テイクを替えた場面）は、作り始める前に断る
                retake = replace(story, shots=(replace(story.shots[0], take=1), story.shots[1]))
                for selected in (None, 0):
                    with self.assertRaisesRegex(ValueError, "場面 1 .*5 秒まで"):
                        produce(retake, folder, lambda: None, lambda _: None, selected=selected)
                gen.assert_not_called()

    def test_plan_splits_scenes_to_fit_engine(self):
        def worker(config, check, progress):
            Path(config["output"]).write_text("港を船が進む | 朝です", encoding="utf8")
        with patch("moviemaker.story.worker", side_effect=worker) as run:
            def lengths(seconds, engine):
                return [s.seconds for s in write_plan("港を船が進む", seconds, lambda: None, lambda _: None, engine=engine)]
            for seconds in range(3, 151):
                plan = lengths(seconds, "wan14i")
                self.assertEqual((sum(plan), max(plan) <= 5, len(plan) <= 30), (seconds, True, True))
            self.assertEqual(lengths(12, "fine"), [6, 6])
            run.reset_mock()
            with self.assertRaisesRegex(ValueError, "150 秒まで"):
                lengths(151, "wan14i")
            run.assert_not_called()

    def test_view_limits_scene_length_by_engine(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.set_rows([Shot("沖縄"), Shot("東京", seconds=8), Shot("京都", seconds=8, source="a.mp4")], refresh=False)
        def limits():
            return [d.table.cellWidget(i, 3).maximum() for i in range(3)]
        self.assertEqual(limits(), [10, 10, 10])
        d.engine.setCurrentText(ENGINES["wan14i"])
        # 入力済みの秒数は、黙って縮めない
        self.assertEqual(limits(), [5, 8, 10])
        self.assertEqual([s.seconds for s in d.snapshot().shots], [5, 8, 8])
        with self.assertRaisesRegex(ValueError, "1〜5"):
            story_command(d, "1場面目を6秒")
        with patch.object(d, "refresh_boards"), patch("moviemaker.story_view.source_codec", return_value="h264"), \
                patch("moviemaker.story_view.QFileDialog.getOpenFileName", return_value=("b.mp4", "")):
            d.table.setCurrentCell(0, 1)
            d.pick()
        self.assertEqual(limits(), [10, 8, 10])
        d.engine.setCurrentText(ENGINES["fine"])
        self.assertEqual(limits(), [10, 10, 10])
        d.saved = d.snapshot()
        d.reject()


    def test_view_tells_the_scene_length_limit_when_the_engine_changes(self):
        from PySide6.QtGui import QImage
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.set_rows([Shot("沖縄"), Shot("東京", seconds=8), Shot("京都", seconds=8, source="a.mp4")], refresh=False)
        box = d.table.cellWidget(1, 3)
        self.assertEqual(box.toolTip(), "")
        d.engine.setCurrentText(ENGINES["wan14i"])
        # 替えたその場で、どの場面が、なぜ作れないか、次に何をすればよいかを知らせる
        self.assertRegex(d.status.text(), f"場面 2 が長すぎます。{re.escape(ENGINES['wan14i'])} の場面は 5 秒までです。.*短くするか、場面を分けて")
        self.assertIn("5 秒まで", box.toolTip())
        self.assertEqual(d.table.cellWidget(2, 3).toolTip(), "")
        # 上限以下に直したら、長い秒数をまた入れられないようにする
        box.setValue(7)
        self.assertEqual(box.maximum(), 7)
        box.setValue(5)
        self.assertEqual(box.maximum(), 5)
        box.setValue(8)
        self.assertEqual(box.value(), 5)
        with self.assertRaisesRegex(ValueError, f"{re.escape(ENGINES['wan14i'])} の場面は 5 秒までです。.*1〜5 秒"):
            story_command(d, "2場面目を8秒")
        self.assertEqual(story_command(d, "2場面目を4秒"), "2場面目を更新しました。")
        # 上限を超える場面が無ければ、状況の文を変えない
        d.engine.setCurrentText(ENGINES["fine"])
        d.status.setText("前の文")
        d.engine.setCurrentText(ENGINES["wan14i"])
        self.assertEqual(d.status.text(), "前の文")
        # 資料絵を選んで生成方式が替わるときも知らせる
        d.engine.setCurrentText(ENGINES["fine"])
        d.table.cellWidget(0, 3).setValue(9)
        QImage(8, 8, QImage.Format.Format_RGB32).save(str(self.folder/"資料.png"))
        d.set_reference(str(self.folder/"資料.png"))
        self.assertEqual(d.engine.currentText(), ENGINES["wan14i"])
        self.assertRegex(d.status.text(), f"場面 1 が長すぎます。{re.escape(ENGINES['wan14i'])} の場面は 5 秒までです。")
        d.saved = d.snapshot()
        d.reject()

    def test_opening_a_story_does_not_warn_about_the_previous_rows(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.set_rows([Shot("東京", seconds=8)], refresh=False)
        d.saved = d.snapshot()
        Story("旅", (Shot("歩く", seconds=4),), engine="wan14i").save(self.folder/"旅.story.json")
        d.status.setText("")
        with patch.object(d, "refresh_boards"):
            d.open_file(str(self.folder/"旅.story.json"))
        self.assertEqual(d.status.text(), "")
        d.reject()

    def test_view_refuses_a_too_long_plan_before_asking(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.set_rows([Shot("沖縄")], refresh=False)
        d.engine.setCurrentText(ENGINES["wan14i"])
        d.brief.setPlainText("港を船が進む")
        d.duration.setValue(160)
        with patch("moviemaker.story_view.QMessageBox.question") as ask, patch.object(d, "run") as run, \
                patch.object(d, "choose_path") as where:
            for auto in (False, True):
                d.status.setText("")
                d.plan(auto)
                self.assertIn("150 秒までです", d.status.text())
            ask.assert_not_called()
            where.assert_not_called()
            run.assert_not_called()
        d.saved = d.snapshot()
        d.reject()

    def test_view_plan_splits_scenes_for_the_selected_engine(self):
        from types import SimpleNamespace
        from PySide6.QtWidgets import QMessageBox
        def worker(config, check, progress):
            Path(config["output"]).write_text("港を船が進む | 朝です", encoding="utf8")
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.brief.setPlainText("港を船が進む")
        d.duration.setValue(12)
        job = SimpleNamespace(check=lambda: None, message=SimpleNamespace(emit=lambda *_: None))
        with patch("moviemaker.story.worker", side_effect=worker), patch.object(d, "refresh_boards"), \
                patch.object(d, "run", side_effect=lambda fn, done: done(fn(job))), \
                patch("moviemaker.story_view.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            for engine, expected in (("wan14i", [4, 4, 4]), ("h3", [4, 4, 4]), ("fine", [6, 6])):
                with self.subTest(engine=engine):
                    d.engine.setCurrentText(ENGINES[engine])
                    d.plan()
                    self.assertEqual([s.seconds for s in d.snapshot().shots], expected)
        d.saved = d.snapshot()
        d.reject()

    def short_story(self):
        """差し替え素材 1 つだけの、AI を使わずに書き出せる 1 秒の脚本。"""
        from moviemaker.pipeline import find_ffmpeg
        subprocess.run([find_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "color=blue:s=64x64:r=24:d=1",
                        "-pix_fmt", "yuv420p", str(self.folder/"元.mp4")], check=True)
        def silence(config, check, progress):
            for item in config["items"]:
                with wave.open(item["path"], "wb") as sound:
                    sound.setparams((1, 2, 48000, 0, "NONE", ""))
                    sound.writeframes(bytes(96000 * item["seconds"]))
        mock = patch("moviemaker.story.worker", silence)
        mock.start()
        self.addCleanup(mock.stop)
        return Story("青い画面", (Shot("青", seconds=1, source="元.mp4"),), mood="なし", voice=False)

    def works(self):
        return sorted(p.name for p in self.folder.glob("作品-*"))

    def test_cancelled_export_leaves_no_project_files(self):
        story = self.short_story()
        stopped = []
        def progress(text):
            if text.startswith("クリップ"):
                stopped.append(text)
        def check():
            if stopped:
                raise InterruptedError("中止")
        with self.assertRaisesRegex(InterruptedError, "中止"):
            produce(story, self.folder, check, progress)
        self.assertTrue(stopped)
        self.assertEqual(self.works(), [])
        output = produce(story, self.folder, lambda: None, lambda _: None)
        self.assertEqual(output.name, "作品-01.mp4")
        self.assertEqual(self.works(), ["作品-01.movie.json", "作品-01.mp4", "作品-01.story.json"])

    def story_window(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        return StoryView(w)

    def wait(self, view):
        limit = time.monotonic() + 60
        while view.job and time.monotonic() < limit:
            self.app.processEvents()
            time.sleep(.01)
        self.assertIsNone(view.job)

    def open_story(self, path):
        view = self.story_window()
        view.open_file(path)
        self.wait(view)  # 絵コンテの読み込み
        return view

    def export(self, view):
        view.start_render()
        self.wait(view)

    def test_movie_made_before_an_edit_is_not_opened_as_the_present_one(self):
        # 書き出したあとに直したら、変える前の動画だと伝えて、開くかどうかを聞く。
        path = self.folder/"短編.story.json"
        self.short_story().save(path)
        view = self.open_story(path)
        self.export(view)
        yes, no = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
        with patch.object(view, "play_video") as play, patch.object(QMessageBox, "question", return_value=no) as ask, \
                patch("moviemaker.studio.Studio") as studio:
            view.play.click()
            play.assert_called_once_with(view.output)
            ask.assert_not_called()
            play.reset_mock()
            before = view.table.item(0, 2).text()
            view.table.item(0, 2).setText("別の台詞です")
            view.play.click()
            view.edit.click()
            self.assertEqual(ask.call_count, 2)
            self.assertIn("変えた内容は入っていません", ask.call_args.args[2])
            play.assert_not_called()
            studio.assert_not_called()
            ask.return_value = yes
            view.play.click()
            play.assert_called_once_with(view.output)
            # 元の内容に戻したら、聞かない
            ask.reset_mock()
            view.table.item(0, 2).setText(before)
            view.play.click()
            ask.assert_not_called()
            # 内容を変えずに別のフォルダーに保存しても、聞かない
            (self.folder/"別の場所").mkdir()
            with patch.object(view, "choose_path", return_value=self.folder/"別の場所"/"短編.story.json"):
                self.assertTrue(view.save(copy=True))
            view.play.click()
            ask.assert_not_called()

    def test_reopened_story_finds_its_latest_movie(self):
        path = self.folder/"短編.story.json"
        self.short_story().save(path)
        view = self.open_story(path)
        self.assertIsNone(view.output)
        self.export(view)
        self.export(view)
        self.assertEqual(view.output, self.folder/"作品-02.mp4", view.status.text())

        def reopen(name=path):
            other = self.open_story(name)
            self.assertEqual(other.play.isEnabled(), other.output is not None)
            self.assertEqual(other.edit.isEnabled(), other.output is not None)
            return other.output
        self.assertEqual(reopen(), self.folder/"作品-02.mp4")
        # 書き出した脚本は、前の版でも開ける形のままにする（知らない項目があると、前の版は開けない）
        saved = json.loads(path.read_text(encoding="utf8"))
        self.assertEqual(list(saved), ["story_version", "brief", "shots", "style", "cast", "mood", "engine", "seed",
                                       "voice", "subtitles", "reference", "join", "canvas", "anchor"])
        # 完成動画の名前が入った脚本も開ける。名前は使わず、内容が同じ写しの動画を出す
        named = self.folder/"名前入り.story.json"
        named.write_text(json.dumps({**saved, "output": "作品-01.mp4"}, ensure_ascii=False), encoding="utf8")
        self.assertEqual(reopen(named), self.folder/"作品-02.mp4")
        # 書き出したあとに脚本を直して保存したら、直す前の内容の動画を完成版として出さない
        style = view.style.text()
        view.style.setText("水彩")
        self.assertTrue(view.save())
        self.assertIsNone(reopen())
        # 直した脚本を書き出せば、その動画が完成版になる
        edited = self.open_story(path)
        self.export(edited)
        self.assertEqual(reopen(), self.folder/"作品-03.mp4")
        # 元の内容に戻して保存すれば、その内容で書き出した動画が完成版になる
        view.style.setText(style)
        self.assertTrue(view.save())
        self.assertEqual(reopen(), self.folder/"作品-02.mp4")
        # 同じフォルダーにある別の脚本には、ほかの脚本の動画を出さない
        other = self.folder/"別.story.json"
        replace(Story.load(path), brief="別の話").save(other)
        self.assertIsNone(reopen(other))
        # 動画が無くなっていれば、押せないままにする
        for name in ("作品-01.mp4", "作品-02.mp4", "作品-03.mp4"):
            (self.folder/name).unlink()
        self.assertIsNone(reopen())

    def test_reopened_story_without_record_uses_matching_copy(self):
        story = self.short_story()
        path = self.folder/"短編.story.json"
        story.save(path)
        produce(story, self.folder, lambda: None, lambda _: None)
        latest = produce(story, self.folder, lambda: None, lambda _: None)
        produce(replace(story, brief="別の話"), self.folder, lambda: None, lambda _: None)
        (self.folder/"作品-09.story.json").write_text("壊れた脚本", encoding="utf8")
        view = self.open_story(path)
        self.assertEqual(view.output, latest)

    def test_export_tells_which_scenes_are_silent(self):
        """読み上げられない台詞を無音にしたことを、書き出しの終わりの文にも出す。作り直さない音声でも同じ。"""
        story = replace(self.short_story(), shots=(Shot("青", "……", 1, source="元.mp4"), Shot("青", "おはよう", 1, source="元.mp4"),
                                                   Shot("青", "！？", 1, source="元.mp4")), voice=True)
        def worker(config, check, progress):
            for item in config["items"]:
                with wave.open(item["path"], "wb") as sound:
                    sound.setparams((1, 2, 48000, 0, "NONE", ""))
                    sound.writeframes(bytes(96000 * item["seconds"]))
                if item["voice"] and not item["voice"].strip("…！？"):
                    Path(item["path"]).with_suffix(".silent").touch()
        path = self.folder/"短編.story.json"
        story.save(path)
        view = self.open_story(path)
        with patch("moviemaker.story.worker", worker):
            self.export(view)
            self.assertIn("書き出しました。場面 1、3 の台詞は読み上げられないため、無音です。", view.status.text())
            self.export(view)
            self.assertIn("場面 1、3 の台詞は読み上げられないため、無音です。", view.status.text())
            # 読み上げを使わない書き出しと、読める台詞だけの書き出しには、添えない
            view.voice.setChecked(False)
            self.export(view)
            self.assertNotIn("無音", view.status.text())
            self.assertIn("書き出しました。", view.status.text())

    def plan(self, view, brief, answer, auto=False):
        """「AI で脚本を作成」（auto なら「依頼から一括制作」）を、脚本のモデルの代役で動かす。"""
        def worker(config, check, progress):
            Path(config["output"]).write_text(answer, encoding="utf8")
        view.brief.setPlainText(brief)
        yes = QMessageBox.StandardButton.Yes
        with patch("moviemaker.story.worker", worker), patch.object(view, "refresh_boards"), \
                patch("moviemaker.story_view.QMessageBox.question", return_value=yes):
            view.plan(auto)
            self.wait(view)
        return view.snapshot()

    def shared_words(self, story):
        """各場面の指示のうち、場面の文のあとに付く共通の部分。"""
        return [visual_prompt(story, shot).removeprefix(shot.action) for shot in story.shots]

    def test_plan_carries_setting_and_cast_into_every_scene(self):
        for name, answer in WRITERS.items():
            with self.subTest(name):
                story = self.plan(self.story_window(), BRIEF, answer)
                shared = self.shared_words(story)
                self.assertEqual(len(shared), 2)
                self.assertEqual(story.cast, "黒猫、少女")
                for shot, words in zip(story.shots, shared):
                    # どの場面にも、同じ舞台が同じ言い方で入る。登場人物は、その場面に出ないと分かる者だけを外す
                    self.assertTrue(words.endswith("。雨の降る東京、アニメ調、映画風の光"), words)
                    for who in ("黒猫", "少女"):
                        self.assertTrue(who in words or who not in shot.action, (who, shot.action, words))
                path = self.folder/f"{name}.story.json"
                story.save(path)
                reopened = self.open_story(path).snapshot()
                self.assertEqual([visual_prompt(reopened, shot) for shot in reopened.shots],
                                 [visual_prompt(story, shot) for shot in story.shots])

    def test_one_step_production_renders_with_shared_words(self):
        view = self.story_window()
        rendered = []
        with patch.object(view, "choose_path", return_value=self.folder/"短編.story.json"), \
                patch.object(view, "start_render", lambda **_: rendered.append(view.snapshot())):
            self.plan(view, BRIEF, WRITERS["舞台や人物を書かない出力"], auto=True)
        self.assertEqual(len(rendered), 1)
        for shared in self.shared_words(rendered[0]):
            self.assertEqual(shared, "。黒猫、少女。雨の降る東京、アニメ調、映画風の光")

    def test_plan_keeps_what_the_user_wrote(self):
        view = self.story_window()
        story = self.plan(view, BRIEF, WRITERS["まともな出力"])
        shared = "。黒猫、少女。雨の降る東京、アニメ調、映画風の光"  # 2 人とも出る場面
        # 書き直した場面の指示は、その文のまま渡る。共通の語は 1 回だけ付く
        view.table.item(1, 1).setText("雨の降る東京で、少女が黒猫を抱き上げる")
        edited = view.snapshot()
        self.assertEqual(visual_prompt(edited, edited.shots[1]), "雨の降る東京で、少女が黒猫を抱き上げる" + shared)
        # 同じ依頼文で作り直しても、共通の語は重ならない
        again = self.plan(view, BRIEF, WRITERS["舞台や人物を書かない出力"])
        self.assertEqual((again.cast, again.style), (story.cast, story.style))
        # 依頼文を変えて作り直すと、前の依頼文の語を残さない
        sea = self.plan(view, "夕暮れの海。白い灯台が光る8秒の映像。", "灯台が光る | きれい。\n波が寄せる | 静かだ。")
        self.assertIn("夕暮れの海", sea.style)
        self.assertIn("白い灯台", sea.cast)
        self.assertNotRegex(sea.cast + sea.style, "黒猫|少女|東京")
        # 開き直した脚本でも、前の依頼文の語を残さない
        path = self.folder/"海.story.json"
        sea.save(path)
        reopened = self.open_story(path)
        city = self.plan(reopened, BRIEF, WRITERS["形式が崩れた出力"])
        self.assertEqual((city.cast, city.style), (story.cast, story.style))
        # 利用者が書いた欄は、作り直しても変えない
        view.cast.setText("青い目の白猫")
        view.style.setText("水彩画")
        kept = self.plan(view, BRIEF, WRITERS["まともな出力"])
        self.assertEqual((kept.cast, kept.style), ("青い目の白猫", "水彩画"))

    def test_shared_words_come_from_the_brief(self):
        """登場人物と舞台は、脚本のモデルの出力ではなく、依頼文から決まった形で取り出す。"""
        for brief, cast, style in (
                (SAMPLE, "黒猫、少女", "雨の降る東京、幻想的な雰囲気、アニメ調、映画風の光"),
                ("夕暮れの海。白い灯台が光る4秒の映像。", "白い灯台", "夕暮れの海、映画風の光"),
                ("森の中で赤いずきんの少女が狼と出会う20秒の絵本風アニメ", "少女、狼", "森の中、絵本風、アニメ調、映画風の光"),
                ("冬の朝、駅のホームで高校生の二人が電車を待つ。雪が降り始める。", "高校生の二人", "冬の朝、駅のホーム、映画風の光"),
                ("宇宙飛行士が月面を歩き、地球を見上げる15秒の動画。実写風で。", "宇宙飛行士", "月面、実写風、映画風の光"),
                ("舞台は江戸の城下町。侍が橋を渡り、団子屋で休む12秒の動画", "侍", "江戸の城下町、映画風の光"),
                # 場面ごとに場所や時刻が変わる依頼文では、場所と時刻を共通にしない
                ("朝の駅で少年が出発し、夜の海で少女と出会う", "少年、少女", "映画風の光"),
                ("朝の公園、昼の海、夜の街", "", "映画風の光"),
                # 手段、様子、擬音、送り仮名、風景は、人物や舞台や画風ではない
                ("歩きながら空を見上げる。キラキラと星が光る。", "", "映画風の光"),
                ("田園風景の中を自転車で走る。水位が上がる。笑顔で手を振る。", "水位", "映画風の光"),
                ("30秒のアニメ", "", "アニメ調、映画風の光"),
                ("A black cat walks", "", "映画風の光")):
            with self.subTest(brief):
                self.assertEqual(shared_design(brief), (cast, style))
                # 英訳は句ごとなので、足す句を短く保つ
                self.assertLessEqual(max(map(len, split_clauses(cast + "、" + style))), 16)
