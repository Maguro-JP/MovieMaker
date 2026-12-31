"""日本語の指示を英訳する前後の、モデルに依らない部分の試験。"""
import json
import math
import sys
import tempfile
import time
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from moviemaker import generate_ai, translator_model_store as model, video_model_store as store


class KanaNameTest(unittest.TestCase):
    """ひらがなの動物や乗り物は、翻訳モデルが別の物に訳すので、読める書き方に直してから渡す。"""

    def test_names_written_in_hiragana_are_rewritten(self):
        for text, fixed in (("りすが木の実を食べる", "リスが木の実を食べる"), ("ねこといぬが遊ぶ", "猫と犬が遊ぶ"),
                            ("白いうまが走る", "白い馬が走る"), ("森のくまさん", "森の熊さん"), ("うさぎとかめが競走する", "うさぎと亀が競走する"),
                            ("走るでんしゃ", "走る電車"), ("大きなくじらが泳ぐ", "大きなクジラが泳ぐ"), ("かわいいねこ、花畑", "かわいい猫、花畑"),
                            ("しろくまの親子", "シロクマの親子"), ("こねこちゃん", "子猫ちゃん"), ("雪の中のきつね", "雪の中の狐"),
                            ("かえるが池で跳ねる", "カエルが池で跳ねる"), ("かわいいいるかが泳ぐ", "かわいいイルカが泳ぐ"), ("赤いくるまが走る", "赤い車が走る"),
                            ("ことりが歌う", "小鳥が歌う"), ("ひよこの群れが歩く", "ひなの群れが歩く")):
            with self.subTest(text):
                self.assertEqual(generate_ai.kana_names(text), fixed)

    def test_the_same_letters_in_other_words_are_kept(self):
        for text in ("家にかえるところ", "写真をとりに行く", "そこに人がいるか", "とりとめのない夢", "目の下のくまが目立つ", "目のくまが濃い",
                     "ねこじゃらしが揺れる", "うまく走る", "うまい料理", "ありすの森", "思いでんしゃべる", "振りかえると海", "まるでいるかのように",
                     "走りさる汽車", "色とりどりの花", "ぞうきんを絞る", "くまなく探す", "ちょうど昼", "おにぎりを食べる", "かえるのが早い人", "ひとりの少女",
                     "朝がくるまで踊る少女", "春がくるまでの時間", "目元のくまが目立つ女性", "化粧で、くまを隠す女性", "寝不足で、くまが目立つ男性",
                     "友達とかえる、夕焼けの帰り道", "父のかえるを待つ少女", "お茶、いるかと尋ねる母", "母といるか、迷う少年", "友のさるを見送る少年",
                     "ことりと落ちる椿の花", "黄色いひよこが歩く", "かわいいひよこ", "鬼のいぬ間に洗濯をする", "いぬやまの城", "狸寝入りをする男",
                     "祭りの最後、とりを飾る花火", "うまが合う二人", "とらの巻を読む忍者", "写真のとりを頼む女性", "うまの合う友達", "とりを任された歌手", "黄色のひよこが歩く", "三羽のひよこが歩く", "ひよこ豆のカレー",
                     "誰か、いるかを確かめる少年", "雨がやんでくるまで待つ", "迎えのくるまで門に立つ少年", "誰もいぬ家", "水のかめを運ぶ女性", "楽しいぞう",
                     "くまもと城が光る", "とんぼ返りをする少年", "きつね色のパン", "神経をさかなでする音", "くまができた会社員", "机で、ふねをこぐ学生"):
            with self.subTest(text):
                self.assertEqual(generate_ai.kana_names(text), text)


class ClauseTest(unittest.TestCase):
    def test_splits_on_japanese_and_ascii_punctuation(self):
        self.assertEqual(generate_ai.split_clauses("夕暮れ、海岸の灯台。大きな波\nanime, 4k"),
                         ["夕暮れ", "海岸の灯台", "大きな波", "anime", "4k"])

    def test_join_drops_sentence_periods_and_empty_parts(self):
        self.assertEqual(generate_ai.join_clauses(["Under the stars.", "", "A green aurora sways. "]),
                         "Under the stars, A green aurora sways")

    def test_setting_words_are_not_sent_to_the_translator(self):
        self.assertEqual(generate_ai.content_clauses("白い船が霧の中に消える10秒の映像。60fps、4 秒"),
                         ["白い船が霧の中に消える"])

    def test_setting_words_at_the_edges_of_a_clause_are_removed(self):
        """チャットは「文、空白、秒数」の形で長さを受け取り、文はそのまま翻訳に渡る。"""
        for text, expected in (
                ("夕暮れの海岸に白い波が打ち寄せる 4秒", ["夕暮れの海岸に白い波が打ち寄せる"]),
                ("猫が歩く 4秒 60fps", ["猫が歩く"]),
                ("猫が歩く4秒", ["猫が歩く"]),
                ("猫が歩く4秒60FPS", ["猫が歩く"]),
                ("白い船が霧の中に消える10秒の映像", ["白い船が霧の中に消える"]),
                ("猫が歩く4秒の動画", ["猫が歩く"]),
                ("星空の下で踊る少女\u3000６秒", ["星空の下で踊る少女"]),
                ("雪の降る街を歩く人々 5秒くらい", ["雪の降る街を歩く人々"]),
                ("海辺を走る犬 3秒間", ["海辺を走る犬"]),
                ("湖に映る月2.5秒", ["湖に映る月"]),
                ("花火が夜空に上がる 120フレーム", ["花火が夜空に上がる"]),
                ("猫が歩く 4秒で", ["猫が歩く"]),
                ("4秒 猫が歩く", ["猫が歩く"]),
                ("4秒間の動画 猫が歩く", ["猫が歩く"]),
                ("30fps 花びらが舞う", ["花びらが舞う"]),
                ("4秒の動画で猫が歩く", ["猫が歩く"]),
                ("10秒の映像で花が咲く", ["花が咲く"]),
                ("4秒くらいの動画で猫が歩く", ["猫が歩く"]),
                ("5秒くらいの、海辺を走る犬の動画", ["海辺を走る犬の動画"]),
                ("約5秒の、海辺を走る犬の映像", ["海辺を走る犬の映像"]),
                ("猫が歩く 二、三秒", ["猫が歩く"]),
                ("猫が歩く、四、五秒くらい", ["猫が歩く"]),
                ("3秒の、長い沈黙が流れる", ["3秒の", "長い沈黙が流れる"]),
                ("猫が二、三秒立ち止まる", ["猫が二", "三秒立ち止まる"]),
                ("猫が 4秒 歩く", ["猫が 歩く"]),
                ("5秒：少女が微笑む", ["少女が微笑む"]),
                ("少女が微笑む/5秒", ["少女が微笑む"]),
                ("少女が微笑む 5秒・24fps", ["少女が微笑む"]),
                ("3秒・24fps・馬が走る", ["馬が走る"]),
                ("猫が歩く（4秒）", ["猫が歩く"]),
                ("猫が歩く (4秒, 60fps)", ["猫が歩く"]),
                ("a cat walking 4秒", ["a cat walking"]),
                ("猫が歩く, cinematic 60fps", ["猫が歩く", "cinematic"]),
                ("赤い風船が空へ飛ぶ 4秒、青い空 60fps", ["赤い風船が空へ飛ぶ", "青い空"]),
                ("４秒 猫が歩く", ["猫が歩く"]),
                ("猫が歩く\n4秒", ["猫が歩く"]),
                ("猫が歩く 60fps4秒", ["猫が歩く"]),
                ("（猫が歩く 4秒）", ["（猫が歩く ）"]),
                ("猫が歩く 4秒 10秒数える子供", ["猫が歩く 10秒数える子供"]),
                ("約4秒の動画で、猫が歩く", ["猫が歩く"]),
                ("猫が歩く およそ4秒", ["猫が歩く"]),
                ("猫の予約 4秒", ["猫の予約"]),
                ("夕暮れ 4秒", ["夕暮れ"])):
            with self.subTest(text):
                self.assertEqual(generate_ai.content_clauses(text), expected)

    def test_request_words_after_setting_words_are_removed_with_them(self):
        # 「4秒でお願いします」は設定の頼み方で、絵の内容ではない。訳に入ると、秒数が絵の指示として伝わる。
        for text, expected in (
                ("猫が歩く 4秒でお願いします", ["猫が歩く"]),
                ("猫が歩く動画を4秒で作って", ["猫が歩く動画を"]),
                ("猫が歩く4秒の動画を作ってください", ["猫が歩く"]),
                ("夕暮れの海岸、4秒でお願いします", ["夕暮れの海岸"]),
                ("猫が歩く。60fpsにして", ["猫が歩く"]),
                ("猫が歩く、5秒くらいでお願い", ["猫が歩く"]),
                ("猫が歩く 4秒にしてほしいです", ["猫が歩く"]),
                ("5秒の動画をお願いします。猫が歩く", ["猫が歩く"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), expected)
        # 頼む言い方で終わらない物と、数量を受ける語に続く物は、絵の内容として残す。
        for text in ("4秒にして走り出す猫", "深呼吸を10秒して", "残り4秒でお願いします", "10秒お願いした人"):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), [text])

    def test_scene_verbs_after_setting_words_are_kept(self):
        # 主語や目的語に続く「N秒で作って」「N秒にして」は、情景の動詞。頼む言い方として消すと、句が「〜を」で切れる。
        for text, expected in (
                ("ロボットがケーキを5秒で作って、少女が食べる", ["ロボットがケーキを作って", "少女が食べる"]),
                ("シェフがパスタを60秒で作って、客に出す", ["シェフがパスタを作って", "客に出す"]),
                ("魔法使いが杖を振り、城を3秒で作って", ["魔法使いが杖を振り", "城を作って"]),
                ("子供が砂の城を10秒で作って", ["子供が砂の城を作って"]),
                ("子供が砂の城を10秒でつくって", ["子供が砂の城をつくって"]),
                ("職人が椅子を24フレームで作って", ["職人が椅子を作って"]),
                ("ロボットが絵を10秒で生成して", ["ロボットが絵を生成して"]),
                ("学者が地図を30秒で作成して", ["学者が地図を作成して"]),
                ("母親が弁当を30秒で作ってください", ["母親が弁当を作ってください"]),
                ("雪だるまを10秒で作ってください", ["雪だるまを作ってください"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), expected)
        # 「〜を N秒にして・に設定して」の数字は、絵の内容。句をそのまま残す。
        for text in ("タイマーを3秒に設定して", "時計を5秒にして", "少女が砂時計を30秒にする", "カメラが60フレームにする",
                     "少年がタイマーを5秒に設定してください"):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), [text])
        self.assertEqual(generate_ai.content_clauses("少女が目覚まし時計を5秒にして、布団にもぐる"),
                         ["少女が目覚まし時計を5秒にして", "布団にもぐる"])

    def test_requests_about_the_video_itself_are_removed(self):
        # 動画そのものを作る・設定する言い方（前に何も無い、前が「動画を」「長さを」、設定の語が「の動画」）は、頼む言い方。
        for text, expected in (
                ("4秒にして", []),
                ("4秒で作ってください", []),
                ("長さを5秒にして", []),
                ("尺は5秒にしてください", []),
                ("時間は5秒にして", []),
                ("猫が歩く 4秒に設定して", ["猫が歩く"]),
                ("猫が歩く 4秒にする", ["猫が歩く"]),
                ("桜の花びらを 4秒で作って", ["桜の花びらを"]),
                ("この絵を5秒の動画にして", ["この絵を"]),
                ("猫が歩く 4秒で生成して", ["猫が歩く"]),
                ("海の映像を5秒で生成してください", ["海の映像を"]),
                ("猫が歩くムービーを4秒でつくって", ["猫が歩くムービーを"]),
                ("猫が歩くアニメを4秒で作成して", ["猫が歩くアニメを"]),
                ("猫が歩く様子を4秒で作って", ["猫が歩く様子を"]),
                ("猫が歩くシーンを4秒で作って", ["猫が歩くシーンを"]),
                ("猫が歩くのを4秒で作って", ["猫が歩くのを"]),
                ("街の夜景の動画は5秒にしてください", ["街の夜景の動画は"]),
                ("猫が歩くところを5秒で作ってください", ["猫が歩くところを"]),
                ("猫が歩く場面を5秒で作って", ["猫が歩く場面を"]),
                ("猫が歩く 4秒の動画を作成", ["猫が歩く"]),
                ("猫が歩く 4秒の映像を生成お願いします", ["猫が歩く"]),
                # 前が主語や目的語で終わらない物は、動詞に受ける語が無いので、頼む言い方として読む。
                ("雨が降って5秒で作って", ["雨が降って"]),
                ("猫が歩く4秒にして", ["猫が歩く"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), expected)

    def test_request_tails_in_other_wordings_are_removed(self):
        # 頼む言い方は言い回しが多い。秒数ごと外さないと、秒数が絵の内容として訳に残る。
        for tail in ("6秒でたのむ", "6秒で頼んだ", "6秒にしてくれ", "6秒にしてくれる", "6秒にしてもらえますか", "6秒で仕上げて",
                     "6秒で出力して", "6秒で作ってくれ", "6秒で作ってくれますか", "6秒で作ってもらえますか", "6秒で作ってみて",
                     "6秒に変更して", "6秒に変えて", "6秒にしといて", "6秒でお願いできますでしょうか", "6秒が良いです",
                     "6秒でオーケー", "6秒でOK", "6秒で大丈夫です", "6秒で十分です", "6秒で構いません", "6秒でいこう",
                     "6秒以内", "6秒以内で", "6秒ちょうど", "6秒ちょうどで", "6秒の長さで", "6秒の尺で", "6sec", "6 sec", "6SEC"):
            with self.subTest(tail=tail):
                self.assertEqual(generate_ai.content_clauses("白い犬が草原を走る " + tail), ["白い犬が草原を走る"])
        self.assertEqual(generate_ai.content_clauses("6秒の長さで白い犬が走る"), ["白い犬が走る"])
        # 後ろに語が続く物と、区切られていない言い切りは、絵の内容として残す。
        for text in ("5秒以内に逃げる泥棒", "6秒の長さのロープ", "6秒でたのむと叫ぶ男", "体力は10秒で十分です", "6secondsと書いた看板",
                     "坂道は5秒で大丈夫", "3秒ちょうどに鐘が鳴る"):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), [text])

    def test_scene_verbs_after_a_gap_or_a_comma_are_kept(self):
        # 目的語と秒数の間に空白や読点があっても、動作の主や手段のある句の「作って」「設定して」は、情景の動詞。
        for text, expected in (
                ("粘土で犬を 5秒で作って", ["粘土で犬を作って"]),
                ("シェフがオムレツを 30秒で作って、皿に盛る", ["シェフがオムレツを作って", "皿に盛る"]),
                ("シェフがパスタを、60秒で作って", ["シェフがパスタを", "作って"]),
                ("少年がタイマーを 3秒に設定して", ["少年がタイマーを 3秒に設定して"]),
                ("少女がタイマーを、3秒にして、待つ", ["少女がタイマーを", "3秒にして", "待つ"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), expected)
        # 目的語だけに続く物、動画を受ける物、文をまたぐ物は、動画そのものを作る・設定する頼み方。
        for text, expected in (
                ("桜の花びらを 4秒で作って", ["桜の花びらを"]),
                ("桜の花びらを、4秒で作って", ["桜の花びらを"]),
                ("猫が歩く動画を 4秒で作って", ["猫が歩く動画を"]),
                ("猫が歩く動画を、4秒で作って", ["猫が歩く動画を"]),
                ("シェフがパスタを運ぶ、60秒で作って", ["シェフがパスタを運ぶ"]),
                ("シェフがパスタを。60秒で作って", ["シェフがパスタを"]),
                ("猫が歩く、4秒にして", ["猫が歩く"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), expected)

    def test_more_request_words_and_degree_words_are_removed(self):
        for tail in ("5秒でよろしく", "5秒でよろしくお願いします", "5秒がいい", "5秒がいいです", "5秒がいいな", "5秒でいいです",
                     "5秒希望", "5秒を希望します", "5秒でほしい", "5秒の動画がほしい", "5秒の動画が欲しいです", "5秒の動画をください",
                     "5秒ください", "5秒でお願いできますか", "5秒でお願いしたいです", "5秒でおねがい", "5秒で頼む", "5秒で頼みます",
                     "5秒でお願いいたします", "5秒でお願い致します", "5秒で作って下さい", "5秒でお願いしますね", "5秒でお願いしますよ",
                     "5秒です", "5秒程度", "5秒前後", "5秒位", "5秒ぐらい", "5秒程度で", "5秒位で", "5秒ぐらいで",
                     "約5秒程度の動画で", "5秒前後でお願いします", "5秒 お願いします", "5秒で 60fpsで お願いします"):
            with self.subTest(tail=tail):
                self.assertEqual(generate_ai.content_clauses("猫が歩く " + tail), ["猫が歩く"])
        self.assertEqual(generate_ai.content_clauses("猫が歩く。長さは4秒です"), ["猫が歩く"])
        # 後ろに語が続く物は、絵の内容として残す。
        for text in ("5秒がいいと言う少女", "10秒くださいと叫ぶ男", "5秒ぐらい歩く猫", "3秒程度の沈黙が流れる",
                     "5秒前後で走る選手", "4秒ですべてが変わる街", "10秒希望の光が差す",
                     # 区切られていない「N秒です」は、絵の内容を言い切る文として残す。
                     "待ち時間は3秒です", "記録は9.58秒です"):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), [text])

    def test_joined_setting_words_and_their_labels_are_removed(self):
        for tail in ("3秒から5秒", "3秒か4秒", "5秒×60fps", "5秒x60fps", "5秒@60fps", "4秒と60fps", "4秒かつ60fps",
                     "60fpsの4秒の動画", "（3秒から5秒）", "尺は5秒で", "尺5秒", "長さ5秒", "長さ:5秒", "長さは5秒でお願いします",
                     "時間は5秒", "動画の長さは5秒", "動画の長さを5秒に設定してください", "長さを5秒にして", "- 5秒", "-5秒",
                     "— 5秒"):
            with self.subTest(tail=tail):
                self.assertEqual(generate_ai.content_clauses("猫が歩く " + tail), ["猫が歩く"])
        self.assertEqual(generate_ai.content_clauses("長さ5秒 猫が歩く"), ["猫が歩く"])
        self.assertEqual(generate_ai.content_clauses("長さ4秒"), [])
        # 後ろに語が続く物と、ほかの語の一部になっている見出しの語は、残す。
        for text, expected in (("3秒から5秒かけて振り向く", ["3秒から5秒かけて振り向く"]),
                               ("髪の長さ 4秒", ["髪の長さ"]), ("待ち時間は5秒", ["待ち時間は5秒"]),
                               ("縮尺 5秒", ["縮尺"]), ("カウント T-4秒", ["カウント T-"]), ("長さ5秒のリボン", ["長さ5秒のリボン"])):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), expected)

    def test_numbers_counted_up_to_something_are_kept(self):
        for text in ("発射まで10秒", "爆発まで3秒", "ロケットの発射まで10秒のカウントダウン"):
            with self.subTest(text=text):
                self.assertEqual(generate_ai.content_clauses(text), [text])
        # 空白で区切った秒数は、チャットが長さとして受け取る書き方なので、設定の語として外す。
        self.assertEqual(generate_ai.content_clauses("少女が駅まで走る 4秒"), ["少女が駅まで走る"])
        self.assertEqual(generate_ai.content_clauses("少女が走る 駅まで 4秒"), ["少女が走る 駅まで"])

    def test_long_inputs_finish_quickly(self):
        """どんな入力でも、設定の語を外す処理がすぐ終わる。終わらないと、ワーカーが翻訳の準備のまま止まって見える。"""
        size = 30000

        def fill(unit):
            return (unit * (size // len(unit) + 1))[:size]
        cases = {
            "数字だけ": "1" * size, "数字と空白": fill("1 "), "秒の連続": fill("4秒"), "秒と空白": fill("4秒 "),
            "約の連続": fill("約"), "およそと空白": "およそ" + " " * size, "約と空白と数字": fill("約 1"),
            "数字と空白だけ": "1" + " " * size + "x", "開き括弧": "(" * size, "括弧と空白": fill("( "),
            "括弧と区切り": "(" + "・" * size, "括弧の中の秒（閉じない）": "(" + fill("4秒"),
            "括弧の中の秒ほど（閉じない）": "(" + fill("4秒ほど"), "括弧の中の秒くらい（閉じない）": "(" + fill("4秒くらい "),
            "括弧の中の秒で（閉じない）": "(" + fill("4秒の動画で、"), "全角括弧と秒ほど": "（" + fill("約4秒ほど・"),
            "頼む言い方の連続": "4秒" + fill("ください"), "頼む言い方の連続2": "4秒でお願い" + fill("ですねよ") + "x",
            "4秒にして の連続": fill("4秒にして"), "4秒でお願いします の連続": fill("4秒でお願いします "),
            "句点だけ": "。" * size, "ピリオド": "." * size, "数字とピリオド": fill("1."), "英字とピリオド空白": fill("a. "),
            "数字とカンマ": fill("1,"), "区切りの字": fill("・:/"), "残りの連続": fill("残り10秒"), "空白だけ": " " * size,
            "絵文字": "🌸" * size, "改行": "\n" * size, "長い文（句点なし）": fill("猫が歩く"),
            "長い文と末尾の秒": fill("猫が歩く") + " 4秒", "fps の連続": fill("60fps"), "fpsa": fill("60fpsa "),
            "小数の連続": fill("1.5"), "小数と秒": fill("1.5秒"), "時分秒": fill("12時5分3秒"),
            "秒間くらいほど": fill("4秒間くらいの映像ほど"),
            "混ぜた文": fill("夕暮れの海岸に白い波が打ち寄せる 4秒、60fps。猫が歩く(5秒)でお願いします\n"),
            # 閉じていない括弧のあとに、後ろの語の付いた設定の語が並ぶ形（内容が続く物も）。
            "閉じない括弧と内容": "猫が歩く（" + fill("4秒ほど") + "猫が歩く", "閉じない括弧と程度": "(" + fill("4秒程度"),
            "閉じない括弧と前後": "（" + fill("約4秒前後・"), "閉じない括弧とぐらいで": "(" + fill("4秒ぐらいの動画で"),
            "閉じない括弧とつなぎ": "(" + fill("4秒から"), "閉じない括弧とつなぎ2": "(" + fill("4秒ほどの"),
            # つなぎ、見出しの語、頼む言い方、残す数字が並ぶ形。
            "つなぎの連続": fill("4秒と"), "つなぎと fps": fill("4秒×60fps"), "見出しの連続": fill("長さ"),
            "見出しと秒": fill("長さ4秒 "), "見出しと残す秒": fill("長さ10秒数える"), "残す秒の連続": fill("10秒数える"),
            "ハイフンと秒": fill(" - 4秒"), "までの連続": fill("まで4秒"), "情景の動詞の連続": fill("城を4秒で作って"),
            "よろしくの連続": fill("4秒でよろしく"), "お願いの連続": "4秒" + fill("お願い"), "いいですの連続": fill("4秒がいいです "),
            "希望の連続": "猫 4秒" + fill("を希望"), "動画をの連続": fill("動画を4秒で作成"),
        }
        for name, text in cases.items():
            with self.subTest(name):
                # 短い入力から少しずつ長くして測る。当て方が倍々に増える式は 3 万字では終わらないので、短いうちに落とす。
                for length in (*range(40, 201, 8), len(text)):
                    for function in (generate_ai.content_clauses, generate_ai.strip_settings, generate_ai.split_clauses):
                        started = time.process_time()  # ほかの処理に待たされた時間を含めないよう、CPU 時間で測る
                        function(text[:length])
                        self.assertLess(time.process_time() - started, 0.5, (function.__name__, length))

    def test_numbers_that_are_part_of_the_picture_are_kept(self):
        for text in ("10秒数える子供", "5秒で消える花火", "3秒後に爆発する", "1.5倍速で走る車",
                     "24フレーム目でジャンプする", "時計が12時5秒を指している", "60fpsで滑らかに歩く",
                     "タイマーが10秒を表示する", "秒速5センチメートルで落ちる桜", "1秒ごとに色が変わるネオン",
                     "残り10秒のカウントダウン", "最後の3秒で振り向く", "最初の 2秒", "あと5秒", "ラスト3秒",
                     "約10秒のカウントダウン", "毎秒60フレーム", "5秒ほど歩く猫", "時計は12時5秒", "16:9 の画面で猫が歩く"):
            with self.subTest(text):
                self.assertEqual(generate_ai.content_clauses(text), [text])
        self.assertEqual(generate_ai.content_clauses("カウントダウン、残り10秒"), ["カウントダウン", "残り10秒"])
        self.assertEqual(generate_ai.content_clauses("10秒数える子供 4秒"), ["10秒数える子供"])

    def test_clause_without_content_is_skipped(self):
        for text in ("4秒", "4秒の動画で", "60fps、4 秒", "120フレーム", "4秒 60fps", "約4秒", "（4秒）", "🌸、4秒"):
            with self.subTest(text):
                self.assertEqual(generate_ai.content_clauses(text), [])

    def test_numbers_and_abbreviations_are_not_split(self):
        for text in ("1.5倍速で走る車", "1．5倍速で走る車", "1,000人の行進", "Mt. Fuji と桜"):
            with self.subTest(text):
                self.assertEqual(generate_ai.split_clauses(text), [text])
        self.assertEqual(generate_ai.split_clauses("女性が歩く...ゆっくりと.終わり"), ["女性が歩く", "ゆっくりと", "終わり"])
        self.assertEqual(generate_ai.split_clauses("猫が歩く, cinematic lighting. Slow"),
                         ["猫が歩く", "cinematic lighting. Slow"])

    def test_translate_uses_glossary_and_keeps_english_without_loading_a_model(self):
        with patch.object(generate_ai, "translator_assets", side_effect=AssertionError("model loaded")):
            self.assertEqual(generate_ai.translate("A red car, cinematic"), "A red car, cinematic")


class _FakePieces:
    """1 文字を 1 ピースとして扱う、SentencePiece の代わり。"""

    def encode(self, clause, out_type=str):
        return ["▁", *clause]

    def decode(self, pieces):
        return "".join(pieces)


class TranslateTest(unittest.TestCase):
    """本物の translate を、翻訳モデルの読み込みだけ偽物にして動かす。

    偽の翻訳モデルは、受け取ったピースの列をそのまま訳として返す。
    """

    def setUp(self):
        import numpy as np
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        known = "▁桜ロボットが踊る猫歩く犬走滑らかにを秒数え子供時計指しているフレーム目でジャンプする倍速車fps0123456789.夕暮れ作って"
        vocab = {t: i for i, t in enumerate(["</s>", "<unk>", "<pad>", *dict.fromkeys(known)])}
        (folder / "vocab.json").write_text(json.dumps(vocab), encoding="utf8")
        for name in ("source.spm", "target.spm"):
            (folder / name).write_bytes(b"")
        self.sessions = []

        def session(path, options, providers):
            self.sessions.append(Path(path).name)

            def run(outputs, feeds):
                if "encoder_hidden_states" not in feeds:
                    return [feeds["input_ids"]]
                logits = np.zeros((1, 1, len(vocab)))
                source, at = feeds["encoder_hidden_states"][0], feeds["input_ids"].shape[1] - 1
                logits[0, 0, source[min(at, len(source) - 1)]] = 50
                return [logits]
            return SimpleNamespace(run=run)
        fakes = {"onnxruntime": SimpleNamespace(disable_telemetry_events=lambda: None, InferenceSession=session,
                                                SessionOptions=SimpleNamespace),
                 "sentencepiece": SimpleNamespace(SentencePieceProcessor=lambda model_proto: _FakePieces())}
        for patcher in (patch.dict(sys.modules, fakes), patch.object(generate_ai, "stage"),
                        patch.object(generate_ai, "translator_assets", return_value=(folder, folder))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def translate(self, text):
        return generate_ai.translate(text).replace("▁", "")

    def test_clause_made_only_of_setting_words_is_dropped(self):
        for text in ("4秒の動画で、猫が歩く", "4秒で、猫が歩く", "4秒くらい、猫が歩く", "2.5秒、猫が歩く",
                     "30fps・4秒間の映像で、猫が歩く", "猫が歩く。60FPS、4 秒"):
            with self.subTest(text):
                self.assertEqual(self.translate(text), "猫が歩く")

    def test_setting_words_beside_the_content_are_not_translated(self):
        for text in ("猫が歩く 4秒", "猫が歩く 4秒 60fps", "猫が歩く4秒", "猫が歩く4秒の動画", "4秒 猫が歩く",
                     "4秒の動画で猫が歩く", "猫が歩く/4秒", "猫が歩く。4秒で。", "猫が歩く（4秒）"):
            with self.subTest(text):
                self.assertEqual(self.translate(text), "猫が歩く")

    def test_only_setting_words_cannot_be_translated(self):
        for text in ("4秒", "4秒の動画で、", "、60fps 4秒"):
            with self.subTest(text), self.assertRaises(ValueError):
                self.translate(text)

    def test_prompt_without_picture_content_asks_for_it(self):
        # 設定の語と頼む言い方だけの指示は、訳す物が無い。英語で書き直しても通らないので、足りない物を伝える。
        for text in ("4秒", "4秒でお願いします", "4秒の動画を作ってください", "（4秒）", "約4秒", "長さは4秒です", "4秒 ！"):
            with self.subTest(text):
                with self.assertRaises(ValueError) as caught:
                    self.translate(text)
                self.assertEqual(str(caught.exception),
                                 "絵の内容が書かれていません。何を映すかを書いてください（例: 猫が歩く 4秒）。")
        self.assertEqual(self.sessions, [])  # 訳す物が無いときは、翻訳モデルを読み込まない

    def test_emoji_only_content_is_passed_as_it_is(self):
        # 絵文字だけの指示（🐈）は訳さずに渡している。秒数を付けても、同じ絵文字を渡す。
        for text, expected in (("🐈 4秒", "🐈"), ("4秒 🌸", "🌸"), ("🌸、60fps 4秒", "🌸"), ("🐈✨ 4秒でお願いします", "🐈✨"),
                               ("🌊、🐬 5秒", "🌊, 🐬")):
            with self.subTest(text):
                self.assertEqual(self.translate(text), expected)
        self.assertEqual(self.sessions, [])  # 訳す物が無いので、翻訳モデルを読み込まない

    def test_clause_the_model_cannot_read_still_reports_translation_failure(self):
        with self.assertRaises(ValueError) as caught:
            self.translate("鬱")  # 語彙に無い字だけ
        self.assertEqual(str(caught.exception), "翻訳できませんでした。英語の指示を試してください。")

    def test_scene_verb_reaches_the_model(self):
        self.assertEqual(self.translate("ロボットが桜を5秒で作って"), "ロボットが桜を作る")

    def test_setting_words_inside_a_clause_are_kept(self):
        for text in ("10秒数える子供", "24フレーム目でジャンプする", "時計が12時5秒を指している", "60fpsで滑らかに歩く"):
            with self.subTest(text):
                self.assertEqual(self.translate(text), text)

    def test_decimal_reaches_the_model_in_one_piece(self):
        self.assertEqual(self.translate("1.5倍速で走る車"), "1.5倍速で走る車")

    def test_emoji_does_not_change_the_translation(self):
        for text, plain in (("桜🌸", "桜"), ("☀️桜", "桜"), ("ロボットが踊る🤖✨", "ロボットが踊る"), ("夕暮れ✨", "夕暮れ")):
            with self.subTest(text):
                self.assertEqual(self.translate(text), self.translate(plain))

    def test_clause_that_becomes_empty_is_skipped(self):
        self.assertEqual(self.translate("桜、🌸"), "桜")
        self.assertEqual(self.translate("🌸✨、桜"), "桜")
        self.assertEqual(self.translate("桜、鬱"), "桜")  # 語彙に無い字だけの句

    def test_model_is_loaded_once_per_process(self):
        self.translate("桜")
        self.translate("猫が歩く")
        self.assertEqual(len(self.sessions), 2)  # エンコーダーとデコーダーを 1 回ずつ


class FlowTest(unittest.TestCase):
    """訳す単位の作り方と、訳の前後の手入れ。偽の翻訳モデルは、決めた表のとおりに訳し、受け取った原文を控える。"""

    TABLE = {
        "赤い車が、夜の街を走る。": "There's a red car driving through the city at night.",
        "猫が歩く。": "The cat walks.",
        "犬が走る。": "The dog runs.",
        "旗を振る。": "I'll wave.",
        "笑顔で旗を振る。": "We're gonna wave with a smile.",
        "うなずく。": "You nod.",
        "雪だるま。": "It's a snowman.",
        "海辺の灯台。": "",  # 読める文字の表に、灯と台を入れるため
        "海辺の塔。": "This is a tower by the sea. I'm watching it.",  # 灯台は、塔に替えて訳し、訳の tower を lighthouse に戻す
        "私は歩く。": "I walk.",
        "Studio Ghibli styleの牧草地。": "A meadow.",
        "風が吹く。": "The wind blows.",
        "4Kの夜景。": "A night view in 4K.",
        "cinematic lightingの部屋。": "A room.",
        "60fpsで滑らかに歩く。": "Walk smoothly.",
        "水彩画スタイルの猫。": "A watercolor cat.",
        "手持ちカメラスタイルで、街を歩く。": "Walking through the city, handheld.",
        "強風の中を歩く。": "Walking in a strong wind.",
        "季節風が吹く。": "The monsoon blows.",
        "色調を変える。": "Change the tone.",
    }
    # (指示, 翻訳モデルに渡る単位)
    UNITS = (
        ("犬が、川沿いの道を、走る", ["犬が、川沿いの道を、走る。"]),  # 助詞で終わる句は、次の句に掛かる
        ("猫が歩いて、止まる", ["猫が歩いて、止まる。"]),  # て形
        ("少女が振り向き、微笑む", ["少女が振り向き、微笑む。"]),  # 後ろに主語が無く、ひらがなで終わる
        ("猫が歩く、犬が走る", ["猫が歩く。", "犬が走る。"]),  # 後ろに主語がある
        ("猫が歩く、青い空", ["猫が歩く。", "青い空。"]),  # 後ろが名詞で終わる
        ("猫が歩いて。止まる", ["猫が歩く。", "止まる。"]),  # 文の終わりはまたがない
        ("猫が歩いて\n止まる", ["猫が歩く。", "止まる。"]),
        ("猫が歩いて！止まる", ["猫が歩く。", "止まる。"]),
        ("猫が歩いて、4秒、止まる", ["猫が歩いて、止まる。"]),  # 設定の語だけの句は、間に無い物として扱う
        ("シェフがパスタを、60秒で作って", ["シェフがパスタを、作る。"]),
    )

    def setUp(self):
        import numpy as np
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        texts = (*self.TABLE, *self.TABLE.values(), *(unit for _, units in self.UNITS for unit in units), "あて雪山桜満月ズームイン")
        letters = dict.fromkeys("".join(texts))
        vocab = {t: i for i, t in enumerate(["</s>", "<unk>", "<pad>", *letters])}
        tokens = {i: t for t, i in vocab.items()}
        (folder / "vocab.json").write_text(json.dumps(vocab), encoding="utf8")
        for name in ("source.spm", "target.spm"):
            (folder / name).write_bytes(b"")
        self.received = []

        def session(path, options, providers):
            def run(outputs, feeds):
                if "encoder_hidden_states" not in feeds:
                    self.received.append("".join(tokens[i] for i in feeds["input_ids"][0][:-1]))
                    return [feeds["input_ids"]]
                source = "".join(tokens[i] for i in feeds["encoder_hidden_states"][0][:-1])
                answer, at = self.TABLE.get(source, source), feeds["input_ids"].shape[1] - 1
                logits = np.zeros((1, 1, len(vocab)))
                logits[0, 0, vocab[answer[at]] if at < len(answer) else vocab["</s>"]] = 50
                return [logits]
            return SimpleNamespace(run=run)
        pieces = SimpleNamespace(encode=lambda clause, out_type=str: list(clause), decode="".join)
        fakes = {"onnxruntime": SimpleNamespace(disable_telemetry_events=lambda: None, InferenceSession=session,
                                                SessionOptions=SimpleNamespace),
                 "sentencepiece": SimpleNamespace(SentencePieceProcessor=lambda model_proto: pieces)}
        for patcher in (patch.dict(sys.modules, fakes), patch.object(generate_ai, "stage"),
                        patch.object(generate_ai, "translator_assets", return_value=(folder, folder))):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_clauses_that_share_a_predicate_are_translated_together(self):
        # 読点で切ると、主語と述語が別々に訳され、主語が消えたり別の主語が出たりする。
        self.assertEqual(generate_ai.translate("赤い車が、夜の街を走る"), "a red car driving through the city at night")
        self.assertEqual(self.received, ["赤い車が、夜の街を走る。"])

    def test_which_commas_keep_a_sentence_together(self):
        for text, units in self.UNITS:
            with self.subTest(text):
                self.received.clear()
                generate_ai.translate(text)
                self.assertEqual(self.received, units)

    def test_a_word_written_only_in_kanji_is_sent_without_a_period(self):
        # 漢字だけの単位は 1 つの語。句点を足すと、翻訳モデルが読みをそのまま英字にすることがある。
        for text, units in (("雪山", ["雪山"]), ("桜、満月", ["桜", "満月"]), ("雪の山", ["雪の山。"]), ("ズームイン", ["ズームイン。"])):
            with self.subTest(text):
                self.received.clear()
                generate_ai.translate(text)
                self.assertEqual(self.received, units)

    def test_glossary_and_english_clauses_are_not_sent_to_the_model(self):
        self.assertEqual(generate_ai.translate("夕暮れ、猫が歩く、cinematic lighting"), "at dusk, The cat walks, cinematic lighting")
        self.assertEqual(self.received, ["猫が歩く。"])
        # 助詞で終わる句の次が用語集の語でも、用語集の語は訳に回さない。
        self.received.clear()
        self.assertEqual(generate_ai.translate("猫が歩いて、夕暮れ"), "The cat walks, at dusk")
        self.assertEqual(self.received, ["猫が歩く。"])

    def test_subjects_the_model_invents_are_dropped(self):
        for text, expected in (("旗を振る", "wave"), ("笑顔で旗を振る", "wave with a smile"), ("うなずく", "nod"),
                               ("雪だるま", "a snowman"), ("海辺の灯台", "a lighthouse by the sea. watching it"),
                               ("猫が歩く", "The cat walks")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)

    def test_drop_pronoun(self):
        for text, expected in (("I'm going to show you a cat", "show you a cat"), ("And we will run", "run"),
                               ("You are walking", "walking"), ("There are two dogs.", "two dogs."),
                               ("It is raining. I see a dog.", "raining. see a dog."),
                               ("Ice melts", "Ice melts"), ("Iron gate", "Iron gate"), ("A girl says I love you", "A girl says I love you"),
                               ("Weather is nice", "Weather is nice"), ("Young man", "Young man"), ("I", "I")):
            with self.subTest(text):
                self.assertEqual(generate_ai.drop_pronoun(text), expected)

    def test_english_words_lost_in_translation_are_added_back(self):
        # 翻訳モデルは、日本語にまじった英語の語（作品名、撮り方の語）を落としたり、別の語に変えたりする。
        self.assertEqual(generate_ai.translate("Studio Ghibli風の牧草地、風が吹く"), "A meadow, Studio Ghibli style, The wind blows")
        self.assertEqual(self.received, ["Studio Ghibli styleの牧草地。", "風が吹く。"])
        self.assertEqual(generate_ai.translate("cinematic lightingの部屋"), "A room, cinematic lighting")
        self.assertEqual(generate_ai.translate("4Kの夜景"), "A night view in 4K")  # 訳に残っていれば、足さない

    def test_restore_ascii(self):
        for source, out, expected in (
                ("Studio Ghibli styleの草原", "A meadow in the style of Studio Ghibli.", "A meadow in the style of Studio Ghibli."),
                ("Studio Ghibli styleの草原", "A meadow.", "A meadow, Studio Ghibli style"),
                ("slow-motionで走る", "Running in slow motion", "Running in slow motion"),  # 空白と - の違いは見ない
                ("4Kと3Dの映像", "A 4k image", "A 4k image, 3D"),
                ("16:9 の画面で猫が歩く", "A cat walks", "A cat walks"),              # 数字だけの並びは足さない
                ("60fpsで滑らかに歩く", "Walk smoothly", "Walk smoothly"),            # 設定の書き方に見える英字は足さない
                ("少女が歩く fps:60", "A girl walks", "A girl walks"),
                ("少女が歩く 5 seconds", "A girl walks", "A girl walks"),
                ("猫が歩く", "The cat walks", "The cat walks")):
            with self.subTest(source=source, out=out):
                self.assertEqual(generate_ai.restore_ascii(source, out), expected)

    def test_style_words_are_rewritten_before_translation(self):
        # 「X風」「X調」のままだと、翻訳モデルが wind（風）と訳したり、落としたりする。
        for text, unit in (("水彩画風の猫", "水彩画スタイルの猫。"), ("手持ちカメラ風で、街を歩く", "手持ちカメラスタイルで、街を歩く。"),
                           ("強風の中を歩く", "強風の中を歩く。"), ("季節風が吹く", "季節風が吹く。"), ("色調を変える", "色調を変える。")):
            with self.subTest(text):
                self.received.clear()
                generate_ai.translate(text)
                self.assertEqual(self.received, [unit])
        for text, expected in (("浮世絵風", "浮世絵スタイル"), ("パステル調のイラスト", "パステルスタイルのイラスト"),
                               ("Pixar風", "Pixar style"), ("80s anime 調で", "80s anime styleで"),
                               ("台風が来る", "台風が来る"), ("そよ風", "そよ風"), ("偏西風に乗る", "偏西風に乗る"), ("体調が悪い", "体調が悪い")):
            with self.subTest(text):
                self.assertEqual(generate_ai.style_suffix(text), expected)

    def test_long_sentences_are_not_joined_into_one_unit(self):
        # 読点の多い長い 1 文を全部つなぐと、翻訳モデルが途中の句を落とす。つなぐのは 80 字まで。
        clause = "あ" * 29 + "て"
        generate_ai.translate("、".join([clause] * 5))
        self.assertEqual(self.received, [f"{clause}、{clause}。", f"{clause}、{clause}。", f"{clause}。"])
        # 1 句が長いだけの指示は、前の版と同じく句ごとに訳す。長さで断るのは、1 句が翻訳モデルの上限を超えるときだけ。
        self.received.clear()
        long_clause = "あ" * 200 + "て"
        generate_ai.translate("、".join([long_clause] * 3))
        self.assertEqual(self.received, [long_clause + "。"] * 3)
        with self.assertRaises(ValueError) as caught:
            generate_ai.translate("あ" * 500)
        self.assertEqual(str(caught.exception), "日本語の指示を短くしてください。")


class BeamSearchTest(unittest.TestCase):
    END = 0

    def test_beam_finds_sequence_that_greedy_misses(self):
        import numpy as np
        # 最初の 1 語だけ見ると 1 が有利だが、文の全体では 2 から始まる列の方が確からしい。
        table = {(): [0.0001, 0.55, 0.4498, 0.0001], (2,): [0.0001, 0.0001, 0.0001, 0.9997],
                 (2, 3): [0.9997, 0.0001, 0.0001, 0.0001]}
        spread = [0.34, 0.33, 0.32, 0.01]  # 1 から始めると、どの続きも確からしさが割れる

        def step(ids):
            return np.log(np.array(table.get(tuple(ids[1:]), spread)))
        self.assertEqual(generate_ai.beam_search(step, 9, self.END, beams=1, limit=5), [1])
        self.assertEqual(generate_ai.beam_search(step, 9, self.END, beams=3, limit=5, length_penalty=0.0), [2, 3])

    def test_stops_at_limit_without_end(self):
        import numpy as np
        self.assertEqual(generate_ai.beam_search(lambda ids: np.log(np.array([1e-9, 1.0])), 9, self.END,
                                                 beams=1, limit=3), [1, 1, 1])


class LegacyPackTest(unittest.TestCase):
    """以前の版が取得した量子化版だけのフォルダーも、取り直すまで使える。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        self.root = model.snapshot_root(self.cache)
        def fixtures(names):
            files = {name: ("fixture:" + name).encode() for name in names}
            return files, tuple(model._Artifact(n, len(d), sha256(d).hexdigest()) for n, d in files.items())
        self.new_files, new = fixtures((*generate_ai._TRANSLATOR_WEIGHTS, *generate_ai._TRANSLATOR_VOCAB))
        self.old_files, old = fixtures((*generate_ai._TRANSLATOR_LEGACY_WEIGHTS, *generate_ai._TRANSLATOR_VOCAB))
        self.addCleanup(patch.stopall)
        patch.object(model, "_FILES", new).start()
        patch.object(model, "_LEGACY_FILES", old).start()

    def _write(self, files):
        for name, data in files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def test_legacy_pack_verifies_and_worker_accepts_it(self):
        self._write(self.old_files)
        root = model.verified_root(self.cache)
        with patch.dict("os.environ", {"MOVIEMAKER_TRANSLATOR_LOCAL_ONLY": "1", "MOVIEMAKER_TRANSLATOR": str(root)}):
            self.assertEqual(generate_ai.translator_assets(), (root, root))

    def test_broken_legacy_pack_is_refused(self):
        self._write(self.old_files)
        (self.root / generate_ai._TRANSLATOR_LEGACY_WEIGHTS[0]).write_bytes(b"x")
        with self.assertRaises(store.ModelStoreError):
            model.verified_root(self.cache)

    def test_download_fetches_the_full_precision_weights(self):
        names = [artifact.path for artifact in __import__("importlib").reload(model)._FILES]
        self.assertIn("onnx/encoder_model_fp16.onnx", names)
        self.assertIn("onnx/decoder_model_fp16.onnx", names)
        self.assertFalse(any("quantized" in name for name in names))
        self.assertTrue(math.isclose(model.TOTAL_BYTES, sum(a.size for a in model._FILES)))


if __name__ == "__main__":
    unittest.main()
