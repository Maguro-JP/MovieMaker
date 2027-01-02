"""日本語の指示の英訳（moviemaker/generate_ai.py）のうち、訳の前後の手入れの細かい決まり。"""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from moviemaker import generate_ai


class _FakeTranslator(unittest.TestCase):
    """偽の翻訳モデル。TABLE のとおりに訳し、受け取った原文を received に控える。表に無い原文は、そのまま返す。"""

    TABLE = {}
    EXTRA = ""  # TABLE に無い字で、語彙に入れておく字

    def setUp(self):
        import numpy as np
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        letters = dict.fromkeys("".join((*self.TABLE, *self.TABLE.values(), self.EXTRA)))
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


class MotionTest(_FakeTranslator):
    """短い動作の句は、決めた英語にする。翻訳モデルは「うなずく」を Lice、「手を振る」を Shake your hands にする。"""

    TABLE = {"少女が振り向き、微笑む。": "The girl turns and smiles.", "うなずいて歩く。": "Nod and walk.", "笑う犬。": "A laughing dog.",
             "首を振る扇風機。": "A swinging fan."}
    EXTRA = "うなずく少し小さ首をかげる笑顔で手振っていだゆりと微笑みがら、草原風Studio Ghibli"

    def test_motion_only_clauses_are_not_sent_to_the_model(self):
        for text, expected in (("うなずく", "nod"), ("うなずく 4秒", "nod"), ("少し首をかしげる", "tilt head slightly"),
                               ("手を振っている", "wave hand"), ("笑顔で手を振る", "wave hand with a smile"), ("手を振ってください", "wave hand"),
                               ("手を振って微笑む", "wave hand and smile"), ("うなずいて、微笑む", "nod and smile"),
                               ("微笑みながらゆっくりうなずく", "smile and nod slowly")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)
        self.assertEqual(self.received, [])

    def test_clauses_with_other_words_are_still_translated_whole(self):
        for text in self.TABLE:
            with self.subTest(text):
                self.received.clear()
                self.assertEqual(generate_ai.translate(text), self.TABLE[text].rstrip("."))
                self.assertEqual(self.received, [text])

    def test_a_place_after_an_english_style_keeps_the_place(self):
        self.assertEqual(generate_ai.translate("Studio Ghibli風の草原"), "grassland, Studio Ghibli style")
        self.assertEqual(self.received, [])


class WrittenPronounTest(_FakeTranslator):
    """指示に英語で書いてある I・We・You は、絵に入れたい文字や歌詞。翻訳モデルが補った主語とは分けて残す。"""

    TABLE = {
        "We Are The World と書かれた看板。": "We are The World.",
        "I love you と書いた手紙。": "I love you.",
        "You と書かれたTシャツの少年。": "You and the T-shirt boy.",
        "旗を振る。": "I'll wave.",
        "AIのロボットが歩く。": "I see an AI robot walking.",
        "Weekly と書かれた雑誌を読む。": "We read a magazine that says Weekly.",
    }

    def test_pronouns_written_in_english_are_kept(self):
        for text, expected in (("We Are The World と書かれた看板", "We are The World"),
                               ("I love you と書いた手紙", "I love you"),
                               ("You と書かれたTシャツの少年", "You and the T-shirt boy")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)

    def test_pronouns_added_by_the_model_are_still_dropped(self):
        # 英字の語の一部（AI の I、Weekly の We）は、利用者が書いた I・We ではない。
        for text, expected in (("旗を振る", "wave"), ("AIのロボットが歩く", "see an AI robot walking"),
                               ("Weekly と書かれた雑誌を読む", "read a magazine that says Weekly")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)


class SpellingTest(_FakeTranslator):
    """原文から綴りが決まる語は、訳の綴りが崩れていれば直す。崩れた語を残したまま、後ろに正しい語を足さない。"""

    TABLE = {
        "Tokyo Tower の前で、Tokyo の夜景を見る。": "I'm looking at the night view of Tokyoo in front of Tokio Tower.",
        "Kyoto の寺。": "Koyoto's temple.",
        "Tokyo の街を走る Shinkansen。": "Sinkanten running through Tokyo city.",
        "サイバーパンクスタイルの街を走るバイク。": "The bike that runs on the city of cyber-bunk style.",
        "パステルカラーのやわらかいイラスト。": "Passer Color's soft illustration.",
        "パステルスタイルの、部屋。": "Passer style, a room.", "サイバーパンクスタイルの市。": "A cyberpunk city.",
        "パステルカラーの花畑。": "Pastel-color flower garden.",
        "Paint の缶と、Dance する Flowers。": "A painting can and a dancing flower.",
        "メトロの駅、Shop の前。": "The metro station, in front of a ship.",
        "Tokyo の橋。": "A bridge in a town.",
        "Coffee Shop の店内。": "Coffey Sop's shop.", "Flower Shop の店先。": "The place where the Fowler Sop shop is.",
        "Hiroshi が Hiroshima を歩く。": "Takashi walks Hiroshama.",
        "Tokyo から Kyoto へ走る電車。": "The train running from Tokoyo to Koyo.",
    }

    def test_broken_spellings_are_replaced_in_place(self):
        for text, expected in (
                ("Tokyo Tower の前で、Tokyo の夜景を見る", "looking at the night view of Tokyo in front of Tokyo Tower"),
                ("Kyoto の寺", "Kyoto's temple"), ("Tokyo の街を走る Shinkansen", "Shinkansen running through Tokyo city"),
                ("サイバーパンク風の街を走るバイク", "The bike that runs on the city of cyberpunk style"),
                ("パステル調の、部屋", "pastel style, a room"), ("サイバーパンク風の市", "A cyberpunk city"),
                ("パステルカラーのやわらかいイラスト", "pastel color's soft illustration")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)

    def test_names_of_two_words_are_repaired_as_a_whole(self):
        for text, expected in (("Coffee Shop の店内", "Coffee Shop's shop"),
                               ("Flower Shop の店先", "The place where the Flower Shop shop is")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)
        # 並びの 1 語だけが直ったときは、正しい並びを後ろに足す。
        source, before = "Coffee Shop の店内。", "A coffe and a big shop."
        repaired = generate_ai.repair_spelling(source, before)
        self.assertTrue(generate_ai.restore_ascii(source, repaired, before).endswith(", Coffee Shop"), repaired)

    def test_broken_word_goes_to_the_nearest_name(self):
        self.assertEqual(generate_ai.translate("Hiroshi が Hiroshima を歩く"), "Takashi walks Hiroshima, Hiroshi")

    def test_neighbouring_words_are_not_swallowed(self):
        """「to Koyo」は、つなぐと Tokyo に近い。正しい語の to を巻き込んで Tokyo にしない。"""
        vocab = {"▁from": 3, "▁to": 4, "▁the": 5, "▁train": 6, "▁running": 7}
        source = "Tokyo から Kyoto へ走る電車。"
        self.assertEqual(generate_ai.repair_spelling(source, self.TABLE[source], vocab), "The train running from Tokyo to Koyo.")

    def test_correct_words_are_left_alone(self):
        source = "Paint の缶と、Dance する Flowers。"
        self.assertEqual(generate_ai.repair_spelling(source, self.TABLE[source]), self.TABLE[source])
        self.assertEqual(generate_ai.translate("パステルカラーの花畑"), "Pastel-color flower garden")
        self.assertEqual(generate_ai.repair_spelling("メトロの駅", "The metro station."), "The metro station.")
        # 訳に落ちた語（Light）と綴りが近くても、翻訳モデルが 1 つの語として持つ語（night）は、正しい別の語。
        vocab = {"▁neon": 3, "▁night": 4, "▁at": 5}
        self.assertEqual(generate_ai.repair_spelling("Light のある夜", "neon at night.", vocab), "neon at night.")
        # 近い綴りの語が無ければ、今までどおり後ろに足す。
        self.assertEqual(generate_ai.translate("Tokyo の橋"), "A bridge in a town, Tokyo")


class LookClauseTest(_FakeTranslator):
    """「油絵風の、」は、後ろの句とつないで訳す。後ろの句が用語集に当たって離れたときは、決めた英語にする。"""

    TABLE = {"古い時計塔。": "An old clock tower.", "映画スタイルの、古い時計塔。": "An old clock tower in the movie style.", "ビル風の、街。": "A windy city.", "太陽花畑を走る少女。": "A girl running through a solar-flower field.",
             "風に揺れる太陽花。": "Sun flowers swaying in the wind.", "黄色い車。": "A yellow car."}
    EXTRA = "油絵サイバーパンク映画水彩画洋風和富士山縁側朝庭夜砂浜冬銭湯図書館舞妓踊る、少女が"

    def test_look_clause_is_fixed_and_separate(self):
        for text, expected in (("油絵風の、ひまわり畑", "oil painting style, sunflower field"),
                               ("サイバーパンク風の、雨の街", "cyberpunk style, rainy city"),
                               ("映画風の、古い時計塔", "An old clock tower in the movie style"), ("映画風の、雨の街", "cinematic, rainy city"),
                               ("水彩画風、古い時計塔", "watercolor painting style, An old clock tower")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)

    def test_modifiers_are_not_sent_to_the_model_alone(self):
        """修飾の句だけを訳すと I'm sorry などになる。決めた英語が無い句は、後ろの句とつないだまま訳す。"""
        for text, expected in (("洋風の、富士山", "Western style, Mount Fuji"), ("和風の、縁側", "Japanese style, veranda of a Japanese house"),
                               ("洋風の、朝", "Western style, in the morning"), ("和風の、庭", "Japanese style, garden"),
                               ("夜の、砂浜", "at night, sandy beach"), ("富士山、砂浜", "Mount Fuji, sandy beach")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)
        self.assertEqual(self.received, [])
        for text in ("冬の、富士山", "少女が、銭湯", "舞妓、踊る"):
            with self.subTest(text):
                self.received.clear()
                generate_ai.translate(text)
                self.assertEqual(self.received, [text.replace("銭湯", "図書館") + "。"])  # 銭湯は、よく知られた建物に置き換えて訳す

    def test_winds_are_not_looks(self):
        for word in ("ビル風の", "空調の", "台風の", "古い車風の"):
            with self.subTest(word):
                self.assertIsNone(generate_ai.fixed_words(word))
        self.assertEqual(generate_ai.translate("ビル風の、街"), "A windy city")

    def test_sunflowers_are_passed_in_a_form_the_model_reads(self):
        for text, expected in (("ひまわり畑を走る少女", "A girl running through a sunflower field"),
                               ("風に揺れるヒマワリ", "sunflowers swaying in the wind"), ("向日葵", "sunflower")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)


class SunflowerTest(_FakeTranslator):
    """「ひまわり」は、2 つの書き方で訳し、花の名前が残った物のうち、確からしい方を使う。"""

    TABLE = {"太陽花さんと話す。": "I'll talk to Mr. Sakura.", "チューリップさんと話す。": "I'll talk to Mr Tulip.",
             "太陽花の絵を描く画家。": "A painter who paints sunflowers.", "太陽花を描く画家。": "Painting sunflowers.",
             "太陽花油の瓶。": "A bottle of solar oil.", "太陽花の着ぐるみ。": "It's a solar flower bed.", "チューリップの着ぐるみ。": "Tulip dress.",
             "太陽花とチューリップ。": "Sunflowers and tulips.", "気象衛星ひまわりが地球を回る。": "The weather satellite circle goes around the earth."}

    def test_other_words_are_kept(self):
        for text, expected in (("ひまわりさんと話す", "talk to Mr Sunflower"), ("ひまわりを描く画家", "A painter who paints sunflowers"),
                               ("ひまわり油の瓶", "A bottle of sunflower oil"), ("ひまわりとチューリップ", "Sunflowers and tulips")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)

    def test_more_likely_translation_is_used(self):
        search, scores = generate_ai.scored_beam_search, iter((-1.29, -1.0))
        with patch.object(generate_ai, "scored_beam_search", side_effect=lambda *args: (next(scores), search(*args)[1])):
            self.assertEqual(generate_ai.translate("ひまわりの着ぐるみ"), "Sunflower dress")

    def test_name_after_kanji_is_not_the_flower(self):
        text = "気象衛星ひまわりが地球を回る"
        self.assertEqual(generate_ai.translate(text), "The weather satellite circle goes around the earth")
        self.assertEqual(self.received, [text + "。"])


class StateEndTest(_FakeTranslator):
    """「市場はにぎやか」は、句点だけを付けると、終わりの「か」が問いかけに読まれて疑問文になる。"""

    TABLE = {"市場はにぎやか。": "Is the market busy?", "市場はにぎやかだ。": "The market is busy.",
             "通りはしずか。": "Is the street clear?", "通りはしずかだ。": "The street is empty.", "笑顔はにこやか。": "Smiles are sweet.", "誰かが来るか。": "Is someone coming?",
             "にぎやかな市場。": "A busy market.", "あれは鳥か。": "Is that a bird?",
             # 「らか」は「いくらか」「どちらか」の終わりでもあるので、言い切りに直さない。
             "雲がいくらか。": "Some clouds.", "犯人はどちらか。": "Which one is it?"}

    def test_plain_states_become_statements(self):
        for text, english in self.TABLE.items():
            with self.subTest(text):
                self.received.clear()
                source = text.rstrip("。").removesuffix("だ")
                # 句点だけで言い切りに訳される文は、「だ」を足さない（笑顔はにこやかだ は A smile is a smile になる）。
                stated = f"{source}だ。" in self.TABLE
                self.assertEqual(generate_ai.translate(source), "The market is busy" if source == "市場はにぎやか" else "The street is empty"
                                 if stated else english.rstrip(".?"))
                self.assertEqual(self.received, [f"{source}。", f"{source}だ。"] if stated else [text])


class SharedWordTest(_FakeTranslator):
    """短編の全場面の指示に入る共通の語は、1 語だけで訳される。意味が変わる語は、決めた英語にする。"""

    EXTRA = "雪原舞妓雨の街"

    def test_words_the_model_mistakes_are_fixed(self):
        for word, english in (("雪原", "snowfield"), ("舞妓", "maiko"), ("雨の街", "rainy city"), ("浮世絵風", "ukiyo-e style"),
                              ("駅のホーム", "train station platform"), ("パステル調", "pastel style")):
            with self.subTest(word):
                self.assertEqual(generate_ai.translate(word), english)
        self.assertEqual(self.received, [])

    def test_moods_are_fixed(self):
        """そのままでは、幻想的が Imagination、切ない雰囲気が not cut、懐かしい雰囲気が a long time ago になる。"""
        for word, english in (("幻想的", "dreamlike"), ("幻想的な雰囲気", "dreamlike atmosphere"), ("神秘的", "mysterious"), ("懐かしい雰囲気", "nostalgic atmosphere"),
                              ("ノスタルジックな雰囲気", "nostalgic atmosphere"), ("切ない雰囲気", "bittersweet atmosphere"), ("ほのぼの", "heartwarming"),
                              ("ほのぼのとした雰囲気", "heartwarming atmosphere"), ("癒される雰囲気", "relaxing atmosphere"), ("和風の雰囲気", "Japanese-style atmosphere")):
            with self.subTest(word):
                self.assertEqual(generate_ai.translate(word), english)
        self.assertEqual(self.received, [])

    def test_looks_are_fixed_in_every_wording(self):
        """そのままでは、絵本のような絵が like a book、ジブリ風が Gybri-style、アメコミ風が A fashion of fashion になる。"""
        for word, english in (("絵本のような絵", "picture book style"), ("絵本みたいな", "picture book style"), ("油絵のようなタッチ", "oil painting style"),
                              ("水彩画っぽい", "watercolor painting style"), ("写真のような", "photorealistic"), ("ジブリ風", "Studio Ghibli style"),
                              ("アメコミ風", "American comic book style"), ("手描き風", "hand-drawn style"), ("切り絵", "paper cutout art"),
                              ("少女漫画風", "shoujo manga style"), ("セピア色", "sepia tone"), ("ストップモーション", "stop motion animation")):
            with self.subTest(word):
                self.assertEqual(generate_ai.translate(word), english)
        self.assertEqual(self.received, [])

    def test_a_look_before_the_picture_is_told_after_it(self):
        """「切り絵風の町」を 1 つの文で訳すと sawing style になる。画風は絵の全体のことなので、場面と分けて、決めた英語で添える。"""
        for text, english in (("切り絵風の雪原", "snowfield, paper cutout art style"), ("スタジオジブリ風の雪原、舞妓", "snowfield, Studio Ghibli style, maiko"),
                              ("アメコミのような雨の街", "rainy city, American comic book style")):
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), english)
        self.assertEqual(self.received, [])
        self.assertEqual(generate_ai.look_last("版画風の海を、船が進む"), "版画風の海を、船が進む", "文の途中には、差し込みません。")

    def test_a_breed_walks_alone(self):
        """猫が 1 匹に訳される工夫は、種類の名前で頼んだときにも効く。"""
        with patch.dict(self.TABLE, {"猫が歩く。": "Cats walk.", "黒い犬が走る。": "Black dogs run."}):
            self.setUp()
            self.assertEqual(generate_ai.translate("茶トラの猫が歩く"), "An orange tabby cat walks")
            self.assertEqual(generate_ai.translate("黒柴が走る"), "A black Shiba Inu dog runs")

    def test_one_person_stays_one(self):
        """1 人だけの登場人物が、ninjas、high school girls のような何人もの絵になる。店員は Hey になる。"""
        for word, english in (("忍者", "ninja"), ("女子高生", "high school girl"), ("ロボット", "robot"), ("店員", "shop clerk"), ("宇宙人", "alien"),
                              ("狼", "wolf"), ("OL、雨の街", "woman in a business suit, rainy city"), ("OL", "woman in a business suit")):
            with self.subTest(word):
                self.assertEqual(generate_ai.translate(word), english)

    def test_words_with_two_meanings_are_left_to_the_model(self):
        """「坊主、少年」の坊主は、髪型や男の子のこと。僧侶に決めると、指示に無い人が入る。"""
        self.assertIsNone(generate_ai.fixed_words("坊主"))


class PictureWordingTest(_FakeTranslator):
    """翻訳モデルが取り違え、絵が頼んだ物と違ってしまう言い方（握手の絵、熊の絵、野菜畑の絵）を直す。"""

    TABLE = {"女の子が手を振る。": "The girl shakes her hand.", "お母さんが笑顔で手を振る。": "Your mother shook her hand with a smile.",
             "おばあちゃんと孫が手を振る。": "Grandma and grandson shake hands.", "少年が手を振っている。": "The boy is waving.",
             "握手する人が手を振る。": "A person shaking hands.", "彼が手を振りほどく。": "He shakes off her hand.",
             "犬が首を振り、手を振る。": "The dog shakes his head and shakes his hand.", "二人が握手をする。": "Two people shake hands.",
             "アニメスタイルの女の子。": "A girl in an animated style.", "アニメスタイルの猫が寝ている。": "an animated cat sleeping.",
             "アニメスタイルの街。": "The city in the animation style.", "動く絵本。": "An animated picture book.",
             "花火を見る二人。": "The two who watch the fireworks.", "ベンチに座る二人。": "The two of us sitting on the bench.",
             "話す二人。": "Both of us talk.", "踊る二人の女の子。": "The two girls who dance.", "二人が踊る。": "They dance.",
             "手をつなぐ二人。": "Two people holding hands.",
             "青い空と菜の花畑。": "The blue sky and vegetable garden.", "青い空とチューリップ畑。": "The blue sky and the tulip field.",
             "菜の花が咲いている。": "The flowers of Nanaka are blooming.", "チューリップが咲いている。": "The tulips are in bloom.",
             "チューリップと菜の花。": "Tulips and flowers.", "チューリップとバラ。": "Tulips and roses.",
             "バラ畑とチューリップ。": "Rose field and tulips.",
             "太陽花と菜の花。": "Sunflower and vegetable flowers.", "太陽花とチューリップ。": "Sunflowers and Tulips.",
             "太陽花とバラ。": "Sunflowers and roses.", "チューリップと菜の花とバラ。": "Tulips, flowers, and roses.",
             "一面のチューリップ。": "A full tulip.", "嫌なのはなぜ。": "Why don't you like it?",
             "アニメスタイルの犬。": "Animating-style dog.", "アニメスタイルの海。": "Sea of Animation Style.",
             "アニメスタイルの教室。": "The animation-style classroom.", "アニメスタイルの夕焼け。": "The cartoon style sunset.",
             "アニメスタイルの城。": "The castle of animation.", "アニメスタイルに描いた犬。": "The dog you painted in a cartoon style.",
             "漫画の犬。": "A cartoon-style dog.", "カートゥーンとアニメスタイルの犬。": "Cartoon-style and anime-style dogs.",
             "カフェで話す二人。": "We'll talk at the cafe.", "砂浜で遊ぶ二人。": "They play on the beach.", "笑う二人。": "They're laughing.",
             "カフェで話す2人。": "The two we talk to at the cafe.", "カフェの二人。": "The two at the cafe.",
             "音楽を聴く二人。": "Two listening to music.", "恋する二人。": "We are two lovers.", "カフェで話す。": "We'll talk at the cafe.",
             "Weと歌う二人。": "We sing.",
             "朝日が昇るチューリップ畑。": "The tulip fields will rise in the morning.", "朝日が昇る菜の花畑。": "The flower garden where the morning sun rises.",
             "笑う女の子二人。": "Two smiling girls.", "眠る猫二人。": "Two sleeping cats.",
             "チューリップとバラの上に月が昇った。": "The moon rose on the tulips and roses.",
             "チューリップと菜の花の上に月が昇った。": "The moon has risen on the tulips and flowers.",
             "チューリップとバラと白い薔薇。": "Tulips, roses and white roses.",
             "チューリップと菜の花と白い薔薇。": "Tulips, flowers and white roses."}
    EXTRA = "風調畑ひまわりなのはナノハ"

    def expect(self, *cases):
        for text, expected in cases:
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)

    def test_waving_is_not_a_handshake(self):
        self.expect(("女の子が手を振る", "The girl waves her hand"), ("お母さんが笑顔で手を振る", "The mother waved her hand with a smile"),
                    ("おばあちゃんと孫が手を振る", "Grandma and grandson wave hands"), ("少年が手を振っている", "The boy is waving"),
                    ("犬が首を振り、手を振る", "The dog shakes his head and waves his hand"))

    def test_handshakes_and_shaking_off_are_kept(self):
        self.expect(("二人が握手をする", "Two people shake hands"), ("握手する人が手を振る", "A person shaking hands"),
                    ("彼が手を振りほどく", "He shakes off her hand"))

    def test_anime_style_is_called_anime(self):
        self.expect(("アニメ風の女の子", "A girl in an anime style"), ("アニメ調の猫が寝ている", "an anime cat sleeping"),
                    ("アニメ風の街", "The city in the anime style"), ("動く絵本", "An animated picture book"))

    def test_other_wordings_of_anime_style(self):
        self.expect(("アニメ風の犬", "anime-style dog"), ("アニメ風の海", "Sea in anime style"), ("アニメ調の教室", "The anime-style classroom"),
                    ("アニメ風の夕焼け", "The anime style sunset"), ("アニメ風の城", "The castle in anime style"),
                    ("アニメ風に描いた犬", "The dog painted in an anime style"))

    def test_cartoons_are_kept_when_they_were_asked_for(self):
        self.expect(("漫画の犬", "A cartoon-style dog"), ("カートゥーンとアニメ風の犬", "Cartoon-style and anime-style dogs"))

    def test_two_people_are_called_people(self):
        self.expect(("花火を見る二人", "Two people who watch the fireworks"), ("ベンチに座る二人", "Two people sitting on the bench"),
                    ("話す二人", "Two people talk"), ("踊る二人の女の子", "The two girls who dance"), ("手をつなぐ二人", "Two people holding hands"))

    def test_two_people_are_named_when_the_subject_is_lost(self):
        self.expect(("カフェで話す二人", "Two people talk at the cafe"), ("砂浜で遊ぶ二人", "Two people play on the beach"),
                    ("笑う二人", "Two people are laughing"), ("カフェで話す2人", "Two people we talk to at the cafe"),
                    ("カフェの二人", "Two people at the cafe"), ("音楽を聴く二人", "Two people listening to music"))

    def test_two_people_are_not_added_twice_or_without_being_asked(self):
        self.expect(("恋する二人", "two lovers"), ("カフェで話す", "talk at the cafe"), ("二人が踊る", "They dance"), ("Weと歌う二人", "We sing"))

    def test_two_of_something_else_stay_as_they_are(self):
        self.expect(("笑う女の子二人", "Two smiling girls"), ("眠る猫二人", "Two sleeping cats"))

    def test_a_moon_that_rose_and_asked_roses_are_not_rapeseed(self):
        self.expect(("チューリップと菜の花の上に月が昇った", "The moon has risen on the tulips and flowers"),
                    ("チューリップと菜の花と白い薔薇", "Tulips, flowers and white roses"))

    def test_the_morning_sun_is_not_lost_for_the_flowers(self):
        self.expect(("朝日が昇る菜の花畑", "The flower garden where the morning sun rises"))

    def test_rapeseed_flowers_are_not_vegetables(self):
        self.expect(("青い空と菜の花畑", "The blue sky and the rapeseed flower field"), ("菜の花が咲いている", "The rapeseed flowers are in bloom"),
                    ("菜の花", "rapeseed flowers"), ("菜の花畑", "rapeseed flower field"), ("チューリップと菜の花", "Tulips and rapeseed flowers"))

    def test_rapeseed_flowers_next_to_other_flowers(self):
        self.expect(("ひまわりと菜の花", "Sunflowers and rapeseed flowers"), ("菜の花畑とチューリップ", "rapeseed flower field and tulips"),
                    ("チューリップと菜の花とバラ", "Tulips, flowers, and roses"))

    def test_rapeseed_flowers_in_kana(self):
        self.expect(("なのはな", "rapeseed flowers"), ("ナノハナ畑", "rapeseed flower field"), ("なのはなが咲いている", "The rapeseed flowers are in bloom"),
                    ("青い空となのはな畑", "The blue sky and the rapeseed flower field"), ("一面のなのはな", "A full rapeseed flower"),
                    ("嫌なのはなぜ", "Why don't you like it"))


class LongInputTest(_FakeTranslator):
    """区切りの無い長い入力でも、画風の語の書き直しがすぐ終わる。終わらないと、長すぎる指示を断るまでワーカーが止まって見える。"""

    SIZE = 30000
    EXTRA = "abc def猫"

    def cases(self):
        def fill(unit):
            return (unit * (self.SIZE // len(unit) + 1))[:self.SIZE]
        return {"英字の語の連続": fill("abc def "), "英字だけ": "a" * self.SIZE, "英字と空白": fill("a "),
                "英字と空白 2 つ": fill("ab  "), "英字と記号": fill("a'"), "英字と横線": fill("a-b&c "),
                "漢字だけ": "山" * self.SIZE, "カタカナだけ": "カ" * self.SIZE, "長音だけ": "ー" * self.SIZE,
                "漢字と空白": fill("山川 "), "漢字と風": fill("山風"), "英字と風": fill("ab風"), "風だけ": "風" * self.SIZE,
                "調だけ": "調" * self.SIZE, "漢字のあとに英字": "山" * (self.SIZE // 2) + "a" * (self.SIZE // 2)}

    def test_style_rewrite_takes_time_in_proportion_to_the_length(self):
        for name, text in self.cases().items():
            with self.subTest(name):
                started = time.process_time()  # ほかの処理に待たされた時間を含めないよう、CPU 時間で測る
                generate_ai.style_suffix(text)
                self.assertLess(time.process_time() - started, 0.5)

    def test_too_long_instruction_is_refused_quickly(self):
        started = time.process_time()
        with self.assertRaisesRegex(ValueError, "日本語の指示を短くしてください。"):
            generate_ai.translate("abc def " * 2000 + "猫")
        self.assertLess(time.process_time() - started, 1.0)

    def test_long_names_are_still_rewritten(self):
        # X の長さに上限を付けても、長い作品名のあとの「風」は書き直す。
        name = "The Legend of the Seven Golden Mountains and the Silver River of Stars"
        self.assertEqual(generate_ai.style_suffix(f"{name}風の草原"), f"{name} styleの草原")
        self.assertEqual(generate_ai.style_suffix("超巨大宇宙戦艦銀河鉄道大冒険活劇浪漫時代絵巻風の街"), "超巨大宇宙戦艦銀河鉄道大冒険活劇浪漫時代絵巻スタイルの街")


class StyleWordTest(unittest.TestCase):
    """「風」「調」で終わる語のうち、画風の語だけを「スタイル」に書き直す。風の名前や調子の語は、そのまま訳に回す。"""

    STYLE = ("アニメ風 水彩画風 油絵風 漫画風 映画風 劇画風 版画風 浮世絵風 水墨画風 絵本風 鉛筆画風 サイバーパンク風 "
             "スチームパンク風 レトロ風 ゴシック風 ファンタジー風 ドット絵風 ピクセルアート風 中国風 中華風 西洋風 東洋風 "
             "北欧風 地中海風 関西風 関東風 昭和風 平成風 大正風 江戸時代風 古代風 現代風 未来風 近未来風 古民家風 神社風 "
             "学校風 舞台風 横浜風 歌舞伎風 時代劇風 特撮風 少女漫画風 少年漫画風 絵画風 写真風 実写風 人形劇風 紙芝居風 "
             "墨絵風 新聞風 雑誌風 ポスター風 ミニチュア風 ジオラマ風 クレヨン風 パステル風 ネオン風 ホラー風 ノワール風 "
             "ドキュメンタリー風 ミュージカル風 "
             "アニメ調 パステル調 セピア調 モノクロ調 レトロ調 水彩調 油絵調 劇画調 漫画調 絵本調 民謡調 演歌調 歌謡曲調 "
             "物語調 落語調 復古調 ゴシック調 アンティーク調 クラシック調 モダン調 メルヘン調 ファンタジー調 写真調 絵画調").split()
    NOT_STYLE = ("ビル風 季節風 偏西風 貿易風 太陽風 海陸風 大型台風 超大型台風 巨大台風 金屏風 銀屏風 猛烈強風 暴風 台風 強風 "
                 "春風 潮風 北風 突風 屏風 古風 和風 洋風 "
                 "絶好調 絶不調 エンジン不調 業績好調 売上順調 国際協調 不協調 栄養失調 自律神経失調 全館空調 命令口調 "
                 "演説口調 白基調 黒基調 ハ長調 ト短調 変ロ長調 暖色調 寒色調 体調 色調 順調 協調 口調 長調 短調 単調 強調 空調").split()

    def test_style_words_are_rewritten(self):
        for word in self.STYLE:
            for tail in ("の街", "な街", "に描く", "で描く", "", "、街"):
                with self.subTest(word + tail):
                    self.assertEqual(generate_ai.style_suffix(word + tail), word[:-1] + "スタイル" + tail)

    def test_words_that_are_not_styles_are_left_as_they_are(self):
        for word in self.NOT_STYLE:
            for tail in ("の街", "な街", "に揺れる旗", "で走る", "", "、街"):
                with self.subTest(word + tail):
                    self.assertEqual(generate_ai.style_suffix(word + tail), word + tail)


class RestoreAsciiTest(unittest.TestCase):
    """原文の英字の並びが訳に残っているかは、語の単位で見る。足し戻すのは 1 回だけにする。"""

    def test_a_word_is_found_only_as_a_whole_word(self):
        for source, out, expected in (
                # 綴りの崩れた語（Tokyoo、Tokio）の中に同じ字の並びがあっても、残っているとは見ない。
                ("Tokyo の夜景", "The night view of Tokyoo", "The night view of Tokyoo, Tokyo"),
                ("AI のロボット", "A fair robot", "A fair robot, AI"),
                ("Tokyo Tower の前で、Tokyo の夜景を見る", "looking at the night view of Tokyoo in front of Tokio Tower",
                 "looking at the night view of Tokyoo in front of Tokio Tower, Tokyo Tower"),
                # 複数形と、空白・横線・ピリオドの違いは、同じ語として見る。
                ("neon の街", "A city of neons.", "A city of neons."),
                ("Tシャツの少年", "A boy in a T-shirt", "A boy in a T-shirt"),
                ("skateboard に乗る", "Riding a skate board", "Riding a skate board"),
                ("R&B を歌う", "Singing R&B", "Singing R&B"),
                ("Mt. Fuji の前を走る Shinkansen", "run a race to the front of the Mt Fuji",
                 "run a race to the front of the Mt Fuji, Shinkansen")):
            with self.subTest(source=source, out=out):
                self.assertEqual(generate_ai.restore_ascii(source, out), expected)

    def test_the_same_word_is_added_once(self):
        self.assertEqual(generate_ai.restore_ascii("Tokyo から Tokyo へ走る", "Run from here to there."), "Run from here to there, Tokyo")
        # 語が全部そろっていれば、並びの違いは見ない（Tokyo を足したあとの Tokyo Tower）。
        self.assertEqual(generate_ai.restore_ascii("Tokyo の夜、Tokyo Tower が光る", "The tower shines at night"),
                         "The tower shines at night, Tokyo")


class SingleWordTest(_FakeTranslator):
    """1 語だけの単位は、翻訳モデルが取り違えやすい（空 が Empty、俯瞰 が sorry）。語の対応表で訳し、翻訳モデルに回さない。

    短編は、人物・舞台・構図の語を 1 語の単位で渡す。
    """

    WORDS = {"空": "sky", "先生": "teacher", "和風": "Japanese style", "鯉": "koi fish", "チャイム": "chime", "俯瞰": "overhead view",
             "遠景": "distant view", "正面": "front view", "横からの構図": "side view", "映画風の光": "cinematic lighting",
             "箒": "broom", "庭": "garden", "道": "road", "谷": "valley", "田んぼ": "rice paddy", "夕焼け": "sunset glow",
             "三日月": "crescent moon", "黄昏": "twilight", "女王": "queen", "勇者": "hero", "主人公": "main character",
             "柴犬": "Shiba Inu dog", "蛍": "fireflies", "空撮": "aerial shot", "接写": "macro shot", "望遠": "telephoto",
             "ローアングル": "low angle", "手持ちカメラ": "handheld camera", "アップ": "close-up", "洋風": "Western style"}

    def test_single_words_are_translated_from_the_table(self):
        for word, english in self.WORDS.items():
            with self.subTest(word):
                self.assertEqual(generate_ai.translate(word), english)
        self.assertEqual(generate_ai.translate("遠景。空、映画風の光。俯瞰"), "distant view, sky, cinematic lighting, overhead view")
        self.assertEqual(self.received, [])

    def test_the_same_word_inside_a_sentence_goes_to_the_model(self):
        for text in ("魔女が箒で空を飛ぶ", "先生が黒板に字を書く", "和風の庭で鯉が泳ぐ", "空を見上げる少女"):
            with self.subTest(text):
                self.assertEqual(generate_ai.translation_units(text), [(text, None)])


class ContentNumberTest(unittest.TestCase):
    """秒数のあとに頼む言い方と同じ語が続いても、数字が絵の内容の文は、数字も動詞も残す。"""

    def test_numbers_and_verbs_of_the_picture_are_kept(self):
        for text in ("体力は 10秒で十分", "記録は 9秒で良い", "息は 30秒で大丈夫", "猫が 3秒の長さで鳴く", "5sec と書かれた看板",
                     "5秒 と書かれた看板", "「3秒」 という文字が光る", "少年が友達に宿題を5秒で頼んだ"):
            with self.subTest(text):
                self.assertEqual(generate_ai.content_clauses(text), [text])

    def test_request_tails_are_still_removed(self):
        for text, expected in (("長さは 10秒で十分", []), ("動画は 5秒で良い", ["動画は"]), ("時間は 10秒で大丈夫です", []),
                               ("猫が歩く 10秒で十分", ["猫が歩く"]), ("猫が歩く 9秒で良いです", ["猫が歩く"]),
                               ("猫が歩く動画は 9秒で十分", ["猫が歩く動画は"]),
                               ("4秒の長さで猫が歩く", ["猫が歩く"]), ("猫が歩く 4秒の長さで", ["猫が歩く"]),
                               ("猫が歩く様子を 4秒の長さで", ["猫が歩く様子を"]),
                               ("白い犬が草原を走る 6秒で頼んだ", ["白い犬が草原を走る"]), ("白い犬が草原を走る 6秒でたのむ", ["白い犬が草原を走る"]),
                               ("桜の花びらを 4秒で頼む", ["桜の花びらを"]), ("猫が歩く動画を5秒で頼んだ", ["猫が歩く動画を"]),
                               ("5sec 猫が歩く", ["猫が歩く"]), ("猫が歩く 5sec", ["猫が歩く"])):
            with self.subTest(text):
                self.assertEqual(generate_ai.content_clauses(text), expected)


class DecorationTest(unittest.TestCase):
    """設定の語と頼む言い方に付いた飾りの記号や絵文字は、絵の内容ではない。記号だけで作り始めずに、何を書けばよいかを伝える。"""

    def translate(self, text):
        # 訳す物が無い指示は、翻訳モデルを読み込まずに決まる。
        with patch.object(generate_ai, "translator_assets", side_effect=AssertionError("model loaded")):
            return generate_ai.translate(text)

    def test_decorations_alone_are_refused(self):
        for text in ("4秒でお願いします！✨", "4秒 ★", "♪ 4秒", "4秒 👍", "© 4秒", "4秒でお願いします。🙏", "4秒 ❤", "4秒 💕", "🎵 4秒",
                     "4秒 ☆", "4秒 😊", "4秒でお願いします！！🙇", "4秒 ⭐", "4秒 💯", "4秒 🆗", "4秒 ▶", "※ 4秒", "4秒 →"):
            with self.subTest(text):
                self.assertEqual(generate_ai.picture_clauses(text), [])
                with self.assertRaises(ValueError) as caught:
                    self.translate(text)
                self.assertEqual(str(caught.exception), "絵の内容が書かれていません。何を映すかを書いてください（例: 猫が歩く 4秒）。")

    def test_emoji_of_things_are_still_passed(self):
        for text, expected in (("🐈 4秒", "🐈"), ("4秒 🌸", "🌸"), ("🌸、60fps 4秒", "🌸"), ("🐈✨ 4秒でお願いします", "🐈✨"),
                               ("🌊、🐬 5秒", "🌊, 🐬"), ("⛄ 4秒", "⛄"), ("🚗 4秒でお願いします！✨", "🚗"), ("🍜 4秒", "🍜"),
                               ("🔥 4秒", "🔥"), ("4秒 🏯 👍", "🏯 👍"), ("☀️ 4秒", "☀️"), ("👻 4秒", "👻")):
            with self.subTest(text):
                self.assertEqual(self.translate(text), expected)


class CloseUpTest(_FakeTranslator):
    """B-210: 「〜のアップ」は、「上へ」と訳されないよう、映す物だけを訳して、人と動物と花には寄りの英語を足す。「笹」は「竹」として訳す。"""

    TABLE = {"猫": "The cat.", "顔": "Face.", "女の子の笑顔。": "The girl's smile.", "笑う女の子。": "The laughing girl.", "桜の花。": "The cherry blossoms.", "女の子の手。": "The girl's hand.",
             "夕焼けの中で、猫。": "In the sunset, the cat.", "涙が流れる。": "Tears flow.", "猫の顔のアップ。": "Up the cat's face.",
             "給料のアップ。": "The pay-up.", "言葉のアップ。": "Up the word.", "写真のアップ。": "Up in the picture.",
             "猫の動画をアップする。": "Upload the cat video.", "人がアップで歌う。": "People sing up.",
             "パンダが竹を食べる。": "Pandas eat bamboo.", "パンダが笹を食べる。": "Pandas eat noodles.", "竹の葉が揺れる。": "The leaves of the bamboo shake.",
             "笹舟が流れる。": "The boat flows.", "笹川さんが歩く。": "Mr. Sasakawa walks.", "熊笹が揺れる。": "Kumazasa shakes.",
             "竹と笹。": "Bamboo and all.", "竹林でパンダが竹を食べる。": "Pandas eat bamboo in the bamboo forest.",
             "犬の鼻。": "The dog's nose.", "ラーメン。": "Ramen.", "月": "The moon.", "大きく口を開けた猫。": "The cat with its mouth wide open.", "ピアノを弾く手。": "The hand that plays the piano.",
             "閉じた目。": "Closed eyes.", "来月のアップ。": "Up next month.", "上手のアップ。": "Up well.", "髪をアップにする。": "Put her hair up.",
             "猫がアップにした。": "The cat turned up."}
    EXTRA = "どドショット映す撮シーンに4秒、横画面いっぱい大き始まる口開けてくだざお願しま作っ構図見せ"

    def expect(self, *cases):
        for text, expected in cases:
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)

    def test_faces_and_people_are_shown_whole(self):
        """close-up や face と書くと、横長の絵では目や口だけに切れる。"""
        self.expect(*((text, "The cat, head and shoulders") for text in (
                        "猫の顔のアップ", "猫の顔のどアップ", "猫の顔アップ", "猫の顔をアップで", "猫の顔をアップで映す", "猫の顔がアップになる",
                        "猫の顔のアップショット", "猫の顔のアップのシーン", "猫の顔のアップ 4秒", "猫の顔のアップ。", "猫のアップ")),
                    ("猫の横顔のアップ", "The cat, side profile, head and shoulders"), ("顔のアップ", "Face, head and shoulders"),
                    ("女の子の笑顔のアップ", "The girl's smile, head and shoulders"),
                    ("笑う女の子のアップ", "The laughing girl, head and shoulders"),
                    ("夕焼けの中で、猫の顔のアップ", "In the sunset, the cat, head and shoulders"),
                    ("猫の顔のアップ、涙が流れる", "The cat, head and shoulders, Tears flow"))

    def test_words_of_asking_are_left_out(self):
        """「〜をアップにして」「〜のアップの動画を作って」のように、頼む言葉が続いても、寄りの絵として読む。"""
        self.expect(*((text, "The cat, head and shoulders") for text in (
            "猫の顔をアップに", "猫の顔をアップにする", "猫の顔をアップにして", "猫の顔をアップにしてください", "猫の顔のアップを映して", "猫の顔のアップを映す",
            "猫の顔のアップから始まる", "猫の顔のアップの動画を作って", "猫の顔のアップの動画を作ってください", "猫の顔のアップでお願いします",
            "猫の顔のアップをお願いします", "猫の顔のアップの構図で見せて", "画面いっぱいに猫の顔のアップ", "画面いっぱいの猫の顔のアップ", "画面に大きく猫の顔のアップ")),
                    ("大きく口を開けた猫の顔のアップ", "The cat with its mouth wide open, head and shoulders"))
        self.expect(("髪をアップにする", "Put her hair up"), ("猫がアップにした", "The cat turned up"))

    def test_flowers_are_shown_close(self):
        self.expect(("桜の花のアップ", "The cherry blossoms, close-up"), ("桜の花をアップで撮る", "The cherry blossoms, close-up"),
                    ("アップ", "close-up"))

    def test_other_things_are_only_named(self):
        """手や物に close-up と書くと、切れ端だけの絵になる。名前だけで、画面いっぱいに描かれる。"""
        self.expect(("女の子の手のアップ", "The girl's hand"), ("女の子の手のアップ、涙が流れる", "The girl's hand, Tears flow"),
                    ("犬の鼻のアップ", "The dog's nose"), ("ラーメンのアップ", "Ramen"), ("月のアップ", "The moon"),
                    ("ピアノを弾く手のアップ", "The hand that plays the piano"), ("閉じた目のアップ", "Closed eyes"))

    def test_other_meanings_go_to_the_model(self):
        self.expect(("給料のアップ", "The pay-up"), ("言葉のアップ", "Up the word"), ("写真のアップ", "Up in the picture"),
                    ("来月のアップ", "Up next month"), ("上手のアップ", "Up well"),
                    ("猫の動画をアップする", "Upload the cat video"), ("人がアップで歌う", "People sing up"))

    def test_things_in_katakana_are_read_as_close_ups(self):
        for said, shown in (("スニーカーのアップ", "スニーカー"), ("腕時計の文字盤のアップ", "腕時計の文字盤"), ("剣のアップ", "剣"),
                            ("データのアップ", None), ("給料のアップ", None), ("基本のアップ", None), ("レベルのアップ", None)):
            with self.subTest(said):
                read = generate_ai.close_up(said)
                self.assertEqual(read and read[0], shown)

    def test_bamboo_grass_is_translated_as_bamboo(self):
        self.expect(("パンダが笹を食べる", "Pandas eat bamboo"), ("ぱんだが笹を食べる", "Pandas eat bamboo"),
                    ("竹林でパンダが笹を食べる", "Pandas eat bamboo in the bamboo forest"), ("笹の葉が揺れる", "The leaves of the bamboo shake"))

    def test_names_and_things_with_the_same_letter_are_kept(self):
        self.expect(("笹舟が流れる", "The boat flows"), ("笹川さんが歩く", "Mr. Sasakawa walks"), ("熊笹が揺れる", "Kumazasa shakes"),
                    ("竹と笹", "Bamboo and all"))


if __name__ == "__main__":
    unittest.main()
