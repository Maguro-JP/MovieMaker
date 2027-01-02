"""翻訳モデルが知らない物の名前を、よく知られた物で訳して戻す処理。訳の英文は、本物の翻訳モデルの出力。"""
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from moviemaker import generate_ai, named_things
from moviemaker.named_things import give_back, happening_now, lend


class NamedThingsTest(unittest.TestCase):
    def there_and_back(self, text, lent, translated, expected):
        with self.subTest(text):
            made, names = lend(text)
            self.assertEqual(made, lent)
            self.assertEqual(give_back(translated, names), expected)

    def test_the_name_comes_back_in_its_place(self):
        for case in (("鳥居の横に立つ少女", "門の横に立つ少女", "The girl standing by the gate", "The girl standing by the torii gate"),
                     ("障子を開ける女性", "窓を開ける女性", "The woman who opens the window", "The woman who opens the shoji paper screen"),
                     ("柿を食べるカラス", "りんごを食べるカラス", "A crow eating an apple", "A crow eating a persimmon"),
                     ("銀杏の横に立つ少女", "松の横に立つ少女", "A girl standing beside a pine", "A girl standing beside a ginkgo"),
                     ("蛍が飛ぶ", "蝶が飛ぶ", "Butterflies fly", "Fireflies fly"),
                     ("手裏剣を投げる忍者", "ナイフを投げる忍者", "A ninja throwing knives", "A ninja throwing shuriken throwing stars"),
                     ("浴衣の女性がかき氷を食べる", "着物の女性がアイスクリームを食べる", "A woman in a kimono eats ice cream", "A woman in a yukata eats shaved ice")):
            self.there_and_back(*case)

    def test_clothes_are_not_read_as_something_else(self):
        """そのまま訳すと、緑のエプロンは green eyebrow、パーカーの少年は Parker's boy、おさげは goodbyes になる。"""
        for case in (("緑のエプロンの女性", "緑のスカートの女性", "The woman in the green skirt", "The woman in the green apron"),
                     ("赤いエプロンの女性が料理を作る", "赤いスカートの女性が料理を作る", "A woman in a red skirt cooks", "A woman in a red apron cooks"),
                     ("白いエプロンのメイド", "白いスカートのメイド", "The maid in the white skirt", "The maid in the white apron"),
                     ("エプロンをした店員が働く", "スカートをした店員が働く", "The skirted clerk works", "The apron clerk works"),
                     ("青いパーカーの少年", "青いセーターの少年", "A boy with a blue sweater", "A boy with a blue hoodie"),
                     ("ベレー帽の画家", "帽子をかぶった画家", "A painter in a hat", "A painter in a beret"),
                     ("おさげの少女", "ポニーテールの少女", "The ponytail girl", "The pigtail girl")):
            self.there_and_back(*case)
        self.assertEqual(lend("エプロンドレスの少女")[0], "エプロンドレスの少女")
        self.assertEqual(lend("スカートとエプロンの女性")[0], "スカートとセーターの女性", "指示にある物には、置き換えません。")
        self.assertEqual(lend("パーカーさんが歩く"), ("パーカーさんが歩く", []))

    def test_breeds_of_dogs_and_cats_are_kept(self):
        """そのまま訳すと、マルチーズは cheese、ハチワレは bee-ware、シェパードは羊飼いになる。"""
        for case in (("コーギーが草原を走る", "犬が草原を走る", "A dog runs through the grass", "A Corgi dog runs through the grass"),
                     ("マルチーズが庭を走る", "犬が庭を走る", "A dog runs through the garden", "A Maltese dog runs through the garden"),
                     ("シベリアンハスキーが雪の中を走る", "犬が雪の中を走る", "A dog runs in the snow", "A Siberian Husky dog runs in the snow"),
                     ("黒柴が歩く", "黒い犬が歩く", "A black dog walks", "A black Shiba Inu dog walks"),
                     ("茶トラの猫が歩く", "猫が歩く", "A cat walks", "An orange tabby cat walks"),
                     ("ハチワレが座る", "猫が座る", "A cat sits", "A black and white tuxedo cat sits"),
                     ("ロシアンブルーが窓の外を見る", "猫が窓の外を見る", "The cat looks out the window", "The Russian Blue cat looks out the window")):
            self.there_and_back(*case)
        for said in ("ハスキーな声で歌う女性", "ベンガル虎が歩く", "ゴールデンタイムの街"):
            self.assertEqual(lend(said), (said, []), said)
        self.assertEqual(lend("トイ・プードルと犬が遊ぶ")[0], "キツネと犬が遊ぶ")
        self.there_and_back("ゴールデンレトリーバーの子犬が走る", "子犬が走る", "The puppy runs", "The golden retriever puppy runs")
        self.there_and_back("柴犬の子犬が走る", "子犬が走る", "The puppy runs", "The Shiba Inu puppy runs")
        self.there_and_back("三毛猫の子猫が眠る", "子猫が眠る", "The kitten sleeps", "The calico kitten sleeps")  # Three-headed kitten（頭が 3 つ）になる
        self.there_and_back("三毛猫の子猫", "子猫", "Kitty", "Calico kitten")

    def test_people_and_birds_by_their_names(self):
        for case in (("小学生が登校する", "高校生が登校する", "High school students are going to school", "Elementary school students are going to school"),
                     ("インコが話す", "小鳥が話す", "A bird speaks", "A parakeet speaks")):
            self.there_and_back(*case)

    def test_moods_are_said_plainly(self):
        """幻想的な森は Imagination forest、切ない表情は uncut face と訳される。"""
        for said, plain in (("幻想的な森を少女が歩く", "夢のような森を少女が歩く"), ("切ない表情の少女", "悲しい表情の少女"), ("切なそうに笑う", "悲しそうに笑う"),
                            ("大切なぬいぐるみ", "大切なぬいぐるみ"), ("ほのぼのした家族", "心温まる家族"), ("ほのぼのとした村の朝", "あたたかい雰囲気の村の朝"),
                            ("のどかな村", "穏やかな村"), ("のどかで静かな春の日", "穏やかで静かな春の日")):
            self.assertEqual(lend(said)[0], plain)

    def test_a_knight_wears_the_armor(self):
        """銀の鎧の騎士は The knights of silver armor、赤い鎧の敵は The enemy of the red armor（鎧の敵）と訳される。"""
        for said, plain in (("銀の鎧の騎士が城の門に立つ", "銀の鎧を着た騎士が城の門に立つ"), ("赤い鎧の敵", "赤い鎧を着た敵"), ("鎧の音が響く", "鎧の音が響く"), ("鎧の騎士", "鎧を着た騎士"),
                            ("銀の鎧を着た騎士", "銀の鎧を着た騎士")):
            self.assertEqual(lend(said)[0], plain)

    def test_everyday_scenes_keep_their_meaning(self):
        """そのまま訳すと、焚き火をする男は burns（燃えている）、サンドバッグは土のう、じゃれ合うは falling apart になる。"""
        for case in (("森の中で焚き火をする男", "森の中でジャンプする男", "A man jumping in the woods", "A man tending a campfire in the woods"),
                     ("バリスタがラテアートを作る", "バリスタがコーヒーを作る", "Barista makes coffee", "Barista makes a latte art"),
                     ("シェフがピザを窯に入れる", "シェフがピザをオーブンに入れる", "The chef puts the pizza in the oven", "The chef puts the pizza in the brick oven"),
                     ("サンドバッグを殴る", "ボールを殴る", "hit the ball", "hit the punching bag"),
                     ("木漏れ日の中を歩く少女", "月の光の中を歩く少女", "The girl who walks in the light of the moon",
                      "The girl who walks in the dappled sunlight through the leaves"),
                     ("孫と将棋を指す", "孫とジャンプする", "Jumping with his grandchild", "Playing shogi with his grandchild"),
                     ("宇宙船が着陸する", "ロケットが着陸する", "The rocket lands", "The spaceship lands"),
                     ("ライブハウスで演奏する", "教会で演奏する", "play in the church", "play in the live music club")):
            self.there_and_back(*case)

    def test_words_that_are_misread_are_said_plainly(self):
        for said, plain in (("猫と犬がじゃれ合う", "猫と犬が一緒に遊ぶ"), ("子猫がじゃれ合っている", "二匹の子猫が一緒に遊んでいる"), ("手をつないで歩く恋人", "ジャンプして歩くカップル"),
                            ("ハンバーガーを頬張る男性", "ハンバーガーを食べる男性"), ("ラーメンを頬張って笑う", "ラーメンを食べて笑う"), ("屋根へ飛び移った", "屋根へジャンプした"),
                            ("スマホをいじりながら歩く", "スマホを使いながら歩く"), ("マグロを解体する職人", "マグロを切る料理人"), ("馬が走り出した", "馬が走り始めた"),
                            ("少女が涙を流す", "少女が静かに泣く"), ("涙を流して微笑む少女", "涙を流して微笑む少女"), ("家を解体する職人", "家を解体する職人")):
            with self.subTest(said):
                self.assertEqual(lend(said)[0], plain)

    def test_the_way_of_shooting_is_told_apart_from_the_subject(self):
        for said, plain in (("ドローンで海岸線を空撮", "海岸線、aerial view"), ("富士山の空撮", "富士山、aerial view"), ("タイムラプスで雲が流れる", "雲が流れる、タイムラプス"),
                            ("ドローンが街の上を飛ぶ", "ドローンが街の上を飛ぶ"), ("犬がフリスビーをくわえる", "犬がフリスビーをくわえる")):
            with self.subTest(said):
                self.assertEqual(generate_ai.plain_words(said), plain)

    def test_well_known_names_in_letters_are_read(self):
        for said, plain in (("Mt. Fuji の前を走る Shinkansen", "富士山 の前を走る Shinkansen"), ("neon cityを歩く少女", "ネオン街を歩く少女"), ("Tokyo Tower の前", "Tokyo Tower の前")):
            with self.subTest(said):
                self.assertEqual(generate_ai.mixed_words(said), plain)

    def test_verbs_are_spelled_right(self):
        for said, right in (("The man fixs the tie", "The man fixes the tie"), ("A man fishs on the boat", "A man fishes on the boat"), ("The woman who drys her hair", "The woman who dries her hair"),
                            ("A girl walks in the rain", "A girl walks in the rain"),
                            ("A girl meets a elf and a one-eyed cat", "A girl meets an elf and a one-eyed cat")):
            with self.subTest(said):
                self.assertEqual(happening_now(said), right)

    def test_names_of_everyday_things_come_back(self):
        """そのまま訳すと、いちごは fox、やかんは steam、サラリーマンは Salalyman、お坊さんは boy になる。"""
        for case in (("赤いいちごを摘む女の子", "赤いりんごを摘む女の子", "The girl who picks the red apple", "The girl who picks the red strawberry"),
                     ("ストーブの上でやかんから湯気が立つ", "ストーブの上でティーポットから湯気が立つ", "The steam comes from the teapot on the stove",
                      "The steam comes from the kettle on the stove"),
                     ("夜の街を歩くサラリーマン", "夜の街を歩く医者", "A doctor walking through the city at night", "A businessman walking through the city at night"),
                     ("サラリーマンたち", "医者たち", "Doctors", "Businessmen"), ("池を泳ぐ錦鯉", "池を泳ぐ金魚", "Goldfish swimming in the pond", "Koi carp swimming in the pond"),
                     ("バスを待つ少女と軽トラ", "バスを待つ少女とトラクター", "A girl waiting for a bus and a tractor", "A girl waiting for a bus and a small white pickup truck"),
                     ("山道を走る軽トラ", "山道を走るバス", "A bus running on a mountain road", "A small white pickup truck running on a mountain road"),
                     ("砂時計が光る", "ランプが光る", "A lamp glows", "An hourglass glows"), ("りんごとみかん", "りんごとぶどう", "Apples and grapes", "Apples and mandarin oranges"),
                     ("川で竿が大きくしなる", "川で棒が曲がる", "The stick bends in the river", "The fishing rod bends in the river"),
                     ("陶芸家が壺を窯に入れる", "陶芸家が壺をオーブンに入れる", "The potter puts the pot in the oven", "The potter puts the pot in the pottery kiln"),
                     ("大きなパフェを食べる猫", "大きなアイスクリームを食べる猫", "Cats that eat big ice cream", "Cats that eat big parfait")):
            self.there_and_back(*case)

    def test_actions_come_back_in_the_same_form(self):
        """そのまま訳すと、逆立ちは stand on her feet、羽ばたくは aching、しっぽを振るは shake になる。"""
        for case in (("少女が逆立ちする", "少女がジャンプする", "A girl jumps", "A girl does a handstand"),
                     ("浜辺で逆立ちする男性", "浜辺でジャンプする男性", "A man jumping on the beach", "A man doing a handstand on the beach"),
                     ("鳥が羽ばたいている", "鳥がジャンプしている", "A bird is jumping", "A bird is flapping the wings"),
                     ("しゃがんで花を見る少女", "ジャンプして花を見る少女", "The girl who jumps and looks at the flowers", "The girl who crouches down and looks at the flowers"),
                     ("夕日の中で剣を構えた侍", "夕日の中でジャンプしている侍", "The samurai jumping in the sunset", "The samurai holding a sword in a fighting stance in the sunset"),
                     ("剣を構える騎士", "ジャンプする騎士", "Jumping knights", "Knights holding a sword in a fighting stance"),
                     ("猫が威嚇する", "猫がジャンプする", "A cat is jumping", "A cat is baring the teeth and growling"),
                     ("照れながら歌う少女", "ジャンプしながら歌う少女", "The girl who sings while jumping", "The girl who sings while blushing shyly"),
                     ("少女が太鼓を叩く", "少女がジャンプする", "A girl jumps", "A girl plays the taiko drum"),
                     ("鷹が大きく羽ばたく", "鷹が大きくジャンプする", "The hawk jumps big", "The hawk flaps the wings big"),
                     ("少女がうつむく", "少女がジャンプする", "The girl", "The girl, looking down"),
                     # そのまま訳すと、一礼は give you a kiss、あぐらは hides in a hole、指切りは cut their finger になる
                     ("執事が一礼する", "執事がジャンプする", "The butler jumps", "The butler bows politely"),
                     ("男があぐらをかく", "男がジャンプする", "A man jumps", "A man sits cross-legged"),
                     ("男が肩をすくめて笑う", "男がジャンプして笑う", "A man jumps and laughs", "A man shrugs both shoulders and laughs"),
                     ("二人が指切りをする", "二人がジャンプする", "They're jumping", "They're linking little fingers in a promise"),
                     ("少女が正座して本を読む", "少女がジャンプして本を読む", "A girl jumps and reads a book", "A girl kneels on the floor and reads a book"),
                     ("男がバイクにまたがる", "男がジャンプする", "A man jumps", "A man sits on a motorcycle"),
                     ("少女が窓から身を乗り出す", "少女が窓からジャンプする", "A girl jumps from the window", "A girl leans forward from the window"),
                     ("二人がすれ違う", "二人がジャンプする", "They're jumping", "They're walking past each other"),
                     ("少女が涙をこらえる", "少女がジャンプする", "A girl jumps", "A girl holds back tears"),
                     ("子猫が餌をねだる", "子猫がジャンプする", "A kitten jumps", "A kitten begs for food"),
                     ("ジャンプした猫がじゃれる", "ジャンプした猫がダンスする", "The cat that jumped dances", "The cat that jumped plays around")):
            self.there_and_back(*case)

    def test_actions_in_other_uses_are_left_alone(self):
        for text in ("赤い傘を差す女性", "旗が羽ばたくように揺れる", "羽ばたきながら飛び立つ白鳥", "落ち込んだ友達を励ます少女", "踊りながらしゃがむ少女", "手をつなぐ二人", "敬礼の練習"):
            with self.subTest(text):
                self.assertEqual(lend(text), (text, []))

    def test_an_umbrella_with_a_modifier_is_held(self):
        """「赤い傘を差す」は turns off a red umbrella になる。"""
        from moviemaker.generate_ai import plain_words
        for text, plain in (("赤い傘を差す女性", "赤い傘を持つ女性"), ("透明な傘をさしながら歩く", "透明な傘を持ちながら歩く"), ("黒い傘を差している男性", "黒い傘を持っている男性"),
                            ("傘を差す女性", "傘を差す女性"), ("赤い傘をさわる", "赤い傘をさわる")):
            with self.subTest(text):
                self.assertEqual(plain_words(text), plain)

    def test_a_long_instruction_is_read_quickly(self):
        """指示の長さの上限より前に通るので、長い指示で固まらせない。"""
        for text in ("あ" * 30000, "猫が歩く。" * 6000, "abc def " * 4000):
            with self.subTest(text[:8]):
                started = time.process_time()
                lend(text)
                self.assertLess(time.process_time() - started, 0.5)

    def test_every_action_has_its_forms(self):
        from moviemaker.named_things import _ACTIONS, _conjugated, _forms
        for verbs, english in _ACTIONS:
            for verb in verbs:
                with self.subTest(verb):
                    self.assertGreater(len(_forms(verb)), 2)
                    self.assertTrue(_conjugated(english, "ing").split()[0].endswith("ing"))
        for verb, form in (("しゃがむ", "しゃがんで"), ("羽ばたく", "羽ばたいて"), ("寝転ぶ", "寝転んで"), ("くるくる回る", "くるくる回って"), ("照れる", "照れて"),
                           ("敬礼する", "敬礼し"), ("はしゃぐ", "はしゃいで"), ("傘を差す", "傘を差して"), ("打ち寄せる", "打ち寄せて"), ("剣を構える", "剣を構えて")):
            self.assertIn(form, [made for made, _ in _forms(verb)])

    def test_a_lost_name_is_added(self):
        self.there_and_back("観覧車の夜景", "風車の夜景", "The night view", "The night view, Ferris wheel")

    def test_two_names_do_not_share_one_thing(self):
        """見分けられなくなるので、別の物に置き換えるか、置き換えない。"""
        self.assertEqual(lend("紫陽花とコスモス")[0], "チューリップとバラ")
        self.assertEqual(lend("チューリップとコスモスの花畑")[0], "チューリップとバラの花畑")
        self.assertEqual(lend("テーブルとこたつ"), ("テーブルとこたつ", []))

    def test_other_words_are_left_alone(self):
        for text in ("雪だるまを作る子ども", "椿油の瓶", "セミナーを受ける学生", "抹茶色の壁", "猫が窓辺で眠る", "大柿市の街並み", "駅のそばを歩く女性", "トビウオが跳ねる海", "蓮司が走る", "コマ送りの映像",
                     "いちごケーキの箱", "弁当箱を開ける男の子", "カツオ節の袋", "栗色の髪の少女"):
            with self.subTest(text):
                self.assertEqual(lend(text), (text, []))

    def test_the_translation_uses_the_names(self):
        table = {"門の前に立つ猫": "A cat standing in front of the gate"}

        class Words:
            def encode(self, text, out_type=str):
                return [text]

        with patch.object(generate_ai, "lend", wraps=lend) as lent, patch.object(generate_ai, "give_back", wraps=give_back) as back, \
                patch.object(generate_ai, "translator_assets", return_value=("", "")), patch.object(generate_ai, "stage"), \
                patch.object(generate_ai, "scored_beam_search", return_value=(0.0, [0])), \
                patch.object(generate_ai, "_load_translator") as load:
            vocab = dict.fromkeys(("門の前に立つ猫。", "鳥居の前に立つ猫", "</s>", "<pad>"), 0)
            decoder = type("Target", (), {"decode": lambda _self, _pieces: table["門の前に立つ猫"]})()
            encoder = type("Encoder", (), {"run": lambda *_args: [None]})()
            load.return_value = (vocab, {0: ""}, Words(), decoder, encoder, None)
            self.assertEqual(generate_ai.translate("鳥居の前に立つ猫"), "A cat standing in front of the torii gate")
        lent.assert_called_once()
        back.assert_called_once()

    def test_the_part_is_in_the_app(self):
        self.assertIn('("moviemaker/named_things.py", "moviemaker")', (Path(__file__).parent / "MovieMaker.spec").read_text(encoding="utf-8"))


class PlayTests(unittest.TestCase):
    """「餅つき」は caress、「綱引き」は rope、「居眠り」は doesn't sleep と訳されていた。"""

    def test_plays_are_told_as_what_is_done(self):
        for text, known, english, told in (("餅つきをする家族", "ジャンプする家族", "A family jumping", "A family pounding rice cake with a wooden mallet in a large mortar"),
                                           ("居眠りする学生", "ジャンプする学生", "A student jumping", "A student dozing off"),
                                           ("公園でお花見を楽しむ人", "公園でジャンプする人", "A man jumps in the park", "A man has a picnic under the cherry blossoms in the park")):
            with self.subTest(text):
                lent, back = lend(text)
                self.assertEqual(lent, known)
                self.assertEqual(give_back(english, back), told)

    def test_people_who_play_are_not_called_jumpers(self):
        _, back = lend("盆踊りをする人たち")
        self.assertEqual(give_back("The jumpers", back), "The people dancing in a circle in yukata around a wooden stage with paper lanterns")

    def test_names_already_in_plural_do_not_get_another_s(self):
        _, back = lend("水族館のイルカショー")
        self.assertEqual(give_back("The circuses at the aquarium", back), "The circuses at the aquarium, dolphin show with leaping dolphins")
        _, back = lend("夜の踏切")
        self.assertEqual(give_back("The bridges at night", back), "The railroad crossing with barriers at night")

    def test_sayings_the_translator_mistakes_are_said_plainly(self):
        """「銃を構えて進む兵士」は A soldier with a gun on his head、「スケボー」は snorkel、「魔法陣」は wizards と訳されていた。"""
        for text, plain in (("銃を構えて進む兵士", "銃を持って進む兵士"), ("剣を構えて走る騎士", "剣を持って走る騎士"),
                            ("髪をなびかせて走る少女", "髪を風になびかせて走る少女"), ("髪を風になびかせて走る少女", "髪を風になびかせて走る少女"),
                            ("風に髪をなびかせる少女", "髪が風に揺れる少女"), ("両手を広げて回る少女", "両手を広げて回転する少女"),
                            ("火花が散る工場", "スパークが散る工場"), ("魔法陣が光る", "魔法の円が光る"), ("花火が打ち上がる", "花火が上がる"),
                            ("夕日が沈む海", "太陽が沈む海"), ("ギターをかき鳴らして歌う", "ギターを弾いて歌う"),
                            ("ゴールを決めるサッカー選手", "ゴールに向かってボールを蹴るサッカー選手")):
            with self.subTest(text):
                self.assertEqual(lend(text), (plain, []))
        self.assertEqual(lend("剣を構えて走る侍")[0], "剣を持って走る武士")  # 動作のあとの「侍」は lady になるので、武士で訳して戻す

    def test_what_will_happen_is_told_as_happening(self):
        """「車が爆発する」は The car will explode と訳され、爆発する前の車が描かれる。"""
        for english, now in (("The car will explode", "The car explodes"), ("The rocket will be launched", "The rocket is launched"),
                             ("The flowers will bloom", "The flowers bloom"), ("The police will walk", "The police walk"), ("A child who will have a wedding", "A child who has a wedding"),
                             ("The man and the dog will run", "The man and the dog run"), ("The girl in glasses will slowly carry a bag", "The girl in glasses slowly carries a bag"),
                             ("The bus will pass", "The bus passes"), ("The boat is going to sink", "The boat sinks"),
                             ("I will run", "I will run"), ("The door will not open", "The door will not open"), ("free will", "free will")):
            with self.subTest(english):
                self.assertEqual(happening_now(english), now)

    def test_the_form_follows_the_subject(self):
        for english, now in (("The dog will always run", "The dog always runs"), ("The car will stop and explode", "The car stops and explodes"), ("This will explode", "This explodes"),
                             ("These cars will explode", "These cars explode"), ("There will be fires", "There are fires"), ("There will be a fire", "There is a fire"),
                             ("The lens will focus", "The lens focuses"), ("The geese will fly", "The geese fly"), ("The legs will move", "The legs move")):
            with self.subTest(english):
                self.assertEqual(happening_now(english), now)

    def test_scenes_of_a_story_are_said_plainly(self):
        """すするは wear、竹馬は bamboo horse、斬りかかるは will be killed、宙返りは turn around と訳されていた。"""
        for text, english, told in (("竹馬に乗る子供", "A child jumping", "A child walking on tall bamboo stilts"), ("騎士がドラゴンに斬りかかる", "The knight jumps at the dragon", "The knight swings a sword at the dragon"),
                                    ("ダンサーが宙返りする", "The dancer jumps", "The dancer does a backflip"), ("侍が刀を鞘に納める", "The samurai jumps", "The samurai puts a sword back into the sheath"),
                                    ("炎を吐いて暴れる怪獣", "A beast that breathes flames and jumps", "A beast that breathes flames and goes on a rampage"),
                                    ("田んぼに立つかかし", "A doll standing in the ranch", "A scarecrow standing in the rice paddy")):
            with self.subTest(text):
                self.assertEqual(give_back(english, lend(text)[1]), told)
        for text, plain in (("ラーメンをすする侍", "ラーメンを食べる武士"), ("バイクが疾走する", "バイクが速く走る"), ("魚市場の競り", "魚市場のオークション"), ("二人が競り合う", "二人が競り合う")):
            with self.subTest(text):
                self.assertEqual(lend(text)[0], plain)

    def test_a_pose_kept_while_standing_is_still_told_as_the_pose(self):
        for text, known in (("剣を構えて立つ騎士", "ジャンプして立つ騎士"), ("銃を構える兵士", "ジャンプする兵士"), ("尻尾を振って駆け寄る犬", "ジャンプしながら走ってくる犬")):
            with self.subTest(text):
                self.assertEqual(lend(text)[0], known)

    def test_a_wizards_staff_is_not_a_walking_cane(self):
        for text, english, told in (("杖を持つ魔法使い", "A wizard with a sword", "A wizard with a magic staff"),
                                    ("マントの騎士", "The knight in the coat", "The knight in the cape"),
                                    ("スケボーに乗る少年", "A boy on a bike", "A boy on a skateboard")):
            with self.subTest(text):
                self.assertEqual(give_back(english, lend(text)[1]), told)
        self.assertEqual(lend("杖をついて歩く老人"), ("杖をついて歩く老人", []))

    def test_trucks_are_not_tracks(self):
        """「雪道を走るトラック」は Tracks running on snowy roads と訳される。"""
        lent, back = lend("雪道を走るトラック")
        self.assertEqual(lent, "雪道を走るバス")
        self.assertEqual(give_back("Buses running on snowy roads", back), "Trucks running on snowy roads")
        for text in ("陸上のトラック競技", "トラックの荷台に乗る犬"):
            self.assertEqual(lend(text)[0], text)
        self.assertEqual(lend("軽トラックが走る")[1][0][1], "small white pickup truck")

    def test_places_and_views_keep_their_names(self):
        for text, english, told in (("人魚が海の中を泳ぐ", "The dancer swims in the sea", "The mermaid swims in the sea"),  # seaman と訳される
                                    ("オーロラと雪原", "Aurora and the desert", "Aurora and the snowy field"),  # Snow White と訳される
                                    ("水たまりを跳び越える子供", "The kid jumps in the river", "The kid jumps in the puddle"),
                                    ("遊園地のメリーゴーランド", "The windmill at the amusement park", "The merry-go-round at the amusement park"),  # Mary Goland と訳される
                                    ("馬に乗る侍", "A samurai jumping", "A samurai riding a horse")):  # A horseman となり、侍が消える
            with self.subTest(text):
                self.assertEqual(give_back(english, lend(text)[1]), told)

    def test_plays_named_alone_are_told_as_names(self):
        lent, back = lend("運動会の綱引き")
        self.assertEqual(lent, "運動会のテニス")
        self.assertEqual(give_back("The tennis at the athletic meet", back), "The tug of war at the athletic meet")  # tennis の s は複数ではない

    def test_tables_and_places_of_plays_are_left(self):
        for text in ("卓球台と少年", "書道家の部屋", "弓道場の朝"):
            with self.subTest(text):
                self.assertNotIn("テニス", lend(text)[0])

    def test_every_spelling_of_a_play_is_known(self):
        for names, english, _ in named_things._PLAYS:
            for name in named_things._whole_names(names):
                with self.subTest(name):
                    self.assertRegex(name, "^[ぁ-んァ-ヶー一-鿿]+$")
                    self.assertEqual(named_things.actions_in_english(f"子供が{name}をする"), [named_things._conjugated(english, "ing")])

    def test_work_and_crafts_keep_what_is_done(self):
        """そのまま訳すと、三つ編みは knits three knits、かんなは rope、雪かきは going to snow になる。"""
        for text, english, told in (("少女が三つ編みを編む", "A girl jumps", "A girl braids long hair"),
                                    ("職人がろくろで器を作る", "The craftsman jumps", "The craftsman shapes clay on a pottery wheel"),
                                    ("大工が木にかんなをかける", "The carpenter jumps", "The carpenter shaves a wooden board with a hand plane"),
                                    ("竜が火を吹く", "The dragon jumps", "The dragon breathes fire"),
                                    ("おじさんが雪かきをする", "The uncle jumps", "The uncle shovels snow"),
                                    ("指揮者がタクトを振る", "The conductor jumps", "The conductor waves a conductor's baton")):
            with self.subTest(text):
                self.assertEqual(give_back(english, lend(text)[1]), told)

    def test_scenes_are_said_in_words_the_model_knows(self):
        for text, easier in (("朝もやの湖に浮かぶ小舟", "朝霧の湖に浮かぶ小舟"), ("夕立のあとに虹がかかる", "雨のあとに虹がかかる"),
                             ("稲穂が風に揺れる", "稲が風に揺れる"), ("飛行機が滑走路を離陸する", "飛行機が滑走路から離陸する"),
                             ("スケートリンクで男の子が転ぶ", "氷の上で男の子が転ぶ"), ("怪獣が街を踏みつぶす", "怪獣が街を壊す"),
                             ("ロケットが炎を吹いて打ち上がる", "ロケットが空へ飛ぶ"), ("ロケットが夜空に打ち上がった", "ロケットが夜空に飛んだ")):
            with self.subTest(text):
                self.assertEqual(lend(text)[0], easier)

    def test_a_scene_told_by_its_title_has_something_to_show(self):
        """「デート」は a date、「二人の出会い」は met とだけ訳され、映る物が無い。"""
        for text, easier in (("デート、結婚式のオープニング", "カップルが一緒に街を歩く、結婚式のオープニング"), ("二人の出会い", "若い男女が出会う"),
                             ("プロポーズ、結婚式", "男性が女性に指輪を渡す、結婚式"), ("赤ちゃんが生まれて", "生まれたばかりの赤ちゃんが眠る"),
                             ("宇宙船が地球を飛び立って", None), ("デートの待ち合わせをする女性", None)):
            with self.subTest(text):
                said = lend(text)[0]
                if easier:
                    self.assertEqual(said, easier)
                else:
                    self.assertNotIn("地球を飛び立", said)
                    self.assertNotIn("カップル", said)

    def test_a_thing_at_the_end_of_a_scene_keeps_its_name(self):
        for text, english in (("夜の灯台", "lighthouse"), ("シーサー、青い海", "shisa lion statue"), ("屋台、夏祭り", "street food stall"), ("湯気の立つ湯のみ、茶畑", "Japanese teacup")):
            with self.subTest(text):
                self.assertIn(english, str(lend(text)[1]))

    def test_people_of_old_tales_and_history_are_told_by_their_looks(self):
        """桃太郎は Momoro、赤ずきんは Red trees、牛若丸は Young cows、織田信長は The manager of the castle と訳される。"""
        for said, easier in (("桃太郎が鬼と戦う", "侍の服を着た少年が鬼と戦う"), ("浦島太郎が亀に乗る", "若い漁師が亀に乗る"), ("金太郎が熊と相撲を取る", "赤いエプロンの男の子が熊と相撲を取る"),
                             ("森を歩く赤ずきんちゃん", "森を歩く赤いフードの少女"), ("一寸法師がお椀の舟で川を下る", "小さな侍がお椀の舟で川を下る"), ("弁慶が橋の上に立つ", "大きな僧侶が橋の上に立つ"),
                             ("かぐや姫が月を見上げる", "着物を着た美しい姫が月を見上げる"), ("織田信長が馬に乗る", "鎧を着た侍が馬に乗る"), ("信長さまが笑う", "鎧を着た侍が笑う"),
                             ("信長と秀吉が話す", "鎧を着た二人の侍が話す"), ("武田信玄と上杉謙信が戦う", "鎧を着た二人の侍が戦う"), ("宮本武蔵が刀を構える", "二本の刀を持った侍が刀を構える"),
                             ("坂本龍馬が海を眺める", "着物を着た侍が海を眺める"), ("紫式部が本を書く", "着物を着た長い黒髪の女性が本を書く"), ("桃太郎、犬、猿", "侍の服を着た少年、犬、猿"),
                             ("竜宮城で魚が踊る", "海の底の美しい城で魚が踊る"), ("新選組が京都の街を歩く", "青い上着を着た三人の侍が京都の街を歩く")):
            with self.subTest(said):
                self.assertEqual(lend(said), lend(easier))

    def test_words_that_only_look_like_those_names_are_left(self):
        for said in ("金太郎飴を食べる", "武蔵野の森", "武蔵小杉の駅", "桃太郎の絵本を読む子供", "家康公園を歩く", "政宗谷の滝"):
            with self.subTest(said):
                self.assertEqual(lend(said)[0].replace("東京の森", "武蔵野の森"), said)

    def test_a_flute_is_not_a_whistle(self):
        """「少年が笛を吹く」は The boy whistles（口笛）と訳される。"""
        made, back = lend("少年が笛を吹く")
        self.assertEqual((made, give_back("The boy plays the flute", back)), ("少年がフルートを吹く", "The boy plays the wooden flute"))
        for said in ("少年が口笛を吹く", "汽笛が鳴る", "警笛を鳴らす", "審判が笛を鳴らす"):
            with self.subTest(said):
                self.assertEqual(lend(said)[0], said)

    def test_the_verb_fly_is_not_read_as_an_adverb(self):
        self.assertEqual(happening_now("A rocket will fly into the sky"), "A rocket flies into the sky")
        self.assertEqual(happening_now("A rocket will slowly fly into the sky"), "A rocket slowly flies into the sky")

    def test_a_place_to_go_is_not_read_as_a_verb(self):
        """「少年が島へ向かう」が A boy thes island、「女の子が学校へ行く」が A girl schools になっていた。"""
        for english in ("A boy is going to the island", "A girl is going to school", "The businessman is going to work", "A child is going to a park", "They are going to their castle"):
            with self.subTest(english):
                self.assertEqual(happening_now(english), english)
        self.assertEqual(happening_now("The car is going to explode"), "The car explodes")

    def test_movements_are_told_as_what_is_seen(self):
        """そのままでは practice boys、drives the children on his shoulders、who can shake on a crowded train と訳される。"""
        for text, told in {"子供が泳ぐ練習をする": "子供が泳ぐ", "ピアノを弾く練習をする少女": "ピアノを弾く少女", "ダンスの練習をする": "ダンスの練習をする",
                           "父親が子供を肩車する": "父親が子供を肩に乗せて歩く", "父親が娘を肩車して歩く": "父親が娘を肩に乗せて歩く",
                           "犬が飼い主に飛びつく": "犬が飼い主に向かってジャンプする", "選手がホームランを打った": "選手がバットでボールを遠くへ打った",
                           "満員電車に揺られる会社員": "満員電車に乗っている会社員", "雷が鳴る夜の街": "稲妻が光る夜の街", "雷が鳴る": "雷が鳴る",
                           "クジラが潮を吹く": "クジラが背中から水を吹き上げる",
                           "金魚が水槽を泳ぐ": "金魚がガラスの水槽の中を泳ぐ", "金魚がガラスの水槽の中を泳ぐ": "金魚がガラスの水槽の中を泳ぐ"}.items():
            with self.subTest(text):
                self.assertEqual(lend(text)[0], told)
        self.assertEqual(lend("猫がこたつで丸くなる"), lend("猫がこたつで丸くなって眠る"))
        text, back = lend("オーロラが輝く夜空")
        self.assertEqual((text, give_back("The rainbow is shining in the night sky", back)), ("虹が輝く夜空", "The aurora is shining in the night sky"))

    def test_a_person_at_work_is_not_a_company(self):
        for text, told in (("女性会社員がコーヒーを飲む", "スーツ姿の女性がコーヒーを飲む"),
                           ("OLがパソコンを使う", "スーツ姿の女性がパソコンを使う"), ("元会社員が歩く", "元会社員が歩く"),
                           ("白いワンピースの少女が歩く", "白いドレスの少女が歩く"), ("古い洋館の廊下", "古い西洋の屋敷の廊下"),
                           ("雪山の頂上に立つ登山者", "雪に覆われた山の頂上に立つ登山者"), ("農家の男性がトマトを収穫する", "男性の農家がトマトを収穫する"),
                           ("ビールをジョッキに注ぐ", "ビールをマグに注ぐ")):
            with self.subTest(text):
                self.assertEqual(lend(text)[0], told)
        self.assertEqual(lend("会社員が駅を走る"), lend("サラリーマンが駅を走る"))
        self.assertEqual(lend("肉を鉄板で焼く"), lend("熱い鉄板の上で肉を焼く"))
        text, back = lend("紅葉の森")
        self.assertEqual(give_back("The cherry forest", back), "The red autumn leaves forest")

    def test_rain_that_stops_does_not_start(self):
        """「雨が上がる」は going to rain、「雨上がりの街」は raining in the city と、逆に訳される。"""
        for said, easier in (("雨が上がる", "雨が止む"), ("雨があがって空が晴れる", "雨が止んで空が晴れる"), ("雨が上がり、虹が出る", "雨が止み、虹が出る"),
                             ("雨が上がった街を歩く少女", "雨が止んだ街を歩く少女"), ("雨上がりの街", "雨が止んだ後の街"), ("雨上がりの森に光が差す", "雨が止んだ森に光が差し込む"), ("雨上がりに虹が出る", "雨が止んだ後に虹が出る"),
                             ("花火が上がる", "花火が上がる"), ("雨の中で凧が上がる", "雨の中で凧が上がる"), ("雨が止んだ街", "雨が止んだ街")):
            with self.subTest(said):
                self.assertEqual(lend(said)[0], easier)

    def test_petting_an_animal_is_not_licking_or_wearing(self):
        """「女性が馬をなでる」は wearing a horse、「膝の猫をなでる」は licks the cat になる。"""
        for said, easier in (("女性が馬をなでる", "女性が馬の頭を撫でる"), ("猫を優しくなでる", "猫の頭を優しく撫でる"), ("犬の背中をなでる", "犬の背中をなでる"), ("髪をなでる", "髪をなでる")):
            with self.subTest(said):
                self.assertEqual(lend(said)[0], easier)
        for text, english, told in (("猫をなでる", "Sniffing on the cat's head", "Patting the cat's head"), ("少年が犬をなでる", "A boy picks his dog's head", "A boy pats his dog's head"),
                                    ("猫をなでる", "She rubs on the head of the cat", "She pats the head of the cat"), ("犬が骨をなめる", "A dog licks a bone", "A dog licks a bone")):
            with self.subTest(english):
                self.assertEqual(generate_ai.small_slips(text, english), told)

    def test_people_and_moves_that_became_something_else(self):
        """駅員は The station、バッターは grasshoppers、もたれかかるは falls in love、つららは pain と訳される。"""
        for said, easier in (("駅員が電車を見送る", "駅の係員が電車を見送る"), ("女性が男性にもたれかかる", "女性が男性の肩に寄りかかる"), ("壁にもたれかかる男性", "壁にもたれかかる男性"),
                             ("矢が的に刺さる", "矢が的の真ん中に当たる"), ("矢が的に刺さって揺れる", "矢が的の真ん中に当たって揺れる"), ("髪を三つ編みにした少女", "ポニーテールの少女"),
                             ("相合傘で歩く二人", "一本の傘をさして歩く二人"), ("書道家が筆で字を書く", "画家が筆で文字を書く"), ("つららが光る", "ろうそくが光る")):
            with self.subTest(said):
                self.assertEqual(lend(said)[0], easier)
        self.assertEqual(give_back("The ponytail girl laughs", lend("三つ編みの女の子が笑う")[1]), "The braided-hair girl laughs")
        for said, english in (("バッターが空振りする", "swings a baseball bat through empty air"), ("選手がガッツポーズをする", "pumps one fist in victory"), ("子供がでんぐり返しをする", "does a forward roll"),
                              ("カップルが相合傘で歩く", "walks close together under one umbrella"), ("少女が三つ編みをする", "braids long hair")):
            with self.subTest(said):
                self.assertIn(english, give_back("A person jumps", lend(said)[1]))

    def test_moods_and_weather_are_not_read_as_something_else(self):
        """そのままでは、もたれるが falls against、しとしと降るが raining hard になる。"""
        for said, english in (("男の子が目をこする", "rubs both eyes"), ("目をこすって起きる子猫", "rubs both eyes"), ("少女が膝を抱えて座る", "sits hugging both knees"),
                              ("壁にもたれて本を読む女性", "leans against the wall"), ("犬が水をぶるぶる振り払う", "shakes the water off the body"), ("馬が駆け抜ける", "runs at full speed"),
                              ("女性が投げキッスをする", "blows a kiss"), ("男の子が滑り台を滑る", "slides down a playground slide"), ("男性がうなだれる", "hangs the head down sadly")):
            with self.subTest(said):
                self.assertIn(english, give_back("A person jumps", lend(said)[1]))
        for said, easier in (("夕日が沈む", "太陽が沈む"), ("星が流れる", "流れ星が空を飛ぶ"), ("流れ星が流れる", "流れ星が空を飛ぶ"), ("男性が驚いて飛び上がる", "男性が驚いてジャンプする"),
                             ("風が草原を駆け抜ける", "風が草原を吹く"), ("頭をこする", "頭をこする")):
            with self.subTest(said):
                self.assertEqual(lend(said)[0], easier)
        for said in ("雨がしとしと降る", "小雨が降る", "虹がかかる"):
            self.assertIn(said, generate_ai._LONE_WORDS)

    def test_a_time_lapse_is_not_a_style(self):
        for said, meant in (("花が枯れる、タイムラプス風に", "花が枯れる、タイムラプス"), ("タイムラプス風に、花が咲く", "タイムラプス、花が咲く"), ("夜景、タイムラプス風。", "夜景、タイムラプス。")):
            self.assertEqual(generate_ai._LAPSE.sub(lambda found: found[1] + "タイムラプス", said), meant)

    def test_famous_places_keep_their_names(self):
        """姫路城は Her Royal Highness、通天閣は Prime Minister、清水寺は意味の無い綴り、札幌は Yokohama と訳される。"""
        for case in (("姫路城", "塔", "Tower", "Himeji Castle"), ("清水寺、京都", "教会、京都", "The church, Kyoto", "The Kiyomizu-dera temple, Kyoto"),
                     ("札幌の時計台", "東京の時計台", "The clock tower in Tokyo", "The clock tower in Sapporo"), ("東京と新宿の夜景", "東京と大阪の夜景", "The night view of Tokyo and Osaka", "The night view of Tokyo and Shinjuku"),
                     ("日光の紅葉", "東京の紅葉", "Tokyo's red leaves", "Nikko's red leaves"), ("日光の差す部屋", "日光の差す部屋", "The room with sunlight", "The room with sunlight")):
            with self.subTest(case[0]):
                made, back = lend(case[0])
                self.assertEqual((made, give_back(case[2], back)), (case[1], case[3]))

    def test_words_of_a_promotion_movie(self):
        for said, easier in (("カフェの外観", "カフェの外側"), ("外観、カフェ", "建物の外側、カフェ"), ("店内、カフェ", "店の中、カフェ"), ("女将が手を振る", "着物の女性が手を振る"), ("猫の動画", "猫"), ("防犯カメラの動画", "防犯カメラの動画"), ("廃病院を歩く女性、ホラー", "廃病院を歩く女性、不気味な雰囲気"), ("起きる、朝のルーティン", "起きる、朝の時間"),
                             ("選手がドリブルする", "選手がボールを蹴りながら走る"), ("選手がドリブルして走る", "選手がボールを蹴りながら走る"), ("バスケ選手がドリブルする", "バスケ選手がドリブルする"), ("ゴールが決まる", "ボールがゴールに入る"), ("二人の侍が斬り合う", "二人の侍が刀で戦う"), ("子供がそりで滑る", "子供が馬車で滑る"), ("猫がのっそり歩く", "猫がのっそり歩く"), ("猫が走る、構図は俯瞰", "猫が走る、上空からの眺め"), ("猫が走る、カメラは横から", "猫が走る、横からの眺め"), ("猫が走る、カメラは横からゆっくり近づく", "猫が走る、カメラは横からゆっくり近づく"), ("女の子がくるっと回る", "女の子がくるりと一回転する"), ("男がパソコンに向かっている", "男がパソコンを使っている"), ("観客が沸く", "観客が歓声を上げる"), ("選手がシュートを打つ", "選手がボールをゴールに向かって蹴る"), ("うちの猫みたいな三毛猫が窓の外を見る", "猫が窓の外を見る"), ("子猫が箱から顔を出す", "子猫が箱の中から外を見る"), ("ホームで女性が降りる", "駅のホームで女性が降りる"), ("駅のホームで待つ", "駅のホームで待つ"),
                             ("板前が寿司を握る", "寿司職人が寿司を握る"), ("スタッフが接客する", "スタッフがお客さんと話す"), ("店員が接客している", "店員がお客さんと話している")):
            with self.subTest(said):
                self.assertEqual(lend(said)[0], easier)
        for text, english, told in (("指輪を交換する", "The bride and groom replace the ring", "The bride and groom exchange rings"), ("タイヤを交換する", "A man replaces the tire", "A man replaces the tire"), ("バスケットボールをドリブルする少年", "A boy who drives basketball at the gym", "A boy who dribbles a basketball at the gym"), ("店主が生地をこねる", "The storekeeper twists the dough", "The storekeeper kneads the dough"), ("少女が猫と別れる", "A girl breaks up with a cat", "A girl waves goodbye to a cat")):
            self.assertEqual(generate_ai.small_slips(text, english), told)

    def test_hair_in_the_wind_and_pom_poms(self):
        self.assertEqual(lend("風で髪がなびく女性")[0], "髪が風になびく女性")
        self.assertEqual(lend("マントがなびく")[0], "コートが風に揺れる")  # マントは、コートに置き換えて訳して戻す
        self.assertEqual(generate_ai.small_slips("チアリーダーがポンポンを持って踊る", "The cheerleader dances with a pontoon"), "The cheerleader dances with pom-poms")
        self.assertEqual(generate_ai.small_slips("浮き橋を渡る", "Crossing a pontoon"), "Crossing a pontoon")

    def test_food_is_cooked_and_not_burnt(self):
        for text, english, told in (("シェフがステーキを焼く", "The chef burns the steak", "The chef grills the steak"),
                                    ("肉を鉄板で焼く", "The meat is baked with iron", "The meat is grilled with a hot iron griddle"),
                                    ("ステーキが焼ける", "The steak burns", "The steak grills"),
                                    ("屋台で焼きそばを焼く男性", "A man burning yakisoba noodles", "A man grilling yakisoba noodles"),
                                    ("目玉焼きを焼く", "Burn the fried egg", "Fry the fried egg"),
                                    ("パン職人がパンを焼く", "The baker burns bread", "The baker bakes bread"),
                                    ("肉が焼け焦げる", "The meat burns", "The meat burns"), ("家が焼ける", "The house burns", "The house burns"),
                                    ("魚を持つ男と焼ける家", "The house burns", "The house burns")):
            with self.subTest(text):
                self.assertEqual(generate_ai.small_slips(text, english), told)

    def test_black_hair_is_not_a_black_head(self):
        self.assertEqual(generate_ai.picture_words("黒髪の姫が踊る", "The black-headed princess dances"), "The black-haired princess dances")
        self.assertEqual(generate_ai.picture_words("ユリカモメが飛ぶ", "A black-headed gull flies"), "A black-headed gull flies")

    def test_an_unknown_man_is_not_a_relative(self):
        for text, english, told in (("おじさんが公園で犬と遊ぶ", "The uncle plays with dogs in the park", "The middle-aged man plays with dogs in the park"),
                                    ("おじさんが雪かきをする", "Uncle's shoveling snow", "A middle-aged man's shoveling snow"),
                                    ("おじさんたちが酒を飲む", "The uncles drink", "The middle-aged men drink"),
                                    ("おばさんが買い物をする", "An aunt does shopping", "A middle-aged woman does shopping"),
                                    ("僕のおじさんが笑う", "My uncle laughs", "My uncle laughs")):
            with self.subTest(text):
                self.assertEqual(generate_ai.picture_words(text, english), told)


if __name__ == "__main__":
    unittest.main()
