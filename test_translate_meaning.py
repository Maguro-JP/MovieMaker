"""日本語の指示の英訳（moviemaker/generate_ai.py）で、動画の指示によく出る物と動きが、英文に残るか。

表の英文は、本物の翻訳モデルが返す訳。訳の良し悪しの全体は tools/mt_eval/score.py で数える。
"""
import unittest

import test_translate2
from moviemaker import generate_ai


class MeaningTest(test_translate2._FakeTranslator):
    TABLE = {
        # 言い換えたあとの文
        "蒸気の立つラーメン。": "The steamy ramen.", "ラーメンから蒸気が立ちのぼる。": "The steam rises from the ramen.",
        "蒸気が立つ味噌汁とご飯。": "steamy.",
        "アニメスタイルの少女が微笑む。": "A girl in an anime style smiles.", "桜の下に立つアニメスタイルの女の子。": "The anime-style girl standing under the cherry blossoms.",
        "青い髪のアニメスタイルの少女。": "A girl with blue hair animations.", "アニメスタイルの美少女が歌う。": "A beautiful girl with animism style sings.",
        "アニメのポスターを貼る男性。": "The man who wears the cartoon poster.", "アニメーションの教科書。": "An animation textbook.",
        "桜の花びらが落ちる。": "The cherry blossoms fall.", "花びらが風に飛ぶ。": "The petals fly in the wind.",
        "花びらが落ちる草原。": "The grass with the petals falling.", "桜の花びらの中を歩く女性。": "The woman walking in the cherry blossoms.",
        "桜の花びらが落ちて、川が流れる。": "The cherry blossoms fall and the river flows.",
        "落ち葉が風に乗って石畳に落ちる。": "The leaves fall on the wind and fall on the stone.",
        "蝶が舞う花畑。": "The flower garden where butterflies fly.", "舞妓が舞う。": "The maiko dances.",
        "滝が流れ落ちる。": "The falls fall.", "森の中の滝。": "The waterfall in the woods.", "紅葉の滝。": "Autumn colors.",
        "雪が舞う街。": "The city of snow.",
        # 英字まじりの指示と、訳の決まった癖
        "カフェで本を読む女性。": "A woman who reads at a café.", "ネオン街を走るバイク。": "A motorcycle on Neon Street.", "Tokyo Barの夜景。": "The night view of Tokyo Bar.",
        "街を歩く武士。": "A warrior walking through the city.", "剣を持つ悪魔。": "The demon with the sword.", "街を歩く侍女。": "A lady walking through the city.",
        "春の海を眺めるスーツの女性。": "The woman in the suit looking out at the spring sea.",
        "恐竜が吠える。": "The dinosaurs bark.", "犬が吠える。": "The dog barks.", "恐竜に犬が吠える。": "A dog barks at a dinosaur.",
        "母が子供の頭を撫でる。": "The mother licks the child's head on it.", "母が笑って首を振る。": "The mother shakes her neck with a smile.", "キュートに猫が踊る。": "A cute cat dance.", "クールな男。": "He's a cool guy.", "彼はクールな男。": "He's a cool guy.",
        # 訳から語が落ちる文と、足してはいけない文
        "女の子が笑いながら公園を走る。": "The girl is in the park.", "夜の街を走る車。": "The city at night.",
        "傘を持たずに歩く男性。": "A man walking alone.", "雨がやんだ街。": "The city after the storm.", "花のように笑う女性。": "A smiling woman.",
        "猫背の男性。": "A man with a bent back.", "犬二匹が眠る。": "They sleep.", "空を見る。": "Look up.", "葉の落ちた木。": "A bare tree with no leaves.",
        "海と車の歌。": "A season to care.",
        "少女と犬と馬と鳥と魚と船。": "Many friends.",
        # 動作の言い方を、正しく訳される物に直した文
        "赤ちゃんが四つん這いで進む。": "The baby crawls on all fours.", "赤ちゃんが床を這いながら笑う。": "The baby laughs while crawling on the floor.",
        "少女がブランコで遊ぶ。": "A girl plays in the swings.", "少年がブランコで遊んでいる。": "A boy is playing with Branko.", "公園のブランコ。": "The park's swinger.",
        "女性が目の涙を拭いて微笑む。": "A woman wipes tears from her eyes and smiles.", "男性が手紙を二つに引き裂いて泣く。": "A man tears the letter in two.",
        "騎士が剣を下へ振る。": "The knight swings his sword down.", "侍が刀を抜いて身構える。": "The samurai pulls out the sword and takes his position.",
        "男性が薪を二つに切る。": "The man cuts the firewood in two.", "犬がフライングディスクを追う。": "A dog chases a flying disc.",
        "バレエダンサーが回転する。": "The ballet dancer spins.", "シェフがフライパンで野菜を炒める。": "The chef will cook the vegetables in fried bread.",
        "フライパンとパン。": "Fried bread and bread.", "少女が花の匂いをかぐ。": "The girl smells of flowers.", "花の匂いがする部屋。": "A room that smells of flowers.", "男性がバラの香りをかぎながら歩く。": "A man walks with the smell of roses.",
        "女性が髪にブラシをかける。": "A woman brushes her hair.", "女性が髪を結ぶ。": "Women tie their hair.", "男性が顔を洗う。": "The men wash their faces.",
        "猫が背中を伸ばす。": "Cats stretch their backs.", "猫が自分の体をなめる。": "The cat licks itself.", "猫が爪をとぐ。": "Cats bite their claws.",
        "魔女がほうきに乗って飛ぶ。": "Witches fly on a broom.", "騎士が馬に乗って駆ける。": "The knights are running on horses.",
        "ウサギが跳ねる。": "The rabbit jumps.", "クジラが水を吹き上げる。": "The whale blows up the water.", "蝶が花の上に座る。": "The butterfly sits on the flower.",
        "二人の侍が刀で戦う。": "Two samurai fight with their swords.", "パン職人がパン生地をこねる。": "The baker rubs the dough.",
        "おばあさんが編み物をする。": "My grandmother knits.", "私のおばあさんが編み物をする。": "My grandmother knits.",
        "女性たちが踊る。": "Women dance.", "三人の女性が踊る。": "Women dance.", "女性と男性が踊る。": "Women and men dance.", "鳥が枝から飛び立つ。": "Birds fly off branches.",
        "選手が記録を破る。": "The player breaks the record.", "少年がガラスを割る。": "A boy breaks the glass."}
    EXTRA = "湯気散舞い降吹雪調風うっって"

    def test_common_words_in_letters_are_read_as_japanese(self):
        for source, expected in (("cafeで本を読む女性", "A woman who reads at a café"), ("neon街を走るbike", "A motorcycle on Neon Street"),
                                 ("Tokyo Barの夜景", "The night view of Tokyo Bar")):  # 店の名前は、そのまま
            with self.subTest(source):
                self.assertEqual(generate_ai.translate(source), expected)

    def test_who_is_in_the_movie_is_not_changed(self):
        for source, expected in (("街を歩く侍", "A samurai walking through the city"), ("剣を持つ鬼", "The oni demon with the sword"),
                                 ("街を歩く侍女", "A lady walking through the city"),
                                 ("春の海を眺める着物の女性", "The woman in the kimono looking out at the spring sea")):
            with self.subTest(source):
                self.assertEqual(generate_ai.translate(source), expected)

    def test_known_slips_are_mended(self):
        for source, expected in (("恐竜が吠える", "The dinosaurs roar"), ("犬が吠える", "The dog barks"), ("恐竜に犬が吠える", "A dog barks at a dinosaur"),
                                 ("母が子供の頭をなでる", "The mother pats the child's head"), ("母が笑って首を振る", "The mother shakes her head with a smile"), ("キュートに猫が踊る", "A cute cat dances"), ("クールな男", "a cool guy"), ("彼はクールな男", "He's a cool guy")):
            with self.subTest(source):
                self.assertEqual(generate_ai.translate(source), expected)

    def expect(self, *cases):
        for text, expected in cases:
            with self.subTest(text):
                self.assertEqual(generate_ai.translate(text), expected)

    def test_steam_is_not_hot_water(self):
        self.expect(("ラーメンから湯気が立ちのぼる", "The steam rises from the ramen"), ("湯気の立つラーメン", "The steamy ramen, rising steam"))

    def test_an_anime_girl_is_not_a_cartoon_girl(self):
        self.expect(("アニメの少女が微笑む", "A girl in an anime style smiles"), ("アニメっぽい少女が微笑む", "A girl in an anime style smiles"),
                    ("桜の下に立つアニメの女の子", "The anime-style girl standing under the cherry blossoms"))

    def test_the_anime_look_is_added_when_it_was_lost(self):
        self.expect(("青い髪のアニメの少女", "A girl with blue hair anime"), ("アニメの美少女が歌う", "A beautiful girl with animism style sings, anime style"))

    def test_an_anime_work_is_not_rewritten_as_a_style(self):
        self.expect(("アニメのポスターを貼る男性", "The man who wears the anime poster"), ("アニメーションの教科書", "An animation textbook"))

    def test_petals_and_leaves_flutter_down(self):
        self.expect(("桜が舞い散る", "The cherry blossoms fall"), ("桜の花びらが舞う", "The cherry blossoms fall"), ("花びらが風に舞う", "The petals fly in the wind"),
                    ("花が舞う草原", "The grass with the petals falling"), ("桜が舞い散って、川が流れる", "The cherry blossoms fall and the river flows"),
                    ("落ち葉が風に乗って石畳に舞い落ちる", "The leaves fall on the wind and fall on the stone"),
                    ("桜吹雪の中を歩く女性", "The woman walking in the cherry blossoms, falling cherry blossom petals"), ("雪が舞う街", "The city of snow, falling snow"))

    def test_an_act_is_not_changed_into_another_act(self):
        self.expect(("赤ちゃんがハイハイする", "The baby crawls on all fours"), ("赤ちゃんが床をハイハイしながら笑う", "The baby laughs while crawling on the floor"),
                    ("少女がブランコをこぐ", "A girl plays in the swings"), ("少女がブランコに乗る", "A girl plays in the swings"),
                    ("少年がブランコを漕いでいる", "A boy is playing on a swing"), ("公園のブランコ", "The park's swing"),
                    ("女性が涙をぬぐって微笑む", "A woman wipes tears from her eyes and smiles"), ("男性が手紙を破って泣く", "A man tears the letter in two, crying"),
                    ("騎士が剣を振り下ろす", "The knight swings his sword down"), ("侍が刀を抜いて構える", "The samurai pulls out the sword and takes his position"),
                    ("男性が薪を割る", "The man cuts the firewood in two"), ("犬がフリスビーを追う", "A dog chases a flying disc"),
                    ("バレリーナが回転する", "The ballet dancer spins"), ("シェフがフライパンで野菜を炒める", "The chef cooks the vegetables in a frying pan"),
                    ("少女が花の匂いをかぐ", "The girl smells flowers"))

    def test_one_person_stays_one(self):
        self.expect(("女性が髪を結ぶ", "A woman ties her hair"), ("男性が顔を洗う", "A man washes his face"), ("猫が伸びをする", "A cat stretches its back"),
                    ("猫が爪をとぐ", "A cat sharpens its claws"), ("魔女がほうきに乗って飛ぶ", "A witch flies on a broom"),
                    ("騎士が馬に乗って駆ける", "A knight is running on a horse"), ("おばあさんが編み物をする", "An old woman knits"))

    def test_one_hero_is_not_drawn_as_many(self):
        """「黒猫が月を見上げる」は Black cats look up at the moon と訳され、3 匹描かれていた。"""
        for text, english, told in (("黒猫が月を見上げる", "Black cats look up at the moon", "A black cat looks up at the moon"), ("狼が吠える", "Wolves howl", "A wolf howls"),
                                    ("老兵士が歩く", "Old soldiers walk", "An old soldier walks"), ("侍が夕日へ歩いていく", "The samurai are walking", "A samurai is walking"),
                                    ("侍が歩く", "The samurai walks", "The samurai walks"), ("黒猫たちが走る", "Black cats run", "Black cats run"),
                                    ("二匹の黒猫が走る", "Black cats run", "Black cats run"),
                                    ("風が吹く草原で馬が止まる", "Horses stop in the windy grass", "A horse stops in the windy grass"),
                                    ("公園で猫が顔を洗う", "Cats wash their faces in the park", "A cat washes its face in the park"),
                                    ("公園で猫が伸びをする", "In the park, cats stretch their backs", "In the park, a cat stretches its back"),
                                    ("公園で猫が獲物を狙う", "Cats in the park hunt for their prey", "A cat in the park hunts for its prey"),
                                    ("月面で宇宙飛行士が手を振る", "Astronauts wave on the moon", "An astronaut waves on the moon"),
                                    ("交差点で車が行き交う", "Cars come and go at the intersection", "Cars come and go at the intersection"), ("犬と黒猫が走る", "Dogs and black cats run", "Dogs and black cats run")):
            with self.subTest(text):
                self.assertEqual(generate_ai.one_subject(text, english), told)

    def test_a_name_without_an_act_stays_one(self):
        """短編の登場人物のような、動作の無い呼び名。Knights in silver armor のままでは、何人もの絵になる。"""
        for text, english, told in (("銀の鎧を着た騎士", "Knights in silver armor", "A knight in silver armor"), ("赤いマントの忍者", "The ninjas with red cloaks", "A ninja with red cloaks"),
                                    ("茶色い馬", "Brown horses", "A brown horse"), ("城を守る騎士", "The knights guarding the castle", "A knight guarding the castle"),
                                    ("子犬", "Puppies", "A puppy"), ("白い子猫", "White kittens.", "A white kitten."), ("子犬が走る", "Puppies run", "A puppy runs"),
                                    ("銀の鎧を着た騎士たち", "Knights in silver armor", "Knights in silver armor"), ("三人の騎士", "The knights", "The knights"),
                                    ("少女と猫", "Girls and cats", "Girls and cats"), ("騎士の城", "Knights castle", "Knights castle"), ("一人の騎士", "The knight", "The knight")):
            with self.subTest(text):
                self.assertEqual(generate_ai.one_subject(text, english), told)

    def test_several_people_stay_several(self):
        self.expect(("女性たちが踊る", "Women dance"), ("三人の女性が踊る", "Women dance"), ("女性と男性が踊る", "Women and men dance"),
                    ("鳥が枝から飛び立つ", "Birds fly off branches"), ("私のおばあさんが編み物をする", "My grandmother knits"))

    def test_acts_are_said_in_words_the_model_knows(self):
        self.expect(("女性が髪をとかす", "A woman brushes her hair"), ("猫が毛づくろいをする", "The cat licks itself"), ("ウサギがぴょんぴょん跳ねる", "The rabbit jumps"),
                    ("クジラが潮を吹く", "The whale blows up the water"), ("蝶が花にとまる", "The butterfly sits on the flower"),
                    ("侍同士が刀で斬り合う", "Two samurai fight with their swords"), ("パン職人が生地をこねる", "The baker kneads the dough"))

    def test_words_that_only_look_like_those_acts_are_kept(self):
        self.expect(("選手が記録を破る", "The player breaks the record"), ("少年がガラスを割る", "A boy breaks the glass"),
                    ("花の匂いがする部屋", "A room that smells of flowers"), ("男性がバラの香りをかぎながら歩く", "A man walks with the smell of roses"), ("フライパンとパン", "Fried bread and bread"))

    def test_other_things_that_dance_are_kept(self):
        self.expect(("蝶が舞う花畑", "The flower garden where butterflies fly"), ("舞妓が舞う", "The maiko dances"))

    def test_a_waterfall_is_named(self):
        self.expect(("滝が流れ落ちる", "The waterfall falls"), ("森の中の滝", "The waterfall in the woods"), ("紅葉の滝", "Autumn colors, waterfall"))

    def test_things_and_acts_lost_in_translation_are_added(self):
        self.expect(("湯気が立つ味噌汁とご飯", "steamy, rising steam, miso soup, rice"), ("夜の街を走る車", "The city at night, car"),
                    ("女の子が笑いながら公園を走る", "The girl is in the park, smiling, running"), ("犬二匹が眠る", "They sleep, dog"))

    def test_things_that_are_absent_or_only_compared_are_not_added(self):
        self.expect(("傘を持たずに歩く男性", "A man walking alone"), ("雨がやんだ街", "The city after the storm"), ("花のように笑う女性", "A smiling woman"),
                    ("猫背の男性", "A man with a bent back"), ("空を見る", "Look up"), ("葉の落ちた木", "A bare tree with no leaves"))

    def test_other_words_with_the_same_beginning_do_not_count(self):
        self.expect(("海と車の歌", "A season to care, car, sea"))

    def test_the_number_of_added_words_is_limited(self):
        self.expect(("少女と犬と馬と鳥と魚と船", "Many friends, girl, dog, horse, bird"))


class NothingWrongIsAdded(unittest.TestCase):
    """頼んでいない物や動作を、英文に足さないか。補う前の英文を渡して確かめる。"""

    def nothing(self, *cases):
        for source, translated in cases:
            with self.subTest(source):
                self.assertEqual(generate_ai.missing_words(source, translated), [])

    def test_a_refused_look_is_not_added(self):
        self.nothing(("アニメっぽくない、リアルな女性", "not cartoonic, A real woman"), ("アニメではなく実写の街", "not a cartoon, a real city"),
                     ("アニメ風にしないで、写真のような海", "Don't make it look like a cartoon, sea"), ("アニメっぽさを抑えた少女", "A girl"),
                     ("アニメより写実的な少女", "A more realistic girl"), ("アニメのポスターを貼る男性", "A man putting up a poster"))

    def test_a_refused_look_is_not_rewritten_as_the_look(self):
        self.assertEqual(generate_ai.plain_words("アニメみたいな絵はやめて、写実的な犬"), "アニメみたいな絵はやめて、写実的な犬")
        self.assertEqual(generate_ai.picture_words("アニメっぽくない女性", "A woman who is not a cartoon"), "A woman who is not a cartoon")

    def test_a_refusal_of_something_else_keeps_the_look(self):
        for source in ("アニメ風の少女は笑わない", "アニメ風だけど文字は出さない少女", "リアルではなくアニメ風の少女"):
            with self.subTest(source):
                self.assertEqual(generate_ai.missing_words(source, "A girl"), ["anime style"])

    def test_a_refused_look_with_ppoi(self):
        for ja, en in (("アニメっぽい絵にしないで、街を歩く女性", "A woman who walks down the street instead of using it as an animation style"),
                       ("アニメっぽい感じにしないで、公園の女性", "Don't feel like an animation, the woman in the park"),
                       ("アニメっぽい雰囲気はやめて、雨の街", "Stop the mood of animation style, it's raining town"),
                       ("アニメっぽい絵ではなく、実写の街", "not an animated style, a real town"),
                       ("アニメっぽい絵ではない、リアルな犬", "not an animated style picture, Real dog"),
                       ("アニメっぽいのは嫌、実写の女性", "don't like the cartoon style, The real woman")):
            with self.subTest(ja):
                self.assertEqual(generate_ai.missing_words(ja, en), [])

    def test_a_look_that_is_disliked_or_toned_down_is_not_added(self):
        for ja in ("アニメ風は避けて、夜の街", "アニメ風は控えて、実写の女性", "アニメ調は嫌なので、写真の犬", "アニメとは違う実写の街", "アニメ風はだめ、公園の女性"):
            with self.subTest(ja):
                self.assertNotIn("anime style", generate_ai.missing_words(ja, "A photo"))

    def test_an_asked_look_is_kept(self):
        for ja in ("アニメ風の抑えた色合いの街", "アニメ風の控えめな笑顔の少女", "アニメ風のいらいらした男性", "アニメ風の嫌そうな顔の少年", "アニメ風で違う髪色の二人の少女",
                   "アニメ風に避ける剣士"):
            with self.subTest(ja):
                self.assertIn("anime", generate_ai.picture_words(generate_ai.plain_words(ja), "A cartoon style picture") + ", ".join(generate_ai.missing_words(ja, "A cartoon style picture")))

    def test_time_before_the_snow(self):
        for ja, en in (("雪が降る数分前の空", "A few minutes before it snows"), ("雪が降る5分前の街", "The town five minutes before the snow"),
                       ("桜が散る一週間前の公園", "The park a week before the cherry blossoms were in the air")):
            with self.subTest(ja):
                self.assertEqual(generate_ai.missing_words(ja, en), [])

    def test_names_of_people_and_shops_are_not_things(self):
        self.nothing(("森さんがカフェで笑う", "Mr. Mori laughs at the cafe"), ("花ちゃんが走る", "Hana-chan runs"), ("海くんが泳ぐ", "The seaco swims"),
                     ("桜先輩が座る", "sitting"), ("森先生が話す", "Mori talks"), ("星様がお辞儀する", "He bows"), ("山君が立つ", "Yama stands"),
                     ("森 花子が歌う", "Hanako Mori sings"), ("少女の名前は花", "The girl's name is Hana"), ("森という男性", "A man named Mori"),
                     ("居酒屋「花」の看板", "The sign of the Hana tavern"), ("『星の王子さま』を読む子供", "A child reading The Little Prince"))

    def test_the_scenery_next_to_a_name_is_still_added(self):
        self.assertEqual(generate_ai.missing_words("森の中を歩く森さん", "Mr. Mori walks"), ["forest"])

    def test_a_wheelchair_is_not_a_car(self):
        self.nothing(("車いすの少女が公園で微笑む", "A girl in a wheelchair smiles in the park"), ("手押し車を押すおばあさん", "An old woman pushing a cart"),
                     ("火の車の家計簿", "A household book"), ("雪だるまと竹馬", "Frosty and stilts"), ("天の川と焼き鳥", "Milky Way and yakitori"),
                     ("花の都パリ", "Paris"), ("お茶の間の家族", "A family at home"), ("山ほどの本", "A lot of books"))

    def test_only_petals_make_a_petal_storm(self):
        self.nothing(("紙吹雪が舞う中、花束を持つ女性", "The paperstorm was going on, A woman with a bouquet"), ("紙吹雪と花を持つ選手", "Paperstorms and a player with flowers"),
                     ("紙吹雪と雪だるま", "Paperstorms and snowmen"), ("桜の下で舞う舞妓", "A maiko under the cherry blossoms"),
                     ("雪の舞台で踊る少女", "A girl dancing on a snow stage"), ("花を散りばめたドレス", "A dress with flowers"))
        self.assertEqual(generate_ai.missing_words("花吹雪の中のパレード", "The parade in the petals"), ["falling flower petals"])
        self.assertEqual(generate_ai.missing_words("吹雪の中を歩く男性", "A man walking in the wind"), ["falling snow"])

    def test_what_has_not_started_or_is_over_is_not_added(self):
        self.nothing(("雪が降る前の静かな街", "The quiet town before it snowed"), ("雪が降り始める前の空", "The sky before the snow"), ("雪が降る前夜の街", "The city the night before the snow"),
                     ("雪が降りそうな空", "going to snow"), ("もうすぐ雪が降る", "going to snow soon"), ("明日は雨が降る", "It is wet tomorrow"),
                     ("雪が降れば嬉しい", "be happy if it snowed"), ("雪が降るのを待つ少女", "The girl who waits for the snow"),
                     ("雪が降り積もった街", "The city covered with snow"), ("昨日雪が降った街", "The city where it snowed"), ("桜が散った公園", "The park"),
                     ("花びらが落ちている道", "The road with petals"), ("歌う前に息を吸う人", "A person taking a breath"), ("これから踊る少女", "A girl"))

    def test_other_ways_to_swing_the_hand_are_not_waving(self):
        self.nothing(("手を振り上げる男性", "A man who raises his hand"), ("手を振り下ろす剣士", "A swordman with his hands rolled down"),
                     ("手を振り回す子供", "A child"), ("手を振り切って逃げる少女", "A girl escapes"))
        for source in ("手を振る少女", "手を振って笑う少女", "手を振りながら笑う少女", "手を振り続ける少女の笑顔"):
            with self.subTest(source):
                self.assertEqual(generate_ai.missing_words(source, "A smiling girl"), ["waving"])

    def test_swallowing_is_not_drinking(self):
        self.nothing(("薬を飲む女性", "The woman taking the medicine"), ("薬を水で飲む男性", "The man taking the medicine"), ("息を飲む少女", "A girl gasping"),
                     ("涙を飲む選手", "The tears are in the air"))
        for source in ("水を飲む猫", "お酒を飲んでいる猫", "カフェで飲む猫"):
            with self.subTest(source):
                self.assertEqual(generate_ai.missing_words(source, "A cat"), ["drinking"])

    def test_pain_and_cracks_do_not_run(self):
        self.nothing(("少年の体に緊張が走る", "tension on the boy's body"), ("痛みが走る男性の顔", "The face of a man in pain"),
                     ("電流が少女の体を走る", "Electricity through the girl's body"), ("壁に亀裂が走る、驚く男性", "a crack in the wall, An amazing man"),
                     ("道が海沿いを走る、手前に少女", "A road by the sea, a girl in front"))
        for source in ("犬が草原を走る", "草原を走る犬", "犬二匹が走る", "犬は元気に走る"):
            with self.subTest(source):
                self.assertEqual(generate_ai.missing_words(source, "A dog"), ["running"])

    def test_acts_said_in_another_sense_are_not_added(self):
        self.nothing(("人生を振り返る老人", "An old man thinking about life"), ("心が踊る少女", "An excited girl"), ("目が泳ぐ男性", "A nervous man"),
                     ("火花が飛ぶ工場", "A factory with sparks"), ("膝が笑う登山者", "A climber"), ("何も食べない少女", "A hungry girl"),
                     ("階段の踊り場", "A landing"), ("飛ぶように売れるケーキ", "A popular cake"), ("泣くほど辛い料理", "A spicy dish"))


if __name__ == "__main__":
    unittest.main()
