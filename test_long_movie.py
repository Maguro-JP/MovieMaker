"""5 秒より長い動画と、続けて起きる場面のある指示を、場面に分けて作って 1 本につなぐこと。

場面ごとに文章から作る動きは、Wan 2.1（wan）で確かめる。Wan 2.2 A14B（wan14）は、2 場面目からを、前の場面の終わりから
続けて作る（test_follow_scene.py）。
"""
from dataclasses import replace
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from moviemaker import long_movie, own_picture, scene_redo
from moviemaker.instruction import InstructionJob, Request
from moviemaker.pipeline import ffmpeg_run


class SplitTest(unittest.TestCase):
    LONG = "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく"

    def parts(self, text, engine="wan", seconds=None):
        told, prompt = long_movie.read(text)
        return [part for part, _ in long_movie.split(prompt, seconds or told, engine)]

    def test_events_become_scenes_in_the_written_order(self):
        for text, scenes in (
                ("黒猫が路地裏を歩き、最後に少女と出会う", ["黒猫が路地裏を歩き", "路地裏で黒猫が少女と出会う"]),
                ("侍が刀を抜いて、敵に斬りかかり、最後に夕日を見つめる、実写風", ["侍が刀を抜いて、実写風", "侍が敵に斬りかかり、実写風", "侍が夕日を見つめる、実写風"]),
                ("ロボットが目を覚ます。立ち上がって歩き出す。街を見下ろす", ["ロボットが目を覚ます", "ロボットが立ち上がって歩き出す", "ロボットが街を見下ろす"]),
                ("猫がジャンプする。その後、犬が吠える", ["猫がジャンプする", "犬が吠える"]),
                ("a girl opens the door, then walks into the garden", ["a girl opens the door", "a girl walks into the garden"])):
            for engine in ("wan", "wan14", "turbo"):
                with self.subTest(text, engine=engine):
                    self.assertEqual(self.parts(text, engine), scenes)

    def test_a_close_up_of_a_thing_is_its_own_scene(self):
        """「文字盤のアップ」を全体の説明と読むと、ほかのどの場面にも混ざる。"""
        for text, scenes in (
                ("商品紹介の動画。黒い背景に腕時計が回転する。文字盤のアップ。腕につけた男性 15秒", ["黒い背景に腕時計が回転する", "文字盤のアップ", "腕につけた男性"]),
                ("新しいスニーカーのCM。朝の街を走る若者。水たまりを踏む。スニーカーのアップ 15秒",
                 ["朝の街を走る若者、新しいスニーカー", "朝の街で若者が水たまりを踏む、新しいスニーカー", "スニーカーのアップ、朝の街、新しいスニーカー"]),
                ("手紙のアップ。少女が手紙を読む。涙が落ちる 15秒", ["手紙のアップ", "少女が手紙を読む", "涙が落ちる、少女"])):
            with self.subTest(text):
                self.assertEqual(self.parts(text, "turbo"), scenes)

    def test_seasons_and_times_in_a_row_are_told_one_by_one(self):
        for text, scenes in (("春は桜、夏は海、秋は紅葉、冬は雪の日本の四季 20秒", ["春の桜、日本", "夏の海、日本", "秋の紅葉、日本", "冬の雪、日本"]),
                             ("朝は公園、昼はカフェ、夜はバー 15秒", ["朝の公園", "昼のカフェ", "夜のバー"])):
            with self.subTest(text):
                self.assertEqual(self.parts(text, "turbo"), scenes)

    def test_pictures_in_a_row_are_shown_one_by_one(self):
        for text, scenes in (
                ("夏祭りの動画、屋台、金魚すくい、花火の順で", ["屋台、夏祭り", "金魚すくい、夏祭り", "花火、夏祭り"]),
                ("新商品のスニーカーの15秒CM。走る足元、ジャンプ、最後にロゴ", ["走る足元、新商品のスニーカー", "ジャンプ、新商品のスニーカー", "ロゴ、新商品のスニーカー"]),
                ("結婚式のムービー。二人の出会い、デート、プロポーズ", ["二人の出会い、結婚式", "デート、結婚式", "プロポーズ、結婚式"]),
                ("旅行の思い出動画、京都の寺、着物の女性、抹茶を飲む", ["京都の寺、旅行の思い出", "着物の女性、京都の寺、旅行の思い出", "京都の寺で着物の女性が抹茶を飲む、旅行の思い出"]),
                ("朝の街、昼の公園、夜のバー", ["朝の街", "昼の公園", "夜のバー"]),
                ("まず夕焼けの海、次に砂浜を歩くカップル、最後に星空", ["夕焼けの海", "砂浜を歩くカップル", "星空、砂浜"]),
                ("春夏秋冬の田んぼの移り変わり", ["春の田んぼ", "夏の田んぼ", "秋の田んぼ", "冬の田んぼ"]),
                ("京都の四季の動画", ["春の京都", "夏の京都", "秋の京都", "冬の京都"])):
            with self.subTest(text):
                self.assertEqual(self.parts(text, "turbo"), scenes)

    def test_things_in_one_picture_stay_together(self):
        for text in ("カフェ、窓際の席、少女が本を読む", "猫の動画。白い毛、青い目、長いしっぽ", "夜の街、冬の空、歩く女性", "昼の公園、噴水、桜、親子",
                     "ホラー映画風、暗い廊下、少女が立っている", "四季の森の動画"):
            with self.subTest(text):
                self.assertEqual(self.parts(text, "turbo"), [text])

    def test_the_length_of_each_scene_makes_the_whole_length(self):
        for text, seconds in (("朝の街、昼の公園、夜のバーをそれぞれ5秒ずつ", 15), ("森、海、砂漠を各3秒で", 9), ("犬が走る。猫が寝る。1場面5秒ずつ", 10),
                              ("犬が走る。猫が寝る。各シーン５秒", 10), ("猫が走る、5秒ずつ", 5), ("猫が走る。寝る。10秒", 10)):
            with self.subTest(text):
                self.assertEqual(long_movie.read(text)[0], seconds)
                self.assertNotIn("秒", long_movie.read(text)[1])

    def test_minutes_are_the_length_wherever_they_are_written(self):
        """文の途中の「1分くらいの」を読まず、頼まれた 1 分ではなく 4 秒で作っていた。"""
        for text, seconds, prompt in (
                ("猫が主人公の1分くらいの冒険物語", 60, "猫が主人公の冒険物語"), ("1分くらいで桃太郎の話を作って", 60, "桃太郎の話を作って"),
                ("少年が旅に出る2分くらいのアニメ", 120, "少年が旅に出るアニメ"), ("1分ほどの、海辺を歩く少女の映像", 60, "海辺を歩く少女の映像"),
                ("少年が旅に出る。竜に会う。合わせて1分", 60, "少年が旅に出る。竜に会う"), ("二分くらいの昔話を作って", 120, "昔話を作って"),
                ("1 minute video of a cat running", 60, "video of a cat running"),
                ("猫が走る 長めに", long_movie.LONGER, "猫が走る"), ("もっと長い動画で猫が走る", long_movie.LONGER, "猫が走る"),
                ("猫が走る できるだけ長く", long_movie.LONGEST, "猫が走る")):
            with self.subTest(text):
                self.assertEqual(long_movie.read(text), (seconds, prompt))
        self.assertEqual(long_movie.read("猫が走る できるだけ長く", "wan22")[0], long_movie.longest("wan22"))

    def test_the_length_after_the_title_is_not_shown(self):
        """「カフェの紹介動画を1分で。外観、店内」の「紹介動画を1分で」が、どの場面にも付いていた。"""
        for text, seconds, scenes in (("カフェの紹介動画を1分で。外観、店内、コーヒーを淹れる様子の順に", 60, ["外観、カフェ", "店内、カフェ", "コーヒーを淹れる、カフェ"]),
                                      ("犬の動画を20秒で。公園を走る。ボールをくわえる。", 20, ["犬が公園を走る", "公園で犬がボールをくわえる"]),
                                      ("旅館のPRを30秒で。玄関、温泉、料理", 30, ["玄関、旅館", "温泉、旅館", "料理、旅館"]),
                                      ("京都の観光動画を30秒で作って。清水寺、竹林、金閣寺", 30, ["清水寺、京都", "竹林、京都", "金閣寺、京都"]),
                                      ("カフェの紹介動画を作って。外観、店内、ケーキ", 12, ["外観、カフェ", "店内、カフェ", "ケーキ、カフェ"])):
            with self.subTest(text):
                length, prompt = long_movie.read(text)
                self.assertEqual((length, long_movie.scenes(prompt)), (seconds, scenes))
        for text, prompt in (("30秒で猫の動画", "猫の動画"), ("猫の動画、30秒で", "猫の動画"), ("桃太郎の動画を1分で", "桃太郎の動画"), ("少女がビデオを10秒で巻き戻す。部屋を出る。", "少女がビデオを10秒で巻き戻す。部屋を出る。"), ("男が映像を見て泣く", "男が映像を見て泣く")):
            with self.subTest(text):
                self.assertEqual(long_movie.read(text)[1], prompt)

    def test_the_one_they_are_with_is_told_in_every_scene(self):
        """場面は別々に作るので、「一緒に遊ぶ」「追いかける」だけでは、相手が映らない。"""
        for text, told in (("少女が森で猫と出会う。一緒に遊ぶ。夜になり別れる。", ["少女が森で猫と出会う", "森で少女が猫と一緒に遊ぶ", "森で少女が夜に猫と別れる"]),
                           ("少年が犬を拾う。家に連れて帰る。一緒に寝る。", ["少年が犬を拾う", "少年が家に犬を連れて帰る", "少年が犬と一緒に寝る"]),
                           ("猫が魚を盗む。店主が追いかける。", ["猫が魚を盗む", "店主が猫を追いかける"]),
                           ("警察官が泥棒を見つける。追いかける。捕まえる。", ["警察官が泥棒を見つける", "警察官が泥棒を追いかける", "警察官が泥棒を捕まえる"]),
                           ("犬が迷子になる。飼い主が探す。再会して抱き合う。", ["犬が迷子になる", "飼い主が犬を探す", "犬と飼い主が再会して抱き合う"]),
                           ("少年がボールを見つける。追いかける。", ["少年がボールを見つける", "少年がボールを追いかける"]),
                           ("男の子が公園で女の子と知り合う。二人でブランコに乗る。", ["男の子が公園で女の子と知り合う", "公園で男の子と女の子が二人でブランコに乗る"]),
                           ("漁師が網を投げる。大きな魚がかかる。港に帰る。", ["漁師が網を投げる", "大きな魚がかかる", "漁師が港に帰る"])):
            with self.subTest(text):
                self.assertEqual(long_movie.scenes(text), told)

    def test_no_partner_is_added_where_one_is_written_or_not_needed(self):
        for text, told in (("少女が歌う。友達と一緒に踊る。", ["少女が歌う", "少女が友達と一緒に踊る"]), ("兄と妹が海へ行く。一緒に泳ぐ。", ["兄と妹が海へ行く", "兄と妹が一緒に泳ぐ"]),
                           ("母がケーキを焼く。子供たちが喜ぶ。みんなで食べる。", ["母がケーキを焼く", "子供たちが喜ぶ", "子供たちがみんなで食べる"])):
            with self.subTest(text):
                self.assertEqual(long_movie.scenes(text), told)

    def test_the_title_tells_who_is_in_the_movie(self):
        """題名にしか人が書かれていない動画。人がいないと、場面ごとに別の人になる。"""
        for text, told in (("料理動画。玉ねぎを切る。フライパンで炒める。", ["料理人が玉ねぎを切る", "料理人がフライパンで炒める"]), ("赤ちゃんの成長の動画。ハイハイする。歩く。", ["赤ちゃんがハイハイする", "赤ちゃんが歩く"]),
                           ("商品の使い方を説明する動画。箱を開ける。電源を入れる。", ["箱を開ける", "電源を入れる"])):
            with self.subTest(text):
                self.assertEqual(long_movie.scenes(text), told)

    def test_a_hero_counted_in_figures(self):
        """1.6.9 は、置き換えの書式の \\1 と、3人の 3 がつながり、エラーで止まった。"""
        for text, told in (("3人の女の子が走る。転ぶ。", ["3人の女の子が走る", "3人の女の子が転ぶ"]),
                           ("1人の男が砂漠を歩く。後ろに影が立つ。", ["1人の男が砂漠を歩く", "砂漠で1人の男の後ろに影が立つ"]),
                           ("\\gの男が歩く。座る。", ["\\gの男が歩く", "\\gの男が座る"])):
            with self.subTest(text):
                self.assertEqual(long_movie.scenes(text), told)

    def test_any_hero_goes_through(self):
        """数字、記号、書式の文字で始まる主役でも、エラーで止まらない。"""
        for hero in ("5人の兵士", "３匹の子豚", "\\1の男", "\\gの女", "(男の子", "[猫", "*犬", "?の少年", "$の男", "{name}", "%sの侍", "+の犬", "🐱"):
            for text in ("{}が走る。転ぶ。後ろに影が立つ。", "{}が犬を見つけて、仲良くなって、一緒に走る。", "主人公は{}。町を歩く。手が肩をつかむ。", "{}が海に着いて靴を脱いで波を見る", "{}の一日。起きる。働く。寝る。", "{}とロボットがダンスをして、片方が壊れて、もう片方が直してあげる"):
                with self.subTest(hero=hero, text=text):
                    said = text.replace("{}", hero)
                    self.assertTrue(all(long_movie.scenes(said)))
                    long_movie.read(said)

    def test_no_name_is_put_into_a_replacement_form(self):
        """書かれた名前を、置き換えの書式（\\1 のある文字列）に入れない。数字や \\ で始まる名前で止まる。関数で組み立てる。"""
        import pathlib
        import re
        for file in sorted((pathlib.Path(long_movie.__file__).parent).glob("scene_*.py")):
            with self.subTest(file.name):
                self.assertEqual(re.findall(r"""sub\((?:r?f?["'][^"']*["'], ?)?(?:rf|fr)"[^"]*(?:\\\d[^"]*\{|\{[^"]*\\\d)[^"]*"(?=, (?:text|event|said|_)|, [a-z]+\))""", file.read_text(encoding="utf-8")), [])

    def test_a_way_of_asking_is_not_filmed(self):
        """「帰る感じで」「猫が主人公の30秒」が、どの場面にも付くと、続く出来事が 1 つの画面に混ざる。"""
        for text, told in (("猫が主人公の30秒の動画を作って。朝起きて、ご飯を食べて、夕方家に帰る感じで。", ["猫が朝起きて", "猫がご飯を食べて", "猫が夕方家に帰る"]),
                           ("カフェで働く女性の一日を30秒で。開店準備、コーヒーを淹れる、閉店後にほっと一息。", ["カフェで働く女性が開店準備をする", "カフェで働く女性がコーヒーを淹れる", "カフェで働く女性が閉店後にほっと一息つく"]),
                           ("魔法使いの女の子が主人公で、森で迷って、妖精に助けられて、空を飛んで帰る話。", ["魔法使いの女の子が森で迷って", "森で魔法使いの女の子が妖精に助けられて", "森で魔法使いの女の子が空を飛んで帰る"]),
                           ("腕時計のアップから始まって、つけている男性の手元、最後にロゴっぽく時計だけを映して。", ["腕時計のアップ", "腕時計をつけている男性の手元", "ロゴっぽい時計"]),
                           ("主人公は高校生の男子。学校の屋上で空を見上げて、紙飛行機を飛ばして、それが街の上を飛んでいくところを映して。", ["高校生の男子が学校の屋上で空を見上げて", "学校の屋上で高校生の男子が紙飛行機を飛ばして", "紙飛行機が街の上を飛んでいく"]),
                           ("女の人が海辺を歩いてて、風で帽子が飛ばされて、男の人が拾ってくれる、みたいな感じ。", ["女の人が海辺を歩いていて", "海辺で風で帽子が飛ばされて", "海辺で男の人が帽子を拾ってくれる"]),
                           ("結婚式で流す動画を作りたいです。二人の出会い、デート、プロポーズ、結婚式の順番で。", ["二人の出会い", "デート", "プロポーズ", "結婚式"]),
                           ("ヒーローが怪獣と戦う動画作って！最初は負けそうになるけど最後は必殺技で勝つ！", ["ヒーローが怪獣と戦う", "ヒーローが負けそうになる", "ヒーローが必殺技で勝つ"]),
                           ("子犬と子猫が仲良くなるまで。最初はケンカして、最後は一緒に寝る。", ["子犬と子猫がケンカして", "子犬と子猫が一緒に寝る"]),
                           ("刑事が犯人を追いかける。犯人が隣のビルに飛び移る。刑事も飛ぶ。", ["刑事が犯人を追いかける", "犯人が隣のビルに飛び移る", "刑事が飛ぶ"]),
                           ("女の子が泣く。男の子が新しい風船をくれる。", ["女の子が泣く", "男の子が女の子に新しい風船を渡す"]),
                           ("宇宙飛行士が月に着陸して旗を立てて地球を見る", ["宇宙飛行士が月に着陸して", "宇宙飛行士が旗を立てて", "宇宙飛行士が地球を見る"]),
                           ("桜→ひまわり→紅葉→雪、と季節が変わっていく同じ公園のベンチ", ["桜と公園のベンチ", "ひまわりと公園のベンチ", "紅葉と公園のベンチ", "雪と公園のベンチ"]),
                           ("パン屋の朝。生地をこねて、オーブンに入れて、焼きあがって、お店に並べる。", ["パン職人が生地をこねて", "パン職人がオーブンに入れて", "パンが焼きあがって", "パン職人がお店に並べる"]),
                           ("料理の動画お願い。カレー。じゃがいもの皮をむいて、野菜を切って、ご飯にかけて完成。", ["料理人がジャガイモの皮をむいて", "料理人が野菜を切って", "料理人がカレーをご飯にかけて"]),
                           ("トラックの運転手が荷物を積む。ラーメンを食べる。", ["トラックの運転手が荷物を積む", "トラックの運転手がラーメンを食べる"]),
                           ("バスケの試合。少年がシュートを打つ。みんなが喜ぶ。", ["少年がバスケットボールをゴールに投げる、バスケの試合", "みんなが喜ぶ、バスケの試合"]),
                           ("30秒くらいで、カップ麺にお湯を注いで3分待って食べる男の人の動画", ["男の人がカップ麺にお湯を注いで", "男の人が3分待って", "男の人が食べる"]),
                           ("登場人物は少女とドラゴン。少女がドラゴンを見つけて、仲良くなって、背中に乗って飛ぶ。", ["少女がドラゴンを見つけて", "少女がドラゴンと仲良くなって", "少女がドラゴンの背中に乗って飛ぶ"]),
                           ("海で泳ぐイルカの動画が見たいんだけど、だんだん水面に近づいて、最後にジャンプする感じ", ["海で泳ぐイルカがだんだん水面に近づいて", "海で泳ぐイルカがジャンプする"]),
                           ("赤ちゃんが転びそうになる。ママが抱っこする。", ["赤ちゃんが転びそうになる", "ママが赤ちゃんを抱っこする"]),
                           ("ロボットが歩く。しゃがんで花に水をやる。", ["ロボットが歩く", "ロボットがしゃがんで花に水をやる"])):
            with self.subTest(text):
                self.assertEqual(long_movie.scenes(text), told)

    def test_whose_shoulder_and_beside_whom(self):
        """「肩をつかむ」「隣に座る」だけでは、カメラの前の人（me、you）に訳される。"""
        for text, told in (("廃病院を歩く女性。後ろに人影が立つ。突然手が肩をつかむ。", ["廃病院を歩く女性", "廃病院で女性の後ろに人影が立つ", "廃病院で手が女性の肩をつかむ"]),
                           ("少年が屋根に登る。隣に妹が座る。二人で空を見上げる。", ["少年が屋根に登る", "少年の隣に妹が座る", "少年と妹が二人で空を見上げる"]),
                           ("二人の侍が刀を抜く。一人が倒れる。", ["二人の侍が刀を抜く", "一人の侍が倒れる"]),
                           ("人魚が沈没船を見つける。中に入る。", ["人魚が沈没船を見つける", "人魚が沈没船の中に入る"]),
                           ("王子が魔女に会う。魔女が呪いをかける。", ["王子が魔女に会う", "魔女が王子に呪いをかける"]),
                           ("老人がベンチに座る。孫が走ってくる。手をつないで帰る。", ["老人がベンチに座る", "孫が走ってくる", "老人と孫が手をつないで帰る"]),
                           ("ケーキが運ばれてくる。ろうそくを吹き消す。", ["ケーキが運ばれてくる", "ろうそくを吹き消す"]),
                           ("新入社員の一日。満員電車に乗る。残業する。", ["新入社員が満員電車に乗る", "新入社員が残業する"]),
                           ("剣道の試合。向かい合って礼をする。竹刀を構える。", ["二人の剣士が向かい合って礼をする、剣道の試合", "二人の剣士が竹刀を構える、剣道の試合"])):
            with self.subTest(text):
                self.assertEqual(long_movie.scenes(text), told)

    def test_who_does_the_last_thing(self):
        for text, last in (("レストランで男女が食事をしている。男が指輪を出す。女が喜ぶ。抱き合う。", "レストランで男と女が抱き合う"), ("泥棒が絵を盗む。警備員が走ってくる。窓から逃げる。", "泥棒が窓から逃げる"),
                           ("子供が寝ている。サンタが来る。プレゼントを置く。", "サンタがプレゼントを置く"), ("少女が泣く。少年が近づいた。ハンカチを渡した。", "少年が少女にハンカチを渡した"),
                           ("兄はギターを、弟はドラムを演奏する。観客が拍手する。", "観客が拍手する")):
            with self.subTest(text):
                self.assertEqual(long_movie.scenes(text)[-1], last)
        self.assertEqual(long_movie.scenes("兄はギターを、弟はドラムを演奏する。観客が拍手する。")[0], "兄はギターを演奏し、弟はドラムを演奏する")

    def test_two_who_share_one_verb(self):
        self.assertEqual(long_movie.scenes("おじいさんは山へ芝刈りに、おばあさんは川へ洗濯に行きました。大きな桃が流れてくる。")[:2], ["おじいさんは山へ芝刈りに行く", "おばあさんは川へ洗濯に行く"])
        self.assertEqual(long_movie.scenes("少年は剣を、少女は杖を持って城に向かう。門が開く。"), ["少年は剣を持って、少女は杖を持って城に向かう", "門が開く"])

    def test_one_who_goes_alone_is_not_the_group(self):
        self.assertEqual(long_movie.scenes("ロボットが工場で目覚める。仲間のロボットたちは動かない。一人で外へ出る。花を見つける。")[2:], ["ロボットが一人で外へ出る", "ロボットが花を見つける"])

    def test_minutes_that_belong_to_the_story_are_not_the_length(self):
        for text in ("5分の休憩をする人", "3分の1に切ったケーキ", "3分で作れるカップ麺を食べる男", "あと1分で爆発する爆弾を止める男", "残り3分で逆転する試合の動画",
                     "長い髪の少女の動画", "少女、髪は長めに", "長い動画を見て寝てしまう男", "A man waits five minutes for a train"):
            with self.subTest(text):
                self.assertEqual(long_movie.read(text), (4, text))

    def test_a_well_known_tale_is_told_in_its_scenes(self):
        """題名のまま渡すと、どの場面も同じ、話と関係のない絵になる。"""
        for text in ("桃太郎の話", "1分くらいで桃太郎の話を作って", "昔話の桃太郎の動画", "「桃太郎」のアニメを作って"):
            with self.subTest(text):
                scenes = [part.split("。")[0] for part in self.parts(text, "turbo", 32)]
                self.assertEqual((len(scenes), scenes[0], scenes[-1]), (8, "おばあさんが川で洗濯をする", "少年が宝物を載せた荷車を引いて村に帰る"))
        self.assertEqual(long_movie.read("桃太郎の話")[0], 32)
        self.assertTrue(all(part.endswith("、水彩画風") for part in self.parts("シンデレラの物語、水彩画風", "turbo")))

    def test_a_written_story_is_not_replaced_by_the_tale(self):
        for text in ("桃太郎", "桃太郎の話。鬼と戦う", "白雪姫の服を着た女性の動画", "猫の話を作って", "桃太郎の話をするおばあさん"):
            with self.subTest(text):
                self.assertEqual(self.parts(text, "turbo"), [text])

    def test_every_scene_of_a_tale_is_one_picture(self):
        from moviemaker import folk_tales
        from moviemaker.scene_split import scenes
        for title, told in folk_tales._TALES:
            for scene in told:
                with self.subTest(title, scene=scene):
                    self.assertEqual(scenes(scene), [scene])

    def test_the_last_step_of_a_life_is_shown(self):
        self.assertEqual(self.parts("赤ちゃんが生まれて、歩いて、大人になるまで", "turbo"), ["赤ちゃんが生まれて", "赤ちゃんが歩いて", "赤ちゃんが大人になる"])
        self.assertEqual(self.parts("宇宙船が地球を飛び立って、月に着陸して、宇宙飛行士が旗を立てる", "turbo"),
                         ["宇宙船が地球を飛び立って", "宇宙船が月に着陸して", "宇宙飛行士が旗を立てる"])

    def test_only_the_scenes_that_fit_are_read_for_the_length(self):
        from moviemaker import scene_split
        text = "".join(f"猫が{at}回目に跳ねる。" for at in range(1000))
        for engine in ("turbo", "wan22"):
            with self.subTest(engine), patch.object(scene_split, "_sentence", wraps=scene_split._sentence) as sentence:
                self.assertEqual(long_movie.read(text, engine)[0], long_movie.longest(engine))
                self.assertLessEqual(sentence.call_count, long_movie.longest(engine) // 4)

    def test_a_line_pasted_many_times_is_read_once(self):
        from moviemaker import scene_split
        with patch.object(scene_split, "_sentence", wraps=scene_split._sentence) as sentence:
            self.assertEqual(scene_split.scenes("猫\n" * 1000), ["猫\n" * 1000])
        self.assertEqual(sentence.call_count, 1)
        self.assertEqual(scene_split.scenes("犬が走る。" * 3), ["犬が走る"] * 3)

    def test_the_place_goes_on_until_they_leave(self):
        """場面は別々に作るので、書かれた場所を、移るまでの間、後の場面にも書く。"""
        for text, scenes in (
                ("少女が森を歩く。大きな熊に出会う。逃げ出す", ["少女が森を歩く", "森で少女が大きな熊に出会う", "森で少女が逃げ出す"]),
                ("侍が竹林で刀を抜く。敵が現れる。二人が戦う", ["侍が竹林で刀を抜く", "敵が現れる、竹林", "竹林で侍と敵が戦う"]),
                ("カフェで女性が本を読む。店を出る。傘を開く", ["カフェで女性が本を読む", "女性が店を出る", "女性が傘を開く"]),
                ("男が街を歩く。家に着く。ソファで眠る", ["男が街を歩く", "男が家に着く", "家で男がソファで眠る"]),
                ("車の中で男が歌う。車を降りる。海を見る", ["車の中で男が歌う", "男が車を降りる", "男が海を見る"]),
                ("朝の台所で母が料理をする。夜になる。母が眠る", ["朝の台所で母が料理をする", "夜になる、母、台所", "台所で母が眠る"]),
                ("女性が海辺を歩く。座る。背景は夜の街", ["女性が海辺を歩く、背景は夜の街", "女性が座る、背景は夜の街"]),
                # 一日や日常を並べた文。最後の「学校に行く女の子」が、全部の場面の主役
                ("朝起きて、歯を磨いて、学校に行く女の子の一日", ["女の子が朝起きて", "女の子が歯を磨いて", "女の子が学校に行く"]),
                ("コーヒーを飲んで、会社に行くサラリーマンの日常", ["サラリーマンがコーヒーを飲んで", "サラリーマンが会社に行く"]),
                ("パンダが竹を食べて、転がって、昼寝するパンダの一日", ["パンダが竹を食べて", "パンダが転がって", "パンダが昼寝する"]),
                ("友達と海で遊んで、花火をして、帰る大学生の夏の物語", ["大学生が友達と海で遊んで", "海で大学生が花火をして", "海で大学生が帰る"]),
                ("店主が麺を茹で、スープを注ぎ、具をのせて完成", ["店主が麺を茹で", "店主がスープを注ぎ", "店主が具をのせて"]),
                ("車が山道を走り、崖から飛び出し、海に落ちる", ["車が山道を走り", "車が崖から飛び出し", "車が海に落ちる"]),
                ("男がバーで酒を飲む。そこに女が入ってくる。二人は見つめ合う", ["男がバーで酒を飲む", "バーに女が入ってくる", "バーで男と女が見つめ合う"]),
                ("飼い主が投げた円盤を犬がくわえる。飼い主に駆け寄る", ["飼い主が投げた円盤を犬がくわえる", "犬が飼い主に駆け寄る"]),
                ("消防士が燃える家に飛び込む。子供を抱えて出てくる。母親が駆け寄る", ["消防士が燃える家に飛び込む", "消防士が子供を抱えて出てくる", "母親が駆け寄る"]),
                ("陶芸家がろくろを回す。粘土が壺の形になる。窯に入れる", ["陶芸家がろくろを回す", "粘土が壺の形になる", "陶芸家が窯に入れる"]),
                ("男が公園を歩く。あそこに猫が現れる", ["男が公園を歩く", "あそこに猫が現れる、公園"]),
                ("女の子が公園で遊ぶ。そこで子猫を見つける。連れて帰る", ["女の子が公園で遊ぶ", "女の子が公園で子猫を見つける", "女の子が子猫を連れて帰る"]),
                ("30秒のCM風の動画。お湯を注ぐ。女性が微笑む", ["お湯を注ぐ、CM風", "女性が微笑む、CM風"]),
                ("宇宙船が惑星に着陸する。遠くに塔が見える", ["宇宙船が惑星に着陸する", "遠くに塔が見える"]),
                ("女子高生が走る。帽子が飛ばされる。追いかける", ["女子高生が走る", "帽子が飛ばされる", "女子高生が追いかける"]),
                ("登山家が雪山を登る。吹雪になる。火をおこす", ["登山家が雪山を登る", "吹雪になる、登山家", "登山家が火をおこす"]),
                ("桜が舞う公園で少女が踊る。止まる", ["桜が舞う公園で少女が踊る", "桜が舞う公園で少女が止まる"]),
                ("雪が降る街を男が歩く。立ち止まる", ["雪が降る街を男が歩く", "雪が降る街で男が立ち止まる"]),
                ("猫が公園で遊ぶ。犬が砂浜を走る。", ["猫が公園で遊ぶ", "犬が砂浜を走る"]),
                ("街を怪獣が襲う。ビルが崩れる", ["街を怪獣が襲う", "街でビルが崩れる"]),
                ("A man walks through the city. He stops. He goes outside. He runs", ["A man walks through the city", "A man stops, in the city", "A man goes outside", "A man runs"])):
            with self.subTest(text):
                self.assertEqual(long_movie.scenes(text), scenes)

    def test_time_left_in_the_story_is_not_the_length(self):
        for text, seconds in (("残り3秒、選手がシュートを放つ", 4), ("あと5秒で爆発する爆弾", 4), ("残り3秒、選手がシュートを放つ 8秒", 8), ("猫が歩く 5秒", 5), ("残り10秒のカウントダウン", 10)):
            with self.subTest(text):
                self.assertEqual(long_movie.read(text)[0], seconds)

    def test_words_that_look_like_events(self):
        for text, scenes in (
                # 台詞の中の句点では分けない
                ("女の子が「おはよう。今日もいい天気だね。」と言って、手を振る 8秒", ["女の子が「おはよう。今日もいい天気だね。」と言って、手を振る 8秒", "女の子が「おはよう。今日もいい天気だね。」と言って、手を振る 8秒。クローズアップ"]),
                ("男が「待て。止まれ。」と叫ぶ。走り出す。10秒", ["男が「待て。止まれ。」と叫ぶ", "男が走り出す"]),
                # 空白で区切った秒数は、最後の出来事の一部ではない
                ("女の子が目を覚ます。立ち上がる。窓を開ける 12秒", ["女の子が目を覚ます", "女の子が立ち上がる", "女の子が窓を開ける"]),
                ("女の子が目を覚ます。窓を開ける。8秒 30fps", ["女の子が目を覚ます", "女の子が窓を開ける"]),
                # 天気や体の一部は、次の出来事の主役にならない
                ("車が走る。その後、雨が降り始める。最後に止まる。15秒", ["車が走る", "雨が降り始める、車", "車が止まる"]),
                ("夜の街を車が走る。最後に朝になる", ["夜の街を車が走る", "朝になる、車、街"]),
                ("ロボットが起動する。目が光る。歩き出す", ["ロボットが起動する", "目が光る、ロボット", "ロボットが歩き出す"]),
                ("A cat walks in the garden, then it jumps on a fence. 10 seconds", ["A cat walks in the garden", "A cat jumps on a fence, in the garden"]),
                # 物の名前で終わる文も、主役を決める。物の名前（夕焼け）は、出来事ではない
                ("走る少女。夕焼け。転ぶ。8秒", ["走る少女、夕焼け", "少女が転ぶ、夕焼け"]),
                ("コーヒーを淹れるバリスタ。湯気が立ち上る。カップを差し出す", ["コーヒーを淹れるバリスタ", "湯気が立ち上る、バリスタ", "バリスタがカップを差し出す"]),
                ("探偵が振り返る。誰もいない", ["探偵が振り返る", "誰もいない、探偵"]),
                ("彼女が笑う。彼が手を差し出す", ["彼女が笑う", "彼が手を差し出す"]),
                ("1. 侍が歩く 2. 敵が現れる 3. 戦う", ["侍が歩く", "敵が現れる", "侍が戦う"]),
                # カメラ、背景、変え方は、全部の場面に掛かる
                ("女の子が踊る。カメラを引く。背景は夜の街。最後に笑う", ["女の子が踊る、カメラを引く、背景は夜の街", "女の子が笑う、カメラを引く、背景は夜の街"]),
                # どの文にも主語がある物と、箇条書き
                ("電車が駅に着く。ドアが開く。人々が降りる。 9秒", ["電車が駅に着く", "駅でドアが開く、電車", "駅で人々が降りる"]),
                ("・犬が起きる\n・散歩に行く\n・水を飲む", ["犬が起きる", "犬が散歩に行く", "犬が水を飲む"]),
                ("宇宙飛行士が月面を歩き、旗を立て、地球を見上げる", ["宇宙飛行士が月面を歩き", "月面で宇宙飛行士が旗を立て", "月面で宇宙飛行士が地球を見上げる"])):
            with self.subTest(text):
                self.assertEqual(self.parts(text), scenes)
        for text in ("猫が歩く。もっと明るく", "猫が歩く。雨を降らせて", "猫が歩く。背景を海にする", "少女が髪をなびかせて、走る"):
            with self.subTest(text):
                self.assertEqual(len(long_movie.scenes(text)), 1)

    def test_common_ways_of_writing(self):
        """普通の書き方で、出来事が消える、主語を取り違える、壊れた日本語になる、が起きていた。"""
        for text, scenes in (
                # 「パン」「カメラ」「画面」で始まる出来事は、全体の指定ではない
                ("パンダが起きる。パンダが笹を食べる。パンダが寝る。", ["パンダが起きる", "パンダが笹を食べる", "パンダが寝る"]),
                ("カメラマンが森に入る。写真を撮る。鹿が逃げる。", ["カメラマンが森に入る", "森でカメラマンが写真を撮る", "森で鹿が逃げる"]),
                ("画面が割れる。煙が出る。人が逃げる。", ["画面が割れる", "煙が出る", "人が逃げる"]),
                # 続く場面の主語
                ("帽子をかぶった少年が歩く。転ぶ。", ["帽子をかぶった少年が歩く", "帽子をかぶった少年が転ぶ"]),
                ("背が高い男が歩く。転ぶ。", ["背が高い男が歩く", "背が高い男が転ぶ"]),
                ("女優が泣く。監督が「カット」と言う。みんなが拍手する。", ["女優が泣く", "監督が「カット」と言う", "みんなが拍手する"]),
                ("少女が歩く。犬が来る。彼女が撫でる。", ["少女が歩く", "犬が来る", "少女が犬を撫でる"]),
                ("少年が走る。電車が来る。彼は乗り込む。", ["少年が走る", "電車が来る", "少年は乗り込む"]),
                ("泥棒が金庫を開ける。警報が鳴る。逃げ出す。", ["泥棒が金庫を開ける", "警報が鳴る、泥棒", "泥棒が逃げ出す"]),
                ("王様がケーキを食べる。家来もケーキを食べる。", ["王様がケーキを食べる", "家来もケーキを食べる"]),
                ("男の子が起きて、朝ごはんを食べて、学校に行く", ["男の子が起きて", "男の子が朝ごはんを食べて", "男の子が学校に行く"]),
                ("選手が走る。最後は転ぶ。笑う。", ["選手が走る", "選手が転ぶ", "選手が笑う"]),
                ("美しい少女。花畑を歩く。振り向く。", ["美しい少女が花畑を歩く", "花畑で美しい少女が振り向く"]),
                # 〜すると、朝、昼、夜
                ("侍が夜道を歩いていると、忍者が現れて戦いになり、最後は侍が勝つ", ["侍が夜道を歩いている", "忍者が現れて戦いになり、夜道", "夜道で侍が勝つ"]),
                ("朝、パン屋さんがパンを焼く。昼、お客さんが並ぶ。夜、店が閉まる。", ["朝、パン屋さんがパンを焼く", "昼、お客さんが並ぶ", "夜、店が閉まる"]),
                ("おじいさんは山へ芝刈りに、おばあさんは川へ洗濯に行きました。桃が流れてきました。", ["おじいさんは山へ芝刈りに行く", "おばあさんは川へ洗濯に行く", "桃が流れてきました"]),
                ("犬、猿、キジが仲間になる。鬼を倒す。", ["犬、猿、キジが仲間になる", "犬、猿、キジが鬼を倒す"]),
                # 物の名前で終わる初めの文
                ("踊る女の子。転ぶ。笑う。", ["踊る女の子", "女の子が転ぶ", "女の子が笑う"]),
                # 頼む言い方と、話し言葉
                ("猫がジャンプしてください。そのあと寝てください。", ["猫がジャンプして", "猫が寝て"]),
                ("宇宙船が発射して、宇宙を飛んで、火星に着陸する動画を作ってください", ["宇宙船が発射して", "宇宙船が宇宙を飛んで", "宇宙船が火星に着陸する"]),
                ("30秒の動画を作って。女の子が走る。転ぶ。", ["女の子が走る", "女の子が走る。クローズアップ", "女の子が走る。遠景", "女の子が転ぶ", "女の子が転ぶ。クローズアップ", "女の子が転ぶ。遠景"]),
                ("桃太郎の動画を作って。桃から生まれる。鬼を倒す。", ["桃太郎が桃から生まれる", "桃太郎が鬼を倒す"]),
                ("えっと、猫がね、ソファーで寝てるんだけど、急に起きて、走り回る感じの動画がほしい", ["猫がソファーで寝てる", "猫が起きて", "猫が走り回る"]),
                ("犬が走るよ。そして跳ぶよ。", ["犬が走る", "犬が跳ぶ"]),
                # 「て」と、連用形でつないだ出来事
                ("マラソンランナーが疾走して、ゴールテープを切って、倒れ込む", ["マラソンランナーが疾走して", "マラソンランナーがゴールテープを切って", "マラソンランナーが倒れ込む"]),
                ("種が芽を出し、花が咲き、実がなる", ["種が芽を出し", "花が咲き", "実がなる"]),
                # 見出し、番号、記号、空白
                ("シーン1：女の子が起きる\nシーン2：学校へ走る", ["女の子が起きる", "女の子が学校へ走る"]),
                ("【シーン1】女の子が起きる【シーン2】学校へ走る", ["女の子が起きる", "女の子が学校へ走る"]),
                ("カット1: 朝の街。カット2: 人が歩く。", ["朝の街", "朝の街で人が歩く"]),
                ("①男の子が凧を揚げる ②糸が切れる", ["男の子が凧を揚げる", "糸が切れる"]),
                ("猫が起きる→走る→寝る", ["猫が起きる", "猫が走る", "猫が寝る"]),
                ("女の人が歩いてくる 立ち止まる 振り向く", ["女の人が歩いてくる", "女の人が立ち止まる", "女の人が振り向く"]),
                # 英語
                ("Birds fly over the lake. They land on the water. The sun sets.", ["Birds fly over the lake", "Birds land on the water", "The sun sets"]),
                ("John opens the door. He sees a ghost. He screams.", ["John opens the door", "John sees a ghost", "John screams"]),
                ("A dog runs. A cat jumps. They play.", ["A dog runs", "A cat jumps", "A dog and a cat play"]),
                ("a boy finds a map, follows it into a cave, and discovers a treasure", ["a boy finds a map", "a boy follows it into a cave", "a boy discovers a treasure, in a cave"])):
            with self.subTest(text):
                self.assertEqual(self.parts(text), scenes)
        for text in ("少女が笑う、髪が風になびく、花びらが舞う、桜並木、アニメ風", "夕焼けの空、鳥が飛び、少女が見上げる", "猫が歩く。犬も出して", "猫が歩く。赤い服を着せて"):
            with self.subTest(text):
                self.assertEqual(len(long_movie.scenes(text)), 1)

    def test_lengths_written_in_other_ways(self):
        for text, seconds, count in (("猫が走る。寝る。3分", 180, 2), ("猫が起きる。走る。寝る。1分30秒", 90, 3), ("猫が走る。寝る。1分半", 90, 2),
                                     ("女の子が走る。転ぶ。立ち上がる。30秒でお願いします", 30, 3), ("50秒で猫が起きる。走る。", 50, 2),
                                     ("0〜5秒：猫が起きる\n5〜10秒：猫が走る\n10〜15秒：猫が寝る", 15, 3), ("最初の5秒は猫が寝ている。次の5秒で起きて走る。", 10, 2),
                                     ("猫が走る。3分の1だけ見える", 8, 2)):
            with self.subTest(text):
                told, prompt = long_movie.read(text)
                self.assertEqual((told, len(long_movie.scenes(prompt))), (seconds, count))
                self.assertFalse(any("秒" in scene or "3分" in scene and "3分の1" not in scene for scene in long_movie.scenes(prompt)))
        with self.assertRaises(ValueError):
            long_movie.read("猫が走る。寝る。5分")

    def test_letters_of_an_icon_font_are_kept(self):
        for letter in ("\ue000", "\U000f0000"):
            self.assertEqual(long_movie.scenes(letter + "が歩く。走る"), [letter + "が歩く", letter + "が走る"])

    def test_a_very_long_text_is_read_in_time(self):
        import time
        for piece in ("\n", " ", "　", "1", "1 ", "1. ", "「", "・", "、", "a ", "秒", "歩く。", "猫が歩く、", "走る", "a cat walks. "):
            with self.subTest(piece):
                started = time.process_time()
                long_movie.scenes(piece * 10000)
                self.assertLess(time.process_time() - started, 1.5)

    def test_the_one_who_appears_does_not_take_over_the_story(self):
        self.assertEqual(self.parts("侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく"), ["侍が歩く", "敵が現れて戦う", "侍が夕日へ歩いていく"])
        self.assertEqual(self.parts("怪獣が現れる。ビルを壊す"), ["怪獣が現れる", "怪獣がビルを壊す"])

    def test_one_event_stays_whole(self):
        for text in ("猫が歩く 4秒", "犬が走り、鳥が飛ぶ", "雨の街を歩きながら、傘を差す女性", "少女が笑う、髪が風になびく、背景は桜", "赤い車 5秒"):
            with self.subTest(text):
                self.assertEqual(len(self.parts(text)), 1)

    def test_a_long_movie_of_one_event_changes_the_view(self):
        seconds, prompt = long_movie.read("海に波が打ち寄せる 23秒")
        parts = long_movie.split(prompt, seconds, "wan")
        self.assertEqual(sum(length for _, length in parts), 23)
        self.assertLessEqual(max(length for _, length in parts), 5)
        self.assertEqual(len({text for text, _ in parts}), 5)  # 同じ映像を繰り返さない
        self.assertTrue(all(text.startswith("海に波が打ち寄せる") for text, _ in parts))

    def test_lengths(self):
        for seconds in range(1, long_movie.LONGEST + 1):
            for text in ("猫が歩く", "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく"):
                for engine in long_movie.TEXT:
                    parts = long_movie.split(text, seconds, engine)
                    self.assertEqual(sum(length for _, length in parts), seconds)
                    self.assertTrue(all(length >= 1 for _, length in parts))
                    self.assertLessEqual(max(length for _, length in parts), 10 if engine == "turbo" else 5)

    def test_a_picture_goes_on_without_changing_the_view(self):
        self.assertEqual(long_movie.split("手を振る。最後に笑う", 8, "wan22"), [("手を振る", 4), ("笑う", 4)])
        self.assertEqual(long_movie.split("手を振る", 10, "wan22"), [("手を振る", 5)] * 2)
        self.assertEqual(long_movie.split("手を振る", 10, "ltx"), [("手を振る", 10)])

    def test_a_change_added_to_the_request_is_not_an_event(self):
        for change in ("夜にして", "もっと明るくして"):
            parts = long_movie.split("猫が歩く。" + change, 8, "wan14")
            self.assertTrue(all("猫が歩く" in text and change in text for text, _ in parts), parts)
        self.assertEqual(self.parts("hold for 2 seconds, then blink"), ["hold for 2 seconds, then blink"])

    def test_a_short_movie_of_drawn_pictures_does_not_put_two_events_in_one(self):
        """AI 作画は 1 枚の絵を描くので、2 つの出来事を 1 つの文で渡すと、同じ人が 2 人描かれる。"""
        text = "森の中を少女が歩く。少女が草原を走る"
        for seconds, lengths in ((3, [3]), (4, [2, 2]), (5, [3, 2])):
            with self.subTest(seconds):
                self.assertEqual([length for _, length in long_movie.split(text, seconds, "turbo")], lengths)
        self.assertEqual(len(long_movie.split(self.LONG, 5, "turbo")), 1, "3 つの出来事は 5 秒に入りません。短編を勧めます。")
        self.assertEqual(len(long_movie.split(text, 5, "wan")), 1, "動画のモデルは、続けて起きることを 1 回で作れます。")
        self.assertEqual(len(long_movie.split("少女が森を歩く", 5, "turbo")), 1)

    def test_no_event_is_dropped_from_a_short_movie(self):
        parts = long_movie.split("男が起きて、顔を洗い、着替えて、家を出る", 6, "wan")
        self.assertEqual(len(parts), 3)
        self.assertIn("家を出る", parts[-1][0])
        self.assertIn("着替え", parts[-1][0])


class ForetoldTest(unittest.TestCase):
    """作り始める前に、長さと場面の分け方が見えること。"""

    def test_what_is_told_is_what_is_made(self):
        for text in ("猫が歩く", "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく", "朝の港を船が出る。嵐の海を進む。虹の出た島に着く 15秒", "猫が歩く 30秒"):
            for engine in ("turbo", "wan14", "wan22"):
                with self.subTest(text, engine=engine):
                    seconds, prompt = long_movie.read(text, engine, fit=True)
                    count = len(long_movie.split(prompt, seconds, engine))
                    told = long_movie.foretold(text, engine)
                    self.assertTrue(told.startswith(f"{seconds} 秒の動画"), told)
                    self.assertEqual(f"{count} 場面に分けて" in told, count > 1, told)

    def test_the_events_are_named_once(self):
        told = long_movie.foretold("侍が歩く。敵が現れて戦う 40秒", "wan")
        self.assertIn("1. 侍が歩く　2. 敵が現れて戦う", told)
        self.assertNotIn("クローズアップ", told)
        self.assertNotIn("40秒", told)
        self.assertIn("ほか 2 つ", long_movie.foretold("猫が起きる。猫が食べる。猫が走る。猫が跳ぶ。猫が寝る 60秒", "wan"))
        self.assertNotIn("30秒", long_movie.plan_note(Request("猫が歩く 30秒", None, 30, 16, "a.mp4", engine="wan")))

    def test_nothing_is_told_before_there_is_something_to_make(self):
        for text in ("", "  ", "4秒", "30", "字" * 5000):
            self.assertEqual(long_movie.foretold(text, "wan14"), "")


class AskedTest(unittest.TestCase):
    def test_words_that_choose_a_scene(self):
        for text, wanted in (("2場面目を作り直して", (2, "")), ("２場面目だけ作り直してください", (2, "")), ("二番目のシーンをもう一度作り直して", (2, "")),
                             ("場面3を作り直して", (3, "")), ("最後の場面を作り直して", (4, "")), ("最初のシーンを再生成", (1, "")),
                             ("再生成 2場面目", (2, "")), ("3場面目を、海を走る場面に変えて", (3, "海を走る")),
                             ("2場面目を作り直して 敵が逃げる", (2, "敵が逃げる")), ("再生成 2場面目 敵が逃げる", (2, "敵が逃げる")),
                             ("2場面目を明るくして", None), ("2場面目を削除", None), ("猫が歩く場面", None), ("最後の場面で猫が寝る", None),
                             ("再生成", None), ("再生成 夜にして", None), ("2番を3秒に縮めて", None)):
            with self.subTest(text):
                self.assertEqual(scene_redo.asked(text, 4), wanted)

    def test_common_ways_of_asking(self):
        for text in ("2 場面目を作り直して", "２場面目　を作り直して", "2場面めを作り直して", "第2場面を作り直して", "場面 2 を作り直して", "2番目を作り直して",
                     "2場面目をもう一度作って", "2場面目をもう一回", "2場面目を再作成して", "2場面目だけ別案", "別案 2場面目", "作り直して 2場面目",
                     "再生成 2場面目を作り直して", "2場面目を作り直して！", "2場面目を作り直してもらえますか", "2場面目を作り直してくれますか？",
                     "2番目の場面を作り直してほしいです", "2場面目の作り直しをお願いします"):
            with self.subTest(text):
                self.assertEqual(scene_redo.asked(text, 4), (2, ""))
        for text, at in (("十一場面目を作り直して", 11), ("二十番目の場面を作り直して", 20), ("三十二場面目を作り直して", 32), ("一番最後の場面を作り直して", 36)):
            with self.subTest(text):
                self.assertEqual(scene_redo.asked(text, 36), (at, ""))

    def test_edits_of_the_movie_are_not_taken(self):
        """「動画編集」で直せる頼みで、場面の内容を「白黒」や「音量を半分」に替えない。"""
        for text in ("2場面目を白黒に変えて", "2場面目を2倍速に変えて", "最初の場面の字幕を「春」に変更して", "最後の場面の音量を半分に変更して",
                     "最後の場面をスローに変えて", "最初の場面をフェードに変えて", "2場面目を写真に差し替えて", "2場面目を別の動画に差し替えて"):
            with self.subTest(text):
                self.assertIsNone(scene_redo.asked(text, 4))
                self.assertFalse(scene_redo.unread(text))

    def test_a_change_of_look_keeps_what_happens(self):
        for text, wanted in (("2場面目を作り直して 夜にして", "敵が戦う。夜にして"), ("再生成 2場面目を夜に変えて", "敵が戦う。夜にして"), ("2場面目を夜に変えて", "敵が戦う。夜にして"),
                             ("2場面目を夜にして", "敵が戦う。夜にして"), ("2場面目の背景を海に変えて", "敵が戦う。背景を海にして"), ("2場面目を作り直して。もっと明るく", "敵が戦う。もっと明るく"),
                             ("2場面目を夜にして作り直して", "敵が戦う。夜にして"), ("2場面目を作り直して 敵が逃げる", "敵が逃げる"), ("2場面目を作り直して 敵が逃げる。夜にして", "敵が逃げる。夜にして"),
                             ("3場面目を、海を走る場面に変えて", "海を走る"), ("2場面目を作り直して", "")):
            with self.subTest(text):
                self.assertEqual(scene_redo.told("敵が戦う。", scene_redo.asked(text, 4)[1]), wanted)

    def test_words_that_mean_a_scene_but_cannot_be_read(self):
        for text in ("2場面目と3場面目を作り直して", "場面2と3を作り直して", "2場面目が崩れているので作り直して", "最後から2番目の場面を作り直して", "すみません、2場面目を作り直して"):
            with self.subTest(text):
                self.assertIsNone(scene_redo.asked(text, 4))
                self.assertTrue(scene_redo.unread(text))
        for text in ("再生成 夜にして", "猫が歩く場面", "最後の場面で猫が寝る", "シーン1 猫が歩く。シーン2 猫がもう一度走る", "2場面目を明るくして", "職人が茶碗を作り直して笑う"):
            with self.subTest(text):
                self.assertFalse(scene_redo.unread(text))


    def test_a_long_movie_of_one_picture_keeps_the_picture(self):
        """AI 作画は、場面ごとに文章から絵を描き直すと、途中で別の絵に替わる。同じ出来事は、同じ指示のまま続ける。"""
        seconds, prompt = long_movie.read("海に波が打ち寄せる 23秒")
        parts = long_movie.split(prompt, seconds, "turbo")
        self.assertEqual(sum(length for _, length in parts), 23)
        self.assertEqual(len({text for text, _ in parts}), 1, parts)
        self.assertNotIn("クローズアップ", parts[1][0])


class MakeTest(unittest.TestCase):
    TEXT = "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく"

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(long_movie, "system_temp", return_value=str(self.root)))
        self.enterContext(patch.object(long_movie, "ready_work_folder", return_value=str(self.root)))
        self.made, self.references, self.seeds, self.fail_at = [], [], [], None

        def generate(req, destination, check, stage, preview=None):
            if self.fail_at == len(self.made) + 1:
                self.fail_at = None
                raise RuntimeError("GPU のメモリーが足りません。")
            self.made.append((req.prompt, req.seconds))
            self.seeds.append(req.seed)
            self.references.append(req.reference and Path(req.reference).name)
            stage("描画", "1 / 4")
            color = ("red", "green", "blue", "white")[len(self.made) % 4]
            ffmpeg_run(["-v", "error", "-y", "-f", "lavfi", "-i", f"color={color}:s=64x36:r={req.fps}", "-t", str(req.seconds),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-f", "mp4", str(destination)], capture_output=True, timeout=60, check=True)
            return SimpleNamespace(data=bytes(64 * 36 * 3), width=64, height=36)
        self.enterContext(patch.object(long_movie, "generate", generate))
        self.request = Request(self.TEXT, None, 12, 16, str(self.root / "out.mp4"), engine="wan")
        self.stages = []

    def run_job(self, request=None):
        job, ended = InstructionJob(request or self.request, None), []
        job.stage.connect(lambda title, detail: self.stages.append((title, detail)))
        job.outcome.connect(lambda *result: ended.append(result))
        job.run()
        return ended[0]

    def test_the_scenes_are_joined(self):
        path, error, stopped = self.run_job()
        self.assertEqual((error, stopped), ("", False))
        self.assertEqual([seconds for _, seconds in self.made], [4, 4, 4])
        done = ffmpeg_run(["-nostdin", "-i", path, "-map", "0:v", "-f", "null", "-"], capture_output=True, timeout=60)
        self.assertEqual(int(re.findall(rb"frame=\s*(\d+)", done.stderr)[-1]), 12 * 16)
        self.assertTrue(any(title.startswith("場面 2 / 3") for title, _ in self.stages))
        self.assertEqual([item.name for item in self.root.iterdir()], ["out.mp4"])  # 作業用の物を残さない

    def test_a_long_movie_tells_how_long_the_rest_takes(self):
        """何十分も掛かる動画で、今の場面だけでなく、最後までの目安が分かる。"""
        now = [0.0]
        generate = long_movie.generate

        def slow(*args):
            now[0] += 300
            return generate(*args)
        with patch.object(long_movie, "generate", slow), patch.object(long_movie.time, "monotonic", lambda: now[0]):
            self.run_job()
        heads = [next(title for title, _ in self.stages if title.startswith(f"場面 {at} / 3")) for at in (1, 2, 3)]
        self.assertNotIn("ここから", heads[0])
        self.assertIn("10 分", heads[1])
        self.assertIn("5 分", heads[2])

    def test_the_rest_counts_the_pictures_to_draw(self):
        """手持ちのモデルの AI 作画は、2 場面目から見本も計算するので倍かかり、同じ絵を折り返す場面はすぐ終わる。"""
        from dataclasses import replace
        now = [0.0]
        generate = long_movie.generate

        def drawn(req, *args):
            now[0] += 600 if len(self.made) else 300
            return generate(req, *args)
        with patch.object(long_movie, "generate", drawn), patch.object(long_movie.time, "monotonic", lambda: now[0]):
            self.run_job(replace(self.request, engine="turbo", density=own_picture.OWN))
            heads = [next(title for title, _ in self.stages if title.startswith(f"場面 {at} / 3")) for at in (1, 2, 3)]
            self.assertNotIn("ここから", heads[0])
            self.assertIn("20 分", heads[1])
            self.assertIn("10 分", heads[2])
            self.stages.clear()
            self.made.clear()
            self.run_job(replace(self.request, engine="turbo", prompt="町の中の鹿", destination=str(self.root / "b.mp4")))
        self.assertFalse([title for title, _ in self.stages if "ここから" in title])

    def test_the_work_of_each_scene(self):
        """進みの割合に使う手間。そのまま使う場面と、折り返すだけの場面は、ほとんど時間がかからない。水や雲が流れる場面と、木の葉が揺れる場面は、コマを全部作る。"""
        from dataclasses import replace
        turbo = replace(self.request, engine="turbo", density=own_picture.OWN)
        for change, expected in (({}, [1, 2, 2]), ({"redo": 2, "sample": ("侍", 1)}, [.1, 2, .1]), ({"prompt": "町の中の鹿"}, [1, .1, .1]), ({"prompt": "夕日の海"}, [1, .5, .5]), ({"prompt": "森の中の鹿"}, [1, .5, .5])):
            with self.subTest(change):
                self.assertEqual(long_movie.work(replace(turbo, **change)), expected)
        fine = replace(turbo, density=long_movie.fine_choice.FINE)  # 見本の計算は、1 本の動画で 1 回で済む
        self.assertEqual(long_movie.work(fine), [1, 1, 1])
        self.assertEqual(long_movie.work(replace(fine, redo=2, sample=("侍", 1))), [.1, 2, .1])
        self.assertEqual(long_movie.pictures(long_movie.parts_of(fine)), 3)
        self.assertEqual(long_movie.work(self.request), [4, 4, 4])
        self.assertEqual(long_movie.work(replace(self.request, engine="wan14", redo=2)), [.1, 4, 4])  # 続けて作る物は、後ろも作り直す

    def test_a_person_wears_the_same_clothes_in_every_scene(self):
        """服が書かれていないと、場面が替わるたびに別の服になり、別の人に見える。"""
        from dataclasses import replace
        for engine in ("turbo", "wan"):
            with self.subTest(engine):
                self.made.clear()
                request = replace(self.request, engine=engine, prompt="少女が森を歩く。少女が草原を走る", seconds=10, destination=str(self.root / f"{engine}.mp4"))
                clothes, = long_movie.worn(request).values()
                self.run_job(request)
                self.assertEqual([text.count(f"{clothes}の少女") for text, _ in self.made], [1, 1])
                self.assertIn(f"少女は「{clothes}」", long_movie.plan_note(request))
                self.assertIn("1. 少女が森を歩く（5秒）", long_movie.plan_note(request), "画面に出す場面の文は、書かれたままにします。")
                for again in range(3):
                    self.assertEqual(long_movie.worn(long_movie.redo(request, "a.mp4", 2, again=again)), {"少女": clothes}, "作り直した場面だけ、別の服になります。")
        self.assertIn(clothes, long_movie.sample_of(replace(request, engine="turbo"))[0])
        old = replace(request, engine="turbo", redo=2, sample=("少女が森を歩く、実写風", 1))
        self.assertEqual(long_movie.worn(old), {}, "服を決めずに作った動画の場面に、服を足しました。")
        for change in (dict(engine="wan14"), dict(engine="wan22", reference="a.png")):
            self.assertEqual(long_movie.worn(replace(request, **change)), {}, "前の場面から続ける動画に、服を足しました。")
        self.assertGreater(len({long_movie.worn(replace(request, seed=seed))["少女"] for seed in range(20)}), 2, "いつも同じ服になります。")

    def test_the_sample_is_kept_only_while_a_movie_of_several_fine_pictures_is_made(self):
        from dataclasses import replace
        from contextlib import nullcontext
        fine = replace(self.request, engine="turbo", density=long_movie.fine_choice.FINE)
        for change, kept in (({}, True), ({"density": own_picture.OWN}, False), ({"prompt": "夕日の海"}, False)):
            with self.subTest(change), patch.object(long_movie, "one_sample", side_effect=lambda place: nullcontext()) as place:
                self.run_job(replace(fine, destination=str(self.root / f"{len(change)}{kept}.mp4"), **change))
                self.assertEqual([call.args[0] is not None for call in place.call_args_list], [kept])

    def test_the_next_scene_starts_from_the_last_frame(self):
        from dataclasses import replace
        art = self.root / "art.png"
        art.write_bytes(b"")
        self.assertEqual(self.run_job(replace(self.request, engine="wan22", reference=str(art)))[1], "")
        self.assertEqual(self.references, ["art.png", "last-01.png", "last-02.png"])
        self.references.clear()
        self.run_job(replace(self.request, engine="wan22", reference=str(art), anchor=True, destination=str(self.root / "b.mp4")))
        self.assertEqual(self.references, ["art.png"] * 3)  # 待機は、毎回、元の姿勢から始めて戻る

    def test_the_scenes_that_remain_are_counted(self):
        """1 つもできていないときや、場面が消えるときに、「残っています」と言わない。"""
        self.assertEqual(long_movie.kept(self.request), 0)
        self.fail_at = 3
        self.assertIn("2 場面目までは残っています", self.run_job()[1])
        self.assertEqual(long_movie.kept(self.request), 2)
        self.fail_at = len(self.made) + 1
        with patch.object(long_movie, "_cleaned_later", return_value=False):
            self.assertNotIn("残っています", self.run_job()[1])
        self.assertEqual(long_movie.kept(self.request), 0)

    def test_every_scene_has_one_look(self):
        """画風を書かないと、同じ動画の中で、写真の場面と絵の場面が混ざっていた。"""
        from dataclasses import replace
        self.run_job()
        self.assertTrue(all(text.endswith("、実写風") for text, _ in self.made), self.made)
        self.assertIn(long_movie.LOOK, long_movie.plan_note(self.request))
        for change in (dict(prompt=self.TEXT + "、アニメ風"), dict(prompt="水彩画。" + self.TEXT), dict(engine="turbo", density=own_picture.OWN), dict(engine="wan22")):
            self.assertEqual(long_movie.style(replace(self.request, **change)), "")
        for text in ("ジブリっぽく、少女が走る。転ぶ", "ちびキャラが走る。転ぶ", "anime girl runs. She falls."):
            self.assertEqual(long_movie.style(replace(self.request, prompt=text)), "")
        for text in ("少女が歩く。風が吹く", "春風が吹く。桜が散る", "和風の部屋。猫が起きる。歩く"):
            self.assertEqual(long_movie.style(replace(self.request, prompt=text)), "、実写風")

    def test_one_picture_goes_on_to_the_end(self):
        """AI 作画の長い動画は、絵を 1 回だけ描き、前の場面の終わりから折り返して続ける。後半が別の絵にならない。"""
        from dataclasses import replace
        path, error, stopped = self.run_job(replace(self.request, prompt="猫が歩く", seconds=18, engine="turbo"))
        self.assertEqual((error, stopped), ("", False))
        self.assertEqual(self.made, [("猫が歩く、実写風", 5)])  # 描くのは、最初の場面だけ
        done = ffmpeg_run(["-nostdin", "-i", path, "-map", "0:v", "-f", "null", "-"], capture_output=True, timeout=60)
        self.assertEqual(int(re.findall(rb"frame=\s*(\d+)", done.stderr)[-1]), 18 * 16)

        def pixel(second):
            shot = ffmpeg_run(["-v", "error", "-ss", str(second), "-i", path, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                              capture_output=True, timeout=60, check=True)
            return shot.stdout[:3]
        first = pixel(1)
        for second in (6, 11, 17):  # 試験の場面には色の印が無いので、作り直した場面は、わずかに色がずれる
            self.assertLess(max(abs(a - b) for a, b in zip(pixel(second), first)), 40, second)

    def test_the_same_words_are_not_the_same_picture(self):
        from dataclasses import replace
        self.run_job(replace(self.request, prompt="猫が歩く", seconds=60, seed=7))
        self.assertEqual(len(self.made), 12)
        self.assertEqual(len({(text, seed) for (text, _), seed in zip(self.made, self.seeds)}), 12)

    def test_scenes_of_another_model_or_picture_are_not_mixed_in(self):
        from dataclasses import replace
        art = self.root / "art.png"
        art.write_bytes(b"1")
        request = replace(self.request, engine="wan22", reference=str(art))
        self.fail_at = 3
        self.run_job(request)
        art.write_bytes(b"2")
        self.run_job(request)
        self.assertEqual(len(self.made), 5)
        self.made.clear()
        request = replace(self.request, engine="turbo", density=own_picture.OWN, destination=str(self.root / "b.mp4"))
        for name in ("a", "b"):
            model = self.root / name
            model.write_bytes(b"x")
            self.fail_at = 3 if name == "a" else None
            with patch.object(own_picture, "chosen", return_value=str(model)):
                self.run_job(request)
        self.assertEqual(len(self.made), 5)

    def test_a_failed_save_keeps_the_scenes(self):
        with patch.object(InstructionJob, "_commit", side_effect=PermissionError("保存できません")):
            self.assertIn("保存", self.run_job()[1])
        self.assertEqual(self.run_job()[1], "")
        self.assertEqual(len(self.made), 3)
        self.assertEqual([item.name for item in self.root.iterdir()], ["out.mp4"])

    def frames(self, path):
        """それぞれの秒の真ん中の色。"""
        raw = ffmpeg_run(["-nostdin", "-v", "error", "-i", str(path), "-vf", "fps=1,scale=1:1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         capture_output=True, timeout=60).stdout
        return [max(range(3), key=raw[at:at + 3].__getitem__) if max(raw[at:at + 3]) - min(raw[at:at + 3]) > 60 else 3 for at in range(0, len(raw), 3)]

    def test_only_the_chosen_scene_is_made_again(self):
        """1 つの場面が崩れただけで、全部を作り直して待たせない。"""
        self.assertEqual(self.run_job()[1], "")
        before = self.frames(self.request.destination)
        self.made.clear()
        self.made += [("", 0)] * 3  # 次の場面の色を、前と変える
        again = replace(long_movie.redo(self.request, self.request.destination, 2, "敵が逃げる"), destination=str(self.root / "b.mp4"))
        self.assertEqual(self.run_job(again)[1], "")
        self.assertEqual([(text.split("、")[0], seconds) for text, seconds in self.made[3:]], [("敵が逃げる", 4)])
        after = self.frames(again.destination)
        self.assertEqual((len(after), before[:4], before[8:]), (12, after[:4], after[8:]))
        self.assertNotEqual(before[4:8], after[4:8])
        self.assertEqual(sorted(item.name for item in self.root.iterdir()), ["b.mp4", "out.mp4"])
        # 書き直した内容は、次の作り直しにも残る
        whole = long_movie.settled(again)
        self.assertEqual((whole.redo, whole.made_from, long_movie.parts_of(whole)[1][0]), (0, "", "敵が逃げる"))

    def test_every_scene_of_an_uneven_movie_can_be_made_again(self):
        """切れ目が 1 コマでもずれると、別の場面の絵が混ざる。"""
        for fps, seconds in ((16, 13), (24, 11), (30, 7)):
            request = replace(self.request, fps=fps, seconds=seconds, destination=str(self.root / f"{fps}.mp4"))
            self.assertEqual(self.run_job(request)[1], "")
            count = len(long_movie.parts_of(request))
            for at in range(1, count + 1):
                again = replace(long_movie.redo(request, request.destination, at), destination=str(self.root / f"{fps}-{at}.mp4"))
                made = len(self.made)
                self.assertEqual(self.run_job(again)[1], "")
                self.assertEqual(len(self.made), made + 1)
                done = ffmpeg_run(["-nostdin", "-i", again.destination, "-map", "0:v", "-f", "null", "-"], capture_output=True, timeout=60)
                self.assertEqual(int(re.findall(rb"frame=\s*(\d+)", done.stderr)[-1]), seconds * fps)

    def test_rewritten_scenes_stay_when_the_length_changes(self):
        again = long_movie.settled(long_movie.redo(self.request, "a.mp4", 2, "敵が逃げる"))
        longer = long_movie.of_length(again, 20)
        self.assertEqual((longer.seconds, sum(seconds for _, seconds in longer.parts)), (20, 20))
        self.assertTrue(any(text.startswith("敵が逃げる") for text, _ in longer.parts))
        self.assertFalse(any("戦う" in text for text, _ in longer.parts))
        shortest = long_movie.of_length(again, 2)
        self.assertEqual((shortest.parts, "敵が逃げる" in shortest.prompt), ((), True))
        self.assertEqual(long_movie.parts_of(shortest), [(shortest.prompt, 2)])

    def test_scenes_that_go_on_are_made_again_to_the_end(self):
        art = self.root / "art.png"
        art.write_bytes(b"")
        request = replace(self.request, engine="wan22", reference=str(art))
        self.assertEqual(self.run_job(request)[1], "")
        self.made.clear()
        self.references.clear()
        again = replace(long_movie.redo(request, request.destination, 2), destination=str(self.root / "b.mp4"))
        self.assertIn("から後ろ", long_movie.plan_note(again))
        self.assertEqual(self.run_job(again)[1], "")
        self.assertEqual(self.references, ["last-01.png", "last-02.png"])

    def test_a_movie_cut_by_hand_is_not_mixed(self):
        self.assertEqual(self.run_job()[1], "")
        other = self.root / "other.mp4"
        ffmpeg_run(["-v", "error", "-y", "-f", "lavfi", "-i", "color=red:s=64x36:r=16", "-t", "5", "-pix_fmt", "yuv420p", str(other)], check=True, timeout=60)
        made = len(self.made)
        error = self.run_job(replace(long_movie.redo(self.request, other, 2), destination=str(self.root / "b.mp4")))[1]
        self.assertIn("場面だけを作り直せません", error)
        self.assertEqual(len(self.made), made)
        with self.assertRaisesRegex(ValueError, "1〜3"):
            long_movie.redo(self.request, other, 4)

    def test_a_movie_that_is_gone_is_told_in_plain_words(self):
        self.assertEqual(self.run_job()[1], "")
        made = len(self.made)
        Path(self.request.destination).unlink()
        error = self.run_job(replace(long_movie.redo(self.request, self.request.destination, 2), destination=str(self.root / "b.mp4")))[1]
        self.assertIn("前の動画が見つからない", error)
        self.assertEqual(len(self.made), made)

    def test_a_stopped_redo_goes_on(self):
        self.assertEqual(self.run_job()[1], "")
        again = replace(long_movie.redo(self.request, self.request.destination, 1), destination=str(self.root / "b.mp4"))
        self.fail_at = len(self.made) + 1
        self.assertIn("メモリー", self.run_job(again)[1])
        self.assertEqual(self.run_job(again)[1], "")

    def test_a_failure_goes_on_from_the_scene_that_failed(self):
        self.fail_at = 3
        _, error, _ = self.run_job()
        self.assertIn("メモリー", error)
        self.assertIn("2 場面目まで", error)
        path, error, _ = self.run_job()
        self.assertEqual(error, "")
        self.assertEqual(len(self.made), 3)  # できていた 2 つは、作り直さない
        self.assertTrue(Path(path).is_file())


if __name__ == "__main__":
    unittest.main()
