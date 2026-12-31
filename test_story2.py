"""短編の、全場面に入る共通の語・長さの読み・長さの欄・知らせ・完成版の確かめ。"""
from dataclasses import replace
import os
from pathlib import Path
import random
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker.story import (BLEND_REMAKE, ENGINES, Shot, Story, anchors, blended_path, duration, finished_movie,
                              shared_design, visual_path, voice_path)
from moviemaker import getting_started, story

try:
    from moviemaker.story_view import ProductionJob, StoryView
    from moviemaker.desktop import Editor, create_application
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtGui import QImage
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QAbstractItemView, QApplication, QComboBox, QDialog, QMessageBox, QPushButton
except ModuleNotFoundError as exc:
    if not exc.name.startswith("PySide6"):
        raise
    StoryView = None


class SharedDesignTest(unittest.TestCase):
    """全場面の指示に入る語は、どの場面にも当てはまる物だけにする。迷う語は入れない。"""

    def check(self, cases):
        for brief, cast, style in cases:
            with self.subTest(brief):
                self.assertEqual(shared_design(brief), (cast, style))

    def test_words_that_are_not_people_stay_out(self):
        self.check((
            # 「手がかり」「生き物」は 1 語。語の一部を人物にしない
            ("探偵の田中が夜の東京を歩く。路地裏で手がかりを見つける。", "探偵の田中", "映画風の光"),
            ("ジブリ風の田舎で、少年が不思議な生き物に出会う。", "少年", "ジブリ風、映画風の光"),
            ("少年が乗り物に乗る。", "少年", "映画風の光"),
            # 鳴る物、天気や波は、映す人物ではない
            ("空っぽの教室。チャイムが鳴る。最後に先生が入ってくる。", "", "空っぽの教室、映画風の光"),
            ("波が砂の城を崩す。子どもが泣く。", "", "映画風の光"),
            ("台風が街を襲う。人々が避難する。", "", "映画風の光"),
            # 鳴く動物は人物
            ("犬が鳴く。", "犬", "映画風の光")))

    def test_wind_is_not_a_drawing_style(self):
        self.check((
            ("ビル風の吹く交差点で、女性が傘をさす。", "女性", "映画風の光"),
            # 画風の語は、今までどおり入る
            ("絵本風のアニメで、少女が歌う。", "少女", "絵本風、アニメ調、映画風の光")))

    def test_people_who_appear_later_stay_out(self):
        self.check((
            ("ミナが杖を振る。ドラゴンが現れる。", "ミナ", "映画風の光"),
            ("狐が雪の森を走る。少女に出会う。", "狐", "雪の森、映画風の光"),
            ("アリスが不思議な森を歩く。ウサギに出会う。", "アリス", "不思議な森、映画風の光"),
            ("白い灯台が光る。船が港に入る。最後に少女が手を振る。", "白い灯台", "映画風の光"),
            ("古い時計が部屋で時を刻む。針が止まる。", "古い時計", "部屋、映画風の光"),
            # ひらがなの名前は取り出せない。あとの文の人物を、代わりに入れない
            ("さくらちゃんが学校へ走る。教室で友達に会う。", "", "映画風の光"),
            # 「最後に」で始まる文の人物は、話の途中から出る
            ("夜の街を歩く。最後に少女が振り向く。", "", "夜の街、映画風の光"),
            # 同じ文の中で出会う相手は、今までどおり入る
            ("黒猫が路地裏を歩き、最後に少女と出会う。", "黒猫、少女", "路地裏、映画風の光"),
            # 主語の無い文のあとで紹介される人物は入る
            ("サイバーパンク風。アンドロイドがネオン街を歩く。", "アンドロイド", "サイバーパンク、ネオン街、映画風の光")))

    def test_places_that_change_stay_out(self):
        self.check((
            ("少年と黒い犬が森の中を冒険する。川を渡る。洞窟で宝箱を見つける。", "少年、黒い犬", "映画風の光"),
            ("ロケットが発射台から打ち上がる。宇宙で地球を見下ろす。", "ロケット", "映画風の光"),
            ("少女が家を出る。電車で海へ行く。浜辺で貝を拾う。", "少女", "映画風の光"),
            ("ロボットのピコが工場で目を覚ます。外へ出て花を見つける。", "ロボット", "映画風の光"),
            # 1 文字の舞台は、1 語だけでは別の語に英訳されやすい
            ("魔女が箒で空を飛ぶ。", "魔女", "映画風の光"),
            ("海。少女が歩く。", "少女", "映画風の光"),
            # 場所が 1 つの話は、今までどおり入る
            ("金魚が鉢の中を泳ぐ。", "金魚", "鉢の中、映画風の光"),
            ("赤い風船が街の上を飛ぶ。雲の中に消える。", "赤い風船", "街の上、映画風の光"),
            ("水彩画風のアニメで、少女が花畑を走る。", "少女", "花畑、水彩画風、アニメ調、映画風の光")))

    def test_people_and_animals_written_in_hiragana_are_in_every_scene(self):
        self.check((
            ("お母さんがキッチンでカレーを作る。子どもが手伝う", "お母さん", "映画風の光"),
            ("小さな女の子が笑う", "小さな女の子", "映画風の光"), ("銀髪の女の子が歩く", "銀髪の女の子", "映画風の光"),
            ("くまの親子が川で魚を取る", "くまの親子", "映画風の光"), ("少年といぬが旅をする", "少年、いぬ", "映画風の光"),
            # 語の一部、続きのある語、途中の文から出る人物は入れない
            ("ねこはしる", "", "映画風の光"), ("ねこじゃらしが揺れる", "", "映画風の光"),
            ("少年が海で遊ぶ。最後におばあさんが来る", "少年", "映画風の光"),
            ("くまができた会社員が歩く", "会社員", "映画風の光"), ("おばけもいない夜に少年が歩く", "少年", "映画風の光"),
            ("目の下のくまが目立つ会社員が歩く", "会社員", "映画風の光"), ("ことりと音がする部屋で少女が眠る", "少女", "部屋、映画風の光"),
        ))

    def test_words_that_translate_badly_alone_stay_out(self):
        """共通の語は 1 語ずつ英訳される。翻訳モデルで 1 語だけを訳して、別の語になった形は入れない。"""
        self.check((
            # 鯉は all、鶴は Tsuru、和風は The Yumbu、洋風は EGYPT、先生は Doctor になる
            ("和風の庭で、鯉が池を泳ぐ。", "", "映画風の光"),
            ("鶴が湖に舞い降りる。", "", "映画風の光"),
            ("侍が竹林で敵と戦う。最後に刀を納める。和風。", "侍、敵", "竹林、映画風の光"),
            ("洋風。少女が紅茶を飲む。", "少女", "映画風の光"),
            ("洋風の屋敷。執事が紅茶を運ぶ。", "執事", "映画風の光"),
            ("先生が黒板に数式を書く。生徒が手を挙げる。", "", "映画風の光"),
            # 1 語で正しく訳される 1 文字の語は入る
            ("猫が東京から京都へ旅する。", "猫", "映画風の光"),
            # 短いカタカナの名前は外し、種類の語だけを入れる（柴犬のコロ は The dog's coo になる）
            ("おばあさんと柴犬のコロが公園を散歩する。ベンチで休む。", "おばあさん、柴犬", "公園、映画風の光"),
            ("白い猫のミケが港町を歩く。", "白い猫", "港町、映画風の光"),
            # カタカナの側が種類の語のとき、3 文字より長いカタカナのときは、そのまま入れる
            ("森のクマが魚をとる。", "森のクマ", "映画風の光"),
            ("赤いドレスのメイドが掃除する。", "赤いドレスのメイド", "映画風の光"),
            ("駅員のケンジが雪かきをする。", "駅員のケンジ", "映画風の光"),
            ("銀髪のアンドロイドが歩く。", "銀髪のアンドロイド", "映画風の光"),
            # 「風」を付けない形なら、決まった英語になる
            ("スチームパンク風。飛行船が飛ぶ。", "飛行船", "スチームパンク、映画風の光")))


class LengthTest(unittest.TestCase):
    """依頼文の長さは、長さを指定した言い方だけから読む。"""

    def test_figures_of_speech_are_not_lengths(self):
        for brief in ("二、三秒", "二、三秒。", "二〜三秒", "1分1秒を争う", "1分1秒を争うレース", "一分一秒を大切に", "1分1秒を惜しむ",
                      "1秒でも早く", "1秒でも速く走る", "あと10秒の命", "あと10秒の命のロボット", "あと5秒で爆発する",
                      "残り3秒でシュートを決める", "あと1分で電車が出る", "残り1分の攻防", "あと三十秒。",
                      "数十二秒。", "10秒を数える子ども"):
            with self.subTest(brief):
                self.assertEqual(duration(brief), 30)
                # 長さとして読まない数字は、場面の文に残る
                self.assertEqual("、".join(anchors(brief)), brief.strip("。"))

    def test_length_is_read_after_a_figure_of_speech(self):
        self.assertEqual(duration("あと10秒で発射するロケット。20秒の動画"), 20)
        self.assertEqual(duration("1分1秒を争うレースの45秒のアニメ"), 45)

    def test_lengths_are_still_read(self):
        for brief, seconds in (("30秒", 30), ("1分30秒", 90), ("2分半", 150), ("1.5分", 90), ("約20秒", 20), ("長さは45秒", 45),
                               ("一分半", 90), ("十秒間", 10), ("九十秒", 90), ("二分三十秒", 150), ("百二十秒くらい", 120),
                               ("五秒で作って", 5), ("１分３０秒", 90), ("猫が歩く。15秒", 15), ("十五秒ほど", 15), ("6秒", 6),
                               ("10秒でも20秒でもよい", 10), ("最後まで10秒の動画", 10),
                               # 算用数字の分に漢数字の秒が続くときも、分と秒を足す
                               ("1分三十秒", 90), ("2分三十秒", 150), ("1分三十秒の動画", 90), ("2分四十五秒の動画", 165),
                               ("1.5分", 90), ("1分数秒", 60)):
            with self.subTest(brief):
                self.assertEqual(duration(brief), seconds)

    def test_mixed_digits_are_removed_from_the_scene(self):
        """長さとして読んだ「1分三十秒の動画」は、場面の文に残さない。言い回しは、長さとして読まない。"""
        self.assertEqual(anchors("黒猫が路地を歩く1分三十秒の動画"), ["黒猫が路地を歩く"])
        for brief in ("1分一秒を争う", "1分一秒を大切に"):
            with self.subTest(brief):
                self.assertEqual(duration(brief), 30)
                self.assertEqual(anchors(brief), [brief])


class PlanLineTest(unittest.TestCase):
    """脚本の行のうち、場面だけを残す。場面を捨てると、あとの場面が前に詰まり、足りない分は依頼文の繰り返しになる。"""

    def first(self, line):
        shot = story.parse_plan(line+"\n鳥が空を飛ぶ | 高いね", "少女の物語", 10, 2)[0]
        return shot.action, shot.words

    def test_a_scene_about_music_or_words_is_kept(self):
        for line, expected in (("少女が音楽に合わせて踊る | 楽しいね", ("少女が音楽に合わせて踊る", "楽しいね")),
                               ("音楽室でピアノを弾く少年 | きれいな音", ("音楽室でピアノを弾く少年", "きれいな音")),
                               ("女優が台詞を練習する | もう一度", ("女優が台詞を練習する", "もう一度")),
                               ("バンドが駅前で音楽を演奏する | 聞いて", ("バンドが駅前で音楽を演奏する", "聞いて")),
                               ("少年が海辺を走る様子を描写 | 待って", ("少年が海辺を走る", "待って")),
                               ("映像の描写：犬が雪の上を歩く | 寒いね", ("犬が雪の上を歩く", "寒いね")),
                               ("映像の描写 | 猫が窓辺で眠る | おやすみ", ("猫が窓辺で眠る", "おやすみ"))):
            with self.subTest(line):
                self.assertEqual(self.first(line), expected)

    def test_a_line_that_is_not_a_scene_is_dropped(self):
        for line in ("映像の描写 | 短い台詞", "映像 | 台詞", "映像の描写 | またね", "音楽 | なし", "音楽：軽快なピアノ | なし", "静かな音楽が流れる | なし",
                     "軽快な音楽を付ける | なし", "ナレーション | 昔々", "台詞：こんにちは | なし", "カット数：3 | なし", "説明 | 脚本です", "--- | ---",
                     "各行は「映像の描写 | 短い台詞」の形式"):
            with self.subTest(line):
                self.assertEqual(self.first(line), ("鳥が空を飛ぶ", "高いね"))


class FinishedMovieTest(unittest.TestCase):
    def test_spaces_around_the_brief_and_lines_do_not_hide_the_movie(self):
        """依頼文と台詞の前後の空白は動画に出ない。その違いだけの脚本には、書き出した動画を完成版として出す。"""
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            story = Story("青い画面", (Shot("青い空", "青です", seconds=1, source="青.mp4"), Shot("赤い空", seconds=1, source="赤.mp4")),
                          mood="なし", voice=False)
            story.save(folder/"作品-01.story.json")
            for name in ("作品-01.mp4", "作品-01.movie.json"):
                (folder/name).write_bytes(b"x")
            path = folder/"短編.story.json"
            lines = lambda *words: replace(story, shots=tuple(replace(shot, words=text) for shot, text in zip(story.shots, words)))
            for same in (story, replace(story, brief="青い画面 "), replace(story, brief="\n　青い画面\n"),
                         lines("青です ", ""), lines(" 青です", "　")):
                with self.subTest(same=same):
                    self.assertEqual(finished_movie(path, same), folder/"作品-01.mp4")
            # 中身が違う脚本、途中の空白が違う脚本、映像の指示が違う脚本には出さない
            for other in (replace(story, brief="赤い画面"), replace(story, brief="青い 画面"), lines("青 です", ""), lines("青です", "赤です"),
                          replace(story, shots=(replace(story.shots[0], action="青い空 "), story.shots[1]))):
                with self.subTest(other=other):
                    self.assertIsNone(finished_movie(path, other))

    def test_seed_matters_only_when_a_scene_is_generated(self):
        """シードは、生成する場面だけに効く。差し替え素材だけの脚本では、変えても同じ動画になる。"""
        placed = (Shot("青い空", seconds=1, source="青.mp4"), Shot("赤い空", seconds=1, source="赤.mp4"))
        for shots, same in ((placed, True), ((placed[0], replace(placed[1], source="")), False)):
            with self.subTest(same=same), tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                story = Story("空", shots, mood="なし", voice=False)
                self.export(story, folder)
                found = finished_movie(folder/"短編.story.json", replace(story, seed=story.seed+1))
                self.assertEqual(found, folder/"作品-01.mp4" if same else None)

    def export(self, story, folder):
        """書き出しが残す 3 つのファイルを置く。"""
        for name in ("作品-01.mp4", "作品-01.movie.json"):
            (folder/name).write_bytes(b"x")
        story.save(folder/"作品-01.story.json")

    def test_edited_copy_does_not_offer_the_old_movie(self):
        """書き出したときの写しを直接開いて変えても、変える前の動画を完成版にしない。元の内容に戻せば、また出す。"""
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            story = Story("猫", (Shot("猫が歩く"),), reference=str(folder/"猫.png"))
            self.export(story, folder)
            copy, script, video = folder/"作品-01.story.json", folder/"短編.story.json", folder/"作品-01.mp4"
            self.assertEqual(finished_movie(copy, Story.load(copy)), video)
            # 内容が同じ保存（空白だけ、資料絵の場所の書き方だけの違い）では、変えたことにしない
            for same in (story, replace(story, brief="猫 "), replace(story, reference="猫.png")):
                same.save(copy)
                self.assertEqual(finished_movie(copy, Story.load(copy)), video)
            for changed in (replace(story, style="水彩画"), replace(story, style="油絵")):
                changed.save(copy)
                self.assertIsNone(finished_movie(copy, Story.load(copy)))
                self.assertIsNone(finished_movie(script, changed))
                self.assertEqual(finished_movie(script, story), video)
            story.save(copy)
            self.assertEqual(finished_movie(copy, Story.load(copy)), video)

    def test_editing_one_copy_does_not_hide_another_movie_with_the_same_picture(self):
        """映像の同じ短編を 2 本書き出して、片方の写しだけを変えても、もう片方は完成版として出す。"""
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            first, second = (Story(brief, (Shot("猫が歩く"),)) for brief in ("猫", "散歩"))
            self.export(first, folder)
            for name in ("mp4", "movie.json"):
                (folder/f"作品-02.{name}").write_bytes((folder/f"作品-01.{name}").read_bytes())
            second.save(folder/"作品-02.story.json")
            replace(first, style="水彩画").save(folder/"作品-01.story.json")
            copy = folder/"作品-02.story.json"
            self.assertEqual(finished_movie(copy, Story.load(copy)), folder/"作品-02.mp4")
            copy = folder/"作品-01.story.json"
            self.assertIsNone(finished_movie(copy, Story.load(copy)))

    def test_replacing_the_edited_set_offers_the_new_movie(self):
        """写しを変えたあとに、揃った別の 3 つのファイルで上書きしたら、上書きした動画を完成版として出す。"""
        for style in ("水彩画", "油絵"):
            with self.subTest(style), tempfile.TemporaryDirectory() as temp:
                folder, other = Path(temp)/"動画", Path(temp)/"別 の"
                story, made = Story("猫", (Shot("猫が歩く"),)), Story("猫", (Shot("猫が歩く"),), style=style)
                for place, content, data in ((folder, story, b"old"), (other, made, b"new")):
                    place.mkdir()
                    self.export(content, place)
                    (place/"作品-01.mp4").write_bytes(data)
                copy = folder/"作品-01.story.json"
                replace(story, style="水彩画").save(copy)
                self.assertIsNone(finished_movie(copy, Story.load(copy)))
                for path in other.iterdir():
                    (folder/path.name).write_bytes(path.read_bytes())
                self.assertEqual(finished_movie(copy, Story.load(copy)), folder/"作品-01.mp4")
                self.assertIsNone(finished_movie(folder/"短編.story.json", story))
                # 上書きした組を変えたときも、変える前の動画は出さない
                replace(made, style="版画").save(copy)
                self.assertIsNone(finished_movie(copy, Story.load(copy)))
                self.assertEqual(finished_movie(folder/"短編.story.json", made), folder/"作品-01.mp4")


@unittest.skipIf(StoryView is None, "PySide6 がありません")
class ViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        # この PC の AI の準備の有無に、試験の結果を左右させない
        setup = patch("moviemaker.getting_started.needs_setup", return_value=False)
        self.needs_setup = setup.start()
        self.addCleanup(setup.stop)
        gpu = patch("moviemaker.getting_started.video_model_blocked", return_value="")
        gpu.start()
        self.addCleanup(gpu.stop)
        # 取得済みのモデルの有無にも左右させない
        for name in ("model_ready", "translator_ready", "writer_ready"):
            ready = patch(f"moviemaker.first_setup.{name}", return_value=True)
            ready.start()
            self.addCleanup(ready.stop)

    def test_a_new_story_starts_from_another_seed(self):
        """開くたびに同じ数字だと、指示を変えても、似た絵の短編が続く。"""
        first, second = self.story_window(), self.story_window()
        self.assertNotEqual(first.seed.value(), second.seed.value())
        self.assertEqual(first.saved, first.snapshot())  # 開いただけで「変更あり」にしない

    def story_window(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        view = StoryView(w)
        self.addCleanup(lambda: (setattr(view, "saved", view.snapshot()), view.reject()))
        return view

    def open_story(self, path):
        view = self.story_window()
        with patch.object(view, "refresh_boards"):
            view.open_file(str(path))
        limit = time.monotonic() + 60
        while view.job and time.monotonic() < limit:
            self.app.processEvents()
            time.sleep(.01)
        return view

    def finish_job(self, view, task, done=lambda _: None, **options):
        """短編の処理を 1 つ動かし、終わるまで待つ。タスクバーで知らせた相手を、順に返す。"""
        with patch.object(QApplication, "activeWindow", return_value=None), patch.object(QApplication, "alert") as alert:
            view.run(task, done, **options)
            limit = time.monotonic() + 60
            while view.job and time.monotonic() < limit:
                self.app.processEvents()
                time.sleep(.01)
        self.assertIsNone(view.job)
        return [call.args[0] for call in alert.call_args_list]

    def test_the_pc_does_not_sleep_while_a_story_is_made(self):
        for error in (None, RuntimeError("x"), InterruptedError("y")):
            with self.subTest(error=error), patch("moviemaker.gpu_setup.keep_awake") as awake:
                def task(_job):
                    self.assertEqual([call.args for call in awake.call_args_list], [(True,)])
                    if error:
                        raise error
                    return "できた"
                job = ProductionJob(task, None)
                job.run()
                self.assertEqual([call.args for call in awake.call_args_list], [(True,), (False,)])
                self.assertEqual((job.result, job.error), (None, str(error)) if error else ("できた", None))

    def test_a_person_who_is_away_is_told_when_a_story_ends(self):
        view = self.story_window()
        def fail(error):
            def task(_job):
                raise error
            return task
        editor = view.parent()
        order = []
        with patch("moviemaker.story_view.call_attention", side_effect=lambda _: order.append("知らせ")):
            self.finish_job(view, lambda _: 1, lambda _: order.append("続き"))
        self.assertEqual(order, ["知らせ", "続き"])  # 続きで出る確認の窓は、閉じるまで先へ進まない。その前に知らせる
        self.assertEqual(self.finish_job(view, lambda _: 1), [editor])
        self.assertEqual(self.finish_job(view, fail(RuntimeError("止まりました"))), [editor])
        self.assertEqual(self.finish_job(view, fail(InterruptedError("作成を中止しました。"))), [])  # 自分で止めた人
        video = self.folder/"a.mp4"
        video.write_bytes(b"x")
        view.sources = [("", 0)]
        with patch.object(view, "location", return_value=video), patch.object(ProductionJob, "board"), \
                patch.object(QApplication, "activeWindow", return_value=None), patch.object(QApplication, "alert") as alert:
            view.refresh_boards()  # 絵を並べ直すだけの短い処理
            limit = time.monotonic() + 60
            while view.job and time.monotonic() < limit:
                self.app.processEvents()
                time.sleep(.01)
        alert.assert_not_called()
        view.sources = []

    def test_making_a_whole_story_tells_only_the_last_end(self):
        """「依頼から一括制作」は、脚本のあとに書き出しが続く。途中では呼び戻さず、続けられなかったときは知らせる。"""
        for goes_on, error, times in ((True, None, 1), (False, None, 1), (True, RuntimeError("x"), 1)):
            view = self.story_window()
            view.brief.setPlainText("青い空の映像 5秒")
            told = []
            def render():
                self.assertEqual(told, [])
                if goes_on:
                    view.run(lambda _: told.append("書き出し"), lambda _: None)
            with self.subTest(goes_on=goes_on, error=error), patch.object(view, "check_picture"), \
                    patch.object(view, "setup_offered", return_value=False), \
                    patch.object(view, "choose_path", return_value=self.folder/"a.story.json"), \
                    patch.object(view, "start_render", side_effect=render), \
                    patch("moviemaker.story_view.write_plan", return_value=(Shot("青い空", seconds=5),), side_effect=error), \
                    patch("moviemaker.story_view.call_attention") as attention:
                view.plan(True)
                limit = time.monotonic() + 60
                while view.job and time.monotonic() < limit:
                    self.app.processEvents()
                    time.sleep(.01)
                self.assertEqual(attention.call_count, times)

    def test_finished_long_scene_can_return_to_its_length(self):
        """映像が素材に残っている長い場面は作り直さないので、長さの欄を下げたあとも、その秒数までは戻せる。"""
        story = Story("旅", (Shot("歩く", "行こう", seconds=8), Shot("走る", seconds=8)), engine="wan", mood="なし", voice=False)
        made = visual_path(story, story.shots[0], self.folder)
        made.parent.mkdir(exist_ok=True)
        made.write_bytes(b"video")
        path = self.folder/"旅.story.json"
        story.save(path)
        view = self.open_story(path)
        box = view.table.cellWidget(0, 3)
        self.assertEqual((box.value(), box.maximum()), (8, 8))
        box.stepDown()
        self.assertEqual(box.value(), 7)
        box.stepUp()
        self.assertEqual(box.value(), 8)
        box.setValue(3)
        box.setValue(8)
        self.assertEqual(box.value(), 8)
        # 映像が残っている秒数より長くはできない
        box.setValue(9)
        self.assertEqual(box.value(), 8)
        # 映像がまだ無い場面は、上限以下に直したら、長い秒数をまた入れられない
        other = view.table.cellWidget(1, 3)
        other.setValue(6)
        other.setValue(8)
        self.assertEqual((other.value(), other.maximum()), (6, 6))
        # 指示を変えた場面は作り直すので、長い秒数に戻せない
        box.setValue(5)
        view.table.item(0, 1).setText("泳ぐ")
        box.setValue(8)
        self.assertEqual(box.value(), 5)
        # 指示を元に戻せば、作成済みの映像の秒数に戻せる
        view.table.item(0, 1).setText("歩く")
        box.setValue(8)
        self.assertEqual(box.value(), 8)

    def test_changing_a_length_does_not_read_the_reference_again(self):
        """資料絵が大きいと、長さの欄を 1 つ動かすたびに場面の数だけ読み直すことになり、画面が止まる。"""
        picture = self.folder/"資料絵.png"
        picture.write_bytes(b"picture" * 1000)
        shots = tuple(Shot(f"歩く{n}", seconds=5) for n in range(6))
        story = Story("旅", shots, engine="vace", reference=picture.name, mood="なし", voice=False)
        path = self.folder/"旅.story.json"
        story.save(path)
        reads = []
        original = Path.read_bytes

        def counted(file):
            if file.name == picture.name:
                reads.append(file)
            return original(file)

        with patch.object(Path, "read_bytes", counted):
            view = self.open_story(path)
            box = view.table.cellWidget(0, 3)
            for seconds in (4, 3, 4, 5):
                box.setValue(seconds)
        self.assertLessEqual(len(reads), 1)

    def test_replaced_reference_is_a_different_scene(self):
        """指紋を覚えていても、資料絵を差し替えたら、前の絵で作った映像を使わない。大きさが同じ絵でも見分ける。"""
        picture = self.folder/"資料絵.png"
        picture.write_bytes(b"first!")
        os.utime(picture, ns=(10**18, 10**18))
        story = Story("旅", (Shot("歩く", seconds=5),), engine="vace", reference=picture.name)
        first = visual_path(story, story.shots[0], self.folder)
        self.assertEqual(visual_path(story, story.shots[0], self.folder), first)
        picture.write_bytes(b"second")
        os.utime(picture, ns=(2 * 10**18, 2 * 10**18))
        second = visual_path(story, story.shots[0], self.folder)
        self.assertNotEqual(second, first)
        # 元の絵に戻せば、元の映像の名前に戻る
        picture.write_bytes(b"first!")
        os.utime(picture, ns=(3 * 10**18, 3 * 10**18))
        self.assertEqual(visual_path(story, story.shots[0], self.folder), first)
        # 資料絵が無くなったら、どちらの映像とも別の名前にする
        picture.unlink()
        self.assertNotIn(visual_path(story, story.shots[0], self.folder), (first, second))

    def test_length_notice_goes_away_when_it_no_longer_applies(self):
        """「場面 N が長すぎます」は、生成方式を戻したとき、長さを直したときに消す。"""
        view = self.story_window()
        view.set_rows([Shot("港を船が進む", seconds=8), Shot("船が霧に消える", seconds=8)], refresh=False)
        view.engine.setCurrentText(ENGINES["wan"])
        self.assertIn("場面 1、2 が長すぎます。", view.status.text())
        view.engine.setCurrentText(ENGINES["turbo"])
        self.assertNotIn("長すぎます", view.status.text())
        view.engine.setCurrentText(ENGINES["wan"])
        self.assertIn("場面 1、2 が長すぎます。", view.status.text())
        # 1 つ直したら、残りの場面だけを知らせる。全部直したら消す
        view.table.cellWidget(0, 3).setValue(5)
        self.assertIn("場面 2 が長すぎます。", view.status.text())
        view.table.cellWidget(1, 3).setValue(4)
        self.assertNotIn("長すぎます", view.status.text())
        # 長すぎる場面を消したときも消す
        view.set_rows([Shot("港を船が進む", seconds=5), Shot("船が霧に消える", seconds=8)], refresh=False)
        view.engine.setCurrentText(ENGINES["turbo"])
        view.table.cellWidget(1, 3).setValue(8)
        view.engine.setCurrentText(ENGINES["wan"])
        self.assertIn("場面 2 が長すぎます。", view.status.text())
        view.table.selectRow(1)
        view.delete()
        self.assertNotIn("長すぎます", view.status.text())
        # ほかの知らせは消さない
        view.status.setText("前の文")
        view.table.cellWidget(0, 3).setValue(4)
        view.engine.setCurrentText(ENGINES["turbo"])
        self.assertEqual(view.status.text(), "前の文")

    def revise(self, answer, note="もっと明るく"):
        """「AI に修正依頼」を、脚本のモデルの代役で動かし、確認の窓の文を返す。"""
        view = self.story_window()
        view.set_rows((Shot("犬が海で遊ぶ。遠景", "犬が海で遊ぶ", 5),), refresh=False)
        asked = []
        def worker(config, check, progress):
            Path(config["output"]).write_text(answer, encoding="utf8")
        def question(parent, title, text, *args):
            asked.append(text)
            return QMessageBox.StandardButton.No
        with patch("moviemaker.story.worker", worker), patch.object(view, "refresh_boards"), \
                patch("moviemaker.story_view.QInputDialog.getText", return_value=(note, True)), \
                patch("moviemaker.story_view.QMessageBox.question", question):
            view.revise()
            limit = time.monotonic() + 60
            while view.job and time.monotonic() < limit:
                self.app.processEvents()
                time.sleep(.01)
        self.assertEqual(len(asked), 1, view.status.text())
        self.revised = view
        return asked[0]

    def test_revision_tells_when_the_proposal_is_not_from_the_model(self):
        """AI の答えを使えずに、元の指示に修正内容をつないだ案は、そのことを確認の窓で伝える。"""
        joined = self.revise("画面：海の広がりが明るく見える。犬が海の上で遊ぶ。")
        self.assertEqual(joined, "場面 1 の修正案です。\n\n映像の指示\n元：犬が海で遊ぶ。遠景\n案：犬が海で遊ぶ。遠景。もっと明るく\n\n"
                                 "台詞\n変わりません：犬が海で遊ぶ\n\n"
                                 "AI の案を使えなかったため、元の映像の指示に修正内容を足した案です。\n\n"
                                 "この案を採用しますか？「いいえ」を選ぶと、元のままにします。")
        # AI の案を使えたときは、添えない
        written = self.revise("犬が朝日の海で遊ぶ | 楽しいね")
        self.assertEqual(written, "場面 1 の修正案です。\n\n映像の指示\n元：犬が海で遊ぶ。遠景\n案：犬が朝日の海で遊ぶ\n\n"
                                  "台詞\n元：犬が海で遊ぶ\n案：楽しいね\n\n"
                                  "この案を採用しますか？「いいえ」を選ぶと、元のままにします。")

    def buttons(self, view):
        return {b.text(): b for b in view.findChildren(QPushButton)}

    def green(self, view):
        return [text for text, b in self.buttons(view).items() if b.objectName() == "export"]

    def wait(self, view):
        limit = time.monotonic() + 60
        while view.job and time.monotonic() < limit:
            self.app.processEvents()
            time.sleep(.01)
        self.assertIsNone(view.job)

    def test_ai_work_offers_the_setup_before_asking_anything_else(self):
        """AI の準備がまだなら、保存先や資料絵を聞く前に準備を勧め、済んだら同じ操作を続ける。"""
        for name in ("plan", "auto", "render", "revise", "portrait", "model_drawings", "correct", "wan_idle", "single_take"):
            with self.subTest(name):
                view = self.story_window()
                view.brief.setPlainText("港を船が進む")
                view.set_rows([Shot("港を船が進む")], refresh=False)
                if name == "single_take":
                    view.reference = str(Path(self.enterContext(tempfile.TemporaryDirectory())) / "資料.png")
                    Path(view.reference).write_bytes(b"png")
                    view.engine.setCurrentText(ENGINES["vace"])
                self.needs_setup.return_value = True
                start = {"auto": lambda: view.plan(True), "render": view.start_render}.get(name) or getattr(view, name)
                with patch("moviemaker.getting_started.offer_setup") as offer, patch.object(view, "run") as run, \
                        patch.object(view, "choose_path", return_value=None) as where, \
                        patch("moviemaker.story_view.QInputDialog.getText", return_value=("", False)) as note, \
                        patch("moviemaker.story_view.QFileDialog.getOpenFileName", return_value=("", "")) as pick, \
                        patch("moviemaker.story_view.QFileDialog.getOpenFileNames", return_value=([], "")) as picks, \
                        patch("moviemaker.story_view.QMessageBox.question", return_value=QMessageBox.StandardButton.No) as ask:
                    start()
                    offer.assert_called_once()
                    for window in (run, where, note, pick, picks, ask):
                        window.assert_not_called()
                    parent, proceed, declined = offer.call_args.args
                    self.assertIs(parent, view)
                    # 断ったら理由を残す。短編の画面には無いメニューへは案内しない
                    declined(getting_started.SETUP_LATER)
                    self.assertIn("AI の準備がまだのため", view.status.text())
                    self.assertNotIn("ヘルプメニュー", view.status.text())
                    declined(getting_started.SETUP_UNFINISHED)
                    self.assertEqual(view.status.text(), getting_started.SETUP_UNFINISHED)
                    # 準備が済んだら、同じ操作の続きに進む
                    self.needs_setup.return_value = False
                    proceed()
                    offer.assert_called_once()
                    self.assertTrue(any(window.called for window in (run, where, note, pick, picks, ask)))

    def test_finished_materials_are_exported_without_the_setup(self):
        """映像も音声もそろっている脚本は、AI を使わずに書き出せるので、準備を勧めない。場面の作り直しでは勧める。"""
        story = Story("旅", (Shot("歩く", seconds=1),), mood="なし", voice=False)
        path = self.folder/"旅.story.json"
        story.save(path)
        view = self.open_story(path)
        self.needs_setup.return_value = True
        with patch("moviemaker.getting_started.offer_setup") as offer, patch.object(view, "run") as run:
            for made, single in ((visual_path(story, story.shots[0], self.folder), True), (voice_path(story, story.shots[0], self.folder), False)):
                view.start_render(single)
                run.assert_not_called()
                made.parent.mkdir(exist_ok=True)
                made.write_bytes(b"made")
                offer.reset_mock()
                view.start_render(single)
                if single:  # 作成済みの場面は、AI で作り直す。書き出しとは違い、準備が要る
                    offer.assert_called_once()
                    run.assert_not_called()
                    continue
                offer.assert_not_called()
                run.assert_called_once()

    def test_only_the_next_step_is_green(self):
        view = self.story_window()
        self.assertEqual(self.green(view), ["AI で脚本を作成"])
        view.set_rows([Shot("歩く", seconds=1)], refresh=False)
        self.assertEqual(self.green(view), ["全場面を書き出す"])
        view.set_output(self.folder/"作品-01.mp4")
        self.assertEqual(self.green(view), ["完成版を再生"])
        view.style.setText("水彩画")
        self.assertEqual(self.green(view), ["全場面を書き出す"])
        view.set_rows((), refresh=False)
        self.assertEqual(self.green(view), ["AI で脚本を作成"])

    def test_one_cut_tools_are_in_one_menu(self):
        view = self.story_window()
        menu = self.buttons(view)["1 カットだけ作る"].menu()
        texts = [action.text() for action in menu.actions() if not action.isSeparator()]
        for name in ("資料絵から原画生成", "原画・待機", "表情・待機", "全身の待機モーション", "絵コンテを1場面に置換", "動画モデル（有料"):
            self.assertEqual(len([text for text in texts if text.startswith(name)]), 1, name)
        for slot in ("model_drawings", "correct", "portrait", "wan_idle", "single_take", "omni_take"):
            self.assertTrue(callable(getattr(view, slot)))
        called = []
        with patch.object(view, "start_tool", called.append):
            for action in menu.actions():
                action.trigger()
        self.assertEqual(sorted(called), sorted(["model_drawings", "correct", "portrait", "wan_idle", "single_take", "omni_take"]))

    def test_buttons_that_would_do_nothing_are_disabled(self):
        view = self.story_window()
        names = ("↑", "↓", "削除", "映像を差し替え", "AI に修正依頼", "この場面を生成", "この場面を再生", "全場面を書き出す")
        buttons = self.buttons(view)
        self.assertEqual([name for name in names if buttons[name].isEnabled()], [])
        self.assertFalse(view.empty.isHidden())
        self.assertIn("AI で脚本を作成", view.empty.text())
        view.set_rows([Shot("歩く"), Shot("走る")], refresh=False)
        self.assertTrue(view.empty.isHidden())
        self.assertEqual([name for name in names if not buttons[name].isEnabled()], ["↑", "この場面を再生"])
        view.table.setCurrentCell(1, 1)
        self.assertEqual([name for name in names if not buttons[name].isEnabled()], ["↓", "この場面を再生"])

    def test_scene_can_be_played_with_a_button(self):
        story = Story("旅", (Shot("歩く"), Shot("走る")), mood="なし")
        made = visual_path(story, story.shots[1], self.folder)
        made.parent.mkdir()
        made.write_bytes(b"video")
        path = self.folder/"旅.story.json"
        story.save(path)
        view = self.open_story(path)
        play = self.buttons(view)["この場面を再生"]
        self.assertFalse(play.isEnabled())
        view.table.setCurrentCell(1, 1)
        self.assertTrue(play.isEnabled())
        with patch.object(view, "play_video") as video:
            play.click()
        video.assert_called_once_with(made)

    def test_empty_brief_moves_to_the_field(self):
        view = self.story_window()
        view.show()
        self.assertIs(view.focusWidget(), view.brief)
        view.table.setFocus()
        view.plan()
        self.assertIs(view.focusWidget(), view.brief)
        self.assertTrue(view.brief.placeholderText().startswith("例："))

    def test_deleted_scene_can_be_brought_back(self):
        view = self.story_window()
        shots = (Shot("歩く"), Shot("自分で書いた指示", "台詞", 3), Shot("走る"))
        view.set_rows(shots, refresh=False)
        self.assertFalse(view.undo_button.isEnabled())
        view.table.setCurrentCell(1, 1)
        view.delete()
        self.assertIn("場面 2 を削除しました", view.status.text())
        view.table.item(0, 1).setText("ゆっくり歩く")
        self.assertEqual(view.undo_button.text(), "元に戻す")
        view.undo_button.click()
        self.assertEqual(view.snapshot().shots, shots)
        # 削除のあとに直した内容も、やり直せば戻る
        self.assertEqual(view.undo_button.text(), "やり直す")
        view.undo_button.click()
        self.assertEqual([shot.action for shot in view.snapshot().shots], ["ゆっくり歩く", "走る"])

    def test_undo_after_saving_elsewhere_keeps_the_material(self):
        clip = self.folder/"元.mp4"
        clip.write_bytes(b"video")
        path = self.folder/"旅.story.json"
        Story("旅", (Shot("歩く"), Shot("走る", source="元.mp4"))).save(path)
        view = self.open_story(path)
        view.table.setCurrentCell(1, 1)
        with patch.object(view, "refresh_boards"):
            view.delete()
            other = self.folder/"別"/"旅.story.json"
            other.parent.mkdir()
            with patch.object(view, "choose_path", return_value=other):
                self.assertTrue(view.save(copy=True))
            view.undo()
        self.assertEqual(view.path, other)
        self.assertEqual(view.location(1).resolve(), clip.resolve())

    def test_replaced_script_can_be_brought_back_with_its_movie(self):
        path = self.folder/"旅.story.json"
        Story("港を船が進む", (Shot("自分で書いた指示"),), cast="船長", mood="なし").save(path)
        view = self.open_story(path)
        view.set_output(self.folder/"作品-01.mp4")
        before = view.snapshot()
        def worker(config, check, progress):
            Path(config["output"]).write_text("船が進む | 朝です", encoding="utf8")
        with patch("moviemaker.story.worker", worker), patch.object(view, "refresh_boards"), \
                patch("moviemaker.story_view.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes) as ask:
            view.plan()
            self.wait(view)
            self.assertIn("元に戻す", ask.call_args.args[2])
            self.assertIn("動画は残ります", ask.call_args.args[2])
            self.assertIsNone(view.path)
            made = view.snapshot()
            view.undo()
            self.assertEqual((view.snapshot(), view.path), (before, path))
            self.assertEqual(view.output, self.folder/"作品-01.mp4")
            self.assertTrue(view.finished_is_current())
            # 作り直した案に進めたときは、前の脚本に黙って上書きしない
            view.undo()
            self.assertEqual((view.snapshot(), view.path, view.output), (made, None, None))

    def replan(self, view, brief):
        """依頼文を書いて、脚本を作り直す。"""
        def worker(config, check, progress):
            Path(config["output"]).write_text("船が進む | 朝です", encoding="utf8")
        view.brief.setPlainText(brief)
        with patch("moviemaker.story.worker", worker), patch.object(view, "refresh_boards"), \
                patch("moviemaker.story_view.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            view.plan()
            self.wait(view)

    def test_script_replaced_after_deleting_every_scene_can_be_brought_back(self):
        """場面を全部消してから作り直しても、「元に戻す」で保存先と作成済みの映像と完成版が戻る。"""
        for elsewhere in (False, True):
            with self.subTest(elsewhere=elsewhere):
                clip = self.folder/"元.mp4"
                clip.write_bytes(b"video")
                path = self.folder/"旅.story.json"
                Story("港を船が進む", (Shot("自分で書いた指示", source="元.mp4"),), cast="船長", mood="なし").save(path)
                view = self.open_story(path)
                view.set_output(self.folder/"作品-01.mp4")
                before = view.snapshot()
                view.delete()
                if elsewhere:
                    path = self.folder/"別"/"旅.story.json"
                    path.parent.mkdir(exist_ok=True)
                    with patch.object(view, "choose_path", return_value=path):
                        self.assertTrue(view.save(copy=True))
                self.replan(view, "港を船が進む")
                self.assertIsNone(view.path)
                made = view.snapshot()
                with patch.object(view, "refresh_boards"):
                    view.undo()
                    self.assertEqual(view.path, path)
                    self.assertEqual(view.location(0).resolve(), clip.resolve())
                    self.assertEqual((view.snapshot().cast, view.snapshot().mood), (before.cast, before.mood))
                    self.assertEqual(view.output, self.folder/"作品-01.mp4")
                    self.assertTrue(view.finished_is_current())
                    view.undo()
                    self.assertEqual((view.snapshot(), view.path, view.output), (made, None, None))

    def test_edited_copy_is_reopened_without_the_old_movie(self):
        """「作品-01.story.json」を開き、変えずに保存しても完成版は残り、画風を変えて保存すると残らない。"""
        copy = self.folder/"作品-01.story.json"
        Story("猫", (Shot("猫が歩く"),), mood="なし", voice=False).save(copy)
        for name in ("作品-01.mp4", "作品-01.movie.json"):
            (self.folder/name).write_bytes(b"x")
        for style, enabled in ((None, True), ("水彩画", False)):
            with self.subTest(style=style):
                view = self.open_story(copy)
                self.assertTrue(view.play.isEnabled())
                if style:
                    view.style.setText(style)
                self.assertTrue(view.save())
                view = self.open_story(copy)
                self.assertEqual((view.play.isEnabled(), view.edit.isEnabled()), (enabled, enabled))

    def test_first_script_has_nothing_to_bring_back(self):
        view = self.story_window()
        self.replan(view, "港を船が進む")
        self.assertFalse(view.undo_button.isEnabled())

    def test_brief_comes_back_with_the_script_made_from_it(self):
        """依頼文を変えて作り直したあとに戻すと、依頼文と長さも戻り、完成版が「変える前の動画」にならない。"""
        path = self.folder/"旅.story.json"
        Story("港を船が進む8秒", (Shot("自分で書いた指示"),), mood="なし").save(path)
        for delete in (False, True):
            with self.subTest(delete=delete):
                view = self.open_story(path)
                view.duration.setValue(9)
                with patch.object(view, "refresh_boards"):
                    self.assertTrue(view.save())
                    view.set_output(self.folder/"作品-01.mp4")
                    before = view.snapshot()
                    if delete:
                        view.delete()
                    self.replan(view, "犬が海辺を走る12秒。音楽なし")
                    made = view.snapshot()
                    view.undo()
                    self.assertEqual((view.snapshot(), view.duration.value()), (before, 9))
                    self.assertTrue(view.finished_is_current())
                    self.assertEqual(self.green(view), ["完成版を再生"])
                    self.assertIn("依頼文", view.status.text())
                    # 新しい依頼文も失わない
                    view.undo()
                    self.assertEqual((view.snapshot(), view.duration.value()), (made, 12))

    def test_brief_written_for_handmade_scenes_is_kept(self):
        """脚本を作る前に手で並べた場面へ戻すとき、書いた依頼文を消さない。"""
        view = self.story_window()
        view.set_rows([Shot("歩く")], refresh=False)
        self.replan(view, "港を船が進む")
        with patch.object(view, "refresh_boards"):
            view.undo()
        self.assertEqual(view.snapshot().shots, (Shot("歩く"),))
        self.assertEqual(view.brief.toPlainText(), "港を船が進む")

    def test_empty_table_help_fits_and_promises_only_what_the_example_has(self):
        view = self.story_window()
        view.show()
        self.assertIn("「見本を開く」で場面の例を見られます", view.empty.text())
        self.assertNotIn("完成例", view.empty.text())
        for size in ((1280, 800), (400, 300)):  # あとの方は、開ける最小の大きさまで広がる
            with self.subTest(size=size):
                view.resize(*size)
                limit = time.monotonic() + .3
                while time.monotonic() < limit:
                    self.app.processEvents()
                    time.sleep(.01)
                self.assertGreaterEqual(view.empty.height(), view.empty.heightForWidth(view.empty.width()))

    def test_opening_another_script_forgets_the_previous_scenes(self):
        view = self.story_window()
        view.set_rows([Shot("歩く")], refresh=False)
        view.delete()
        view.saved = view.snapshot()
        path = self.folder/"旅.story.json"
        Story("旅", (Shot("走る"),)).save(path)
        with patch.object(view, "refresh_boards"):
            view.open_file(str(path))
        self.assertFalse(view.undo_button.isEnabled())

    def test_editing_help_stays_and_a_selected_cell_opens_with_one_click(self):
        view = self.story_window()
        help_text = view.hint.text()
        def worker(config, check, progress):
            Path(config["output"]).write_text("船が進む | 朝です", encoding="utf8")
        view.brief.setPlainText("港を船が進む")
        with patch("moviemaker.story.worker", worker), patch.object(view, "refresh_boards"):
            view.plan()
            self.wait(view)
        self.assertEqual(view.hint.text(), help_text)
        self.assertIn("依頼文", view.status.text())
        view.show()
        view.table.setCurrentCell(0, 1)
        QTest.mouseClick(view.table.viewport(), Qt.MouseButton.LeftButton, pos=view.table.visualItemRect(view.table.item(0, 1)).center())
        limit = time.monotonic() + 5
        while view.table.state() != QAbstractItemView.State.EditingState and time.monotonic() < limit:
            self.app.processEvents()
            time.sleep(.01)
        self.assertEqual(view.table.state(), QAbstractItemView.State.EditingState)

    def test_long_work_shows_which_scene_it_is_on(self):
        view = self.story_window()
        view.show()
        view.set_rows([Shot("歩く")] * 5, refresh=False)
        seen = []
        def look(text):
            view.progress_message(text)
            seen.append((view.status.text(), view.bar.value()))
        view.run(lambda job: None, lambda _: None, scenes=5)
        self.assertTrue(view.bar.isVisible())
        for text in ("音楽・効果音・ナレーションを準備しています", "場面 2 / 5", "作画しています 5 / 20", "映像と音声を同期中  1 / 5"):
            look(text)
        self.assertEqual(seen, [("音楽・効果音・ナレーションを準備しています", 0), ("場面 2 / 5", 1),
                                ("場面 2 / 5  作画しています 5 / 20", 1), ("映像と音声を同期中  1 / 5", 5)])
        # 仕上げの処理が残っている間は、満杯に見せない
        self.assertGreater(view.bar.maximum(), 5)
        self.wait(view)
        self.assertFalse(view.bar.isVisible())

    def test_closing_during_work_tells_how(self):
        view = self.story_window()
        view.show()
        going = [True]
        view.run(lambda job: [time.sleep(.01) for _ in iter(lambda: going[0], False)], lambda _: view.status.setText("終わり"))
        with patch("moviemaker.story_view.QMessageBox.question") as ask:
            view.close()
            ask.assert_not_called()
        self.assertTrue(view.isVisible())
        self.assertIn("「中止」", view.status.text())
        view.progress_message("作画しています 5 / 20")
        self.assertIn("作画しています 5 / 20", view.status.text())
        self.assertIn("「中止」", view.status.text())
        view.cancel()
        self.assertIn("中止しています", view.status.text())
        view.progress_message("作画しています 6 / 20")
        self.assertIn("中止しています", view.status.text())
        going[0] = False
        self.wait(view)
        self.assertEqual(view.status.text(), "終わり")

    def test_refused_revision_says_nothing_changed(self):
        self.revise("犬が朝日の海で遊ぶ | 楽しいね")
        self.assertEqual(self.revised.status.text(), "修正案を使わず、元のままにしました。")

    def made_story(self, shots, **options):
        """shots の全部に、作成済みの映像がある短編を開く。"""
        story = Story("旅", shots, **options)
        for shot in shots:
            if not shot.source:
                made = visual_path(story, shot, self.folder)
                made.parent.mkdir(exist_ok=True)
                made.write_bytes(b"video")
        story.save(self.folder/"旅.story.json")
        return self.open_story(self.folder/"旅.story.json")

    def produce(self, asked, error=None):
        """場面の映像を作る処理の代役。頼まれた脚本を asked に残し、選んだ場面の映像を置く。"""
        def work(story, folder, check, progress, selected=None, ready=None):
            asked.append(story)
            progress(f"場面 {selected+1} / {len(story.shots)}")
            if error:
                raise error
            made = visual_path(story, story.shots[selected], folder)
            made.write_bytes(b"new")
            return made
        return patch("moviemaker.story_view.produce", work)

    def test_a_finished_scene_can_be_made_again(self):
        view = self.made_story((Shot("歩く"), Shot("走る")))
        buttons = self.buttons(view)
        self.assertNotIn("この場面を生成", buttons)  # 作成済みなので、押すと作り直しになる
        view.table.setCurrentCell(1, 1)
        before = view.location(1)
        asked = []
        with self.produce(asked), patch.object(view, "refresh_boards"):
            buttons["この場面を作り直す"].click()
            self.wait(view)
            self.assertNotEqual(visual_path(asked[0], asked[0].shots[1], self.folder), before)
            after = view.location(1)
            self.assertNotEqual(after, before)
            self.assertTrue(before.is_file())
            self.assertEqual([shot.take for shot in view.snapshot().shots], [0, 1])
            for word in ("場面 2 を作り直しました", "「元に戻す」"):
                self.assertIn(word, view.status.text())
            self.assertEqual(view.saved, view.snapshot())  # 作り直した映像を、保存し忘れて失わせない
            view.undo_button.click()
            self.assertEqual(view.location(1), before)
            # 前の映像に戻してから作り直しても、2 回目に作った物を出し直さない
            buttons["この場面を作り直す"].click()
            self.wait(view)
        self.assertNotIn(view.location(1), (before, after))
        view.table.item(1, 1).setText("ゆっくり走る")
        self.assertIn("この場面を生成", self.buttons(view))

    def test_every_earlier_picture_can_be_reached(self):
        """何度も作り直したあとでも、最初の映像まで順に戻れる。戻してから作り直しても、どれも失わない。"""
        view = self.made_story((Shot("歩く"), Shot("走る")))
        seen = [view.location(0)]
        def step(text):
            self.assertEqual(view.undo_button.text(), text)
            view.undo_button.click()
            return view.location(0)
        def remake():
            view.table.setCurrentCell(0, 1)
            view.start_render(True)
            self.wait(view)
            seen.append(view.location(0))
        with self.produce([]), patch.object(view, "refresh_boards"):
            remake()
            remake()
            first, second, third = seen
            self.assertEqual(len(set(seen)), 3)
            self.assertEqual(step("元に戻す"), second)
            self.assertIn("もう一度", view.status.text())
            self.assertEqual(step("元に戻す"), first)
            self.assertIn("「やり直す」", view.status.text())
            self.assertEqual([step("やり直す"), step("やり直す")], [second, third])
            self.assertEqual([step("元に戻す"), step("元に戻す")], [second, first])
            remake()  # 最初の映像に戻してから、作り直す
            self.assertEqual([step("元に戻す"), step("元に戻す"), step("元に戻す")], [first, third, second])
            self.assertEqual(view.undo_button.text(), "やり直す")

    def test_going_back_to_a_picture_leaves_the_other_edits(self):
        view = self.made_story((Shot("歩く"), Shot("走る"), Shot("止まる")))
        first = view.location(0)
        with self.produce([]), patch.object(view, "refresh_boards"):
            view.start_render(True)
            self.wait(view)
            second = view.location(0)
            view.table.item(0, 2).setText("おはよう")
            view.table.item(1, 2).setText("待って")
            view.table.item(2, 1).setText("座る")
            view.table.setCurrentCell(0, 1)
            view.move_row(1)  # 順番を変えても、作り直した場面を戻す
            view.undo_button.click()
            self.assertEqual(view.snapshot().shots, (Shot("走る", "待って"), Shot("歩く", "おはよう"), Shot("座る")))
            self.assertEqual((view.location(1), view.table.currentRow()), (first, 1))
            self.assertIn("場面 2 を前の映像に戻しました", view.status.text())
            view.undo_button.click()
            self.assertEqual(view.location(1), second)
            self.assertEqual(view.snapshot().shots, (Shot("走る", "待って"), Shot("歩く", "おはよう", take=1), Shot("座る")))
            # 別の場面も作り直したら、作り直した順にさかのぼる
            view.table.setCurrentCell(0, 1)
            view.start_render(True)
            self.wait(view)
            view.table.item(1, 1).setText("ゆっくり歩く")  # 戻す場面ではないので、そのまま残す
            view.undo_button.click()
            self.assertEqual([shot.take for shot in view.snapshot().shots], [0, 1, 0])
            self.assertEqual(view.snapshot().shots[1].action, "ゆっくり歩く")
            view.undo_button.click()  # 直しただけの指示から、まず直前の映像へ戻る
            self.assertEqual(view.location(1), second)
            self.assertIn("映像の指示", view.status.text())  # 映像と一緒に、その映像の指示も戻したことを伝える
            for picture in (first, second):
                view.undo_button.click()
                self.assertEqual(view.location(1), picture)
            view.undo_button.click()
            self.assertEqual(view.snapshot().shots[1], Shot("ゆっくり歩く", "おはよう", take=1))

    def make(self, view, row):
        """row の場面だけを生成するか作り直し、できた映像の場所を返す。"""
        view.table.setCurrentCell(row, 1)
        view.make_scene.click()
        self.wait(view)
        return view.location(row)

    def press(self, view, text):
        self.assertEqual(view.undo_button.text(), text)
        view.undo_button.click()

    def test_a_deleted_scene_comes_back_after_the_remade_pictures(self):
        view = self.made_story((Shot("歩く"), Shot("走る"), Shot("止まる", "またね")))
        before, first = view.snapshot().shots, view.location(0)
        with self.produce([]), patch.object(view, "refresh_boards"):
            view.table.setCurrentCell(2, 1)
            view.delete()
            second = self.make(view, 0)
            view.table.item(1, 2).setText("待って")
            self.press(view, "元に戻す")
            self.assertEqual((view.location(0), len(view.sources)), (first, 2))
            self.assertIn("もう一度押すと、場面の削除を元に戻します", view.status.text())
            self.press(view, "元に戻す")
            self.assertEqual(view.snapshot().shots, (before[0], replace(before[1], words="待って"), before[2]))
            self.press(view, "やり直す")
            self.press(view, "やり直す")
            self.assertEqual((view.location(0), len(view.sources)), (second, 2))

    def revise_scene(self, view, row, action, words):
        view.table.setCurrentCell(row, 1)
        with patch.object(view, "setup_offered", return_value=False), \
                patch("moviemaker.story_view.QInputDialog.getText", return_value=("直す", True)), \
                patch("moviemaker.story_view.write_plan", return_value=(Shot(action, words),)), \
                patch("moviemaker.story_view.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            view.revise()
            self.wait(view)

    def test_the_words_before_a_revision_come_back_after_the_remade_pictures(self):
        view = self.made_story((Shot("歩く", "おはよう"), Shot("走る")))
        before = view.snapshot().shots
        with self.produce([]), patch.object(view, "refresh_boards"):
            self.revise_scene(view, 0, "ゆっくり歩く", "やあ")
            revised = self.make(view, 0)
            self.make(view, 0)
            self.press(view, "元に戻す")
            self.assertEqual(view.location(0), revised)
            self.assertIn("AI の修正を元に戻します", view.status.text())
            self.press(view, "元に戻す")
            self.assertEqual(view.snapshot().shots, before)
            self.assertEqual(view.undo_button.text(), "やり直す")

    def test_a_picture_made_from_edited_words_joins_the_earlier_ones(self):
        for back in (False, True):
            with self.subTest(back=back):
                view = self.made_story((Shot("歩く"), Shot("走る")), seed=7 + back)
                first = view.location(0)
                with self.produce([]), patch.object(view, "refresh_boards"):
                    second = self.make(view, 0)
                    if back:
                        self.press(view, "元に戻す")
                    view.table.item(0, 1).setText("ゆっくり歩く")
                    third = self.make(view, 0)
                    self.assertIn("「元に戻す」", view.status.text())
                    seen = [third]
                    for _ in range(2):
                        self.press(view, "元に戻す")
                        seen.append(view.location(0))
                    self.assertEqual(seen, [third, first, second] if back else [third, second, first])
                    self.assertEqual(view.undo_button.text(), "やり直す")

    def test_words_edited_before_the_first_remake_can_go_back(self):
        """作り直しを 1 度もしていない場面でも、指示を直して作ったあとに、前の映像へ戻れる。"""
        view = self.made_story((Shot("歩く"),))
        first = view.location(0)
        with self.produce([]), patch.object(view, "refresh_boards"):
            view.table.item(0, 1).setText("ゆっくり歩く")
            self.assertFalse(view.undo_button.isEnabled())  # 直しただけの間は、戻す映像が無い
            self.assertNotEqual(self.make(view, 0), first)
            self.press(view, "元に戻す")
            self.assertEqual((view.location(0), view.table.item(0, 1).text()), (first, "歩く"))

    def test_remaking_after_going_back_leaves_the_other_scenes(self):
        view = self.made_story((Shot("歩く"), Shot("走る")))
        first = [view.location(i) for i in (0, 1)]
        with self.produce([]), patch.object(view, "refresh_boards"):
            made = [self.make(view, i) for i in (0, 1)]
            self.press(view, "元に戻す")
            self.press(view, "元に戻す")
            last = self.make(view, 0)
            for picture in (first[0], made[0]):
                self.press(view, "元に戻す")
                self.assertEqual([view.location(i) for i in (0, 1)], [picture, first[1]])
            for pictures in ([first[0], first[1]], [last, first[1]], [last, made[1]]):  # 場面 2 の映像も失わない
                self.press(view, "やり直す")
                self.assertEqual([view.location(i) for i in (0, 1)], pictures)

    def test_a_dropped_revision_does_not_come_back_after_another(self):
        """案を取り消し、別の案も取り消したら、最初の映像で止まり、次は後の案に進む。"""
        view = self.made_story((Shot("歩く", "おはよう"),))
        first = view.location(0)
        with self.produce([]), patch.object(view, "refresh_boards"):
            for words in ("走る", "跳ぶ"):
                self.revise_scene(view, 0, words, "やあ")
                self.press(view, "元に戻す")
                self.assertEqual(view.location(0), first)
                self.assertEqual(view.undo_button.text(), "やり直す")
            self.press(view, "やり直す")
            self.assertEqual(view.table.item(0, 1).text(), "跳ぶ")

    def test_unfinished_changes_go_back_to_the_last_picture_first(self):
        """差し替えた動画と、直しただけの指示から戻るときは、直前の映像を飛ばさない。"""
        def replace_picture(view):
            view.sources[0] = (str(view.location(0)), view.sources[0][1])
        def type_words(view):
            view.table.item(0, 1).setText("ゆっくり歩く")
        for change in (replace_picture, type_words):
            with self.subTest(change.__name__):
                view = self.made_story((Shot("歩く"),))
                first = view.location(0)
                with self.produce([]), patch.object(view, "refresh_boards"):
                    second = self.make(view, 0)
                    change(view)
                    for picture in (second, first):
                        self.press(view, "元に戻す")
                        self.assertEqual(view.location(0), picture)
                        self.assertFalse(view.sources[0][0])
                    self.assertEqual(view.undo_button.text(), "やり直す")

    def test_the_note_promises_only_a_picture_that_exists(self):
        """画風を変えると前の映像は今の設定では使えないので、戻せるとは書かない。"""
        view = self.made_story((Shot("歩く"),))
        with self.produce([]), patch.object(view, "refresh_boards"):
            self.make(view, 0)
            view.style.setText("水彩")
            self.make(view, 0)
            self.assertIn("場面 1 を作りました", view.status.text())
            self.assertNotIn("元に戻す", view.status.text())

    def test_typing_the_same_words_again_does_not_leave_an_empty_step(self):
        view = self.made_story((Shot("a"),))
        with self.produce([]), patch.object(view, "refresh_boards"):
            self.make(view, 0)
            view.table.item(0, 1).setText("a2")
            self.make(view, 0)
            self.make(view, 0)
            self.press(view, "元に戻す")
            self.press(view, "元に戻す")
            view.table.item(0, 1).setText("a2")
            for _ in range(8):
                before = view.snapshot()
                view.undo_button.click()
                self.assertNotEqual(view.snapshot(), before)
                self.assertIn("場面 1 を", view.status.text())

    def check_random_edits(self, seed):
        """でたらめな順の操作のあとで、「元に戻す」と「やり直す」の約束を確かめる。台詞の先頭の字で場面を見分ける。"""
        pick = random.Random(seed)
        shots = tuple(Shot(f"動き{name}", name) for name in "ABCD")
        view = self.made_story(shots, seed=1000 + seed*50)
        first = {name: view.location(i) for i, name in enumerate("ABCD")}
        made = {name: set() for name in "ABCD"}
        def scenes():
            return {shot.words[0]: (shot, view.location(i)) for i, shot in enumerate(view.snapshot().shots)}
        def step():
            before, text = scenes(), view.undo_button.text()
            view.undo_button.click()
            after = scenes()
            changed = [name for name in before.keys() | after.keys() if before.get(name) != after.get(name)]
            self.assertEqual(len(changed), 1, (text, view.status.text(), changed))
            self.assertRegex(view.status.text(), r"^(場面 \d+ を|場面の一覧を)")
            if view.status.text().startswith("場面 "):  # 映像だけを替え、台詞は残す
                self.assertEqual(before[changed[0]][0].words, after[changed[0]][0].words)
        with self.produce([]), patch.object(view, "refresh_boards"):
            for number in range(pick.randint(4, 22)):
                rows = len(view.sources)
                i = pick.randrange(rows)
                view.table.setCurrentCell(i, 1)
                name = view.table.item(i, 2).text()[0]
                kind = pick.choice(("make", "make", "make", "edit", "edit", "words", "undo", "undo", "undo", "move", "delete", "revise"))
                if kind == "make":
                    made[name] |= {first[name], self.make(view, i)}  # 最初の映像も、別の映像を作ったあとは戻れる
                elif kind == "edit":
                    view.table.item(i, 1).setText(f"動き{name}{pick.randrange(3)}")
                elif kind == "words":
                    view.table.item(i, 2).setText(f"{name}{number}")
                elif kind == "move":
                    view.move_row(pick.choice((-1, 1)))
                elif kind == "revise":
                    self.revise_scene(view, i, f"動き{name}{pick.randrange(3)}", f"{name}修正{number}")
                elif kind == "delete" and rows > 2:
                    view.delete()
                elif kind == "undo" and view.undo_button.isEnabled():
                    step()
            seen = {name: set() for name in made}
            def look():
                for name, (_, picture) in scenes().items():
                    seen[name].add(picture)
            look()
            for text in ("やり直す", "元に戻す", "やり直す", "元に戻す"):  # 両方の端まで押し続ける
                for _ in range(200):
                    if not view.undo_button.isEnabled() or view.undo_button.text() != text:
                        break
                    step()
                    look()
                else:
                    self.fail("端に着きません。")
                if text == "元に戻す":
                    self.assertEqual(scenes().keys(), made.keys())  # 削除した場面が、どれも戻る
            for name in made:
                self.assertLessEqual(made[name], seen[name])  # 作った映像を、どれもたどれる

    def test_random_edits_keep_every_picture_within_reach(self):
        for seed in range(20):
            with self.subTest(seed=seed):
                self.check_random_edits(seed)

    def test_pictures_made_before_a_long_export_stopped_are_remembered(self):
        view = self.made_story((Shot("歩く"), Shot("走る")))
        first = view.location(0)
        for i, text in enumerate(("立つ", "座る")):
            view.table.item(i, 1).setText(text)
        def stop(story, folder, check, progress, selected=None, ready=None):
            visual_path(story, story.shots[0], folder).write_bytes(b"new")
            raise InterruptedError("作成を中止しました。")
        with patch("moviemaker.story_view.produce", stop), patch.object(view, "refresh_boards"):
            view.start_render()
            self.wait(view)
            self.assertNotEqual(view.location(0), first)
            self.press(view, "元に戻す")
        self.assertEqual(view.location(0), first)
        self.assertEqual(view.table.item(1, 1).text(), "座る")

    def test_an_unreadable_material_is_named_with_a_space(self):
        path = self.folder/"旅.story.json"
        (self.folder/"none.mp4").write_bytes(b"x")
        Story("旅", (Shot("歩く"), Shot("走る", source="none.mp4"))).save(path)
        view = self.open_story(path)
        view.start_render()
        self.wait(view)
        self.assertIn("場面 2 の none.mp4", view.status.text())

    def test_going_back_says_when_the_picture_is_gone(self):
        view = self.made_story((Shot("歩く"),))
        with self.produce([]), patch.object(view, "refresh_boards"):
            view.start_render(True)
            self.wait(view)
            view.style.setText("水彩画")
            view.undo_button.click()
        self.assertNotIn("前の映像に戻しました", view.status.text())
        self.assertIn("「この場面を生成」", view.status.text())

    def blended_story(self, shots, blended, made=(), **options):
        """blended の番号の場面に、重ね合わせで作った映像がある短編を開く。"""
        story = Story("旅", shots, **options)
        for i in (*blended, *made):
            path = visual_path(story, shots[i], self.folder)
            path.parent.mkdir(exist_ok=True)
            (blended_path(path) if i in blended else path).write_bytes(b"blend")
        story.save(self.folder/"旅.story.json")
        return self.open_story(self.folder/"旅.story.json")

    def drawing(self, drawn):
        """作画の代役。作画したシードを drawn に残す。"""
        def generate(req, destination, check, stage, *args, **options):
            drawn.append(req.seed)
            Path(destination).write_bytes(b"new")
        for name, stand_in in (("generate", generate), ("require_decodable_video", lambda *_: None)):
            self.enterContext(patch(f"moviemaker.story.{name}", stand_in))
        self.enterContext(patch.object(ProductionJob, "board"))

    def test_a_blended_scene_is_made_smooth_with_the_same_picture(self):
        shot = Shot("歩く")
        view = self.blended_story((shot,), (0,), seed=15)
        drawn = []
        seed, before = view.seed.value(), view.location(0)
        tip = self.buttons(view)["この場面を作り直す"].toolTip()
        self.assertIn("なめらか", tip)
        self.assertNotIn("補間モデル", tip)
        self.drawing(drawn)
        view.start_render(True)
        self.wait(view)
        self.assertNotEqual(view.location(0), before)
        self.assertTrue(view.location(0).is_file())
        # シードを変えずに、今の作り方で作り直す
        self.assertEqual((drawn, view.snapshot().shots), ([seed], (shot,)))
        self.assertIn("同じシードのまま", view.status.text())
        self.assertNotIn("元に戻す", view.status.text())
        self.assertFalse(view.undo_button.isEnabled())
        view.start_render(True)  # 作り直した場面は、別の映像にする
        self.wait(view)
        self.assertEqual(drawn, [seed, seed + 1])

    def test_blended_scenes_are_counted_for_the_rest_because_they_are_made_again(self):
        view = self.blended_story((Shot("歩く", seconds=2), Shot("走る", seconds=3), Shot("止まる", seconds=4), Shot("座る")),
                                  (1, 2), (3,))
        with patch.object(view, "run") as run:
            view.start_render()
        options = run.call_args.kwargs
        self.assertEqual(options["pending"], {1: 2, 2: 3, 3: 4})
        view.run(lambda job: None, lambda _: None, **options)
        view.progress_message(BLEND_REMAKE)
        self.assertEqual(view.pending, {1: 2, 2: 3, 3: 4})
        self.wait(view)

    def test_a_scene_that_cannot_be_made_is_selected_before_the_start(self):
        view = self.story_window()
        view.set_rows((Shot("歩く"), Shot("走る"), Shot("止まる", seconds=8)), refresh=False)
        view.engine.setCurrentText(ENGINES["wan"])
        view.table.setCurrentCell(0, 1)
        with patch.object(view, "run") as run, patch.object(view, "choose_path") as where:
            view.start_render()
        run.assert_not_called()
        where.assert_not_called()
        self.assertEqual(view.table.currentRow(), 2)
        self.assertTrue(view.status.text().startswith("場面 3 が長すぎます。"))

    def test_a_missing_material_names_and_selects_its_scene(self):
        path = self.folder/"旅.story.json"
        Story("旅", (Shot("歩く"), Shot("走る", source="無い.mp4"))).save(path)
        view = self.open_story(path)
        view.start_render()
        self.wait(view)
        self.assertIn("場面 2 の差し替え素材が見つかりません。無い.mp4", view.status.text())
        self.assertEqual(view.table.currentRow(), 1)

    def test_the_picture_stays_when_making_again_fails(self):
        view = self.made_story((Shot("歩く"),))
        before = view.location(0)
        for error in (RuntimeError("GPU のメモリーが足りません。"), InterruptedError("作成を中止しました。")):
            with self.subTest(error=error), self.produce([], error):
                view.start_render(True)
                self.wait(view)
                self.assertEqual(view.location(0), before)
                self.assertFalse(view.undo_button.isEnabled())
                for word in ("前の映像", "「この場面を作り直す」"):
                    self.assertIn(word, view.status.text())

    def test_making_again_asks_for_the_model_and_the_length(self):
        view = self.made_story((Shot("歩く", seconds=8),), engine="wan")
        with patch.object(view, "setup_offered", return_value=True) as setup, patch.object(view, "run") as run:
            view.start_render(True)
            self.assertIn("長すぎます", view.status.text())
            setup.assert_not_called()
            view.table.cellWidget(0, 3).setValue(5)
            view.location(0).write_bytes(b"video")
            view.start_render(True)
            self.assertEqual(setup.call_args.args[1], "wan")
            run.assert_not_called()

    def test_a_replaced_scene_does_not_offer_to_be_generated(self):
        view = self.made_story((Shot("歩く"), Shot("走る", source="自分の動画.mp4")))
        make = self.buttons(view)["この場面を作り直す"]
        self.assertTrue(make.isEnabled())
        view.table.setCurrentCell(1, 1)
        self.assertFalse(make.isEnabled())
        self.assertIn("映像の指示", make.toolTip())
        with patch.object(view, "refresh_boards"):
            view.table.item(1, 1).setText("ゆっくり走る")
        self.assertTrue(make.isEnabled())

    def test_the_scene_that_stopped_is_selected(self):
        view = self.story_window()
        view.set_rows([Shot("歩く")] * 4, refresh=False)
        def stop(progress, error):
            def work(job):
                if progress:
                    job.message.emit(progress)
                raise error
            view.table.setCurrentCell(0, 1)
            self.finish_job(view, work, scenes=4)
            return view.table.currentRow()
        self.assertEqual(stop("場面 3 / 4", RuntimeError("足りません")), 2)
        self.assertEqual(stop("", RuntimeError("場面 2、4 の読み上げが長すぎます。")), 1)
        self.assertEqual(stop("", RuntimeError("保存できません。")), 0)
        self.assertEqual(stop("", RuntimeError("場面 9 の読み上げが長すぎます。")), 0)
        self.assertEqual(stop("場面 3 / 4", InterruptedError("中止")), 0)  # 自分で止めた人の、選んだ場面は変えない

    def test_the_rest_of_a_long_export_is_told(self):
        view = self.story_window()
        view.set_rows([Shot("歩く")] * 5, refresh=False)
        clock = [1000.]
        def told(text, at):
            clock[0] = at
            view.progress_message(text)
            return view.status.text()
        def lines(pending, steps):
            going = [True]
            view.run(lambda job: [time.sleep(.01) for _ in iter(lambda: going[0], False)], lambda _: None,
                     scenes=5, pending=pending)
            try:
                return [told(text, at) for text, at in steps]
            finally:
                going[0] = False
                self.wait(view)
        with patch("moviemaker.story_view.monotonic", lambda: clock[0]):
            # 場面 1 は作成済み。使い回す短い時間を、1 場面にかかる時間に混ぜない
            seen = lines({2: 5, 3: 5, 4: 10}, (("場面 1 / 5", 1000), ("場面 2 / 5", 1001), ("場面 3 / 5", 1301),
                                               ("作画しています 5 / 20", 1421), ("場面 4 / 5", 1601), ("場面 5 / 5", 2201),
                                               ("映像と音声を同期中  1 / 5", 2202)))
            self.assertIn("1 場面できると", seen[0])
            self.assertIn("1 場面できると", seen[1])
            for text, rest in zip(seen[2:5], ("15 分", "13 分", "10 分")):
                self.assertTrue(text.endswith("映像がそろうまでの目安　" + rest), text)
            self.assertEqual(seen[5:], ["場面 5 / 5", "映像と音声を同期中  1 / 5"])
            # 作る場面が 1 つだけなら、出せない目安を約束しない。すぐ終わる作成には、目安を出さない
            self.assertEqual(lines({2: 5}, (("場面 2 / 5", 1000),)), ["場面 2 / 5"])
            self.assertEqual(lines({1: 5, 2: 5, 3: 5}, (("場面 1 / 5", 1000), ("場面 2 / 5", 1003)))[1], "場面 2 / 5")

    def test_only_scenes_without_a_picture_are_counted_for_the_rest(self):
        view = self.made_story((Shot("歩く"), Shot("走る", seconds=3), Shot("止まる")))
        view.table.item(1, 1).setText("ゆっくり走る")
        with patch.object(view, "run") as run:
            view.start_render()
        self.assertEqual(run.call_args.kwargs["pending"], {2: 3})

    def test_the_last_story_can_be_continued_in_one_click(self):
        path = self.folder/"旅 & 港.story.json"
        self.assertNotIn("続き", self.story_window().status.text())
        story = Story("旅", (Shot("歩く"), Shot("走る")))
        view = self.story_window()
        with patch.object(view, "choose_path", return_value=path):
            view.set_rows(story.shots, refresh=False)
            self.assertTrue(view.save())
        made = visual_path(view.snapshot(), view.snapshot().shots[0], self.folder)
        made.parent.mkdir(exist_ok=True)
        made.write_bytes(b"video")
        again = self.story_window()
        self.assertIn("「旅 & 港」", again.status.plain())
        link = again.status.text().split('href="')[1].split('"')[0]
        with patch("moviemaker.story_view.QDesktopServices.openUrl") as outside, patch.object(ProductionJob, "board"):
            again.status.linkActivated.emit(link)
            self.wait(again)
        outside.assert_not_called()
        self.assertEqual((again.path.resolve(), again.snapshot().shots), (path.resolve(), story.shots))
        for word in ("2 場面のうち 1 場面", "「全場面を書き出す」"):
            self.assertIn(word, again.status.text())
        path.unlink()  # 消した脚本は勧めない
        self.assertNotIn("続き", self.story_window().status.text())

    def test_the_example_is_not_the_last_story(self):
        view = self.story_window()
        with patch.object(view, "refresh_boards"):
            view.example()
        self.assertNotIn("続き", self.story_window().status.text())

    def test_one_scene_is_not_reported_as_the_finished_movie(self):
        path = self.folder/"旅.story.json"
        Story("旅", (Shot("歩く"), Shot("走る"))).save(path)
        view = self.open_story(path)
        view.table.setCurrentCell(1, 1)
        with patch("moviemaker.story_view.produce", return_value=self.folder/"素材"/"scene-0123.mp4"):
            view.start_render(True)
            self.wait(view)
        self.assertIn("場面 2 を作りました", view.status.text())
        self.assertNotIn("書き出しました", view.status.text())
        self.assertNotIn("scene-", view.status.text())
        self.assertFalse(view.play.isEnabled())
        with patch("moviemaker.story_view.produce", return_value=self.folder/"作品-01.mp4"):
            view.start_render()
            self.wait(view)
        done = view.status.text()
        self.assertIn("「完成版を再生」", done)
        # 内容を変えたら、動画に入っていないと伝える。元に戻したら、知らせも戻す
        style = view.style.text()
        view.style.setText("水彩画")
        self.assertIn("まだ動画に入っていません", view.status.text())
        view.style.setText(style)
        self.assertEqual(view.status.text(), done)
        for change in (lambda: view.mood.setCurrentText("なし"), lambda: view.voice.setChecked(False),
                       lambda: view.table.cellWidget(0, 4).setCurrentText("雨と足音")):
            view.status.setText(done)
            view.set_output(self.folder/"作品-01.mp4")
            change()
            self.assertIn("まだ動画に入っていません", view.status.text())

    def idle_sizes(self, width, height, choose=None):
        """「全身の待機モーション（Wan 2.2）」の窓を開き、寸法の選択肢・既定・生成に渡す寸法を返す。"""
        image = self.folder/f"{width}x{height}.png"
        QImage(width, height, QImage.Format.Format_RGB32).save(str(image))
        view = self.story_window()
        view.set_reference(str(image))
        seen = {}

        class Window(QDialog):
            def exec(window):
                box = window.findChild(QComboBox)
                seen["items"] = [box.itemText(i) for i in range(box.count())]
                seen["default"] = box.currentText()
                if choose:
                    box.setCurrentText(choose)
                return True
        def take(reference, prompt, seconds, seed, size, output, check, progress):
            seen["size"] = size
        job = SimpleNamespace(check=None, message=SimpleNamespace(emit=None))
        with patch("moviemaker.story_view.QDialog", Window), patch("moviemaker.story.wan_idle_take", take), \
                patch("moviemaker.story_view.QFileDialog.getSaveFileName", return_value=(str(self.folder/"待機.mp4"), "")), \
                patch.object(view, "run", lambda work, finish: work(job)):
            view.wan_idle()
        return seen

    def test_idle_motion_offers_the_chat_sizes(self):
        """チャットの Wan 2.2 と同じ 832×480 / 480×832 を選べる。既定の寸法は変えない。"""
        seen = self.idle_sizes(1920, 1080)
        self.assertEqual(seen["items"], ["512 × 768", "768 × 512", "640 × 640", "704 × 1280", "1280 × 704", "832 × 480", "480 × 832"])
        self.assertEqual((seen["default"], seen["size"]), ("1280 × 704", (1280, 704)))
        for (width, height), default in (((1080, 1920), "704 × 1280"), ((1000, 600), "1280 × 704"), ((600, 1000), "704 × 1280"),
                                         ((900, 600), "768 × 512"), ((640, 640), "640 × 640")):
            with self.subTest(width=width, height=height):
                self.assertEqual(self.idle_sizes(width, height)["default"], default)
        self.assertEqual(self.idle_sizes(1920, 1080, "832 × 480")["size"], (832, 480))
        self.assertEqual(self.idle_sizes(1080, 1920, "480 × 832")["size"], (480, 832))


if __name__ == "__main__":
    unittest.main()
