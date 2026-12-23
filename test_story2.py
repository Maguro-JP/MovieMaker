"""短編の、全場面に入る共通の語・長さの読み・長さの欄・知らせ・完成版の確かめ。"""
from dataclasses import replace
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker.story import ENGINES, Shot, Story, anchors, duration, finished_movie, shared_design, visual_path

try:
    from moviemaker.story_view import StoryView
    from moviemaker.desktop import Editor, create_application
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QComboBox, QDialog, QMessageBox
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
                               # 算用数字の分に漢数字の秒が続くときは、秒だけを長さとして読まない
                               ("1分三十秒", 60), ("2分三十秒", 120)):
            with self.subTest(brief):
                self.assertEqual(duration(brief), seconds)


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
                          replace(story, shots=(replace(story.shots[0], action="青い空 "), story.shots[1])), replace(story, seed=story.seed+1)):
                with self.subTest(other=other):
                    self.assertIsNone(finished_movie(path, other))


@unittest.skipIf(StoryView is None, "PySide6 がありません")
class ViewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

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
        return asked[0]

    def test_revision_tells_when_the_proposal_is_not_from_the_model(self):
        """AI の答えを使えずに、元の指示に修正内容をつないだ案は、そのことを確認の窓で伝える。"""
        joined = self.revise("画面：海の広がりが明るく見える。犬が海の上で遊ぶ。")
        self.assertEqual(joined, "犬が海で遊ぶ。遠景。もっと明るく\n\n犬が海で遊ぶ\n\n"
                                 "AI の案を使えなかったため、元の映像の指示に修正内容を足した案です。\n\nこの案を採用しますか？")
        # AI の案を使えたときは、添えない
        written = self.revise("犬が朝日の海で遊ぶ | 楽しいね")
        self.assertEqual(written, "犬が朝日の海で遊ぶ\n\n楽しいね\n\nこの案を採用しますか？")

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
