"""入口のチャットで、前の動画への短い頼み（ゆっくりにして、最初の2秒はいらない）を、新しい動画の作成に回さないこと。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import replace
from unittest.mock import patch
import unittest
from moviemaker.chat import studio_command
from moviemaker.chat_commands import edit_reading
from moviemaker.cutting import Movie
import test_engine_default
from test_edit_chat5 import START, StudioChatCase as _StudioChatCase


EDITS = ("ゆっくりにして","もっとゆっくりにして","もう少しゆっくりにしてください","もっとゆっくり","ゆっくりで","ゆっくりめに",
    "動画をゆっくりにして","この動画をゆっくり再生して","最初の2秒はいらない","最初の2秒いらないです","最後の1秒はいらない",
    "冒頭の2秒は不要","最初の1.5秒を飛ばして","最後の1秒を消して","最初の2秒を捨ててください","音でかいから下げて",
    "音がでかいので小さくして","音が大きいから下げて","音うるさいから、少し下げて","音が小さいから上げて","音を半分にして",
    "音量が小さいので上げてください","テロップ「夏の海」を入れて","テロップを「夏」にして","「夏の海」というテロップを入れてください",
    "音なしにして","音無しにしてください","動画を音なしにして","音なしで","音消して","音声を消してください","3秒に縮めて","1.5秒に縮めて",
    "顔が暗い","暗い","画面が暗いです","あかるくして","くらくして","もっとあかるくして","2番をあかるくして",
    "もうちょいゆっくり","もうちょいゆっくりにして","ゆっくりお願い","もっとゆっくりお願いします","動画の最初の2秒はいらない",
    "最初の2秒はいらないよ","頭の2秒はいらない","動画の最後の1秒を消してね","ゆっくりにして〜","ゆっくりにしてー","あかるくして～",)
# 編集の画面がまだ掛けられない言い方。編集に回すのは、掛けられるようになってからにする。
UNREAD = ("テロップを消して","短くして","早くして","保存して","make it brighter",)
SCENES = ("暗い森を歩く猫","ゆっくり歩く少女","雪が静かに降る","猫がゆっくり歩く","ゆっくり歩いて","ゆっくりと手を振る",
    "ゆっくりにじむ夕日","ゆっくり沈む夕日","風がゆっくり吹く草原","カメラがゆっくり近づく","雲をゆっくりにして流れる空","音なしの雪原",
    "音のない夜の街","音なし の 映画館","静かな湖","静かにして本を読む子供","静かにしてと口に指を当てる先生","音を止めて振り返るDJ",
    "音がでかいスピーカーの前で踊る人","音でかいライブ会場","声を消して話す少女","テロップの流れるニュース番組",
    "テロップを入れている編集者","テロップが流れる街頭ビジョン","字幕を入れる編集者","最初の2秒は海、あとは森","最初の2秒は猫が寝ている",
    "最後の1秒は花火","もういらないと言う子供","何もいらない部屋","傘はいらない晴れの日","3秒に縮めて走る選手","体を縮めて丸くなる猫",
    "首を縮めて歩く亀","3秒で縮む風船","距離を縮めて抱き合う二人","顔が暗い男","顔が暗い影に隠れた男","部屋が暗い","森が暗い",
    "夜の海が暗い","顔が暗い、窓辺の少女","暗い表情の少女","あかるく笑う子供","あかるくして待つ家族","あかるい朝の海",
    "部屋をあかるくして本を読む少女","あかるく元気に","ランプをつけて部屋をあかるくして","くらい森のふくろう","くらくして花火を見る家族",
    "はやく走る馬","早く走る電車","おそくまで働く人","早送りで咲く花","短くした髪の少女","短くして結んだ髪","3秒で割れるガラス",
    "3秒にわたって光る星","4秒の海","音を下げて勉強する学生","うるさいから耳をふさぐ猫","音が大きいから驚く犬","保存食を並べる棚",
    "再生ボタンを押す手","雨の音を聞く少女","顔がアップの猫","ろうそくの火をゆっくり消して","少女がゆっくりにっこりする",
    "車をゆっくりにして曲がる","扉をゆっくり開けて","木をゆっくり揺らして","テーブルを消して","最初の2人はいらない","顔が暗い、4秒",
    "空があかるくなる","夕日の海 3秒に","電車が音なしで走る","スローで落ちる水滴",
    "音のない雪の夜","音なしにして眠る街","もうちょいゆっくり歩く犬","ゆっくりお願いする少女","頭の2秒はいらない帽子",
    "音消して歩く忍者","画面が暗い映画館","テロップを入れて配信する人","3秒に縮めてから伸びるばね","壁が暗い","顔が暗い人",)


class ReadingTests(_StudioChatCase):
    def applied(self,text):
        """編集の画面に text を送り、動画が変わったかを返す。"""
        s = self.studio
        s.commit(Movie((replace(START,caption="朝"),replace(START,volume=60))),0)
        before = s.movie
        try:
            with patch.object(s,"export") as export:  # 書き出しの保存先を聞く窓を開かない
                studio_command(s,text)
            if export.called:
                return True
        except ValueError as error:
            self.assertRegex(str(error),"^変更できませんでした")
        return s.movie != before

    def test_short_requests_open_the_editor_and_are_applied_there(self):
        for text in EDITS+("2番をゆっくりにして",):
            with self.subTest(text):
                self.assertEqual(edit_reading(text),"exact")
                self.assertTrue(self.applied(text))

    def test_a_request_the_editor_cannot_apply_is_not_sent_there(self):
        for text in UNREAD:
            with self.subTest(text):
                self.assertTrue(self.applied(text) or not edit_reading(text))

    def sent(self,text,*clips,row=0):
        """clips を並べて row を選び、text を送る。返事と、変わったあとのクリップを返す。"""
        self.studio.commit(Movie(clips or (START,)),row)
        try:
            reply = studio_command(self.studio,text)
        except ValueError as error:
            reply = str(error)
        return reply,self.studio.movie.clips

    def test_the_sound_and_the_brightness_change_as_asked(self):
        for text in ("音なしにして","音消して"):
            self.assertEqual(self.sent(text)[1],(replace(START,volume=0),))
        for text in ("全部を音なしにして","全部音なしにして","全体を音なしにして"):
            self.assertEqual(self.sent(text,START,START)[1],(replace(START,volume=0),)*2,text)
        self.assertEqual(self.sent("2番を音なしにして",START,START)[1],(START,replace(START,volume=0)))
        self.assertEqual(self.sent("あかるくして")[1],(replace(START,brightness=25),))
        self.assertEqual(self.sent("くらくして")[1],(replace(START,brightness=15),))
        self.assertEqual(self.sent("2番をくらくして",START,START)[1],(START,replace(START,brightness=15)))

    def test_a_dark_picture_is_made_brighter_and_the_reply_says_so(self):
        for text in ("暗い","顔が暗い"):
            with self.subTest(text):
                reply,clips = self.sent(text)
                self.assertEqual(clips,(replace(START,brightness=25),))
                self.assertEqual(reply,"明るくしました。\n1番  明るさ 25%")
        # もう上げられないときは、明るくしたと言わない
        reply,clips = self.sent("暗い",replace(START,brightness=100))
        self.assertEqual(clips[0].brightness,100)
        self.assertNotIn("明るくしました",reply)

    def test_asking_whether_it_is_dark_changes_nothing(self):
        for text in ("暗い？","顔が暗い?"):
            self.assertEqual(edit_reading(text),"",text)
            self.assertEqual(self.sent(text)[1],(START,),text)

    def test_shrinking_beside_another_request_is_done_together(self):
        for text,changes in (("音を消して、3秒に縮めて",dict(volume=0)),("3秒に縮めて明るくして",dict(brightness=25))):
            reply,clips = self.sent(text)
            self.assertEqual(clips,(replace(START,end=3000,**changes),),text)
            self.assertNotIn("できなかった分",reply)

    def test_shrinking_cuts_the_end_of_the_chosen_clip(self):
        reply,clips = self.sent("3秒に縮めて")
        self.assertEqual(clips,(replace(START,end=3000),))
        self.assertEqual(reply,"1番  長さ 3.00秒")
        self.assertEqual(self.sent("長さを3秒に縮めて")[0],"1番  長さ 3.00秒")
        # 秒数は、画面に出る再生の長さで数える
        self.assertEqual(self.sent("2秒に縮めて",replace(START,start=1000,speed=2.0,end=9000,length=9000))[1][0].end,5000)
        self.assertEqual(self.sent("3秒に縮めて",START,START,row=1)[1],(START,replace(START,end=3000)))
        self.assertEqual(self.sent("2番を3秒に縮めて",START,START)[1],(START,replace(START,end=3000)))

    def test_shrinking_that_cannot_be_done_changes_nothing(self):
        for text,words in (("5秒に縮めて","5.00 秒"),("8秒に縮めて","5.00 秒"),("0秒に縮めて","0.05"),("3番を2秒に縮めて","3番")):
            with self.subTest(text):
                reply,clips = self.sent(text)
                self.assertEqual(clips,(START,))
                self.assertIn(words,reply)
                self.assertIn("何も変更していません",reply)
        self.assertEqual(self.sent("この動画を3秒に縮めてください")[1],(replace(START,end=3000),))
        self.assertEqual(edit_reading("この動画を3秒に縮めてください"),"exact")
        # 動画全体の長さを言う文を、選んでいるクリップだけに掛けない
        reply,clips = self.sent("動画を3秒に縮めて",START,START)
        self.assertEqual(clips,(replace(START,end=1500),)*2,reply)

    def test_shrinking_half_of_a_movie_does_not_leave_a_hole(self):
        self.sent("後半だけ明るくして")
        split = self.studio.movie
        self.assertEqual(len(split.clips),2)
        for row in (0,1):
            self.studio.timeline.setCurrentCell(0,row)
            with self.assertRaises(ValueError):
                studio_command(self.studio,"1秒に縮めて")
            self.assertEqual(self.studio.movie,split)

    def test_a_caption_without_words_asks_for_them(self):
        for text in ("テロップを入れて","テロップ入れて","動画にテロップを付けてください"):
            with self.subTest(text):
                self.assertEqual(edit_reading(text),"exact")
                reply,clips = self.sent(text)
                self.assertEqual(clips,(START,))
                self.assertIn("「」",reply)
                self.assertNotIn("AI",reply)
        # 案内の例は、そのまま送れる
        example = reply.split("例: ")[1].split("）")[0]
        self.assertEqual(self.sent(example)[1][0].caption,"夏の海")

    def test_asking_to_start_an_export_opens_the_editor(self):
        self.assertEqual(edit_reading("書き出しを開始"),"exact")
        self.studio.commit(Movie((START,)),0)
        for text in ("書き出しを開始","保存して","mp4にして","完成したので出力して"):
            with patch.object(self.studio,"export") as export:
                studio_command(self.studio,text)
            export.assert_called_once_with(False)

    def test_scenes_are_still_new_movies(self):
        for text in SCENES:
            with self.subTest(text):
                self.assertEqual(edit_reading(text),"")


class EntryTests(test_engine_default.ChatFirstMovieBase):
    """生成モデルを自分で選んだ人が、動画を 1 本作ったあとに送った文の行き先。"""
    def setUp(self):
        super().setUp()
        self.window = self.editor("gpu")  # needs_setup も、ここで差し替わる
        self.window.video_mode.activated.emit(self.window.video_mode.currentIndex())
        self.window.last_video = str(self.root/"前.mp4")

    def sent(self,text):
        """text を送り、（作成を始めた回数、編集の画面に渡した文）を返す。"""
        with patch.object(self.window,"start_instruction") as start, patch.object(self.window,"open_studio") as studio:
            self.send(self.window,text)
        return start.call_count,[call.kwargs["command"] for call in studio.call_args_list]

    def test_a_short_request_goes_to_the_editor_without_making_a_movie(self):
        for text in EDITS+("書き出しを開始","テロップを入れて"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),(0,[text]))

    def test_a_scene_and_a_marked_request_make_a_new_movie(self):
        for text in ("暗い森を歩く猫","ゆっくり歩く少女","雪が静かに降る","顔が暗い影に隠れた男","音のない雪の夜","生成: ゆっくりにして"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),(1,[]))

    def test_a_fix_the_editor_cannot_read_does_not_start_a_new_movie(self):
        """読めない直しを新しい動画として作り始めると、頼んでいない動画に何分も待たせる。編集画面が、できないことを返す。"""
        for text in ("文字がでかすぎる","2番と3番の間に別の動画を入れて","字幕のフォントを変えて","いらないところ省いて","この動画をインスタ用にして",
                     "ナレーションを入れて","手ブレを直して","画質上げて","後ろの2つを入れ替えて","もう少しメリハリつけて",
                     "つなぎ目が不自然","音がこもってる","ロゴを右下に入れて","YouTubeに上げたい",
                     "見やすくして","字幕を太くして","サムネイルを作って","2番と3番を並べて表示して","くっきりさせて","音量をそろえて",
                     "1番と2番の音量をそろえて","カクカクしてるのを直して","ザラザラしてるのをきれいにして","冒頭にタイトルを入れて"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),(0,[text]))

    def test_a_short_scene_in_the_asking_form_is_still_a_new_movie(self):
        for text in ("犬を走らせて","海辺を歩いて","笑顔で手を振って","水彩画で","曲に合わせて踊って","頭をなでて","声を出して笑って","駅で順番を待って",
                     "テレビの画面に映る猫","カクカクしたロボットが歩く","もっときれいに咲く花","見やすく並べた果物","文字を書いて","後ろを振り返って","セピア色でノスタルジックな街","20秒の動画を作ってください。女の子が起きます。"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),(1,[]))

    def test_requests_after_a_portrait_go_to_the_editor(self):
        """前の動画が立ち絵の待機でも、テロップの文や長さの頼みを、立ち絵の動きの頼みにしない。"""
        self.window.last_illustration = str(self.root/"立ち絵.png")
        (self.root/"前.motion.json").write_text("{}",encoding="utf-8")
        for text in ("テロップ「左を見て笑顔」を入れて","「風」というテロップを入れて","字幕「左を見て笑顔」を入れて","3秒に縮めて",
                     "顔が暗い","音なしにして"):
            with self.subTest(text), patch("moviemaker.story_view.StoryView") as story:
                self.assertEqual(self.sent(text),(0,[text]))
                story.assert_not_called()

    def test_a_movement_that_mentions_a_caption_stays_with_the_portrait(self):
        self.window.last_illustration = str(self.root/"立ち絵.png")
        (self.root/"前.motion.json").write_text("{}",encoding="utf-8")
        self.window.video_mode.setCurrentIndex(self.window.video_mode.findData("portrait"))
        for text in ("テロップなしで左を向いて","テロップはいらないので微笑んで"):
            with self.subTest(text), patch("moviemaker.story_view.StoryView") as story, \
                    patch("moviemaker.chat.story_command",return_value="別案"):
                self.assertEqual(self.sent(text),(0,[]))
                story.assert_called_once()


if __name__ == "__main__":
    unittest.main()
