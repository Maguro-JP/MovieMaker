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
    "音量が小さいので上げてください","テロップ「夏の海」を入れて","テロップを「夏」にして","「夏の海」というテロップを入れてください",)
# 編集の画面がまだ掛けられない言い方。編集に回すのは、掛けられるようになってからにする。
UNREAD = ("音なしにして","テロップを入れて","3秒に縮めて","顔が暗い","あかるくして","音なしで","テロップを消して","短くして",
    "くらくして","早くして","保存して","make it brighter",)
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
    "空があかるくなる","夕日の海 3秒に","電車が音なしで走る","スローで落ちる水滴",)


class ReadingTests(_StudioChatCase):
    def applied(self,text):
        """編集の画面に text を送り、動画が変わったかを返す。"""
        s = self.studio
        s.commit(Movie((START,replace(START,volume=60))),0)
        before = s.movie
        try:
            studio_command(s,text)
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

    def test_asking_to_start_an_export_opens_the_editor(self):
        self.assertEqual(edit_reading("書き出しを開始"),"exact")
        with patch.object(self.studio,"export") as export:
            self.applied("書き出しを開始")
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
        for text in EDITS+("書き出しを開始",):
            with self.subTest(text):
                self.assertEqual(self.sent(text),(0,[text]))

    def test_a_scene_and_a_marked_request_make_a_new_movie(self):
        for text in ("暗い森を歩く猫","ゆっくり歩く少女","雪が静かに降る","生成: ゆっくりにして"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),(1,[]))


if __name__ == "__main__":
    unittest.main()
