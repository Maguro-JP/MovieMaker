"""動画編集のチャットが、頼みと違う編集を黙って掛けないこと。できなかった頼みは、できた分と並べて返事に書くこと。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import replace
from pathlib import Path
import tempfile
import time
import unittest
from moviemaker.chat import studio_command
from moviemaker.chat_leftover import leftover_note
from moviemaker.cutting import Movie
from test_edit_chat5 import START, StudioChatCase as _StudioChatCase

UNDONE = "できなかった分: "
KEPT = "変更しない箇所が含まれているため、何も変更していません。変更する項目だけ送ってください。"


class ChatCase(_StudioChatCase):
    def sent(self, text, **clip):
        """text を送り、返事と、変わった値を返す。"""
        self.reset()
        s = self.studio
        s.commit(Movie((replace(START,**clip),),music="song.wav",level=40),0)
        s.undo_stack.clear()
        self.before = s.movie
        self.reply = studio_command(s,text)
        now = s.movie.clips[0]
        return {key:getattr(now,key) for key in ("brightness","volume","saturation","contrast","speed","effect","fade","caption",
                                                 "position","color","start","end","denoise")
                if getattr(now,key) != getattr(self.before.clips[0],key)}

    def refused(self, text, words="", **clip):
        """text を送ると、words を含む文で断り、動画も履歴も変わらない。"""
        with self.assertRaises(ValueError) as caught:
            self.sent(text,**clip)
        self.assertIn(words,str(caught.exception))
        self.assertFalse(str(caught.exception).startswith("変更できませんでした"),text)
        self.assertIs(self.studio.movie,self.before)
        self.assertEqual(self.studio.undo_stack,[])

    def undone_at_once(self):
        """「元に戻す」1 回で、送る前の動画に戻る。"""
        self.assertEqual(len(self.studio.undo_stack),1)
        studio_command(self.studio,"元に戻す")
        self.assertEqual(self.studio.movie,self.before)


class KeptPartTests(ChatCase):
    def test_request_before_a_kept_item_without_a_comma_is_done(self):
        for text,expected in (("明るくして字幕は消さないで",dict(brightness=25)),("音量を下げて字幕は消さないで",dict(volume=70)),
                              ("字幕を消して音量は下げないでください",dict(caption="")),
                              ("明るくして字幕は消さないで音量を下げて",dict(brightness=25,volume=70)),
                              ("モノクロにしてフェードは付けないで",dict(effect="モノクロ"))):
            with self.subTest(text):
                self.assertEqual(self.sent(text,caption="朝"),expected)
                self.undone_at_once()

    def test_kept_part_that_may_cover_the_whole_text_changes_nothing(self):
        for text in ("字幕を消してしまわないで","音量を下げて明るくしないで","音を消して字幕も消さないで","音を消して声は消さないで",
                     "全部の音を消して2番は消さないで","明るくして暗くするのはやめて"):
            with self.subTest(text):
                self.refused(text,KEPT,caption="朝")


class AmountTests(ChatCase):
    def test_amounts_are_applied_as_written(self):
        for text,expected in (("20%明るく",dict(brightness=40)),("10暗くして",dict(brightness=10)),("20%音量を上げて",dict(volume=100)),
                              ("音量を二倍",dict(volume=160)),("音量を二十上げて",dict(volume=100)),("音量を五十に",dict(volume=50)),
                              ("明るさを二十パーセント上げて",dict(brightness=40)),("二倍速",dict(speed=2.0)),("1倍半にして",dict(speed=1.5)),
                              ("BGMを下げて音量を二倍に",dict(volume=160))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)
                self.undone_at_once()

    def test_amounts_that_cannot_be_applied_change_nothing(self):
        for text,words in (("音量を1.5上げて","整数で"),("明るさを10.5に","整数で"),("1.5%明るく","整数で"),("明るさと彩度を1.5上げて","整数で"),
                           ("音量を2倍速","音量と再生速度のどちら"),("彩度を2倍の速さに","彩度と再生速度のどちら"),
                           ("足音を2倍に","「足音を2倍に」"),("声を2倍にして","「声を2倍にして」"),("字幕を2倍に","「字幕を2倍に」"),
                           ("長さを2倍に","「長さを2倍に」"),("2倍に伸ばして","「2倍に伸ばして」"),("2倍明るく","「2倍明るく」"),
                           ("2倍の明るさに","「2倍の明るさに」"),("2倍遅く","「2倍遅く」"),("20%速く","「20%速く」"),
                           ("明るく20%","「明るく20%」"),("キャプションを2倍に","キャプション"),("モザイクを2倍に","モザイク"),("2倍の枚数に","枚数"),("字幕2倍","2倍"),("足音2倍","2倍"),("明るく2倍","2倍"),("2倍に増やして","増やして"),("30〜40%明るく","「30〜40%明るく」")):
            with self.subTest(text):
                self.refused(text,words)

    def test_kanji_that_is_not_one_number_is_left_unread(self):
        for text in ("一番明るく","少し明るく","一段明るく"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),dict(brightness=25))
        for text in ("音量を十分に","音量を数十%に","音量を二点五倍に"):
            with self.subTest(text):
                with self.assertRaisesRegex(ValueError,"^変更できませんでした"):
                    self.sent(text)

    def test_times_of_the_clip_still_change_the_speed(self):
        for text in ("2倍","動画を2倍に","1番を2倍に","全体を2倍に","速さを2倍に","再生速度を2倍に","CMを2倍に","予告編を2倍に","オープニングを2倍に","ダンスを2倍に","授業を2倍に","会議を2倍に","料理の工程を2倍に","番組を2倍で再生して","撮影を2倍に","景色を2倍に","算数を2倍に","録音を2倍に","2倍の高速に","歌声を2倍で再生して","音を2倍速に","音がないので2倍にして"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),dict(speed=2.0))


class HalfTests(ChatCase):
    def test_request_for_one_half_leaves_the_other_half_as_it_was(self):
        for text,half,expected in (("前半だけ暗く",0,dict(brightness=15)),("後半だけ明るくして",1,dict(brightness=25)),
                                   ("前半の音を消して",0,dict(volume=0)),("後半の字幕を消して",1,dict(caption="")),
                                   ("1番の後半をモノクロに",1,dict(effect="モノクロ")),("前半が暗いので明るくして",0,dict(brightness=25)),
                                   ("前半の明るさと彩度を10に",0,dict(brightness=10,saturation=10))):
            with self.subTest(text):
                self.sent(text,caption="朝",end=4001)
                pieces = [replace(START,caption="朝",end=2000),replace(START,caption="朝",start=2000,end=4001)]
                pieces[half] = replace(pieces[half],**expected)
                self.assertEqual([replace(c,join="カット",fade_through=False,halves="") for c in self.studio.movie.clips],pieces)
                self.assertRegex(self.reply,f"^区間を編集しました。現在 2 クリップです。\n{half+1}番  ")
                self.undone_at_once()

    def test_halves_that_cannot_be_told_apart_change_nothing(self):
        for text,words in (("前半を暗く、後半を明るく","「前半だけ暗くして」と送り、続けて"),("前半を暗くして音を消して","1 つずつ"),
                           ("音を消して前半を暗く","1 つずつ"),("全部の前半を暗く","1 つずつ"),("前半を捨てて明るくして","1 つずつ"),
                           ("前半以外を暗く","どちらを変えるか"),("後半に合わせて明るく","どちらを変えるか"),("前半のBGMを下げて","BGM は")):
            with self.subTest(text):
                self.refused(text,words)

    def test_both_halves_and_cutting_a_half_are_read_as_before(self):
        for text,expected in (("前半と後半を明るく",dict(brightness=25)),("前半も後半も明るくして",dict(brightness=25)),
                              ("後半をカットして明るくして",dict(brightness=25,end=2500)),("後半をフェードアウト",dict(fade=True))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)


class ListedItemTests(ChatCase):
    def test_every_listed_item_gets_the_same_value(self):
        for text,expected in (("明るさと彩度を10に",dict(brightness=10,saturation=10)),("明るさ、彩度を10にして",dict(brightness=10,saturation=10)),
                              ("明るさと彩度とコントラストを50に",dict(brightness=50,saturation=50,contrast=50)),
                              ("音量と彩度を2倍に",dict(volume=160,saturation=180)),("彩度と音量を半分に",dict(volume=40,saturation=45)),
                              ("明るさを10に、彩度を20に",dict(brightness=10,saturation=20)),
                              ("音と字幕を消して",dict(volume=0,caption="")),("字幕と音を消して",dict(volume=0,caption="")),
                              ("フェードと字幕を消して",dict(fade=False,caption="")),("モノクロとフェードを外して",dict(effect="なし",fade=False))):
            with self.subTest(text):
                self.assertEqual(self.sent(text,caption="朝",fade="フェード" in text,effect="モノクロ" if "モノクロ" in text else "なし"),expected)
                self.undone_at_once()

    def test_music_in_the_list_is_changed_with_the_clip(self):
        for text,volume,music,level in (("BGMと音量を50に",50,"song.wav",50),("音量とBGMを50に",50,"song.wav",50),
                                        ("BGMと音を消して",0,"",40),("音とBGMを消して",0,"",40),("BGMと音量を20下げて",60,"song.wav",20)):
            with self.subTest(text):
                self.sent(text)
                movie = self.studio.movie
                self.assertEqual((movie.clips[0].volume,movie.music,movie.level),(volume,music,level))
                self.undone_at_once()

    def test_one_value_out_of_range_changes_nothing(self):
        self.refused("明るさと彩度を120に","明るさは -100〜100")


class CaptionSwapTests(ChatCase):
    def test_second_quote_becomes_the_caption(self):
        for text in ("字幕の「朝」を「夜」に変えて","「朝」を「夜」に","字幕を「朝」から「夜」に","「朝」の字幕を「夜」にして",
                     "「朝」じゃなくて「夜」にして",'字幕の"朝"を"夜"に変えて'):
            with self.subTest(text):
                self.assertEqual(self.sent(text,caption="朝"),dict(caption="夜"))
                self.undone_at_once()
        self.assertEqual(self.sent("字幕の「朝」を「夜」に変えて明るくして",caption="朝の海"),dict(caption="夜の海",brightness=25))

    def test_caption_to_change_is_looked_for_in_the_other_clips(self):
        self.reset()
        s = self.studio
        s.commit(Movie((START,replace(START,caption="朝"))),0)
        studio_command(s,"字幕の「朝」を「夜」に変えて")
        self.assertEqual([c.caption for c in s.movie.clips],["","夜"])

    def test_unknown_or_undecided_captions_change_nothing(self):
        self.refused("字幕の「昼」を「夜」に変えて","「昼」という字幕は見つかりませんでした",caption="朝")
        self.refused("字幕「朝」、「夜」","2 つ以上",caption="昼")


class LeftoverTests(ChatCase):
    def test_reply_tells_what_was_done_and_what_was_not(self):
        for text,expected,undone in (
                ("明るくして書き出して",dict(brightness=25),"「書き出して」"),("速くして書き出して",dict(speed=1.25),"「書き出して」"),
                ("書き出して明るくして",dict(brightness=25),"「書き出して」"),("明るくしてファイルに保存しておいて",dict(brightness=25),"保存"),
                ("最初の1秒を切って字幕を大きくして",dict(start=1000),"「字幕を大きくして」"),
                ("最初の1秒を切って字幕を赤くして",dict(start=1000),"「字幕を赤くして」"),
                ("人物を消して明るくして",dict(brightness=25),"「人物を消して」"),("明るくして猫を追加して",dict(brightness=25),"「猫を追加して」"),
                ("明るくして画面を回転して",dict(brightness=25),"「画面を回転して」"),("明るくして複製して",dict(brightness=25),"「複製して」"),
                ("暗くして彩度を元に戻して",dict(brightness=15),"「彩度を元に戻して」"),
                ("字幕を右上に",dict(position="上"),"のうち「右」")):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)
                done,left = self.reply.split("\n"+UNDONE)
                self.assertTrue(done.startswith("1番  "),done)
                self.assertIn(undone,left)
                self.undone_at_once()
        self.assertIsNone(self.studio.job)

    def test_other_request_after_cutting_a_span_is_told(self):
        for text in ("3秒から4秒をカットして明るくして","3秒から4秒をカットして字幕を黄色にして","3秒から4秒をカットして字幕を大きくして"):
            with self.subTest(text):
                self.sent(text)
                self.assertEqual([(c.start,c.end) for c in self.studio.movie.clips],[(0,3000),(4000,5000)])
                self.assertIn(UNDONE,self.reply)
                self.assertTrue(all(c.brightness == 20 and c.color == "白" for c in self.studio.movie.clips))
        self.refused("1秒から2秒を暗くして3秒から4秒を明るくして","1 つずつ")

    def test_reply_has_no_leftover_when_everything_was_done(self):
        for text in ("明るくして音を消して","明るくして音も消して","最初の1秒を切って字幕を黄色にして","字幕を消して明るくして","もう少し、明るくして",
                     "見やすくして、明るくして","この動画を明るくしてお願いします","明るくしてほしい","少しだけ明るくしてもらえますか",
                     "字幕を入れて「こんにちは」","字幕に「やあ」と表示して音を消して","書き出し前に明るくして","保存用に明るくして",
                     "ノイズを消してシャープにして","最初の1秒をカットして最後の1秒もカットして","声が小さいので音を大きくして明るくして",
                     "音量を10上げたのを戻して","BGMと音を下げたのを戻して","2倍速で再生して明るくして","明るくしてからモノクロにして",
                     "字幕を白にして下に置いて","速さを半分にして音も半分にして","明るさを50にして彩度を80にして"):
            with self.subTest(text):
                self.sent(text,caption="朝")
                self.assertNotIn(UNDONE,self.reply)


class HalfAgainTests(ChatCase):
    """続けて送った「前半」「後半」は、分けたばかりの 2 つのクリップを指す。"""
    def setUp(self):
        super().setUp()
        self.start(START)

    def start(self, *clips, row=0):
        self.reset()
        self.studio.commit(Movie(clips,music="song.wav",level=40),row)
        self.studio.undo_stack.clear()

    def send(self, *texts):
        for text in texts:
            reply = studio_command(self.studio,text)
        return reply

    def parts(self, *keys):
        return [(c.start,c.end,*(getattr(c,key) for key in keys)) for c in self.studio.movie.clips]

    def test_the_other_half_is_the_other_clip(self):
        reply = self.send("前半だけ暗くして")
        self.assertIn("前半（1番、分ける前のクリップの 0.00〜2.50 秒）に掛けました。",reply)
        reply = self.send("後半だけ明るくして")
        self.assertEqual(self.parts("brightness"),[(0,2500,15),(2500,5000,25)])
        self.assertEqual(reply,"2番  明るさ 25%\n先に分けた後半（2番、分ける前のクリップの 2.50〜5.00 秒）に掛けました。")
        self.send("前半の音を消して","後半に字幕「夜」","前半はモノクロに")
        self.assertEqual(self.parts("brightness","volume","caption","effect"),[(0,2500,15,0,"","モノクロ"),(2500,5000,25,80,"夜","なし")])
        self.assertEqual(self.studio.timeline.currentColumn(),0)
        self.send("前半も後半も彩度を50に")
        self.assertEqual(self.parts("saturation"),[(0,2500,50),(2500,5000,50)])

    def test_the_request_is_read_on_the_side_it_names(self):
        """前半の値が上限や下限でも、後半に掛けられる頼みを断らない。"""
        self.send("前半の音を消して","後半の音を小さくして")
        self.assertEqual(self.parts("volume"),[(0,2500,0),(2500,5000,70)])
        self.send("前半の明るさを100に","後半だけ明るくして")
        self.assertEqual(self.parts("brightness"),[(0,2500,100),(2500,5000,25)])
        self.send("前半に字幕「朝」","後半に字幕「夜」","後半の「夜」を消して")
        self.assertEqual(self.parts("caption"),[(0,2500,"朝"),(2500,5000,"")])

    def test_the_place_is_told_in_the_time_before_the_split(self):
        """片方の速度を変えても、返事の秒は、分ける前のクリップの長さで書く。"""
        self.send("前半を2倍速に")
        self.assertIn("後半（2番、分ける前のクリップの 2.50〜5.00 秒）",self.send("後半を明るく"))

    def test_every_split_clip_keeps_its_own_pair(self):
        """別のクリップを分けたあとも、先に分けたクリップの後半に掛かる。"""
        self.start(START,replace(START,path="b.mp4",end=8000,length=8000))
        self.send("1番の前半を暗く","3番の前半を暗く","1番の後半を明るく")
        self.assertEqual(self.parts("brightness"),[(0,2500,15),(2500,5000,25),(0,4000,15),(4000,8000,20)])
        self.studio.timeline.setCurrentCell(0,0)
        self.send("後半をカット")
        self.assertEqual([c.end for c in self.studio.movie.clips],[2500,4000,8000])

    def test_pair_is_found_after_the_edit_is_opened_again(self):
        self.send("前半だけ暗くして")
        s = self.studio
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"a.mp4"
            source.write_bytes(b"")
            movie = replace(s.movie,music="",clips=tuple(replace(c,path=str(source)) for c in s.movie.clips))
            movie.save(Path(folder)/"movie.json")
            s.commit(Movie.load(Path(folder)/"movie.json"),0)
        self.send("後半だけ明るくして")
        self.assertEqual(self.parts("brightness"),[(0,2500,15),(2500,5000,25)])

    def test_clip_split_by_hand_in_the_middle_is_not_a_pair(self):
        s = self.studio
        s.commit(replace(s.movie,clips=s.movie.clips[0].split(2500)),0)
        self.send("後半だけ明るくして")
        self.assertEqual(self.parts("brightness"),[(0,1250,20),(1250,2500,25),(2500,5000,20)])

    def test_advice_for_two_requests_works_as_written(self):
        self.assertIn("「前半だけ暗くして」と送り、続けて「後半だけ明るくして」",self.error("前半は暗く、後半は明るく"))
        self.send("前半だけ暗くして","後半だけ明るくして")
        self.assertEqual(self.parts("brightness"),[(0,2500,15),(2500,5000,25)])

    def test_every_clip_is_not_read_as_the_chosen_one(self):
        self.start(START,replace(START,path="b.mp4"))
        for text in ("各クリップの後半を暗く","それぞれの後半を暗く","全部の後半を暗く","各動画の後半を暗く","クリップごとに後半を暗く","全ての後半を暗く",
                     "両方の後半を暗く","どれも後半を暗く","ほかのクリップの後半を暗く","各クリップの後半をカット","それぞれ後半をカット"):
            with self.subTest(text):
                self.error(text)

    def test_only_clips_split_as_halves_are_a_pair(self):
        """秒の範囲で分けた物と、手で分けた物を組にすると、選んでいないクリップが消える。"""
        self.send("1秒から2秒を暗く")
        self.studio.timeline.setCurrentCell(0,1)
        self.send("前半をカット")
        self.assertEqual(self.parts(),[(0,1000),(1500,2000),(2000,5000)])
        s = self.studio
        self.start(START)
        self.send("前半だけ暗くして","元に戻す")
        s.commit(replace(s.movie,clips=s.movie.clips[0].split(2500)),1)
        self.send("後半をカット")
        self.assertEqual(self.parts(),[(0,2500),(2500,3750)])
        self.start(START)
        self.send("前半だけ暗くして")
        first,second = s.movie.clips
        s.commit(replace(s.movie,clips=(first,*second.split(3750))),2)
        self.send("前半をカット")
        self.assertEqual(self.parts(),[(0,2500),(2500,3750),(4375,5000)])

    def test_range_put_back_by_hand_does_not_revive_the_pair(self):
        s = self.studio
        self.send("前半だけ暗くして")
        whole = replace(s.movie.clips[0],end=5000)  # 後半を消し、「終わり」の欄を 5 秒に戻した
        s.commit(replace(s.movie,clips=whole.split(2500)),1)
        self.send("前半をカット")
        self.assertEqual(self.parts(),[(0,2500),(3750,5000)])

    def test_half_of_the_chosen_piece_asks_which_side(self):
        """選んでいる片方の半分か、分ける前のクリップの半分かを決められない頼みは、どちらも切らない。"""
        for words in ("選んでいるクリップの","選択しているクリップの","選択クリップの","いまのクリップの","選択中の","このクリップは","このクリップ、","このカットの"):
            for ask in ("後半をカット","後半を明るくして"):
                with self.subTest(words+ask):
                    self.start(START)
                    self.send("前半だけ暗くして")
                    self.assertIn("前半（1番）と後半（2番）",self.error(words+ask))

    def test_trimmed_pieces_are_still_a_pair(self):
        for texts,expected in ((("前半だけ暗くして","最初の1秒をカット","後半をカット"),[(1000,2500)]),
                               (("前半だけ暗くして","前半の最後の1秒をカット","後半をカット"),[(0,1500)]),
                               (("後半だけ暗くして","最後の1秒をカット","前半をカット"),[(2500,4000)]),
                               (("前半だけ暗くして","後半の最後の1秒をカット","後半をカット"),[(0,2500)])):
            with self.subTest(texts):
                self.start(START)
                self.send(*texts)
                self.assertEqual(self.parts(),expected)
        self.start(START)
        self.send("前半だけ暗くして","最初の1秒をカット")
        self.assertIn("番号で送って",self.error("最後の1秒をカット"))
        self.assertIn("分ける前のクリップの 2.50〜5.00 秒",self.send("後半だけ明るく"))

    def test_requests_that_forget_the_split_change_nothing(self):
        for first in ("前半だけ暗くして","後半だけ暗くして"):
            for text in ("1秒から2秒をカット","0秒から1秒をカット","3秒から4秒をカット","1秒から3秒を暗くして","1秒で分割","全体の最後の1秒をカット","全体の最初の1秒をカット",
                         "最後の1秒だけ残して","最初の1秒だけ残して","最初の3秒だけ残して","最後の1秒だけにして","最初の1秒だけ使って",
                         "最後の1秒以外をカット","最初の1秒以外はいらない","最後の1秒を切り出して","最後の1秒より前をカット","最初の1秒より後をカット",
                         "1番最後の1秒をカット" if first[0] == "前" else "1番最初の1秒をカット",
                         "1番ラストの1秒をカット" if first[0] == "前" else "最初の3秒をカット",
                         "最後の一秒をカット" if first[0] == "前" else "最初の一秒をカット"):
                with self.subTest(first+text):
                    self.start(START)
                    self.send(first)
                    self.assertIn("番号で送って",self.error(text))

    def test_ways_told_in_the_notice_work(self):
        for text,expected in (("後半の最後の1秒をカット",[(0,2500),(2500,4000)]),("2番の最後の1秒をカット",[(0,2500),(2500,4000)]),
                              ("2番の最後の一秒をカット",[(0,2500),(2500,4000)]),("2番をカット",[(0,2500)]),
                              ("2番の1秒から2秒をカット",[(0,2500),(2500,3500),(4500,5000)])):
            with self.subTest(text):
                self.start(START)
                self.assertNotIn(UNDONE,self.send("前半だけ暗くして",text))
                self.assertEqual(self.parts(),expected)

    def test_half_of_everything_does_not_cut_the_other_piece(self):
        self.start(START,replace(START,path="b.mp4"))
        self.send("前半だけ暗くして")
        for text in ("全体の後半の最後の1秒をカット","動画全体の後半の最後の1秒をカット","全部明るくして後半の最後の1秒をカット"):
            with self.subTest(text):
                self.error(text)

    def test_two_named_clips_in_one_text_change_nothing(self):
        for text in ("最後のクリップの後半と最初のクリップの前半をカット","最後のクリップの後半をカットして最初のクリップの前半をカット"):
            with self.subTest(text):
                self.start(START,replace(START,path="b.mp4"))
                self.assertIn("1 つずつ",self.error(text))

    def test_named_end_clip_that_is_split_tells_its_numbers(self):
        self.start(START,replace(START,path="b.mp4"))
        self.send("最後のクリップの後半を暗く")
        self.assertIn("「3番をカット」",self.error("最後のクリップの後半をカット"))
        self.send("3番をカット")
        self.assertEqual(self.parts(),[(0,5000),(0,2500)])

    def test_a_clip_is_cut_by_its_number(self):
        other = replace(START,path="b.mp4",end=3000)
        for text in ("2番をカット","2番を削除して","2番をカットしておいて","2番をカットしてもらえますか","2番目のクリップを丸ごとカットしてください"):
            with self.subTest(text):
                self.start(START,other,START)
                reply = self.send(text)
                self.assertIn("2番のクリップを切り取りました。",reply)
                self.assertNotIn(UNDONE,reply)
                self.assertEqual(self.parts(),[(0,5000),(0,5000)])
                self.send("元に戻す")
                self.assertEqual(len(self.studio.movie.clips),3)
        self.start(START,other)
        self.assertIn("2 番まで",self.error("3番をカット"))
        self.start(START)
        self.error("1番をカット")

    def test_cutting_by_number_keeps_the_chosen_clip(self):
        other = replace(START,path="b.mp4",end=8000,length=8000)
        self.start(START,other)
        self.send("前半だけ暗くして","2番をカット","最後の1秒をカット")
        self.assertEqual(self.parts(),[(0,1500),(0,8000)])
        self.start(START,other)
        self.send("後半だけ暗くして","2番をカット","最後の1秒をカット")
        self.assertEqual(self.parts(),[(0,1500),(0,8000)])

    def test_cutting_by_number_with_another_request_changes_nothing(self):
        self.start(START,replace(START,path="b.mp4"))
        for text in ("2番をカットして明るく","2番を削除して音を消して","明るくして2番をカット","2番を削除、音も消して","2番をカットして3秒から4秒を暗く","2番をカットして全部明るくして"):
            with self.subTest(text):
                self.assertIn("1 つずつ",self.error(text))

    def test_all_beside_a_half_does_not_cut_every_clip(self):
        self.start(START,replace(START,path="b.mp4"))
        for text in ("後半をカットして全部明るくして","最後のクリップの後半をカットして、全部明るくして"):
            with self.subTest(text):
                self.assertIn("1 つずつ",self.error(text))

    def test_seconds_in_a_half_of_a_whole_clip_tell_the_range(self):
        for text in ("前半のラスト1秒をカット","前半の終わりの1秒をカット","後半の頭1秒をカット","後半の出だし1秒をカット","後半の1秒から2秒をカット","後半の最初の1秒をカット"):
            with self.subTest(text):
                self.assertIn("後半は 2.50〜5.00 秒",self.error(text))

    def test_all_but_a_range_changes_nothing(self):
        for text in ("1秒から2秒以外をカット","1秒から3秒を残してカット"):
            with self.subTest(text):
                self.assertIn("だけ残して",self.error(text))
        self.send("1秒から2秒だけ残して")
        self.assertEqual(self.parts(),[(1000,2000)])

    def test_the_rest_is_the_other_half(self):
        for text in ("残りを明るく","もう半分を明るく","反対側を明るく","残りの半分も明るく"):
            with self.subTest(text):
                self.start(START)
                self.send("前半だけ暗くして",text)
                self.assertEqual(self.parts("brightness"),[(0,2500,15),(2500,5000,25)])

    def test_all_clips_from_outside_do_not_open_a_gap_in_the_pair(self):
        self.start(START,replace(START,path="b.mp4"))
        self.send("前半だけ暗くして")
        self.studio.timeline.setCurrentCell(0,2)
        for text in ("全部の最後の1秒をカット","全部を1秒で分割して最後の1秒をカット","全体の後半の最後の1秒をカット"):
            with self.subTest(text):
                self.error(text)

    def test_last_clip_words_name_the_clip(self):
        self.start(START,replace(START,path="b.mp4"))
        self.send("ラストのクリップの後半をカット")
        self.assertEqual(self.parts(),[(0,5000),(0,2500)])
        self.send("最初のクリップの1秒から2秒をカット")
        self.assertEqual(self.parts(),[(0,1000),(2000,5000),(0,2500)])

    def test_the_side_to_keep_is_never_changed(self):
        for text in ("後半はそのままで明るくして","後半はそのまま、音を消して","前半はいいので明るくして","前半はOKなので音を消して","前半は触らずに明るくして",
                     "後半の部分はそのままで明るくして","後半のほうはそのままで明るくして","後半は、そのままで明るくして","後半だけはそのままで明るくして","後半は元のままで明るくして",
                     "後半はキープで明るくして","後半は問題ないので明るくして","後半のところはそのままで明るくして","後半のみそのままで明るくして","後半についてはそのままで明るくして","後半には触らずに明るくして",
                     "後半は何も触らずに明るくして","後半はやっぱりそのままで明るくして","後半は現状のままで明るくして","後半は現状維持で明るくして","後半はこれでいいので明るくして","後半は触らなくていいので明るくして","前半も後半もそのままで明るくして","1番の後半はそのままで明るくして"):
            with self.subTest(text):
                self.assertIn("変えたい側だけ",self.error(text))
        for text in ("残りはそのままで明るくして","残りは触らずに明るくして","反対側はそのままで明るくして","残りはOKなので明るくして","残りの部分はそのままで明るくして",
                     "残りの方はいいので明るくして","残りの半分は触らずに明るくして","残りは元のままで明るくして"):
            with self.subTest(text):
                self.start(START)
                self.send("前半だけ暗くして")
                self.assertIn("変えたい側だけ",self.error(text))

    def test_the_side_to_change_beside_the_side_to_keep(self):
        for text,expected in (("前半はそのままで後半をカット",[(0,2500)]),("前半をカットして後半はそのまま",[(2500,5000)]),("前半はそのまま残して後半をカット",[(0,2500)]),("前半は触らなくていいので後半をカット",[(0,2500)])):
            with self.subTest(text):
                self.start(START)
                self.send(text)
                self.assertEqual(self.parts(),expected)

    def test_words_that_only_look_like_keeping(self):
        for text,expected in (("前半だけ明るくして残りはそのままで",[25,20]),("前半を明るくして音はそのままで",[25,20]),("後半は明るいほうがいいので明るくして",[20,25]),
                              ("前半はいい感じに明るくして",[25,20]),("後半もそのまま暗くして",[20,15])):
            with self.subTest(text):
                self.start(START)
                self.send(text)
                self.assertEqual([c.brightness for c in self.studio.movie.clips],expected)
        self.start(START)
        self.send("前半だけ暗くして","残りをいい感じに明るくして")
        self.assertEqual([c.brightness for c in self.studio.movie.clips],[15,25])

    def test_half_cut_beside_music_or_seconds_changes_nothing(self):
        for text in ("後半をカットして、BGMを消して","後半をカットして全体の最後の1秒をカット","後半をカットして全体の最後の1秒を明るく"):
            with self.subTest(text):
                self.assertIn("1 つずつ",self.error(text))

    def test_politeness_before_and_after_a_range_to_keep(self):
        for text in ("すみません、1秒から2秒だけ残して","長いので、1秒から2秒だけ残して","動画が長くて1秒から2秒だけ残して","この動画は1秒から2秒だけ残して","まず1秒から2秒だけ残して","この動画が長いので1秒から2秒だけ残して","1番は、1秒から2秒だけ残して","1秒から2秒だけ残してもらえますか","1秒から2秒だけ残して下さいね"):
            with self.subTest(text):
                self.start(START)
                self.send(text)
                self.assertEqual(self.parts(),[(1000,2000)])

    def test_a_half_in_the_reason_does_not_stop_seconds(self):
        for text,expected in (("後半が長いので最後の1秒をカット",[(0,4000)]),("後半がぶれているので最後の1秒をカット",[(0,4000)]),("前半が良いので最後の1秒をカット",[(0,4000)]),("前半が長いので冒頭1秒カット",[(1000,5000)])):
            with self.subTest(text):
                self.start(START)
                self.send(text)
                self.assertEqual(self.parts(),expected)

    def test_seconds_in_the_first_half_are_the_same_seconds(self):
        self.send("前半の1秒から2秒をカット")
        self.assertEqual(self.parts(),[(0,1000),(2000,5000)])

    def test_half_and_all_on_one_clip(self):
        self.send("後半をカットして全体を明るくして")
        self.assertEqual(self.parts("brightness"),[(0,2500,25)])

    def test_cutting_the_rest_is_not_told_as_undone(self):
        for text in ("残りをカット","反対側をカット"):
            with self.subTest(text):
                self.start(START)
                self.assertNotIn(UNDONE,self.send("前半だけ暗くして",text))
                self.assertEqual(self.parts(),[(0,2500)])

    def test_keeping_a_range_beside_another_request_changes_nothing(self):
        for text in ("明るくして1秒から2秒だけ残して","2倍速にして、1秒から2秒だけ残して","1秒から2秒だけ残して明るく","1秒から2秒だけ残してBGMを消して","1秒から2秒だけ残して、字幕「夜」",
                     "2番はそのままで、1秒から2秒だけ残して","2番はいいので、1秒から2秒だけ残して","後半は、1秒から2秒だけ残して","2つ目はいいので、1秒から2秒だけ残して","2本目はいいので、1秒から2秒だけ残して","二番は長いので1秒から2秒だけ残して","クリップ2が長いので1秒から2秒だけ残して","b.mp4は長いので1秒から2秒だけ残して",
                     "もう一つの動画が長いので1秒から2秒だけ残して","前のカットは長いので1秒から2秒だけ残して","後ろのは長いので1秒から2秒だけ残して","手前のカットは長いので1秒から2秒だけ残して","他は長いので1秒から2秒だけ残して","ここが1番好きなので1秒から2秒だけ残して",
                     "2番いらないので1秒から2秒だけ残して","2番いらないのでこのクリップの1秒から2秒だけ残して","次も長いので1秒から2秒だけ残して",
                     "後半の部分の1秒から2秒だけ残して","1番の後半の部分の1秒から2秒だけ残して","右のクリップが長いので1秒から2秒だけ残して","最後のクリップが長いので、1秒から2秒だけ残して","前半は、3秒から4秒だけ残して",
                     "字幕「夜」を入れて、1秒から2秒だけ残して","元に戻して、1秒から2秒だけ残して","全体を5秒にして、1秒から2秒だけ残して"):
            with self.subTest(text):
                self.assertIn("1 つずつ",self.error(text))
        self.assertIn("変えたい区間",self.error("1秒から2秒以外を暗く"))
        self.assertIn("変えたい区間",self.error("1秒から2秒以外の音を消して"))

    def test_the_part_of_captions_and_a_denied_cut_leave_the_picture(self):
        for text in ("字幕の後半の部分をカット","後半の部分をカットしない","前半の部分と後半の部分をカット"):
            with self.subTest(text):
                self.error(text)

    def test_the_other_way_to_write_a_half(self):
        self.send("前半だけ暗くして","後ろの半分を明るく")
        self.assertEqual(self.parts("brightness"),[(0,2500,15),(2500,5000,25)])

    def test_seconds_in_kanji_are_not_told_as_undone(self):
        for text in ("最後の一秒をカット","最初の二秒をカット","1番の最後の一秒をカット"):
            with self.subTest(text):
                self.start(START)
                self.assertNotIn(UNDONE,self.send(text))

    def test_clips_outside_the_pair_are_cut_as_before(self):
        self.start(START,replace(START,path="b.mp4"))
        self.send("前半だけ暗くして","最後のクリップの最後の1秒をカット")
        self.assertEqual(self.parts(),[(0,2500),(2500,5000),(0,4000)])
        self.send("最後のクリップの前半をカット")
        self.assertEqual(self.parts(),[(0,2500),(2500,5000),(2000,4000)])

    def test_reply_tells_when_only_one_piece_changed(self):
        reply = self.send("前半だけ暗くして","音を消して")
        self.assertIn("先に分けた前半（1番",reply)

    def test_other_words_for_a_clip_ask_for_its_number(self):
        self.start(START,replace(START,path="b.mp4"))
        self.send("前半だけ暗くして")
        for words in ("両方とも","各々の","シーンごとに","それぞれの映像の","2つのクリップの","3つとも","いずれも","一つずつ","1本ずつ","両クリップの",
                      "もう一つのクリップの","次のクリップの","b.mp4の","前のクリップの"):
            for ask in ("後半をカット","後半を暗く"):
                with self.subTest(words+ask):
                    self.assertIn("番号で 1 つずつ",self.error(words+ask))
        self.send("動画の後半を明るく")
        self.assertEqual(self.parts("brightness")[1],(2500,5000,25))

    def test_edge_of_a_half_is_the_edge_of_the_clip(self):
        for text,expected in (("後半の最後の1秒をカット",[(0,4000)]),("後半の最後を1秒カット",[(0,4000)]),("前半の先頭1秒をカット",[(1000,5000)]),("前半の冒頭1秒カット",[(1000,5000)])):
            with self.subTest(text):
                self.start(START)
                self.send(text)
                self.assertEqual(self.parts(),expected)

    def test_text_that_is_not_a_request_goes_to_the_talk(self):
        for text in ("各場面の後半が退屈","どの場面も後半が暗い","別の後半にして"):
            with self.subTest(text):
                self.assertRegex(self.error(text),"^変更できませんでした")

    def test_fade_with_another_request_does_not_darken_the_middle(self):
        for text in ("フェードを付けて明るくして","フェードを付けてセピアにして","フェードを付けてBGMを下げて","BGMを消してフェードを付けて"):
            with self.subTest(text):
                self.start(START)
                self.studio.commit(replace(self.studio.movie,music="song.wav",level=40),0)
                self.send("前半だけ暗くして",text)
                self.assertEqual(self.parts("fade"),[(0,2500,True),(2500,5000,True)])
                self.assertTrue(self.studio.movie.fades_through(1))

    def test_ordinary_words_before_a_half_do_not_stop_the_request(self):
        """別のクリップを指さない語（理由、つなぎの言葉、このシーン）があっても、選んでいるクリップの半分に掛かる。"""
        other = replace(START,path="b.mp4")
        for clips in ((START,),(START,other)):
            for words in ("動画が長いので","動画を短くしたいので","不要なシーンがあるので","まず動画の","この動画を","動画を","このシーンの","この素材の","素材の",
                          "そのクリップの","選択されているクリップの","現在のクリップの","元の動画の"):
                with self.subTest(words,clips=len(clips)):
                    self.start(*clips)
                    self.send(words+("後半だけカット" if words.endswith("を") else "後半をカット"))
                    self.assertEqual(self.parts()[0],(0,2500))
                    self.assertEqual(len(self.parts()),len(clips))
            for text in ("この動画を前半だけ暗くして","このシーンの前半を暗く","動画がつまらないので前半を暗く"):
                with self.subTest(text,clips=len(clips)):
                    self.start(*clips)
                    self.send(text)
                    self.assertEqual(self.parts("brightness")[:2],[(0,2500,15),(2500,5000,20)])

    def test_seconds_in_a_half_are_in_that_piece(self):
        for split,text,expected in (("前半","後半のラスト1秒をカット",[(0,2500),(2500,4000)]),("前半","後半の最後の1秒をカット",[(0,2500),(2500,4000)]),
                                    ("前半","後半の頭1秒をカット",[(0,2500),(3500,5000)]),("前半","前半の冒頭1秒カット",[(1000,2500),(2500,5000)]),
                                    ("後半","前半の頭1秒をカット",[(1000,2500),(2500,5000)]),("後半","前半の始めの1秒をカット",[(1000,2500),(2500,5000)]),
                                    ("前半","後半の末尾1秒を削除",[(0,2500),(2500,4000)])):
            with self.subTest(split+text):
                self.start(START)
                self.send(split+"だけ暗くして",text)
                self.assertEqual(self.parts(),expected)

    def test_this_movie_is_the_whole_before_the_split(self):
        for word in ("この動画の","このシーンの","その動画の","この素材の"):
            with self.subTest(word):
                self.start(START)
                self.send(word+"前半を暗くして",word+"後半をカット")
                self.assertEqual(self.parts(),[(0,2500)])

    def test_seconds_at_the_join_ask_which_side(self):
        """分ける前の動画の最後のつもりで送った頼みが、途中を切らない。"""
        self.send("前半を暗くして")
        for text in ("最後の1秒をカット","動画の最後の1秒をカット","ラスト1秒を暗く"):
            with self.subTest(text):
                self.assertIn("「2番の最後の1秒をカット」",self.error(text))
        self.send("後半の最後の1秒をカット")
        self.assertEqual(self.parts(),[(0,2500),(2500,4000)])
        self.start(START)
        self.send("前半を暗くして","最初の1秒をカット")
        self.assertEqual(self.parts(),[(1000,2500),(2500,5000)])

    def test_reason_does_not_name_another_clip(self):
        for text in ("次の動画につなげたいので後半をカット","最後のシーンがいらないので後半をカット","みんなに見せたいから後半をカット"):
            with self.subTest(text):
                self.start(START,replace(START,path="b.mp4"))
                self.send(text)
                self.assertEqual(self.parts(),[(0,2500),(0,5000)])

    def test_quoted_words_are_not_read_as_the_place(self):
        self.send("前半だけ暗くして","後半に字幕「後半の1秒前から」")
        self.assertEqual(self.parts("caption")[1],(2500,5000,"後半の1秒前から"))
        self.error("後半の1秒を暗くして")

    def test_fade_for_the_named_piece_stays_on_it(self):
        for word in ("選んでいるクリップ","選択中のクリップ","今のクリップ","このクリップ"):
            with self.subTest(word):
                self.start(START)
                self.send("前半だけ暗くして",word+"にフェードを付けて")
                self.assertEqual(self.parts("fade"),[(0,2500,True),(2500,5000,False)])

    def test_example_keeps_the_number(self):
        self.start(START,replace(START,path="b.mp4"))
        self.assertIn("「2番の前半だけ明るくして」",self.error("2番の前半は明るく、後半は暗く"))
        self.assertIn("「2番の前半だけ明るくして」",self.error("2番の前半は明るく、2番の後半は暗く"))

    def test_broken_mark_in_a_file_is_not_a_pair(self):
        s = self.studio
        for mark in ("x","0|2500|5000|9|0","0|2500|5000|1.0","1|2500|5000|1.0|0"):
            with self.subTest(mark):
                s.commit(replace(s.movie,clips=tuple(replace(c,halves=mark) for c in replace(START).split(2500))),0)
                self.send("後半だけ明るくして")
                self.assertEqual(len(s.movie.clips),3)

    def test_fade_for_the_chosen_piece_covers_the_pair(self):
        self.assertIn("前半（1番",self.send("前半だけ暗くして","フェードを付けて"))
        self.assertEqual(self.parts("fade"),[(0,2500,True),(2500,5000,True)])
        self.send("1番のフェードを外して")
        self.assertEqual(self.parts("fade"),[(0,2500,False),(2500,5000,True)])

    def test_example_follows_the_direction_of_the_request(self):
        self.assertIn("「前半だけ明るくして」と送り、続けて「後半だけ暗くして」",self.error("前半は明るく、後半は暗く"))

    def test_fade_added_later_does_not_darken_the_join(self):
        self.send("前半だけ暗くして","全部フェードを付けて")
        self.assertTrue(self.studio.movie.fades_through(1))

    def test_works_from_the_chat_window(self):
        from moviemaker.chat import popup, studio_context
        s = self.studio
        popup(s,lambda raw:studio_command(s,raw),lambda:studio_context(s))
        self.addCleanup(s.chat_window.close)
        for text in ("後半だけ明るくして","前半だけ暗くして"):
            s.chat_panel.input.setPlainText(text)
            s.chat_panel.send()
        self.assertEqual(self.parts("brightness"),[(0,2500,15),(2500,5000,25)])
        self.assertIn("先に分けた前半（1番",s.chat_panel.session.entries[-1]["content"])

    def test_named_clip_and_clips_around_the_pair(self):
        self.start(replace(START,path="b.mp4"),START,replace(START,path="c.mp4"))
        self.send("2番の前半を暗くして","2番の後半を明るくして")
        self.assertEqual(self.parts("brightness"),[(0,5000,20),(0,2500,15),(2500,5000,25),(0,5000,20)])
        self.send("3番の後半を暗くして")  # 番号で名指しした、別のクリップ
        self.assertEqual(self.parts("brightness")[2:4],[(2500,3750,25),(3750,5000,20)])

    def test_cutting_a_half_removes_that_clip(self):
        self.start(replace(START,join="クロスフェード"))
        self.send("前半だけ暗くして")
        self.assertIn("1 つずつ",self.error("後半をカットして明るくして"))
        self.assertIn("クリップが残りません",self.error("前半をカットして後半もカットして、後半をカット"))
        self.assertIn("先に分けた後半（2番、分ける前のクリップの 2.50〜5.00 秒）を切り取りました。",self.send("後半をカット"))
        self.assertEqual(self.parts("brightness"),[(0,2500,15)])
        self.send("元に戻す","前半を切って")
        self.assertEqual(self.parts("brightness","join"),[(2500,5000,20,"クロスフェード")])

    def choose_middle(self):
        """3 つのクリップを並べ、2 番を選ぶ。"""
        self.start(*(replace(START,path=name) for name in ("a.mp4","b.mp4","c.mp4")),row=1)
        return self.studio.movie.clips

    def test_first_and_last_clip_words_name_the_clip_for_every_request(self):
        """最初の動画、ラストのクリップと書いたら、選んでいるクリップではなく、書いたクリップに掛ける。"""
        for text,expected in (("最初の動画の音を消して",{0:dict(volume=0)}),("最初の動画の最後の1秒をカット",{0:dict(end=4000)}),
                              ("ラストのクリップを明るく",{2:dict(brightness=25)}),("一番最後のクリップを暗くして",{2:dict(brightness=15)}),
                              ("最初のシーンの音を消して",{0:dict(volume=0)}),("最後の動画だけモノクロに",{2:dict(effect="モノクロ")}),
                              ("最後の動画に字幕「最初の動画」を入れて",{2:dict(caption="最初の動画")}),
                              ("最初と最後のクリップを明るく",{0:dict(brightness=25),2:dict(brightness=25)}),
                              ("最初の動画を明るくして最後の動画を暗くして",{0:dict(brightness=25),2:dict(brightness=15)}),
                              ("最初のクリップはそのままで2番を明るく",{1:dict(brightness=25)}),
                              ("最初の動画を3秒に縮めて",{0:dict(end=3000)}),("最後の動画が暗いので明るくして",{2:dict(brightness=25)}),
                              # 比べる相手と、字幕の文は、変えるクリップの名指しではない
                              ("最初の動画より明るくして",{1:dict(brightness=25)}),("字幕「最初の動画の音」を入れて",{1:dict(caption="最初の動画の音")})):
            with self.subTest(text):
                before = self.choose_middle()
                reply = self.send(text)
                self.assertEqual(self.studio.movie.clips,tuple(replace(c,**expected.get(i,{})) for i,c in enumerate(before)))
                self.assertNotIn(UNDONE,reply)
                self.assertEqual(len(self.studio.undo_stack),1)

    def assert_middle_chosen(self, cases):
        """2 番を選んで送り、書いた番号の値だけが変わることを見る。"""
        for text,expected in cases:
            with self.subTest(text):
                before = self.choose_middle()
                reply = self.send(text)
                self.assertEqual(self.studio.movie.clips,tuple(replace(c,**expected.get(i,{})) for i,c in enumerate(before)))
                self.assertNotIn(UNDONE,reply)

    def test_first_and_last_clip_words_that_are_not_the_target_leave_the_chosen_clip_as_the_target(self):
        """そのままの句、理由の句、「この動画の」の中の場面にある名前は、変えるクリップの名指しではない。"""
        bright,dark,mute = dict(brightness=25),dict(brightness=15),dict(volume=0)
        self.assert_middle_chosen(
            [(text,{1:bright}) for text in (
                "最初の動画はそのままで明るくして","最初の動画はそのままでこの動画を明るくして","最初と最後の動画はそのままで明るくして",
                "この動画を明るくして、最初の動画はそのまま","今の動画の最初のシーンを明るく","最初の動画が明るいのでこの動画も明るくして",
                "最初の動画はいいけどこれは暗いから明るくして","最初の動画が明るいので明るくして","最初の動画は明るい。この動画も明るくして",
                "最初の動画を明るくしてみたけど、この動画も明るくして","最初の動画はいいから2番を明るく","この動画は、最後のシーンを明るくして",
                "最初の動画を参考に明るくして","最初の動画を見ながら明るくして","最後の動画をお手本に明るくして",
                "この動画の最初のシーンを明るくして最後のシーンを暗くして",
                "この動画が暗いので最初のシーンを明るくして","2番が暗いので最初のシーンを明るくして","最初の動画はいじらずに明るくして",
                "最初の動画はなしで明るくして","最初の動画を使って明るくして","最後の動画まで明るくして")]
            +[(text,{1:dark}) for text in (
                "この動画の最後のシーンを暗くして","選んでいるクリップの最後のシーンを暗く","この動画の最初と最後のシーンを暗く",
                "2番の最後のシーンを暗くして")]
            +[("このクリップの最後のシーンの音を消して",{1:mute}),("1番の最後のシーンを暗く",{0:dark}),
              ("2番の最後の場面に字幕「おわり」",{1:dict(caption="おわり")}),
              ("この動画の最初のシーンに字幕「はじまり」を入れて",{1:dict(caption="はじまり")}),
              ("この動画と最初の動画のつなぎをクロスフェードに",{1:dict(join="クロスフェード")}),
              ("最初の動画をモノクロにしたので、これもモノクロに",{1:dict(effect="モノクロ")})])
        self.start(START,replace(START,path="b.mp4"),row=1)
        self.send("最初の動画はそのままで明るくして")
        self.assertEqual([c.brightness for c in self.studio.movie.clips],[START.brightness,25])
        before = self.choose_middle()
        self.send("最初の動画は音が大きいので、この動画の音を小さくして")
        self.assertEqual((self.studio.movie.clips[0],self.studio.movie.clips[2]),(before[0],before[2]))
        self.assertLess(self.studio.movie.clips[1].volume,before[1].volume)

    def test_this_clip_and_the_last_clip_get_their_own_requests(self):
        bright,dark = dict(brightness=25),dict(brightness=15)
        self.assert_middle_chosen((
            ("この動画を明るくして最後の動画は暗く",{1:bright,2:dark}),("今のクリップを暗くして、最初の動画を明るく",{1:dark,0:bright}),
            ("この動画の音を消して最後の動画を暗く",{1:dict(volume=0),2:dark}),("最後の動画を暗くして、これは明るく",{2:dark,1:bright}),
            ("この動画と最後の動画を明るく",{1:bright,2:bright}),("最後の動画を明るくして、この動画はそのまま",{2:bright}),
            ("最初の動画は明るいので、最後の動画を暗く",{2:dark}),
            ("最初の動画は暗いから明るくして、最後の動画は明るいから暗くして",{0:bright,2:dark}),
            ("最初の動画の音が大きいので小さくして、最後の動画を明るくして",{0:dict(volume=70),2:bright}),
            ("最初の動画が暗いので明るくして、2番の音も消して",{0:bright,1:dict(volume=0)}),("最初、最後の動画を明るくして",{0:bright,2:bright})))
        self.start(*(replace(START,path=name) for name in ("a.mp4","b.mp4","c.mp4")),row=1)
        self.studio.commit(replace(self.studio.movie,music="song.wav"),1)
        self.send("BGMを消して最後の動画を明るく")
        self.assertEqual((self.studio.movie.music,[c.brightness for c in self.studio.movie.clips]),("",[20,20,25]))

    def test_two_targets_that_cannot_be_told_apart_change_nothing(self):
        for text in ("明るくして、最後の動画は暗く","全部の音を消して、最後の動画を暗く","この動画を明るくして最後のシーンは暗く",
                     "最初の動画を明るくして、ほかの動画は暗く","明るくして、最後の動画も","この動画を明るくして最後の動画の1秒から2秒を暗く",
                     "この動画を明るくしつつ最後の動画は暗く","最初の動画を明るくしながら最後の動画を暗く",
                     "この動画の最初のシーンを明るくして、最後の動画を暗くして","この動画を明るくして、最後の動画も同じようにして","この動画は暗いので最初の動画も明るくして"):
            with self.subTest(text):
                self.choose_middle()
                self.assertIn("番号で 1 つずつ",self.error(text))

    def test_unread_request_of_a_named_clip_is_told(self):
        self.choose_middle()
        self.assertIn("1番への指示を読み取れなかった",self.error("最初の動画をいい感じにして最後の動画を明るく"))

    def test_first_and_last_clip_words_are_read_without_a_particle(self):
        bright = dict(brightness=25)
        self.assert_middle_chosen((
            ("最初の動画、明るくして",{0:bright}),("最初の動画明るくして",{0:bright}),("最後の動画、もう少し明るくして",{2:dict(brightness=25)}),
            ("最初の動画、音を消して、明るくして",{0:dict(volume=0,brightness=25)}),("最初の動画に、字幕「あ」を入れて",{0:dict(caption="あ")}),
            ("最初の動画が暗い。明るくして",{0:bright}),("明るくして、最後の動画を",{2:bright}),
            ("最初の動画、いいね。この動画を明るくして",{1:bright})))

    def test_last_clip_is_cut_by_its_name_but_a_scene_is_not(self):
        before = self.choose_middle()
        self.send("最後のクリップをカット")
        self.assertEqual(self.studio.movie.clips,before[:2])
        self.choose_middle()
        self.error("最後のシーンをカット")

    def test_first_and_last_clip_words_that_do_not_tell_one_clip_change_nothing(self):
        for text in ("最後のクリップの前のクリップを明るく","最初の動画の音を消して、最後の動画の1秒から2秒を暗く","最初のクリップ以外を明るく"):
            with self.subTest(text):
                self.choose_middle()
                self.error(text)
        self.start(START,replace(START,path="b.mp4"),row=1)
        self.send("1番の前半だけ暗くして")
        self.assertIn("前半（1番）と後半（2番）",self.error("最初のクリップの音を消して"))

    def error(self, text):
        before = self.studio.movie
        with self.assertRaises(ValueError) as caught:
            studio_command(self.studio,text)
        self.assertIs(self.studio.movie,before)
        return str(caught.exception)

    def test_both_requests_in_one_text_tell_how_to_send_them(self):
        self.send("前半だけ暗くして")
        self.assertIn("1 つずつ送ってください",self.error("前半は暗く、後半は明るく"))

    def test_undo_edits_and_selection_do_not_leave_a_wrong_pair(self):
        s = self.studio
        self.send("前半だけ暗くして","元に戻す","後半だけ明るくして")
        self.assertEqual(self.parts("brightness"),[(0,2500,20),(2500,5000,25)])
        self.send("元に戻す","やり直す","前半だけ暗くして")
        self.assertEqual(self.parts("brightness"),[(0,2500,15),(2500,5000,25)])
        self.send("元に戻す","後半を暗くして")  # 2 つ目の頼みだけを戻したので、組は残っている
        self.assertEqual(self.parts("brightness"),[(0,2500,20),(2500,5000,20)])
        # 手で明るさだけを変えても、同じ組の後ろに掛かる
        first,second = s.movie.clips
        s.commit(replace(s.movie,clips=(replace(first,brightness=50),second)),0)
        self.send("後半の音を消して")
        self.assertEqual(self.parts("brightness","volume"),[(0,2500,50,80),(2500,5000,20,0)])
        # 範囲を広げた、間に入れたあとは、選んでいるクリップを分ける
        first,second = s.movie.clips
        other = replace(START,path="b.mp4")
        for clips in ((replace(first,end=3000),second),(first,other,second)):
            with self.subTest(len(clips)):
                self.start(START)
                self.send("前半だけ暗くして")
                s.commit(replace(s.movie,clips=clips),0)
                self.send("後半だけ明るくして")
                self.assertEqual(len(s.movie.clips),len(clips)+1)
                self.assertEqual(s.movie.clips[1].end,clips[0].end)
                self.assertEqual(s.movie.clips[1].brightness,clips[0].brightness+5)

    def test_another_clip_chosen_by_hand_is_split_by_itself(self):
        self.start(START,replace(START,path="b.mp4"))
        self.send("前半だけ暗くして")
        self.studio.timeline.setCurrentCell(0,2)
        self.send("後半だけ明るくして")
        self.assertEqual(self.parts("brightness"),[(0,2500,15),(2500,5000,20),(0,2500,20),(2500,5000,25)])
        self.send("前半を暗くして")
        self.assertEqual(self.parts("brightness")[2:],[(0,2500,15),(2500,5000,25)])

    def test_numbered_piece_can_be_split_again(self):
        self.send("前半だけ暗くして","1番の後半を明るくして")
        self.assertEqual(self.parts("brightness"),[(0,1250,15),(1250,2500,20),(2500,5000,20)])

    def test_same_value_does_not_split_the_clip(self):
        for text in ("前半の明るさを20に","前半の字幕を消して","後半は字幕なし","0秒から2.5秒の明るさを20に","最後の2秒の字幕を消して"):
            with self.subTest(text):
                self.start(START)
                self.assertEqual(self.send(text),"同じ設定です。")
                self.assertEqual((len(self.studio.movie.clips),self.studio.undo_stack),(1,[]))
        self.send("前半を暗くして")
        self.assertEqual(self.send("後半の明るさを20に"),"同じ設定です。")
        self.assertEqual(len(self.studio.undo_stack),1)


class SplitFadeTests(ChatCase):
    """分ける前のクリップに付いていたフェードは、分けたつなぎ目には掛からない。"""
    def filters(self, movie):
        """書き出しに渡す映像のフィルターから、クリップごとの (始めのフェード, 終わりのフェード) を返す。"""
        from unittest import mock
        from moviemaker import cutting
        seen = []
        class Stop(Exception):
            pass
        def ffmpeg(args, cancelled):
            graph = args[args.index("-filter_complex")+1]
            seen.append(("fade=in" in graph,"fade=out" in graph))
            if len(seen) == len(movie.clips):
                raise Stop
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"a.mp4"
            source.write_bytes(b"")
            movie = replace(movie,clips=tuple(replace(c,path=str(source),audio=False) for c in movie.clips))
            with mock.patch.object(cutting,"run_ffmpeg",ffmpeg), self.assertRaises(Stop):
                cutting.render(movie,Path(folder)/"out.mp4")
        return seen

    def test_seam_has_no_fade(self):
        for text,expected in (("前半だけ暗くして",[(True,False),(False,True)]),
                              ("1秒から2秒を明るくして",[(True,False),(False,False),(False,True)]),
                              ("1秒から2秒をカット",[(True,True),(True,True)])):
            with self.subTest(text):
                self.sent(text,fade=True)
                self.assertEqual(self.filters(self.studio.movie),expected)

    def test_fade_asked_after_the_split_covers_both_clips(self):
        self.sent("前半だけ暗くして")
        reply = studio_command(self.studio,"後半をフェードアウトして")
        self.assertRegex(reply,"先に分けた前半（1番、.*）と後半（2番、.*）に掛けました。")
        self.assertEqual(self.filters(self.studio.movie),[(True,False),(False,True)])
        studio_command(self.studio,"後半のフェードを外して")
        self.assertEqual(self.filters(self.studio.movie),[(False,False),(False,False)])

    def test_fades_added_after_the_split_do_not_darken_the_join(self):
        self.sent("前半だけ暗くして")
        movie = self.studio.movie
        self.assertEqual(self.filters(replace(movie,clips=tuple(replace(c,fade=True) for c in movie.clips))),[(True,False),(False,True)])

    def test_seam_is_kept_in_a_saved_project(self):
        self.sent("前半だけ暗くして",fade=True)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"a.mp4"
            source.write_bytes(b"")
            movie = replace(self.studio.movie,music="",clips=tuple(replace(c,path=str(source)) for c in self.studio.movie.clips))
            movie.save(Path(folder)/"movie.json")
            self.assertEqual([c.fade_through for c in Movie.load(Path(folder)/"movie.json").clips],[False,True])
            self.assertEqual((Path(folder)/"movie.json").read_text(encoding="utf8").count("fade_through"),1)


class MoreAmountTests(ChatCase):
    def test_times_of_the_movie_or_slower_change_the_speed(self):
        for text,speed in (("ビデオを2倍に",2.0),("ムービーを2倍に",2.0),("映画を2倍に",2.0),("0.5倍スローに",.5),("0.5倍遅く",.5)):
            with self.subTest(text):
                self.assertEqual(self.sent(text),dict(speed=speed))

    def test_size_of_something_is_not_the_speed(self):
        for text,expected in (("音の大きさを2倍に",dict(volume=160)),("音の大きさを半分に",dict(volume=40)),("音の大きさを50に",dict(volume=50))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)
        for text in ("声の大きさを2倍に","字幕の大きさを2倍に","画面の大きさを2倍に","足音の大きさを2倍に","画面の大きさ2倍","ぼかしを2倍に","ぼかしを半分に","2倍スローに"):
            with self.subTest(text):
                self.refused(text,"読み取れませんでした。何も変更していません")
        self.sent("BGMの大きさを半分に")
        self.assertEqual((self.studio.movie.level,self.studio.movie.clips),(20,self.before.clips))

    def test_speed_and_volume_in_a_list_are_both_changed(self):
        for text,expected in (("速度と音量を半分に",dict(speed=.5,volume=40)),("音量と速度を2倍に",dict(speed=2.0,volume=160)),
                              ("音量と速度を2倍速に",dict(speed=2.0,volume=160)),("再生速度と音量を上げて",dict(speed=1.25,volume=90)),
                              ("音量と字幕を消して",dict(volume=0,caption="")),("字幕と音量を消して",dict(volume=0,caption="")),
                              ("音量とフェードを消して",dict(volume=0,fade=False)),("音とノイズを消して",dict(volume=0,denoise=True)),
                              ("2倍の速度、音量を50に",dict(speed=2.0,volume=50))):
            with self.subTest(text):
                self.assertEqual(self.sent(text,caption="朝",fade="フェード" in text),expected)
                self.assertNotIn(UNDONE,self.reply)
                self.undone_at_once()
        self.refused("速度と音量を50に","倍で送ってください")
        self.sent("BGMの音量と字幕を消して",caption="朝")
        self.assertEqual((self.studio.movie.music,self.studio.movie.clips[0].volume,self.studio.movie.clips[0].caption),("",80,""))

    def test_rates_are_applied_as_written(self):
        for text,expected in (("2割明るく",dict(brightness=40)),("二割暗くして",dict(brightness=0)),("20%増しで明るく",dict(brightness=40)),
                              ("20%アップで明るく",dict(brightness=40)),("音量を2割上げて",dict(volume=100)),("音量を2割に",dict(volume=20)),
                              ("音量を20%増しに",dict(volume=100)),("音量を20%アップしてください",dict(volume=100)),("音量20%ダウン",dict(volume=60)),
                              ("音量を20%減",dict(volume=60)),("20%増しで音を大きく",dict(volume=100)),("音を20%大きく",dict(volume=100)),
                              ("明るさを20上げて明るくして",dict(brightness=40)),("明るさを10%暗く",dict(brightness=10)),
                              ("字幕「2割引き」",dict(caption="2割引き")),("字幕「20%アップ」",dict(caption="20%アップ"))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_amounts_that_do_not_agree_change_nothing(self):
        for text,words in (("20明るくして10暗くして","2 つ以上"),("10暗くして明るくして","2 つ以上"),("明るさを20上げて10暗くして","2 つ以上"),
                           ("-20%明るく","「-20%明るく」"),("マイナス20明るく","「マイナス20明るく」"),("音量を-20上げて","決められません")):
            with self.subTest(text):
                self.refused(text,words)


class MoreLeftoverTests(ChatCase):
    def test_kept_items_are_not_told_as_undone(self):
        for text,expected in (("字幕は残して明るくして",dict(brightness=25)),("BGMは残して音を消して",dict(volume=0)),
                              ("音を消して字幕は残して",dict(volume=0)),("字幕を残しておいて明るくして",dict(brightness=25))):
            with self.subTest(text):
                self.assertEqual(self.sent(text,caption="朝"),expected)
                self.assertNotIn(UNDONE,self.reply)

    def test_requests_that_the_chat_cannot_do_are_told(self):
        for text,undone in (("明るくして逆再生して","「逆再生して」"),("明るくしてクロップして","「クロップして」"),("明るくして分割して","「分割して」"),
                            ("明るくして動画を分割して","「動画を分割して」"),("明るくして3秒以降をカットして","「3秒以降をカットして」"),
                            ("明るくして声を大きくして","「声を大きくして」"),("明るくして倍速にして","「倍速にして」"),
                            ("明るくして字幕を黄色にして大きくして","「大きくして」"),("明るくして字幕を黄色にして上にして","「上にして」")):
            with self.subTest(text):
                self.assertEqual(self.sent(text)["brightness"],25)
                self.assertIn(undone,self.reply.partition(UNDONE)[2])

    def test_no_leftover_is_told_for_requests_that_were_done(self):
        for text in ("ラスト1秒カット","頭の1秒カットして明るくして","2秒で分割して明るくして","字幕を黄色にして音を大きくして",
                     "字幕を上にして黄色にして","字幕の「朝」を「夜」に変えて黄色にして","声が小さいので音を大きくして明るくして","明るくして2倍速にして"):
            with self.subTest(text):
                self.sent(text,caption="朝")
                self.assertNotIn(UNDONE,self.reply)


class BareCaptionTests(ChatCase):
    def test_new_caption_without_quotes_changes_nothing(self):
        for text in ("字幕の「朝」を夜に変えて","「朝」を夜に変更して明るくして","「朝」の字幕を夜に変えて","「朝」を夜にして"):
            with self.subTest(text):
                self.refused(text,"「朝」を「夜」に変えて",caption="朝")

    def test_looks_and_places_are_read_as_before(self):
        for text,expected in (("字幕の「朝」を黄色に変えて",dict(color="黄")),("「夜」を字幕にして",dict(caption="夜")),
                              ("「夜」に変えて",dict(caption="夜")),("「夜」を字幕に変えて",dict(caption="夜"))):
            with self.subTest(text):
                self.assertEqual(self.sent(text,caption="朝"),expected)


class UnclosedQuoteTests(ChatCase):
    def test_thousands_of_unclosed_quotes_do_not_freeze_the_chat(self):
        for text in ("「"*20000+"明るく","「あ"*20000+"明るく","「"*20000+"」明るく","「朝」"+"「"*20000+"明るく"):
            with self.subTest(text[:4]):
                began = time.process_time()
                self.assertEqual(self.sent(text)["brightness"],25)
                self.assertLess(time.process_time()-began,1)

    def test_long_lists_of_requests_are_answered_quickly(self):
        began = time.process_time()
        leftover_note("猫を追加して"*330)
        leftover_note("猫を"*20000+"2倍")
        self.assertLess(time.process_time()-began,2)


if __name__ == "__main__":
    unittest.main()
