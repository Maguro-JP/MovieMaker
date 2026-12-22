"""動画編集のチャットの読み取り（名指しした字幕を消す頼み、番号つきの頼みが 2 つある文）。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import replace
import unittest
import tempfile
from pathlib import Path
from PySide6.QtCore import QSettings
from moviemaker.chat import studio_command
from moviemaker.chat_commands import edit_movie, edit_reading, has_edit_word, is_edit_request, NO_MUSIC, PICK_MUSIC
from moviemaker.cutting import Movie, Clip
from moviemaker.desktop import create_application, Editor
from moviemaker.studio import Studio


PLAIN = Clip("a.mp4",5000,5000,True)


def captions(movie):
    return [c.caption for c in movie.clips]


class NamedCaptionTests(unittest.TestCase):
    def test_removing_a_named_caption_clears_it_instead_of_writing_it(self):
        morning = replace(PLAIN,caption="朝")
        for text in ("字幕の「朝」を消して","字幕「朝」を消して","「朝」の字幕を消して","字幕の「朝」を削除",
                     "字幕の「朝」はいらない","字幕の「朝」を外して","「朝」を消して",'字幕の"朝"を消して'):
            with self.subTest(text):
                movie,row = edit_movie(Movie((morning,morning)),0,text)
                self.assertEqual(captions(movie),["","朝"])
                self.assertEqual(row,0)

    def test_named_caption_is_removed_from_the_clip_that_has_it(self):
        # 字幕はクリップごとに 1 つなので、名指しした文で、消す字幕のあるクリップが決まる。
        movie = Movie((replace(PLAIN,caption="夜"),replace(PLAIN,caption="朝の光"),replace(PLAIN,caption="朝")))
        # 同じ文の字幕があるときは、その字幕だけを消す（「朝」で「朝の光」まで消さない）。
        result,row = edit_movie(movie,0,"字幕の「朝」を消して")
        self.assertEqual(captions(result),["夜","朝の光",""])
        self.assertEqual(row,2)
        # 番号を書いたときは、そのクリップだけを見る。
        result,row = edit_movie(movie,0,"3番の字幕の「朝」を消して")
        self.assertEqual(captions(result),["夜","朝の光",""])
        self.assertEqual(row,2)
        result,_ = edit_movie(movie,0,"字幕の「朝」を消して、明るく")
        self.assertEqual([(c.caption,c.brightness) for c in result.clips],[("夜",0),("朝の光",0),("",5)])

    def test_named_caption_that_does_not_exist_changes_nothing(self):
        movie = Movie((replace(PLAIN,caption="夜"),PLAIN))
        for text in ("字幕の「朝」を消して","1番の字幕の「朝」を消して","2番の字幕の「夜」を消して","全部の字幕の「朝」を消して"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"という字幕は見つかりませんでした"):
                edit_movie(movie,0,text)

    def test_caption_text_that_looks_like_a_request_is_still_written(self):
        for text,expected in (("字幕「消して」","消して"),("字幕を「消して」に変えて","消して"),("字幕「朝」","朝"),
                              ("字幕を「朝」にして","朝"),("字幕「朝」を入れて","朝"),("字幕「朝」、フェードなし","朝")):
            with self.subTest(text):
                self.assertEqual(captions(edit_movie(Movie((PLAIN,)),0,text)[0]),[expected])


class SeveralClipsTests(unittest.TestCase):
    def setUp(self):
        self.movie = Movie((PLAIN,PLAIN,PLAIN))

    def brightness(self,text):
        movie,row = edit_movie(self.movie,0,text)
        return [c.brightness for c in movie.clips],row

    def test_two_numbered_requests_in_one_sentence_are_both_applied(self):
        for text,expected,row in (
                ("1番を明るくして2番を暗く",[5,-5,0],0),
                ("1番を明るく、2番を暗く",[5,-5,0],0),
                ("1番は明るく2番は暗く",[5,-5,0],0),
                ("2番を暗くして1番を明るく",[5,-5,0],1),
                ("1番目を明るくして3番目を暗く",[5,0,-5],0),
                ("二番目を明るくして三番目を暗く",[0,5,-5],1),
                ("1番と2番を明るく",[5,5,0],0),
                ("1番、3番を暗く",[-5,0,-5],0),
                ("2番目と3番目を明るく",[0,5,5],1),
                ("1つ目から3つ目を明るく",[5,5,5],0),
                ("1番から3番を明るく",[5,5,5],0),
                ("1番を明るくして2番も",[5,5,0],0),
                ("2番を明るく",[0,5,0],1)):
            with self.subTest(text):
                self.assertEqual(self.brightness(text),(expected,row))

    def test_each_numbered_request_reads_only_its_own_words(self):
        movie,_ = edit_movie(self.movie,0,"1番を明るくして3番をモノクロに")
        self.assertEqual([(c.brightness,c.effect) for c in movie.clips],[(5,"なし"),(0,"なし"),(0,"モノクロ")])
        movie,_ = edit_movie(self.movie,0,"1番の音量を50、2番の音量を20")
        self.assertEqual([c.volume for c in movie.clips],[50,20,100])
        movie,_ = edit_movie(self.movie,0,"1番に字幕「朝 2番」、2番に字幕「夜」")
        self.assertEqual(captions(movie),["朝 2番","夜",""])
        movie,_ = edit_movie(self.movie,0,"1番の冒頭1秒カットして2番を暗く")
        self.assertEqual([(c.start,c.brightness) for c in movie.clips],[(1000,0),(0,-5),(0,0)])

    def test_request_that_cannot_be_read_stops_the_whole_sentence(self):
        # 片方だけを掛けると、もう片方が捨てられたことに気付けない。
        for text,message in (("1番を明るくして2番を踊らせて","2番への指示を読み取れなかったため、何も変更していません。"),
                             ("1番を明るくして5番を暗く","5番のクリップはありません。何も変更していません。")):
            with self.subTest(text), self.assertRaises(ValueError) as caught:
                edit_movie(self.movie,0,text)
            self.assertIn(message,str(caught.exception))
        # どの番号の指示も読めない文は、今までどおり、読み取れなかった文として扱う（相談に回る）。
        with self.assertRaisesRegex(ValueError,"^変更できませんでした"):
            edit_movie(self.movie,0,"1番を2番の後ろに")


class MusicTests(unittest.TestCase):
    def setUp(self):
        self.movie = Movie((PLAIN,PLAIN),music="song.wav",level=40)

    def test_request_about_the_music_changes_the_music_not_the_clip_volume(self):
        for text,music,level in (
                ("BGMを消して","",40),
                ("bgmを消して","",40),
                ("BGMを外して","",40),
                ("BGMなし","",40),
                ("BGMをオフ","",40),
                ("BGMをミュート","",40),
                ("BGMはいらない","",40),
                ("音楽を消して","",40),
                ("BGMを下げて","song.wav",30),
                ("BGMを小さくして","song.wav",30),
                ("BGMをもう少し下げて","song.wav",30),
                ("BGMの音量を下げて","song.wav",30),
                ("音楽を小さく","song.wav",30),
                ("BGMを上げて","song.wav",50),
                ("BGMを20下げて","song.wav",20),
                ("BGMの音量を半分に","song.wav",20),
                ("BGMを半分に","song.wav",20),
                ("BGMを2倍","song.wav",80),
                ("BGMの音量を15に","song.wav",15),
                ("BGM音量70%","song.wav",70)):
            with self.subTest(text):
                movie,row = edit_movie(self.movie,1,text)
                self.assertEqual((movie.music,movie.level),(music,level))
                self.assertEqual(movie.clips,self.movie.clips)
                self.assertEqual(row,1)

    def test_other_requests_in_the_same_sentence_are_still_applied(self):
        movie,_ = edit_movie(self.movie,0,"BGMを消して明るく")
        self.assertEqual((movie.music,[c.brightness for c in movie.clips]),("",[5,0]))
        movie,_ = edit_movie(self.movie,0,"BGMを下げて、音量を上げて")
        self.assertEqual((movie.level,[c.volume for c in movie.clips]),(30,[110,100]))
        movie,_ = edit_movie(self.movie,0,"字幕「BGMを消して」")
        self.assertEqual((movie.music,movie.clips[0].caption),("song.wav","BGMを消して"))
        # クリップの音量の頼みは、今までどおりクリップに掛かる。
        movie,_ = edit_movie(self.movie,0,"音量を下げて")
        self.assertEqual((movie.level,movie.clips[0].volume),(40,90))

    def test_request_that_cannot_be_applied_changes_nothing_and_says_what_can_be_done(self):
        silent = Movie((PLAIN,))
        for text in ("BGMを消して","BGMを下げて","BGMの音量を半分に","BGMをミュート","音楽を消して"):
            with self.subTest(text), self.assertRaises(ValueError) as caught:
                edit_movie(silent,0,text)
            self.assertEqual(str(caught.exception),NO_MUSIC)
        for text in ("BGMを入れて","BGMを追加して","BGMを変えて","BGMあり"):
            with self.subTest(text), self.assertRaises(ValueError) as caught:
                edit_movie(silent,0,text)
            self.assertEqual(str(caught.exception),PICK_MUSIC)
        with self.assertRaisesRegex(ValueError,"BGM の音量は 0〜100 で指定してください。"):
            edit_movie(self.movie,0,"BGMを3倍")
        # 今の様子を言う文は、頼みとして読まない。
        with self.assertRaisesRegex(ValueError,"^変更できませんでした"):
            edit_movie(self.movie,0,"BGMが大きい")

    def test_entrance_reads_a_request_about_the_music_as_an_edit(self):
        for text in ("BGMを消して","BGMを下げて","BGMの音量を半分に","ＢＧＭを消して","bgmを消して","BGMを小さくして",
                     "BGMをもう少し下げてください","音楽を消して","音楽を下げて","BGMなし"):
            with self.subTest(edit=text):
                self.assertEqual(edit_reading(text),"exact")
        for text in ("BGMが流れるカフェ","静かなBGMが流れるバーのカウンター","音楽に合わせて踊る少女","音楽を消して眠る子ども",
                     "BGMを消して静まり返る店内","ラジオの音楽を下げて窓の外を見る老人","音楽が大きくなるにつれて盛り上がる会場",
                     "明るい音楽","静かなBGM","暗い森のBGM","音楽が流れる","BGMが小さく流れる本屋","音楽を流して","カフェのBGM"):
            with self.subTest(scene=text):
                self.assertFalse(is_edit_request(text))
                # 情景の文に、前の動画の直し方の案内を出さない。
                self.assertFalse(has_edit_word(text))


class MusicReplyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def test_reply_names_the_music_setting_and_the_panel_follows(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        settings = QSettings(str(Path(temp.name)/"app.ini"),QSettings.IniFormat)
        editor = Editor(settings)
        self.addCleanup(editor.deleteLater)
        s = Studio(settings,editor)
        self.addCleanup(s.deleteLater)
        s.commit(Movie((PLAIN,PLAIN),music=str(Path(temp.name)/"song.wav"),level=40),0)
        self.assertEqual(studio_command(s,"BGMを下げて"),"BGM 音量 30%")
        self.assertEqual((s.movie.level,s.level.value(),s.movie.clips[0].volume),(30,30,100))
        self.assertEqual(studio_command(s,"BGMを消して、1番を明るく"),"BGM なし\n1番  明るさ 5%")
        self.assertEqual((s.movie.music,s.track.text()),("","未選択"))
        with self.assertRaises(ValueError) as caught:
            studio_command(s,"BGMを下げて")
        self.assertEqual(str(caught.exception),NO_MUSIC)
        self.assertEqual(s.movie.clips[0].volume,100)
        studio_command(s,"元に戻す")
        self.assertTrue(s.movie.music.endswith("song.wav"))
        # 全角で書いた文と、空白の入った文も、同じに読む。
        self.assertEqual(studio_command(s,"ＢＧＭ の音量を 半分に"),"BGM 音量 15%")


class RequestPartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        settings = QSettings(str(Path(temp.name)/"app.ini"),QSettings.IniFormat)
        editor = Editor(settings)
        self.addCleanup(editor.deleteLater)
        self.studio = Studio(settings,editor)
        self.addCleanup(self.studio.deleteLater)
        self.start = replace(PLAIN,brightness=20,volume=80,saturation=90)

    def sent(self,text):
        """最初の状態に戻してから文を送り、1 番のクリップの変わった所を返す。"""
        s = self.studio
        s.commit(Movie((self.start,self.start)),0)
        s.commit(Movie((self.start,)),0)
        s.last_adjustment = None
        studio_command(s,text)
        clip = s.movie.clips[0]
        return {key:getattr(clip,key) for key in ("brightness","volume","saturation","contrast","speed","effect","start","caption")
                if getattr(clip,key) != getattr(self.start,key)}

    def test_request_with_a_reason_or_a_polite_question_is_read_by_its_request(self):
        for text,expected in (
                ("速すぎるからゆっくりにして",dict(speed=.75)),
                ("暗すぎるので明るくして",dict(brightness=25)),
                ("明るすぎるので暗くして",dict(brightness=15)),
                ("明るくて見づらいので暗くして",dict(brightness=15)),
                ("暗くて見えないから明るくして",dict(brightness=25)),
                ("遅すぎるから速くして",dict(speed=1.25)),
                ("音量が大きすぎるから下げて",dict(volume=70)),
                ("うるさすぎるので音量を下げて",dict(volume=70)),
                ("暗くしてもらうことってできますか",dict(brightness=15)),
                ("明るくできますか",dict(brightness=25)),
                ("明るくできますか?",dict(brightness=25)),
                ("明るくできる?",dict(brightness=25)),
                ("もっと明るくできない?",dict(brightness=25)),
                ("明るくしてもらえますか?",dict(brightness=25)),
                ("明るくしてくれる?",dict(brightness=25)),
                ("字幕を消すことってできますか",{}),
                ("冒頭1秒カットできますか",dict(start=1000)),
                ("音量を下げることはできますか",dict(volume=70)),
                ("モノクロにできますか?",dict(effect="モノクロ")),
                ("ゆっくりにして",dict(speed=.75)),
                ("明るさも彩度も上げて",dict(brightness=30,saturation=100)),
                ("明るさと彩度を下げて",dict(brightness=10,saturation=80)),
                ("明るさも彩度も5上げて",dict(brightness=25,saturation=95)),
                ("彩度もコントラストも音量も上げて",dict(saturation=100,contrast=110,volume=90)),
                ("明るくして、ついでに音量も上げて",dict(brightness=25,volume=90)),
                ("暗くして、彩度も下げて",dict(brightness=15,saturation=80)),
                ("字幕「明るくできますか?」",dict(caption="明るくできますか?"))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_sentence_without_a_request_is_still_left_to_the_assistant(self):
        for text in ("明るくしすぎた","暗すぎる","速すぎる","暗くて見づらい","明るすぎない?","どうすれば明るくなりますか",
                     "どうしたら明るくできますか","モノクロって何?","字幕は「朝」でいい?","書き出しできる?","ゆっくりになった",
                     "ゆっくりすぎる","音が大きすぎる","スローすぎる","音を大きくしすぎた","足音が大きすぎるので下げて"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"^変更できませんでした"):
                self.sent(text)
            self.assertEqual(self.studio.movie.clips,(self.start,))


if __name__ == "__main__":
    unittest.main()
