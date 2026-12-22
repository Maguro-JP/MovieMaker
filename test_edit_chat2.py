"""動画編集のチャットの読み取り（名指しした字幕を消す頼み、番号つきの頼みが 2 つある文）。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import replace
import unittest
from moviemaker.chat_commands import edit_movie
from moviemaker.cutting import Movie, Clip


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
        result,row = edit_movie(movie,0,"字幕の「朝」を消して")
        self.assertEqual(captions(result),["夜","",""])
        self.assertEqual(row,1)
        # 番号を書いたときは、そのクリップだけを見る。
        result,row = edit_movie(movie,0,"3番の字幕の「朝」を消して")
        self.assertEqual(captions(result),["夜","朝の光",""])
        self.assertEqual(row,2)
        result,_ = edit_movie(movie,0,"字幕の「朝」を消して、明るく")
        self.assertEqual([(c.caption,c.brightness) for c in result.clips],[("夜",0),("",5),("",5)])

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


if __name__ == "__main__":
    unittest.main()
