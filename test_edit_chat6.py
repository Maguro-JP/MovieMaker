"""動画編集のチャットで、頼みと違う編集をしないこと（様子や打ち消しの文、並べた頼み）と、止める言い方を確かめる。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from PySide6.QtCore import QProcess
from moviemaker.chat import story_command, studio_command
from moviemaker.chat_commands import asks_stop, edit_movie, edit_reading, takes_back
from moviemaker.cutting import Clip, Movie
from test_edit_chat5 import START, StudioChatCase as _StudioChatCase


class ReadingTests(_StudioChatCase):
    def sent(self,text,**start):
        self.reset()
        s = self.studio
        s.commit(Movie((replace(START,**start),),music="b.mp3",level=30),0)
        studio_command(s,text)
        clip = s.movie.clips[0]
        changed = {key:getattr(clip,key) for key in ("brightness","volume","saturation","contrast","speed")
                   if getattr(clip,key) != getattr(START,key)}
        return changed | ({"bgm":s.movie.level} if s.movie.level != 30 else {})

    def check(self,cases):
        for text,expected in cases:
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def left_alone(self,*texts):
        for text in texts:
            with self.subTest(text), self.assertRaisesRegex(ValueError,"^(?:変更できませんでした|BGM だけの速さ)"):
                self.sent(text)

    def test_stopping_slow_motion_returns_to_the_normal_speed(self):
        for text in ("スロー再生をやめて","スロー再生はやめて","スロー再生を解除して","スロー再生なし","スローモーション、やめて","ゆっくり再生をやめて"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),{})
                self.assertEqual(self.sent(text,speed=.5),{})

    def test_slow_as_a_name_or_an_impression_is_not_a_request(self):
        self.check((("スロー再生のところを明るくして",dict(brightness=25)),("スロー再生の部分を速くして",dict(speed=1.25)),
                    ("スローに見えるので速くして",dict(speed=1.25)),("遅く見えるので速くして",dict(speed=1.25)),
                    ("スローにしたい",dict(speed=.75)),("スロー再生お願いします",dict(speed=.75)),("ゆっくり再生して",dict(speed=.75))))
        self.left_alone("スローに見える","スローにするか迷う","スローにする方法を教えて","スローにしなくていい","切り替えをスローにして","BGMをスローにして",
                        "BGMをゆっくりにして")

    def test_items_listed_with_a_little_all_change(self):
        self.check((("明るさと彩度を少し上げて",dict(brightness=30,saturation=100)),("彩度も明るさも少し上げて",dict(brightness=30,saturation=100)),
                    ("明るさと音量をもっと上げて",dict(brightness=30,volume=90)),("音量と明るさを少しだけ上げて",dict(brightness=30,volume=90)),
                    ("彩度、明るさをもう少し下げて",dict(brightness=10,saturation=80))))

    def test_the_music_and_the_sound_listed_together_both_change(self):
        self.check((("BGMと音を小さくして",dict(volume=70,bgm=20)),("BGMも音も小さくして",dict(volume=70,bgm=20)),
                    ("音とBGMを大きくして",dict(volume=90,bgm=40)),("BGMの音を小さく、動画の音を大きく",dict(volume=90,bgm=20))))
        self.reset()
        studio_command(self.studio,"字幕「BGMと音を小さく」")
        self.assertEqual(self.changed(),dict(caption="BGMと音を小さく"))

    def test_the_music_and_the_sound_said_to_be_too_much_both_go_the_asked_way(self):
        self.check((("BGMと音を大きくしすぎたので下げて",dict(volume=70,bgm=20)),("BGMと音を大きくしすぎたので戻して",dict(volume=70,bgm=20)),
                    ("BGMも音も小さくしすぎたので戻して",dict(volume=90,bgm=40)),("BGMと音を下げたのを戻して",dict(volume=90,bgm=40)),
                    ("BGMを大きくしたのを戻して",dict(bgm=20))))
        self.left_alone("BGMと音量を上げすぎた")

    def test_a_sound_named_as_a_reason_does_not_hide_the_request(self):
        self.check((("声が小さいので音を大きくして、明るくして",dict(volume=90,brightness=25)),("足音がうるさいので音を下げて、暗くして",dict(volume=70,brightness=15)),
                    ("BGMはそのままで音を大きくして明るくして",dict(volume=90,brightness=25)),("BGMを下げて、声が小さいので音を大きくして",dict(volume=90,bgm=20)),
                    ("BGMに負けないように音を大きくして",dict(volume=90))))

    def test_what_is_told_before_the_request_does_not_turn_it_around(self):
        """理由や経緯に書いた「小さくて」「スローに見える」を頼みとして読むと、頼みと逆に動く。"""
        for told in ("スローに飽きたので","ゆっくりした動きなので","スローで流れているので","スロー再生をしているので","スローに違和感があるので","ゆっくりしているので"):
            with self.subTest(told):
                self.assertEqual(self.sent(told+"速くして"),dict(speed=1.25))
        for told in ("スローにせずに","スローに変えなくていいので","スローに変えたので","ゆっくりを入れずに","スローにした部分を","ゆっくりした場面を"):
            with self.subTest(told):
                self.assertEqual(self.sent(told+"明るくして"),dict(brightness=25))
        self.check((("BGMと音が小さくて聞こえないので上げて",dict(volume=90,bgm=40)),("BGMと音が大きくてうるさいので下げて",dict(volume=70,bgm=20)),
                    ("音量を上げたけど足りないのでもっと上げて、明るくして",dict(volume=90,brightness=25)),
                    ("BGMを下げたのにまだうるさいから下げて、明るくして",dict(bgm=20,brightness=25)),("足音を消したので音を大きくして",dict(volume=90)),
                    ("声を大きくしたいので音を大きくして、明るくして",dict(volume=90,brightness=25)),("1番は声が小さいので音を上げて",dict(volume=90)),
                    ("BGMと音を大きくしすぎたので、BGMだけ下げて、明るくして",dict(bgm=20,brightness=25)),
                    ("BGMと音を大きくしすぎたので音だけ下げて",dict(volume=70)),("音量を20上げたので戻して",dict(volume=60)),("音量を上げすぎたので5下げて",dict(volume=75))))

    def test_only_the_last_reason_gives_the_item(self):
        """句の中の項目を全部引き継ぐと、小さいと言った音まで下がる。"""
        self.check((("音はいいけどBGMがうるさいので下げて",dict(bgm=20)),("音が小さくてBGMが大きいので下げて",dict(bgm=20)),
                    ("BGMが大きくて音が小さいので上げて",dict(volume=90)),("BGMはそのままで音が小さいので上げて",dict(volume=90)),
                    ("BGMを下げたけど音が小さいので上げて",dict(volume=90)),("音量を上げたけどBGMが大きいので下げて",dict(bgm=20)),
                    ("明るさを上げたけど彩度が低いので上げて",dict(saturation=100)),("彩度が高いので80にして",dict(saturation=80)),
                    ("音が小さいので2倍にして",dict(volume=160)),("音量が大きいので50にしてください",dict(volume=50)),
                    ("彩度を上げたいので20上げて",dict(saturation=110)),
                    ("音はいいけど動きが遅いので2倍にして",dict(speed=2.0)),("音がないので2倍にして",dict(speed=2.0)),
                    ("音がBGMより小さいので上げて",dict(volume=90)),("音を下げてと言われたので50にして",dict(volume=50)),
                    ("音量を下げたのに大きいのでさらに下げて",dict(volume=70)),("彩度を上げたけど足りないのでもう一段上げて",dict(saturation=100))))

    def test_requests_that_end_like_a_reason_are_kept(self):
        """「20でいいので」「したいんだけど」は、句そのものが頼み。外すと、片方だけが黙って消える。"""
        self.check((("もう少し明るくしたいんだけど、音は下げて",dict(brightness=25,volume=70)),("BGMは20でいいので明るくして",dict(bgm=20,brightness=25)),
                    ("音量は50で十分なので明るくして",dict(volume=50,brightness=25)),("BGMは10が好みなので明るくして",dict(bgm=10,brightness=25)),
                    ("BGMは下げていいので音量を上げて",dict(bgm=20,volume=90)),("無音でいいから明るくして",dict(volume=0,brightness=25)),
                    ("明るくしないといけないので音量も下げて",dict(brightness=25,volume=70)),("明るくお願いしますから音も下げて",dict(brightness=25,volume=70)),
                    ("スローにしてさっき入れた字幕を消して",dict(speed=.75)),("もっと明るくて見やすい感じにして",dict(brightness=25)),
                    ("もう少し明るくてもいいです",dict(brightness=25)),("スローにした動画がいい",dict(speed=.75))))
        for text in ("BGMはいらないので明るくして","BGMは不要なので、明るくして","BGMは消していいので明るくして","BGMを消すから明るくして"):
            with self.subTest(text):
                movie = edit_movie(Movie((Clip("a",5000,5000,True),),music="b",level=30),0,text)[0]
                self.assertEqual((movie.music,movie.clips[0].brightness),("",5))

    def edges(self,text):
        """5 秒のクリップへの頼みの結果を、区間ごとの（始まり、終わり、音量、明るさ）で返す。"""
        movie = edit_movie(Movie((Clip("a",5000,5000,True),),music="b",level=30),0,text)[0]
        return [(c.start,c.end,c.volume,c.brightness) for c in movie.clips]

    def test_the_first_or_last_seconds_are_changed_without_being_cut(self):
        """最後の2秒の音や明るさへの頼みで、動画の最後の 2 秒を切り取らない。"""
        silent = [(0,3000,100,0),(3000,5000,0,0)]
        for text in ("最後の2秒の音を消して","最後の2秒は音を消して","最後の2秒は音がうるさいので消して","最後の2秒間は無音にして","最後の2秒の音だけ消して","ラスト2秒の音を消して","音を最後の2秒だけ消して","最後の2秒を消音",
                     "最後の2秒の音を全部消して","最後の2秒の音をカットして","最後の二秒の音を消して","1番の最後の2秒の音を消して"):
            with self.subTest(text):
                self.assertEqual(self.edges(text),silent)
        for text,expected in (("最後の2秒を明るくして",[(0,3000,100,0),(3000,5000,100,5)]),("冒頭の1秒だけ暗くして",[(0,1000,100,-5),(1000,5000,100,0)]),
                              ("最後の2秒でフェードアウト",[(0,5000,100,0)])):
            with self.subTest(text):
                self.assertEqual(self.edges(text),expected)

    def test_the_first_or_last_seconds_are_still_cut_when_asked(self):
        for text in ("最後の2秒を消して","最後2秒カット","最後の2秒は要らないので消して","最後の2秒は暗いので消して","最後の2秒を削除","末尾2秒"):
            with self.subTest(text):
                self.assertEqual(self.edges(text),[(0,3000,100,0)])
        self.assertEqual(self.edges("最後の2秒をカットして明るくして"),[(0,3000,100,5)])
        for text in ("明るくして最後の2秒を消して","最後の2秒を飛ばして明るくして","最後の2秒くらい切って明るくして","最後の2秒の部分をカットして明るくして",
                     "最後の2秒がいらないので消して、明るくして","最後の2秒を短くして明るくして","最後の2秒をトリミングして明るくして","最後の2秒を取って明るくして","最後の2秒をけずって明るくして","最後の2秒を切り、明るくして","明るくして、最後の2秒ぐらいカットして","最後の2秒はもういらないので、明るくだけして","最後のクリップの最後の2秒をカットして明るくして"):
            with self.subTest(text):
                self.assertEqual(self.edges(text),[(0,3000,100,5)])
        for text in ("最初の3秒だけ残して","最初の3秒だけ切り出して","最初の3秒を残してあとは消して","最初の3秒以外を消して","最初の3秒以降を消して","最初の3秒より後を切って","最後の2秒はいりません","最後の2秒は無しで","最後の2秒なしで","最後の2秒は暗くなるので消して","最後の2秒は音がうるさいから切って","最後の2秒を切りたいです","最後の2秒は音が入ってないので消して","最後の2秒を省略して","次のクリップにつながるように最後の2秒を切って",
                     "最後の2秒は音が無いから消して","最後の2秒を映像も音も消して","ラスト2秒を切って","終わりの2秒を消して","最後の2秒を除去して","最後の2秒をけずって","最後の2秒は使わない"):
            with self.subTest(text):
                self.assertEqual(self.edges(text),[(0,3000,100,0)])
        self.assertEqual(self.edges("最初と最後の1秒を切って"),[(1000,4000,100,0)])
        self.assertEqual(self.edges("冒頭1秒と音を消して"),[(1000,5000,0,0)])
        self.assertEqual(self.edges("最後の2秒を切って音も消して"),[(0,3000,0,0)])
        two = Movie((Clip("a",5000,5000,True),)*2)
        self.assertEqual([c.start for c in edit_movie(two,0,"クリップ2の最初の1秒を切って")[0].clips],[0,1000])
        self.assertEqual([(c.start,c.end) for c in edit_movie(two,0,"1番目の最後の2秒と2番目の最初の1秒を切って")[0].clips],[(0,3000),(1000,5000)])
        self.assertEqual(self.edges("最後の1秒のフェードアウトを消して"),[(0,5000,100,0)])
        fast = Movie((replace(Clip("a",5000,5000,True),speed=2),))
        self.assertEqual(edit_movie(fast,0,"最後の1秒を切って")[0].clips[0].end,3000)  # 2 倍速の 1 秒は、元の 2 秒
        self.assertEqual(self.edges("最後の2秒だけにして"),[(3000,5000,100,0)])
        self.assertEqual(self.edges("冒頭1秒と末尾1秒をカット"),[(1000,4000,100,0)])

    def test_seconds_that_cannot_be_changed_apart_are_refused(self):
        for text in ("最後の2秒のBGMを消して","最後の2秒は音楽を下げて","音を下げて、最後の2秒を明るくして","BGMを最後の2秒だけ消して","最後の2秒の音とBGMを消して",
                     "最初の1秒を暗くして、最後の1秒を明るくして","最初の1秒と最後の1秒の音を消して","最初の1秒を逆再生して","最後の2秒の色を薄くして",
                     "最初の1秒を止めて","最初の1秒後から明るくして","最初の2秒の後を暗くして","最後の2秒をフェードアウトさせて音も消して","最初の1秒を過ぎてから始めて","最後の1秒前で切って","最後の2秒カットして全部明るくして","最後の2秒は音を残して","最初の2秒以外を暗くして","次のクリップの最後の2秒を消して","各クリップの最後の1秒をカット",
                     "最後の2秒の音を消して、1番を明るくして","最初の3秒だけにして明るくして","全部の最後の2秒を明るくして"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"何も変更していません|変更できませんでした"):
                self.edges(text)

    def test_requests_joined_by_other_words_are_both_read(self):
        self.check((("明るくするかわりに彩度を下げて",dict(brightness=25,saturation=80)),("明るくするからBGMを下げて",dict(brightness=25,bgm=20)),
                    ("スローにするなら音量も下げて",dict(speed=.75,volume=70)),("明るくしたいけど音量は下げて",dict(brightness=25,volume=70)),
                    ("明るくなった感じにして、音量を下げて",dict(brightness=25,volume=70)),("ゆっくりした感じにして",dict(speed=.75))))

    def test_ordinary_requests_are_not_dropped_beside_another_one(self):
        """読めない頼みが黙って消えると気付けない。言い方を 1 つずつ、ほかの頼みと並べて確かめる。"""
        for words in ("スローに変えて","スロー再生に変えて","スローにしといて","スロー再生をお願いします","スローに変更して","スローに切り替えて","スローにします",
                      "スローにしましょう","スローにしなきゃ","スロー再生したい","スロー再生がいい","スロー再生をかけて","スローモーションに変えて","ゆっくりに変えて",
                      "ゆっくりに見えるようにして","遅く見えるようにして","遅く感じるようにして","スローに感じるようにして","ゆっくり再生の方がいい",
                      "スロー再生を頼む","スロー再生希望"):
            with self.subTest(words):
                self.assertEqual(self.sent(words+"、明るくして"),dict(speed=.75,brightness=25))
        self.check((("彩度を上げた感じにして、音量を下げて",dict(saturation=100,volume=70)),("音量を下げた状態で明るくして",dict(volume=70,brightness=25)),
                    ("速く見えるようにして、明るくして",dict(speed=1.25,brightness=25)),("明るくなってほしいし音量も下げて",dict(brightness=25,volume=70)),
                    ("音量を上げる必要があるのと、明るくして",dict(volume=90,brightness=25)),("明るくする必要があります",dict(brightness=25)),
                    ("音量を上げたら、次に明るくして",dict(volume=90,brightness=25)),("明るさを上げたら音量を下げて",dict(brightness=30,volume=70)),
                    ("BGMを下げたら明るくして",dict(bgm=20,brightness=25))))

    def test_sounds_that_cannot_be_changed_apart_are_not_half_done(self):
        for text in ("音を大きく、でも足音は小さく","音を大きくして足音を小さくして","雨の音は大きく、車の音は小さく","音を小さく、声を大きく",
                     "音を大きくして足音を小さくして、明るくして"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"^動画の中の音"):
                self.sent(text)

    def test_words_that_deny_or_tell_do_not_move_the_value(self):
        self.left_alone("音を大きくしなくていい","音は大きくなくていい","音は小さくしたくない","音を大きくする必要はない","音を大きくしたのに聞こえない",
                        "音量を20上げたのに小さい","音量を20上げなくていい","音とBGMが大きくてうるさい","明るくて安っぽい感じになるので暗くして","音はいいけど暗いから上げて","BGMより声が小さいので上げて","スロー再生を入れたのを戻して","音量を上げなくていい","明るくしなくていい","速くしなくていい","BGMを大きくしなくていい")
        self.check((("音を下げずに明るくして",dict(brightness=25)),("音を大きくしたのを戻して",dict(volume=70)),
                    ("音を大きくしたら割れたので戻して",dict(volume=70)),("音量を10上げたのを戻して",dict(volume=70)),
                    ("明るさと彩度を上げたのを戻して",dict(brightness=10,saturation=80)),("音量を20下げなくていいから明るくして",dict(brightness=25)),
                    ("音量を少し上げたのを戻して",dict(volume=70)),("音量を上げたい",dict(volume=90)),("音量を上げた方がいい",dict(volume=90)),
                    ("音量を上げないと",dict(volume=90)),("明るくしたい",dict(brightness=25))))


class StopWordTests(_StudioChatCase):
    STOP = ("止めてください","ストップして","停止して","中止して","作成をやめて","生成を止めて","もうやめて","やめてね","やめて…","キャンセルします",
            "キャンセルしたい","キャンセルお願いします")
    BACK = ("ごめん、戻して","もとに戻して","元に戻してもらえますか")

    def test_other_ways_to_stop_and_to_undo_are_read(self):
        for text in self.STOP:
            with self.subTest(text):
                self.assertTrue(asks_stop(text))
        for text in self.BACK:
            with self.subTest(text):
                self.assertEqual((takes_back(text),asks_stop(text)),(True,False))
        for text in ("車を止めて","やめてほしくない","喧嘩をやめて","明るくして","もう一度","本を棚に戻してください"):
            with self.subTest(text):
                self.assertFalse(takes_back(text) or asks_stop(text))

    def test_the_entry_chat_does_not_start_a_movie_from_them(self):
        editor = self.studio.parent()
        for text in self.STOP+self.BACK:
            with self.subTest(text), patch.object(editor,"start_instruction") as start:
                self.assertIn("いま作成している動画は無い",editor.chat_command(text))
                start.assert_not_called()

    def test_the_entry_chat_tells_that_an_export_is_running(self):
        editor = self.studio.parent()
        self.addCleanup(setattr,editor,"job",None)
        editor.job = SimpleNamespace()
        with self.assertRaisesRegex(ValueError,"プレビューか書き出しの途中"):
            editor.chat_command("停止")

    def test_edits_named_by_everyday_words_go_to_the_editor(self):
        for text in ("スローにして","音を大きくして","音が大きすぎるので下げて","彩度を増やして","2番をスローにして","速さを上げて","ボリューム上げて",
                     "音を少し大きくして","音をもっと小さく"):
            with self.subTest(text):
                self.assertTrue(edit_reading(text))
        for text in ("ラジオの音を大きくして踊る少年","水滴が落ちる様子をスローで","スローモーションで走る犬","スローライフを楽しむ人"):
            with self.subTest(text):
                self.assertFalse(edit_reading(text))

    def test_undo_brings_back_the_last_clip_that_was_removed(self):
        s = self.studio
        for text in ("元に戻して","やめて"):
            with self.subTest(text):
                self.reset()
                s.commit(Movie(()),0)
                studio_command(s,text)
                self.assertEqual(len(s.movie.clips),1)

    def test_stop_words_stop_the_assistant_that_is_thinking(self):
        s = self.studio
        self.reset()
        for text in ("止めて","停止","ストップ"):
            with self.subTest(text):
                killed = []
                session = SimpleNamespace(process=SimpleNamespace(state=lambda:QProcess.Running,kill=lambda:killed.append(1)),
                                          stopped=False,pending=(s,s.movie,0))
                with patch.object(s,"chat_panel",SimpleNamespace(session=session,refresh=lambda:None),create=True):
                    self.assertEqual(studio_command(s,text),"")
                self.assertEqual((killed,session.stopped),([1],True))

    def test_stop_words_stop_a_short_story_job(self):
        for text in ("やめて","キャンセル","ストップ","止めて"):
            with self.subTest(text):
                stopped = []
                story = SimpleNamespace(job=object(),cancel=lambda:stopped.append(1))
                self.assertEqual(story_command(story,text),"停止を要求しました。")
                self.assertEqual(stopped,[1])


if __name__ == "__main__":
    unittest.main()
