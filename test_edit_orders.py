"""動画編集のチャットに、普通の言い方で頼んだことが、頼んだ通りに動画に掛かること。

前半は編集のデータの値で、後半は、書き出した動画の長さ・絵の色・音量で確かめる。
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import fields, replace
from pathlib import Path
from unittest.mock import patch
import re
import tempfile
import time
import unittest

from PySide6.QtCore import QUrl

from moviemaker import chat_orders
from moviemaker.chat import studio_command
from moviemaker.chat_commands import asks_preview, edit_reading, takes_back_all
from moviemaker.cutting import Clip, Movie, render
from moviemaker.desktop import Editor
from moviemaker.pipeline import ffmpeg_run
from moviemaker.studio import Studio
from test_edit_chat5 import StudioChatCase as _StudioChatCase

ONE = (Clip("m.mp4",10000,10000,True),)
TRIO = tuple(Clip(name+".mp4",4000,4000,True) for name in "abc")
_SEAM = ("fade_through","halves")


def shape(movie):
    """クリップの並びを「ファイル名 始め-終わり」と、最初の値から変えた項目で書く。"""
    rows = []
    for clip in movie.clips:
        plain = Clip(clip.path,clip.length,clip.length,clip.audio)
        changed = {f.name:getattr(clip,f.name) for f in fields(clip) if f.name not in ("start","end",*_SEAM) and getattr(clip,f.name) != getattr(plain,f.name)}
        rows.append((f"{Path(clip.path).stem} {clip.start}-{clip.end}",changed))
    return rows


class OrderCase(_StudioChatCase):
    def sent(self, text, clips=ONE, **movie):
        """clips を並べて text を送り、返事を返す。断ったときは、断りの文を返す。"""
        self.reset()
        self.studio.commit(Movie(tuple(clips),**movie),0)
        self.studio.undo_stack.clear()
        self.before = self.studio.movie
        try:
            return studio_command(self.studio,text)
        except ValueError as error:
            return str(error)

    def check(self, clips, cases, **movie):
        """cases は（頼みの文の並び, 送ったあとの形）。どの文も、動画の編集として受け取る。"""
        for texts,wanted in cases:
            for text in texts:
                with self.subTest(text):
                    reply = self.sent(text,clips,**movie)
                    self.assertEqual(shape(self.studio.movie),wanted,reply)
                    self.assertTrue(edit_reading(text))
                    self.assertEqual(len(self.studio.undo_stack),1)

    def refused(self, clips, cases):
        """cases は（頼みの文の並び, 断りに入る語）。動画を変えず、新しい動画の作成にも回さない。"""
        for texts,words in cases:
            for text in texts:
                with self.subTest(text):
                    self.assertIn(words,reply := self.sent(text,clips))
                    self.assertIn("何も変更していません",reply)
                    self.assertIs(self.studio.movie,self.before)
                    self.assertTrue(edit_reading(text))


class ClipOrderTests(OrderCase):
    def test_clips_are_removed_by_every_way_to_name_them(self):
        a,b,c = (f"{name} 0-4000" for name in "abc")
        self.check(TRIO,(
            (("2番目のクリップを消して","2つ目の場面をカットして","2場面目を削除して","真ん中の場面はいらない","二つ目のシーンを消してください"),[(a,{}),(c,{})]),
            (("最後の場面を消して","3番目いらない"),[(a,{}),(b,{})]),
            (("最初の場面を削除して",),[(b,{}),(c,{})]),
            (("1番と3番を消して","2番だけ残して"),[(b,{})]),
            (("2つ目の場面の冒頭1秒を削って",),[(a,{}),("b 1000-4000",{}),(c,{})]),
            (("2番目を消して3番目を明るくして",),[(a,{}),(c,dict(brightness=5))])))

    def test_clips_are_moved(self):
        a,b,c = (f"{name} 0-4000" for name in "abc")
        orders = {"bac":("1番と2番を入れ替えて","最初の場面と2番目の場面を入れ替えて","2番を先頭に移動して","2つ目を最初に持ってきて","2番目のクリップを1番目にして"),
                  "bca":("1番を最後に移動して","最初のクリップを一番後ろにして","2番・3番・1番の順番にして"),
                  "cba":("順番を逆にして","最初と最後の場面を入れ替えて","3番、2番、1番の順に並べ替えて"),"acb":("3番を2番の前に移動して","2つ目と3つ目の順番を入れ替えてください"),
                  "abbc":("2番を複製して","2番目の場面をもう一回繰り返して")}
        self.check(TRIO,[(texts,[(f"{name} 0-4000",{}) for name in order]) for order,texts in orders.items()])
        self.check(TRIO,(
            (("1番を2倍速にして2番と入れ替えて",),[(b,{}),(a,dict(speed=2.0)),(c,{})]),
            (("2番の音を消して先頭に移して",),[(b,dict(volume=0)),(a,{}),(c,{})])))

    def test_moves_that_cannot_be_decided_change_nothing(self):
        self.refused(TRIO,((("4番を消して","4番と1番を入れ替えて"),"4番のクリップはありません"),(("1番、2番の順に並べ替えて",),"全部書いて"),
                           (("1番と3番の間をクロスフェードにして",),"隣り合う")))
        self.refused(ONE,((("順番を逆にして",),"クリップは 1 つだけ"),(("クロスフェードでつないで",),"つなぎ目がありません")))

    def test_requests_reach_the_named_scene_and_not_the_chosen_one(self):
        def on(*rows,**changes):
            return [(f"{name} 0-4000",changes if i in rows else {}) for i,name in enumerate("abc")]
        self.check(TRIO,(
            (("2場面目を明るく","2番目の場面だけ明るくして"),on(1,brightness=5)),(("最初の場面だけ暗くして",),on(0,brightness=-5)),
            (("2場面目と3場面目を白黒にして",),on(1,2,effect="モノクロ")),(("真ん中の場面の音を消して","2番目の場面をミュートして"),on(1,volume=0)),
            (("最後の場面に「空」とテロップを入れて",),on(2,caption="空")),
            (("つなぎ目をふわっとつないで","全部クロスフェードでつないで","場面同士をクロスフェードでつないでください"),on(1,2,join="クロスフェード")),
            (("1番と2番の間をクロスフェードにして",),on(1,join="クロスフェード")),
            (("最後をフェードアウトして","フェードアウトを付けて"),on(2,fade=True,fade_side="out"))))
        self.sent("最初の場面は明るく、最後の場面は暗くして",TRIO)
        self.assertEqual([c.brightness for c in self.studio.movie.clips],[5,0,-5])


class TimeTests(OrderCase):
    def test_time_is_cut_kept_and_split(self):
        self.check(ONE,(
            (("8秒以降をカットして","8秒目から後ろを消して","8秒以降は不要です"),[("m 0-8000",{})]),
            (("3秒〜5秒のところを消して","３秒から5秒をかっとして"),[("m 0-3000",{}),("m 5000-10000",{})]),
            (("5秒に短くして","5秒で終わるようにして","5秒までにして","動画を5秒にして","長さを5秒にしてください","最初の5秒だけ使って","前半だけ残して"),[("m 0-5000",{})]),
            (("2秒から6秒までを切り出して",),[("m 2000-6000",{})]),(("後半だけにして",),[("m 5000-10000",{})]),
            (("5秒のところで分けて","真ん中で2つに分けて"),[("m 0-5000",{}),("m 5000-10000",{})]),
            (("5秒になるように早送りして",),[("m 0-10000",dict(speed=2.0))]),
            (("最初の5秒だけ使って、字幕「海」を入れて",),[("m 0-5000",dict(caption="海"))]),
            (("8秒から最後まで字幕「おわり」を出して",),[("m 0-8000",{}),("m 8000-10000",dict(caption="おわり"))])))

    def test_length_that_cannot_be_made_changes_nothing(self):
        self.refused(ONE,((("20秒にして",),"伸ばせません"),(("2秒になるように早送りして",),"0.5〜2 倍"),(("12秒で分けて",),"その中の位置")))


class LookTests(OrderCase):
    def test_everyday_words_for_speed_sound_and_color(self):
        m = "m 0-10000"
        self.check(ONE,(
            (("倍速にして","二倍速にしてくれませんか","2倍即にして"),[(m,dict(speed=2.0))]),(("早くして","テンポを上げて","動きが遅いから速くして"),[(m,dict(speed=1.25))]),
            (("音いらない","サイレントにして","音はいりません","音をオフにして","消音して"),[(m,dict(volume=0))]),
            (("色を濃くして","色合いを濃くして"),[(m,dict(saturation=110))]),(("色を薄くして",),[(m,dict(saturation=90))]),
            (("明くして","あかるくしｔ","なんか暗いんだけど"),[(m,dict(brightness=5))]),(("ものくろにして","白黒映画みたいにして","色をなくして"),[(m,dict(effect="モノクロ"))]),
            (("左右を逆にして","鏡みたいに反転して"),[(m,dict(turn="左右反転"))]),
            (("フェードインだけ付けて",),[(m,dict(fade=True,fade_side="in"))]),(("最後だけフェードアウトして","最後は暗くなって終わるようにして"),[(m,dict(fade=True,fade_side="out"))]),
            (("フェードイン・アウトを入れて","始めと終わりにフェードを付けて"),[(m,dict(fade=True))])))

    def test_captions_take_words_size_place_and_color(self):
        m,had = "m 0-10000",(replace(ONE[0],caption="朝"),)
        self.check(ONE,(
            (("こんにちはという字幕を付けて","『こんにちは』って文字を入れて","字幕を入れて：こんにちは","字幕：こんにちは","字幕でこんにちはって入れて","じまく「こんにちは」を入れて"),[(m,dict(caption="こんにちは"))]),
            (("上に黄色で字幕「海」を入れて","字幕「海」を黄色で上に出して"),[(m,dict(caption="海",position="上",color="黄"))]),
            (("大きめの字幕「海」を入れて","字幕「海」を大きく入れて"),[(m,dict(caption="海",font=52))])))
        self.check(had,(
            (("テロップ消して","文字を消して"),[(m,{})]),(("字幕を大きくして","文字が小さいから大きくして"),[(m,dict(caption="朝",font=52))]),
            (("テロップの文字サイズを小さくして",),[(m,dict(caption="朝",font=32))]),(("字幕の大きさを60にして",),[(m,dict(caption="朝",font=60))]),
            (("「朝」じゃなくて「夕方」にして","字幕の文を「夕方」に変えて"),[(m,dict(caption="夕方"))]),(("字幕を一番上に",),[(m,dict(caption="朝",position="上"))]),
            (("字幕を真ん中にして",),[(m,dict(caption="朝",position="中央"))]),(("文字を黄色くして","テロップを黄色に"),[(m,dict(caption="朝",color="黄"))]),
            (("字幕を大きくして黄色にして",),[(m,dict(caption="朝",font=52,color="黄"))])))
        self.refused(had,((("字幕を赤にして","文字を青くして"),"白・黄・水色・桃"),(("字幕の大きさを200にして",),"16〜96")))
        self.refused(ONE,((("字幕を大きくして","テロップを上に","2番の字幕を大きくして"[3:]),"字幕が入っていません"),))

    def test_caption_size_stops_at_the_limit_instead_of_failing_the_export(self):
        self.sent("字幕を大きくして",(replace(ONE[0],caption="朝",font=90),))
        self.assertEqual(self.studio.movie.clips[0].font,96)
        self.assertIn("これより大きくできません",self.sent("字幕を大きくして",(replace(ONE[0],caption="朝",font=96),)))

    def test_the_picture_size_and_the_rate(self):
        for texts,size in ((("縦長にして","スマホ用に縦にして","スマホで見やすい縦にして","インスタのストーリー用に縦にして","TikTok用の縦型にして","9:16にして","ショート動画用にして"),"縦  720 × 1280"),
                           (("正方形にして","1:1にして"),"正方形  1080 × 1080"),(("フルHDにして","1920x1080にして","1080pにして"),"横  1920 × 1080")):
            for text in texts:
                with self.subTest(text):
                    self.assertIn("画面の大きさ",self.sent(text))
                    self.assertEqual(self.studio.movie,replace(self.before,size=size))
                    self.assertTrue(edit_reading(text))
        self.sent("縦にして",size="横  1920 × 1080")
        self.assertEqual(self.studio.movie.size,"縦  1080 × 1920")
        for text in ("60fpsにして","フレームレートを60にして"):
            self.sent(text)
            self.assertEqual(self.studio.movie,replace(self.before,fps=60))
        self.sent("縦長にして字幕「海」を入れて")
        self.assertEqual((self.studio.movie.size,self.studio.movie.clips[0].caption),("縦  720 × 1280","海"))
        self.refused(ONE,((("4Kにして","640x480にして"),"その大きさ"),(("15fpsにして",),"fps は")))

    def test_what_the_editor_cannot_do_is_told_with_another_way(self):
        self.refused(ONE,((("逆再生にして","巻き戻しみたいに逆から再生して"),"逆再生"),(("だんだん拡大して","ゆっくりズームインして","5倍に拡大して","縮小して"),"拡大"),
                          (("上下を切り抜いて","人物だけ切り抜いて"),"切り抜き"),(("45度回転して",),"90 度ずつ"),(("緑っぽくして","紫っぽい色にして"),"色")))

    def test_loud_music_is_answered_with_a_proposal(self):
        reply = self.sent("音楽がうるさい",music="song.wav",level=40)
        self.assertIn("「BGMを下げて」を提案",reply)
        self.assertIs(self.studio.movie,self.before)
        studio_command(self.studio,"それで")
        self.assertLess(self.studio.movie.level,40)
        self.assertEqual(self.studio.movie.clips,ONE)


class TakeBackTests(OrderCase):
    def test_all_changes_are_taken_back_at_once_and_can_be_done_again(self):
        for text in ("全部元に戻して","最初の状態に戻して","編集を全部取り消して"):
            with self.subTest(text):
                self.sent("2倍速にして")
                studio_command(self.studio,"字幕「朝」")
                edited = self.studio.movie
                self.assertIn("2 つ",studio_command(self.studio,text))
                self.assertEqual(self.studio.movie,self.before)
                studio_command(self.studio,"やり直して")
                studio_command(self.studio,"やり直して")
                self.assertEqual(self.studio.movie,edited)
        for text in ("元に戻して","取り消して","戻して","補正をリセット","明るさを元に戻して"):
            self.assertFalse(takes_back_all(text),text)

    def test_one_order_is_taken_back_at_once(self):
        self.sent("順番を逆にして2番を白黒にして",TRIO)
        self.assertEqual(shape(self.studio.movie),[("c 0-4000",{}),("b 0-4000",dict(effect="モノクロ")),("a 0-4000",{})])
        studio_command(self.studio,"元に戻す")
        self.assertEqual(self.studio.movie,self.before)

    def test_asking_to_see_the_result(self):
        for text in ("再生して","プレビューして","プレビュー見せて","もう一回再生して","動画を再生してみて","プレビューお願いします"):
            self.assertTrue(asks_preview(text),text)
        for text in ("再生ボタンを押す手","再生速度を上げて","逆再生して"):
            self.assertFalse(asks_preview(text),text)


class SceneTests(OrderCase):
    """場面をつないで 1 本にした動画（12 秒、4 秒ずつ）。"""
    WHOLE = (Clip("w.mp4",12000,12000,True),)

    def ask(self, text, scenes=(4,4,4)):
        self.studio.scene_seconds = scenes
        self.addCleanup(setattr,self.studio,"scene_seconds",())
        return self.sent(text,self.WHOLE)

    def test_a_scene_in_one_file_is_found_by_its_seconds(self):
        a,b,c = "w 0-4000","w 4000-8000","w 8000-12000"
        for texts,wanted in ((("2番目の場面を消して","2場面目をカットして"),[(a,{}),(c,{})]),(("1番と2番を入れ替えて",),[(b,{}),(a,{}),(c,{})]),
                             (("2番目の場面だけ明るくして",),[(a,{}),(b,dict(brightness=5)),(c,{})]),
                             (("最後の場面を白黒にして",),[(a,{}),(b,{}),(c,dict(effect="モノクロ"))]),
                             (("全体を明るくして",),[("w 0-12000",dict(brightness=5))])):
            for text in texts:
                with self.subTest(text):
                    self.ask(text)
                    self.assertEqual(shape(self.studio.movie),wanted)
                    studio_command(self.studio,"元に戻す")
                    self.assertEqual(self.studio.movie,self.before)

    def test_seconds_that_do_not_fit_the_file_do_not_split_it(self):
        self.assertIn("2番のクリップはありません",self.ask("2番目の場面を消して",(4,4)))
        self.assertIs(self.studio.movie,self.before)

    def test_the_entry_hands_over_the_seconds(self):
        editor = self.studio.parent()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"w.mp4"
            path.write_bytes(b"")
            editor.last_video = str(path)
            opened = []
            with patch.object(Editor,"_scenes_made",return_value=[("猫",4),("犬",5)]), patch.object(Studio,"add_paths"), \
                    patch.object(Studio,"exec",lambda dialog: opened.append(dialog.scene_seconds)):
                editor.open_studio(paths=[str(path)])
                editor.open_studio(paths=[str(path)+"x"])
        self.assertEqual(opened,[[4,5],()])


class ReadingTests(unittest.TestCase):
    def test_pictures_and_unclear_words_are_not_orders(self):
        for text in ("ズームする望遠鏡","縦長の窓から差す光","正方形の箱を開ける猫","回転する地球","逆再生する滝","2番目に走る犬","最後の場面で泣く少女","文字を書く少女",
                     "音楽を聞く少女","順番を待つ列","モノクロの映像","場面を分けて","「明るく」","最後を明るく","60fpsの映像","音を消す","夕焼けっぽい空の下を歩く猫",
                     "拡大鏡で虫を見る子供","青っぽい部屋","全部明るくして、3番は除いて","最初の動画は飛ばして、明るくして","暗すぎるので明るくして、3番を暗くして"):
            with self.subTest(text):
                self.assertIsNone(chat_orders.read(text))

    def test_long_text_is_decided_quickly(self):
        for text in ("閉じていない「"*20000,"最初の"*60,"3番、"*60,"1"*200,"フェードイン"*30,"(((("*40):
            begin = time.perf_counter()
            chat_orders.read(text)
            edit_reading(text)
            self.assertLess(time.perf_counter()-begin,1,text[:20])


class UndoableTests(OrderCase):
    def test_what_the_editor_lacks_is_told_in_the_chat(self):
        """「変更できませんでした」だけでは、できないことなのか、言い方が悪いのかが分からない。"""
        for text,part in (("手ブレを直して","手ブレを直す機能はありません"),("2番と3番の間に別の動画を入れて","＋ 素材を追加"),("いらないところ省いて","番号か秒で")):
            with self.subTest(text):
                self.assertIn(part,self.sent(text,TRIO))
                self.assertEqual(self.studio.movie,self.before)

    def test_a_word_about_the_joints_does_not_open_the_window_to_make_a_movie(self):
        with patch.object(self.studio,"motion") as motion:
            self.assertIn("ふわっと",self.sent("つなぎ目が不自然",TRIO))
            motion.assert_not_called()

    def test_common_words_are_read_as_the_nearest_edit(self):
        self.sent("もう少しメリハリつけて")
        self.assertGreater(self.studio.movie.clips[0].contrast,100)
        self.sent("声だけ残して",music="a.mp3")
        self.assertEqual(self.studio.movie.music,"")
        self.assertIn("音楽を選ぶ",self.sent("曲を別のに変えて"))
        self.sent("色味を暖かくして")
        self.assertEqual(self.studio.movie.clips[0].effect,"暖かい色")

    def test_letters_too_large_or_small_are_resized(self):
        clip = Clip("a.mp4",2000,2000,True,caption="春")
        self.sent("文字がでかすぎる",[clip])
        self.assertLess(self.studio.movie.clips[0].font,clip.font)
        self.sent("字幕が小さくて読めない",[clip])
        self.assertGreater(self.studio.movie.clips[0].font,clip.font)

    def test_a_size_for_a_short_movie_site_is_tall(self):
        self.sent("TikTokサイズに")
        self.assertEqual(self.studio.movie.size,"縦  720 × 1280")


class ExportedTests(OrderCase):
    """チャットの頼みを掛けた動画を ffmpeg で書き出し、長さ・色・音量を測る。"""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # Windows では、再生の部品が動画を手放すのが少し遅れ、片付けだけが断られることがある
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.clips = []
        for name,color in (("a","red"),("b","lime"),("c","blue")):
            path = cls.folder/(name+".mp4")
            ffmpeg_run(["-v","error","-f","lavfi","-i",f"color={color}:s=160x90:r=30:d=2","-f","lavfi","-i","sine=440:d=2",
                            "-pix_fmt","yuv420p","-shortest",str(path)],check=True)
            cls.clips.append(Clip(str(path),2000,2000,True))

    def setUp(self):
        super().setUp()
        for player in (self.studio.player,self.studio.other):
            self.addCleanup(player.setSource,QUrl())  # 編集画面を閉じたときと同じに、動画のファイルを手放す

    def made(self, text, clips=None, **movie):
        """text を掛けて書き出した動画のパス。"""
        reply = self.sent(text,clips or self.clips[:1],**movie)
        self.assertNotEqual(self.studio.movie,self.before,reply)
        out = self.folder/f"out{len(list(self.folder.glob('out*')))}.mp4"
        render(self.studio.movie,str(out))
        return out

    def seconds(self, path):
        told = ffmpeg_run(["-i",str(path),"-map","0:v","-f","null","-"],capture_output=True,text=True).stderr
        h,m,s = re.findall(r"time=(\d+):(\d+):([\d.]+)",told)[-1]
        return int(h)*3600+int(m)*60+float(s)

    def color(self, path, at, crop=""):
        """at 秒のコマの、平均の色。crop は ffmpeg の切り抜き。"""
        done = ffmpeg_run(["-v","error","-ss",str(at),"-i",str(path),"-frames:v","1","-vf",(crop+"," if crop else "")+"scale=1:1:flags=area",
                               "-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True,check=True)
        return tuple(done.stdout[:3])

    def shade(self, *args):
        """赤・緑・青のうち、いちばん強い色の名前。どれも弱ければ「黒」、差が無ければ「灰」。"""
        rgb = self.color(*args)
        return "黒" if max(rgb) < 40 else "灰" if max(rgb)-min(rgb) < 25 else "赤緑青"[rgb.index(max(rgb))]

    def loudness(self, path):
        told = ffmpeg_run(["-i",str(path),"-af","volumedetect","-f","null","-"],capture_output=True,text=True).stderr
        return float(re.search(r"mean_volume: (-?[\d.]+) dB",told)[1])

    def shades(self, path, *times):
        return "".join(self.shade(path,at) for at in times)

    def test_clips_come_out_in_the_asked_order_and_length(self):
        for text,shades,seconds in (("順番を逆にして","青緑赤",6),("2番を先頭に移動して","緑赤青",6),("最初の場面を最後に持っていって","緑青赤",6),("2番目の場面を消して","赤青",4)):
            with self.subTest(text):
                out = self.made(text,self.clips)
                self.assertAlmostEqual(self.seconds(out),seconds,delta=.15)
                self.assertEqual(self.shades(out,*(1+2*i for i in range(len(shades)))),shades)

    def test_lengths(self):
        for text,seconds in (("2倍速にして",1),("1秒にして",1),("半分の速さにして",4),("0.5秒以降をカットして",.5)):
            with self.subTest(text):
                self.assertAlmostEqual(self.seconds(self.made(text)),seconds,delta=.1)

    def test_a_scene_alone_is_changed(self):
        out = self.made("2場面目を白黒にして",self.clips)
        self.assertEqual(self.shades(out,1,3,5),"赤灰青")

    def test_fades_darken_only_the_asked_end(self):
        for text,shades in (("最後だけフェードアウトして","赤赤黒"),("フェードインだけ付けて","黒赤赤"),("フェードを付けて","黒赤黒")):
            with self.subTest(text):
                self.assertEqual(self.shades(self.made(text),0,1,1.96),shades)
        out = self.made("最後をフェードアウトして",self.clips)
        self.assertEqual(self.shades(out,0,1.9,3.9,5.96),"赤赤緑黒")

    def test_joints_are_mixed(self):
        out = self.made("場面のつなぎ目をふわっとつないで",self.clips[:2])
        self.assertLess(self.seconds(out),3.8)
        red,green,_ = self.color(out,1.82)
        self.assertGreater(min(red,green),40)

    def test_the_sound(self):
        plain = self.loudness(self.made("明るくして"))
        self.assertLess(self.loudness(self.made("音いらない")),-80)
        self.assertAlmostEqual(self.loudness(self.made("音を半分にして")),plain-6,delta=1)

    def test_captions_grow_and_move(self):
        had = [replace(self.clips[0],caption="海海海海")]
        def letters(text):
            """字の点の数を、画面の（上半分, 下半分）で返す。赤い地に白い字なので、青が強い点を数える。"""
            blue = ffmpeg_run(["-v","error","-ss","1","-i",str(self.made(text,had)),"-frames:v","1","-f","rawvideo","-pix_fmt","rgb24","-"],
                                  capture_output=True,check=True).stdout[2::3]
            half = len(blue)//2
            return tuple(sum(value > 128 for value in part) for part in (blue[:half],blue[half:]))
        small,large,upper = map(letters,("字幕の大きさを20にして","字幕の大きさを80にして","テロップを上に"))
        self.assertGreater(large[1],small[1]*2)
        self.assertGreater(small[1],0)
        self.assertGreater(upper[0],0)
        self.assertEqual((small[0],large[0],upper[1]),(0,0,0))

    def test_the_size_and_the_rate(self):
        out = self.made("縦長にして24fpsにして")
        told = ffmpeg_run(["-i",str(out)],capture_output=True,text=True).stderr
        self.assertRegex(told,r"720x1280")
        self.assertRegex(told,r"24 tbr")


if __name__ == "__main__":
    unittest.main()
