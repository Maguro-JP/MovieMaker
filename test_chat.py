import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PySide6.QtCore import QSettings
from moviemaker.desktop import create_application, Editor
from moviemaker.studio import Studio
from moviemaker.story_view import StoryView
from moviemaker.chat import studio_command, story_command
from moviemaker.chat_commands import acting, edit_movie
from moviemaker.cutting import Movie, Clip, source_format
from moviemaker.motion_plan import MotionPlan


class ChatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.settings = QSettings(str(self.root/"app.ini"),QSettings.IniFormat)
        self.editor = Editor(self.settings)
        self.addCleanup(self.editor.deleteLater)

    def test_follow_up(self):
        original = MotionPlan("a",(1,2,3,4),1,False,4,True,breeze=75)
        a = acting(original,"風だけ弱く")
        b = acting(a,"右を見て、微笑んで、5秒")
        self.assertEqual((b.breeze,b.direction,b.smile,b.seconds),(60,-1,True,5))
        self.assertEqual(original.breeze,75)
        with self.assertRaises(ValueError):
            acting(b,"8秒")

    def test_batch(self):
        c = Clip("a.mp4",5000,5000,True)
        m = Movie((c,c))
        m,row = edit_movie(m,0,"2番目を1.5倍、音量70%、冒頭1秒カット")
        self.assertEqual(row,1)
        self.assertEqual(m.clips[0],c)
        self.assertEqual(m.clips[1].volume,70)
        with self.assertRaises(ValueError):
            edit_movie(m,0,"全体を末尾4秒カット")
        self.assertEqual(m.clips[0],c)
        self.assertEqual(len(edit_movie(m,1,"2秒で分割")[0].clips),3)

    def test_chat_ui(self):
        s = Studio(self.settings,self.editor)
        self.addCleanup(s.deleteLater)
        s.add_paths(["examples/idle/03-fox.png"])
        s.open_chat()
        for text in ("明るさ+10%、彩度115%、ノイズ軽減","もっと明るく","字幕「夜の 2番目」"):
            s.chat_panel.input.setPlainText(text)
            s.chat_panel.send()
        self.assertEqual((s.current().brightness,s.current().saturation,s.current().denoise),(15,115,True))
        self.assertEqual(s.current().caption,"夜の 2番目")
        self.assertIn("夜の 2番目",self.editor.chat.log.toPlainText())
        s.movie.save(self.root/"saved.json")
        self.assertEqual(Movie.load(self.root/"saved.json"),s.movie)
        studio_command(s,"元に戻す")
        self.assertEqual(s.current().caption,"")
        studio_command(s,"やり直す")
        self.assertEqual(s.current().caption,"夜の 2番目")

    def test_story(self):
        s = StoryView(self.editor)
        self.addCleanup(s.deleteLater)
        story_command(s,"場面追加 海を眺める")
        story_command(s,"1場面目の台詞を「行こう」に、4秒")
        self.assertEqual(s.snapshot().shots[0].words,"行こう")

    def test_format(self):
        self.assertEqual(source_format("Video: h264 (avc1 / 0x31637661), 512x768, 24 fps"),("素材  512 × 768",24))
        self.assertEqual(source_format("Video: 1920x1080, 29.97 fps\n rotation of -90.00"),("素材  1080 × 1920",29.97))

    def test_initial_idle_instruction_routes_to_chat(self):
        field = self.editor.instructions
        field.prompt.setPlainText("待機モーション。視線は右、4秒")
        with patch.object(self.editor,"open_idle") as opened:
            field.choose_output()
            opened.assert_called_once_with(field.prompt.toPlainText(),"")
        self.assertIs(self.editor.edit_tabs.currentWidget(),self.editor.chat)

    def test_real_video_chat_export(self):
        import hashlib
        import shutil
        import subprocess
        from moviemaker.cutting import render,probe
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg is required for the fixture")
        source = self.root/"source.mp4"
        subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=gray:s=320x240:r=24",
                        "-t","2",str(source)],check=True)
        original = hashlib.sha256(source.read_bytes()).digest()
        s = Studio(self.settings,self.editor)
        self.addCleanup(s.deleteLater)
        s.add_paths([str(source)])
        s.open_chat()
        for text in ("冒頭0.5秒カット","少し明るく","もう少し","字幕「テスト」"):
            s.chat_panel.input.setPlainText(text)
            s.chat_panel.send()
        out = self.root/"out.mp4"
        render(s.movie,out)
        result = probe(out)
        self.assertEqual((result.source_size,result.source_fps),("素材  320 × 240",24))
        self.assertAlmostEqual(result.duration,1.5,delta=.042)
        self.assertEqual(original,hashlib.sha256(source.read_bytes()).digest())

        def luma(path):
            data = subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-vf",
                "crop=80:60:0:0,format=gray","-frames:v","1","-f","rawvideo","-"])
            return sum(data)/len(data)
        self.assertGreater(luma(out),luma(source)+15)

    def test_range(self):
        movie = Movie((Clip("test.mp4",5000,5000,True),))
        changed,row = edit_movie(movie,0,"1秒から3秒だけ字幕「おかえり」")
        self.assertEqual(row,1)
        self.assertEqual([(c.start,c.end,c.caption) for c in changed.clips],
                         [(0,1000,""),(1000,3000,"おかえり"),(3000,5000,"")])
        cut,_ = edit_movie(movie,0,"1〜3秒カット")
        self.assertEqual([c.duration for c in cut.clips],[1,2])
        with self.assertRaises(ValueError):
            edit_movie(movie,0,"1秒から8秒だけ明るく")

    def test_proposal(self):
        from moviemaker.chat import propose
        s = Studio(self.settings,self.editor)
        self.addCleanup(s.deleteLater)
        s.add_paths(["examples/idle/03-fox.png"])
        s.show()
        original = s.movie
        propose(s,original,0,'{"edit":"明るさ+5%"}')
        self.assertIs(s.movie,original)
        studio_command(s,"それで")
        self.assertEqual(s.current().brightness,5)
        studio_command(s,"元に戻す")
        self.assertIs(s.movie,original)
        with self.assertRaises(ValueError):
            propose(s,original,0,'{"edit":"書き出し"}')
        propose(s,original,0,'{"edit":"彩度85%"}')
        s.fields["brightness"].setValue(3)
        with self.assertRaises(ValueError):
            studio_command(s,"それで")

    def test_problem_description_is_not_an_instruction_to_darken(self):
        s = Studio(self.settings,self.editor)
        self.addCleanup(s.deleteLater)
        s.add_paths(["examples/idle/03-fox.png"])
        s.open_chat()
        with patch.object(self.editor.conversation,"ask") as ask:
            studio_command(s,"暗くて顔がよく見えないから見やすくして")
            ask.assert_called_once()
            self.assertEqual(s.current().brightness,0)
            studio_command(s,"字幕「暗くて見えない」")
            self.assertEqual(s.current().caption,"暗くて見えない")
            self.assertEqual(s.current().brightness,0)

    def test_from_sample_to_revision(self):
        from moviemaker.chat_video import sample
        self.editor._settings.setValue("video/default-folder",str(self.root))
        with patch.object(self.editor,"start_instruction") as start:
            self.editor.chat.input.setPlainText("右を見てまばたき、うなずく、風40%、3秒")
            self.editor.sample_idle()
            first = start.call_args.args[0]
            self.assertEqual(first.reference,str(sample()))
            self.assertEqual((first.plan.direction,first.plan.nod,first.seconds),(-1,True,3))
            self.editor.last_video = first.destination
            self.editor.last_illustration = first.reference
            Path(first.destination).touch()
            first.plan.save(Path(first.destination).with_suffix(".motion.json"))
            self.editor.chat_command("風だけ弱く")
            second = start.call_args.args[0]
            self.assertNotEqual(second.destination,first.destination)
            self.assertEqual(second.plan.breeze,25)
            self.assertEqual(second.plan.direction,-1)
            self.assertTrue(second.plan.nod)
            with self.assertRaises(ValueError):
                self.editor.chat_command("3秒歩いて")

    def test_scene_with_edit_words_starts_a_new_video(self):
        from moviemaker.chat_video import sample
        self.editor.last_video = str(self.root/"first.mp4")
        with patch.object(self.editor,"start_instruction") as start, \
                patch.object(self.editor,"open_studio") as studio:
            self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan"))
            for text in ("暗くなった森を猫が歩く、4秒","夕暮れの海、明るく輝く波",
                         "物語の続きで少女が走り出す","カットされたケーキが皿の上で回る"):
                with self.subTest(text=text):
                    start.reset_mock()
                    studio.reset_mock()
                    self.editor.chat_command(text)
                    studio.assert_not_called()
                    start.assert_called_once()
                    self.assertEqual(start.call_args.args[0].engine,"wan")
            self.editor.artwork = str(sample())
            for mode in ("wan22","portrait"):
                with self.subTest(mode=mode), patch.object(self.editor,"create_from_art",return_value="") as create:
                    studio.reset_mock()
                    self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData(mode))
                    self.editor.chat_command("明るく笑って、4秒")
                    studio.assert_not_called()
                    create.assert_called_once_with("明るく笑って、4秒")

    def test_edit_instruction_still_opens_the_last_video(self):
        self.editor.last_video = str(self.root/"first.mp4")
        with patch.object(self.editor,"start_instruction") as start, \
                patch.object(self.editor,"open_studio") as studio:
            self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan"))
            for text in ("もっと明るく","字幕「おはよう」","冒頭2秒をカット","コントラスト102%","続き 2秒 振り向く"):
                with self.subTest(text=text):
                    start.reset_mock()
                    studio.reset_mock()
                    self.editor.chat_command(text)
                    start.assert_not_called()
                    studio.assert_called_once_with(paths=[self.editor.last_video],chat=True,command=text)

    def test_reworded_edit_instruction_opens_the_last_video(self):
        self.editor.last_video = str(self.root/"first.mp4")
        with patch.object(self.editor,"start_instruction") as start, \
                patch.object(self.editor,"open_studio") as studio:
            self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan"))
            for text in ("明るくしてほしいです","1.5倍速で","字幕を入れて「こんにちは」","音量を上げる","続きをお願い"):
                with self.subTest(text=text):
                    start.reset_mock()
                    studio.reset_mock()
                    self.editor.chat_command(text)
                    start.assert_not_called()
                    studio.assert_called_once_with(paths=[self.editor.last_video],chat=True,command=text)

    def test_is_edit_request(self):
        from moviemaker.chat_commands import is_edit_request
        for text in ("試写","再生","編集","動画編集","書き出し","書き出して",
                     "もっと明るく","少し暗くして","少しだけ明るく","もっと明るくできますか？","暗くして","動画をもう少し明るくしてください","暗く",
                     "明るさ+5%","明るさ＋３％","音量60%","音量を60%","音量を上げて","コントラスト102%",
                     "彩度110%、ノイズ軽減","明るさ+3% 彩度110%","1.2倍速","1.5倍","2番目の音量70%、1.2倍",
                     "冒頭2秒をカット","冒頭0.5秒カット、末尾0.5秒カット","2秒で分割","1〜3秒カット",
                     "1秒から3秒だけ字幕「おかえり」","1秒から3秒だけ明るく","2番目をカット",
                     "字幕「おはよう」","字幕「海、4秒。猫が歩く」","字幕を消して","字幕を下に","字幕「朝」を黄色で下に",
                     "全体をモノクロ","セピアにして","左右反転","クロスフェード","フェードなし","無音","ミュート解除",
                     "補正をリセット","続き 2秒 振り向く","続きを生成","間を生成 1秒 歩みを止める","つなぎ 1秒",
                     "暗くて顔がよく見えないから見やすくして"):
            with self.subTest(edit=text):
                self.assertTrue(is_edit_request(text))
        for text in ("","暗くなった森を猫が歩く、4秒","夕暮れの海、明るく輝く波","物語の続きで少女が走り出す",
                     "続きの部屋へ猫が入る","続きを描いた絵本を少女が読む","カットされたケーキが皿の上で回る","ショートカットの少女が振り向く、3秒",
                     "明るく笑って手を振る、3秒","明るく笑って、4秒","つなぎの服を着た男が歩く","倍速で走る猫",
                     "字幕のない古い映画のような海","モノクロの街を男が歩く","部屋が暗くなる","画面を分割して二人が話す",
                     "看板に「字幕」と書いてある店","雪原を白い狐が走る、3秒"):
            with self.subTest(scene=text):
                self.assertFalse(is_edit_request(text))

    def test_reworded_edit_instructions_are_edits(self):
        from moviemaker.chat_commands import is_edit_request
        for text in ("彩度を上げる","明るさを下げる","音量を上げる","全体的に明るくして","やっぱり暗くして",
                     "ちょっと暗すぎるので明るくして","明るくね","字幕を入れて「こんにちは」","彩度あげて",
                     "明るくしてほしいです","明るくしたい","明るくしてね","すこし暗く","もうちょい明るく",
                     "ほんの少し明るく","全体的に明るく","1.5倍速で","全体を1.5倍速で","0.5倍速でお願いします",
                     "明るさを上げる","音量を50%に下げて","音量を上げてほしいです","BGMの音量を下げて",
                     "字幕を上に移動","字幕:「おはよう」","字幕を入れて「おはよう」","冒頭1秒と末尾1秒をカット",
                     "1番目の2秒から4秒をカット","明るくして、字幕も消して","続きをお願い","暗くて見づらい",
                     # 字幕の文は、長くても、情景の文でも、判定に使わない
                     "字幕「暗くなった森を猫が歩く、4秒」","字幕「"+"あ"*300+"」を下に",'字幕 "walking cat"',
                     "「おはよう」と字幕を入れて","「おはよう」という字幕を入れて","字幕を「おはよう」にして、少し明るく",
                     "明るくしてくれる?","明るくなるように","暗くしすぎたので明るく","明るめに","暗めにして",
                     "2倍速にして","速度を1.5倍に","音量を半分に","音量大きめ","音量を2倍","声の音量を上げて",
                     "彩度を強く","コントラストを上げて","字幕の色を水色にして","字幕は白","字幕を外してください",
                     "色補正をリセット","ノイズを軽減して","ノイズ除去をなしに","色を鮮やかに","ぼかしを入れて",
                     "効果を外してください","エフェクトを解除","つなぎをクロスフェードに","フェードアウトさせて",
                     "ミュートを解除して","最後の1秒を削除","最初の2秒を削って","末尾の1.5秒をカットして",
                     "冒頭1秒カットして明るく","3秒のところで分割して","真ん中で分割","2秒から4秒の間を暗く",
                     "2-4秒を明るく","ここでカット","このへんをカット","カットしてつなぐ","書き出しお願いします",
                     "MP4で書き出して","動画を書き出して","動画を2倍速で再生","前の動画の続き","続きが見たい",
                     "1と2の間を生成","前の動画を明るく","画面を明るく","映像を少し暗く","背景を暗く","顔を明るく",
                     "明るさを上げて彩度を下げて","明るく鮮やかに","少し暗くしてフェード","明るくて見づらい、見やすく",
                     "明るくしてみて","明るくしたいんだけど","明るくしてくれませんか","あと少し明るく","めっちゃ明るく",
                     "暗いので明るくして","明るくー","明るさを元に戻して","明るさアップ","彩度を落として","音量を絞って",
                     "音量が大きすぎる","字幕いらない","字幕を非表示","字幕をピンクに","頭を1秒カット","ラスト1秒カット",
                     "最初の1秒を切って","2つに分割","続きをつくって","続きを見せて","保存して書き出し",
                     "明るくならない?","どうすれば明るくなりますか","カットの仕方を教えて","字幕は消さないで"):
            with self.subTest(edit=text):
                self.assertTrue(is_edit_request(text))

    def test_scenes_that_use_edit_words_are_not_edits(self):
        from moviemaker.chat_commands import is_edit_request
        for text in ("明るい日差しの中を犬が走る","明るく輝く朝日","明るく照らされた街を歩く","顔を明るく照らす焚き火",
                     "明るくなる空を鳥が飛ぶ","明るくて広い草原を走る馬","明るさを増していく朝焼け","明るさを抑えた夜のカフェ",
                     "明るさを上げていく照明","明るく笑う少女の顔","3秒から5秒まで明るく光る星",
                     "暗くなる空に花火","暗く沈んだ海の底を泳ぐ魚","暗く長い廊下を歩く","暗くて狭い路地を歩く猫",
                     "暗くて静かな森、月明かりで見やすく","背景を暗くした舞台で踊るダンサー","暗くした部屋で映画を見る家族",
                     "彩度の高い花畑","彩度の低い冬の海","コントラストの強い白黒の路地",
                     "音量を上げたラジオの前で踊る","音量メーターが揺れるスタジオ","音量の大きなスピーカーの前で踊る人",
                     "音量を上げるDJ","音量を下げた部屋",
                     "字幕付きの古い映画を見る老人","字幕のない外国映画のような雨の街","字幕付きの映画館のスクリーン",
                     "字幕を読む子供","字幕「夕暮れの海、4秒」を入れたポスター",
                     "カットしたスイカを食べる子供","映画のカットのような街並み","ケーキをカットする手元","髪をカットする美容師",
                     "最後の花火をカットイン","冒頭の1秒をカットする編集者","削除されたファイルを探す男","野菜を切る料理人",
                     "分割された画面に二人","細胞が分割する様子","2秒で分割される氷","視力を補正する眼鏡をかけた少年",
                     "ノイズの走るテレビ画面","ノイズ混じりの古いフィルム",
                     "モノクロの街を歩く女性","夜の街をモノクロで","セピア色の古い写真のような港","セピアの港",
                     "鮮やかな紅葉の山道","鮮やかな花","ぼかしのかかった背景の前に立つ少女","左右反転した鏡の世界","シャープな氷の結晶",
                     "効果音が鳴る舞台","光のエフェクトが舞う夜空",
                     "フェードする夕日","フェードインする朝の光","フェードアウトしていく夕日","クロスフェードする二つの月",
                     "無音の雪原","無音の雪原に立つ鹿","ミュートの街",
                     "倍速で流れる雲","2倍速で走る電車","スピード感のある車","速度を上げる新幹線","2倍の大きさになった月",
                     "書き出しに悩む作家の机","続きを待つ観客","続きは明日、と書かれた黒板","つなぎを着た整備士が車を直す",
                     # 「暗くなる」は絵の中の変化の説明。対象の名詞で終わる句も、絵の説明として読む
                     "明るくなる","画面が暗くなる","だんだん明るくなる空","最後は暗くなって終わる",
                     "分割した画面","モノクロの映像","ぼかした背景","暗くなる画面",
                     # 字幕の中の語と、核の語が無い文
                     "「明るく」","「明るく」と書かれた看板","1番目","4秒","もっと","全体を"):
            with self.subTest(scene=text):
                self.assertFalse(is_edit_request(text))

    def test_long_input_is_decided_quickly(self):
        import random
        import time
        from moviemaker.chat_commands import is_edit_request
        random.seed(1)
        letters = "明るく暗字幕カット続きをにの、。「」\"1秒倍 猫森歩くabc%+-"
        for name,text in (("閉じていない「","「"*100000),("閉じていない「と文字","「あ"*50000),
                          ('閉じていない"','"'*100001),("明るく","明るく"*5000),("数字","1"*20000),
                          ("乱数","".join(random.choice(letters) for _ in range(40000)))):
            with self.subTest(text=name):
                started = time.perf_counter()
                self.assertFalse(is_edit_request(text))
                self.assertLess(time.perf_counter()-started,.2)

    def test_video_modes(self):
        from moviemaker.chat_video import sample
        with patch.object(self.editor,"start_instruction") as start:
            self.editor.video_mode.setCurrentIndex(1)
            self.editor.artwork = str(sample())
            self.editor.chat_command("振り向く、3秒")
            image = start.call_args.args[0]
            self.assertEqual((image.engine,image.reference,image.seconds),("wan22",str(sample()),3))
            self.editor.video_mode.setCurrentIndex(2)
            self.editor.chat_command("海辺に波が寄せる、4秒")
            text = start.call_args.args[0]
            self.assertEqual((text.engine,text.reference,text.seconds),("wan","",4))
