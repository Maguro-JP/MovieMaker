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
