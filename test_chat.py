from dataclasses import replace
import json
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from PySide6.QtCore import QCoreApplication, QProcess, QSettings
from moviemaker.desktop import create_application, Editor
from moviemaker.studio import Studio
from moviemaker.story_view import StoryView
from moviemaker.chat import studio_command, story_command
from moviemaker.chat_commands import acting, edit_movie
from moviemaker.cutting import Movie, Clip, source_format
from moviemaker.motion_plan import MotionPlan


def setUpModule():
    """取得済みのモデルの有無を、動かす PC に任せない（無い PC では、作成の代わりに取得の窓が出る）。"""
    for name in ("model_ready", "translator_ready", "writer_ready"):
        ready = patch(f"moviemaker.first_setup.{name}", return_value=True)
        ready.start()
        unittest.addModuleCleanup(ready.stop)
    # 最初に選ばれる生成モデルは、AI の準備の結果で変わる。ここでは、まだ無い PC に決める
    state = patch("moviemaker.getting_started.ai_state", return_value=("", "AI の準備がまだです。"))
    state.start()
    unittest.addModuleCleanup(state.stop)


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

    def test_the_consultation_does_not_get_the_python_settings_of_the_pc(self):
        session = self.editor.conversation
        session.entries.append(dict(role="user", content="相談"))
        with patch.dict(os.environ, {"PYTHONHOME": "C:\\gone", "PYTHONPATH": "C:\\other", "MM_KEEP": "1"}), \
                patch("moviemaker.chat.ai_python", return_value="managed-python.exe"), \
                patch.object(session, "process") as process:
            process.state.return_value = QProcess.NotRunning
            session.ask("")
        env = process.setProcessEnvironment.call_args.args[0]
        self.assertFalse(env.contains("PYTHONHOME") or env.contains("PYTHONPATH"))
        self.assertEqual((env.value("MM_KEEP"), env.value("PYTHONUTF8")), ("1", "1"))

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

    def test_number_with_direction_changes_by_that_amount(self):
        # 数のあとに上げ下げの語が続く文は、今の値からその分だけ動かす。
        movie = Movie((Clip("a.mp4",5000,5000,True,volume=80,brightness=20),))
        def edited(text):
            return edit_movie(movie,0,text)[0].clips[0]
        for text,key,expected in (
                ("音量を20%下げて","volume",60),
                ("音量を20下げる","volume",60),
                ("音量を20%だけ下げて","volume",60),
                ("明るさを10上げて","brightness",30),
                ("明るさを+10上げて","brightness",30),
                ("彩度を30%上げる","saturation",130),
                ("コントラストを5強く","contrast",105),
                ("コントラストを5弱く","contrast",95)):
            with self.subTest(text):
                self.assertEqual(getattr(edited(text),key),expected)
        both = edited("音量を20%下げて、明るさを50に")
        self.assertEqual((both.volume,both.brightness),(60,50))
        # 上げ下げの語が無い文と、「〜に」「〜まで」で行き先を示す文は、その値にする。
        for text,key,expected in (
                ("音量を20%に","volume",20),
                ("音量を20%にして","volume",20),
                ("音量20","volume",20),
                ("音量を20%に下げて","volume",20),
                ("音量を20%まで下げて","volume",20),
                ("明るさ:-10","brightness",-10),
                ("明るさを+10","brightness",10)):
            with self.subTest(text):
                self.assertEqual(getattr(edited(text),key),expected)
        # 数の無い言い方は、決まった幅で動かす。
        self.assertEqual(edited("音量を上げて").volume,90)
        self.assertEqual(edited("明るさを下げて").brightness,10)
        # 動かした先が範囲を出るときは、変更せずに知らせる。
        with self.assertRaisesRegex(ValueError,"音量は 0〜200"):
            edited("音量を90下げて")
        with self.assertRaisesRegex(ValueError,"明るさは -100〜100"):
            edited("明るさを90上げて")

    def test_reply_shows_the_value_after_a_relative_change(self):
        s = Studio(self.settings,self.editor)
        self.addCleanup(s.deleteLater)
        s.add_paths(["examples/idle/03-fox.png"])
        s.open_chat()
        self.assertEqual(studio_command(s,"明るさを10上げて"),"1番  明るさ 10%")
        self.assertEqual(studio_command(s,"明るさを 10 上げて"),"1番  明るさ 20%")
        self.assertEqual(s.current().brightness,20)
        self.assertEqual(studio_command(s,"彩度を30%下げて"),"1番  彩度 70%")
        self.assertEqual(s.current().saturation,70)

    def test_times_after_a_setting_scales_that_setting_not_the_speed(self):
        # 項目の語に続く「N倍」「半分」は、その項目の今の値に掛ける。再生速度は変えない。
        movie = Movie((Clip("a.mp4",5000,5000,True,volume=80),))
        def edited(text):
            return edit_movie(movie,0,text)[0].clips[0]
        for text,volume,speed in (
                ("音量を2倍",160,1),
                ("音量を2倍にして",160,1),
                ("音量を1.5倍",120,1),
                ("音量を倍に",160,1),
                ("音量を半分に",40,1),
                ("2倍速",80,2),
                ("2倍",80,2),
                ("速度を2倍",80,2),
                ("速度を半分に",80,.5),
                ("1.5倍速で音量を2倍",160,1.5),
                ("音量2倍で2倍速",160,2),
                ("2倍速で音量も2倍",160,2),
                ("音量を2倍にして、速度は1.5倍",160,1.5)):
            with self.subTest(text):
                clip = edited(text)
                self.assertEqual((clip.volume,clip.speed),(volume,speed))
        for text,key,expected in (("彩度を2倍","saturation",200),("コントラストを半分に","contrast",50),
                                  ("コントラストを1.5倍に","contrast",150)):
            with self.subTest(text):
                clip = edited(text)
                self.assertEqual((getattr(clip,key),clip.speed),(expected,1))
        # 掛けた先が範囲を出るときは、変更せずに知らせる。
        with self.assertRaisesRegex(ValueError,"音量は 0〜200"):
            edited("音量を3倍")
        # 明るさは、元の絵が 0 の値なので、倍では指定できない。
        with self.assertRaisesRegex(ValueError,"明るさは、倍ではなく数で指定してください"):
            edited("明るさを2倍")

    def test_number_with_larger_or_smaller_changes_by_that_amount(self):
        movie = Movie((Clip("a.mp4",5000,5000,True,volume=80),))
        def edited(text):
            return edit_movie(movie,0,text)[0].clips[0]
        for text,key,expected in (
                ("音量を20%大きく","volume",100),
                ("音量を20%小さく","volume",60),
                ("音量を20大きくして","volume",100),
                ("明るさを10高く","brightness",10),
                ("彩度を10低く","saturation",90),
                ("音量を大きく","volume",90),
                ("音量を小さくして","volume",70)):
            with self.subTest(text):
                self.assertEqual(getattr(edited(text),key),expected)

    def test_reply_to_times_names_the_setting(self):
        s = Studio(self.settings,self.editor)
        self.addCleanup(s.deleteLater)
        s.add_paths(["examples/idle/03-fox.png"])
        s.open_chat()
        self.assertEqual(studio_command(s,"彩度を半分に"),"1番  彩度 50%")
        self.assertEqual(studio_command(s,"彩度を2倍"),"1番  彩度 100%")
        self.assertEqual(s.current().speed,1)

    def test_item_that_is_not_wanted_is_turned_off(self):
        # 項目の語のあとに「いらない・不要・やめ・なし・外して」が続く文は、その項目を外す。
        on = Clip("a.mp4",5000,5000,True,effect="モノクロ",fade=True,denoise=True,caption="朝")
        off = Clip("a.mp4",5000,5000,True,effect="セピア")
        def edited(clip,text):
            return edit_movie(Movie((clip,)),0,text)[0].clips[0]
        for text,key,expected in (
                ("フェードはいらない","fade",False),
                ("フェードは不要です","fade",False),
                ("フェードを外して","fade",False),
                ("フェードなし","fade",False),
                ("フェードはやめて","fade",False),
                ("ノイズ軽減はいらない","denoise",False),
                ("ノイズ軽減を外して","denoise",False),
                ("モノクロはやめて","effect","なし"),
                ("モノクロをやめて","effect","なし"),
                ("モノクロはいらない","effect","なし"),
                ("白黒はやめて","effect","なし"),
                ("効果はいらない","effect","なし"),
                ("エフェクトは不要です","effect","なし"),
                ("モノクロはやめてセピアに","effect","セピア"),
                ("セピアにして、モノクロはやめて","effect","セピア"),
                ("字幕はいらない","caption",""),
                ("字幕いらんから消して","caption","")):
            with self.subTest(text):
                self.assertEqual(getattr(edited(on,text),key),expected)
        # 掛かっていない項目を外す文は、何も変えない。ほかの効果も残す。
        for text in ("フェードはいらない","フェードは不要です","ノイズ軽減はいらない","モノクロはやめて","セピアをやめて"):
            with self.subTest(unchanged=text):
                self.assertEqual(edited(Clip("a.mp4",5000,5000,True),text),Clip("a.mp4",5000,5000,True))
        self.assertEqual(edited(off,"モノクロはやめて"),off)
        self.assertEqual(edited(off,"モノクロにして、セピアはやめて").effect,"モノクロ")
        # 付ける文と、ノイズそのものを消す文は、これまでどおり。
        plain = Clip("a.mp4",5000,5000,True)
        self.assertTrue(edited(plain,"フェードを付けて").fade)
        self.assertTrue(edited(plain,"フェードイン").fade)
        self.assertEqual(edited(plain,"モノクロにして").effect,"モノクロ")
        self.assertTrue(edited(plain,"ノイズを消して").denoise)
        self.assertTrue(edited(plain,"ノイズ軽減").denoise)
        self.assertEqual(edited(on,"字幕は消さずに明るく").caption,"朝")

    def test_instruction_not_to_change_is_refused_and_overdone_change_is_undone(self):
        s = Studio(self.settings,self.editor)
        self.addCleanup(s.deleteLater)
        s.add_paths(["examples/idle/03-fox.png"])
        s.open_chat()
        refusal = "変更しない箇所が含まれているため、何も変更していません。変更する項目だけ送ってください。"
        for text in ("暗くするな","暗くするなよ","音量を上げないで","明るくしすぎないで","明るくするのはやめて",
                     "明るくするのをやめて","彩度を上げるな","明るくしないで","カットしないで"):
            with self.subTest(text), self.assertRaises(ValueError) as caught:
                studio_command(s,text)
            self.assertEqual(str(caught.exception),refusal)
            self.assertEqual(s.movie.clips,(Clip(s.current().path,s.current().length,s.current().end),))
        # 「しすぎたので戻して」「したのを戻して」は、逆の向きに 1 段戻す。
        self.assertEqual(studio_command(s,"明るくして"),"1番  明るさ 5%")
        self.assertEqual(studio_command(s,"明るくしすぎたので戻して"),"1番  明るさ 0%")
        self.assertEqual(studio_command(s,"暗くしすぎたので戻して"),"1番  明るさ 5%")
        self.assertEqual(studio_command(s,"明るくしたのを戻して"),"1番  明るさ 0%")
        self.assertEqual(studio_command(s,"彩度を上げすぎたので戻して"),"1番  彩度 90%")
        # 理由として書いた向きではなく、頼んだ向きに動かす。
        self.assertEqual(studio_command(s,"暗くしすぎたので明るく"),"1番  明るさ 5%")
        self.assertEqual(studio_command(s,"明るくしすぎたので暗く"),"1番  明るさ 0%")
        self.assertEqual(studio_command(s,"明るくではなく暗く"),"1番  明るさ -5%")
        self.assertEqual(studio_command(s,"暗くじゃなくて明るく"),"1番  明るさ 0%")
        # 「つないで」と、丁寧に頼む「〜ないでしょうか」「〜ないですか」は、打ち消しの「ないで」ではない。
        with patch.object(self.editor.conversation,"ask") as ask:
            studio_command(s,"カットしてつないで")
            ask.assert_called_once()
        self.assertEqual(studio_command(s,"冒頭の1秒をカットしていただけないでしょうか"),"1番  長さ 2.00秒")
        self.assertEqual(studio_command(s,"もう少し暗くしてもらえないですか"),"1番  明るさ -5%")
        # 「止め絵」は、やめる頼みではない。
        self.assertEqual(studio_command(s,"最後の止め絵を明るく"),"1番  明るさ 0%")

    def test_export_is_read_without_asking_the_assistant(self):
        from moviemaker.ai_movie import NO_AI_PYTHON
        s = Studio(self.settings,self.editor)
        self.addCleanup(s.deleteLater)
        s.add_paths(["examples/idle/03-fox.png"])
        s.open_chat()
        asked = ("書き出し","書き出して","書き出す","MP4で書き出して","mp4 で書き出してください","書き出していただけますか",
                 "書き出しをお願いします","この動画を書き出して","書き出しを開始","書き出します","書き出したい")
        with patch.object(s,"export") as export, patch.object(self.editor.conversation,"ask") as ask:
            for text in asked:
                with self.subTest(text):
                    export.reset_mock()
                    self.assertEqual(studio_command(s,text),"処理状況は編集画面に表示します。")
                    export.assert_called_once_with(False)
            export.reset_mock()
            studio_command(s,"試写")
            export.assert_called_once_with(True)
            export.reset_mock()
            # 字幕の中身と、書き出しのほかにも頼みがある文は、書き出しにしない。
            studio_command(s,"字幕「書き出して」")
            self.assertEqual(s.current().caption,"書き出して")
            studio_command(s,"書き出しの前に明るくして")
            self.assertEqual(s.current().brightness,5)
            export.assert_not_called()
            ask.assert_not_called()
            # できるかどうかの質問は、書き出しを始めずに、相談に回す。
            studio_command(s,"書き出しできる?")
            export.assert_not_called()
            ask.assert_called_once()
        # AI の準備が無い PC では、読み取れなかったことと通る言い方を先に伝え、AI の準備の案内をそのあとに付ける。
        with patch("moviemaker.chat.ai_python",side_effect=RuntimeError(NO_AI_PYTHON)):
            for text in ("ここで分割","ここでカット","明るすぎない?"):
                with self.subTest(text), self.assertRaises(ValueError) as caught:
                    studio_command(s,text)
                self.assertEqual(str(caught.exception),
                                 "この指示は読み取れませんでした。例：冒頭1秒カット、少し明るく、字幕「こんにちは」、書き出し\n"
                                 +NO_AI_PYTHON)
            # 様子だけを伝えた文は、モデルが要らない。AI の準備が無い PC でも提案し、返事があるまで動画は変えない。
            with patch.object(s,"isVisible",return_value=True):
                self.assertIn("「明るさ15%」を提案します",studio_command(s,"暗くて見づらい"))
        self.assertEqual(s.current().brightness,5)

    def test_everyday_wording_is_read_by_the_editor(self):
        # 入口が編集に回す言い方は、編集の画面でも読める。
        plain = Clip("a.mp4",5000,5000,True)
        def edited(text,clip=plain):
            return edit_movie(Movie((clip,)),0,text)[0].clips[0]
        for text,key,expected in (
                ("音を消して","volume",0),
                ("音声を消して","volume",0),
                ("この動画の音を消して","volume",0),
                ("音をなくして","volume",0),
                ("白黒にして","effect","モノクロ"),
                ("白黒で","effect","モノクロ"),
                ("速くして","speed",1.25),
                ("もっと速く","speed",1.25),
                ("遅くして","speed",.75),
                ("少し遅く","speed",.75),
                ("速度を上げて","speed",1.25),
                ("スピードを下げて","speed",.75),
                ("速度を落として","speed",.75),
                ("最初んとこ1秒カットしといて","start",1000),
                ("前半をカット","start",2500),
                ("後半をカット","end",2500)):
            with self.subTest(text):
                self.assertEqual(getattr(edited(text),key),expected)
        self.assertEqual(edited("音を消さずに明るく").volume,100)
        self.assertEqual(edited("速くなるようにして").speed,1.25)
        # 今の様子を言う文（速くてついていけない、遅くなった）と、ほかの語の一部（雑音を消して）は、頼みとして読まない。
        for text in ("速くてついていけない","動画が遅くなった","雑音を消して","足音を消して"):
            with self.subTest(told=text), self.assertRaisesRegex(ValueError,"変更できませんでした"):
                edited(text)
        with self.assertRaisesRegex(ValueError,"速度は 0.5〜2"):
            edited("速くして",Clip("a.mp4",5000,5000,True,speed=2))
        with self.assertRaisesRegex(ValueError,"音声のない素材です"):
            edited("音を消して",Clip("a.mp4",5000,5000))
        # 漢数字の「N番目」と「Nつ目」は、そのクリップを選ぶ。
        movie = Movie((plain,plain,plain))
        for text,target in (("二番目を明るく",1),("三番目を明るく",2),("2つ目を明るく",1),("二つ目を明るく",1),("3個目を明るく",2)):
            with self.subTest(text):
                result,row = edit_movie(movie,0,text)
                self.assertEqual(row,target)
                self.assertEqual([c.brightness for c in result.clips],[5 if i == target else 0 for i in range(3)])
        with self.assertRaisesRegex(ValueError,"10番のクリップはありません"):
            edit_movie(movie,0,"十番目を明るく")
        self.assertEqual(edit_movie(movie,0,"一番明るく")[1],0)
        # 「N秒目からM秒目」は、その区間。
        result,row = edit_movie(Movie((plain,)),0,"2秒目から4秒目をカット")
        self.assertEqual([(c.start,c.end) for c in result.clips],[(0,2000),(4000,5000)])

    def test_everyday_wording_opens_the_last_video(self):
        from moviemaker.chat_commands import edit_reading, is_edit_request
        for text in ("音を消して","音声を消して","この動画の音を消して","白黒にして","白黒で","全体を白黒に",
                     "速くして","遅くして","もっと速く","少し遅くして","二番目を明るく","2つ目を暗く","三番目をカット",
                     "冒頭の2秒をカットしていただけないでしょうか","字幕いらんから消して","最初んとこ1秒カットしといて",
                     "うーん、微妙。もうちょい暗くしといて","暗くしてもらうことってできますか","前半をカット","後半をカット",
                     "2秒目から4秒目をカット","もっと鮮やかにしてくれん?","とりあえずモノクロにしちゃって",
                     "明るくしていただけないでしょうか","字幕を消していただけませんか"):
            with self.subTest(edit=text):
                self.assertTrue(is_edit_request(text))
        for text in ("二番目を明るく","前半をカット","2秒目から4秒目をカット","音を消して","白黒にして","速くして"):
            with self.subTest(exact=text):
                self.assertEqual(edit_reading(text),"exact")
        for text in ("速く走る馬","白黒の猫が歩く","白黒の猫","音を消して歩く忍者","二番目の子が走る","試合の後半、選手が走る",
                     "遅くまで起きている子供","ろうそくの火を消して","足音を消して歩く猫","風が速く流れる",
                     "雲が速く","前半は静かな海、後半は嵐","白黒映画のような街","音を消す",
                     "白黒から鮮やかに","前半は静かに、後半は速く","前半は暗い森、後半は明るい海"):
            with self.subTest(scene=text):
                self.assertFalse(is_edit_request(text))

    def test_long_number_in_the_editor_chat_is_refused_in_japanese(self):
        # 動画編集のチャットまで通して測る。ほかの処理が動いている機械でも落ちないよう、CPU 時間で測る。
        import time
        s = Studio(self.settings,self.editor)
        self.addCleanup(s.deleteLater)
        s.add_paths(["examples/idle/03-fox.png"])
        s.open_chat()
        digits = "9"*20000
        for name,text,message in (
                ("明るさと数字","明るさ"+digits,"明るさは -100〜100 で指定してください。"),
                ("全角の数字","彩度を"+"９"*20000,"彩度は 0〜200 で指定してください。"),
                ("数字と倍",digits+"倍","速度は 0.5〜2 で指定してください。"),
                ("数字と番",digits+"番を明るく","9999999番のクリップはありません。いまは 1 番までです。何も変更していません。"),
                ("冒頭と数字","冒頭"+digits+"秒カット","カット後に0.05秒以上残してください。"),
                ("数字で分割",digits+"秒で分割","両側に 0.05 秒以上残る位置を選んでください。"),
                ("数字の区間",digits+"秒から"+digits+"秒をカット","選択した区間は 3.000 秒です。範囲を確認してください。")):
            with self.subTest(text=name):
                started = time.process_time()
                with self.assertRaises(ValueError) as caught:
                    studio_command(s,text)
                self.assertLess(time.process_time()-started,2)
                self.assertEqual(str(caught.exception),message)
        self.assertEqual(s.movie.clips,(Clip(s.current().path,s.current().length,s.current().end),))
        # 字幕の中の数字は、長くてもそのまま字幕にする。先頭に 0 が並ぶ数は、その数として読む。
        studio_command(s,"字幕「"+digits+"」")
        self.assertEqual(s.current().caption,digits)
        self.assertEqual(studio_command(s,"明るさを000000000012"),"1番  明るさ 12%")
        self.assertEqual(studio_command(s,"1.2500000000001倍"),"1番  再生速度 1.25倍 ・ 長さ 2.40秒")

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
            self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("portrait"))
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

    def test_requests_with_other_words_are_edits(self):
        # 一覧に無い語（この動画、猫を、もう一度、いただけますか）が残っていても、編集の言葉を使った頼む形で終われば編集。
        # 編集は一瞬で終わり「元に戻す」で戻せるが、生成は数分かかるので、迷う文は編集に倒す。
        from moviemaker.chat_commands import is_edit_request
        for text in ("もう少し明るくしていただけますか","字幕「こんにちは」を入れていただけますか","最初の1秒をカットしていただけますか",
                     "明るくしてちょうだい","明るくしてもらえると助かります","暗くできますでしょうか","明るく頼む","暗くしろ",
                     "この動画、明るくして","さっきの動画、暗いので明るくしてください","前の動画、字幕「朝」を入れて",
                     "さっきの動画。字幕を消して","OKです。字幕を消して","ありがとう、あと少し明るく",
                     "もう一度明るくして","次は暗くして","今度は暗くして","じゃあ暗くして","さっきより明るく","ほんのり明るく",
                     "猫を明るく","空をもっと明るく","このシーンを明るく","夜のシーンを明るくして","犬が走る場面を明るくして",
                     "猫の鳴き声の音量を上げて","猫が歩くシーンを2倍速に","海のシーンに字幕「夏」","猫が出るところをカット",
                     "了解、じゃあ末尾1秒カット","3秒目で分割","まず明るくして、次にカット","後半だけ暗く",
                     "明るさ30くらい","彩度を30くらいに","字幕を消去","字幕を右上に","字幕を赤に","字幕を太くして","明るさを調整して","字幕を隠して",
                     "字幕『おはよう』","字幕が読みにくいので白にして","色が薄いから鮮やかにして","猫を鮮やかに","猫をぼかして",
                     "これ以上明るくしないで","明るくではなく暗く","字幕は消さずに明るく","じゃあモノクロで","夜の街をモノクロにして",
                     # 途中の句が名詞で終わっても、最後の句が頼む形なら編集
                     "分割した画面、暗く","この映像、音量を下げて","背景、もう少し暗く",
                     # 情景のあとに頼む形の句が続く文も、最後の句で決める
                     "猫が歩く。明るく","海、暗く"):
            with self.subTest(edit=text):
                self.assertTrue(is_edit_request(text))

    def test_scenes_with_other_words_are_not_edits(self):
        from moviemaker.chat_commands import is_edit_request
        for text in ("暗い森を歩く猫","明るく照らして","森を明るく照らして","暗くなった森で猫がジャンプして","朝日が部屋を明るくしていく",
                     "女性が部屋を暗くする","りんごを切って皿に並べる","明るく元気に","字幕付きで","音量を上げるDJに","字幕を読む、3秒で","コントラストを活かして","字幕を取り入れて",
                     "暗い部屋で勉強して","夕焼けを鮮やかに表現して",
                     # 絵の中の物を切る文と、絵の調子を言う文
                     "森をカット","髪をカット","木を切って","猫をカットして","海、カット","ヘアカット","次のカット","小説の書き出し",
                     "特殊効果","夜の街を少しモノクロで",
                     # 主語の様子や、時間をかけた変化を言う文
                     "森が暗く","大きさが2倍","猫が2倍速で","夜明け、だんだん明るく","鮮やかな色からモノクロに",
                     # 最後の句が名詞で終わる文
                     "暗く、分割した画面","明るくして、モノクロの映像"):
            with self.subTest(scene=text):
                self.assertFalse(is_edit_request(text))

    def test_descriptions_made_of_edit_words_are_not_edits(self):
        # 編集の言葉だけでできていても、変化の説明で終わる文は情景として読む。1 語の文は編集のまま。
        from moviemaker.chat_commands import is_edit_request
        for text in ("スピードが上がる","色が反転する","コントラストが上がる","音量が下がる","画面が反転する","字幕が上から下へ",
                     "最初はモノクロ、最後は鮮やか","最初は暗く、最後は明るく","モノクロから鮮やかに","白からセピアに"):
            with self.subTest(scene=text):
                self.assertFalse(is_edit_request(text))
        for text in ("モノクロ","セピア調で","フェードアウト","音量が大きすぎる","顔が暗いので明るく","字幕を白から黄色に",
                     "2秒から4秒をカット","最初は字幕なし"):
            with self.subTest(edit=text):
                self.assertTrue(is_edit_request(text))

    def test_full_and_half_width_edits_are_edits(self):
        from moviemaker.chat_commands import is_edit_request
        for text in ("１．５倍速","ｶｯﾄ","字幕｢おはよう｣","明るさ＋１０","音量を５０％に","ﾓﾉｸﾛにして","冒頭２秒をｶｯﾄ","明るく　して"):
            with self.subTest(edit=text):
                self.assertTrue(is_edit_request(text))

    def test_edit_length_limit(self):
        # 編集の指示は 400 字まで読む。それより長い文は、情景の説明として扱う。
        from moviemaker.chat_commands import is_edit_request
        parts = ("冒頭0.5秒カット","末尾0.5秒カット","明るさ+3%","彩度110%","コントラスト102%","ノイズ軽減","音量を80%に",
                 "字幕を下に","字幕の色を白に","少し明るく","1.2倍速","フェードなし","クロスフェード","補正をリセット","最後の1秒をカットして")
        edits = ("、".join(parts[:4]),"、".join(parts[:9]),"、".join(parts),"、".join(parts+parts[:6]),"明るくして、"*19,
                 "明るくして、"*21,"この動画、"+"明るくして、"*60+"暗くして","明るくして、"*66+"暗く")
        self.assertEqual([len(text) for text in edits],[33,72,119,170,114,126,369,398])
        for text in edits:
            with self.subTest(edit=len(text)):
                self.assertTrue(is_edit_request(text))
        for text in ("明るくして、"*67,"この動画、"+"明るくして、"*70):
            with self.subTest(scene=len(text)):
                self.assertFalse(is_edit_request(text))

    def test_new_video_with_edit_words_says_how_to_edit(self):
        notice = "新しい動画として作ります。前の動画を直すときは、「編集」と送ってから指示してください。"
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan"))
        with patch.object(self.editor,"start_instruction") as start, patch.object(self.editor,"open_studio") as studio:
            def send(text):
                start.reset_mock()
                self.editor.conversation.entries.clear()
                self.editor.chat.input.setPlainText(text)
                self.editor.chat.send()
                return [m["content"] for m in self.editor.conversation.entries[1:]]
            # 前の動画が無いときは、直す物が無いので出さない
            self.assertEqual(send("暗くなった森を猫が歩く、4秒"),[])
            start.assert_called_once()
            self.editor.last_video = str(self.root/"first.mp4")
            for text in ("暗くなった森を猫が歩く、4秒","森をカット","スピードが上がる","明るくして、"*67):
                with self.subTest(text=text[:20]):
                    self.assertEqual(send(text),[notice])
                    start.assert_called_once()
            # 編集の言葉が無い文、字幕の中だけにある文、「生成:」で新しい動画と決めた文には出さない
            for text in ("雪原を白い狐が走る、3秒","看板に「明るく」と書いてある店","看板に『カット』と書いた店","生成: 森を明るく照らす月"):
                with self.subTest(text=text):
                    self.assertEqual(send(text),[])
                    start.assert_called_once()
            studio.assert_not_called()
        from moviemaker.chat_video import sample
        self.editor.artwork = str(sample())
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan22"))
        with patch.object(self.editor,"start_instruction") as start:
            self.editor.conversation.entries.clear()
            self.editor.chat.input.setPlainText("明るく笑って、4秒")
            self.editor.chat.send()
            start.assert_called_once()
            self.assertEqual([m["content"] for m in self.editor.conversation.entries[1:]],[notice])

    def test_length_set_apart_at_the_end_wins_over_a_number_in_the_action(self):
        """「10秒数える子供 4秒」は 4 秒。どちらとも読める文は、先に書いた秒数のまま。"""
        from moviemaker.chat_video import video_prompt
        for text, seconds in (("10秒数える子供 4秒", 4), ("10秒間待つ男　5秒", 5), ("猫が2秒歩く 4秒", 4),
                              ("10秒数える子供", 10), ("8秒の動画 最後 2秒", 8), ("猫が8秒歩く 最後 2秒", 8),
                              ("猫が8秒歩く、途中 3秒 止まる", 8), ("8秒の猫の動画をお願いします", 8), ("5秒で猫が歩く", 5)):
            with self.subTest(text):
                self.assertEqual(video_prompt(text, 10), (seconds, text))

    def test_generate_mark_is_not_sent_as_the_picture(self):
        """「生成: 」は、新しい動画と決めて送る印。絵の内容として英訳に回さない。"""
        from moviemaker.chat_video import video_prompt
        scene = "夕暮れの海岸に白い波が打ち寄せる"
        for name in ("last_video", "artwork"):
            self.addCleanup(setattr, self.editor, name, getattr(self.editor, name))
        self.editor.last_video = "examples/idle/03-fox.png"
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan"))
        for text in ("生成: " + scene, "生成：" + scene, "生成:" + scene):
            with self.subTest(text=text), patch.object(self.editor, "start_instruction") as start:
                self.editor.conversation.entries.clear()
                self.editor.chat.input.setPlainText(text)
                self.editor.chat.send()
                start.assert_called_once()
                request = start.call_args[0][0]
                self.assertEqual((request.seconds, request.prompt), video_prompt(scene, 5))
        # 印だけで内容が無いときは、作成を始めずに、何を書けばよいかを返す
        for text in ("生成:", "生成： "):
            with self.subTest(text=text), patch.object(self.editor, "start_instruction") as start:
                self.editor.conversation.entries.clear()
                self.editor.chat.input.setPlainText(text)
                self.editor.chat.send()
                start.assert_not_called()
                self.assertIn("「生成: 」に続けて", self.editor.conversation.entries[-1]["content"])
        # 資料絵から作る生成モデルにも、印を外した文を渡す
        self.editor.artwork = "examples/idle/03-fox.png"
        with patch.object(self.editor, "video_backend", return_value=("vace", "")), \
                patch.object(self.editor, "create_from_art", return_value="") as create:
            self.editor.conversation.entries.clear()
            self.editor.chat.input.setPlainText("生成：" + scene)
            self.editor.chat.send()
            create.assert_called_once_with(scene)

    def test_edit_with_other_words_says_how_to_generate(self):
        notice = "新しい動画を作るときは、「生成: 」に続けて指示を送ってください。"
        self.editor.last_video = "examples/idle/03-fox.png"
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan"))

        def shown(dialog):
            # 編集画面は開いたまま操作を待つ。試験では、開いた直後に届く指示だけを処理して閉じる。
            for _ in range(5):
                self.app.processEvents()
            brightness.append(dialog.current().brightness)
            return 0
        with patch.object(Studio,"exec",shown), patch.object(self.editor,"start_instruction") as start:
            for text,value,noted in (("じゃあ暗くして",-5,True),("猫を明るく",5,True),("もう一度明るくしていただけますか",5,True),
                                     ("暗くして",-5,False),("この動画、明るくして",5,False),("明るくしていただけますか",5,False)):
                with self.subTest(text=text):
                    brightness = []
                    self.editor.conversation.entries.clear()
                    self.editor.chat.input.setPlainText(text)
                    self.editor.chat.send()
                    self.assertEqual(brightness,[value])
                    replies = [m["content"] for m in self.editor.conversation.entries[1:]]
                    self.assertEqual(len(replies),1)
                    self.assertIn(f"明るさ {value}%",replies[0])
                    self.assertEqual(replies[0].endswith("\n"+notice),noted)
                    self.assertEqual(notice in replies[0],noted)
            start.assert_not_called()

    def test_long_digits_and_newlines_return_quickly(self):
        # 入口（chat_command）まで通して測る。ほかの処理が動いている機械でも落ちないよう、CPU 時間で測る。
        import time
        from moviemaker.chat_video import output_fps, video_prompt
        self.editor.last_video = str(self.root/"first.mp4")
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan"))
        refusal = "この方式は1〜180秒で指定してください。"
        with patch.object(self.editor,"start_instruction") as start, patch.object(self.editor,"open_studio") as studio:
            for name,text,error in (("数字","1"*10000,""),("全角の数字","１"*10000,""),("改行","\n"*10000,""),
                                    ("改行と文字","猫\n"*5000,""),("空白と数字","1 "*5000,""),("小数","1."*5000,""),
                                    ("明るさと数字","明るさ"+"1"*10000,""),("数字と倍速","1"*10000+"倍速",""),
                                    ("数字と秒","猫が歩く "+"1"*5000+"秒",refusal),("数字と秒だけ","1"*10000+"秒",refusal),
                                    ("句点と数字と秒","猫が歩く。"+"1"*10000+"秒",refusal),
                                    ("数字とfps","猫が歩く "+"1"*10000+"fps","出力は24、30、48、60、120 fpsから指定してください。")):
                with self.subTest(text=name):
                    start.reset_mock()
                    started = time.process_time()
                    try:
                        reply = self.editor.chat_command(text)
                    except ValueError as exc:
                        reply = str(exc)
                    self.assertLess(time.process_time()-started,.2)
                    if error:
                        self.assertEqual(reply,error)
                        start.assert_not_called()
                    else:
                        start.assert_called_once()
            studio.assert_not_called()
        # 立ち絵の待機（資料絵あり）の入口も、同じ入力で止まらず、日本語の断りの文を返す
        from moviemaker.chat_video import sample
        self.editor.artwork = str(sample())
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("portrait"))
        with patch.object(self.editor,"start_instruction") as start:
            for name,text,error in (("数字","1"*10000,"例：視線を右に、風を弱く、動き80%、5秒、微笑んで"),
                                    ("数字と秒","猫 "+"1"*5000+"秒","待機時間は 3〜6 で指定してください。"),
                                    ("風と数字","風"+"1"*5000,"風は 0〜100 で指定してください。"),
                                    ("小数の秒","1."+"5"*9000+"秒","秒数は整数で指定してください。")):
                with self.subTest(idle=name):
                    started = time.process_time()
                    with self.assertRaises(ValueError) as caught:
                        self.editor.chat_command(text)
                    self.assertLess(time.process_time()-started,.2)
                    self.assertEqual(str(caught.exception),error)
            start.assert_not_called()
            self.editor.chat_command("風45%、4秒")
            self.assertEqual((start.call_args.args[0].plan.breeze,start.call_args.args[0].seconds),(45,4))
        # 6 桁を超える数は、後ろの桁だけを読んで通さない
        for text,message in (("猫が歩く、10000004秒",refusal),("10000004秒。猫が歩く",refusal),("猫が歩く 10000004秒",refusal)):
            with self.subTest(text=text), self.assertRaises(ValueError) as caught:
                video_prompt(text,180)
            self.assertEqual(str(caught.exception),message)
        with self.assertRaises(ValueError):
            output_fps("猫が歩く 10000060fps")
        self.assertEqual(video_prompt("猫が歩く、4秒",5),(4,"猫が歩く"))
        self.assertEqual(video_prompt("3秒。猫が歩く",5),(3,"猫が歩く"))
        self.assertEqual(video_prompt("猫が歩く\n\n\n2秒",5),(2,"猫が歩く"))
        self.assertEqual(video_prompt("猫が2秒歩く",5),(2,"猫が2秒歩く"))
        self.assertEqual(video_prompt("猫が歩く",5),(4,"猫が歩く"))
        self.assertEqual((output_fps("猫が歩く 30fps"),output_fps("24 コマ毎秒"),output_fps("猫が歩く",48)),(30,24,48))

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
                started = time.process_time()  # ほかの処理に待たされた時間を含めないよう、CPU 時間で測る
                self.assertFalse(is_edit_request(text))
                self.assertLess(time.process_time()-started,.2)

    def test_video_modes(self):
        from moviemaker.chat_video import sample
        with patch.object(self.editor,"start_instruction") as start:
            self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan22"))
            self.editor.artwork = str(sample())
            self.editor.chat_command("振り向く、3秒")
            image = start.call_args.args[0]
            self.assertEqual((image.engine,image.reference,image.seconds),("wan22",str(sample()),3))
            self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData("wan14"))
            self.editor.chat_command("海辺に波が寄せる、4秒")
            text = start.call_args.args[0]
            self.assertEqual((text.engine,text.reference,text.seconds),("wan14","",4))


class GuideTests(unittest.TestCase):
    """使い方の質問への決まった答えと、モデルを使わない頼みの読み取り。"""

    def folder(self):
        create_application()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return Path(folder.name)

    def panel(self, screen="main"):
        from moviemaker.chat import Chat, Conversation
        session = Conversation(QSettings(str(self.folder()/"chat.ini"),QSettings.IniFormat))
        panel = Chat(session,lambda text:"",lambda:"新しい動画",screen)
        self.addCleanup(panel.deleteLater)
        return panel

    def test_questions_about_the_use_are_answered_without_the_model_or_the_setup(self):
        from moviemaker.chat import Chat, Conversation
        with patch.object(Conversation,"ask") as ask, patch.object(Chat,"_setup_offered") as offered:
            for text,word in (("何ができるの?","短編"),("動画の作り方を教えて","生成モデル"),("もっと長い動画にしたい","180 秒まで"),
                              ("動画が暗いんだけどどうすればいい?","明るさ"),("音楽を付けたい","音楽を選ぶ"),("作成に失敗した","moviemaker.log"),
                              ("作った動画はどこに保存される?","保存先を開く"),("GPUが無くても使える?","AI 作画"),("字幕の入れ方","「字幕」タブ"),
                              ("無料ですか?","お金はかかりません"),("オフラインで動く?","モデルの取得"),("手が変な形になる","別案"),
                              ("YouTubeに直接投稿できる?","機能はありません"),("待機モーションを自然にするコツは?","まばたき")):
                with self.subTest(text):
                    panel = self.panel()
                    self.assertTrue(panel.submit(text,True))
                    self.assertIn(word,panel.session.entries[-1]["content"])
            ask.assert_not_called()
            offered.assert_not_called()

    def test_help_on_other_screens_names_only_their_buttons(self):
        for screen in ("studio","story"):
            for text in ("書き出しが遅い","作成が終わらない","顔が崩れる"):
                with self.subTest(screen=screen,text=text):
                    panel = self.panel(screen)
                    self.assertTrue(panel.submit(text,True))
                    said = panel.session.entries[-1]["content"]
                    self.assertNotIn("動画作成を停止",said)
                    self.assertFalse("「別案」" in said and "最初の画面" not in said.split("「別案」")[0])

    def test_the_model_does_not_read_the_fixed_answers(self):
        from moviemaker import chat_guide
        said = [dict(role="user",content="字幕の入れ方"),dict(role="assistant",content="相談（編集なし）  "+chat_guide.answer("字幕の入れ方")),
                dict(role="user",content="海の案を考えて"),dict(role="assistant",content="相談（編集なし）  "+chat_guide.lead("海")+"朝の海です。"),
                dict(role="user",content="ほかには?")]
        self.assertEqual([m["content"] for m in chat_guide.worth_reading(said)],["海の案を考えて","相談（編集なし）  朝の海です。","ほかには?"])

    def test_a_question_in_the_editor_comes_with_the_movie(self):
        from moviemaker.chat import Conversation
        for screen,told in (("studio",dict(editing=True)),("main",{})):
            with self.subTest(screen), patch.object(Conversation,"ask") as ask, patch("moviemaker.chat.Chat._setup_offered",return_value=False):
                self.panel(screen).submit("明るさはいくつ?",True)
                ask.assert_called_once_with("新しい動画",**told)

    def test_unlisted_questions_about_the_use_come_with_where_to_look(self):
        """一覧に無い使い方の質問はモデルが答えるので、正しい案内の場所を、答えの前に付ける。"""
        for text in ("Macでも使える?","会員登録は必要?","緑の背景を抜ける?","作成ボタンを押しても反応しない","フェードアウトのやり方","AIの準備って何?",
                     "履歴を消したい","音が出ない","途中でやめるには?","作った動画を売ってもいい?","撮った動画を編集できますか"):
            with self.subTest(text):
                told = self.told_by_the_model(text,"はい。")
                self.assertIn("使い方は、最初の画面のヘルプメニューの「はじめに・使い方…」",told)
                self.assertTrue(told.endswith("\nはい。"))
        self.assertEqual(self.told_by_the_model("海の動画のアイデアをください","波と夕日。"),"相談（編集なし）  波と夕日。")

    def told_by_the_model(self, text, reply):
        """モデルが reply と答えたときに、相談の欄に出る文。"""
        from unittest.mock import Mock
        panel = self.panel()
        session = panel.session
        session.process = Mock()
        session.process.state.return_value = QProcess.NotRunning
        session.process.readAllStandardOutput.return_value = json.dumps(reply).encode()
        session.process.readAllStandardError.return_value = b""
        with patch("moviemaker.chat.ai_python",return_value="python"), patch.object(panel,"_setup_offered",return_value=False):
            panel.submit(text,True)
        session.finish(0,None)
        return session.entries[-1]["content"]

    def unreachable_talk(self, answer, stop=False):
        """直接つなぐと取得できない PC で相談する。(動かした回数, 最後の文, 覚えたつなぎ方) を返す。"""
        import os
        import sys
        import time
        from moviemaker import debuglog, net_route
        session = self.panel().session
        session.entries = []
        session.post("波","user")
        worker = ("import json, os, sys; proxy = os.environ.get('HTTPS_PROXY')\n"
                  "if proxy != 'http://px' + '01.corp.example:8080': raise ConnectionError('Max retries exceeded ' + str(proxy))\n"
                  "print(json.dumps('ok'))")
        asked = [sys.executable,"-c","import time; time.sleep(60)" if stop else f"print({answer!r})"]
        real, started = session.process.start, []

        def start(program, arguments):
            started.append(arguments)
            real(program,["-c",worker] if arguments[0]=="-B" else arguments)
        clean = {name:value for name,value in os.environ.items() if name.upper() not in (*net_route.PROXIES,*net_route.CERTIFICATES)}
        with patch.dict(os.environ,clean,clear=True), patch.object(net_route,"WINDOWS",True), patch.object(net_route,"_kept",{}), \
                patch.object(net_route,"ask_command",return_value=asked), patch.object(debuglog,"write") as log, \
                patch.object(net_route.urllib.request,"getproxies",return_value={}), \
                patch("moviemaker.chat.ai_python",return_value=sys.executable), patch.object(session.process,"start",start):
            session.ask("")
            end = time.monotonic()+60
            while session.entries[-1]["role"]=="user" and time.monotonic()<end:
                QCoreApplication.processEvents()
                time.sleep(.01)
                if stop and len(started)==2 and session.process.state()==QProcess.Running and not session.stopped:
                    session.stopped = True
                    session.process.kill()
            for name in ("px01","other.example"):
                self.assertNotIn(name,str(log.call_args_list))
            return len(started),session.entries[-1]["content"],net_route._kept

    def test_a_talk_connects_through_the_proxy_that_only_windows_knows(self):
        started,said,kept = self.unreachable_talk("ROUTE http://px01.corp.example:8080/")
        self.assertEqual(started,3)
        self.assertTrue(said.endswith("ok"),said)
        self.assertEqual(kept["HTTPS_PROXY"],"http://px01.corp.example:8080")

    def test_a_talk_that_no_way_helps_tells_the_first_failure(self):
        for answer,runs in (("ROUTE direct",2),("",2),("ROUTE http://other.example:8080/",3)):
            with self.subTest(answer=answer):
                started,said,kept = self.unreachable_talk(answer)
                self.assertEqual((started,kept),(runs,{}))
                self.assertIn("ダウンロードできませんでした",said)

    def test_a_talk_can_be_stopped_while_windows_is_asked(self):
        started,said,kept = self.unreachable_talk("",stop=True)
        self.assertEqual((started,said,kept),(2,"相談を停止しました。",{}))

    def test_talks_about_the_work_go_to_the_model(self):
        from moviemaker.chat_guide import topic
        for text in ("海の動画のアイデアをください","夕焼けの海の動画に合う字幕を 1 つ考えてください。","春の公園の動画でおすすめの構図は?",
                     "暗い森を歩く場面の見せ方","猫が主人公の短い話を考えて","字幕を考えて",
                     # 使い方の語が入っていても、作品の場面を書いた文
                     "雨が止まった瞬間をどう描く?","失敗した主人公が立ち直る話を作って","友達と共有する思い出の動画、内容どうしよう",
                     "縦に長い塔を登る動画を作りたい","無料のコーヒーを配る店員の動画","ネットで人気の猫の動画を作りたい","夕日の色が変わっていく動画にしたい",
                     "曲が静かに始まる冒頭にしたいけど何を映す?","怖い動画を作りたい、何を入れたらいい?","猫が寝ている絵をどう動かすと可愛い?",
                     "マグネットの動画","字幕を入れたい場面はどこがいい?","顔が崩れるホラー演出","何を作れば喜ばれる?","保存食の紹介動画","海の動画を作りたい",
                     "暗くなる空に花火","ケーキをカットする手元","字幕付きの古い映画を見る老人","効果音が鳴る舞台","木の葉が落ちる動画"):
            with self.subTest(text):
                self.assertEqual(topic(text),"")

    def test_every_name_in_the_guide_is_on_the_screen(self):
        """案内が、無いボタンや、前の名前のボタンを教えないことを確かめる。"""
        import re
        from moviemaker import chat_guide
        folder = Path(chat_guide.__file__).parent
        screens = "".join(path.read_text(encoding="utf-8") for path in folder.glob("*.py") if path.name != "chat_guide.py")
        examples = {"8秒","2秒","別案","少し明るく","冒頭1秒カット","2秒から4秒をカット","こんにちは","風だけ弱く","視線は右へ",
                    "有料・Google に送信","文章から動画","画像から動画","立ち絵の待機","ビデオ","夕暮れの海岸に白い波が打ち寄せる 4秒"}
        for name,_words,reply in chat_guide._TOPICS:
            for text in reply.values() if isinstance(reply,dict) else (reply,):
                for word in set(re.findall("「([^」]*)」",text))-examples:
                    with self.subTest(topic=name,word=word):
                        self.assertTrue(any(mark+word+end in screens for mark in '"「' for end in '"」…'),word)

    def test_the_answer_follows_the_screen(self):
        from moviemaker.chat_guide import answer
        self.assertIn("「＋ 素材を追加」",answer("もっと長くしたい","studio"))
        self.assertIn("「＋ 場面」",answer("もっと長くしたい","story"))

    def test_the_guide_is_short_enough_to_be_read_without_scrolling(self):
        """1366x768 の画面で、案内の初めから終わりまでが欄に収まる長さにする。文字の幅は PC で違うので、文字と行の数で確かめる。"""
        from moviemaker import chat_guide
        for name,_words,reply in chat_guide._TOPICS:
            for text in reply.values() if isinstance(reply,dict) else (reply,):
                with self.subTest(topic=name):
                    self.assertLessEqual(len(text),180)
                    self.assertLessEqual(text.count("\n"),4)

    def test_only_a_repeated_end_is_taken_from_the_reply_of_the_model(self):
        from moviemaker.chat_guide import tidied
        self.assertEqual(tidied("1. **波の音**\n2. 夕日\n3. 夕日\n4. 夕日"),"1. 波の音\n2. 夕日")
        self.assertEqual(tidied("朝\n効果\n夜\n効果"),"朝\n効果\n夜\n効果")
        self.assertEqual(tidied(" "),"")

    def test_a_reply_cut_at_the_limit_ends_at_a_sentence(self):
        from moviemaker.chat_worker import whole_part
        self.assertEqual(whole_part("海が光る。\n次に、船が"),"海が光る。")
        self.assertEqual(whole_part("海が"),"海が")

    def test_what_is_told_is_read_in_the_right_direction(self):
        from dataclasses import replace
        from moviemaker.chat_guide import reading
        clip = Clip("a.mp4",5000,5000,True)
        for text,expected in (("暗くて顔が見えない","明るさ10%"),("ちょっと眩しい","明るさ-10%"),("色が派手すぎる","彩度85%"),
                              ("色が薄い","彩度115%"),("声が小さくて聞こえない","音量120%"),("うるさい","音量80%"),("耳が痛いくらいの音量","音量80%"),("速すぎて目が回る","0.8倍"),
                              ("テンポが悪い","1.25倍"),("ザラザラしてる","ノイズ軽減"),("昔の映画みたいに","セピア"),("もう少し柔らかい雰囲気に","コントラスト90%")):
            with self.subTest(text):
                self.assertEqual(reading(text,clip),expected)
        self.assertEqual(reading("暗い",replace(clip,brightness=95)),"明るさ100%")
        for text in (*self.NOT_TOLD,"2番が暗い","フェードが遅い","昔の映画みたいにしないで"):
            with self.subTest(text):
                self.assertEqual(reading(text,clip),"")
        # 音の無い動画と、BGM のある動画では、どの音を変えるか決められない
        self.assertEqual(reading("うるさい",replace(clip,audio=False)),"")
        self.assertEqual(reading("うるさい",clip,music=True),"")

    # 様子の語が入っていても、打ち消し、別の動詞、別の対象、褒めた言い方、番号のある文
    NOT_TOLD = ("夜っぽさをなくして","昔っぽさをなくして","派手さが足りない","くっきりしすぎ","柔らかすぎる","見えにくい所をカットして","暗い場面を消して",
                "うるさい所をカットして","古い部分を消して","顔が見えないから大きくして","字幕が小さくて見えない","字幕が見えにくい","やさしい音にして",
                "早口すぎて聞き取れない","うるさくない?","暗くていい感じ","背景が暗い","字幕の色が薄い","暗すぎるくらいがいい",
                "色が派手すぎるのは嫌","明るすぎて字幕が見えない","レトロな感じはやめて")

    def test_a_word_inside_another_request_does_not_decide_the_change(self):
        s = self.studio()
        before,session = s.movie,s.chat_panel.session
        with patch("moviemaker.chat.ai_python",return_value="python"), patch.object(session.process,"start") as start, \
                patch.object(s.chat_panel,"offer_reading",return_value=False):
            for text in self.NOT_TOLD:
                with self.subTest(text):
                    start.reset_mock()
                    s.chat_panel.submit(text)
                    start.assert_called_once()  # 決めずに、モデルへ渡す
                    self.assertIsNone(getattr(s,"proposal",None))
        self.assertIs(s.movie,before)

    def test_what_the_screen_can_do_is_not_refused_as_impossible(self):
        s = self.studio()
        session = s.chat_panel.session
        with patch("moviemaker.chat.ai_python",return_value="python"), patch.object(session.process,"start") as start, \
                patch.object(s.chat_panel,"offer_reading",return_value=False):
            for text in ("写真を足して","素材を追加して","縦横比を変えて","サイズを変えて","タイトルを入れて","エフェクトを足して","トランジションを入れて",
                         "尺を詰めて","真ん中を消して","黒いしみを消して","背景を消して","逆さに流れるようにして"):
                with self.subTest(text):
                    start.reset_mock()
                    s.chat_panel.submit(text)
                    start.assert_called_once()
                    self.assertNotIn("できません",session.entries[-1]["content"])

    def test_a_told_problem_is_read_before_the_setup_of_the_ai(self):
        from moviemaker.ai_movie import NO_AI_PYTHON
        s = self.studio()
        session = s.chat_panel.session
        with patch("moviemaker.chat.ai_python",side_effect=RuntimeError(NO_AI_PYTHON)), patch.object(s.chat_panel,"offer_reading") as offered:
            s.chat_panel.submit("色が派手すぎる")
            self.assertIn("彩度85%",session.entries[-1]["content"])
            s.chat_panel.submit("それで")
            self.assertEqual(s.current().saturation,85)
            s.chat_panel.submit("BGMってどうやって入れるの")
            self.assertIn("音楽を選ぶ",session.entries[-1]["content"])
            offered.assert_not_called()

    def test_the_first_screen_opens_the_editor_for_a_told_problem(self):
        from moviemaker.chat import unreadable
        s = self.studio()
        self.assertFalse(unreadable(s,"色が派手すぎる"))
        self.assertTrue(unreadable(s,"字幕が見えにくい"))

    def studio(self):
        from moviemaker.chat import Chat
        settings = QSettings(str(self.folder()/"app.ini"),QSettings.IniFormat)
        editor = Editor(settings)
        self.addCleanup(editor.deleteLater)
        s = Studio(settings,editor)
        self.addCleanup(s.deleteLater)
        s.commit(Movie((Clip("a.mp4",5000,5000,True),)),0)
        self.enterContext(patch.object(s,"isVisible",return_value=True))
        s.chat_panel = Chat(editor.conversation,lambda text:studio_command(s,text),lambda:"","studio")
        return s

    def test_a_told_problem_becomes_a_proposal_without_the_model(self):
        s = self.studio()
        before,session = s.movie,s.chat_panel.session
        with patch("moviemaker.chat.ai_python",return_value="python"), patch.object(session.process,"start") as start, \
                patch.object(s.chat_panel,"offer_reading") as offered:
            s.chat_panel.submit("色が派手すぎる")
            self.assertIn("彩度85%",session.entries[-1]["content"])
            self.assertIs(s.movie,before)
            s.chat_panel.submit("それで")
            self.assertEqual(s.current().saturation,85)
            s.chat_panel.submit("BGMってどうやって入れるの")
            self.assertIn("音楽を選ぶ",session.entries[-1]["content"])
            start.assert_not_called()
            offered.assert_not_called()

    def test_only_the_end_is_not_applied_to_the_whole_clip(self):
        s = self.studio()
        before = s.movie
        for text in ("最後だけゆっくり","最初だけ速くして","終わりのほうだけ暗く"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"秒を付けて"):
                studio_command(s,text)
        self.assertIs(s.movie,before)
        # 秒の書いてある文には、秒を付けるように言わない
        studio_command(s,"最初の1秒だけ明るく、最後だけ暗く")
        self.assertEqual([c.brightness for c in s.movie.clips],[5,0])
        s.commit(before,0)
        with patch.object(s.chat_panel,"offer_reading",return_value=True):
            self.assertEqual(studio_command(s,"最後だけ1秒カット"),"")
        studio_command(s,"最後の2秒だけゆっくり")
        self.assertEqual([c.speed for c in s.movie.clips],[1,.75])

    def test_a_part_of_the_time_without_seconds_changes_nothing(self):
        """B-211: 「最後をゆっくり」は、クリップの全体に掛けずに、秒の付け方を返す。"""
        s = self.studio()
        before = s.movie
        for text in ("最後をゆっくり","最後をゆっくりにして","最後はゆっくりにして","最後ゆっくり","最後の方をゆっくり再生して","最後のところをスローに",
                     "最後をスローモーションにして","ラストをスローにしてください","途中からゆっくりにして","最初を速くして","終わりを少し暗くしてほしい",
                     "最後をモノクロに","最後だけ白黒にして","1番の最後をゆっくり","最後をゆっくりにして、明るくして","明るくして、最後をゆっくりにして",
                     "明るくして最後をゆっくりにして","最後をゆっくりにして字幕「おわり」","最後の音を消して","最後の音を小さくして",
                     "最後だけゆっくりにできますか","最後の数秒をゆっくり","後ろだけゆっくり"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"何も変更していません.*秒を付けて"):
                studio_command(s,text)
            self.assertIs(s.movie,before)

    def test_a_part_of_the_picture_changes_nothing(self):
        """B-211: 「背景をぼかして」は、画面の全体に掛けずに、できないことと、全体に掛ける言い方を返す。"""
        s = self.studio()
        before = s.movie
        for text,part,whole in (("背景をぼかして","背景","ぼかして"),("背景だけぼかして","背景","ぼかして"),("背景をもっとぼかしてください","背景","ぼかして"),
                                ("背景ぼかして","背景","ぼかして"),("背景にぼかしを入れて","背景","ぼかして"),("後ろをぼかして","後ろ","ぼかして"),
                                ("人物以外をぼかして","人物以外","ぼかして"),("顔をぼかして","顔","ぼかして"),("背景を暗くして","背景","暗くして"),
                                ("背景をモノクロにして","背景","モノクロにして"),("背景だけ白黒に","背景","白黒にして"),("猫だけ明るくして","猫","明るくして"),
                                ("右側だけ暗くして","右側","暗くして"),("空だけ鮮やかに","空","鮮やかにして"),
                                ("右の猫だけ明るくして","右の猫","明るくして"),("背景だけ速くして","背景","速くして"),("明るくして背景をぼかして","背景","ぼかして"),
                                ("背景をぼかして、明るくして","背景","ぼかして"),("字幕「夜」を入れて背景をぼかして","背景","ぼかして")):
            with self.subTest(text), self.assertRaises(ValueError) as refused:
                studio_command(s,text)
            self.assertIs(s.movie,before)
            message = str(refused.exception)
            self.assertIn(f"「{part}」だけ",message)
            self.assertIn("何も変更していません",message)
            self.assertIn(f"「{whole}」と送ってください",message)
            studio_command(s,whole)  # 返事に書いた言い方が、そのまま通る
            self.assertIsNot(s.movie,before)
            s.commit(before,0)

    def test_a_part_is_refused_however_the_request_is_worded(self):
        """B-211: 前に短い語が付いても、項目の名前や倍率で頼んでも、一部だけの頼みは全体に掛けない。"""
        s = self.studio()
        before = s.movie
        for text,part,whole in (("もっと背景をぼかして","背景","ぼかして"),("少しだけ背景をぼかして","背景","ぼかして"),("あと背景もぼかして","背景","ぼかして"),
                                ("できれば背景をぼかして","背景","ぼかして"),("主役が目立つように背景をぼかして","背景","ぼかして"),
                                ("背景をぼかしてもらえますか","背景","ぼかして"),("背景をぼかしていただけますか","背景","ぼかして"),
                                ("背景の明るさを下げて","背景","明るさを下げて"),("背景の彩度を高くして","背景","彩度を高くして"),
                                ("背景のコントラストを上げて","背景","コントラストを上げて"),("背景の色を鮮やかにして","背景","鮮やかにして"),
                                ("背景を薄暗くして","背景","薄暗くして"),("背景を0.5倍速にして","背景","0.5倍速にして"),("猫だけ明るさを上げて","猫","明るさを上げて"),
                                ("周辺を暗くして","周辺","暗くして"),("四隅を暗くして","四隅","暗くして"),("画面の右を暗くして","画面の右","暗くして"),
                                ("女の子以外を暗くして","女の子以外","暗くして"),("主人公だけ明るくして","主人公","明るくして"),
                                # ぼかす頼みは、一覧に無い物でも、動画やクリップを指す名前でなければ掛けない
                                ("子供の顔をぼかして","子供の顔","ぼかして"),("右下のロゴをぼかして","右下のロゴ","ぼかして"),("名前をぼかして","名前","ぼかして"),
                                ("背景をしっかりぼかして","背景","ぼかして"),("背景に軽くぼかしを入れて","背景","ぼかして"),("背景をすごく暗くして","背景","暗くして"),
                                ("顔だけもう少しだけ明るくして","顔","明るくして"),("背景の方を暗くして","背景","暗くして"),("背景のみぼかして","背景","ぼかして"),
                                ("猫のところだけ明るくして","猫","明るくして"),("右のほうだけ暗くして","右","暗くして"),
                                ("机の上の書類をぼかして","机の上の書類","ぼかして"),("光っているものだけ明るく","光っているもの","明るくして")):
            with self.subTest(text), self.assertRaises(ValueError) as refused:
                studio_command(s,text)
            self.assertIs(s.movie,before)
            self.assertIn(f"「{part}」だけを変えることはできない",str(refused.exception))
            self.assertIn(f"「{whole}」と送ってください",str(refused.exception))
            studio_command(s,whole)
            self.assertIsNot(s.movie,before)
            s.commit(before,0)
        for text in ("それと最後をゆっくり","今の動画の最後をゆっくり","冒頭1秒カットして最後をゆっくり","最初の2秒を削除して、最後をゆっくり","最後の明るさを上げて","最後だけ明るさを上げて",
                     "最後の速度を下げて","最後のスピードを落として","最後を0.5倍速にして","最後だけ音を消して","最後をスロー再生にして",
                     "終盤をゆっくり","真ん中あたりをゆっくり","最初と最後をゆっくり"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"何も変更していません.*秒"):
                studio_command(s,text)
            self.assertIs(s.movie,before)

    def test_from_the_start_means_the_whole(self):
        """「最初から明るくして」は、初めから通して明るくする頼みで、「最初だけ」ではない。"""
        for text,key,value in (("最初から明るくして","brightness",5),("最初からゆっくり再生して","speed",.75),("最初からぼかして","effect","ぼかし"),
                               ("最初から白黒にして","effect","モノクロ"),("最初から速くして","speed",1.25),("冒頭から明るくして","brightness",5),
                               ("最初から最後まで明るくして","brightness",5)):
            s = self.studio()
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual([getattr(c,key) for c in s.movie.clips],[value])

    def test_names_of_the_whole_and_degrees_are_not_parts(self):
        """動画やクリップを指す名前、ファイル名、「できるだけ」のような程度は、全体への頼みとして読む。"""
        s = self.studio()
        name = Path(s.movie.clips[0].path).name
        for text in ("犬の動画をぼかして","海のシーンをぼかして","写真をぼかして","これをぼかして","今のをぼかして","選んだ部分をぼかして","1番をぼかして",
                     "ピントをぼかして","とてもぼかして","強めにぼかして","今度はぼかして","字幕以外をぼかして",name+"をぼかして",Path(name).stem+"をぼかして",
                     "できるだけ明るくして","なるべく明るくして","1段階だけ明るくして","10%だけ明るく","速度だけ速くして","色だけ鮮やかに","女の子を明るくして",
                     "猫の明るさを上げて","背景が暗いので明るくして","手前から奥まで明るくして","0秒から最後まで明るく"):
            before = s.movie
            with self.subTest(text):
                studio_command(s,text)
                self.assertIsNot(s.movie,before)
            s.commit(before,0)

    def test_only_with_an_item_or_a_degree_is_not_a_part(self):
        """「だけ」は項目や程度にも付く。物の名前でなければ、今までどおり掛ける。"""
        s = self.studio()
        for text in ("速さだけ速くして","動きだけスローにして","テンポだけ速くして","見た目だけ明るくして","雰囲気だけ明るくして","トーンだけ暗く",
                     "画質だけシャープに","2割だけ明るく","20だけ明るくして","クリップ1をぼかして","今の部分だけ明るく","一番目だけ明るく","一番目をぼかして",
                     "イラストを明るくして","イラストをゆっくりにして","イラストをぼかして","字幕を上に 明るくして","字幕「夜の海」を下に\n白黒にして",
                     "派手にぼかして","全体を派手にぼかして","たくさんぼかして","強目にぼかして","1番の方をぼかして","動画自体をぼかして","画面の中をぼかして",
                     "1クリップ目だけ明るくして","最初のほうから明るくして","最後のを無音にして",
                     "この1本だけ明るく","録画をぼかして","残りをぼかして","本編をぼかして","風景をぼかして"):
            before = s.movie
            with self.subTest(text):
                studio_command(s,text)
                self.assertIsNot(s.movie,before)
            s.commit(before,0)

    def test_the_name_of_a_half_may_be_longer(self):
        for text,key,values in (("後半部分だけ明るくして","brightness",[0,5]),("前半部分だけ速くして","speed",[1.25,1]),("後半のほうだけゆっくり","speed",[1,.75]),
                                ("前半部分をぼかして","effect",["ぼかし","なし"]),("前半分をぼかして","effect",["ぼかし","なし"])):
            s = self.studio()
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual([getattr(c,key) for c in s.movie.clips],values)

    def test_silence_and_other_words_for_the_start_need_seconds(self):
        s = self.studio()
        before = s.movie
        for text in ("最後だけ無音に","最後を無音にして","最後だけミュート","最後の音をなくして","初めをゆっくり","はじめをゆっくり","始まりをゆっくり",
                     "はじめだけ明るく","最後をめっちゃゆっくりにして","最後だけもう少し暗くして","最後のみゆっくり","最後の速さを下げて"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"何も変更していません.*秒"):
                studio_command(s,text)
            self.assertIs(s.movie,before)
        for text in ("無音にして","ミュートして","はじめからゆっくり再生して"):
            with self.subTest(text):
                studio_command(s,text)
                self.assertIsNot(s.movie,before)
            s.commit(before,0)

    def test_a_range_with_only_one_end_reaches_the_end_of_the_clip(self):
        """B-213: 秒で始まりか終わりだけを書いた頼みは、クリップの始まりか終わりまでに掛ける。"""
        for text,key,values in (("3秒までゆっくり","speed",{0:.75,3:1}),("3秒までゆっくりにして","speed",{0:.75,3:1}),("3秒まで、明るくして","brightness",{0:5,3:0}),
                                ("2秒より前を暗くして","brightness",{0:-5,2:0}),("最初から3秒まで明るくして","brightness",{0:5,3:0}),("最初から3秒をゆっくり","speed",{0:.75,3:1}),
                                ("開始3秒まで明るくして","brightness",{0:5,3:0}),("5秒の動画を3秒まで明るくして","brightness",{0:5,3:0}),
                                ("2秒以降の音を消して","volume",{0:100,2:0}),("2秒以降は無音にして","volume",{0:100,2:0}),("3秒以降の明るさを20上げて","brightness",{0:0,3:20}),
                                ("3秒からゆっくりにして","speed",{0:1,3:.75}),("三秒からゆっくりにして","speed",{0:1,3:.75}),("3秒以降を明るく","brightness",{0:0,3:5}),
                                ("3秒から最後までゆっくり","speed",{0:1,3:.75}),("2.5秒から明るく","brightness",{0:0,2.5:5}),("二秒半から明るく","brightness",{0:0,2.5:5}),
                                ("3秒より後ろを暗く","brightness",{0:0,3:-5}),("3秒以降をぼかして","effect",{0:"なし",3:"ぼかし"}),("3秒からゆっくりにできますか","speed",{0:1,3:.75}),
                                ("暗いので3秒以降を明るくして","brightness",{0:0,3:5}),("字幕「夜」を3秒から出して","caption",{0:"",3:"夜"}),
                                ("残り2秒を明るく","brightness",{0:0,3:5}),("残り2秒から明るく","brightness",{0:0,3:5}),
                                ("一秒から三秒を明るく","brightness",{0:0,1:5,3:0}),("1秒から3秒だけ明るく","brightness",{0:0,1:5,3:0}),("5秒まで明るくして","brightness",{0:5})):
            s = self.studio()
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual({c.start/1000:getattr(c,key) for c in s.movie.clips},values)
                self.assertEqual(s.movie.clips[-1].end,5000)

    def test_a_range_with_only_one_end_is_counted_on_the_named_clip(self):
        s = self.studio()
        two = Movie((Clip("a.mp4",5000,5000,True,speed=.75),Clip("b.mp4",4000,4000,True)))
        for text,values in (("2番の2秒以降を暗く",[("a.mp4",0,0),("b.mp4",0,0),("b.mp4",2000,-5)]),("最後のクリップの2秒以降を暗く",[("a.mp4",0,0),("b.mp4",0,0),("b.mp4",2000,-5)]),
                            ("4秒以降を暗く",[("a.mp4",0,0),("a.mp4",3000,-5),("b.mp4",0,0)])):  # 0.75 倍速の 4 秒は、元の動画の 3 秒
            s.commit(two,0)
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual([(c.path,c.start,c.brightness) for c in s.movie.clips],values)
        s.commit(two,0)
        for text in ("全部の2秒以降を暗く","次の動画の2秒以降を暗く","3番の2秒以降を暗く"):
            with self.subTest(text), self.assertRaises(ValueError):
                studio_command(s,text)
            self.assertIs(s.movie,two)

    def test_a_range_that_is_not_one_place_changes_nothing(self):
        s = self.studio()
        before = s.movie
        for text in ("3秒まで明るく、それ以降は暗く","3秒まで明るく、3秒から暗く","1秒から3秒を明るく、4秒以降を暗く","音を消して、2秒以降を明るくして","3秒まで明るくしてフェードアウト",
                     "10秒から明るくして","3秒だけ明るく","3秒前まで明るく","最初の3秒以降を暗く","3秒まで以外を暗く","一秒から三秒以外を暗くして","途中までゆっくり","二三秒から明るく","1.2.3秒まで明るく"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"秒"):
                studio_command(s,text)
            self.assertIs(s.movie,before)

    def test_seconds_that_are_not_a_range_are_read_as_before(self):
        """理由の中の秒、始める位置、フェードの秒は、変える範囲ではない。字幕の文の秒も読まない。"""
        for text,key,value in (("3秒から暗くなるので明るくして","brightness",5),("3秒まで暗いので明るくして","brightness",5),("3秒から始めて明るくして","brightness",5),
                               ("2秒からフェードアウトして","fade",True),("字幕「3秒からゆっくり」","caption","3秒からゆっくり"),("0秒から最後まで明るく","brightness",5),
                               ("5秒の動画の音を消して","volume",0),("十分に明るくして","brightness",5)):
            s = self.studio()
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual([getattr(c,key) for c in s.movie.clips],[value])

    def test_cutting_a_range_in_kanji_is_not_told_as_undone(self):
        s = self.studio()
        self.assertNotIn("できなかった分",studio_command(s,"一秒から三秒をカットして"))
        self.assertEqual([(c.start,c.end) for c in s.movie.clips],[(0,1000),(3000,5000)])

    def test_a_part_before_a_comma_and_other_words_for_the_ends_are_refused(self):
        """B-213: 読点で切った頼みと、末尾や先頭も、一部だけの頼みとして断る。"""
        s = self.studio()
        before = s.movie
        for text in ("背景、ぼかして","背景は、もっとぼかして","明るくして、背景、ぼかして","猫だけ、明るくして","最後、ゆっくり","最後、音を消して",
                     "末尾をゆっくり","末尾だけ無音に","末尾の音を消して","先頭だけ明るく","先頭を速くして","中ほどだけ暗く","半分から明るく"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"何も変更していません"):
                studio_command(s,text)
            self.assertIs(s.movie,before)
        for text in ("最後に、明るくして","もっと、明るくして","背景、暗いので明るくして","字幕は下、明るくして","先頭から明るくして","末尾2秒を明るく","全体を、ぼかして"):
            with self.subTest(text):
                studio_command(s,text)
                self.assertIsNot(s.movie,before)
            s.commit(before,0)

    def test_the_number_of_a_file_name_is_not_an_amount(self):
        for text,value in (("IMG_0012だけ明るくして",5),("IMG_0012.MP4だけ明るくして",5),("DSC0042だけ暗くして",-5),("IMG-0042だけ暗くして",-5),("0012だけ明るくして",5),
                           ("12だけ明るくして",12),("img_0042を10だけ明るくして",10),("10%だけ明るく",10)):
            s = self.studio()
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual([c.brightness for c in s.movie.clips],[value])

    def test_only_an_effect_can_be_taken_off(self):
        """「ぼかしだけやめて」は、ぼかしを外す頼みで、掛ける頼みではない。"""
        s = self.studio()
        plain = s.movie
        blurred = Movie((Clip("a.mp4",5000,5000,True,effect="ぼかし",fade=True,caption="朝"),))
        for text,key,value in (("ぼかしだけやめて","effect","なし"),("ぼかし、やめて","effect","なし"),("ぼかしを取って","effect","なし"),("ぼかしをなくして","effect","なし"),
                               ("ぼかし効果だけなしに","effect","なし"),("フェードだけやめて","fade",False),("字幕だけ消して","caption","")):
            with self.subTest(text):
                s.commit(blurred,0)
                studio_command(s,text)
                self.assertEqual(s.movie,Movie((replace(blurred.clips[0],**{key:value}),)))
                s.commit(plain,0)
                self.assertIn("同じ設定",studio_command(s,text))
                self.assertIs(s.movie,plain)
        studio_command(s,"ぼかしだけ入れて")
        self.assertEqual(s.current().effect,"ぼかし")

    def test_the_side_to_keep_is_not_changed(self):
        """B-213: 変えないと書いた側にだけ掛けると、頼みと逆になる。変える側も秒で書いてあれば、そこに掛ける。"""
        s = self.studio()
        before = s.movie
        for text in ("3秒まで普通で、あとはゆっくり","3秒まで普通に、それ以降ゆっくり","3秒まで普通であとはゆっくり","2秒まではそのままで、暗くして","2秒以降はそのままで、明るくして","2秒以降はそのままで明るくして",
                     "3秒以降はそのままで、音を消して","明るくして、3秒以降はそのままで","3秒まで普通の速さで、あとはゆっくり","1秒から3秒はそのままで、明るくして","最初の2秒はそのままで、暗くして","最後の2秒は普通で、ゆっくり"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"何も変更していません"):
                studio_command(s,text)
            self.assertIs(s.movie,before)
        for text,key,values in (("3秒まで普通で、3秒からゆっくり","speed",{0:1,3:.75}),("3秒以降を明るくして、3秒まではそのままで","brightness",{0:0,3:5}),
                                ("1秒から3秒を明るくして、3秒以降はそのままで","brightness",{0:0,1:5,3:0}),("1秒から3秒を明るくして、あとはそのままで","brightness",{0:0,1:5,3:0}),
                                ("2秒以降をそのまま明るくして","brightness",{0:0,2:5}),("3秒以降はそのままで、フェードアウトして","fade",{0:True})):
            s.commit(before,0)
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual({c.start/1000:getattr(c,key) for c in s.movie.clips},values)

        s.commit(replace(before,music="b.mp3"),0)
        studio_command(s,"3秒以降はそのままで、BGMを小さくして")
        self.assertEqual((s.movie.level,len(s.movie.clips)),(15,1))

    def test_a_length_to_reach_is_not_a_range(self):
        """「3秒になるまで速くして」は長さの目標で、変える範囲ではない。長さから速さは決められないので、言い方を返す。"""
        s = self.studio()
        before = s.movie
        for text in ("3秒になるまで速くして","10秒になるまでゆっくり","全体を3秒になるまで速くして","8秒まで長くなるようにゆっくりして","3秒まで短くなるように速くして"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"倍速.*何も変更していません"):
                studio_command(s,text)
            self.assertIs(s.movie,before)
        for text,key,values in (("3秒になるまで明るくして","brightness",{0:5,3:0}),("全体を1.5倍速にして","speed",{0:1.5})):
            s.commit(before,0)
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual({c.start/1000:getattr(c,key) for c in s.movie.clips},values)

    def test_a_range_told_as_the_reason_is_asked_back(self):
        s = self.studio()
        before = s.movie
        for text in ("3秒以降が暗いので明るくして","3秒以降が長いので速くして","3秒までは静かなので音を大きくして"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"0秒から3秒.*何も変更していません"):
                studio_command(s,text)
            self.assertIs(s.movie,before)
        studio_command(s,"3秒以降が暗いので3秒以降を明るくして")
        self.assertEqual([(c.start,c.brightness) for c in s.movie.clips],[(0,0),(3000,5)])

    def test_other_ways_to_write_the_seconds(self):
        """波ダッシュ（U+301C）と全角チルダ、再生位置と同じ「分:秒」、「終わる2秒前から」。"""
        for text,key,values in (("3秒\u301c最後まで明るく","brightness",{0:0,3:5}),("3秒\u301c明るく","brightness",{0:0,3:5}),("\u301c3秒を明るく","brightness",{0:5,3:0}),
                                ("3秒\uff5e明るく","brightness",{0:0,3:5}),("最初\u301c3秒を明るく","brightness",{0:5,3:0}),
                                ("0:03から明るくして","brightness",{0:0,3:5}),("00:02以降の音を消して","volume",{0:100,2:0}),("0:01から0:03を明るく","brightness",{0:0,1:5,3:0}),
                                ("0:03までゆっくり","speed",{0:.75,3:1}),("00:02.50から明るく","brightness",{0:0,2.5:5}),
                                ("終わる2秒前から暗くして","brightness",{0:0,3:-5}),("終了2秒前からゆっくり","speed",{0:1,3:.75}),("最後の2秒前から暗くして","brightness",{0:0,3:-5}),
                                ("終わる二秒前から暗くして","brightness",{0:0,3:-5})):
            s = self.studio()
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual({c.start/1000:getattr(c,key) for c in s.movie.clips},values)
        s = self.studio()
        before = s.movie
        with self.assertRaisesRegex(ValueError,"秒"):
            studio_command(s,"1:00以降を暗く")
        self.assertIs(s.movie,before)

    def test_words_that_only_look_like_taking_an_effect_off(self):
        """「消音」「止め絵」は外す言葉ではなく、「取っておいて」は残す頼み。"""
        s = self.studio()
        for text in ("モノクロ、消音","モノクロ、消音にして","モノクロ、止め絵っぽく","モノクロを取っておいて","モノクロ、取っておいて"):
            for effect in ("なし","モノクロ"):
                s.commit(Movie((Clip("a.mp4",5000,5000,True,effect=effect),)),0)
                with self.subTest(text,effect=effect):
                    studio_command(s,text)
                    self.assertEqual(s.current().effect,"モノクロ")
        blurred = Movie((Clip("a.mp4",5000,5000,True,effect="ぼかし"),))
        for text,values in (("ぼかしは取っておいて明るくして",[(0,"ぼかし",5)]),("ぼかし、やめて明るくして",[(0,"なし",5)]),("ぼかし、なしで",[(0,"なし",0)]),
                            ("2秒までのぼかしを取って",[(0,"なし",0),(2000,"ぼかし",0)]),("2秒以降のぼかしを消して",[(0,"ぼかし",0),(2000,"なし",0)]),
                            ("最後の2秒のぼかしを消して",[(0,"ぼかし",0),(3000,"なし",0)])):
            s.commit(blurred,0)
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual([(c.start,c.effect,c.brightness) for c in s.movie.clips],values)

    def test_the_side_that_is_not_written_is_never_guessed(self):
        """変えない側を秒で書いた頼みと、長さの目標は、逆の側や途中までに掛けずに断る。"""
        s = self.studio()
        before = s.movie
        for text in ("3秒まで標準の速さで、あとはゆっくり","3秒までいい感じで、あとは暗くして","3秒まではOKで、残りを明るくして","3秒までカラーで、あとはモノクロ",
                     "3秒まで普通に再生して、あとはゆっくり","3秒まで待ってから暗くして","3秒まで見せて、そのあと暗くして","3秒以降は問題ないので、それより前を明るくして",
                     "3秒まで伸ばしたいのでゆっくりにして","3秒まで長くするためにゆっくりにして","3秒まで縮むように速くして","3秒まで収まるように速くして"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"何も変更していません"):
                studio_command(s,text)
            self.assertIs(s.movie,before)

    def test_a_written_side_is_changed_when_the_rest_stays(self):
        for text,values in (("3秒まで明るく、残りはそのまま",[5,0]),("3秒まで明るくして、あとはそのまま",[5,0]),("3秒以降を明るくして",[0,5]),
                            ("3秒以降が暗いので全体を明るくして",[5]),("18:30から撮った夕焼けを明るくして",[5])):
            s = self.studio()
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual([c.brightness for c in s.movie.clips],values)

    def test_requests_for_the_whole_are_still_read(self):
        """全体への頼み、項目への「だけ」、秒や前半の頼みは、今までどおり掛かる。"""
        for text,key,values in (("ぼかして","effect",["ぼかし"]),("全体をぼかして","effect",["ぼかし"]),("画面をぼかして","effect",["ぼかし"]),
                                ("動画だけぼかして","effect",["ぼかし"]),("明るさだけ上げて","brightness",[10]),("1番だけ明るく","brightness",[5]),
                                ("この動画だけ明るく","brightness",[5]),("これだけ明るくして","brightness",[5]),("少しだけ明るくして","brightness",[5]),
                                ("ちょっとだけ暗くして","brightness",[-5]),("前半だけ明るく","brightness",[5,0]),("顔を明るくして","brightness",[5]),
                                ("猫を明るく","brightness",[5]),("背景が暗いので明るくして","brightness",[5]),("背景はぼかさないで明るくして","brightness",[5]),
                                ("最後の2秒をゆっくり","speed",[1,.75]),("ゆっくりにして","speed",[.75]),("最後にゆっくりにして","speed",[.75]),
                                ("最後をフェードアウト","fade",[True]),("字幕「最後をゆっくり」","caption",["最後をゆっくり"]),
                                ("字幕「背景をぼかして」","caption",["背景をぼかして"]),("最後に字幕「おわり」","caption",["おわり"]),
                                ("最後が暗いので明るさを上げて","brightness",[10]),("途中から暗くなるので明るくして","brightness",[5])):
            s = self.studio()
            with self.subTest(text):
                studio_command(s,text)
                self.assertEqual([getattr(c,key) for c in s.movie.clips],values)

    def test_a_guess_of_the_model_without_support_is_not_proposed(self):
        from moviemaker.chat import UNREAD_EDIT, propose
        s = self.studio()
        for asked,edit in (("背景を消して","1.2倍"),("夜っぽくして","1.2倍"),("写真を足して","音量60%"),("彩度をぐっと絞って","彩度120%"),
                           ("明るすぎない?","明るさ5%"),("字幕を大きくして","音量120%"),("最後の音量を抑え気味に","音量60%"),("字幕を入れて","字幕「朝」")):
            with self.subTest(asked):
                self.assertIn(UNREAD_EDIT,propose(s,s.movie,0,json.dumps(dict(edit=edit)),asked))
                self.assertIsNone(getattr(s,"proposal",None))
        self.assertIn(UNREAD_EDIT,propose(s,s.movie,0,'{"answer":"字幕は入れられません。"}',"字幕を入れて"))
        self.assertIn("彩度85%",propose(s,s.movie,0,'{"edit":"彩度85%"}',"彩度をぐっと絞って"))
