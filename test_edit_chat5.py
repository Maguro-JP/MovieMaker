"""動画編集のチャットの読み取り（提案が出ているときの取り消しの言い方、取り消したときの返事、「N倍の速さ」）。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import replace
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from PySide6.QtCore import QProcess, QSettings
from moviemaker.chat import studio_command, studio_context
from moviemaker.chat_commands import takes_back
from moviemaker.cutting import Movie, Clip
from moviemaker.desktop import create_application, Editor
from moviemaker.studio import Studio


START = replace(Clip("a.mp4",5000,5000,True),brightness=20,volume=80,saturation=90)
TAKE_BACK = ("今のやめて","やっぱりやめて","さっきのを取り消して","さっきのはやめて","今のなし","今の変更はやめて","今のやめてください")
UNDONE = "直前の変更を 1 つ元に戻しました。戻しすぎたときは「やり直す」と送ってください。\n"


class StudioChatCase(unittest.TestCase):
    """編集画面を作り、チャットの文を studio_command に通す。"""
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

    def reset(self):
        """動画を最初の状態に戻す。戻せる変更も、出ている提案も無い状態にする。"""
        s = self.studio
        s.commit(Movie((START,)),0)
        s.undo_stack.clear()
        s.redo_stack.clear()
        s.proposal = None
        s.last_adjustment = None

    def changed(self):
        clip = self.studio.movie.clips[0]
        return {key:getattr(clip,key) for key in ("brightness","volume","saturation","contrast","speed","effect","fade","caption")
                if getattr(clip,key) != getattr(START,key)}

    def propose(self):
        """相談の AI が、1 番のクリップをセピアにする提案を出した状態にする。"""
        s = self.studio
        proposed = replace(s.movie,clips=(replace(s.movie.clips[0],effect="セピア"),)+s.movie.clips[1:])
        s.proposal = (s.movie,0,proposed,0)


class PendingProposalTests(StudioChatCase):
    def test_taking_back_while_a_proposal_is_shown_only_drops_the_proposal(self):
        s = self.studio
        for text in TAKE_BACK:
            with self.subTest(text):
                self.reset()
                studio_command(s,"明るくして")
                self.propose()
                self.assertEqual(studio_command(s,text),"提案を破棄しました。")
                self.assertIsNone(s.proposal)
                # 提案の前に入れた変更は残り、提案の中身（セピア）は入らない。
                self.assertEqual(self.changed(),dict(brightness=25))
                self.assertEqual((len(s.undo_stack),len(s.redo_stack)),(1,0))

    def test_taking_back_again_after_the_proposal_is_dropped_undoes_the_last_change(self):
        s = self.studio
        self.reset()
        studio_command(s,"明るくして")
        self.propose()
        studio_command(s,"やっぱりやめて")
        self.assertEqual(self.changed(),dict(brightness=25))
        studio_command(s,"やっぱりやめて")
        self.assertEqual(self.changed(),{})

    def test_accepting_or_cancelling_a_proposal_is_unchanged(self):
        s = self.studio
        for text,reply,expected in (("取り消し","提案を破棄しました。",dict(brightness=25)),
                                    ("取消","提案を破棄しました。",dict(brightness=25)),
                                    ("それで",None,dict(brightness=25,effect="セピア"))):
            with self.subTest(text):
                self.reset()
                studio_command(s,"明るくして")
                self.propose()
                answer = studio_command(s,text)
                if reply:
                    self.assertEqual(answer,reply)
                self.assertIsNone(s.proposal)
                self.assertEqual(self.changed(),expected)


class TakeBackWhileConsultingTests(StudioChatCase):
    """相談の AI が考えている間の取り消しの言い方は、いま頼んだことを断る返事として読む。

    履歴を戻すと、その頼みの前に入れた変更が消え、断ったはずの提案があとから届く。
    """
    def consult(self,owner=None):
        """相談の AI が動いている状態を作る。owner は、提案を待っている編集画面（None なら「相談」ボタンの相談）。"""
        s = self.studio
        self.killed = []
        process = SimpleNamespace(state=lambda:QProcess.Running,kill=lambda:self.killed.append(True))
        session = SimpleNamespace(process=process,stopped=False,pending=(owner,s.movie,0) if owner else None)
        s.chat_panel = SimpleNamespace(session=session,refresh=lambda:None)
        self.addCleanup(lambda:s.__dict__.pop("chat_panel",None))
        return session

    def test_taking_back_while_the_ai_is_thinking_stops_the_ai_and_keeps_the_last_change(self):
        s = self.studio
        for text in TAKE_BACK:
            with self.subTest(text):
                self.reset()
                studio_command(s,"明るくして")
                session = self.consult(s)
                # 止めたことは、相談の終わりの処理（Conversation.finish）が「相談を停止しました。」と返す。
                self.assertEqual(studio_command(s,text),"")
                self.assertTrue(session.stopped)
                self.assertEqual(self.killed,[True])
                self.assertEqual(self.changed(),dict(brightness=25))
                self.assertEqual((len(s.undo_stack),len(s.redo_stack)),(1,0))

    def test_plain_undo_words_still_undo_while_the_ai_is_thinking(self):
        s = self.studio
        self.reset()
        studio_command(s,"明るくして")
        session = self.consult(s)
        self.assertEqual(studio_command(s,"元に戻す"),studio_context(s))
        self.assertFalse(session.stopped)
        self.assertEqual(self.changed(),{})

    def test_taking_back_during_a_talk_that_changes_nothing_undoes_the_last_change(self):
        """「相談」ボタンの相談は、動画を変えない。取り消しの言い方は、直前の変更への返事として読む。"""
        s = self.studio
        self.reset()
        studio_command(s,"明るくして")
        session = self.consult()
        self.assertEqual(studio_command(s,"やっぱりやめて"),UNDONE+studio_context(s))
        self.assertFalse(session.stopped)
        self.assertEqual(self.changed(),{})


class TakeBackReplyTests(StudioChatCase):
    def test_reply_says_one_change_was_undone_and_how_to_redo(self):
        s = self.studio
        for text in TAKE_BACK:
            with self.subTest(text):
                self.reset()
                studio_command(s,"明るくして")
                studio_command(s,"音量を下げて")
                reply = studio_command(s,text)
                self.assertEqual(self.changed(),dict(brightness=25))
                # 戻したことと戻し方を先に書き、今の状態の行は、そのあとに今までどおり出す。
                self.assertEqual(reply,UNDONE+studio_context(s))
                studio_command(s,"やり直す")
                self.assertEqual(self.changed(),dict(brightness=25,volume=70))

    def test_reply_to_the_plain_undo_words_is_unchanged(self):
        s = self.studio
        for text in ("元に戻す","戻す"):
            with self.subTest(text):
                self.reset()
                studio_command(s,"明るくして")
                studio_command(s,"音量を下げて")
                self.assertEqual(studio_command(s,text),studio_context(s))
                self.assertEqual(self.changed(),dict(brightness=25))
                self.assertEqual(studio_command(s,"やり直す"),studio_context(s))

    def test_reply_without_history_is_unchanged(self):
        for text in TAKE_BACK+("元に戻す","やり直す"):
            with self.subTest(text):
                self.reset()
                self.assertEqual(studio_command(self.studio,text),"対象の履歴がありません。")
                self.assertEqual(self.studio.movie.clips,(START,))


BARE = ("元に戻して","取り消して","やめて","やめてください","キャンセル","戻して","1つ戻して","ひとつ前に戻して","取り消し")


class BareTakeBackTests(StudioChatCase):
    """何をやめるのかを書かない言い方も、「今のやめて」と同じに、直前の変更を 1 段戻す。"""
    def test_bare_words_undo_one_step_and_say_how_to_redo(self):
        s = self.studio
        for text in BARE:
            with self.subTest(text):
                self.reset()
                studio_command(s,"明るくして")
                studio_command(s,"音量を下げて")
                self.assertEqual(studio_command(s,text),UNDONE+studio_context(s))
                self.assertEqual(self.changed(),dict(brightness=25))

    def test_bare_words_only_drop_a_proposal_that_is_shown(self):
        s = self.studio
        for text in BARE:
            with self.subTest(text):
                self.reset()
                studio_command(s,"明るくして")
                self.propose()
                self.assertEqual(studio_command(s,text),"提案を破棄しました。")
                self.assertEqual(self.changed(),dict(brightness=25))

    def test_words_with_another_meaning_are_not_undo(self):
        for text in ("止めて","停止","明るさを元に戻して","字幕をやめて","戻してから明るくして","やめてほしくない","2つ戻して"):
            with self.subTest(text):
                self.assertFalse(takes_back(text))

    def test_stop_words_stop_a_running_export_and_undo_words_do_not(self):
        s = self.studio
        self.addCleanup(setattr,s,"job",None)
        for text in ("停止","中止","止めて","やめて","やっぱりやめて","キャンセル","取り消して"):
            with self.subTest(text):
                stopped = []
                s.job = SimpleNamespace(requestInterruption=lambda:stopped.append(True))
                self.assertEqual(studio_command(s,text),"停止を要求しました。")
                self.assertEqual(stopped,[True])
        for text in ("元に戻して","明るくして"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"処理中"):
                studio_command(s,text)


class MoreWaysToAskTests(StudioChatCase):
    def test_slow_volume_and_saturation_words(self):
        for text,expected in (("スローにして",dict(speed=.75)),("スローモーションで",dict(speed=.75)),("スローで再生して",dict(speed=.75)),
                              ("音を大きく",dict(volume=90)),("音をもっと大きくして",dict(volume=90)),("音を少し下げて",dict(volume=70)),
                              ("音量をもっと上げて",dict(volume=90)),("音が大きすぎるので下げて",dict(volume=70)),
                              ("音が小さすぎるから上げて",dict(volume=90)),("音が大きすぎるので消して",dict(volume=0)),
                              ("彩度を増やして",dict(saturation=100)),("彩度を減らして",dict(saturation=80)),
                              ("彩度を減らしすぎたので増やして",dict(saturation=100))):
            with self.subTest(text):
                self.reset()
                studio_command(self.studio,text)
                self.assertEqual(self.changed(),expected)


class TimesOfSpeedTests(StudioChatCase):
    def sent(self,text):
        self.reset()
        studio_command(self.studio,text)
        return self.changed()

    def test_times_of_the_speed_said_after_the_sound_is_the_speed(self):
        for text,speed in (("音を2倍の速さに",2.0),("音を2倍のスピードで",2.0),("音を2倍の速さにして",2.0),("ボリュームを2倍の速さに",2.0),
                           ("音も2倍の速さで",2.0),("音を1.5倍の速さに",1.5),("音を半分の速さに",.5),("音を半分のスピードで",.5),
                           ("音を2倍の早さに",2.0),("音を2倍のはやさに",2.0),("音を2倍のテンポで",2.0),
                           ("音を2倍の再生速度に",2.0),("音を2倍の倍速に",2.0),("音を半分のテンポで",.5)):
            with self.subTest(text):
                self.assertEqual(self.sent(text),dict(speed=speed))

    def test_times_said_about_the_volume_is_still_the_volume(self):
        # 最初の状態は 音量 80。
        for text,expected in (("音量を2倍に",160),("音を2倍に",160),("音量を今の2倍に",160),("2倍の音量にして",160),
                              ("ボリュームを2倍",160),("音を半分に",40)):
            with self.subTest(text):
                self.assertEqual(self.sent(text),dict(volume=expected))

    def test_speed_of_the_music_alone_is_refused(self):
        """BGM だけの速さを変える機能は無い。音量や、クリップの速さを代わりに変えない。"""
        movie = Movie((START,),music="song.wav",level=40)
        for text in ("BGMを2倍の速さに","BGMを半分の速さに","BGMを2倍のテンポで","BGMを1.5倍の再生速度に","BGMを2倍速に","音楽を2倍速で"):
            with self.subTest(text):
                self.reset()
                self.studio.commit(movie,0)
                with self.assertRaisesRegex(ValueError,"BGM だけの速さ"):
                    studio_command(self.studio,text)
                self.assertEqual(self.studio.movie,movie)
        for text,level in (("BGMを2倍に",80),("BGMの音量を半分に",20),("BGMを1.5倍に",60)):
            with self.subTest(text):
                self.studio.commit(movie,0)
                studio_command(self.studio,text)
                self.assertEqual((self.studio.movie.level,self.studio.movie.clips),(level,(START,)))


if __name__ == "__main__":
    unittest.main()
