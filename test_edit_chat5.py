"""動画編集のチャットの読み取り（提案が出ているときの取り消しの言い方、取り消したときの返事、「N倍の速さ」）。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import replace
import unittest
import tempfile
from pathlib import Path
from PySide6.QtCore import QSettings
from moviemaker.chat import studio_command, studio_context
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


class TimesOfSpeedTests(StudioChatCase):
    def sent(self,text):
        self.reset()
        studio_command(self.studio,text)
        return self.changed()

    def test_times_of_the_speed_said_after_the_sound_is_the_speed(self):
        for text,speed in (("音を2倍の速さに",2.0),("音を2倍のスピードで",2.0),("音を2倍の速さにして",2.0),("ボリュームを2倍の速さに",2.0),
                           ("音も2倍の速さで",2.0),("音を1.5倍の速さに",1.5),("音を半分の速さに",.5),("音を半分のスピードで",.5)):
            with self.subTest(text):
                self.assertEqual(self.sent(text),dict(speed=speed))

    def test_times_said_about_the_volume_is_still_the_volume(self):
        # 最初の状態は 音量 80。
        for text,expected in (("音量を2倍に",160),("音を2倍に",160),("音量を今の2倍に",160),("2倍の音量にして",160),
                              ("ボリュームを2倍",160),("音を半分に",40)):
            with self.subTest(text):
                self.assertEqual(self.sent(text),dict(volume=expected))


if __name__ == "__main__":
    unittest.main()
