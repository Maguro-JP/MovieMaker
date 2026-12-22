"""動画編集のチャットの読み取り（打ち消しの句とほかの頼みが並ぶ文、直前の変更の取り消し、前半と後半で分けた頼み、
書き出しを急ぐ言い方、「〜すぎたので」に続く頼み、音量の倍率と上げ下げの幅）。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import replace
import unittest
import tempfile
from pathlib import Path
from PySide6.QtCore import QSettings
from moviemaker.chat import studio_command
from moviemaker.cutting import Movie, Clip
from moviemaker.desktop import create_application, Editor
from moviemaker.studio import Studio


PLAIN = Clip("a.mp4",5000,5000,True)
KEPT = "^変更しない箇所が含まれているため、何も変更していません。"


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
        self.start = replace(PLAIN,brightness=20,volume=80,saturation=90,caption="朝",effect="モノクロ",fade=True)

    def reset(self):
        """動画を最初の状態に戻す。戻せる変更が 1 つも無い状態にする。"""
        s = self.studio
        s.commit(Movie((self.start,)),0)
        s.undo_stack.clear()
        s.redo_stack.clear()
        s.last_adjustment = None

    def changed(self):
        clip = self.studio.movie.clips[0]
        return {key:getattr(clip,key) for key in ("brightness","volume","saturation","contrast","speed","effect","fade",
                                                  "start","end","caption") if getattr(clip,key) != getattr(self.start,key)}

    def sent(self,text):
        """最初の状態に戻してから文を送り、1 番のクリップの変わった所を返す。"""
        self.reset()
        studio_command(self.studio,text)
        return self.changed()


class KeptPartTests(StudioChatCase):
    def test_request_after_a_part_to_keep_is_read_without_touching_the_kept_item(self):
        for text,expected in (
                ("字幕は消さないで明るくして",dict(brightness=25)),
                ("字幕を消さないで、音量だけ下げて",dict(volume=70)),
                ("字幕は消さないでください。明るくして",dict(brightness=25)),
                ("暗くしないで、音量を下げて",dict(volume=70)),
                ("音量は上げないで、彩度を上げて",dict(saturation=100)),
                ("フェードは外さないで暗くして",dict(brightness=15)),
                ("モノクロは外さないで明るくして",dict(brightness=25)),
                ("明るくしないでいいから暗くして",dict(brightness=15)),
                ("暗くするな、明るくして",dict(brightness=25)),
                ("明るくして、字幕は消さないで",dict(brightness=25)),
                ("暗くしないで明るくもしないで音量を下げて",dict(volume=70)),
                ("字幕「朝」は消さないで明るくして",dict(brightness=25)),
                ("字幕は消さないで字幕「行かないで」",dict(caption="行かないで")),
                ("字幕「行かないで」",dict(caption="行かないで")),
                ('字幕"暗くするな"',dict(caption="暗くするな")),
                ("字幕「いいえ、行かないで」を入れて",dict(caption="いいえ、行かないで"))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_sentence_that_only_says_what_to_keep_is_still_refused(self):
        for text in ("暗くするな","音量を上げないで","明るくするのはやめて","字幕を消さないで","明るくしないでください",
                     "音量を下げないでほしい","速くしないで","字幕は消さないで踊らせて","音量は変えないで明るくして",
                     "字幕はそのままにして明るく","明るさは変えずに音量を下げて"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,KEPT):
                self.sent(text)
            self.assertEqual(self.studio.movie.clips,(self.start,))


class TakeBackTests(StudioChatCase):
    def test_taking_back_the_last_change_undoes_one_step(self):
        s = self.studio
        for text in ("今のやめて","さっきのはやめて","今のなし","やっぱりやめて","さっきのを取り消して","今のをやめて","さっきのやめて",
                     "今のは無しで","やっぱやめて","今の取り消して","さっきのなし","今の変更はやめて","やっぱり今のなしにして",
                     "さっきのを元に戻して","今のやめてください"):
            with self.subTest(text):
                self.reset()
                studio_command(s,"明るくして")
                studio_command(s,"音量を下げて")
                self.assertEqual(self.changed(),dict(brightness=25,volume=70))
                reply = studio_command(s,text)
                self.assertEqual(self.changed(),dict(brightness=25))
                self.assertNotIn("変更しない箇所",reply)
                # 「元に戻す」と同じ扱いなので、「やり直す」で取り消しを戻せる。
                studio_command(s,"やり直す")
                self.assertEqual(self.changed(),dict(brightness=25,volume=70))

    def test_nothing_to_take_back_is_said_and_nothing_changes(self):
        for text in ("今のやめて","さっきのはやめて","今のなし","やっぱりやめて","さっきのを取り消して"):
            with self.subTest(text):
                self.reset()
                self.assertEqual(studio_command(self.studio,text),studio_command(self.studio,"元に戻す"))
                self.assertEqual(studio_command(self.studio,text),"対象の履歴がありません。")
                self.assertEqual(self.studio.movie.clips,(self.start,))

    def test_naming_an_item_to_stop_still_removes_that_item(self):
        for text,expected in (("フェードはやめて",dict(fade=False)),("モノクロはやめて",dict(effect="なし")),
                              ("今のフェードはやめて",dict(fade=False)),("字幕はなしで",dict(caption=""))):
            with self.subTest(text):
                self.reset()
                studio_command(self.studio,"明るくして")
                studio_command(self.studio,text)
                self.assertEqual(self.changed(),dict(brightness=25,**expected))


if __name__ == "__main__":
    unittest.main()
