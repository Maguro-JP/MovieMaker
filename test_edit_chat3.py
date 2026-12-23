"""動画編集のチャットの読み取り（打ち消しの句とほかの頼みが並ぶ文、直前の変更の取り消し、前半と後半で分けた頼み、
書き出しを急ぐ言い方、「〜すぎたので」に続く頼み、音量の倍率と上げ下げの幅）。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import replace
import unittest
import tempfile
from unittest.mock import patch
from pathlib import Path
from PySide6.QtCore import QSettings
from moviemaker.chat import studio_command
from moviemaker.chat_commands import edit_reading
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


HALVES = ("前半は暗く、後半は明るく","前半は明るく、後半は暗く","前半は暗くして、後半は明るくして","前半は暗く、後半は明るくしてください",
          "前半は暗く後半は明るく","前半はモノクロ、後半は鮮やか","前半はセピア、後半はモノクロにして","前半は無音、後半は音あり",
          "前半は音量を下げて、後半は上げて","前半は2倍速、後半はそのまま","前半はゆっくり、後半は速く","前半は字幕なし、後半は字幕あり",
          "前半は暗めに、後半は明るめにして","前半は彩度を下げて、後半は彩度を上げて")


class HalvesTests(StudioChatCase):
    def test_entrance_reads_halves_made_only_of_edit_words_as_an_edit(self):
        for text in HALVES:
            with self.subTest(text):
                self.assertEqual(edit_reading(text),"exact")

    def test_entrance_still_reads_a_scene_told_by_halves_as_a_new_video(self):
        for text in ("前半は晴れ、後半は雨","前半は昼の街、後半は夜の街","前半は猫が歩き、後半は猫が眠る","前半は静かな森、後半は嵐",
                     "前半は笑顔、後半は泣き顔","前半は暗い森、後半は明るい海","前半は暗い画面、後半は明るい画面",
                     "前半はモノクロの映像、後半は鮮やかな映像","前半は暗く沈む海、後半は明るく輝く星",
                     "最初はモノクロ、最後は鮮やか","最初は暗く、最後は明るく","モノクロから鮮やかに"):
            with self.subTest(text):
                self.assertEqual(edit_reading(text),"")

    def test_studio_changes_nothing_and_tells_how_to_name_a_span(self):
        for text in HALVES:
            with self.subTest(text):
                with self.assertRaises(ValueError) as caught:
                    self.sent(text)
                first,second = ("明るく","暗く") if text == "前半は明るく、後半は暗く" else ("暗く","明るく")
                self.assertEqual(str(caught.exception),"「前半は…、後半は…」の形では、前半と後半を分けて変更できません。何も変更していません。"
                                                       f"「前半だけ{first}して」と送り、続けて「後半だけ{second}して」と送ってください。")
                self.assertEqual(self.studio.movie.clips,(self.start,))
        # 案内に出す言い方は、そのまま送ると、その区間だけが変わる。
        self.reset()
        studio_command(self.studio,"0秒から2.5秒を暗く")
        self.assertEqual([(c.start,c.end,c.brightness) for c in self.studio.movie.clips],[(0,2500,15),(2500,5000,20)])

    def test_example_follows_for_a_clip_of_any_length(self):
        """案内のとおりに 2 回送ると、クリップの長さによらず、前半と後半が分かれて変わる。"""
        self.reset()
        self.studio.commit(Movie((replace(self.start,end=3000),)),0)
        with self.assertRaises(ValueError) as caught:
            studio_command(self.studio,"前半は暗く、後半は明るく")
        for text in ("前半だけ暗くして","後半だけ明るくして"):
            self.assertIn(f"「{text}」",str(caught.exception))
            studio_command(self.studio,text)
        self.assertEqual([(c.start,c.end,c.brightness) for c in self.studio.movie.clips],[(0,1500,15),(1500,3000,25)])

    def test_cutting_one_half_and_one_half_alone_are_still_read(self):
        # 「前半は暗くして」は、前半だけを暗くする。全体が暗くなると、頼んでいない後半まで変わる。
        for text,expected in (("前半はカット、後半は残して",dict(start=2500)),("前半をカット",dict(start=2500)),
                              ("前半は暗くして",dict(brightness=15,end=2500)),("前半は明るく、後半はカット",dict(brightness=25,end=2500))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)


class HurriedExportTests(StudioChatCase):
    def test_export_asked_in_a_hurry_starts_the_export_and_keeps_the_speed(self):
        for text in ("速く書き出して","早く書き出して","速く書き出してください","もっと速く書き出して","この動画を早く書き出して",
                     "速くMP4で書き出して"):
            with self.subTest(text):
                self.reset()
                with patch.object(self.studio,"export") as export:
                    studio_command(self.studio,text)
                export.assert_called_once_with(False)
                self.assertEqual(self.changed(),{})

    def test_hurrying_a_save_is_not_read_as_a_speed_request(self):
        # 保存やエクスポートは、編集のチャットが読む言い方ではないので、今までどおり相談に回す。再生速度は変えない。
        for text in ("速く保存して","速くエクスポートして","速く書き出しといて"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"^変更できませんでした"):
                self.sent(text)
            self.assertEqual(self.studio.movie.clips,(self.start,))

    def test_speed_request_without_an_export_word_still_changes_the_speed(self):
        for text in ("速く","速くして","もっと速く","再生を速く","速くして書き出して"):
            with self.subTest(text):
                with patch.object(self.studio,"export") as export:
                    self.assertEqual(self.sent(text),dict(speed=1.25))
                export.assert_not_called()


class OverdoneThenAskedTests(StudioChatCase):
    def test_request_after_saying_it_went_too_far_is_read(self):
        # 最初の状態は 明るさ 20、音量 80、彩度 90、コントラスト 100。
        for text,expected in (
                ("音量を上げすぎたので下げて",dict(volume=70)),
                ("音量を下げすぎたので上げて",dict(volume=90)),
                ("音量を上げすぎたから下げて",dict(volume=70)),
                ("音量を上げ過ぎたので、少し下げてください",dict(volume=70)),
                ("音量を上げすぎたので10下げて",dict(volume=70)),
                ("音量を上げすぎたので5下げて",dict(volume=75)),
                ("彩度を上げすぎたので下げて",dict(saturation=80)),
                ("コントラストを上げすぎたので下げて",dict(contrast=90)),
                ("明るさを上げすぎたので下げて",dict(brightness=10)),
                ("音量を上げすぎたので戻して",dict(volume=70)),
                ("明るくしすぎたので暗くして",dict(brightness=15)),
                # ほかの項目への頼みは、その項目だけに掛ける。
                ("音量を上げすぎたので彩度を下げて",dict(saturation=80)),
                ("音量を上げすぎたので暗くして",dict(brightness=15))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_saying_only_that_it_went_too_far_is_still_left_to_the_assistant(self):
        for text in ("音量を上げすぎた","音量を下げすぎた","彩度を上げすぎました","音量を上げすぎたかも"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"^変更できませんでした"):
                self.sent(text)
            self.assertEqual(self.studio.movie.clips,(self.start,))


class VolumeScaleAndStepTests(StudioChatCase):
    def test_times_said_about_the_volume_scales_the_volume_not_the_speed(self):
        # 最初の状態は 音量 80、彩度 90。
        for text,expected in (
                ("音量を今の2倍に",dict(volume=160)),("2倍の音量にして",dict(volume=160)),("音を2倍に",dict(volume=160)),
                ("ボリュームを2倍",dict(volume=160)),("音量を今の半分に",dict(volume=40)),("半分の音量にして",dict(volume=40)),
                ("音を半分に",dict(volume=40)),("ボリュームを1.5倍にして",dict(volume=120)),("彩度を今の2倍に",dict(saturation=180)),
                ("2倍の音量にして、速度は1.5倍",dict(volume=160,speed=1.5))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_times_said_about_the_speed_is_still_the_speed(self):
        for text in ("2倍速","速度を2倍","2倍","音を2倍速に","2倍の速度にして"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),dict(speed=2.0))

    def test_amount_with_a_unit_or_an_increase_word_moves_by_that_amount(self):
        # 最初の状態は 明るさ 20、音量 80、彩度 90。
        for text,expected in (
                ("音量を20パーセント上げて",dict(volume=100)),("音量を10ポイント下げて",dict(volume=70)),
                ("彩度を20%増やして",dict(saturation=110)),("彩度を20%減らして",dict(saturation=70)),
                ("音量を10%分下げて",dict(volume=70)),("音量を20増やして",dict(volume=100)),("明るさを10増やして",dict(brightness=30)),
                ("音量を20上げて",dict(volume=100)),("音量を20%下げて",dict(volume=60))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_value_to_set_is_still_set(self):
        for text,expected in (("音量を20パーセントに",dict(volume=20)),("音量を20パーセント",dict(volume=20)),
                              ("音量を20に下げて",dict(volume=20)),("音量を50%に上げて",dict(volume=50)),
                              ("彩度を120パーセントにして",dict(saturation=120))):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)


if __name__ == "__main__":
    unittest.main()
