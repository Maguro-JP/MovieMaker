"""動画編集のチャットの読み取り（理由の句の番号、比べる相手の番号、「ゆっくり」、BGM の数、長い文、名指しした字幕）。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from dataclasses import replace
import unittest
import tempfile
import time
from pathlib import Path
from PySide6.QtCore import QSettings
from moviemaker.chat_commands import request_part
from moviemaker.chat import studio_command
from moviemaker.chat_commands import edit_movie, is_edit_request
from moviemaker.cutting import Movie, Clip
from moviemaker.desktop import create_application, Editor
from moviemaker.studio import Studio


PLAIN = Clip("a.mp4",5000,5000,True)
FIELDS = ("brightness","volume","saturation","contrast","speed","effect","fade","start","caption")


class StudioCase(unittest.TestCase):
    """3 クリップを並べ、1 番を選んだまま、編集画面のチャットと同じ入口（studio_command）に文を送る。"""
    clips = (PLAIN,PLAIN,PLAIN)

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

    def sent(self,text,movie=None):
        """最初の状態に戻してから文を送り、変わった所を {番号: {項目: 値}} で返す。"""
        s = self.studio
        start = movie or Movie(self.clips)
        s.commit(Movie(start.clips[:1]),0)
        s.commit(start,0)
        s.timeline.setCurrentCell(0,0)
        s.last_adjustment = None
        studio_command(s,text)
        self.assertEqual(len(s.movie.clips),len(start.clips))
        changed = {}
        for i,(before,after) in enumerate(zip(start.clips,s.movie.clips),1):
            if diff := {key:getattr(after,key) for key in FIELDS if getattr(after,key) != getattr(before,key)}:
                changed[i] = diff
        return changed

    def unread(self,text):
        """読み取れない文として扱われ（相談に回り）、何も変わらないことを確かめる。"""
        with self.assertRaisesRegex(ValueError,"^変更できませんでした"):
            self.sent(text)
        self.assertEqual(self.studio.movie.clips,self.clips)


BRIGHTER,DARKER = dict(brightness=5),dict(brightness=-5)


class ReasonTargetTests(StudioCase):
    def test_number_named_in_the_reason_is_the_clip_that_changes(self):
        for text,expected in (
                ("3番が暗すぎるので明るくして",{3:BRIGHTER}),
                ("2番目が速すぎるからゆっくりにして",{2:dict(speed=.75)}),
                ("二番目が暗すぎるので明るくして",{2:BRIGHTER}),
                ("3本目が遅すぎるので速くして",{3:dict(speed=1.25)}),
                ("3番は暗くて見づらいので明るくして",{3:BRIGHTER}),
                ("3番の音量が大きすぎるから下げて",{3:dict(volume=90)}),
                ("1番と2番が暗すぎるので明るくして",{1:BRIGHTER,2:BRIGHTER}),
                ("1番から3番が暗すぎるので明るくして",{1:BRIGHTER,2:BRIGHTER,3:BRIGHTER}),
                ("3番が暗すぎるので明るくできますか",{3:BRIGHTER}),
                ("3番が暗すぎるので明るくして、2番も",{2:BRIGHTER,3:BRIGHTER})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_all_clips_named_in_the_reason_all_change(self):
        everything = {1:BRIGHTER,2:BRIGHTER,3:BRIGHTER}
        for text,expected in (
                ("全部暗すぎるので明るくして",everything),
                ("全体が暗すぎるから明るくして",everything),
                ("全クリップが暗すぎるので明るくして",everything),
                ("暗すぎるから、全部明るくして",everything),
                ("すべて速すぎるのでゆっくりにして",{i:dict(speed=.75) for i in (1,2,3)}),
                ("全部の音量が大きすぎるから下げて",{i:dict(volume=90) for i in (1,2,3)})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_request_written_before_the_reason_is_kept(self):
        for text,expected in (
                ("音を消して、暗すぎるので明るくして",{1:dict(volume=0,brightness=5)}),
                ("モノクロにして、暗すぎるので明るくして",{1:dict(effect="モノクロ",brightness=5)}),
                ("冒頭1秒カットして、暗すぎるので明るくして",{1:dict(start=1000,brightness=5)}),
                ("2番を暗くして、3番は暗すぎるので明るくして",{2:DARKER,3:BRIGHTER}),
                ("音量が大きすぎるから下げて、暗すぎるので明るくして",{1:dict(volume=90,brightness=5)}),
                ("暗すぎるので明るくして、音を消して",{1:dict(volume=0,brightness=5)})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_each_reason_keeps_its_own_number(self):
        for text,expected in (
                ("1番は明るすぎるから暗くして、2番は明るくして",{1:DARKER,2:BRIGHTER}),
                ("1番は明るすぎるから暗くして、2番は暗すぎるから明るくして",{1:DARKER,2:BRIGHTER}),
                ("1番が暗すぎるので明るくして、2番はモノクロに",{1:BRIGHTER,2:dict(effect="モノクロ")}),
                ("1番は暗すぎるので明るくして、2番は明るすぎるので暗くして、3番はモノクロにして",
                 {1:BRIGHTER,2:DARKER,3:dict(effect="モノクロ")})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_number_in_the_request_wins_over_the_number_in_the_reason(self):
        for text,expected in (
                ("3番が暗すぎるので3番を明るくして",{3:BRIGHTER}),
                ("3番が暗すぎるので1番を明るくして",{1:BRIGHTER}),
                ("3番が暗すぎるので全部明るくして",{1:BRIGHTER,2:BRIGHTER,3:BRIGHTER}),
                ("2番が暗すぎるので2番だけ明るくして",{2:BRIGHTER}),
                ("1番が暗すぎるので1番と2番を明るくして",{1:BRIGHTER,2:BRIGHTER})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_reason_that_names_two_clips_changes_neither_on_its_own(self):
        """どちらのクリップへの頼みかを番号だけでは決められない。最初の番号を取ると、比べる相手や「いい」と書いた側が変わる。"""
        for text in ("2番より3番が暗すぎるので明るくして","2番はいいけど3番が暗すぎるので明るくして",
                     "2番は明るいのに3番が暗すぎるので明るくして","2番じゃなくて3番が暗すぎるので明るくして",
                     "2番が暗すぎるし3番もうるさいので、明るくして","2番が暗すぎるし3番が見づらいので明るくして"):
            with self.subTest(text):
                self.unread(text)
        # 並べて書いた番号は 1 つのまとまり、頼みの側に書いた番号は頼みの対象として、今までどおり読む。
        self.assertEqual(self.sent("2番と3番が暗すぎるので明るくして"),{2:BRIGHTER,3:BRIGHTER})
        self.assertEqual(self.sent("2番から3番までが暗すぎるので明るくして"),{2:BRIGHTER,3:BRIGHTER})
        self.assertEqual(self.sent("2番より3番が暗すぎるので3番を明るくして"),{3:BRIGHTER})

    def test_reason_that_names_a_clip_in_words_the_app_cannot_read_changes_nothing(self):
        """読めない呼び方のまま理由の句を外すと、名指しされていない、選んでいるクリップが変わる。"""
        for name in ("最後のクリップが","最初のクリップが","最後が","次のクリップが","真ん中のクリップが","ラストが","三番が","十二番が",
                     "3枚目が","三枚目が","クリップ3が","カット3が","#3が","No.3が","3が","2と3が",
                     "3番の次が","みんな","3つとも","両方","どのクリップも","どれも","他のクリップが","ほかが","残りが","残りのクリップが",
                     "全てが","それぞれ","各クリップが"):
            with self.subTest(name):
                self.unread(name+"暗すぎるので明るくして")
        # 頼みの側で名指ししていれば、そのクリップだけを変える。
        self.assertEqual(self.sent("最後のクリップが明るすぎるので、2番を明るくして"),{2:BRIGHTER})
        # まとめて指した名前は、番号の並びに直して、そのクリップだけを変える。
        for name,wanted in (("3番以外が",(1,2)),("2番以降が",(2,3)),("後ろの2つが",(2,3)),("奇数番が",(1,3)),("2〜3番が",(2,3)),("ふたつ目が",(2,))):
            with self.subTest(name):
                self.assertEqual(self.sent(name+"暗すぎるので明るくして"),{n:BRIGHTER for n in wanted})

    def test_reason_about_something_the_app_does_not_know_changes_nothing(self):
        for name in ("右のクリップが","夜のクリップが","次が","隣が","後半のクリップが","ほかのが","もう一つのクリップが","ぜんぶ","全カットが",
                     "第3カットが","2クリップ目が","2ばんが","(2)が","2番じゃないほうが","2番以上が","字幕のないクリップが"):
            with self.subTest(name):
                self.unread(name+"暗すぎるので明るくして")
        for text in ("画面が暗すぎるので明るくして","背景が暗すぎるので明るくして","このクリップが暗すぎるので明るくして","ちょっと暗すぎるので明るくして"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),{1:BRIGHTER})

    def test_reason_number_goes_to_the_first_request_when_a_second_number_follows(self):
        """2 つ目の頼みの番号に 1 つ目の頼みを掛けると、頼みと違うクリップが変わる。"""
        for text,changed in (("2番が暗すぎるから明るくして3番は暗くして",{2:BRIGHTER,3:DARKER}),
                             ("2番が暗すぎるので明るくして3番の音を消して",{2:BRIGHTER,3:dict(volume=0)}),
                             ("2番が暗すぎるので明るくして3番はそのまま",{2:BRIGHTER}),
                             ("1番が明るすぎるので暗くして2番と3番は明るくして",{1:DARKER,2:BRIGHTER,3:BRIGHTER})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),changed)

    def test_reason_about_something_next_to_a_numbered_clip_changes_nothing(self):
        for name in ("2番の手前が","2番の左が","2番の直前が","2番の右側が","2番に続くクリップが","2番と違うクリップが","2番でないほうが","2番抜きだと"):
            with self.subTest(name):
                self.unread(name+"暗すぎるので明るくして")
        for name in ("2番が","2番の画面が","2番のクリップが","2番だけ","2番がちょっと","2つ目のカットの映像が"):
            with self.subTest(name):
                self.assertEqual(self.sent(name+"暗すぎるので明るくして"),{2:BRIGHTER})

    def test_reason_about_the_music_changes_the_music(self):
        """BGM がうるさいと書いた文で、クリップの音を下げると、頼まれていない動画の音が変わる。"""
        clips = tuple(Clip(Path(f"{i}.mp4"),0,1000,1000) for i in range(3))
        movie = Movie(clips=clips,music="song.wav",level=40)
        for text,level in (("BGMがうるさすぎるので音量を下げて",30),("BGMの音量が大きすぎるので下げて",30),
                           ("音楽が大きすぎるので小さくして",30),("BGMがうるさいので音量を下げて",30),("BGMが控えめなので上げて",50),
                           ("BGMが小さいから少し大きくして",50),("BGMが大きすぎるので音量を20にして",20)):
            with self.subTest(text):
                edited = edit_movie(movie,0,request_part(text))[0]
                self.assertEqual((edited.level,edited.clips),(level,clips))
        for text in ("BGMが暗すぎるので明るくして","2番のBGMが大きすぎるので音量を下げて","BGMより声が小さすぎるので音量を上げて"):
            with self.subTest(text):
                self.unread(text)

    def test_music_named_only_for_comparison_is_not_changed(self):
        """「BGMが大きくて」の「大きく」を頼みと読むと、うるさいと言われた BGM がさらに大きくなる。"""
        movie = Movie(clips=(Clip(Path("a.mp4"),0,1000,1000),),music="song.wav",level=40)
        for text,volume in (("BGMが大きくて声が小さいので音量を上げて",110),("BGMは大きくて音が小さいので音量を上げて",110),
                            ("BGMが小さくて声が大きいので音量を下げて",90)):
            with self.subTest(text):
                edited = edit_movie(movie,0,request_part(text))[0]
                self.assertEqual((edited.level,edited.clips[0].volume),(40,volume))
        self.unread("BGMがうるさすぎるので30%暗くして")

    def test_reason_that_compares_with_a_numbered_clip_changes_nothing(self):
        for text in ("2番に比べて暗すぎるので明るくして","2番に合わせると暗すぎるので明るくして","2番に近いクリップが暗すぎるので明るくして"):
            with self.subTest(text):
                self.unread(text)

    def test_one_item_of_a_clip_left_alone_can_still_be_changed(self):
        self.assertEqual(self.sent("2番はそのままで、明るさだけ上げて"),{2:dict(brightness=10)})
        self.assertEqual(self.sent("2番はいい感じだけど、もう少し明るくして"),{2:BRIGHTER})

    def test_reason_followed_by_two_requests_that_cannot_be_told_apart_changes_nothing(self):
        for text in ("2番が暗すぎるので明るくしつつ3番の音を消して","2番がうるさすぎるので音量を下げ3番を明るくして",
                     "2番が暗すぎるので明るく3番は暗くして","暗すぎるので明るくして、3番を暗くして","2番が暗すぎるので3番と一緒に明るくして"):
            with self.subTest(text):
                self.unread(text)

    def test_long_reason_that_repeats_a_word_is_read_quickly(self):
        """繰り返しの読み方が 2 通りある正規表現だと、118 字の文で 60 秒たっても返事が出ない。"""
        for words in ("この動画"*400,"この動画の"*400,"今の映像が"*400,"画面が"*400+"前より"*400):
            with self.subTest(words[:5]):
                began = time.process_time()
                request_part(words+"友達が暗すぎるので明るくして")
                self.assertLess(time.process_time()-began,2)

    def test_reason_with_words_that_only_look_like_a_clip_name_is_still_read(self):
        for text,changed in (("一番暗いので明るくして",{1:BRIGHTER}),("前の動画より暗いので明るくして",{1:BRIGHTER}),
                             ("最初に明るくしすぎたので暗くして",{1:DARKER}),("3番だけ暗すぎるので明るくして",{3:BRIGHTER}),
                             ("音量が大きすぎるので30にして",{1:dict(volume=30)}),("音量が100は大きすぎるので50にして",{1:dict(volume=50)})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),changed)

    def test_words_before_the_reason_that_only_tell_the_state_are_not_read_as_a_request(self):
        for text,expected in (
                ("暗くて、見づらいので明るくして",{1:BRIGHTER}),
                ("すみません、暗すぎるので明るくして",{1:BRIGHTER}),
                ("1番は明るくしたけど、2番が暗すぎるので明るくして",{2:BRIGHTER}),
                ("夜の場面は、暗すぎるので明るくして",{1:BRIGHTER})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)

    def test_reason_without_a_request_still_changes_nothing(self):
        for text in ("3番が暗すぎる","3番が暗すぎるので","全部暗すぎるのでどうすればいいですか","音を消したら、暗すぎるし",
                     "音量を上げたら、大きすぎるので下げて"):
            with self.subTest(text):
                self.unread(text)


class ComparedNumberTests(StudioCase):
    def test_number_written_to_compare_with_or_to_leave_alone_is_not_a_target(self):
        for text,expected in (
                ("1番を明るくして、2番はそのまま",{1:BRIGHTER}),
                ("1番を2番より明るく",{1:BRIGHTER}),
                ("1番を2番と同じくらい暗く",{1:DARKER}),
                ("1番を明るく。2番はいい感じ",{1:BRIGHTER}),
                ("2番はそのままで、3番を明るくして",{3:BRIGHTER}),
                ("3番を2番より暗くして",{3:DARKER}),
                ("2番より3番を明るく",{3:BRIGHTER}),
                ("2番を1番みたいに明るく",{2:BRIGHTER}),
                ("1番を明るくして、2番はそのまま、3番は暗く",{1:BRIGHTER,3:DARKER}),
                ("1番が暗すぎるので2番と同じくらい明るくして",{1:BRIGHTER}),
                ("2番が暗すぎるので1番より明るくして",{2:BRIGHTER})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)
                self.assertEqual(self.studio.timeline.currentColumn()+1,min(expected))

    def test_every_number_in_a_list_that_is_left_alone_stays(self):
        """「1番と2番はそのまま」の 1 番は、あとに「と」しか無い。ほかの番号の頼みを掛けると、そのままと書いたクリップが変わる。"""
        for text,changed in (("3番を明るくして、1番と2番はそのまま",{3:BRIGHTER}),("2番を暗くして、1番と3番はそのまま",{2:DARKER}),
                             ("1番を明るくして、2番と3番はそのまま",{1:BRIGHTER}),("3番を明るくして、1番、2番はそのままで",{3:BRIGHTER}),
                             ("3番を明るくして、1番や2番はそのままで",{3:BRIGHTER}),("3番を明るくして、1番から2番はそのまま",{3:BRIGHTER}),
                             ("1番と2番はそのままで、3番を明るくして",{3:BRIGHTER})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),changed)
        # 並べた番号への頼みは、今までどおり全部に掛ける。
        self.assertEqual(self.sent("1番と2番を明るくして、3番はそのまま"),{1:BRIGHTER,2:BRIGHTER})

    def test_only_number_that_is_left_alone_is_not_changed(self):
        """変えないと書いた番号しか無い文では、どのクリップへの頼みかが分からない。書いたクリップを変えない。"""
        for text in ("2番はそのまま、明るくして","2番はそのまま、暗すぎるので明るくして","2番は今のままで、明るくして"):
            with self.subTest(text):
                self.unread(text)
        self.assertEqual(self.sent("2番はそのまま明るくして"),{2:BRIGHTER})

    def test_all_clips_except_the_ones_left_alone_changes_nothing(self):
        """「全部」と、変えない番号を並べた文は、全部に掛けると、そのままと書いたクリップまで変わる。"""
        for text in ("全部暗すぎるので明るくして、3番はそのまま","全部明るくして、3番はそのままで",
                     "全部明るくして、3番のクリップはそのまま","全部明るくして、3番だけはそのまま","全部明るくして、3番はいい感じ",
                     "全部明るくして、3番は除いて","全部明るくして、3番以外","2番と3番はそのまま、明るくして","2つ目のクリップはそのまま、明るくして"):
            with self.subTest(text):
                self.unread(text)
        for text in ("3番はそのまま、全部明るくして","3番はそのままで全部を明るくして","3番以外を明るくして"):
            with self.subTest(text):
                self.assertEqual(self.sent(text),{1:BRIGHTER,2:BRIGHTER})
        self.assertEqual(self.sent("全部明るくして"),{1:BRIGHTER,2:BRIGHTER,3:BRIGHTER})

    def test_number_with_a_request_that_cannot_be_read_still_stops_the_whole_sentence(self):
        for text in ("1番を明るくして2番を踊らせて","1番を明るくして、2番はそのまま、3番は踊らせて"):
            with self.subTest(text), self.assertRaisesRegex(ValueError,"への指示を読み取れなかったため、何も変更していません。"):
                self.sent(text)
            self.assertEqual(self.studio.movie.clips,self.clips)
        for text in ("1番を2番の隣に","2番はそのまま","1番より2番より"):
            with self.subTest(text):
                self.unread(text)


class SlowlyTests(StudioCase):
    def test_slowly_said_about_another_request_does_not_change_the_speed(self):
        for text,expected in (
                ("ゆっくりフェードアウトして",{1:dict(fade=True)}),
                ("ゆっくり明るくして",{1:BRIGHTER}),
                ("ゆっくり暗くなるようにして",{1:DARKER})):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)
        for text in ("音量をゆっくり下げて","ゆっくりでいいよ","もう少しゆっくりのほうがよかったかも","ゆっくりにしすぎた",
                     "ゆっくりにしたのは失敗だった"):
            with self.subTest(text):
                self.unread(text)

    def test_asking_for_slow_playback_still_lowers_the_speed(self):
        slower = {1:dict(speed=.75)}
        for text,expected in (
                ("ゆっくりにして",slower),("もっとゆっくり",slower),("ゆっくり",slower),("速すぎるからゆっくりにして",slower),
                ("ゆっくりしてください",slower),("もう少しゆっくりで",slower),("ゆっくりめに",slower),("ゆっくり再生して",slower),
                ("ゆっくりにできますか",slower),("もっとゆっくりお願いします",slower),("ゆっくりになるようにして",slower),
                ("ゆっくりにしたい",slower),("ゆっくりにして、明るくして",{1:dict(speed=.75,brightness=5)}),
                ("2番をゆっくりに",{2:dict(speed=.75)}),
                ("1番をゆっくり、2番を速く",{1:dict(speed=.75),2:dict(speed=1.25)}),
                ("速くして",{1:dict(speed=1.25)}),("遅くして",slower)):
            with self.subTest(text):
                self.assertEqual(self.sent(text),expected)


class MusicNumberTests(StudioCase):
    def setUp(self):
        super().setUp()
        self.music = Movie(self.clips,music="song.wav",level=40)

    def test_seconds_and_clip_numbers_after_the_music_word_are_not_its_volume(self):
        for text in ("BGMを3秒から入れて","BGMを2番に入れて","BGMを5秒遅らせて","BGMを1番だけ消して","BGMを2曲目に","音楽を3秒後から"):
            with self.subTest(text):
                with self.assertRaisesRegex(ValueError,"^変更できませんでした"):
                    self.sent(text,self.music)
                self.assertEqual(self.studio.movie,self.music)
        # 秒の付いた数は BGM の音量にせず、同じ文のほかの頼み（フェード）だけを掛ける。
        self.assertEqual(self.sent("BGMを10秒でフェードアウト",self.music),{1:dict(fade=True)})
        self.assertEqual((self.studio.movie.music,self.studio.movie.level),("song.wav",40))

    def test_plain_number_after_the_music_word_is_still_its_volume(self):
        for text,level in (("BGMを50に",50),("BGMの音量を15に",15),("BGMを30%に",30),("BGM 20",20),("BGMを20下げて",20),
                           ("BGMを5上げて",45),("音楽を10に",10)):
            with self.subTest(text):
                self.assertEqual(self.sent(text,self.music),{})
                self.assertEqual((self.studio.movie.music,self.studio.movie.level),("song.wav",level))


class LongTextTests(StudioCase):
    def seconds(self,text,movie=None):
        """文を送って返るまでの CPU 時間（秒）と、返事を返す。読み取れない文の返事は None。"""
        started = time.process_time()
        try:
            self.sent(text,movie)
            reply = "ok"
        except ValueError as exc:
            self.assertRegex(str(exc),"^変更できませんでした")
            reply = None
        return time.process_time()-started,reply

    def test_item_names_repeated_thousands_of_times_do_not_freeze_the_chat(self):
        # 項目の名前の並びを読む時間が、文の長さの 2 乗で増えないこと。2 乗で増えると、5000 回で 20 秒を超える。
        for text in ("明るさと彩度と"*5000,"音量も"*20000,"コントラストや彩度、"*5000):
            with self.subTest(text[:12]):
                spent,reply = self.seconds(text)
                self.assertIsNone(reply)
                self.assertLess(spent,5)

    def test_many_requests_about_the_music_are_read_without_an_error_in_english(self):
        music = Movie(self.clips,music="song.wav",level=40)
        for count in (1000,5000):
            with self.subTest(count):
                spent,reply = self.seconds("BGMを50に"*count,music)
                self.assertEqual(reply,"ok")
                self.assertEqual((self.studio.movie.music,self.studio.movie.level),("song.wav",50))
                self.assertLess(spent,5)
        # ほかの頼みが続く文も、今までどおり、BGM とクリップの両方に掛ける。
        self.assertEqual(self.sent("BGMを30に、"*300+"2番を明るく",music),{2:BRIGHTER})
        self.assertEqual(self.studio.movie.level,30)


def captioned(*captions):
    return Movie(tuple(replace(PLAIN,caption=words) for words in captions))


def captions(movie):
    return [c.caption for c in movie.clips]


class NamedCaptionTests(unittest.TestCase):
    def test_caption_with_exactly_the_named_words_is_the_only_one_removed(self):
        movie = captioned("朝","夜","朝の散歩")
        for row in (0,1,2):
            with self.subTest(row):
                result,focus = edit_movie(movie,row,"字幕の「朝」を消して")
                self.assertEqual((captions(result),focus),(["","夜","朝の散歩"],0))
        self.assertEqual(captions(edit_movie(movie,1,"全部の字幕の「朝」を消して")[0]),["","夜","朝の散歩"])
        self.assertEqual(captions(edit_movie(movie,1,"「朝」の字幕はいらない、明るく")[0]),["","夜","朝の散歩"])
        self.assertEqual([c.brightness for c in edit_movie(movie,1,"「朝」の字幕はいらない、明るく")[0].clips],[5,0,0])
        # 番号を書いたときは、そのクリップの字幕が名指しした文を含んでいれば消す。
        self.assertEqual(captions(edit_movie(movie,0,"3番の字幕の「朝」を消して")[0]),["朝","夜",""])

    def test_without_an_exact_caption_the_ones_that_contain_the_words_are_removed(self):
        movie = captioned("夜","朝の光","朝の散歩")
        result,focus = edit_movie(movie,0,"字幕の「朝」を消して")
        self.assertEqual((captions(result),focus),(["夜","",""],1))
        # 選んでいるクリップの字幕が名指しした文を含むときは、そのクリップだけ。
        self.assertEqual(captions(edit_movie(movie,2,"字幕の「朝」を消して")[0]),["夜","朝の光",""])
        with self.assertRaisesRegex(ValueError,"「海」という字幕は見つかりませんでした"):
            edit_movie(movie,0,"字幕の「海」を消して")

    def test_dropping_a_named_caption_for_another_one_rewrites_it(self):
        movie = captioned("朝","昼","朝の散歩")
        for text in ("「朝」をやめて「夜」にして","字幕の「朝」を消して「夜」に","字幕の「朝」をやめて、「夜」に変えて",
                     "「朝」の字幕を外して、字幕を「夜」にしてください",'"朝"をやめて"夜"にして'):
            for row in (0,1):
                with self.subTest(text,row=row):
                    result,focus = edit_movie(movie,row,text)
                    self.assertEqual((captions(result),focus),(["夜","昼","朝の散歩"],0))
        with self.assertRaisesRegex(ValueError,"「海」という字幕は見つかりませんでした"):
            edit_movie(movie,0,"「海」をやめて「夜」にして")
        # 別の文にする頼みが続かなければ、今までどおり消す。
        self.assertEqual(captions(edit_movie(movie,0,"「朝」をやめて")[0]),["","昼","朝の散歩"])


class EntryMusicTests(unittest.TestCase):
    def test_asking_to_stop_the_music_is_an_edit_of_the_last_video(self):
        # 編集画面は「音楽を止めて」を BGM を外す頼みとして読むので、入口のチャットも編集に回す。
        for text in ("音楽を止めて","BGMを止めて","音楽止めて","BGMを止めてください","bgmを止めて","音楽を止めて、明るく"):
            with self.subTest(text):
                self.assertTrue(is_edit_request(text))

    def test_scene_that_tells_of_stopping_something_is_still_a_new_video(self):
        for text in ("音楽を止めて振り返るDJ","音楽を止めて踊る人","BGMを止めて走る","音楽が止まる部屋","車を止めて","足を止めて空を見上げる人",
                     "音楽を受け止めて","受け止めて","動画を止めて","再生を止めて","音を止めて","倍速で走る車を止めて"):
            with self.subTest(text):
                self.assertFalse(is_edit_request(text))


if __name__ == "__main__":
    unittest.main()
