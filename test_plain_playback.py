"""Qt の再生が使えない PC でも、動画の絵が進むことの試験。"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtTest import QTest

from moviemaker import movie_player, pipeline
from moviemaker.desktop import create_application
from moviemaker.movie_player import MediaStatus, MoviePlayer, PlaybackState, PlainPlayer
from moviemaker.playback import Playback
from moviemaker.studio import Studio

try:
    pipeline.find_ffmpeg()
    FFMPEG = True
except RuntimeError:
    FFMPEG = False
# 1 秒ごとに色が替わる 3 秒の動画。どの時刻の絵が出ているかを、色で見分ける
COLORS = ("red", "lime", "blue")


def color(image):
    """絵の真ん中の色の名前。"""
    pixel = image.pixelColor(image.width() // 2, image.height() // 2)
    return max((pixel.red(), "red"), (pixel.green(), "lime"), (pixel.blue(), "blue"))[1]


class Broken(QObject):
    """止まり方を選べる、QMediaPlayer の代わり。"""
    PlaybackState, MediaStatus = PlaybackState, MediaStatus
    positionChanged = Signal(int)
    durationChanged = Signal(int)
    seekableChanged = Signal(bool)
    playbackStateChanged = Signal(object)
    mediaStatusChanged = Signal(object)
    errorOccurred = Signal(object, str)
    available, loads, moves_without_sound, reason = True, False, False, ""
    made = []

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state, self.status, self.at, self.sound = PlaybackState.StoppedState, MediaStatus.NoMedia, 0, None
        self.sources = []
        self.made.append(self)

    def isAvailable(self):
        return self.available

    def setSource(self, url):
        self.sources.append(url)
        if url.isEmpty():
            self.status = MediaStatus.NoMedia
        elif self.reason:
            self.errorOccurred.emit(movie_player.ResourceError, self.reason)
        else:
            self.status = MediaStatus.LoadedMedia if self.loads else MediaStatus.LoadingMedia
            self.mediaStatusChanged.emit(self.status)

    def finish(self):
        """待たせていた読み込みが、終わる。"""
        self.status = MediaStatus.LoadedMedia
        self.mediaStatusChanged.emit(self.status)

    def play(self):
        self.state = PlaybackState.PlayingState

    def pause(self):
        self.state = PlaybackState.PausedState

    def stop(self):
        self.state = PlaybackState.StoppedState

    def position(self):
        if self.moves_without_sound and self.sound is None and self.state == PlaybackState.PlayingState:
            self.at += 10
        return self.at

    def setAudioOutput(self, output):
        self.sound = output

    def hasVideo(self):
        return True

    hasAudio = hasVideo
    duration = lambda self: 3000
    isSeekable = lambda self: True
    playbackState = lambda self: self.state
    mediaStatus = lambda self: self.status
    setLoops = setPosition = setVideoSink = lambda self, _value: None


@unittest.skipUnless(FFMPEG, "ffmpeg の無い環境")
class PlainPlaybackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.addClassCleanup(cls.let_go)
        cls.movie = str(cls.root / "動画 1.mp4")
        inputs = [part for name in COLORS for part in ("-f", "lavfi", "-i", f"color={name}:s=320x180:r=24:d=1")]
        pipeline.ffmpeg_run(["-nostdin", "-v", "error", "-y", *inputs, "-f", "lavfi", "-i", "sine=duration=3",
                             "-filter_complex", "[0][1][2]concat=n=3[v]", "-map", "[v]", "-map", "3", "-pix_fmt", "yuv420p",
                             cls.movie], check=True, timeout=60)

    @classmethod
    def let_go(cls):
        """Windows では、終わりかけの ffmpeg が開いているファイルを消せない。置き場を片付ける前に、消せるまで待つ。"""
        end = time.monotonic() + 30
        for path in [path for path in cls.root.rglob("*") if path.is_file()]:
            while not cls.gone(path) and time.monotonic() < end:
                QTest.qWait(50)

    def setUp(self):
        self.enterContext(patch.object(movie_player, "_beaten", 0))
        self.enterContext(patch.object(movie_player, "log"))
        self.enterContext(patch.object(movie_player, "_stranded", None))

    def wait(self, ready, seconds=20):
        end = time.monotonic() + seconds
        while not ready() and time.monotonic() < end:
            QTest.qWait(10)
        return ready()

    def broken(self, **ways):
        """QMediaPlayer を、ways の止まり方をする物に替える。"""
        kind = type("Broken", (Broken,), {"made": [], **ways})
        self.enterContext(patch.object(movie_player, "QMediaPlayer", kind))
        return kind

    def player(self, cls=MoviePlayer):
        player = cls()
        self.pictures = []
        player.pictureChanged.connect(lambda image: self.pictures.append((player.position(), color(image))))
        self.addCleanup(player.deleteLater)
        self.addCleanup(player.setSource, QUrl())
        return player

    def open(self, player):
        player.setSource(QUrl.fromLocalFile(self.movie))

    def assert_it_plays(self, player):
        self.assertTrue(self.wait(lambda: player.mediaStatus() == MediaStatus.EndOfMedia), self.pictures[-3:])
        self.assertEqual(player.playbackState(), PlaybackState.StoppedState)
        seen = [name for _at, name in self.pictures]
        self.assertEqual(list(dict.fromkeys(seen)), list(COLORS))
        self.assertAlmostEqual(player.position(), 3000, delta=60)

    def test_the_pictures_move_at_the_right_pace(self):
        player = self.player(PlainPlayer)
        self.open(player)
        self.assertTrue(self.wait(lambda: self.pictures))  # 再生の前に、最初の絵が出る
        self.assertEqual((player.position(), player.duration(), player.isSeekable()), (0, 3000, True))
        started = time.monotonic()
        player.play()
        self.assert_it_plays(player)
        self.assertGreater(time.monotonic() - started, 2.7)
        self.assertGreater(len(self.pictures), 60)  # 72 枚。遅い PC でも、コマを大きく飛ばさない

    def test_pause_seek_and_play_again(self):
        player = self.player(PlainPlayer)
        self.open(player)
        self.assertTrue(self.wait(lambda: self.pictures))
        for at, name in ((1500, "lime"), (2990, "blue"), (0, "red"), (3000, "blue"), (2500, "blue")):
            with self.subTest(at):
                self.pictures.clear()
                player.setPosition(at)
                self.assertTrue(self.wait(lambda: self.pictures))
                self.assertEqual((player.position(), self.pictures[-1][1]), (at, name))
        self.pictures.clear()
        player.play()
        self.assertTrue(self.wait(lambda: player.position() > 2600))
        player.pause()
        QTest.qWait(30)
        at, count = player.position(), len(self.pictures)
        QTest.qWait(150)
        self.assertEqual((player.position(), len(self.pictures)), (at, count))
        self.assertGreater(min(place for place, _name in self.pictures), 2400)
        player.play()
        self.assertTrue(self.wait(lambda: player.mediaStatus() == MediaStatus.EndOfMedia))
        self.pictures.clear()
        player.play()  # 終わったあとは、先頭から
        self.assertTrue(self.wait(lambda: self.pictures))
        self.assertEqual(self.pictures[0][1], "red")

    def test_it_repeats_when_asked(self):
        player = self.player(PlainPlayer)
        player.setLoops(-1)
        self.open(player)
        self.assertTrue(self.wait(lambda: self.pictures))
        player.setPosition(2700)
        player.play()
        self.assertTrue(self.wait(lambda: "red" in [name for at, name in self.pictures[1:] if at < 900]))
        self.assertEqual(player.playbackState(), PlaybackState.PlayingState)

    @staticmethod
    def gone(path):
        try:
            path.unlink(missing_ok=True)
        except PermissionError:
            return False
        return True

    def test_the_file_is_let_go_when_closed(self):
        """Windows では、開いたままの動画を消せない。一時的なプレビューは、閉じるとすぐに消す。"""
        copy = self.root / "copy.mp4"
        for wait in (lambda: True, lambda: self.pictures):
            copy.write_bytes(Path(self.movie).read_bytes())
            player = self.player(PlainPlayer)
            player.setSource(QUrl.fromLocalFile(str(copy)))
            player.play()
            self.wait(wait)
            held = list(player._held)
            player.setSource(QUrl(), wait=30_000)  # 画面では 0.2 秒で待つのをやめる。混んだ PC の ffmpeg の終わりの遅さに、結果を任せない
            self.assertTrue(held)
            for each in held:
                self.assertFalse(each._thread.is_alive(), type(each).__name__)
                self.assertIsNotNone(each._process.poll(), type(each).__name__)
            # ここまでで、再生のために起動した ffmpeg は全部終わっている。それでも Windows では、すぐには消せないことがあるので、消せるまで待つ
            self.assertTrue(self.wait(lambda: self.gone(copy)), "ffmpeg が終わっても、ファイルを消せない")

    def test_each_way_of_failing_ends_in_moving_pictures(self):
        for name, ways in (("Windows の動画の部品が無い", dict(available=False)),
                           ("開くと失敗する", dict(reason="Could not open file")),
                           ("読み込みが終わらない", {}),
                           ("再生が進まない", dict(loads=True))):
            with self.subTest(name), patch.object(movie_player, "LOAD_WAIT", 60), patch.object(movie_player, "STALL_WAIT", 40), \
                    patch.object(movie_player, "_beaten", 0):
                kind = self.broken(**ways)
                player, told, errors = self.player(), [], []
                player.soundLost.connect(told.append)
                player.errorOccurred.connect(lambda *what: errors.append(what))
                self.open(player)
                player.play()
                self.assert_it_plays(player)
                self.assertEqual((told, errors), ([movie_player.PLAIN_NOTE], []))
                qt = kind.made[0]
                if qt.sources and qt.status == MediaStatus.LoadingMedia:  # 読み込み中の Qt に触ると、画面のスレッドが止まる
                    self.assertEqual(len(qt.sources), 1)
                    qt.finish()
                self.assertTrue(self.wait(lambda: not qt.sources or qt.sources[-1].isEmpty(), 5))  # ファイルを放している

    def slow_storage(self):
        """戻り値の Event を立てるまで、ffmpeg も動画を読めない保存先にする。"""
        answers, real = threading.Event(), movie_player.ffmpeg_start
        self.addCleanup(answers.set)

        def start(*args, **how):
            answers.wait(30)
            return real(*args, **how)
        self.enterContext(patch.object(movie_player, "ffmpeg_start", start))
        return answers

    def test_a_slow_file_keeps_its_sound(self):
        """保存先が遅いだけなら、待つ。音の無い再生に替えず、次の動画にも影響させない。"""
        kind, answers = self.broken(), self.slow_storage()
        with patch.object(movie_player, "LOAD_WAIT", 30), patch.object(movie_player, "GRACE", 300):
            for _ in range(movie_player.BEATEN_LIMIT + 1):
                player, told, slow = self.player(), [], []
                player.soundLost.connect(told.append)
                player.loadingSlowly.connect(slow.append)
                self.open(player)
                player.play()
                self.assertTrue(self.wait(lambda: slow))
                QTest.qWait(100)
                self.assertEqual(player.mediaStatus(), MediaStatus.LoadingMedia)
                kind.made[-1].finish()
                self.assertEqual(player.mediaStatus(), MediaStatus.LoadedMedia)
                answers.set()
                QTest.qWait(400)
                self.assertIs(player._active, kind.made[-1])
                self.assertEqual((told, slow, movie_player._beaten), ([], [movie_player.SLOW_NOTE], 0))
                answers.clear()

    def test_qt_is_tried_again_after_it_failed(self):
        """Qt が続けて負けたあとでも、読み込めるようになれば、音の出る再生に戻る。"""
        kind = self.broken(loads=False)
        with patch.object(movie_player, "_beaten", movie_player.BEATEN_LIMIT):
            player, told = self.player(), []
            player.soundLost.connect(told.append)
            self.open(player)
            QTest.qWait(50)
            kind.made[0].finish()
            QTest.qWait(300)
            self.assertIs(player._active, kind.made[0])
            self.assertEqual((movie_player._beaten, told), (0, []))

    def test_a_loading_movie_is_not_touched_when_closed(self):
        """閉じる、替える、捨てるのどれでも、読み込み中の Qt には触らず、終わってから手放す。"""
        def drop(player):
            player.deleteLater()
        for name, leave in (("閉じる", lambda player: player.setSource(QUrl())),
                            ("替える", self.open), ("捨てる", drop)):
            with self.subTest(name):
                kind = self.broken()
                player = MoviePlayer()
                self.open(player)
                qt = kind.made[0]
                player.play()
                leave(player)
                QTest.qWait(300)
                self.assertEqual(len(qt.sources), 1)
                self.assertEqual(qt.state, PlaybackState.StoppedState)
                self.assertTrue(movie_player.waiting_for_files())
                qt.finish()
                self.assertTrue(self.wait(lambda: qt.sources[-1].isEmpty(), 5))
                self.assertIs(player._active, kind.made[-1]) if name == "替える" else None
                if name == "替える":
                    self.assertEqual(Path(kind.made[1].sources[-1].toLocalFile()), Path(self.movie))
                    kind.made[1].finish()
                    player.setSource(QUrl())
                self.assertTrue(self.wait(lambda: not movie_player.waiting_for_files(), 5))

    def test_a_playing_movie_is_not_touched_while_the_storage_is_silent(self):
        kind, answer = self.broken(loads=True), threading.Event()
        with patch.object(movie_player, "_probe", return_value=answer), patch.object(movie_player, "RELEASE_WAIT", 20):
            player = self.player()
            self.open(player)
            player.play()
            player.setSource(QUrl())
            QTest.qWait(300)
            self.assertEqual(len(kind.made[0].sources), 1)
            answer.set()
            self.assertTrue(self.wait(lambda: kind.made[0].sources[-1].isEmpty(), 5))

    def test_the_screen_hears_that_the_movie_is_gone(self):
        self.broken(loads=True)
        player, heard = self.player(), []
        self.open(player)
        player.play()
        player.durationChanged.connect(lambda value: heard.append(value))
        player.mediaStatusChanged.connect(heard.append)
        player.playbackStateChanged.connect(heard.append)
        with patch.object(Broken, "duration", lambda _self: 3000):
            player.setSource(QUrl())
        self.assertEqual(heard, [PlaybackState.StoppedState, 0, MediaStatus.NoMedia])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "名前付きパイプの無い OS")
    @unittest.skipUnless(movie_player.QMediaPlayer, "Qt の再生の部品の無い環境")
    def test_the_real_player_never_stops_the_screen(self):
        """本物の Qt に、応えないファイル（書き手のいない名前付きパイプ）を開かせる。画面のスレッドは、止まらない。"""
        gaps, last = [0], [time.monotonic()]

        def beat():
            now = time.monotonic()
            gaps[0] = max(gaps[0], now - last[0])
            last[0] = now
        timer = QTimer()
        timer.timeout.connect(beat)
        timer.start(5)
        with patch.object(movie_player, "LOAD_WAIT", 200):
            for name in ("closed", "replaced", "left"):
                with self.subTest(name):
                    pipe = self.root / f"{name}.mp4"
                    os.mkfifo(pipe)
                    player, slow = MoviePlayer(), []
                    player.loadingSlowly.connect(slow.append)
                    QTest.qWait(50)
                    gaps[0], last[0] = 0, time.monotonic()
                    player.setSource(QUrl.fromLocalFile(str(pipe)))
                    player.play()
                    self.assertTrue(self.wait(lambda: slow, 5))
                    QTest.qWait(200)
                    self.assertEqual(player.mediaStatus(), MediaStatus.LoadingMedia)
                    if name == "closed":
                        player.setSource(QUrl())
                    elif name == "replaced":
                        self.open(player)
                        self.assertTrue(self.wait(lambda: player.mediaStatus() == MediaStatus.LoadedMedia))
                        player.setSource(QUrl())
                    else:
                        player.deleteLater()
                    QTest.qWait(300)
                    self.assertLess(gaps[0], 1.5)  # 直す前は、書き手が来るまで戻らなかった
                    self.assertTrue(movie_player.waiting_for_files())
                    os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))  # 応答が戻る。中身は空
                    self.assertTrue(self.wait(lambda: not movie_player.waiting_for_files(), 10))
        timer.stop()

    @unittest.skipUnless(hasattr(os, "mkfifo") and movie_player.QMediaPlayer, "名前付きパイプか、Qt の再生の部品の無い環境")
    def test_the_app_ends_while_the_storage_is_silent(self):
        """応えない保存先を開いたまま窓を閉じても、アプリが残り続けない。設定は保存する。"""
        pipe, saved = self.root / "silent.mp4", self.root / "saved.ini"
        os.mkfifo(pipe)
        code = ("import sys\nfrom PySide6.QtCore import QSettings, QTimer\nfrom moviemaker.desktop import create_application\n"
                "from moviemaker.movie_player import end\nfrom moviemaker.playback import Playback\n"
                "app = create_application()\nsettings = QSettings(sys.argv[2], QSettings.Format.IniFormat)\n"
                "settings.setValue('a', 1)\nview = Playback(sys.argv[1], None)\nview.show()\n"
                "QTimer.singleShot(300, view.reject)\nQTimer.singleShot(700, app.quit)\nsys.exit(end(app.exec(), settings))")
        done = subprocess.run([sys.executable, "-c", code, str(pipe), str(saved)], capture_output=True, timeout=60,
                              cwd=Path(__file__).parent, env={**os.environ, "MOVIEMAKER_LOG_DIR": str(self.root)})
        self.assertEqual(done.returncode, 0, done.stderr.decode(errors="replace"))
        self.assertIn("a=1", saved.read_text())

    def test_a_movie_without_pictures_is_called_unreadable(self):
        """見出しは読めても、絵を取り出せない動画。ffmpeg を起動し続けず、PC のせいにもしない。"""
        dead, data = self.root / "dead.mp4", bytearray(Path(self.movie).read_bytes())
        at = data.index(b"mdat") + 4
        size = int.from_bytes(data[at - 8:at - 4], "big") - 8
        data[at:at + size] = bytes(size)
        dead.write_bytes(data)
        for name, ways in (("Qt が無い", dict(available=False)), ("Qt も読めない", dict(reason="Invalid data"))):
            with self.subTest(name), patch.object(movie_player, "ffmpeg_start", wraps=movie_player.ffmpeg_start) as start:
                self.broken(**ways)
                view = Playback(str(dead), None, temporary=False, reference=QPixmap(8, 8))
                self.addCleanup(view.deleteLater)
                self.addCleanup(view.reject)
                view.show()
                view.player.play()
                self.assertTrue(self.wait(lambda: "再生できません" in view.notice.text()))
                QTest.qWait(300)
                self.assertIn(ways.get("reason", movie_player.NO_PICTURE), view.notice.text())
                self.assertFalse(view.play_button.isEnabled())
                self.assertFalse(view.sound_note.isVisible())
                self.assertLessEqual(start.call_count, 3)

    def test_the_last_told_reason_is_the_true_one(self):
        """音の出口がつながっていて、位置も絵も進まない再生。装置が見つからないとは言わない。"""
        kind = self.broken(loads=True)
        with patch.object(movie_player, "STALL_WAIT", 40):
            player, told = self.player(), []
            player.soundLost.connect(told.append)
            self.open(player)
            player._sound = kind.made[0].sound = object()
            player.play()
            self.assert_it_plays(player)
            self.assertEqual(told, [movie_player.PLAIN_NOTE])

    def test_a_pause_of_the_storage_does_not_take_the_sound(self):
        """再生の途中で保存先が黙っただけなら、音を外さず、戻るのを待つ。"""
        kind, answers = self.broken(loads=True), self.slow_storage()
        with patch.object(movie_player, "STALL_WAIT", 40):
            player, told = self.player(), []
            player.soundLost.connect(told.append)
            self.open(player)
            qt, sound = kind.made[0], object()
            player._sound = qt.sound = sound
            player._pictures = 1
            player.play()
            QTest.qWait(300)
            qt.moves_without_sound, qt.sound = True, None  # 進み始める
            answers.set()
            QTest.qWait(500)
            self.assertIs(player._active, qt)
            self.assertIs(player._sound, sound)
            self.assertEqual(told, [])

    def test_wide_pixels_keep_their_shape(self):
        """画素が正方形でない素材。720×576 を 16:9 で映す決まりの動画は、16:9 で届く。"""
        wide = self.root / "wide.mp4"
        for size, ratio, expected in (("720x576", "64/45", (960, 540)), ("320x180", "1", (320, 180)),
                                      ("1080x1920", "1", (304, 540)), ("320x240", "1/2", (160, 240))):
            with self.subTest(size + " " + ratio):
                pipeline.ffmpeg_run(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=red:s={size}:r=24:d=0.5",
                                     "-vf", f"setsar={ratio}", "-pix_fmt", "yuv420p", str(wide)], check=True, timeout=60)
                player, sizes = self.player(PlainPlayer), []
                player.pictureChanged.connect(lambda image: sizes.append((image.width(), image.height())))
                player.setSource(QUrl.fromLocalFile(str(wide)))
                self.assertTrue(self.wait(lambda: sizes))
                self.assertEqual(sizes[0], expected)
                player.setSource(QUrl(), wait=30_000)  # 次の回で、同じ名前のファイルを書き直す

    def test_the_missing_component_does_not_stop_the_player(self):
        with patch.object(movie_player, "QMediaPlayer", None):
            player = self.player()
            self.open(player)
            player.play()
            self.assert_it_plays(player)
            self.assertIsNone(player.videoSink())

    @unittest.skipUnless(movie_player.QMediaPlayer, "Qt の再生の部品の無い環境")
    def test_the_gpu_is_not_asked_to_read_a_movie(self):
        """GPU の部品は、PC ごとに違う所で止まる。再生のためには使わせない。利用者が環境変数で決めた物は、そのまま使う。"""
        name = "QT_FFMPEG_DECODING_HW_DEVICE_TYPES"
        code = ("import os, sys, time; from PySide6.QtCore import QProcessEnvironment, QUrl\n"
                "from moviemaker.desktop import create_application; from moviemaker.movie_player import MoviePlayer\n"
                "app = create_application(); player = MoviePlayer(); seen = []; player.pictureChanged.connect(seen.append)\n"
                "player.setSource(QUrl.fromLocalFile(sys.argv[1])); player.play(); until = time.monotonic() + 30\n"
                "while not seen and time.monotonic() < until: app.processEvents(); time.sleep(.01)\n"
                "told = QProcessEnvironment.systemEnvironment().value(sys.argv[2])\n"
                "print('見えた' if seen else '見えない', told, flush=True); os._exit(0)\n")
        for given, wanted in ((None, ","), ("d3d11va", "d3d11va")):
            env = {**os.environ, "PYTHONUTF8": "1"}
            env.pop(name, None)
            if given:
                env[name] = given
            done = subprocess.run([sys.executable, "-c", code, self.movie, name], env=env, timeout=60, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
            self.assertIn(f"見えた {wanted}\n", done.stdout, done.stderr[-2000:])

    def test_the_screens_open_without_the_component(self):
        """部品が隔離された PC でも、アプリの起動までは止めない。"""
        code = ("import sys; sys.modules['PySide6.QtMultimedia'] = None; import moviemaker.desktop, moviemaker.studio;"
                "from moviemaker.movie_player import QMediaPlayer; assert QMediaPlayer is None")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=120, cwd=Path(__file__).parent,
                              env={**os.environ, "MOVIEMAKER_LOG_DIR": str(self.root)})
        self.assertEqual(done.returncode, 0, done.stderr.decode(errors="replace"))

    def test_the_place_is_kept_when_the_way_is_changed(self):
        kind = self.broken(loads=True)
        player = self.player()
        self.open(player)
        player.pause()
        kind.made[0].at = 1500
        kind.made[0].errorOccurred.emit(movie_player.ResourceError, "途中で落ちた")
        self.assertTrue(self.wait(lambda: self.pictures))
        self.assertEqual((player.position(), self.pictures[-1][1]), (1500, "lime"))
        self.assertEqual(player.playbackState(), PlaybackState.PausedState)

    def test_a_silent_device_is_taken_off_before_giving_up(self):
        """音の装置が止まっているだけなら、Qt の再生のまま、音だけを外して続ける。"""
        kind = self.broken(loads=True, moves_without_sound=True)
        with patch.object(movie_player, "STALL_WAIT", 40):
            player, told = self.player(), []
            player.soundLost.connect(told.append)
            self.open(player)
            player._sound = kind.made[0].sound = object()
            player._pictures = 1  # 最初の絵は出た
            player.play()
            self.assertTrue(self.wait(lambda: told))
            self.assertIsNone(kind.made[0].sound)
            self.assertIs(player._active, kind.made[0])
            self.assertEqual(told, [movie_player.SOUND_STOPS])  # 装置はつながっている。見つからないとは言わない

    def test_no_sound_device_means_no_sound_output(self):
        kind = self.broken(loads=True)
        with patch.object(movie_player.QGuiApplication, "platformName", return_value="windows"), \
                patch.object(movie_player, "QMediaDevices") as devices, patch.object(movie_player, "QAudioOutput") as output:
            for missing in (True, False):
                devices.defaultAudioOutput.return_value.isNull.return_value = missing
                player, told = self.player(), []
                player.soundLost.connect(told.append)
                self.open(player)
                self.assertEqual(output.called, not missing)
                self.assertEqual(kind.made[-1].sound is None, missing)
                self.assertEqual(told, [movie_player.NO_DEVICE] if missing else [])

    def test_the_wait_is_not_repeated_for_every_movie(self):
        self.broken()
        with patch.object(movie_player, "LOAD_WAIT", 30):
            for _ in range(movie_player.BEATEN_LIMIT):
                player = self.player()
                self.open(player)
                self.assertTrue(self.wait(lambda: self.pictures))
        with patch.object(movie_player, "LOAD_WAIT", 60000):
            player = self.player()
            self.open(player)
            self.assertTrue(self.wait(lambda: self.pictures, 10))

    def test_an_unreadable_movie_tells_the_first_reason(self):
        broken = self.root / "broken.mp4"
        broken.write_bytes(b"not a movie")
        for path in (broken, self.root / "gone.mp4"):
            with self.subTest(path.name):
                self.broken(reason="Could not open file")
                player, errors = self.player(), []
                player.errorOccurred.connect(lambda _code, reason: errors.append(reason))
                player.setSource(QUrl.fromLocalFile(str(path)))
                self.assertTrue(self.wait(lambda: errors))
                self.assertEqual(errors, ["Could not open file"])

    def test_the_playback_window(self):
        self.broken(available=False)
        view = Playback(self.movie, None, temporary=False, following="動画編集で開く")
        self.addCleanup(view.deleteLater)
        self.addCleanup(view.reject)
        view.show()
        self.assertTrue(self.wait(view.play_button.isEnabled))
        self.assertTrue(view.sound_note.isVisible())
        self.assertIn("絵だけ", view.sound_note.text())
        self.assertIn("ファイルに保存した動画", view.notice.text())
        shown = lambda: color(view.video.grab().toImage())
        self.assertTrue(self.wait(lambda: shown() == "red"))
        QTest.mouseClick(view.play_button, Qt.MouseButton.LeftButton)
        self.assertEqual(view.play_button.text(), "一時停止")
        self.assertTrue(self.wait(lambda: shown() == "lime"))
        self.assertTrue(view.clock.text().endswith("/ 00:03"))
        self.assertGreater(view.seek.value(), 900)
        QTest.mouseClick(view.play_button, Qt.MouseButton.LeftButton)
        self.assertEqual(view.play_button.text(), "再生")
        view.seek.setFocus()
        QTest.keyClick(view.seek, Qt.Key.Key_End)
        self.assertTrue(self.wait(lambda: shown() == "blue"))

    def test_the_editor_screen(self):
        self.broken(available=False)
        settings = QSettings(str(self.root / "studio.ini"), QSettings.Format.IniFormat)
        studio = Studio(settings, None)
        self.addCleanup(studio.deleteLater)
        studio.add_paths([self.movie], initial=True)

        def close():
            studio.saved = studio.movie
            studio.reject()
        self.addCleanup(close)
        studio.show()
        self.assertTrue(self.wait(lambda: not studio.picture.isNull()))
        self.assertEqual(color(studio.picture.toImage()), "red")
        studio.toggle()
        self.assertTrue(self.wait(lambda: studio.slider.value() > 1100))
        self.assertEqual(color(studio.picture.toImage()), "lime")
        studio.slider.setValue(2500)
        self.assertTrue(self.wait(lambda: color(studio.picture.toImage()) == "blue"))
        self.assertFalse(studio.player.isPlaying())
        # 読み込みを待つ間に静止画を選ぶと、待つ物が無くなる。待つように案内し続けない
        still = self.root / "still.png"
        studio.picture.save(str(still))
        studio.add_paths([still])
        studio.timeline.setCurrentCell(0, 0)
        studio.player.loadingSlowly.emit(movie_player.SLOW_NOTE)
        self.assertEqual(studio.status.text(), movie_player.SLOW_NOTE)
        studio.timeline.setCurrentCell(0, 1)
        self.assertTrue(studio.current().still)
        self.assertEqual(studio.status.text(), "")


if __name__ == "__main__":
    unittest.main()
