"""Qt の再生が使えない PC でも、動画の絵が進むことの試験。"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtCore import QObject, QSettings, Qt, QUrl, Signal
from PySide6.QtGui import QImage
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
        cls.movie = str(cls.root / "動画 1.mp4")
        inputs = [part for name in COLORS for part in ("-f", "lavfi", "-i", f"color={name}:s=320x180:r=24:d=1")]
        pipeline.ffmpeg_run(["-nostdin", "-v", "error", "-y", *inputs, "-f", "lavfi", "-i", "sine=duration=3",
                             "-filter_complex", "[0][1][2]concat=n=3[v]", "-map", "[v]", "-map", "3", "-pix_fmt", "yuv420p",
                             cls.movie], check=True, timeout=60)

    def setUp(self):
        self.enterContext(patch.object(movie_player, "_stuck", 0))
        self.enterContext(patch.object(movie_player, "log"))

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

    def test_the_file_is_let_go_when_closed(self):
        """Windows では、開いたままの動画を消せない。一時的なプレビューは、閉じるとすぐに消す。"""
        copy = self.root / "copy.mp4"
        for wait in (lambda: True, lambda: self.pictures):
            copy.write_bytes(Path(self.movie).read_bytes())
            player = self.player(PlainPlayer)
            player.setSource(QUrl.fromLocalFile(str(copy)))
            player.play()
            self.wait(wait)
            reader = player._reader
            player.setSource(QUrl())
            copy.unlink()
            if reader is not None:
                self.assertFalse(reader._thread.is_alive())
                self.assertIsNotNone(reader._process.poll())

    def test_each_way_of_failing_ends_in_moving_pictures(self):
        for name, ways in (("Windows の動画の部品が無い", dict(available=False)),
                           ("開くと失敗する", dict(reason="Could not open file")),
                           ("読み込みが終わらない", {}),
                           ("再生が進まない", dict(loads=True))):
            with self.subTest(name), patch.object(movie_player, "LOAD_WAIT", 60), patch.object(movie_player, "STALL_WAIT", 40), \
                    patch.object(movie_player, "_stuck", 0):
                kind = self.broken(**ways)
                player, told, errors = self.player(), [], []
                player.soundLost.connect(told.append)
                player.errorOccurred.connect(lambda *what: errors.append(what))
                self.open(player)
                player.play()
                self.assert_it_plays(player)
                self.assertEqual((told, errors), ([movie_player.PLAIN_NOTE], []))
                self.assertTrue(not kind.made[0].sources or kind.made[0].sources[-1].isEmpty())  # Qt の側は、ファイルを放している

    def test_the_missing_component_does_not_stop_the_player(self):
        with patch.object(movie_player, "QMediaPlayer", None):
            player = self.player()
            self.open(player)
            player.play()
            self.assert_it_plays(player)
            self.assertIsNone(player.videoSink())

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
            player.play()
            self.assertTrue(self.wait(lambda: told))
            self.assertIsNone(kind.made[0].sound)
            self.assertIs(player._active, kind.made[0])
            self.assertEqual(told, [movie_player.NO_DEVICE])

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
            for _ in range(movie_player.STUCK_LIMIT):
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


if __name__ == "__main__":
    unittest.main()
