"""動画を再生する部品。Qt の再生が使えない PC でも、同梱の ffmpeg で絵を取り出して再生を続ける。

Qt の再生は、Windows の動画の部品、音の装置、ドライバーに頼る。どれかが欠けても、読み込み中のまま待たせたり、
再生できないと断ったりしない。使い方は QMediaPlayer と同じで、絵は pictureChanged（QImage）で届く。
"""
import enum
import os
import queue
import re
import subprocess
import threading
import time

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter
from PySide6.QtWidgets import QWidget

from .debuglog import write as log
from .pipeline import ffmpeg_run, ffmpeg_start

try:
    from PySide6.QtMultimedia import QAudioOutput, QMediaDevices, QMediaPlayer, QVideoSink
    PlaybackState, MediaStatus = QMediaPlayer.PlaybackState, QMediaPlayer.MediaStatus
    ResourceError = QMediaPlayer.Error.ResourceError
except ImportError as _missing:  # 部品が隔離されたか欠けた PC。再生のために、アプリの起動まで止めない
    QAudioOutput = QMediaDevices = QMediaPlayer = QVideoSink = None
    PlaybackState = enum.Enum("PlaybackState", "StoppedState PlayingState PausedState")
    MediaStatus = enum.Enum("MediaStatus", "NoMedia LoadingMedia LoadedMedia StalledMedia BufferingMedia BufferedMedia "
                                           "EndOfMedia InvalidMedia")
    ResourceError = 1
    log("Qt の再生の部品を読み込めませんでした", str(_missing))

# 読み込みが終わらないときと、再生が進まないときに、待つのをやめるまでのミリ秒
LOAD_WAIT = 6000
STALL_WAIT = 4000
# ffmpeg のコマが、このミリ秒より遅れて届いたら、時計を合わせ直す
LATE = 150
# 待っても読み込めないことが続いたら、次の動画からは、待たずに ffmpeg で再生する
STUCK_LIMIT = 2
# ffmpeg で再生するときの、絵の最大の幅と高さ、1 秒あたりのコマ数の上限。遅い PC でも間に合う大きさにする
PLAIN_WIDTH, PLAIN_HEIGHT, PLAIN_RATE = 960, 540, 30

NO_DEVICE = "音の出る装置が見つからないため、絵だけを再生しています。動画のファイルの音は、そのままです。"
PLAIN_NOTE = ("この PC の再生の部品が使えないため、絵だけを再生しています。"
              "動画のファイルの音は、そのままです。ほかの再生アプリで確かめられます。")

_stuck = 0


class Screen(QWidget):
    """届いた絵を、縦横の比を保って描く欄。GPU の窓を使わないので、ドライバーとの相性で黒くならない。"""

    def __init__(self, player=None):
        super().__init__()
        self._player = player
        self._image = QImage()
        if player is not None:
            player.pictureChanged.connect(self.show_image)

    def videoSink(self):
        return self._player and self._player.videoSink()

    def show_image(self, image):
        self._image = image
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0e1118"))
        if not self._image.isNull():
            size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            place = self.rect().adjusted((self.width() - size.width()) // 2, (self.height() - size.height()) // 2, 0, 0)
            place.setSize(size)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(place, self._image)
        painter.end()


class _Reader:
    """ffmpeg で、start ミリ秒からのコマを、裏で順に取り出す。frames に（時刻, 絵）が入り、終わりは None が入る。"""

    def __init__(self, path, start, rate):
        self.start = start
        self.frames = queue.Queue(maxsize=6)
        self._path, self._rate = path, rate
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._process = None
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _put(self, item):
        while not self._stopped.is_set():
            try:
                self.frames.put(item, timeout=.1)
                return
            except queue.Full:
                pass

    def _read(self):
        try:
            process = ffmpeg_start(
                ["-nostdin", "-v", "error", *(["-ss", f"{self.start / 1000:.3f}"] if self.start else []), "-i", self._path,
                 "-map", "0:V:0", "-an", "-sn",
                 "-vf", f"fps={self._rate:g},scale='min({PLAIN_WIDTH},iw)':'min({PLAIN_HEIGHT},ih)':"
                        "force_original_aspect_ratio=decrease",
                 "-f", "image2pipe", "-c:v", "bmp", "pipe:1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except (OSError, RuntimeError) as exc:
            log("ffmpeg で再生できませんでした", str(exc))
            self._put(None)
            return
        with self._lock:
            self._process = process
            if self._stopped.is_set():
                process.kill()
        with process:
            count = 0
            while not self._stopped.is_set():
                head = process.stdout.read(14)  # BMP の先頭。3〜6 バイト目が、この絵の大きさ
                if len(head) < 14:
                    break
                body = process.stdout.read(int.from_bytes(head[2:6], "little") - 14)
                self._put((self.start + count * 1000 / self._rate, QImage.fromData(head + body, "BMP")))
                count += 1
            if process.poll() is None:
                process.kill()
        self._put(None)

    def stop(self):
        """読むのをやめ、動画のファイルを手放す。手放すまで待たないと、Windows では、このあとファイルを消せない。"""
        self._stopped.set()
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                self._process.kill()
        self._thread.join(3)


def _look(path, answer):
    """動画の長さ（ミリ秒）、1 秒のコマ数、音の有無を answer に入れる。読めなければ None を入れる。"""
    try:
        said = ffmpeg_run(["-nostdin", "-hide_banner", "-i", path], capture_output=True, timeout=15).stderr.decode(errors="replace")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
        log("ffmpeg で動画を調べられませんでした", str(exc))
        answer.put(None)
        return
    streams = re.findall(r"^\s*Stream #\d+:\d+[^\n]*?: (Video|Audio): ([^\n]*)", said, re.M)
    pictures = [text for kind, text in streams if kind == "Video" and "(attached pic)" not in text]
    if not pictures:
        answer.put(None)
        return
    length = re.search(r"^\s*Duration: (\d+):(\d+):([\d.]+)", said, re.M)
    hours, minutes, seconds = map(float, length.groups()) if length else (0, 0, 0)
    rate = re.search(r"([\d.]+) (?:fps|tbr)", pictures[0])
    rate = float(rate[1]) if rate else 0
    answer.put((round((3600 * hours + 60 * minutes + seconds) * 1000), min(rate, PLAIN_RATE) if rate >= 1 else 24,
                any(kind == "Audio" for kind, _ in streams)))


class PlainPlayer(QObject):
    """同梱の ffmpeg だけで、絵を時刻どおりに出す再生。音は出さない。"""
    pictureChanged = Signal(QImage)
    positionChanged = Signal(int)
    durationChanged = Signal(int)
    seekableChanged = Signal(bool)
    playbackStateChanged = Signal(object)
    mediaStatusChanged = Signal(object)
    errorOccurred = Signal(object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._path, self._answer, self._reader, self._looking = "", None, None, None
        self._duration, self._rate, self._sound, self._loops = 0, 24, False, 1
        self._state, self._status = PlaybackState.StoppedState, MediaStatus.NoMedia
        self._wanted = None  # 読み込みが終わったら移る状態
        self._position = 0
        self._since = None  # 再生の時計。この時刻に _from ミリ秒を映していた
        self._from = 0
        self._next = None  # まだ時刻の来ていないコマ
        self._last = 0  # 最後に出したコマの時刻
        self._over = False  # 最後のコマまで取り出したか
        self._first = False  # 時刻を待たずに、次の 1 枚をすぐ出すか
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(10)
        self._timer.timeout.connect(self._tick)
        self._seeking = QTimer(self)  # つまみを引く間、動くたびに ffmpeg を起動し直さない
        self._seeking.setSingleShot(True)
        self._seeking.setInterval(40)
        self._seeking.timeout.connect(self._open)
        self._held = held = []  # 閉じずに捨てられたときに、裏の ffmpeg を残さない
        self.destroyed.connect(lambda: [reader.stop() for reader in held])

    def duration(self):
        return self._duration

    def position(self):
        return round(self._position)

    def isSeekable(self):
        return self._duration > 0

    def hasAudio(self):
        return self._sound

    def playbackState(self):
        return self._state

    def mediaStatus(self):
        return self._status

    def setLoops(self, loops):
        self._loops = loops

    def _set_state(self, state):
        if state != self._state:
            self._state = state
            self.playbackStateChanged.emit(state)

    def _set_status(self, status):
        if status != self._status:
            self._status = status
            self.mediaStatusChanged.emit(status)

    def _move(self, position):
        if round(position) != round(self._position):
            self._position = position
            self.positionChanged.emit(round(position))

    def _close(self):
        self._seeking.stop()
        self._next = self._since = None
        if self._reader is not None:
            self._reader.stop()
            self._held.clear()
            self._reader = None

    def _open(self):
        self._close()
        # 終わりちょうどを開くと 1 枚も無いので、最後のコマに当たる所から読む
        last = max(0, self._duration - 1500 / self._rate) if self._duration else self._position
        self._reader = _Reader(self._path, min(self._position, last), self._rate)
        self._held.append(self._reader)
        self._first, self._over, self._last = True, False, self._reader.start
        self._timer.start()

    def setSource(self, url):
        self._close()
        self._timer.stop()
        if self._looking is not None:
            self._looking.join(3)  # 調べ終わるまで、動画のファイルが開いたままになる
            self._looking = None
        self._path, self._wanted, self._answer = url.toLocalFile(), None, None
        self._set_state(PlaybackState.StoppedState)
        self._position = 0
        if self._duration:
            self._duration = 0
            self.durationChanged.emit(0)
            self.seekableChanged.emit(False)
        if not self._path:
            self._set_status(MediaStatus.NoMedia)
            return
        self._set_status(MediaStatus.LoadingMedia)
        self._answer = queue.Queue()
        self._looking = threading.Thread(target=_look, args=(self._path, self._answer), daemon=True)
        self._looking.start()
        self._timer.start()

    def _loaded(self):
        try:
            found = self._answer.get_nowait()
        except queue.Empty:
            return
        self._answer = None
        if found is None:
            self._timer.stop()
            self._set_status(MediaStatus.InvalidMedia)
            self.errorOccurred.emit(ResourceError, "動画のファイルを読めません。")
            return
        self._duration, self._rate, self._sound = found
        self._position = min(self._position, self._duration)
        self._open()
        self.durationChanged.emit(self._duration)
        self.seekableChanged.emit(self.isSeekable())
        self._set_status(MediaStatus.LoadedMedia)
        if self._wanted is not None and self._reader is not None:
            (self.play if self._wanted == PlaybackState.PlayingState else self.pause)()

    def play(self):
        if self._status in (MediaStatus.LoadingMedia, MediaStatus.NoMedia, MediaStatus.InvalidMedia):
            self._wanted = PlaybackState.PlayingState
            return
        if self._status == MediaStatus.EndOfMedia:
            self._position = 0
            self._open()
        elif self._reader is None and not self._seeking.isActive():
            self._open()
        self._since = None  # 次のコマが来た時から、時計を進める
        self._set_status(MediaStatus.BufferedMedia)
        self._set_state(PlaybackState.PlayingState)
        self._timer.start()

    def pause(self):
        if self._status in (MediaStatus.LoadingMedia, MediaStatus.NoMedia, MediaStatus.InvalidMedia):
            self._wanted = PlaybackState.PausedState
            return
        self._since = None
        self._set_state(PlaybackState.PausedState)

    def stop(self):
        self._wanted = None
        self._close()
        self._set_state(PlaybackState.StoppedState)
        if self._status not in (MediaStatus.LoadingMedia, MediaStatus.NoMedia, MediaStatus.InvalidMedia):
            self._set_status(MediaStatus.LoadedMedia)
            self._move(0)

    def setPosition(self, position):
        position = max(0, position)
        if self._answer is not None:
            self._position = position
            return
        if not self._duration:
            return
        self._move(min(position, self._duration))
        self._since = None
        if self._status == MediaStatus.EndOfMedia:
            self._set_status(MediaStatus.LoadedMedia)
        self._seeking.start()

    def _tick(self):
        if self._answer is not None:
            self._loaded()
            return
        if self._seeking.isActive():
            return
        playing = self._state == PlaybackState.PlayingState
        if self._reader is None or not playing and not self._first:
            self._timer.stop()  # 止まっている間は、何もしない
            return
        now, shown = time.monotonic(), None
        while True:
            if self._next is None and not self._over:
                try:
                    self._next = self._reader.frames.get_nowait()
                    self._over = self._next is None
                except queue.Empty:
                    break
            if self._over:
                break
            at, image = self._next
            if playing and (self._since is None or self._from + (now - self._since) * 1000 - at > LATE):
                self._since, self._from = now, at  # 取り出しが遅れたら、コマを飛ばさずに、時計のほうを合わせる
            if not self._first and (not playing or at > self._from + (now - self._since) * 1000):
                break
            shown, self._next, self._first = image, None, False
            self._last = at
        if shown is not None:
            if not shown.isNull():
                self.pictureChanged.emit(shown)
            if playing and self._reader is not None:
                self._move(self._last)
        if self._over and self._reader is not None:
            if not playing:
                self._first = False
            elif self._since is None or self._from + (now - self._since) * 1000 >= self._last + 1000 / self._rate:
                self._finish()

    def _finish(self):
        if self._loops == -1:
            self._position = 0
            self._open()
            return
        self._close()
        self._timer.stop()
        self._move(self._duration or self._position)
        self._set_status(MediaStatus.EndOfMedia)
        self._set_state(PlaybackState.StoppedState)


class MoviePlayer(QObject):
    """Qt の再生を使い、使えないと分かったら PlainPlayer に替える。替えても、位置と、再生中か止めているかは変わらない。"""
    PlaybackState, MediaStatus = PlaybackState, MediaStatus
    pictureChanged = Signal(QImage)
    positionChanged = Signal(int)
    durationChanged = Signal(int)
    seekableChanged = Signal(bool)
    playbackStateChanged = Signal(object)
    mediaStatusChanged = Signal(object)
    errorOccurred = Signal(object, str)
    soundLost = Signal(str)  # 絵だけの再生になったことと、その理由

    def __init__(self, parent=None):
        super().__init__(parent)
        self._url, self._loops, self._position, self._wanted = QUrl(), 1, 0, None
        self._sound = self._frame = None
        self._no_device, self._told, self._pictures = False, False, 0
        self._failure = ""  # Qt の再生が失敗した理由。ffmpeg でも読めないときに、これを見せる
        self._sink = QVideoSink(self) if QMediaPlayer else None
        self._qt = QMediaPlayer(self) if QMediaPlayer else None
        self._plain = PlainPlayer(self)
        self._active = self._qt or self._plain
        for engine in filter(None, (self._qt, self._plain)):
            self._join(engine)
        self._plain.pictureChanged.connect(self.pictureChanged)
        if self._qt:
            self._qt.setVideoSink(self._sink)
            self._sink.videoFrameChanged.connect(self._framed)
        self._convert = QTimer(self)  # 絵への変換が遅れた PC で、古いコマを溜めずに、最後の 1 枚だけを出す
        self._convert.setSingleShot(True)
        self._convert.timeout.connect(self._draw)
        self._loading = QTimer(self)
        self._loading.setSingleShot(True)
        self._loading.timeout.connect(self._load_late)
        self._moving = QTimer(self)
        self._moving.timeout.connect(self._check_moving)
        self._seen = None

    def _join(self, engine):
        def passing(signal):
            return lambda *values: signal.emit(*values) if self._active is engine else None
        engine.positionChanged.connect(passing(self.positionChanged))
        engine.durationChanged.connect(passing(self.durationChanged))
        engine.seekableChanged.connect(passing(self.seekableChanged))
        engine.playbackStateChanged.connect(passing(self.playbackStateChanged))
        engine.mediaStatusChanged.connect(lambda status: self._status(engine, status))
        engine.errorOccurred.connect(lambda code, reason: self._error(engine, code, reason))

    # 使う側から見える操作。QMediaPlayer と同じ名前にそろえる
    def videoSink(self):
        return self._sink

    def source(self):
        return self._url

    def duration(self):
        return self._active.duration()

    def position(self):
        return self._active.position()

    def isSeekable(self):
        return self._active.isSeekable()

    def playbackState(self):
        return self._active.playbackState()

    def isPlaying(self):
        return self.playbackState() == PlaybackState.PlayingState

    def mediaStatus(self):
        return self._active.mediaStatus()

    def setLoops(self, loops):
        self._loops = loops
        self._active.setLoops(loops)

    def setSource(self, url):
        self._loading.stop()
        self._moving.stop()
        self._url, self._frame, self._pictures = url, None, 0
        self._wanted, self._position, self._told, self._failure = None, 0, False, ""
        if self._active is self._plain:
            self._plain.setSource(QUrl())
        if self._qt and self._qt.isAvailable() and _stuck < STUCK_LIMIT:
            self._active = self._qt
            if not url.isEmpty():
                self._set_sound()
                self._loading.start(LOAD_WAIT)
            self._qt.setLoops(self._loops)
            self._qt.setSource(url)
            return
        self._active = self._plain
        self._plain.setLoops(self._loops)
        self._plain.setSource(url)

    def play(self):
        self._wanted = PlaybackState.PlayingState
        self._active.play()
        self._watch()

    def pause(self):
        self._wanted = PlaybackState.PausedState
        self._active.pause()
        self._watch()

    def stop(self):
        self._wanted = None
        self._moving.stop()
        self._active.stop()

    def setPosition(self, position):
        self._position = position
        self._active.setPosition(position)

    def _set_sound(self):
        """音の出口があるときだけつなぐ。無い PC でつなぐと、音の時計が進まず、絵も止まることがある。"""
        if QGuiApplication.platformName() in ("offscreen", "minimal"):
            return
        self._no_device = QMediaDevices.defaultAudioOutput().isNull()
        if self._no_device:
            self._qt.setAudioOutput(None)
            self._sound = None
        elif self._sound is None:
            self._sound = QAudioOutput(self)
            self._qt.setAudioOutput(self._sound)

    def _tell(self, reason):
        if not self._told:
            self._told = True
            self.soundLost.emit(reason)

    def _status(self, engine, status):
        global _stuck
        if self._active is not engine:
            return
        if status in (MediaStatus.LoadedMedia, MediaStatus.BufferedMedia):
            self._loading.stop()
            if engine is self._qt:
                _stuck = 0
                if self._no_device and engine.hasAudio():
                    self._tell(NO_DEVICE)
            elif engine.hasAudio():
                self._tell(PLAIN_NOTE)
        self.mediaStatusChanged.emit(status)

    def _error(self, engine, code, reason):
        if self._active is not engine:
            return
        if engine is self._qt and os.path.isfile(self._url.toLocalFile()):
            self._fall_back(reason)
            return
        self._loading.stop()
        self._moving.stop()
        self.errorOccurred.emit(code, self._failure or reason)

    def _framed(self, frame):
        if self._active is self._qt and frame.isValid():
            self._pictures += 1
            self._frame = frame
            if not self._convert.isActive():
                self._convert.start(0)

    def _draw(self):
        frame, self._frame = self._frame, None
        if frame is not None and self._active is self._qt:
            image = frame.toImage()
            if not image.isNull():
                self.pictureChanged.emit(image)

    def _load_late(self):
        global _stuck
        if self._active is self._qt and self._qt.mediaStatus() in (MediaStatus.LoadingMedia, MediaStatus.NoMedia):
            _stuck += 1
            self._fall_back("動画の読み込みが終わりません。")

    def _watch(self):
        if self._active is self._qt and not self._url.isEmpty():
            self._seen = None
            self._moving.start(STALL_WAIT)

    def _check_moving(self):
        """再生中なのに位置も絵も進まないか、止めた絵が出てこなければ、音を外し、それでもだめなら ffmpeg に替える。"""
        if self._active is not self._qt:
            self._moving.stop()
            return
        if self._qt.mediaStatus() in (MediaStatus.LoadingMedia, MediaStatus.NoMedia):
            return  # 読み込みの遅れは _load_late が見る
        state, seen = self._qt.playbackState(), (self._qt.position(), self._pictures)
        before, self._seen = self._seen, seen
        no_picture = not self._pictures and self._qt.hasVideo()
        if state == PlaybackState.PlayingState and (seen == before or before and no_picture):
            if self._sound is not None:
                self._sound = None
                self._qt.setAudioOutput(None)
                self._tell(NO_DEVICE)
                self._seen = None
            else:
                self._fall_back("再生が進みません。")
        elif state == PlaybackState.PausedState and before and no_picture:
            self._fall_back("動画の絵が出てきません。")
        elif state != PlaybackState.PlayingState and not no_picture:
            self._moving.stop()

    def _fall_back(self, reason):
        log("Qt の再生が使えないため、ffmpeg で再生します", f"{self._url.toLocalFile()}: {reason}")
        self._failure = reason
        self._loading.stop()
        self._moving.stop()
        position = max(self._qt.position(), self._position if self._qt.duration() <= 0 else 0)
        self._active = self._plain
        self._qt.stop()
        self._qt.setSource(QUrl())
        self._plain.setLoops(self._loops)
        self._plain.setSource(self._url)
        self._plain.setPosition(position)
        if self._wanted is not None:
            (self._plain.play if self._wanted == PlaybackState.PlayingState else self._plain.pause)()
