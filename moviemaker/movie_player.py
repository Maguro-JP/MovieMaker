"""動画を再生する部品。Qt の再生が使えない PC でも、同梱の ffmpeg で絵を取り出して再生を続ける。

Qt の再生は、Windows の動画の部品、音の装置、ドライバーに頼る。どれかが欠けても、読み込み中のまま待たせたり、
再生できないと断ったりしない。使い方は QMediaPlayer と同じで、絵は pictureChanged（QImage）で届く。
"""
import enum
import os
import queue
import random
import re
import subprocess
import threading
import time

from PySide6.QtCore import QCoreApplication, QObject, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter
from PySide6.QtWidgets import QWidget
from shiboken6 import isValid

from .debuglog import write as log
from .pipeline import ffmpeg_start

# Qt は、動画を読むときに、まず GPU の部品を試す。ドライバーの作りで止まることがあり、止まると画面ごと動かなくなる。
# 絵は画面に描く前に CPU へ戻すので、GPU を使っても得が小さい。「,」は、使わないという指定（Qt の文書にある書き方）。
os.environ.setdefault("QT_FFMPEG_DECODING_HW_DEVICE_TYPES", ",")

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

# Qt の読み込みが終わらないときと、再生が進まないときに、ffmpeg でも試し始めるまでのミリ秒
LOAD_WAIT = 6000
STALL_WAIT = 4000
# ffmpeg が先に絵を出してから、Qt の読み込みを待つミリ秒。保存先の応答が戻った直後は、どちらも同じ頃に終わる
GRACE = 1000
# 動画のファイルを手放すまで、画面のスレッドで待つミリ秒の上限。これを過ぎたら、裏で手放す
RELEASE_WAIT = 200
# ffmpeg のコマが、このミリ秒より遅れて届いたら、時計を合わせ直す
LATE = 150
# ffmpeg では読めるのに、Qt では読めないことが続いたら、次の動画からは、待たずに両方で試す
BEATEN_LIMIT = 2
# 終わらない Qt の読み込みが、これだけ溜まっている間は、新しく Qt に読ませない
STRANDED_LIMIT = 4
# ffmpeg で再生するときの、絵の最大の幅と高さ、1 秒あたりのコマ数の上限。遅い PC でも間に合う大きさにする
PLAIN_WIDTH, PLAIN_HEIGHT, PLAIN_RATE = 960, 540, 30

KEPT_SOUND = "動画のファイルの音は、そのままです。"
NO_DEVICE = "音の出る装置が見つからないため、絵だけを再生しています。" + KEPT_SOUND
SOUND_STOPS = "音を出そうとすると再生が止まるため、絵だけを再生しています。" + KEPT_SOUND
PLAIN_NOTE = ("いつもの方法では再生できないため、絵だけを再生しています。" + KEPT_SOUND
              + "音は、ほかの再生アプリで確かめられます。")
SLOW_NOTE = "動画の読み込みに時間がかかっています。このままお待ちください。"
NO_PICTURE = "動画から絵を取り出せません。"

_beaten = 0


_CLOSED = (MediaStatus.NoMedia, MediaStatus.InvalidMedia)  # Qt が、動画のファイルを開いていない状態


def _probe(path):
    """path を裏で少しだけ読み、保存先が応えたら立つ Event を返す。応えない保存先でも、呼んだ側は止まらない。"""
    done = threading.Event()

    def read():
        try:
            with open(path, "rb") as file:
                size = file.seek(0, 2)
                file.seek(random.randrange(size) if size else 0)  # いつも同じ所だと、メモリーに残った分が返る
                file.read(1)
        except OSError:
            size = 0  # 開けないという答えも、応えたことに変わりはない
        done.set()
    threading.Thread(target=read, daemon=True).start()
    return done


class _Stranded(QObject):
    """読み込みの途中で手放した Qt の再生を、手放せるようになるまで預かる。

    QMediaPlayer は、setSource、stop、setVideoSink、破棄のどれでも、読んでいる途中のファイルの応答を、画面のスレッドで
    待つことがある。触ると、保存先が応えるまでアプリの画面が固まる。応えたと分かるまで、どれも行わない。
    pause と setPosition と setAudioOutput は、待たない（遅い保存先を模して測った）。
    """

    def __init__(self):
        super().__init__()
        self._kept = []  # [Qt の再生, 動画の場所, 保存先の応答を待つ Event。読み込みの途中なら None]
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._look)

    def __len__(self):
        return len(self._kept)

    def loading(self):
        return sum(answer is None for _qt, _path, answer in self._kept)

    def keep(self, qt, path, answer):
        if answer is None:  # 終わらない読み込みが、ほかの読み込みの順番をふさがないように、裏のスレッドの枠を足す
            pool = QThreadPool.globalInstance()
            pool.setMaxThreadCount(pool.maxThreadCount() + 1)
        self._kept.append([qt, path, answer])
        self._timer.start()

    def _look(self):
        for item in list(self._kept):
            qt, path, answer = item
            if answer is None:
                if qt.mediaStatus() == MediaStatus.LoadingMedia:
                    continue
                pool = QThreadPool.globalInstance()
                pool.setMaxThreadCount(pool.maxThreadCount() - 1)
                if qt.mediaStatus() in _CLOSED:
                    self._kept.remove(item)
                    _discard(qt)
                else:
                    item[2] = _probe(path)
            elif answer.is_set():
                self._kept.remove(item)
                _discard(qt)
        if not self._kept:
            self._timer.stop()


_stranded = None


def stranded():
    """手放せていない Qt の再生を預かる所。"""
    global _stranded
    if _stranded is None:
        _stranded = _Stranded()
    return _stranded


def waiting_for_files():
    """応えない保存先を待ったままの、Qt の再生があるか。"""
    return _stranded is not None and len(_stranded) > 0


def end(code, settings=None):
    """アプリを閉じた後に呼ぶ。応えない保存先を待つ再生が残っていたら、設定を保存して、すぐに終える。

    Qt は、アプリの終わりに、その応答を待つ。窓を閉じたのにアプリが残り、次の版への更新も進まなくなる。
    """
    limit = time.monotonic() + 1
    while waiting_for_files() and time.monotonic() < limit:
        QCoreApplication.processEvents()
        time.sleep(.02)
    if waiting_for_files():
        log("動画の保存先が応えないため、待たずに終えます")
        if settings is not None:
            settings.sync()
        os._exit(code)
    return code


def _discard(qt):
    qt.setSource(QUrl())
    qt.deleteLater()


def _let_go(qt, path, pooled, wait):
    """qt に、動画のファイルを手放させる。wait ミリ秒で手放せなければ裏に預け、偽を返す（qt は、もう使えない）。

    pooled は、Qt が共通のスレッドの枠で読み込んだか。真なら、枠が空いたかどうかで、読み込みの終わりが分かる。
    """
    if not path or qt.mediaStatus() in _CLOSED:
        qt.setSource(QUrl())
        return True
    answer = None
    if qt.mediaStatus() == MediaStatus.LoadingMedia:
        if pooled and wait and not stranded().loading() and QThreadPool.globalInstance().waitForDone(wait):
            qt.setSource(QUrl())
            return True
        qt.stop()  # 頼んであった再生を取り消す。読み込む前なら、待たない
    else:
        answer = _probe(path)
        if answer.wait(wait / 1000):
            qt.setSource(QUrl())
            return True
        qt.pause()
    qt.setAudioOutput(None)
    stranded().keep(qt, path, answer)
    return False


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


# 画素が正方形でない素材（sar が 1 でない物）は、映る形に直してから、決めた大きさに収める
_SIZE = f"max(1,trunc({{side}}*min(1,min({PLAIN_WIDTH}/(iw*sar),{PLAIN_HEIGHT}/ih))+0.5))"


class _Background:
    """裏のスレッドで ffmpeg を動かし、いつでもやめられるようにする。"""

    def __init__(self):
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._process = None
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def _start(self, args, **how):
        process = ffmpeg_start(args, **how)
        with self._lock:
            self._process = process
            if self._stopped.is_set():
                process.kill()
        return process

    def stop(self):
        """やめさせる。終わるのは待たない。"""
        self._stopped.set()
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                self._process.kill()

    def join(self, seconds):
        self._thread.join(seconds)


class _Reader(_Background):
    """ffmpeg で、start ミリ秒からのコマを、裏で順に取り出す。frames に（時刻, 絵）が入り、終わりは None が入る。"""

    def __init__(self, path, start, rate):
        self.start = start
        self.frames = queue.Queue(maxsize=6)
        self._path, self._rate = path, rate
        super().__init__()

    def _put(self, item):
        while not self._stopped.is_set():
            try:
                self.frames.put(item, timeout=.1)
                return
            except queue.Full:
                pass

    def _work(self):
        try:
            process = self._start(
                ["-nostdin", "-v", "error", *(["-ss", f"{self.start / 1000:.3f}"] if self.start else []), "-i", self._path,
                 "-map", "0:V:0", "-an", "-sn",
                 "-vf", f"fps={self._rate:g},scale='{_SIZE.format(side='iw*sar')}':'{_SIZE.format(side='ih')}'",
                 "-f", "image2pipe", "-c:v", "bmp", "pipe:1"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except (OSError, RuntimeError) as exc:
            log("ffmpeg で再生できませんでした", str(exc))
            self._put(None)
            return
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


class _Look(_Background):
    """動画の長さ（ミリ秒）、1 秒のコマ数、音の有無を調べ、answer に入れる。読めなければ、理由の文を入れる。

    時間では打ち切らない。遅い保存先の動画を、読めない動画と取り違えるため。やめるのは stop だけ。
    """

    def __init__(self, path):
        self.answer = queue.Queue()
        self.refused = False  # ffmpeg を起動できなかった。動画が読めるかどうかは、分かっていない
        self._path = path
        super().__init__()

    def _work(self):
        try:
            with self._start(["-nostdin", "-hide_banner", "-i", self._path],
                             stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as process:
                said = process.stderr.read().decode(errors="replace")
        except (OSError, RuntimeError) as exc:
            log("ffmpeg で動画を調べられませんでした", str(exc))
            self.refused = True
            self.answer.put(str(exc))
            return
        streams = re.findall(r"^\s*Stream #\d+:\d+[^\n]*?: (Video|Audio): ([^\n]*)", said, re.M)
        pictures = [text for kind, text in streams if kind == "Video" and "(attached pic)" not in text]
        if not pictures:
            self.answer.put("動画のファイルを読めません。")
            return
        length = re.search(r"^\s*Duration: (\d+):(\d+):([\d.]+)", said, re.M)
        hours, minutes, seconds = map(float, length.groups()) if length else (0, 0, 0)
        rate = re.search(r"([\d.]+) (?:fps|tbr)", pictures[0])
        rate = float(rate[1]) if rate else 0
        self.answer.put((round((3600 * hours + 60 * minutes + seconds) * 1000), min(rate, PLAIN_RATE) if rate >= 1 else 24,
                         any(kind == "Audio" for kind, _ in streams)))


class PlainPlayer(QObject):
    """同梱の ffmpeg だけで、絵を時刻どおりに出す再生。音は出さない。最初の絵が出たときに、読み込みが終わったと伝える。"""
    pictureChanged = Signal(QImage)
    positionChanged = Signal(int)
    durationChanged = Signal(int)
    seekableChanged = Signal(bool)
    playbackStateChanged = Signal(object)
    mediaStatusChanged = Signal(object)
    errorOccurred = Signal(object, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._path, self._reader, self._looking = "", None, None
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
        self._got = 0  # 今の _reader から届いた絵の数
        self._pictured = False  # この動画の絵が、1 枚でも届いたか
        self.refused = False  # ffmpeg を起動できなかったか
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(10)
        self._timer.timeout.connect(self._tick)
        self._seeking = QTimer(self)  # つまみを引く間、動くたびに ffmpeg を起動し直さない
        self._seeking.setSingleShot(True)
        self._seeking.setInterval(40)
        self._seeking.timeout.connect(self._open)
        self._held = held = []  # 裏で動く物。まだファイルを開いているかもしれない
        self.destroyed.connect(lambda: [each.stop() for each in held])  # 閉じずに捨てられたときに、ffmpeg を残さない

    def duration(self):
        return 0 if self._status == MediaStatus.LoadingMedia else self._duration

    def position(self):
        return round(self._position)

    def isSeekable(self):
        return self.duration() > 0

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
            self._reader = None

    def _hold(self, each):
        self._held[:] = [old for old in self._held if old._thread.is_alive()]
        self._held.append(each)
        return each

    def _open(self):
        self._close()
        # 終わりちょうどを開くと 1 枚も無いので、最後のコマに当たる所から読む
        last = max(0, self._duration - 1500 / self._rate) if self._duration else self._position
        self._reader = self._hold(_Reader(self._path, min(self._position, last), self._rate))
        self._first, self._over, self._last, self._got = True, False, self._reader.start, 0
        self._timer.start()

    def release(self, wait):
        """動画のファイルを手放す。wait ミリ秒までは待つ。手放す前だと、Windows では、このあとファイルを消せない。"""
        self._close()
        self._timer.stop()
        self._looking = None
        for each in self._held:
            each.stop()
        end = time.monotonic() + wait / 1000
        for each in self._held:
            each.join(max(0, end - time.monotonic()))
        self._path = ""

    def setSource(self, url, wait=None):
        self.release(0 if not url.isEmpty() else RELEASE_WAIT if wait is None else wait)
        self._path, self._wanted, self._pictured, self.refused = url.toLocalFile(), None, False, False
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
        self._looking = self._hold(_Look(self._path))
        self._timer.start()

    def _looked(self):
        try:
            found = self._looking.answer.get_nowait()
        except queue.Empty:
            return
        self.refused, self._looking = self._looking.refused, None
        if isinstance(found, str):
            self._fail(found)
            return
        self._duration, self._rate, self._sound = found
        if self._duration:
            self._position = min(self._position, self._duration)
        self._open()

    def _fail(self, reason):
        self._close()
        self._timer.stop()
        self._set_state(PlaybackState.StoppedState)
        self._set_status(MediaStatus.InvalidMedia)
        self.errorOccurred.emit(ResourceError, reason)

    def _loaded(self):
        self._status = MediaStatus.LoadedMedia
        self.durationChanged.emit(self._duration)
        self.seekableChanged.emit(self.isSeekable())
        self.mediaStatusChanged.emit(self._status)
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
        if self._status == MediaStatus.LoadingMedia:
            self._position = position
            if self._looking is None:  # もう最初の絵を取り出している。移った先から取り出し直す
                self._position = min(position, self._duration or position)
                self._seeking.start()
            return
        if not self._duration:
            return
        self._move(min(position, self._duration))
        self._since = None
        if self._status == MediaStatus.EndOfMedia:
            self._set_status(MediaStatus.LoadedMedia)
        self._seeking.start()

    def _tick(self):
        if self._looking is not None:
            self._looked()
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
            if image.isNull():
                self._next = None
                continue
            if playing and (self._since is None or self._from + (now - self._since) * 1000 - at > LATE):
                self._since, self._from = now, at  # 取り出しが遅れたら、コマを飛ばさずに、時計のほうを合わせる
            if not self._first and (not playing or at > self._from + (now - self._since) * 1000):
                break
            shown, self._next, self._first = image, None, False
            self._last = at
            self._got += 1
        if shown is not None:
            self._pictured = True
            if self._status == MediaStatus.LoadingMedia:
                self._loaded()
                playing = self._state == PlaybackState.PlayingState
            self.pictureChanged.emit(shown)
            if playing and self._reader is not None:
                self._move(self._last)
        if self._over and self._reader is not None:
            if not self._got and (not self._pictured or not self._reader.start):
                self._empty()
            elif not playing:
                self._first = False
            elif self._since is None or self._from + (now - self._since) * 1000 >= self._last + 1000 / self._rate:
                self._finish()

    def _empty(self):
        """絵が 1 枚も届かなかったとき。先頭から読んでも無ければ、読めない動画として伝える。"""
        if self._reader.start:
            self._position = 0
            self._open()
        else:
            self._fail(NO_PICTURE)

    def _finish(self):
        # 絵が 1 枚だけの動画は、繰り返しても見た目が変わらない。ffmpeg を起動し直し続けない
        if self._loops == -1 and (self._reader.start or self._got > 1):
            self._position = 0
            self._open()
            return
        self._close()
        self._timer.stop()
        self._move(self._duration or self._position)
        self._set_status(MediaStatus.EndOfMedia)
        self._set_state(PlaybackState.StoppedState)


class MoviePlayer(QObject):
    """Qt の再生を使い、使えないと分かったら PlainPlayer に替える。替えても、位置と、再生中か止めているかは変わらない。

    Qt が進まないだけでは、替えない。保存先が遅いのか、再生の部品が使えないのかを、同じ動画を ffmpeg で開いて見分ける。
    ffmpeg で絵が出たのに、Qt が進まないままなら、替える。どちらも進まなければ、保存先の応答を待つ。
    """
    PlaybackState, MediaStatus = PlaybackState, MediaStatus
    pictureChanged = Signal(QImage)
    positionChanged = Signal(int)
    durationChanged = Signal(int)
    seekableChanged = Signal(bool)
    playbackStateChanged = Signal(object)
    mediaStatusChanged = Signal(object)
    errorOccurred = Signal(object, str)
    soundLost = Signal(str)  # 絵だけの再生になったことと、その理由
    loadingSlowly = Signal(str)  # 読み込みが長くかかっていること

    def __init__(self, parent=None):
        super().__init__(parent)
        self._url, self._loops, self._position, self._wanted = QUrl(), 1, 0, None
        self._sound = self._frame = self._sink = self._qt = None
        self._no_device, self._told, self._pictures = False, "", 0
        self._failure = ""  # Qt の再生が失敗した理由。ffmpeg でも読めないときに、これを見せる
        # 今の Qt の再生と、開いている動画。手放した物から遅れて届いた知らせは、ここに無いので捨てる
        self._held = held = {"qt": None, "path": "", "pooled": False}

        def left():  # 閉じずに捨てられたとき。Qt の再生を子にすると、ここで画面のスレッドが保存先を待つ
            qt, held["qt"] = held["qt"], None
            if qt is not None and isValid(qt) and QCoreApplication.instance() is not None and _let_go(qt, held["path"], False, 0):
                qt.deleteLater()
        self.destroyed.connect(left)
        self._plain = PlainPlayer(self)
        self._join(self._plain, lambda: True)
        self._plain.pictureChanged.connect(self._plain_picture)
        self._active = self._plain
        self._convert = QTimer(self)  # 絵への変換が遅れた PC で、古いコマを溜めずに、最後の 1 枚だけを出す
        self._convert.setSingleShot(True)
        self._convert.timeout.connect(self._draw)
        self._loading = QTimer(self)
        self._loading.setSingleShot(True)
        self._loading.timeout.connect(self._load_late)
        self._grace = QTimer(self)
        self._grace.setSingleShot(True)
        self._grace.timeout.connect(self._grace_over)
        self._moving = QTimer(self)
        self._moving.timeout.connect(self._check_moving)
        self._seen = None
        self._trying = ""  # Qt と並べて、ffmpeg でも試している理由。load は読み込みの遅れ、move は再生が進まないこと
        self._result = None  # 並べて試した結果。絵が出れば真、読めなければ偽、まだなら None
        self._standing = None  # 並べて試した ffmpeg の、最後の絵
        self._silenced = False  # 再生が進まないので、音を外して確かめているか
        self._silent = False  # 止めようとしたときに、保存先が応えなかったか
        if QMediaPlayer:
            self._make_qt()

    def _make_qt(self):
        qt = self._qt = self._active = self._held["qt"] = QMediaPlayer()
        self._sink, self._sound = QVideoSink(qt), None
        self._join(qt, lambda: self._held["qt"] is qt)
        qt.setVideoSink(self._sink)
        self._sink.videoFrameChanged.connect(lambda frame: self._framed(frame) if self._held["qt"] is qt else None)

    def _join(self, engine, current):
        def passing(signal):
            return lambda *values: signal.emit(*values) if current() and self._active is engine else None
        engine.positionChanged.connect(passing(self.positionChanged))
        engine.durationChanged.connect(passing(self.durationChanged))
        engine.seekableChanged.connect(passing(self.seekableChanged))
        engine.playbackStateChanged.connect(passing(self.playbackStateChanged))
        engine.mediaStatusChanged.connect(lambda status: self._status(engine, status) if current() else None)
        engine.errorOccurred.connect(lambda code, reason: self._error(engine, code, reason) if current() else None)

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

    def _drop_qt(self, wait):
        """Qt の再生に、動画のファイルを手放させる。手放せなければ裏に預け、次は新しく作る。"""
        qt, path = self._qt, self._held["path"]
        if qt is None:
            return
        self._held["path"] = ""
        if not path:
            return
        late = self._url.toLocalFile() == path and (self._silent or self._trying or self._result is not None)
        self._held["qt"] = None  # 手放す途中の知らせを、使う側へ流さない
        if _let_go(qt, path, self._held["pooled"], 0 if late else wait):  # 遅いと分かっている動画は、待っても終わらない
            self._held["qt"] = qt
        else:
            self._qt = self._sink = self._sound = None

    def setSource(self, url):
        for timer in (self._loading, self._grace, self._moving, self._convert):
            timer.stop()
        was, had, state = self._active, self.duration(), self.playbackState()
        self._drop_qt(RELEASE_WAIT)
        self._stop_trying(RELEASE_WAIT if url.isEmpty() else 0)
        self._silenced = self._silent = False
        self._url, self._frame, self._pictures = url, None, 0
        self._wanted, self._position, self._told, self._failure = None, 0, "", ""
        if self._qt is None and QMediaPlayer and stranded().loading() < STRANDED_LIMIT:
            self._make_qt()
        elif self._qt is not None and self._qt.isAvailable():
            self._active = self._qt
        by_qt = self._qt is not None and self._active is self._qt and self._qt.isAvailable()
        if not by_qt:
            self._active = self._plain
        if by_qt or was is not self._plain:  # 前の動画を手放す途中の知らせは流していないので、ここで伝える
            if state != PlaybackState.StoppedState:
                self.playbackStateChanged.emit(PlaybackState.StoppedState)
            if had:
                self.durationChanged.emit(0)
                self.seekableChanged.emit(False)
        if by_qt:
            if was is self._plain and self._plain.mediaStatus() != MediaStatus.NoMedia:
                self._plain.setSource(QUrl())
            self._qt.setLoops(self._loops)
            if not url.isEmpty():
                self._set_sound()
                self._loading.start(LOAD_WAIT if _beaten < BEATEN_LIMIT else 0)
                self._held["path"] = url.toLocalFile()
                pool = QThreadPool.globalInstance()
                busy = pool.activeThreadCount()
                self._qt.setSource(url)
                self._held["pooled"] = pool.activeThreadCount() > busy
            elif had:
                self.mediaStatusChanged.emit(MediaStatus.NoMedia)
            return
        self._plain.setLoops(self._loops)
        self._plain.setSource(url)
        if not url.isEmpty():
            self._loading.start(LOAD_WAIT)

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
        if self._active is self._qt and self._held["path"] and self._qt.mediaStatus() not in (*_CLOSED, MediaStatus.LoadingMedia) \
                and not _probe(self._held["path"]).wait(RELEASE_WAIT / 1000):
            self._silent = True
            self._qt.pause()
            return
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
            self._sound = QAudioOutput(self._qt)
            self._qt.setAudioOutput(self._sound)

    def _tell(self, reason):
        """音が出ない理由を伝える。途中で理由が変わったら、新しいほうを伝え直す。"""
        if self._told != reason:
            self._told = reason
            self.soundLost.emit(reason)

    def _status(self, engine, status):
        global _beaten
        ready = status in (MediaStatus.LoadedMedia, MediaStatus.BufferedMedia)
        if engine is not self._active:
            if self._trying and status == MediaStatus.LoadedMedia:
                self._result = True
                self._tried()
            return
        if ready:
            self._loading.stop()
            if engine is self._qt:
                _beaten = 0
                if self._no_device and engine.hasAudio():
                    self._tell(NO_DEVICE)
                if self._trying == "load":  # 間に合った
                    self._stop_trying()
            elif engine.hasAudio():
                self._tell(PLAIN_NOTE)
        self.mediaStatusChanged.emit(status)

    def _error(self, engine, code, reason):
        if engine is not self._active:
            if self._trying:
                self._result = False
                self._tried()
            return
        if engine is self._qt and self._result is not False:
            self._fall_back(reason)
            return
        self._give_up(code, self._failure or reason)

    def _give_up(self, code, reason):
        for timer in (self._loading, self._grace, self._moving):
            timer.stop()
        self.errorOccurred.emit(code, reason)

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

    def _plain_picture(self, image):
        if self._active is self._plain:
            self.pictureChanged.emit(image)
        else:
            self._standing = image

    def _qt_loading(self):
        return self._qt.mediaStatus() in (MediaStatus.LoadingMedia, MediaStatus.NoMedia)

    def _place(self):
        """今の位置。まだ読み込めていなければ、頼まれた位置。"""
        return self._position if self._qt.duration() <= 0 else self._qt.position()

    # Qt と並べて、ffmpeg でも試す
    def _try_plain(self, why):
        self._trying, self._result, self._standing = why, None, None
        self._plain.setSource(self._url)
        self._plain.setPosition(self._place())

    def _stop_trying(self, wait=0):
        if self._trying and self._active is not self._plain:
            self._trying, self._standing = "", None
            self._plain.setSource(QUrl(), wait)
        self._result = None
        self._grace.stop()

    def _load_late(self):
        if self._loading.interval() and self._active.mediaStatus() == MediaStatus.LoadingMedia:
            self.loadingSlowly.emit(SLOW_NOTE)
        if self._active is self._qt and self._qt_loading():
            self._try_plain("load")

    def _tried(self):
        """ffmpeg で試した結果が出た。"""
        if self._qt_loading():
            if self._result:
                self._grace.start(GRACE)
            elif not self._plain.refused:  # 保存先は応えたのに、どちらでも読めない
                self._grace.start(LOAD_WAIT)
        else:
            self._judge()

    def _grace_over(self):
        global _beaten
        if self._active is not self._qt or not self._qt_loading():
            return
        if self._result:
            _beaten += 1
            self._fall_back("動画の読み込みが終わりません。")
        else:
            self._stop_trying()
            self._give_up(ResourceError, "動画の読み込みが終わりません。")

    def _watch(self):
        if self._active is self._qt and not self._url.isEmpty():
            self._seen, self._silenced = None, False
            self._moving.start(STALL_WAIT)

    def _seen_now(self):
        return self._qt.position(), self._pictures

    def _check_moving(self):
        """再生中なのに位置も絵も進まないか、絵が出てこなければ、ffmpeg で試す。"""
        if self._active is not self._qt:
            self._moving.stop()
            return
        if self._qt_loading():
            return  # 読み込みの遅れは _load_late が見る
        state, seen = self._qt.playbackState(), self._seen_now()
        before, self._seen = self._seen, seen
        no_picture = not self._pictures and self._qt.hasVideo()
        playing = state == PlaybackState.PlayingState
        if state == PlaybackState.StoppedState:
            self._moving.stop()
            self._stop_trying()
            return
        if playing and seen == before or before and no_picture:
            if self._result is not None:
                self._judge()
            elif not self._trying:
                self._try_plain("move")
            return
        if before is None or no_picture:
            return
        if self._silenced:  # 音を外したら進んだ
            self._silenced = False
            self._tell(SOUND_STOPS)
        self._stop_trying()
        if not playing:
            self._moving.stop()

    def _judge(self):
        """読み込めたのに進まない Qt の再生を、どうするか決める。ffmpeg で試した結果が出ているので、保存先は応えている。"""
        if self._active is not self._qt or self._qt.playbackState() == PlaybackState.StoppedState:
            self._stop_trying()
            return
        still = self._seen_now() == self._seen
        if self._pictures and not still:  # 調べている間に、進み始めた
            self._stop_trying()
        elif still and self._sound is not None and self._qt.playbackState() == PlaybackState.PlayingState:
            self._silenced = True
            self._sound = None
            self._qt.setAudioOutput(None)
            self._moving.start(STALL_WAIT)
        elif self._result:
            self._fall_back("再生が進みません。")
        elif not self._plain.refused:
            self._stop_trying()
            self._qt.stop()
            self._give_up(ResourceError, NO_PICTURE)

    def _fall_back(self, reason):
        log("Qt の再生が使えないため、ffmpeg で再生します", f"{self._url.toLocalFile()}: {reason}")
        self._failure = reason
        self._moving.stop()
        self._grace.stop()
        position, tried, picture = self._place(), self._trying, self._standing
        self._drop_qt(0)
        self._active, self._trying, self._standing = self._plain, "", None
        self._plain.setLoops(self._loops)
        if not tried:
            self._plain.setSource(self._url)
        if not self._result:
            self._loading.start(LOAD_WAIT)
            self._plain.setPosition(position)
        else:  # もう絵が出ている。届いていなかった知らせを、まとめて伝える
            self.durationChanged.emit(self._plain.duration())
            self.seekableChanged.emit(self._plain.isSeekable())
            self._status(self._plain, MediaStatus.LoadedMedia)
            if picture is not None:
                self.pictureChanged.emit(picture)
            if abs(self._plain.position() - position) > 100:
                self._plain.setPosition(position)
        if self._wanted is not None and self._active is self._plain:
            (self._plain.play if self._wanted == PlaybackState.PlayingState else self._plain.pause)()
