"""作った動画の小さい絵と長さ。別のスレッドで作り、次に開いたときのために覚えておく。"""
import json
import os
import re
import subprocess
from hashlib import sha256
from pathlib import Path

from PySide6.QtCore import QMutex, QMutexLocker, Qt, QThread, QWaitCondition, Signal
from PySide6.QtGui import QImage

from . import debuglog
from .disposal import same_name
from .pipeline import ffmpeg_start

WIDTH, HEIGHT = 208, 117


def cache_folder(logs=None):
    return Path(logs or debuglog.log_dir()) / "thumbnails"


def cache_name(path, info):
    """中身が替わった動画に、前の絵を出さないように、大きさと時刻も名前に入れる。"""
    return sha256(f"{same_name(path)}|{info.st_size}|{info.st_mtime_ns}".encode("utf-8", "replace")).hexdigest()[:24]


def picture_of(path, stopping=lambda: False):
    """動画の初めの方の 1 枚と、長さ（秒）。読めない動画は、空の絵と 0。"""
    with ffmpeg_start(["-nostdin", "-hide_banner", "-i", str(path), "-map", "0:v:0", "-an", "-frames:v", "1",
                       "-vf", f"scale={WIDTH * 2}:{HEIGHT * 2}:force_original_aspect_ratio=decrease",
                       "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "4", "pipe:1"],
                      stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        out = err = None
        for _ in range(100):  # 遅いディスクでも、15 秒ほどで次の動画に進む
            try:
                out, err = proc.communicate(timeout=.15)
                break
            except subprocess.TimeoutExpired:
                if stopping():
                    break
        if err is None:
            proc.kill()
            proc.communicate()
            return QImage(), 0.0
    match = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err.decode(errors="replace"))
    hours, minutes, seconds = map(float, match.groups()) if match else (0, 0, 0)
    return QImage.fromData(out), hours * 3600 + minutes * 60 + seconds


class Thumbnails(QThread):
    """頼まれた動画の絵を作る。見えている物から作るので、あとに頼まれた物を先にする。"""
    ready = Signal(str, QImage, float)

    def __init__(self, parent=None, folder=None):
        super().__init__(parent)
        self.folder = Path(folder) if folder else cache_folder()
        self._waiting, self._mutex, self._wake = [], QMutex(), QWaitCondition()
        self._making, self._stopped = None, False

    def ask(self, path):
        """path を、いちばん先に作る物にする。見えている間は、描くたびに頼んでよい。"""
        if self._stopped:  # 終わったあとに窓が描き直されても、もう動かさない。動いたまま捨てると、アプリが落ちる
            return
        with QMutexLocker(self._mutex):
            if path == self._making:
                return
            if path in self._waiting:
                self._waiting.remove(path)
            self._waiting.append(path)
            del self._waiting[:-120]  # 速く送ったときに、もう見えていない物を作り続けない。見えれば、また頼まれる
            self._wake.wakeOne()
        if not self.isRunning():
            self.start(QThread.Priority.LowPriority)

    def resume(self):
        self._stopped = False

    def stop(self):
        self._stopped = True
        self.requestInterruption()
        with QMutexLocker(self._mutex):
            self._waiting.clear()
            self._wake.wakeAll()
        self.wait()

    def run(self):
        while not self.isInterruptionRequested():
            with QMutexLocker(self._mutex):
                if not self._waiting:
                    self._wake.wait(self._mutex, 500)
                path = self._making = self._waiting.pop() if self._waiting else None
            if path is not None:
                self.ready.emit(path, *self.make(path))
                with QMutexLocker(self._mutex):
                    self._making = None

    def make(self, path):
        try:
            name = cache_name(path, os.stat(path))
        except OSError:
            return QImage(), 0.0
        kept, note = self.folder / f"{name}.jpg", self.folder / f"{name}.json"
        try:
            image, seconds = QImage(str(kept)), float(json.loads(note.read_text(encoding="utf-8"))["seconds"])
            if not image.isNull():
                return image, seconds
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            image, seconds = picture_of(path, self.isInterruptionRequested)
        except (OSError, RuntimeError):
            return QImage(), 0.0
        if not image.isNull():
            image = image.scaled(WIDTH * 2, HEIGHT * 2, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                image.save(str(kept), "JPG", 82)
                note.write_text(json.dumps({"seconds": seconds}), encoding="utf-8")
            except OSError:
                pass  # 覚えられなくても、次に開いたときに作り直す
        return image, seconds
