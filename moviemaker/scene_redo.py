"""つないだ動画の、気に入らない場面だけを作り直す。

長い動画は場面ごとに作ってつなぐので、1 つの場面が崩れたときに、全部を作り直して待たせない。
"""
import re
import subprocess

from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QImage, QPalette, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget

from . import long_movie
from .pipeline import ffmpeg_run
from .window_fit import keep_inside

BUTTON = "場面を選んで作り直す…"
_KANJI = {name: at for at, name in enumerate("一二三四五六七八九十", 1)}
_NUMBER = r"([0-9０-９]{1,3}|[一二三四五六七八九十])"
_SCENE = "(?:場面|シーン|カット)"
_WHICH = re.compile(rf"^(?:再生成|作り直し)?[\s　:：]{{0,3}}(?:{_NUMBER}(?:番目|つ目|個目)?の?{_SCENE}目?|{_SCENE}{_NUMBER}|(最初|最後)の{_SCENE})(?:だけ[をはの、\s　]?|[をはの、\s　]|$)")
_AGAIN = re.compile(r"^(?:もう(?:一度|1度|一回|1回))?(?:作り直し|作りなおし|つくり直し|やり直し|やりなおし|再生成)(?:する|して|て|たい)?(?:ください|下さい|ほしい|欲しい|くれ|ね)?")
_CHANGED = re.compile(r"^(.+?)(?:の?(?:場面|シーン|カット))?に(?:変えて|替えて|変更して|差し替えて|して作り直して|変更|差し替え)(?:ください|下さい|ほしい|欲しい|くれ|ね)?[。!！]?$", re.S)


def asked(text, count):
    """「2場面目を作り直して」から（何番目, 新しい内容）を読む。場面の作り直しでなければ None。内容を変えないときは空。"""
    text = text.strip()
    if not (which := _WHICH.match(text)):
        return None
    number = which[1] or which[2]
    at = (1 if which[3] == "最初" else count) if which[3] else _KANJI.get(number) or int(number)
    rest = text[which.end():].strip(" 　、。")
    if text.startswith(("再生成", "作り直し")):
        return at, rest
    if again := _AGAIN.match(rest):
        return at, rest[again.end():].strip(" 　、。:：")
    if changed := _CHANGED.match(rest):
        return at, changed[1].strip(" 　、。")
    return None


class _Pictures(QThread):
    """それぞれの場面の、真ん中の 1 枚。"""
    ready = Signal(int, QImage)

    def __init__(self, path, parts, parent):
        super().__init__(parent)
        self.path, self.parts, self.stopped = path, parts, False

    def run(self):
        start = 0
        for at, (_text, seconds) in enumerate(self.parts):
            if self.stopped:
                return
            try:
                done = ffmpeg_run(["-nostdin", "-v", "error", "-ss", str(start + seconds / 2), "-i", str(self.path), "-frames:v", "1",
                                   "-vf", "scale=256:144:force_original_aspect_ratio=decrease", "-f", "image2pipe", "-c:v", "png", "pipe:1"],
                                  capture_output=True, timeout=15)
                self.ready.emit(at, QImage.fromData(done.stdout, "PNG"))
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                pass  # 絵が出なくても、文で選べる
            start += seconds


class SceneRedo(QDialog):
    """場面を絵と文で並べ、押した場面だけを作り直す窓。chosen は（何番目, 書き直した文）。文を変えないときは空。"""

    def __init__(self, request, path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("場面を選んで作り直す")
        self.chosen = None
        self.parts = long_movie.parts_of(request)
        rows = QVBoxLayout(self)
        note = QLabel("作り直す場面の「この場面を作り直す」を押します。文を書き直してから押すと、その内容で作ります。"
                      + ("\n資料絵から続けて作った動画なので、選んだ場面から後ろを作り直します。" if long_movie.goes_on(request) else "\nほかの場面は、そのまま使います。")
                      + "前の動画は残ります。")
        note.setWordWrap(True)
        rows.addWidget(note)
        body = QWidget()
        listed = QVBoxLayout(body)
        listed.setSpacing(12)
        self.pictures, self.texts, self.buttons = [], [], []
        start = 0
        for at, (text, seconds) in enumerate(self.parts, 1):
            row = QHBoxLayout()
            picture = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
            picture.setFixedSize(QSize(128, 72))
            words = QVBoxLayout()
            words.addStretch(1)
            words.addWidget(QLabel(f"場面 {at}（{start}〜{start + seconds} 秒）"))
            edit = QLineEdit(text)
            edit.setCursorPosition(0)
            edit.setAccessibleName(f"場面 {at} の内容")
            words.addWidget(edit)
            words.addStretch(1)
            button = QPushButton("この場面を作り直す")
            button.setAutoDefault(False)
            button.setAccessibleName(f"場面 {at} を作り直す")
            button.clicked.connect(lambda _checked=False, at=at: self._choose(at))
            edit.returnPressed.connect(button.click)
            row.addWidget(picture)
            row.addLayout(words, 1)
            row.addWidget(button)
            listed.addLayout(row)
            self.pictures.append(picture)
            self.texts.append(edit)
            self.buttons.append(button)
            start += seconds
        listed.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QScrollArea.Shape.NoFrame)
        area.setWidget(body)
        rows.addWidget(area, 1)
        close = QPushButton("閉じる")
        close.setAutoDefault(False)
        close.clicked.connect(self.reject)
        rows.addWidget(close, 0, Qt.AlignmentFlag.AlignRight)
        line = self.palette().color(QPalette.ColorRole.Mid)
        body.setStyleSheet(f"QLineEdit {{ border:1px solid {line.name()}; border-radius:7px; padding:6px 8px; }}")
        self.resize(760, min(620, 150 + 86 * len(self.parts)))
        keep_inside(self)
        self._loader = _Pictures(path, self.parts, self)
        self._loader.ready.connect(self._show)
        self._loader.start()

    def _show(self, at, image):
        if not image.isNull():
            self.pictures[at].setPixmap(QPixmap.fromImage(image).scaled(
                self.pictures[at].size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def _choose(self, at):
        text = self.texts[at - 1].text().strip()
        self.chosen = at, "" if text == self.parts[at - 1][0] else text
        self.accept()

    def done(self, result):
        self._loader.stopped = True
        self._loader.wait()  # 動いたまま捨てると、アプリが落ちる
        super().done(result)
