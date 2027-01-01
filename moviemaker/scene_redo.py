"""つないだ動画の、気に入らない場面だけを作り直す。

長い動画は場面ごとに作ってつなぐので、1 つの場面が崩れたときに、全部を作り直して待たせない。
"""
import re
import subprocess

from PySide6.QtCore import QSize, Qt, QThread, Signal
from PySide6.QtGui import QImage, QPalette, QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget

from . import long_movie
from .chat_commands import edit_reading
from .pipeline import ffmpeg_run
from .scene_split import _TIMES, _WHOLE_MOVIE
from .window_fit import keep_inside

BUTTON = "場面を選んで作り直す…"
_KANJI = {name: at for at, name in enumerate("一二三四五六七八九", 1)}
_NUMBER = "([0-9０-９]{1,3}|[一二三四五六七八九]?十[一二三四五六七八九]?|[一二三四五六七八九])"
_SPACE = r"[\s　]{0,3}"
_SCENE = "(?:場面|シーン|カット)"
_ORDER = rf"第?{_SPACE}{_NUMBER}{_SPACE}(?:(?:番目|つ目|個目)?{_SPACE}の?{_SPACE}{_SCENE}[目め]?|番目|つ目)|{_SCENE}{_SPACE}{_NUMBER}|(?:一番|いちばん)?(最初|最後)の{_SCENE}"
_ANEW = "(?:作り直し|作りなおし|つくり直し|やり直し|やりなおし|再生成|再作成|別案)"
_WHICH = re.compile(rf"^(再生成|作り直して?|別案)?[\s　:：、]{{0,3}}(?:{_ORDER}){_SPACE}(?:だけ[をはの、\s　]?|[をはの、\s　]|$){_SPACE}")
_POLITE = (r"(?:ください(?:ますか|ませんか)?|下さい|(?:ほしい|欲しい)(?:です)?|(?:もらえ|いただけ)(?:る|ますか|ませんか)|くれ(?:る|ますか|ませんか)?"
           r"|を?お願い(?:します|いたします)?|ね(?=$|[\s　、。!！]))?")
_AGAIN = re.compile(rf"^(?:(?:もう(?:一度|1度|一回|1回)、?)?{_ANEW}(?:する|して|て|たい(?:です)?)?{_POLITE}"
                    rf"|もう(?:一度|1度|一回|1回)(?:作って)?{_POLITE}(?=$|[\s　、。!！?？]))")
# 「にして」は、台本（場面1 猫が歩く、場面2 夜にして）にもよく出るので、区切りの無い短い文だけを読む
_CHANGED = re.compile(r"^(?=[^、。\n]{1,24}$|.*(?:[変替]え|変更|差し替え|作り直して))(.+?)(?:の?(?:場面|シーン|カット))?に(?:変えて|替えて|変更して|差し替えて|して(?:作り直して)?|変更|差し替え)" + _POLITE + "[。!！]?$", re.S)
_MATERIAL = re.compile("(?:別の|ほかの|他の)?(?:写真|画像|絵|動画|映像|素材|クリップ)")  # 差し替えるのは、作る仕事ではなく、編集の仕事
_TIME = re.compile(_TIMES)
_ACT = re.compile("[うくぐすつぬぶむる]$|[てで]いる$|[がは]")
_ENDS = " 　、。!！?？"
_UNREAD = re.compile(rf"{_NUMBER}{_SPACE}(?:番目の?)?{_SCENE}|{_SCENE}{_SPACE}{_NUMBER}|(?:最初|最後)の{_SCENE}")
_WANTS = re.compile(rf"{_ANEW}|もう(?:一度|一回|1度|1回)")


def _number(text):
    if text[-1].isdecimal():
        return int(text)
    tens, ten, ones = text.rpartition("十")
    return (_KANJI.get(tens, 1) * 10 if ten else 0) + _KANJI.get(ones, 0)


def asked(text, count):
    """「2場面目を作り直して」から（何番目, 新しい内容）を読む。場面の作り直しでなければ None。内容を変えないときは空。"""
    text = text.strip()
    if not (which := _WHICH.match(text)):
        return None
    start, *numbers, end = which.groups()
    at = (1 if end == "最初" else count) if end else _number(next(filter(None, numbers)))
    rest = text[which.end():].strip(_ENDS)
    if again := _AGAIN.match(rest):
        return at, rest[again.end():].strip(_ENDS + ":：")
    changed = _CHANGED.match(rest)
    if changed and not start and (_MATERIAL.fullmatch(changed[1]) or edit_reading(text)):
        return None  # 白黒、速さ、字幕、音量は、作り直さずに「動画編集」で直せる
    if changed:
        new = changed[1].strip(_ENDS)
        # 「夜に」「背景を海に」は、場面の見た目を変える頼み。映る物（海を走る）を書いたときは、その内容に替える
        return at, new + "にして" if _TIME.fullmatch(new) or "を" in new and not _ACT.search(new) else new
    return (at, rest) if start else None


def told(before, text):
    """場面の内容 before に、頼まれた text を合わせる。「夜にして」のような変え方だけなら、映る物を残して足す。"""
    said = [part for part in re.split(r"[。\n]", text) if part.strip()]
    return f"{before.rstrip('。')}。{text}" if said and all(_WHOLE_MOVIE.search(part) for part in said) else text


def unread(text):
    """場面を作り直す頼みに見えるが、asked では読めない文か。そのまま新しい動画を作り始めると、長く待たせる。"""
    several = "。" in text.strip(_ENDS) or "\n" in text.strip()  # 「シーン1 猫が歩く。シーン2 もう一度走る」は、新しい動画の台本
    return bool(len(text) <= 60 and _UNREAD.search(text) and _WANTS.search(text)) and not several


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


def note(request):
    """窓の上に出す、使い方の文。前の場面から続けて作った動画は、選んだ場面だけを替えられない。"""
    return ("作り直す場面の「この場面を作り直す」を押します。文を書き直してから押すと、その内容で作ります。"
            + ("\n前の場面の終わりから続けて作った動画なので、選んだ場面から後ろを作り直します。" if long_movie.goes_on(request)
               else "\nほかの場面は、そのまま使います。") + "前の動画は残ります。")


class SceneRedo(QDialog):
    """場面を絵と文で並べ、押した場面だけを作り直す窓。chosen は（何番目, 書き直した文）。文を変えないときは空。"""

    def __init__(self, request, path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("場面を選んで作り直す")
        self.chosen = None
        self.parts = long_movie.parts_of(request)
        rows = QVBoxLayout(self)
        told = QLabel(note(request))
        told.setWordWrap(True)
        rows.addWidget(told)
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
