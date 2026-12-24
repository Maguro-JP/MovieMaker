"""編集プレビューをローカルの動画として再生する。"""
from html import escape
from pathlib import Path
import re

from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import Qt, QUrl
from PySide6.QtWidgets import (QAbstractButton, QAbstractSpinBox, QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit,
                               QPlainTextEdit, QPushButton, QSlider, QStyle, QStyleOptionSlider, QTextEdit, QVBoxLayout)

from .movie_player import MediaStatus, MoviePlayer, PlaybackState, Screen
from .save_location import existing_folder
from .window_fit import keep_inside


def _time(value):
    seconds = max(0, value) // 1000
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


def takes_space(widget):
    """スペースキーに自分の役目がある部品か。文字を打つ、押す、選択肢を開く。"""
    return isinstance(widget, (QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit, QPlainTextEdit, QTextEdit))


class SeekBar(QSlider):
    """再生位置のつまみ。値はミリ秒。線の上を押すと、押した所へ移る。

    標準のままだと、線を押しても 10 ミリ秒、矢印キーでも 1 ミリ秒しか動かず、押しても効かないように見える。"""

    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.setSingleStep(100)
        self.setPageStep(1000)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            option = QStyleOptionSlider()
            self.initStyleOption(option)
            line, knob = (self.style().subControlRect(QStyle.ComplexControl.CC_Slider, option, part, self)
                          for part in (QStyle.SubControl.SC_SliderGroove, QStyle.SubControl.SC_SliderHandle))
            place = event.position().toPoint()
            if not knob.contains(place):
                self.setSliderPosition(QStyle.sliderValueFromPosition(
                    self.minimum(), self.maximum(), place.x() - line.x() - knob.width() // 2,
                    line.width() - knob.width(), option.upsideDown))
                self.actionTriggered.emit(QSlider.SliderAction.SliderMove.value)
        super().mousePressEvent(event)  # つまみが指の下に来ているので、そのまま引ける


class Playback(QDialog):
    NEXT = 4  # following のボタンで閉じたときの結果

    def __init__(self, source, parent, *, temporary=True, reference=None, in_history=False, following=""):
        """in_history は、作成履歴にある動画かどうか。短編の場面や書き出した動画では、履歴にあると言わない。

        following は、見終わった人が次に進むボタンの名前。押すと窓を閉じ、結果を NEXT にする（省くと、出さない）。"""
        super().__init__(parent)
        self.temporary = temporary
        self.source = Path(source).absolute()
        self.in_history = in_history
        self._told = ""  # 保存した動画の説明の、ファイル名の前の文。出すまでは空
        self.setWindowTitle("動画プレビュー  |  MovieMaker")
        self.setMinimumSize(560 if following else 460, 340)  # ボタンが 1 つ増えても、再生位置のつまみをつぶさない
        self.resize(800, 540)
        keep_inside(self)
        root = QVBoxLayout(self)
        self.player = MoviePlayer(self)
        self.video = Screen(self.player)
        if reference is not None:
            self.setWindowTitle("左  資料絵    ｜    右  生成候補")
            self.resize(1040,620)
            pair = QHBoxLayout()
            still = Screen()  # 動画の欄と同じ大きさに合わせて縮むので、低い画面でも、下のボタンを押し出さない
            still.show_image(reference.toImage())
            pair.addWidget(still,1)
            pair.addWidget(self.video,1)
            root.addLayout(pair,1)
        else:
            root.addWidget(self.video, 1)
        self.notice = QLabel("動画を読み込んでいます…")
        self.notice.setWordWrap(True)
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.linkActivated.connect(self._open_folder)
        root.addWidget(self.notice)
        self.sound_note = QLabel()  # 音を出せない PC だけに出す。上の文は、再生の様子で替わるので、別の行にする
        self.sound_note.setWordWrap(True)
        self.sound_note.setTextFormat(Qt.TextFormat.PlainText)
        self.sound_note.hide()
        root.addWidget(self.sound_note)
        controls = QHBoxLayout()
        self.play_button = QPushButton("再生")
        self.play_button.setEnabled(False)
        self.seek = SeekBar()
        self.seek.setRange(0, 0)
        self.seek.setEnabled(False)
        self.seek.setAccessibleName("動画の再生位置")
        self.clock = QLabel("00:00 / 00:00")
        self.dismiss = QPushButton("閉じる")
        for widget, stretch in ((self.play_button, 0), (self.seek, 1),
                                (self.clock, 0), (self.dismiss, 0)):
            controls.addWidget(widget, stretch)
        self.following = None
        if following:
            self.following = QPushButton(following)
            self.following.setAutoDefault(False)  # 続けて Enter を押した人を、次の画面へ進めない
            self.following.clicked.connect(lambda: self.done(self.NEXT))
            controls.addWidget(self.following)
        root.addLayout(controls)
        if reference is not None:
            self.player.setLoops(-1)
        self.play_button.clicked.connect(self.toggle)
        self.seek.sliderMoved.connect(self.player.setPosition)
        self.seek.actionTriggered.connect(self._slider_action)
        self.dismiss.clicked.connect(self.accept)
        self.player.durationChanged.connect(self._duration)
        self.player.seekableChanged.connect(self._seekable)
        self.player.positionChanged.connect(self._position)
        self.player.playbackStateChanged.connect(self._play_state)
        self.player.mediaStatusChanged.connect(self._status)
        self.player.errorOccurred.connect(self._error)
        self.player.soundLost.connect(self._sound_lost)
        self.player.loadingSlowly.connect(self.notice.setText)
        self.player.setSource(QUrl.fromLocalFile(str(self.source)))

    def show_review_points(self, warning):
        row = QHBoxLayout()
        row.addWidget(QLabel("元絵との差を確認"))
        for label, seconds in re.findall(r"(耳|顔|手|帯|袖|足元) ([0-9]{1,3}\.[0-9]{2})秒", warning)[:6]:
            button = QPushButton(f"{label} {seconds}秒")
            button.setEnabled(self.player.isSeekable())
            self.player.seekableChanged.connect(button.setEnabled)
            button.clicked.connect(lambda _, ms=round(float(seconds)*1000): self.pause_at(ms))
            row.addWidget(button)
        self.layout().addLayout(row)

    def pause_at(self, ms):
        self.player.pause()
        self.player.setPosition(ms)

    def review(self,can_add=True):
        """Return 0 to keep only the file, 1 to add it or 2 to revise."""
        buttons = QHBoxLayout()
        adjust = QPushButton("設定を調整して別の候補を作る")
        adjust.clicked.connect(lambda:self.done(2))
        self.use_take = QPushButton("絵コンテの末尾に追加" if can_add else "場面数の上限です")
        self.use_take.setEnabled(False)
        self.use_take.setAutoDefault(False)
        self.use_take.clicked.connect(self.accept)
        self.dismiss.clicked.disconnect()
        self.dismiss.setText("追加せず閉じる")
        self.dismiss.clicked.connect(self.reject)
        if can_add:
            self.player.pictureChanged.connect(lambda _picture:self.use_take.setEnabled(True))
        chat = QPushButton("チャットで修正")
        chat.clicked.connect(lambda:self.done(3))
        buttons.addWidget(chat)
        buttons.addWidget(adjust)
        buttons.addStretch()
        buttons.addWidget(self.use_take)
        self.layout().addLayout(buttons)
        self.player.play()
        return self.exec()

    def _slider_action(self, _action):
        if not self.seek.isSliderDown():
            self.player.setPosition(self.seek.sliderPosition())

    def toggle(self):
        if self.player.playbackState() == PlaybackState.PlayingState:
            self.player.pause()
        else:
            if self.player.mediaStatus() == MediaStatus.EndOfMedia:
                self.player.setPosition(0)
            self.player.play()

    def _duration(self, duration):
        self.seek.setRange(0, duration)
        self._seekable(self.player.isSeekable())
        self._position(self.player.position())

    def _seekable(self, allowed):
        ready = allowed and self.player.duration() > 0
        if ready and not self.seek.isEnabled() and not takes_space(self.focusWidget()):
            self.seek.setEnabled(True)
            self.seek.setFocus()  # 開いてすぐ、スペースキーと矢印キーを使えるようにする
        self.seek.setEnabled(ready)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.modifiers() and not takes_space(self.focusWidget()):
            if not event.isAutoRepeat():
                self.play_button.click()
            return
        super().keyPressEvent(event)

    def _position(self, position):
        if not self.seek.isSliderDown():
            self.seek.setValue(position)
        self.clock.setText(f"{_time(position)} / {_time(self.player.duration())}")

    def _play_state(self, state):
        self.play_button.setText("一時停止" if state == PlaybackState.PlayingState else "再生")

    def _status(self, state):
        if state in (MediaStatus.LoadedMedia, MediaStatus.BufferedMedia,
                     MediaStatus.EndOfMedia):
            self.play_button.setEnabled(True)
            if self.temporary:
                self.notice.setText("現在の編集内容 · プレビュー用（ファイルには保存されません）")
            elif not self._told:  # 繰り返しの再生で何度も届く。1 回だけ出す
                # 書き出さなくても、もうファイルになっていることと、その場所が、ここで分かるようにする
                self.notice.setTextFormat(Qt.TextFormat.RichText)
                # リンクがある間だけ、Tab で移って Enter で開けるようにする
                self.notice.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse
                                                    | Qt.TextInteractionFlag.LinksAccessibleByKeyboard)
                self.notice.setToolTip(f"<span>{escape(str(self.source))}</span>")
                self._tell_saved("作成履歴に保存した動画" if self.in_history else "ファイルに保存した動画")

    def _tell_saved(self, told):
        """told に続けて、ファイル名と保存先のリンクを 1 行で出す。長い名前は、動画の欄を狭めないように中を略す。"""
        self._told = told
        link = "保存先を開く"
        metrics, margins = self.notice.fontMetrics(), self.layout().contentsMargins()
        room = self.width() - margins.left() - margins.right() - metrics.horizontalAdvance(f"{told}　　{link}　")
        name = metrics.elidedText(self.source.name, Qt.TextElideMode.ElideMiddle, max(room, metrics.averageCharWidth() * 8))
        text = f'{told}　{escape(name)}　<a href="folder">{link}</a>'
        if text != self.notice.text():
            self.notice.setText(text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._told:
            self._tell_saved(self._told)

    def _open_folder(self, _link):
        folder = existing_folder(self.source.parent)
        if folder is None or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self._tell_saved("保存先のフォルダーを開けませんでした。")  # リンクは残し、もう一度押せるようにする
        else:
            self._tell_saved("作成履歴に保存した動画" if self.in_history else "ファイルに保存した動画")

    def _sound_lost(self, reason):
        self.sound_note.setText(reason)
        self.sound_note.show()

    def _error(self, _code, reason):
        if hasattr(self,"use_take"):
            self.use_take.setEnabled(False)
        if self.following is not None:
            self.following.setEnabled(False)  # 読めない動画では、次の画面でも進めない
        self._told = ""
        self.notice.setTextInteractionFlags(Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self.notice.setTextFormat(Qt.TextFormat.PlainText)
        self.notice.setText("プレビューを再生できません: " + reason)
        self.play_button.setEnabled(False)
        self.seek.setEnabled(False)

    def done(self, result):
        # Windows で動画を開いたハンドルを一時フォルダー削除の前に解放する。
        self.player.stop()
        self.player.setSource(QUrl())
        super().done(result)
