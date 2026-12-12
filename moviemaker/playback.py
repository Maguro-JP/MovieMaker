"""編集プレビューをローカルの動画として再生する。"""
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout


def _time(value):
    seconds = max(0, value) // 1000
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes:02d}:{seconds:02d}"


class Playback(QDialog):
    def __init__(self, source, parent, *, temporary=True):
        super().__init__(parent)
        self.temporary = temporary
        self.setWindowTitle("動画プレビュー  |  MovieMaker")
        self.setMinimumSize(460, 340)
        self.resize(800, 540)
        root = QVBoxLayout(self)
        self.video = QVideoWidget()
        self.video.setStyleSheet("background: #0e1118")
        root.addWidget(self.video, 1)
        self.notice = QLabel("動画を読み込んでいます…")
        self.notice.setWordWrap(True)
        root.addWidget(self.notice)
        controls = QHBoxLayout()
        self.play_button = QPushButton("再生")
        self.play_button.setEnabled(False)
        self.seek = QSlider(Qt.Orientation.Horizontal)
        self.seek.setRange(0, 0)
        self.seek.setEnabled(False)
        self.seek.setAccessibleName("動画の再生位置")
        self.clock = QLabel("00:00 / 00:00")
        self.dismiss = QPushButton("閉じる")
        for widget, stretch in ((self.play_button, 0), (self.seek, 1),
                                (self.clock, 0), (self.dismiss, 0)):
            controls.addWidget(widget, stretch)
        root.addLayout(controls)
        self.player = QMediaPlayer(self)
        self.player.setVideoOutput(self.video)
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
        self.player.setSource(QUrl.fromLocalFile(str(Path(source).absolute())))

    def _slider_action(self, _action):
        if not self.seek.isSliderDown():
            self.player.setPosition(self.seek.sliderPosition())

    def toggle(self):
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            if self.player.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia:
                self.player.setPosition(0)
            self.player.play()

    def _duration(self, duration):
        self.seek.setRange(0, duration)
        self._seekable(self.player.isSeekable())
        self._position(self.player.position())

    def _seekable(self, allowed):
        self.seek.setEnabled(allowed and self.player.duration() > 0)

    def _position(self, position):
        if not self.seek.isSliderDown():
            self.seek.setValue(position)
        self.clock.setText(f"{_time(position)} / {_time(self.player.duration())}")

    def _play_state(self, state):
        self.play_button.setText("一時停止" if state == QMediaPlayer.PlaybackState.PlayingState else "再生")

    def _status(self, state):
        if state in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia,
                     QMediaPlayer.MediaStatus.EndOfMedia):
            self.play_button.setEnabled(True)
            self.notice.setText("現在の編集内容 · プレビュー用（ファイルには保存されません）"
                                if self.temporary else "作成履歴に保存した動画")

    def _error(self, _code, reason):
        self.notice.setText("プレビューを再生できません: " + reason)
        self.play_button.setEnabled(False)
        self.seek.setEnabled(False)

    def done(self, result):
        # Windows で動画を開いたハンドルを一時フォルダー削除の前に解放する。
        self.player.stop()
        self.player.setSource(QUrl())
        super().done(result)
