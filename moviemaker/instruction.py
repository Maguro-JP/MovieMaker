"""ネイティブ編集画面の指示欄と、既存の簡易動画生成エンジンの接続。"""
from dataclasses import dataclass
from pathlib import Path
import threading

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit,
    QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)
from .atomic_output import atomic_output, publish_new_file
from .media_check import require_decodable_video
from .pipeline import make_animation
from .presets import (
    DEFAULT_PRESET, preset_names, resolve_preset, resolve_subject_profile,
    subject_profile_names,
)
from .save_location import selected_mp4


@dataclass(frozen=True)
class Request:
    prompt: str
    source: str | None
    seconds: int
    fps: int
    destination: str
    width: int = 320
    height: int = 180
    quality: str = DEFAULT_PRESET
    subject: str | None = None


# 品質・題材の選択肢の表示名。プリセットの名前そのものは presets.py が
# 正で、ここは画面に出す言葉だけを持つ。
QUALITY_LABELS = {"fast": "速い", "standard": "標準", "high": "高画質"}
SUBJECT_LABELS = {"person": "人物"}

# 画角の選択肢と、題材未指定のときの生成サイズの長辺（従来の 320x180 の
# 長辺）。題材を選ぶと、その題材プロファイルの gen_long_side が長辺に
# なる。幅・高さを手で変えたら「カスタム」になり、そちらが優先する
# （presets.py の「個別指定があればそちらが優先する」と同じ扱い）。
ASPECTS = ((16, 9), (4, 3), (9, 16), (1, 1))
BASE_LONG_SIDE = 320


def size_for_aspect(ratio, long_side):
    """画角と長辺から、偶数の (幅, 高さ) を返す（yuv420p の都合）。"""
    rw, rh = ratio
    if rw >= rh:
        width, height = long_side, round(long_side * rh / rw)
    else:
        width, height = round(long_side * rw / rh), long_side
    return width - width % 2, height - height % 2


class Stopped(Exception):
    pass


class InstructionJob(QThread):
    stage = Signal(str, str)
    outcome = Signal(str, str, bool)
    poster = Signal(QImage)

    def __init__(self, request, parent):
        super().__init__(parent)
        self.request = request
        self.cancelled = threading.Event()
        self._publish_lock = threading.Lock()
        self._publishing = False

    def stop(self):
        with self._publish_lock:
            if self._publishing:
                return False
            self.cancelled.set()
        return True

    def _rename(self, source, destination):
        publish_new_file(source, destination)

    def _commit(self, source, destination):
        # 停止と保存確定のどちらを先に受け付けたか、短いロックで一度だけ決める。
        # 実際のディスク書き込み中にUIの停止操作を待たせない。
        with self._publish_lock:
            self._check()
            self._publishing = True
        self.stage.emit("保存確定", "ここからは中止できません。")
        self._rename(source, destination)

    def _check(self):
        if self.cancelled.is_set():
            raise Stopped()

    def _stage(self, stage):
        self._check()
        # 書き出しは、指定先に確定してから通知する。一時ファイル名を表示しない。
        if stage.name != "書き出し":
            self.stage.emit(stage.name, stage.detail)

    def run(self):
        req = self.request
        try:
            frames = []
            def build(tmp):
                self._check()
                self.stage.emit("準備", "元絵と指示を確認しています。")
                preset = resolve_preset(req.quality)
                result = make_animation(req.prompt, tmp, source_path=req.source,
                                        seconds=req.seconds, fps=req.fps,
                                        width=req.width, height=req.height,
                                        crf=preset["crf"],
                                        on_stage=self._stage,
                                        preserve_source_size=True)
                self._check()
                self.stage.emit("確認", "書き出した動画をデコードしています。")
                require_decodable_video(tmp)
                frames.append(result.thumbnail)
                return result
            atomic_output(req.destination, build, suffix=".mp4", publish=self._commit)
        except Stopped:
            self.outcome.emit("", "", True)
        except Exception as exc:
            self.outcome.emit("", str(exc) or type(exc).__name__, False)
        else:
            if frames:
                poster = frames[0]
                image = QImage(bytes(poster.data), poster.width, poster.height,
                               poster.width * 3, QImage.Format.Format_RGB888).copy()
                self.poster.emit(image)
            self.stage.emit("書き出し", Path(req.destination).name)
            self.outcome.emit(req.destination, "", False)


class Instructions(QWidget):
    requested = Signal(object)
    stop_requested = Signal()
    save_error = Signal(str)

    def __init__(self, output_suggestion=None):
        super().__init__()
        self.output_suggestion = output_suggestion or (lambda: "MovieMaker.mp4")
        self.reference = None
        self._applying_size = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        contents = QWidget()
        body = QVBoxLayout(contents)
        body.setContentsMargins(8, 9, 8, 6)
        body.setSpacing(7)
        title = QLabel("動画の指示", objectName="heading")
        body.addWidget(title)
        self.mode = QLabel("モデル不要 · 簡易アニメ", objectName="eyebrow")
        self.mode.setWordWrap(True)
        body.addWidget(self.mode)
        self.prompt = QPlainTextEdit(objectName="instruction")
        self.prompt.setPlaceholderText("例：夕焼けの空で赤いボールが右へ進む")
        self.prompt.setAccessibleName("動画の指示")
        self.prompt.setMinimumHeight(70)
        self.prompt.setMaximumHeight(92)
        body.addWidget(self.prompt)
        self.explanation = QLabel("色や動きなどを簡易な図形で表現します。動画AI生成ではありません。", objectName="muted")
        self.explanation.setWordWrap(True)
        body.addWidget(self.explanation)
        self.pick_reference = QPushButton("元絵を選ぶ…")
        self.pick_reference.clicked.connect(self.choose_source)
        self.clear_reference = QPushButton("外す")
        self.clear_reference.setEnabled(False)
        self.clear_reference.clicked.connect(self.drop_source)
        ref_layout = QHBoxLayout()
        ref_layout.addWidget(self.pick_reference, 1)
        ref_layout.addWidget(self.clear_reference)
        body.addLayout(ref_layout)
        timing = QGridLayout()
        self.seconds = QSpinBox()
        self.seconds.setAccessibleName("動画の長さ")
        self.seconds.setRange(1, 10)
        self.seconds.setValue(3)
        self.seconds.setSuffix(" 秒")
        self.fps = QSpinBox()
        self.fps.setAccessibleName("動画のフレームレート")
        self.fps.setRange(8, 30)
        self.fps.setValue(12)
        self.fps.setSuffix(" fps")
        timing.addWidget(QLabel("長さ"), 0, 0)
        timing.addWidget(self.seconds, 0, 1)
        timing.addWidget(QLabel("fps"), 1, 0)
        timing.addWidget(self.fps, 1, 1)
        body.addLayout(timing)
        choices = QGridLayout()
        self.quality = QComboBox()
        self.quality.setAccessibleName("品質プリセット")
        for name in preset_names():
            self.quality.addItem(QUALITY_LABELS.get(name, name), name)
        self.quality.setCurrentIndex(self.quality.findData(DEFAULT_PRESET))
        self.subject = QComboBox()
        self.subject.setAccessibleName("題材プリセット")
        self.subject.addItem("指定なし", None)
        for name in subject_profile_names():
            self.subject.addItem(SUBJECT_LABELS.get(name, name), name)
        self.subject.currentIndexChanged.connect(self._on_subject_changed)
        self.aspect = QComboBox()
        self.aspect.setAccessibleName("画角")
        for ratio in ASPECTS:
            label = f"{ratio[0]}:{ratio[1]}"
            self.aspect.addItem(label, label)
        self.aspect.addItem("カスタム", None)
        self.aspect.currentIndexChanged.connect(self._on_aspect_changed)
        self.width = QSpinBox()
        self.width.setAccessibleName("動画の幅")
        self.width.setRange(16, 4096)
        self.width.setSingleStep(2)
        self.width.setValue(320)
        self.width.setSuffix(" px")
        self.height = QSpinBox()
        self.height.setAccessibleName("動画の高さ")
        self.height.setRange(16, 4096)
        self.height.setSingleStep(2)
        self.height.setValue(180)
        self.height.setSuffix(" px")
        self.width.valueChanged.connect(self._on_size_edited)
        self.height.valueChanged.connect(self._on_size_edited)
        choices.addWidget(QLabel("品質"), 0, 0)
        choices.addWidget(self.quality, 0, 1)
        choices.addWidget(QLabel("題材"), 1, 0)
        choices.addWidget(self.subject, 1, 1)
        choices.addWidget(QLabel("画角"), 2, 0)
        choices.addWidget(self.aspect, 2, 1)
        choices.addWidget(QLabel("幅"), 3, 0)
        choices.addWidget(self.width, 3, 1)
        choices.addWidget(QLabel("高さ"), 4, 0)
        choices.addWidget(self.height, 4, 1)
        body.addLayout(choices)
        body.addStretch()
        scroll.setWidget(contents)
        outer.addWidget(scroll, 1)
        footer = QHBoxLayout()
        footer.setContentsMargins(8, 4, 8, 8)
        self.run_button = QPushButton("作成…", objectName="export")
        self.run_button.clicked.connect(self.choose_output)
        self.run_button.setEnabled(False)
        self.stop_button = QPushButton("停止")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.prompt.textChanged.connect(self.update_ready)
        self.running = False
        footer.addWidget(self.run_button, 1)
        footer.addWidget(self.stop_button)
        outer.addLayout(footer)

    def set_busy(self, active):
        self.running = active
        self.stop_button.setEnabled(active)
        self.update_ready()

    def update_ready(self):
        self.run_button.setEnabled(bool(self.prompt.toPlainText().strip()) and not self.running)

    def choose_source(self):
        path, _ = QFileDialog.getOpenFileName(self, "カメラを動かす元絵", filter="PNG 画像 (*.png)")
        if path:
            self.reference = path
            self.pick_reference.setText(Path(path).name)
            self.pick_reference.setToolTip(path)
            self.clear_reference.setEnabled(True)
            self.mode.setText("モデル不要 · 元絵のカメラ移動")
            self.explanation.setText("元絵にパン・ズームをかけます。指示欄は作成記録に残り、元絵の人物は動きません。")

    def drop_source(self):
        self.reference = None
        self.pick_reference.setText("元絵を選ぶ…")
        self.pick_reference.setToolTip("")
        self.clear_reference.setEnabled(False)
        self.mode.setText("モデル不要 · 簡易アニメ")
        self.explanation.setText("色や動きなどを簡易な図形で表現します。動画AI生成ではありません。")

    def _long_side(self):
        subject = self.subject.currentData()
        if subject is not None:
            return resolve_subject_profile(subject)["gen_long_side"]
        return BASE_LONG_SIDE

    def _apply_aspect(self):
        data = self.aspect.currentData()
        if data is None:
            return
        ratio = tuple(int(part) for part in data.split(":"))
        width, height = size_for_aspect(ratio, self._long_side())
        self._applying_size = True
        try:
            self.width.setValue(width)
            self.height.setValue(height)
        finally:
            self._applying_size = False

    def _on_aspect_changed(self, _index):
        self._apply_aspect()

    def _on_subject_changed(self, _index):
        # 題材の生成サイズは、画角で大きさを決めている間だけ効く。
        # 幅・高さを手で決めた（カスタム）ときは、そちらを優先する。
        self._apply_aspect()

    def _on_size_edited(self, _value):
        if self._applying_size:
            return
        custom = self.aspect.findData(None)
        if self.aspect.currentIndex() != custom:
            self.aspect.setCurrentIndex(custom)

    def choose_output(self):
        prompt = self.prompt.toPlainText().strip()
        if not prompt or self.running:
            return
        if self.width.value() % 2 or self.height.value() % 2:
            self.save_error.emit("幅と高さは偶数で指定してください（動画の符号化の都合）")
            return
        path, _ = QFileDialog.getSaveFileName(self, "動画を保存", self.output_suggestion(), "MP4 (*.mp4)",
                                               options=QFileDialog.Option.DontConfirmOverwrite)
        if path:
            try:
                path = selected_mp4(path)
            except FileExistsError as exc:
                self.save_error.emit(str(exc))
                return
            self.requested.emit(Request(
                prompt, self.reference, self.seconds.value(),
                self.fps.value(), path,
                width=self.width.value(), height=self.height.value(),
                quality=self.quality.currentData(),
                subject=self.subject.currentData()))
