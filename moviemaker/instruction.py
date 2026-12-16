"""ネイティブ編集画面の指示欄と、簡易動画とアプリ専用の動画AIエンジンの接続。"""
from dataclasses import dataclass
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QImageReader, QPainter
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)
from .atomic_output import atomic_output, publish_new_file
from .save_location import selected_mp4
from .media_check import require_decodable_video
from .pipeline import make_animation
from .ai_setup import NATIVE_VIDEO_PROFILE, checked_setup, video_profile
from .ai_setup_view import AiSetupView
from .comfy_video import VideoCancelled, standalone_image_video, standalone_text_video
from .frames import Frame
from .i2v_probe import MAX_DIMENSION
from .model_download_view import ModelDownloadView
from .video_backends import BACKENDS, DEFAULT_BACKEND, MODEL_LABELS, IMAGE_BACKENDS, TEXT_BACKENDS, WAN21_T2V, WAN21_PROFILE
from .minimax_h3_candidate import MAX_SIDE as H3_MAX_SIDE, MINIMAX_H3_LOCAL, MINIMAX_H3_TEXT


@dataclass(frozen=True)
class Request:
    prompt: str
    source: str | None
    seconds: int
    fps: int
    destination: str
    native_video: bool = False
    image_video: bool = False
    model_id: str = DEFAULT_BACKEND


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
                self.stage.emit("準備", "文章と実行環境を確認しています。"
                                if req.native_video and not req.image_video else "元絵と指示を確認しています。")
                if req.image_video and (not req.native_video or not req.source):
                    raise ValueError("画像と文章から生成するには元絵のPNGが必要です。")
                if req.native_video:
                    if req.model_id not in BACKENDS:
                        raise ValueError("選択した動画モデルに対応していません。")
                    if req.model_id not in (IMAGE_BACKENDS if req.image_video else TEXT_BACKENDS):
                        raise ValueError("選択したモデルはこの入力に対応していません。")
                    if req.image_video:
                        reader = QImageReader(req.source, b"png")
                        size = reader.size()
                        if not size.isValid():
                            raise ValueError("元絵のPNGを読み込めません。")
                        bound = H3_MAX_SIDE if req.model_id == MINIMAX_H3_LOCAL else MAX_DIMENSION
                        if max(size.width(), size.height()) > bound:
                            raise ValueError(f"元絵は各辺{bound}pxまでです。縮小・切り抜きはしません。")
                        original = reader.read()
                        if original.isNull() or original.size() != size:
                            raise ValueError("元絵のPNGを読み込めません。")
                        original.setDevicePixelRatio(1.0)  # Preserve pixels even for @2x.png inputs.
                        rgb = QImage(size, QImage.Format.Format_RGB888)
                        rgb.fill(Qt.GlobalColor.white)
                        with QPainter(rgb) as painter:
                            painter.drawImage(0, 0, original)
                        stride, row_bytes = rgb.bytesPerLine(), size.width() * 3
                        pixels = rgb.constBits()
                        source = Frame(size.width(), size.height(), b"".join(
                            pixels[y * stride:y * stride + row_bytes] for y in range(size.height())))
                    elif req.source:
                        raise ValueError("文章から生成するモードでは元絵を使用しません。")
                    self._check()
                    ready = checked_setup(**({} if req.model_id == DEFAULT_BACKEND else {"model_id": req.model_id}))
                    options = dict(local_app_data=ready.local_app_data, cache=ready.cache,
                                   cuda_uuid=ready.device.uuid, cancelled=self.cancelled.is_set,
                                   progress=lambda text: self.stage.emit("AI動画", text),
                                   **video_profile(req.model_id))
                    if req.model_id != DEFAULT_BACKEND:
                        options["model_id"] = req.model_id
                    if req.image_video:
                        # 文章モードの固定寸法を画像モードへ流用しない。
                        del options["width"], options["height"]
                        # The outer writer already reserved tmp with mkstemp.
                        # The standalone image worker must publish to a new path,
                        # then we replace only our own staging file. The final
                        # user destination remains an exclusive publish in _commit.
                        with TemporaryDirectory(prefix=".moviemaker-i2v-", dir=Path(tmp).parent) as folder:
                            staged = Path(folder) / "result.mp4"
                            standalone_image_video(req.prompt, source, staged, **options)
                            self._check()
                            if staged.stat().st_size == 0:
                                raise RuntimeError("動画が空のため保存しません。")
                            os.replace(staged, tmp)
                    else:
                        standalone_text_video(req.prompt, tmp, **options)
                    self._check()
                    return
                result = make_animation(req.prompt, tmp, source_path=req.source,
                                        seconds=req.seconds, fps=req.fps,
                                        width=320, height=180, on_stage=self._stage,
                                        preserve_source_size=True)
                self._check()
                self.stage.emit("確認", "書き出した動画をデコードしています。")
                require_decodable_video(tmp)
                frames.append(result.thumbnail)
                return result
            atomic_output(req.destination, build, suffix=".mp4", publish=self._commit)
        except (Stopped, VideoCancelled):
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

    def __init__(self, output_suggestion=None, *, experimental_i2v=False, experimental_models=False, settings=None):
        super().__init__()
        self.output_suggestion = output_suggestion or (lambda: "MovieMaker.mp4")
        self.reference = None
        self.native_video = False
        self.experimental_i2v = experimental_i2v
        self.experimental_models = experimental_models
        self.settings = settings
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
        self.setup = QPushButton("AI動画のセットアップ…")
        self.setup.clicked.connect(self.choose_ai)
        self.simple = QPushButton("簡易アニメに戻す")
        self.simple.clicked.connect(self.choose_simple)
        self.simple.hide()
        body.addWidget(self.setup)
        body.addWidget(self.simple)
        self.image_option = QCheckBox("画像と文章から生成（実験）")
        self.image_option.hide()
        self.image_option.toggled.connect(self.refresh_native_mode)
        body.addWidget(self.image_option)
        self.model_choice = QComboBox()
        self.model_choice.setAccessibleName("動画生成モデル")
        for model_id, label in MODEL_LABELS.items():
            self.model_choice.addItem(label, model_id)
        stored = settings.value("ai/video_model_id", DEFAULT_BACKEND) if settings is not None else DEFAULT_BACKEND
        self.model_choice.setCurrentIndex(self.model_choice.findData(stored))
        self.model_choice.setVisible(self.experimental_models)
        self.download_selected = QPushButton("選択したモデルを取得…")
        self.download_selected.setVisible(self.experimental_models)
        self.download_selected.clicked.connect(self.open_selected_download)
        body.addWidget(self.model_choice)
        body.addWidget(self.download_selected)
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
        self.timing = QWidget()
        self.timing.setLayout(timing)
        body.addWidget(self.timing)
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
        self.setup.setEnabled(self.selected_model() in BACKENDS)
        self.download_selected.setEnabled(self.selected_model() in BACKENDS)
        self.model_choice.currentIndexChanged.connect(self.change_model)
        footer.addWidget(self.run_button, 1)
        footer.addWidget(self.stop_button)
        outer.addLayout(footer)

    def set_busy(self, active):
        self.running = active
        self.stop_button.setEnabled(active)
        self.setup.setEnabled(not active and self.selected_model() in BACKENDS)
        self.simple.setEnabled(not active)
        self.image_option.setEnabled(not active)
        self.model_choice.setEnabled(not active)
        self.download_selected.setEnabled(not active)
        self.update_ready()

    def update_ready(self):
        self.run_button.setEnabled(bool(self.prompt.toPlainText().strip()) and not self.running
                                   and (not self.native_video or self.selected_model() in BACKENDS)
                                   and (not self.uses_image_video() or bool(self.reference)))

    def selected_model(self):
        return self.model_choice.currentData() if self.experimental_models else DEFAULT_BACKEND

    def open_selected_download(self):
        if not self.running and self.experimental_models and self.selected_model() in BACKENDS:
            ModelDownloadView(self, model_id=self.selected_model()).exec()

    def change_model(self, _index):
        if self.settings is not None and self.experimental_models:
            self.settings.setValue("ai/video_model_id", self.selected_model())
        if self.selected_model() != DEFAULT_BACKEND:
            self.image_option.setChecked(False)
        self.setup.setEnabled(not self.running and self.selected_model() in BACKENDS)
        self.download_selected.setEnabled(not self.running and self.selected_model() in BACKENDS)
        self.refresh_native_mode()

    def uses_image_video(self):
        return self.native_video and (self.selected_model() in (IMAGE_BACKENDS - TEXT_BACKENDS) or (
            self.experimental_i2v and self.selected_model() == DEFAULT_BACKEND and self.image_option.isChecked()))

    def choose_ai(self):
        if self.running:
            return
        model_id = self.selected_model()
        if model_id not in BACKENDS:
            return
        dialog = AiSetupView(self, **({} if model_id == DEFAULT_BACKEND else {"model_id": model_id}))
        dialog.ready.connect(self.use_native_ai)
        dialog.exec()

    def use_native_ai(self, _plan):
        self.native_video = True
        self.model_choice.setVisible(self.experimental_models)
        self.download_selected.setVisible(self.experimental_models)
        self.timing.hide()
        self.simple.show()
        self.setup.setText("AI動画の設定を見直す…")
        self.run_button.setText("AI動画を作成…")
        self.refresh_native_mode()
        self.prompt.setFocus(Qt.FocusReason.OtherFocusReason)

    def refresh_native_mode(self):
        if not self.native_video:
            return
        model_id = self.selected_model()
        self.image_option.setVisible(self.experimental_i2v and model_id == DEFAULT_BACKEND)
        image = self.uses_image_video()
        self.pick_reference.setVisible(image)
        self.clear_reference.setVisible(image)
        self.update_reference_controls()
        if image:
            self.mode.setText("AI動画 · " + MODEL_LABELS[model_id] + " · 画像と文章")
            if model_id == MINIMAX_H3_LOCAL:
                self.explanation.setText(
                    "PNGと文章から約5秒・音声付きの動画をローカルで作ります。"
                    "元絵の周囲だけ補い、約103万画素の上限に収まらない画像は縮小せず拒否します。")
            else:
                self.explanation.setText(
                    f"PNGを使用します（各辺{MAX_DIMENSION}pxまで）。元絵を伸縮・切り抜きせず、"
                    "入力の周囲だけ補います。生成後のフレームはモデルが描きます。")
            self.update_ready()
            return
        self.mode.setText("AI動画 · 文章から生成")
        if model_id not in BACKENDS:
            self.mode.setText("AI動画 · モデルを選択")
            self.explanation.setText("保存されていたモデルを利用できません。別のモデルを明示的に選んでください。")
            self.update_ready()
            return
        if model_id != DEFAULT_BACKEND:
            self.mode.setText("AI動画 · " + MODEL_LABELS[model_id])
            if model_id == WAN21_T2V:
                p = WAN21_PROFILE
                self.explanation.setText(
                    f"元絵は不要です。{p['width']}×{p['height']}、{p['fps']} fps、"
                    f"{p['frames']}フレームの動画をローカルで作ります。")
                self.update_ready()
                return
            self.explanation.setText(
                "元絵は不要です。約5秒・音声付きの動画をローカルで作ります。"
                if model_id == MINIMAX_H3_TEXT else
                "文章から生成する検証用モデルです。画像入力は未対応です。")
            self.update_ready()
            return
        p = NATIVE_VIDEO_PROFILE
        self.explanation.setText(
            f"画像は不要です。{p['width']}×{p['height']}、{p['fps']} fps、"
            f"{p['frames']}フレーム（約{p['frames'] / p['fps']:.1f}秒）を作ります。")
        self.update_ready()

    def choose_simple(self):
        self.native_video = False
        self.pick_reference.show()
        self.clear_reference.show()
        self.timing.show()
        self.simple.hide()
        self.image_option.hide()
        self.image_option.setChecked(False)
        self.model_choice.hide()
        self.download_selected.hide()
        self.setup.setText("AI動画のセットアップ…")
        self.run_button.setText("作成…")
        self.refresh_reference()
        self.update_ready()

    def choose_source(self):
        title = "生成に使う元絵" if self.uses_image_video() else "カメラを動かす元絵"
        path, _ = QFileDialog.getOpenFileName(self, title, filter="PNG 画像 (*.png)")
        if path:
            self.reference = path
            self.refresh_reference()

    def drop_source(self):
        self.reference = None
        self.refresh_reference()

    def update_reference_controls(self):
        self.pick_reference.setText(Path(self.reference).name if self.reference else "元絵を選ぶ…")
        self.pick_reference.setToolTip(self.reference or "")
        self.clear_reference.setEnabled(bool(self.reference))

    def refresh_reference(self):
        if self.native_video:
            self.refresh_native_mode()
            return
        self.update_reference_controls()
        if self.reference:
            self.mode.setText("モデル不要 · 元絵のカメラ移動")
            self.explanation.setText("元絵にパン・ズームをかけます。指示欄は作成記録に残り、元絵の人物は動きません。")
        else:
            self.mode.setText("モデル不要 · 簡易アニメ")
            self.explanation.setText("色や動きなどを簡易な図形で表現します。動画AI生成ではありません。")
        self.update_ready()

    def choose_output(self):
        prompt = self.prompt.toPlainText().strip()
        if (not prompt or self.running or (self.native_video and self.selected_model() not in BACKENDS)
                or (self.uses_image_video() and not self.reference)):
            return
        path, _ = QFileDialog.getSaveFileName(self, "動画を保存", self.output_suggestion(), "MP4 (*.mp4)",
                                               options=QFileDialog.Option.DontConfirmOverwrite)
        if path:
            try:
                path = selected_mp4(path)
            except FileExistsError as exc:
                self.save_error.emit(str(exc))
                return
            image = self.uses_image_video()
            source = None if self.native_video and not image else self.reference
            self.requested.emit(Request(prompt, source, self.seconds.value(), self.fps.value(),
                                        path, self.native_video, image, self.selected_model()))
