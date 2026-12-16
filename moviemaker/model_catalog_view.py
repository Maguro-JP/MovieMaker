"""編集を妨げず、モデルの配布元と対応状況を確認できる画面。"""
from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QListWidget, QPushButton, QVBoxLayout

from .model_catalog import ENTRIES
from .model_paths import shared_hub_dir
from .model_download_view import ModelDownloadView
from .video_backends import BACKENDS, DEFAULT_BACKEND
from .video_preflight import describe, inspect_nvidia


class DeviceCheck(QThread):
    scanned = Signal(str)

    def run(self):
        self.scanned.emit(describe(inspect_nvidia()))


class ModelCatalogView(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("モデル一覧  |  MovieMaker")
        self.resize(610, 400)
        root = QVBoxLayout(self)
        hint = QLabel("編集と書き出しはモデルなしで始められます。動画生成で使うモデルは画像用とは別です。")
        hint.setWordWrap(True)
        root.addWidget(hint)
        self.entries = QListWidget()
        self.entries.setMinimumHeight(150)
        for entry in ENTRIES:
            self.entries.addItem(f"{entry.purpose}  ·  {entry.label}")
        root.addWidget(self.entries, 1)
        self.status = QLabel()
        root.addWidget(self.status)
        self.details = QLabel()
        self.details.setWordWrap(True)
        root.addWidget(self.details)
        directory = QLabel("生成モデルの既定保存先: " + (shared_hub_dir() or "Hugging Face の標準キャッシュ"))
        directory.setTextFormat(Qt.TextFormat.PlainText)
        directory.setWordWrap(True)
        directory.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(directory)
        self.gpu_status = QLabel("GPUの確認は任意です。モデルは自動で取得しません。")
        self.gpu_status.setTextFormat(Qt.TextFormat.PlainText)
        self.gpu_status.setWordWrap(True)
        root.addWidget(self.gpu_status)
        self.gpu_check = QPushButton("このPCのGPUを確認")
        self.gpu_check.clicked.connect(self.inspect_device)
        self.worker = None
        self.source = QPushButton("公式配布元を開く")
        self.source.clicked.connect(self.open_source)
        buttons = QHBoxLayout()
        buttons.addWidget(self.gpu_check)
        buttons.addStretch()
        self.download = QPushButton("モデルを取得…")
        self.download.clicked.connect(self.open_download)
        buttons.addWidget(self.download)
        buttons.addWidget(self.source)
        done = QPushButton("閉じる")
        done.clicked.connect(self.accept)
        buttons.addWidget(done)
        root.addLayout(buttons)
        self.entries.currentRowChanged.connect(self.select)
        self.entries.setCurrentRow(0)

    def inspect_device(self):
        if self.worker is not None:
            return
        self.gpu_check.setEnabled(False)
        self.gpu_status.setText("GPUを確認しています…")
        self.worker = DeviceCheck(self)
        self.worker.scanned.connect(self.gpu_status.setText)
        self.worker.finished.connect(self.device_done)
        self.worker.start()

    def device_done(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.gpu_check.setEnabled(True)

    def done(self, result):
        if self.worker is not None and self.worker.isRunning():
            # コマンドの3秒制限まで待つ。Qtの子スレッドを稼働中に破棄しない。
            self.worker.wait()
        super().done(result)

    def select(self, row):
        if not 0 <= row < len(ENTRIES):
            self.source.setEnabled(False)
            self.download.setEnabled(False)
            return
        entry = ENTRIES[row]
        self.status.setText(entry.availability)
        hint = (" 生成の試験は --experimental-models で起動した場合のみ選べます。"
                if entry.model_id in BACKENDS and entry.model_id != DEFAULT_BACKEND else "")
        self.details.setText(entry.summary + hint)
        self.source.setEnabled(entry.source is not None or entry.model_id in BACKENDS)
        self.download.setEnabled(entry.model_id in BACKENDS)

    def open_download(self):
        row = self.entries.currentRow()
        if 0 <= row < len(ENTRIES) and ENTRIES[row].model_id in BACKENDS:
            ModelDownloadView(self, model_id=ENTRIES[row].model_id).exec()

    def open_source(self):
        row = self.entries.currentRow()
        if 0 <= row < len(ENTRIES):
            entry = ENTRIES[row]
            source = entry.source
            if not source and entry.model_id in BACKENDS:
                source = f"https://huggingface.co/{BACKENDS[entry.model_id].repository}"
            if source:
                QDesktopServices.openUrl(QUrl(source))
