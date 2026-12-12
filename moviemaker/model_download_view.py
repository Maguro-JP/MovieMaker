"""公式動画モデルを明示操作で共有フォルダーに取得する。"""
from __future__ import annotations

import threading

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout,
)

from . import video_model_store as store
from .model_paths import shared_hub_dir


class Transfer(QThread):
    progress = Signal(str, object, object)
    result = Signal(object, str)

    def __init__(self, cache, download, parent):
        super().__init__(parent)
        self.cache = cache
        self.download = download
        self.cancel = threading.Event()

    def run(self):
        try:
            if self.download:
                files = store.download_video_files(
                    confirmed_revision=store.REVISION, cache=self.cache, cancel=self.cancel.is_set,
                    progress=lambda entry, done, total: self.progress.emit(
                        entry.path.rsplit("/", 1)[-1], done, total),
                )
            else:
                files = store.verify_video_files(self.cache, cancel=self.cancel.is_set)
        except Exception as exc:
            self.result.emit(None, str(exc) or type(exc).__name__)
        else:
            self.result.emit(files, "")


class ModelDownloadView(QDialog):
    def __init__(self, parent=None, *, cache=None):
        super().__init__(parent)
        self.setWindowTitle("動画モデルのダウンロード")
        self.resize(560, 335)
        self.cache = cache if cache is not None else shared_hub_dir()
        self.worker = None
        self.state = (None, "")
        layout = QVBoxLayout(self)
        title = QLabel("Wan 2.2 TI2V 5B", objectName="heading")
        layout.addWidget(title)
        description = QLabel("文章だけ・画像からの動画生成に使うモデルです。"
                             "ここで取得するのはモデルだけで、MovieMakerのAI動画はまだ動作確認済みになりません。")
        description.setWordWrap(True)
        layout.addWidget(description)
        info = QLabel("公式ファイル3点・最大18.1 GB\n"
                      f"保存先: {store.snapshot_root(self.cache) if self.cache else '共有フォルダーが未設定'}")
        info.setTextFormat(Qt.TextFormat.PlainText)
        info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        info.setWordWrap(True)
        layout.addWidget(info)
        self.consent = QCheckBox("保存先と通信量を確認しました")
        self.consent.toggled.connect(self.refresh_buttons)
        layout.addWidget(self.consent)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        layout.addWidget(self.progress)
        self.message = QLabel("取得はボタンを押したときだけ始まります。")
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        layout.addStretch(1)
        buttons = QHBoxLayout()
        self.verify = QPushButton("取得済みを確認")
        self.verify.clicked.connect(lambda: self.start(False))
        self.download = QPushButton("ダウンロード", objectName="export")
        self.download.clicked.connect(lambda: self.start(True))
        self.close_button = QPushButton("閉じる")
        self.close_button.clicked.connect(self.reject)
        for button in (self.verify, self.download, self.close_button):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.refresh_buttons()

    def refresh_buttons(self):
        available = self.cache is not None and self.worker is None
        self.verify.setEnabled(available)
        self.consent.setEnabled(available)
        self.download.setEnabled(available and self.consent.isChecked())

    def start(self, download):
        if self.worker is not None or not self.cache or (download and not self.consent.isChecked()):
            return
        self.state = (None, "")
        job = self.worker = Transfer(self.cache, download, self)
        job.progress.connect(self.show_progress)
        job.result.connect(self.capture_result)
        job.finished.connect(self.finished_job)
        self.close_button.setText("中止")
        self.message.setText("照合しています…")
        self.progress.setRange(0, 0)
        self.progress.show()
        self.refresh_buttons()
        job.start()

    def show_progress(self, name, done, size):
        self.message.setText(f"取得中: {name}\n{done:,} / {size:,} バイト")
        self.progress.setRange(0, 100)
        self.progress.setValue(min(100, done * 100 // size))

    def capture_result(self, files, error):
        self.state = files, error

    def finished_job(self):
        job, self.worker = self.worker, None
        job.deleteLater()
        files, error = self.state
        self.progress.hide()
        self.close_button.setText("閉じる")
        self.close_button.setEnabled(True)
        self.refresh_buttons()
        if error:
            self.message.setText(error)
            return
        good = sum(f.status == "verified" for f in files)
        if good == len(store.FILES):
            self.message.setText("3点を照合済みです。AI動画の動作確認はまだです。")
        else:
            self.message.setText(f"{good} / 3 点を照合済み。未取得または照合できないファイルがあります。")

    def reject(self):
        if self.worker is None:
            super().reject()
        else:
            self.worker.cancel.set()
            self.message.setText("中止を受け付けました。確認済みのファイルは残ります。")
            self.close_button.setEnabled(False)
