"""編集を妨げず、モデルの配布元と対応状況を確認できる画面。"""
from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QListWidget, QPushButton, QVBoxLayout

from .model_catalog import ENTRIES
from .model_paths import shared_hub_dir
from .model_download_view import ModelDownloadView, fine_profile, ltx_profile, turbo_profile, wan22_diffusers_profile, vace_profile, wan21_diffusers_profile, translator_profile
from .video_preflight import describe, inspect_nvidia
from .window_fit import keep_inside


DOWNLOADABLE = {"wan21-diffusers", "wan22-files", "ltx-diffusers", "wan22-diffusers", "vace13-diffusers", "sd-turbo", "fine-picture"}


class DeviceCheck(QThread):
    scanned = Signal(str)

    def run(self):
        self.scanned.emit(describe(inspect_nvidia()))


class ModelCatalogView(QDialog):
    def __init__(self, parent, select=None):
        super().__init__(parent)
        self.setWindowTitle("モデル一覧  |  MovieMaker")
        self.resize(610, 400)
        keep_inside(self)
        root = QVBoxLayout(self)
        hint = QLabel("編集と書き出しはモデルなしで始められます。動画生成で使うモデルは画像用とは別です。")
        hint.setWordWrap(True)
        root.addWidget(hint)
        self.entries = QListWidget()
        self.entries.setMinimumHeight(150)
        for entry in ENTRIES:
            mark = "  ·  アプリ内で取得できます" if entry.model_id in DOWNLOADABLE else ""
            self.entries.addItem(f"{entry.purpose}  ·  {entry.label}{mark}")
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
        self.translator = QPushButton("日本語指示の翻訳モデルを取得…")
        self.translator.setToolTip("管理対象の動画モデルで日本語の指示を使うための追加モデルです。")
        self.translator.clicked.connect(self.open_translator)
        root.addWidget(self.translator)
        self.entries.currentRowChanged.connect(self.select)
        rows = [i for i, e in enumerate(ENTRIES) if select and e.model_id == select]
        if not rows:
            # 指定が無いときは、アプリ内で取得できる最初のモデルを選んでおく（取得のボタンがすぐ押せる）
            rows = [i for i, e in enumerate(ENTRIES) if e.model_id in DOWNLOADABLE]
        self.entries.setCurrentRow(rows[0] if rows else 0)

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
        self.details.setText(entry.summary)
        self.source.setEnabled(entry.source is not None)
        self.download.setEnabled(entry.model_id in DOWNLOADABLE)

    def open_translator(self):
        ModelDownloadView(self, profile=translator_profile()).exec()

    def open_download(self):
        row = self.entries.currentRow()
        if not 0 <= row < len(ENTRIES):
            return
        entry = ENTRIES[row]
        if entry.model_id == "wan22-files":
            ModelDownloadView(self).exec()
        elif entry.model_id == "sd-turbo":
            ModelDownloadView(self, profile=turbo_profile()).exec()  # 作成の処理が置き場から見つけるので、選ばせない
        elif entry.model_id == "fine-picture":
            ModelDownloadView(self, profile=fine_profile()).exec()
        elif entry.model_id == "ltx-diffusers":
            dialog = ModelDownloadView(self, profile=ltx_profile())
            self.parent()._select_from_verified_dialog(dialog, "ltx", "ltx-0.9.5")
        elif entry.model_id == "wan21-diffusers":
            dialog = ModelDownloadView(self, profile=wan21_diffusers_profile())
            self.parent()._select_from_verified_dialog(dialog, "wan", "wan21-diffusers")
        elif entry.model_id == "wan22-diffusers":
            dialog = ModelDownloadView(self, profile=wan22_diffusers_profile())
            self.parent()._select_from_verified_dialog(dialog, "wan22", "wan22-diffusers")

        elif entry.model_id == "vace13-diffusers":
            dialog = ModelDownloadView(self, profile=vace_profile())
            self.parent()._select_from_verified_dialog(dialog, "vace", "vace13-diffusers")

    def open_source(self):
        row = self.entries.currentRow()
        if 0 <= row < len(ENTRIES):
            entry = ENTRIES[row]
            if entry.source:
                QDesktopServices.openUrl(QUrl(entry.source))
