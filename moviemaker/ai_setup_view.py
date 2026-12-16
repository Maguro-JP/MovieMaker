"""MovieMaker 内で完結する任意のAI動画セットアップ画面。"""
from __future__ import annotations

import threading

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import QCheckBox, QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout

from . import ai_setup
from .model_download_view import ModelDownloadView
from .video_backends import BACKENDS, DEFAULT_BACKEND, MODEL_LABELS, IMAGE_BACKENDS, TEXT_BACKENDS, MODEL_TERMS


class Inspection(QThread):
    outcome = Signal(object, str)

    def __init__(self, parent, *, model_id=DEFAULT_BACKEND):
        super().__init__(parent)
        self.model_id = model_id

    def run(self):
        try:
            options = {} if self.model_id == DEFAULT_BACKEND else {"model_id": self.model_id}
            plan = ai_setup.inspect_setup(**options)
            try:
                ai_setup.validate_setup(plan)
            except ai_setup.SetupError:
                ready = False
            else:
                ready = True
            self.outcome.emit((plan, ready), "")
        except Exception as exc:
            self.outcome.emit(None, str(exc) or type(exc).__name__)


class Provision(QThread):
    status = Signal(str, object, object)
    outcome = Signal(object, str)

    def __init__(self, plan, parent):
        super().__init__(parent)
        self.plan = plan
        self.cancel = threading.Event()

    def run(self):
        try:
            value = ai_setup.setup_and_check(
                confirmed_asset_id=ai_setup.archives.ASSET_ID,
                confirmed_model_revision=ai_setup._model_revision(getattr(self.plan, "model_id", DEFAULT_BACKEND)),
                **({} if getattr(self.plan, "model_id", DEFAULT_BACKEND) == DEFAULT_BACKEND else {"model_id": getattr(self.plan, "model_id", DEFAULT_BACKEND)}),
                local_app_data=self.plan.local_app_data, cache=self.plan.cache,
                cancelled=self.cancel.is_set, progress=self.status.emit,
            )
        except Exception as exc:
            self.outcome.emit(None, str(exc) or type(exc).__name__)
        else:
            self.outcome.emit(value, "")


class AiSetupView(QDialog):
    ready = Signal(object)

    def __init__(self, parent, *, model_id=DEFAULT_BACKEND):
        super().__init__(parent)
        self.model_id = model_id
        self.setWindowTitle("AI動画のセットアップ  |  MovieMaker")
        self.setMinimumWidth(410)
        layout = QVBoxLayout(self)
        description = QLabel(MODEL_LABELS[model_id] + ("：元絵と文章から動画を作ります。初回試験には内蔵の見本を使います。"
                             if model_id in IMAGE_BACKENDS - TEXT_BACKENDS else "：文章から動画を作ります。元絵は不要です。") +
                             "初回は実行環境とモデルを取得し、このPCで短い動画を生成し、読み戻せるかを検査します。")
        description.setWordWrap(True)
        layout.addWidget(description)
        if model_id in MODEL_TERMS:
            terms = QLabel(f'<a href="{MODEL_TERMS[model_id]}">モデル配布元の利用条件</a>')
            terms.setOpenExternalLinks(True)
            layout.addWidget(terms)
        self.status = QLabel("PC構成を確認しています。許可なくダウンロードは開始しません。")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.inspect = QPushButton("PC構成を再確認")
        self.inspect.clicked.connect(self.start_inspection)
        layout.addWidget(self.inspect)
        self.models_only = QPushButton("モデルだけ先に取得…")
        self.models_only.clicked.connect(self.confirm_models_only)
        layout.addWidget(self.models_only)
        size_gb = ((ai_setup.DOWNLOAD_BYTES if model_id == DEFAULT_BACKEND else
                    ai_setup.archives.ASSET_BYTES + ai_setup.extractor.SIZE
                    + sum(item.size for item in BACKENDS[model_id].files)) / 10**9)
        self.consent = QCheckBox(f"公式配布元から最大約{size_gb:.1f} GBの取得を許可する"
                                 + ("（利用条件を確認済み）" if model_id in MODEL_TERMS else ""))
        self.consent.setEnabled(False)
        self.consent.toggled.connect(self.update_buttons)
        layout.addWidget(self.consent)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        row = QHBoxLayout()
        self.install = QPushButton("取得して動作確認", objectName="export")
        self.install.setEnabled(False)
        self.install.clicked.connect(self.start_install)
        self.close_button = QPushButton("閉じる")
        self.close_button.clicked.connect(self.close_or_cancel)
        row.addWidget(self.install)
        row.addWidget(self.close_button)
        layout.addLayout(row)
        self.plan = None
        self.confirmed = False
        self.worker = None
        self.result = (None, "")
        self._cancel_requested = False
        self._close_after_check = False
        QTimer.singleShot(0, self, self._initial_check)

    def _initial_check(self):
        if self.isVisible() and self.worker is None and self.plan is None:
            self.start_inspection()

    def update_buttons(self):
        idle = self.worker is None
        self.inspect.setEnabled(idle)
        self.models_only.setEnabled(idle)
        self.consent.setVisible(not self.confirmed)
        self.consent.setEnabled(idle and self.plan is not None and not self.confirmed)
        self.install.setText("AI動画を使う" if self.confirmed else "取得して動作確認")
        self.install.setEnabled(idle and self.plan is not None and (self.confirmed or self.consent.isChecked()))

    def _start(self, job, finished):
        self.result = (None, "")
        self._cancel_requested = False
        self.worker = job
        job.outcome.connect(self._capture)
        job.finished.connect(finished)
        self.update_buttons()
        self.worker.start()

    def _capture(self, data, error):
        self.result = data, error

    def _clear_worker(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.progress.hide()
        self.close_button.setText("閉じる")
        self.close_button.setEnabled(True)
        self.update_buttons()

    def start_inspection(self):
        if self.worker:
            return
        self.plan = None
        self.confirmed = False
        self.consent.setChecked(False)
        self.status.setText("PC構成を確認しています…")
        self.close_button.setText("確認を閉じる")
        self._start(Inspection(self, **({} if self.model_id == DEFAULT_BACKEND else {"model_id": self.model_id})), self.inspection_finished)

    def inspection_finished(self):
        result, error = self.result
        self.plan, self.confirmed = result if result else (None, False)
        self._clear_worker()
        if self._close_after_check:
            self._close_after_check = False
            self.reject()
            return
        if error:
            self.status.setText(error)
        else:
            self.status.setText(f"{self.plan.device.name} を確認しました。"
                                + ("この構成で短いAI動画の生成・デコードを確認済みです。" if self.confirmed
                                   else "このPCで動画が作れるかは、取得後の実生成で確認します。")
                                + f"\n実行環境: {ai_setup.runtime.runtime_directory(self.plan.local_app_data)}"
                                + f"\nモデル: {ai_setup.models.snapshot_root(self.plan.cache, **ai_setup._model_options(self.plan))}")

    def start_install(self):
        if self.worker or self.plan is None:
            return
        if self.confirmed:
            self.ready.emit(self.plan)
            self.accept()
            return
        if not self.consent.isChecked():
            return
        job = Provision(self.plan, self)
        job.status.connect(self.show_progress)
        self.close_button.setText("中止")
        self._start(job, self.install_finished)

    def confirm_models_only(self):
        if self.worker:
            return
        ModelDownloadView(self, **({} if self.model_id == DEFAULT_BACKEND else {"model_id": self.model_id})).exec()

    def show_progress(self, step, done, total):
        if self._cancel_requested:
            return
        self.status.setText(step)
        self.progress.setRange(0, 100 if total else 0)
        if total:
            self.progress.setValue(done * 100 // total)
        self.progress.show()

    def install_finished(self):
        plan, error = self.result
        cancelled = self._cancel_requested
        self._clear_worker()
        if cancelled:
            self.plan = None
            self.confirmed = False
            self.consent.setChecked(False)
            self.update_buttons()
            self.status.setText("中止しました。AI動画には切り替えていません。")
        elif error:
            self.status.setText(error)
        else:
            self.status.setText("このPCで短いAI動画の生成とデコードを確認しました。")
            self.ready.emit(plan)
            self.accept()

    def close_or_cancel(self):
        if not self.worker:
            self.reject()
        elif isinstance(self.worker, Provision):
            self._cancel_requested = True
            self.worker.cancel.set()
            self.status.setText("中止を受け付けました。処理の区切りで停止します。")
            self.close_button.setEnabled(False)
        else:
            self._close_after_check = True
            self.status.setText("確認の終了後に閉じます。ダウンロードは行いません。")
            self.close_button.setEnabled(False)

    def reject(self):
        if self.worker is None:
            super().reject()
        else:
            self.close_or_cancel()
