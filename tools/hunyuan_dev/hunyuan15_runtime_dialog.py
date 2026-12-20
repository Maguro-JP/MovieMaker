"""Dev-only runtime preparation UI; stable entrypoint never imports this module."""
from threading import Event, Lock

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QDialog,QHBoxLayout,QLabel,QProgressBar,
                               QPushButton,QVBoxLayout)


class SetupJob(QThread):
    phase = Signal(str)
    transfer = Signal(object, object)  # 64-bit byte totals
    outcome = Signal(str,str)

    def __init__(self, parent, fetch, install):
        super().__init__(parent)
        self.fetch,self.install=fetch,install
        self.cancel_requested=Event()
        self._boundary=Lock()
        self._install_started=False

    def request_cancel(self):
        with self._boundary:
            if self._install_started:
                return False
            self.cancel_requested.set()
            return True

    def run(self):
        try:
            self.phase.emit("download")
            lock=self.fetch(cancel=self.cancel_requested.is_set,
                            byte_progress=self.transfer.emit)
            with self._boundary:
                if self.cancel_requested.is_set():
                    raise InterruptedError()
                self._install_started=True
            # Install callback publishes the slot only after its own probe accepts.
            self.phase.emit("install")
            result=self.install(lock)
            if result.get("ready") is not True:
                raise RuntimeError(result.get("reason","起動条件を満たしていません。"))
        except InterruptedError:
            self.outcome.emit("cancelled","取得を中止しました。")
        except Exception as exc:
            self.outcome.emit("failed",str(exc))
        else:
            self.outcome.emit("ready","専用ランタイムを使える状態にしました。")


class RuntimeDialog(QDialog):
    ready=Signal()

    def __init__(self, fetch, install, compressed_bytes, parent=None):
        super().__init__(parent)
        self._fetch,self._install=fetch,install
        self.job=None
        self._outcome=None
        self._phase=None
        self.setWindowTitle("HunyuanVideo 1.5 | Devランタイム")
        self.info=QLabel(f"初回取得: 最大 {compressed_bytes / 1e9:.2f} GB。"
                         "展開とモデルには別途容量が必要です。")
        self.status=QLabel("まだ取得を開始していません。")
        self.status.setWordWrap(True)
        self.progress=QProgressBar()
        self.progress.setRange(0,100)
        self.progress.setValue(0)
        self.start_button=QPushButton("取得して準備")
        self.cancel_button=QPushButton("取得を中止")
        self.close_button=QPushButton("閉じる")
        self.cancel_button.setEnabled(False)
        row=QHBoxLayout()
        for b in (self.start_button,self.cancel_button,self.close_button):
            row.addWidget(b)
        layout=QVBoxLayout(self)
        for w in (self.info,self.status,self.progress):
            layout.addWidget(w)
        layout.addLayout(row)
        self.start_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self.stop)
        self.close_button.clicked.connect(self.reject)

    def start(self):
        if self.job is not None:
            return
        self._outcome=None
        self._phase="download"
        self.job=SetupJob(self,self._fetch,self._install)
        self.job.phase.connect(self._change_phase)
        self.job.transfer.connect(self._update_progress)
        self.job.outcome.connect(self._capture)
        self.job.finished.connect(self._finish)
        self.start_button.setEnabled(False)
        self.close_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setRange(0,0)
        self.job.start()

    def _change_phase(self, phase):
        self._phase=phase
        if phase=="install":
            self.cancel_button.setEnabled(False)
            self.progress.setRange(0,0)
            self.status.setText("取得済み。専用環境を準備し、起動を確認しています。")
        elif not self.job.cancel_requested.is_set():
            self.status.setText("ランタイムを確認・取得しています。")

    def _update_progress(self, have, total):
        if self._phase != "download" or self.job.cancel_requested.is_set():
            return
        if total:
            self.progress.setRange(0,100)
            self.progress.setValue(min(100,have*100//total))
            self.status.setText(f"取得・照合 {have/1e9:.2f} / {total/1e9:.2f} GB")
        elif total==0:
            self.status.setText("照合済みのファイルを使用します。")

    def stop(self):
        if self.job is not None and self._phase=="download":
            if self.job.request_cancel():
                self.cancel_button.setEnabled(False)
                self.status.setText("取得の中止を待っています。")

    def reject(self):
        if self.job is not None:
            self.stop()
            return
        super().reject()

    def closeEvent(self,event):
        if self.job is not None:
            self.stop()
            event.ignore()
            return
        super().closeEvent(event)

    def _capture(self, status, msg):
        self._outcome=(status,msg)

    def _finish(self):
        job,self.job=self.job,None
        job.deleteLater()
        status,msg=self._outcome or ("failed","専用環境の検査結果が返りませんでした。")
        self.progress.setRange(0,100)
        self.progress.setValue(100 if status=="ready" else 0)
        self.status.setText(msg)
        self.start_button.setEnabled(status!="ready")
        self.close_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if status=="ready":
            self.ready.emit()
