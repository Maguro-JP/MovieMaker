"""Opt-in, mode-specific model acquisition for the Hunyuan Dev panel."""
from pathlib import Path
import json
from threading import Event
from urllib.error import HTTPError, URLError

from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (QDialog, QLabel, QPushButton, QComboBox, QCheckBox,
                               QProgressBar, QVBoxLayout)

from hunyuan15_fetch_snapshot import acquire_snapshot, REGISTRY
from hunyuan15_snapshot_verify import verify_snapshot


class ModelJob(QThread):
    progressed = Signal(object, object, str)
    result = Signal(str, str)

    def __init__(self, parent, mode, download, repair=False):
        super().__init__(parent)
        self.mode, self.download = mode, download
        self.repair = repair
        self.stop = Event()
        self.cache, self.acquire, self.verify = parent.cache, parent.acquire, parent.verify

    def run(self):
        try:
            if self.download:
                self.acquire(self.cache, self.mode, confirmed=True, cancel=self.stop.is_set,
                              progress=self.progressed.emit, **({"repair": True} if self.repair else {}))
            else:
                self.verify(self.cache, self.mode, cancel=self.stop.is_set)
            self.result.emit("ready", "固定版モデルを確認しました。"
                             + (" 置き換えた場合、元のフォルダーは削除せず退避しました。" if self.repair else ""))
        except InterruptedError:
            self.result.emit("stopped", "中止しました。検証済みの取得済みファイルは残ります。")
        except HTTPError as e:
            self.result.emit("pending", ("提供元が取得を許可しませんでした。利用条件を確認してください。"
                         if e.code in (401,403) else f"モデルを取得できませんでした（HTTP {e.code}）。"))
        except URLError:
            self.result.emit("pending", "提供元に接続できませんでした。再試行できます。")
        except (OSError, ValueError, RuntimeError) as e:
            reason = str(e)
            # Never display transport URLs or the contents of malformed manifests.
            if not reason.startswith(("モデル取得の空き容量不足", "既存モデルが固定版", "同じモデルは")):
                reason = ("モデルが未取得、または固定版と一致しません。" if not self.download
                          else "モデルを取得できませんでした。空き容量・保存先・通信を確認してください。")
            self.result.emit("pending", reason)
        except Exception:
            self.result.emit("pending", "モデルの処理を完了できませんでした。")


class ModelsDialog(QDialog):
    def __init__(self, root, parent=None, *, acquire=acquire_snapshot, verify=verify_snapshot,
                 registry=REGISTRY):
        super().__init__(parent)
        self.cache = Path(root) / "models"
        self.acquire, self.verify = acquire, verify
        self.entries = json.loads(Path(registry).read_text(encoding="utf-8"))
        self.job = None
        self.states = {}
        self.setWindowTitle("MovieMaker Dev | HunyuanVideo 1.5 モデル")
        self.mode = QComboBox()
        self.mode.addItem("文章から動画", "text")
        self.mode.addItem("画像から動画", "image")
        self.details = QLabel()
        self.details.setTextFormat(Qt.TextFormat.RichText)
        self.details.setOpenExternalLinks(True)
        self.details.setWordWrap(True)
        self.answer = QCheckBox("提供元の利用条件を確認し、このモデルのダウンロードを開始する")
        self.repair = QCheckBox("既存モデルが壊れている場合、再取得を検証してから元のフォルダーを退避する")
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.check = QPushButton("ローカルの状態を確認")
        self.fetch = QPushButton("選択したモデルをダウンロード")
        self.cancel = QPushButton("中止")
        self.close_button = QPushButton("閉じる")
        layout = QVBoxLayout(self)
        for widget in (self.mode, self.details, self.answer, self.repair, self.status, self.bar,
                       self.check, self.fetch, self.cancel, self.close_button):
            layout.addWidget(widget)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.answer.toggled.connect(self.buttons)
        self.check.clicked.connect(lambda: self.start(False))
        self.fetch.clicked.connect(lambda: self.start(True))
        self.cancel.clicked.connect(self.stop)
        self.close_button.clicked.connect(self.reject)
        self.refresh()

    def refresh(self):
        mode = self.mode.currentData()
        entry = self.entries[mode]
        size = sum(x["bytes"] for x in entry["files"].values())
        self.details.setText(f'{size / 10**9:.1f} GB（{len(entry["files"])} ファイル）'
                             f' · <a href="https://huggingface.co/{entry["repo"]}">モデル情報・利用条件</a>')
        self.status.setText(self.states.get(mode, ("pending", "未確認です。"))[1])
        self.answer.setChecked(False)
        self.repair.setChecked(False)
        self.bar.setRange(0, 1000)
        self.bar.setValue(1000 if self.states.get(mode, ("pending",))[0] == "ready" else 0)
        self.buttons()

    def buttons(self):
        idle = self.job is None
        self.mode.setEnabled(idle)
        self.answer.setEnabled(idle)
        self.repair.setEnabled(idle and self.answer.isChecked())
        self.check.setEnabled(idle)
        self.fetch.setEnabled(idle and self.answer.isChecked())
        self.cancel.setEnabled(not idle and not self.job.stop.is_set())
        self.close_button.setEnabled(idle)

    def start(self, download):
        if self.job is not None or (download and not self.answer.isChecked()):
            return
        self.bar.setRange(0, 0)
        self.status.setText("準備しています…" if download else "ローカルモデルを照合しています…")
        self.job = ModelJob(self, self.mode.currentData(), download, download and self.repair.isChecked())
        self.job.progressed.connect(self.report_progress)
        self.job.result.connect(self.report_result)
        self.job.finished.connect(self.job_finished)
        self.buttons()
        self.job.start()

    def report_progress(self, done, total, _):
        if self.job is not None and not self.job.stop.is_set():
            self.bar.setRange(0, 1000)
            self.bar.setValue(min(1000, int(done * 1000 / total)) if total else 0)
            self.status.setText(f"{done / 10**9:.2f} / {total / 10**9:.2f} GB"
                                + (" · ファイル照合中" if done == total else ""))

    def report_result(self, state, message):
        self.states[self.job.mode] = (state, message)

    def job_finished(self):
        job, self.job = self.job, None
        job.deleteLater()
        self.refresh()

    def stop(self):
        if self.job is not None:
            self.job.stop.set()
            self.status.setText("中止しています…")
            self.buttons()

    def reject(self):
        if self.job is None:
            super().reject()

    def closeEvent(self, event):
        if self.job is not None:
            event.ignore()
        else:
            super().closeEvent(event)
