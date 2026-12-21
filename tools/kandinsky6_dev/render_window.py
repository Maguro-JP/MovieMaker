"""Opt-in Kandinsky Dev desktop window; separate from stable MovieMaker."""
import argparse
import json
from pathlib import Path
import shutil
import stat
import sys
import tempfile

from PySide6.QtCore import QProcess
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QProgressBar, QPushButton, QTextEdit, QVBoxLayout, QWidget,
)


class RenderWindow(QWidget):
    def __init__(self, *, cache, ffmpeg, ffprobe, worker_program=None):
        super().__init__()
        self.cache, self.ffmpeg, self.ffprobe = cache, ffmpeg, ffprobe
        self.worker_program = worker_program or (
            sys.executable, "-m", "tools.kandinsky6_dev.render_worker")
        self.process = None
        self.setWindowTitle("MovieMaker Dev • Kandinsky 6 Lite Distill")
        self.resize(650, 410)
        self.prompt = QTextEdit(placeholderText="作りたい動画を入力")
        self.reference = QLineEdit(placeholderText="指定しなければ文章だけで生成")
        self.output = QLineEdit(placeholderText="保存先のMP4")
        self.size = QComboBox()
        self.size.addItems(["横 864 × 480", "縦 480 × 864"])
        self.audio = QCheckBox("モデルの音声を含める")
        self.audio.setChecked(True)
        self.start = QPushButton("生成")
        self.stop = QPushButton("中止")
        self.stop.setEnabled(False)
        self.status = QLabel("Dev専用。実機のモデル生成は検証中です。")
        self.status.setWordWrap(True)
        self.progress = QProgressBar()
        self.main_layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("指示", self.prompt)
        form.addRow("参照画像（任意）", self._file_row(self.reference, False))
        form.addRow("保存先", self._file_row(self.output, True))
        form.addRow("キャンバス", self.size)
        form.addRow("", self.audio)
        self.main_layout.addLayout(form)
        self.main_layout.addWidget(self.progress)
        self.main_layout.addWidget(self.status)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start)
        buttons.addWidget(self.stop)
        self.main_layout.addLayout(buttons)
        self.start.clicked.connect(self._start)
        self.stop.clicked.connect(self._stop)

    def _file_row(self, field, save):
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(field)
        button = QPushButton("参照…")
        row.addWidget(button)

        def choose():
            if save:
                chosen, _ = QFileDialog.getSaveFileName(self, "MP4保存先", field.text(), "MP4 (*.mp4)")
            else:
                chosen, _ = QFileDialog.getOpenFileName(self, "参照画像", field.text(), "画像 (*.png *.jpg *.jpeg *.webp)")
            if chosen:
                field.setText(chosen)

        button.clicked.connect(choose)
        return box

    def _start(self):
        if self.process is not None:
            return
        instruction = self.prompt.toPlainText().strip().encode("utf-8")
        output = Path(self.output.text().strip()).expanduser().absolute()
        if not instruction or len(instruction) > 65_536:
            self.status.setText("指示を入力してください（UTF-8で64 KBまで）。")
            return
        if output.suffix.lower() != ".mp4" or not output.parent.is_dir() or output.exists():
            self.status.setText("既存フォルダ内の、まだ存在しないMP4名を指定してください。")
            return
        if not self.ffmpeg or not self.ffprobe:
            self.status.setText("FFmpegとFFprobeが見つかりません。")
            return
        self._output, self._result, self._buffer = output, None, bytearray()
        self._cancel_root = tempfile.TemporaryDirectory(prefix="kandinsky-dev-")
        self._cancel_path = Path(self._cancel_root.name) / "cancel"
        args = ["--cache", str(self.cache), "--output", str(output),
                "--ffmpeg", str(self.ffmpeg), "--ffprobe", str(self.ffprobe),
                "--cancel-file", str(self._cancel_path)]
        if self.reference.text().strip():
            args += ["--reference", self.reference.text().strip()]
        if self.size.currentIndex():
            args += ["--portrait"]
        if not self.audio.isChecked():
            args += ["--no-audio"]
        proc = QProcess(self)
        self.process = proc
        proc.setProgram(self.worker_program[0])
        proc.setArguments([*self.worker_program[1:], *args])
        proc.started.connect(lambda: (proc.write(instruction), proc.closeWriteChannel()))
        proc.readyReadStandardOutput.connect(self._read)
        proc.readyReadStandardError.connect(proc.readAllStandardError)
        proc.finished.connect(self._finish)
        proc.errorOccurred.connect(lambda kind: self._finish(-1, QProcess.ExitStatus.CrashExit)
                                  if kind == QProcess.ProcessError.FailedToStart else None)
        self.start.setEnabled(False)
        self.stop.setEnabled(True)
        self.progress.setRange(0, 0)
        self.status.setText("Devワーカーを起動しています。")
        proc.start()

    def _read(self):
        if self.process is None:
            return
        self._buffer.extend(bytes(self.process.readAllStandardOutput()))
        while b"\n" in self._buffer:
            line, _, rest = self._buffer.partition(b"\n")
            self._buffer = bytearray(rest)
            try:
                entry = json.loads(line)
                event = entry["event"]
            except (ValueError, TypeError, KeyError):
                continue
            if event in {"failed", "cancelled", "complete"}:
                self._result = entry
            elif not self._cancel_path.exists():
                if event == "progress":
                    step, total = entry.get("step"), entry.get("total")
                    if type(step) is int and type(total) is int and 1 <= step <= total <= 1000:
                        self.progress.setRange(0, total)
                        self.progress.setValue(step)
                elif event in {"loading", "rendering", "saving"}:
                    self.status.setText({"loading": "モデルを確認・読み込み中", "rendering": "生成中",
                                         "saving": "MP4を書き出し・検証中"}[event])
                    self.progress.setRange(0, 0)

    def _stop(self):
        if self.process is not None:
            try:
                self._cancel_path.touch()
            except OSError:
                self.status.setText("中止を要求できませんでした。")
                return
            self.stop.setEnabled(False)
            self.status.setText("中止を要求しました。現在の処理が戻るまで待っています。")

    def _finish(self, code, exit_status):
        proc = self.process
        if proc is None:
            return
        self._read()
        event = (self._result or {}).get("event")
        saved = False
        if exit_status == QProcess.ExitStatus.NormalExit and code == 0 and event == "complete":
            try:
                output = self._output.stat()
            except OSError:
                pass  # The output can disappear or become unreadable before the UI acknowledges it.
            else:
                saved = stat.S_ISREG(output.st_mode) and output.st_size > 0
        if saved:
            message = f"保存しました：{self._output}"
        elif code == 130 and event == "cancelled":
            message = "中止しました。"
        else:
            phase = (self._result or {}).get("phase")
            message = {
                "input": "指示、参照画像、保存先を確認してください。",
                "loading": "モデルの取得状況とDev実行環境（CUDA・BF16）を確認してください。",
                "rendering": "Kandinsky Devの生成に失敗しました。",
                "saving": "MP4の書き出しまたは検証に失敗しました。",
            }.get(phase, "Devワーカーの結果を確認できませんでした。")
        self.status.setText(message)
        self.progress.setRange(0, 1)
        self.progress.setValue(int(message.startswith("保存しました")))
        self.process = None
        proc.deleteLater()
        self._cancel_root.cleanup()
        self.start.setEnabled(True)
        self.stop.setEnabled(False)

    def closeEvent(self, event):
        if self.process is not None:
            self._stop()
            event.ignore()
            return
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    window = RenderWindow(cache=args.cache, ffmpeg=args.ffmpeg, ffprobe=args.ffprobe)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
