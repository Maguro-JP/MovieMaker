"""GPU の準備（AI 用の Python 環境づくり）を、アプリの中で進める。

これまでは Setup-GPU.cmd を別の黒い窓で開いていたため、英語の出力しか出ず、
失敗しても何をすればよいかが分からなかった。ここでは同じ手順をアプリの中で動かし、
手順ごとの進み具合、出力の末尾、失敗の理由と次にすることを日本語で出す。

手順（Setup-GPU.cmd と同じ）:
  1. nvidia-smi で NVIDIA の GPU を確かめる
  2. py -3.12 があれば使い、無ければ uv（1 つの exe）を取得して専用の Python 3.12 を入れる
  3. 専用の環境（venv）を作る
  4. PyTorch（CUDA 12.8 版）を入れる
  5. requirements-ai.txt の部品を入れる
  6. GPU で動くかを確かめ、通ったときだけ準備済みの印（ready）を書く

Setup-GPU.cmd はスタートメニューの「MovieMaker GPU Setup」から使うので残す。
コマンドの実行（runner）とファイルの取得（download）は差し替えられ、Windows 以外でも試験できる。
"""
import os
import subprocess
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QDialog, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar,
                               QPushButton, QVBoxLayout)

ENV_NAME = "gpu-1.4"  # ai_movie.ai_python() が探す場所と同じ名前
TORCH = ["torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu128"]
UV_URL = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
CHECK = ("import torch, onnxruntime, sentencepiece; "
         "from diffusers import LTXConditionPipeline, WanImageToVideoPipeline, LTXImageToVideoPipeline, WanVACEPipeline; "
         "assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()")
PIP = ["-m", "pip", "install", "--disable-pip-version-check"]

# 画面に出す手順の名前（キー, 表示名）
STEPS = (
    ("gpu", "NVIDIA の GPU を確かめる"),
    ("python", "Python 3.12 を用意する"),
    ("venv", "専用の環境を作る"),
    ("torch", "PyTorch を入れる（約 3 GB）"),
    ("libs", "動画づくりの部品を入れる"),
    ("check", "GPU で動くか確かめる"),
)

# 失敗したときの理由と次にすること（キーは手順のキー）
FAILURES = {
    "gpu": ("NVIDIA の GPU が見つかりませんでした（nvidia-smi を実行できません）。",
            "NVIDIA の GPU を積んだ PC で、NVIDIA の最新のドライバーを入れてから、もう一度試してください。"),
    "python": ("Python 3.12 を入れるための uv を取得できませんでした。",
               "インターネットにつながっているかを確かめて、もう一度試してください。"),
    "venv": ("専用の Python 3.12 の環境を作れませんでした。",
             "インターネット接続とディスクの空きを確かめて、もう一度試してください。"),
    "torch": ("PyTorch を入れられませんでした。",
              "インターネット接続と、ディスクの空き（10 GB 以上）を確かめて、もう一度試してください。"),
    "libs": ("動画づくりの部品（requirements-ai.txt）を入れられませんでした。",
             "インターネット接続とディスクの空きを確かめて、もう一度試してください。"),
    "check": ("部品は入りましたが、GPU で動かせませんでした。",
              "BF16 に対応した NVIDIA の GPU と、CUDA 12.8 に対応したドライバーが要ります。"
              "ドライバーを最新にしてから、もう一度試してください。"),
}
CANCELLED = ("中止しました。", "もう一度試すと、入れ終わった部品は使い回して続きから進めます。")
UNSUPPORTED = ("この準備は Windows 版だけで使えます。",
               "Windows 以外では requirements-ai.txt を自分の Python に入れ、MOVIEMAKER_AI_PYTHON を設定してください。")


def requirements_file():
    """同梱の requirements-ai.txt。配布版は展開先、開発時はリポジトリの直下。"""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return base / "requirements-ai.txt"


def data_root():
    """環境と uv を置く場所（%LOCALAPPDATA%\\MovieMaker）。無ければ None。"""
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "MovieMaker" if local else None


def available():
    """この PC でアプリ内の準備を使えるか。Windows で、置き場と requirements-ai.txt がそろうときだけ。"""
    return os.name == "nt" and data_root() is not None and requirements_file().is_file()


class Cancelled(Exception):
    pass


class Failed(Exception):
    def __init__(self, key):
        super().__init__(key)
        self.key = key


def failure_text(key):
    """失敗の理由と次にすることを、画面に出す 2 行の日本語にする。"""
    reason, action = CANCELLED if key == "cancelled" else UNSUPPORTED if key == "unsupported" else FAILURES[key]
    return f"{reason}\n次にすること: {action}"


class ProcessRunner:
    """コマンドを黒い窓を出さずに動かし、出力を 1 行ずつ渡す。cancel() で動いているコマンドを止める。"""

    def __init__(self):
        self._process = None
        self._lock = threading.Lock()
        self._cancelled = False

    def __call__(self, command, on_line):
        from .ai_movie import external_launch, without_bundle_paths
        env = without_bundle_paths(dict(os.environ))
        # pip と Python の出力を UTF-8 にそろえ、すぐに流す（末尾の表示が止まって見えないように）
        env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            with self._lock:
                if self._cancelled:
                    return -1
                # 配布版の DLL 検索先を子に引き継がせない（AI 用 Python が同梱の DLL を読まないように）
                with external_launch():
                    self._process = subprocess.Popen(
                        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        env=env, creationflags=flags)
        except OSError as error:
            on_line(f"起動できませんでした: {command[0]} ({error})")
            return -1
        for raw in self._process.stdout:
            on_line(raw.decode("utf-8", errors="replace").rstrip())
        code = self._process.wait()
        with self._lock:
            self._process = None
        return code

    def cancel(self):
        with self._lock:
            self._cancelled = True
            process = self._process
        if process is None or process.poll() is not None:
            return
        if os.name == "nt":
            # pip が起こした子も含めて止める
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            process.kill()


def download(url, dest, on_progress, is_cancelled):
    """url を dest に保存する。進み具合を 0〜100 で渡し、中止されたら途中で止める。"""
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, part.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            if is_cancelled():
                raise Cancelled()
            chunk = response.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            on_progress(min(99, done * 100 // total) if total else -1)
    part.replace(dest)


def extract_uv(archive, folder):
    """uv の zip から uv.exe などだけを folder の直下に出す（zip 内のパスはそのまま使わない）。"""
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            name = Path(info.filename.replace("\\", "/")).name
            if name.lower() in ("uv.exe", "uvx.exe", "uvw.exe"):
                (folder / name).write_bytes(bundle.read(info))
    if not (folder / "uv.exe").is_file():
        raise OSError("uv.zip に uv.exe がありません")


class GpuSetup:
    """Setup-GPU.cmd と同じ手順を順に進める。画面とは切り離し、通知は関数で受け取る。"""

    def __init__(self, root, requirements, *, runner=None, fetch=download, windows=None):
        self.root = Path(root)
        self.env = self.root / ENV_NAME
        self.uv_dir = self.root / "uv"
        self.requirements = Path(requirements)
        self.runner = runner or ProcessRunner()
        self.fetch = fetch
        self.windows = os.name == "nt" if windows is None else windows
        self.cancelled = False
        self.log = []

    @property
    def python(self):
        return self.env / ("Scripts/python.exe" if self.windows else "bin/python")

    @property
    def ready_marker(self):
        return self.env / "ready"

    def cancel(self):
        self.cancelled = True
        cancel = getattr(self.runner, "cancel", None)
        if cancel:
            cancel()

    def run(self, on_step=lambda index: None, on_line=lambda text: None, on_progress=lambda pct: None):
        """全手順を進め、"ok" か失敗のキー（"cancelled"、手順のキー）を返す。"""
        def line(text):
            self.log.append(text)
            on_line(text)

        self.key = None
        self.cancelled = False
        self.log = []

        def step(index):
            self.key = STEPS[index][0]
            line(f"== {STEPS[index][1]} ==")
            on_step(index)
            on_progress(-1)

        try:
            # やり直しが失敗・中止で終わったときに、前回の準備済みの印を残さない
            self.ready_marker.unlink(missing_ok=True)
            step(0)
            self._call(["nvidia-smi", "-L"], line)
            step(1)
            use_py = self._try(["py", "-3.12", "-c", ""], line) == 0
            if use_py:
                line("Python 3.12 が見つかりました。これを使います。")
            else:
                line("Python 3.12 が見つかりません。uv で専用の Python 3.12 を入れます。")
                self._ensure_uv(line, on_progress)
            step(2)
            if use_py:
                self._call(["py", "-3.12", "-m", "venv", str(self.env)], line)
            else:
                self._call([str(self.uv_dir / "uv.exe"), "venv", "--seed", "--python", "3.12",
                            "--python-preference", "only-managed", "--allow-existing", str(self.env)], line)
            step(3)
            self._call([str(self.python), *PIP, *TORCH], line)
            step(4)
            self._call([str(self.python), *PIP, "-r", str(self.requirements)], line)
            step(5)
            self._call([str(self.python), "-c", CHECK], line)
            self.ready_marker.write_text("OK\n", encoding="ascii")
            line("GPU の準備が終わりました。")
            return "ok"
        except Cancelled:
            line("中止しました。")
            return "cancelled"
        except Failed as error:
            name = dict(STEPS).get(error.key, error.key)
            line(f"「{name}」で止まりました。")
            return error.key

    def _try(self, command, line):
        if self.cancelled:
            raise Cancelled()
        line("> " + subprocess.list2cmdline(command))
        code = self.runner(command, line)
        if self.cancelled:
            raise Cancelled()
        return code

    def _call(self, command, line):
        code = self._try(command, line)
        if code != 0:
            line(f"終了コード {code}")
            raise Failed(self.key)

    def _ensure_uv(self, line, on_progress):
        if (self.uv_dir / "uv.exe").is_file():
            return
        line(f"uv を取得しています: {UV_URL}")
        try:
            self.uv_dir.mkdir(parents=True, exist_ok=True)
            archive = self.uv_dir / "uv.zip"
            self.fetch(UV_URL, archive, on_progress, lambda: self.cancelled)
            extract_uv(archive, self.uv_dir)
            archive.unlink(missing_ok=True)
        except Cancelled:
            raise
        except (OSError, zipfile.BadZipFile) as error:  # urllib の失敗（URLError）も OSError
            line(f"uv を取得できませんでした: {error}")
            raise Failed("python") from error
        on_progress(100)


class SetupThread(QThread):
    step = Signal(int)
    line = Signal(str)
    progress = Signal(int)
    done = Signal(str)

    def __init__(self, setup, parent=None):
        super().__init__(parent)
        self.setup = setup

    def run(self):
        result = self.setup.run(self.step.emit, self.line.emit, self.progress.emit)
        self.done.emit(result)


class GpuSetupDialog(QDialog):
    """GPU の準備を進める画面。手順ごとの進み具合、出力の末尾、中止、失敗の理由を出す。"""

    finished_with = Signal(str)

    def __init__(self, parent=None, *, setup=None, autostart=True):
        super().__init__(parent)
        self.setWindowTitle("GPU の準備  |  MovieMaker")
        self.resize(680, 600)
        self._make_setup = (lambda: setup) if setup else self._default_setup
        self.thread = None
        self.result = None
        self._close_after = False
        self._current = -1

        root = QVBoxLayout(self)
        root.addWidget(QLabel("GPU の準備", objectName="heading"))
        lead = QLabel("NVIDIA の GPU で動画を作るための部品を入れます。回線によって 10〜30 分かかります。"
                      "終わるまでこの画面を開いたままにしてください。")
        lead.setWordWrap(True)
        root.addWidget(lead)

        grid = QGridLayout()
        self.marks, self.names, self.bars = [], [], []
        for row, (_, name) in enumerate(STEPS):
            mark = QLabel("○")
            mark.setFixedWidth(22)
            label = QLabel(f"{row + 1}. {name}")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedSize(180, 10)
            grid.addWidget(mark, row, 0)
            grid.addWidget(label, row, 1)
            grid.addWidget(bar, row, 2)
            self.marks.append(mark)
            self.names.append(label)
            self.bars.append(bar)
        grid.setColumnStretch(1, 1)
        root.addLayout(grid)

        root.addWidget(QLabel("出力（最後の部分）", objectName="muted"))
        self.output = QPlainTextEdit(readOnly=True)
        self.output.setMaximumBlockCount(300)
        self.output.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        root.addWidget(self.output, 1)

        self.message = QLabel("")
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.message)

        row = QHBoxLayout()
        row.addStretch(1)
        self.cancel_button = QPushButton("中止")
        self.cancel_button.clicked.connect(self.cancel)
        self.retry_button = QPushButton("もう一度試す", objectName="export")
        self.retry_button.clicked.connect(self.start)
        self.retry_button.setVisible(False)
        self.close_button = QPushButton("閉じる")
        self.close_button.clicked.connect(self.close)
        for button in (self.cancel_button, self.retry_button, self.close_button):
            row.addWidget(button)
        root.addLayout(row)

        # 進み具合の分からない手順（pip など）は棒を往復させ、止まって見えないようにする
        self._pulse = QTimer(self, interval=60)
        self._pulse_at = 0
        self._pulse.timeout.connect(self._tick)
        if autostart:
            QTimer.singleShot(0, self.start)

    @staticmethod
    def _default_setup():
        return GpuSetup(data_root(), requirements_file())

    def running(self):
        return self.thread is not None and self.thread.isRunning()

    def start(self):
        if self.running():
            return
        self.result = None
        self.output.clear()
        self.message.setText("")
        self.retry_button.setVisible(False)
        self.cancel_button.setEnabled(True)
        self.close_button.setEnabled(False)
        for mark, bar in zip(self.marks, self.bars):
            mark.setText("○")
            bar.setValue(0)
        self._current = -1
        if not available() and self._make_setup == self._default_setup:
            self._finish("unsupported")
            return
        self.setup = self._make_setup()
        self.thread = SetupThread(self.setup, self)
        self.thread.step.connect(self._on_step)
        self.thread.line.connect(self.output.appendPlainText)
        self.thread.progress.connect(self._on_progress)
        self.thread.done.connect(self._finish)
        self.thread.start()

    def cancel(self):
        if self.running():
            self.cancel_button.setEnabled(False)
            self.message.setText("中止しています…")
            self.setup.cancel()

    def _on_step(self, index):
        if 0 <= self._current < len(self.bars):
            self.marks[self._current].setText("✓")
            self.bars[self._current].setValue(100)
        self._current = index
        self.marks[index].setText("▶")

    def _on_progress(self, pct):
        if self._current < 0:
            return
        if pct < 0:
            self._pulse.start()
        else:
            self._pulse.stop()
            self.bars[self._current].setValue(pct)

    def _tick(self):
        if self._current >= 0:
            self._pulse_at = (self._pulse_at + 3) % 200
            self.bars[self._current].setValue(self._pulse_at if self._pulse_at <= 100 else 200 - self._pulse_at)

    def _finish(self, result):
        from . import debuglog
        self._pulse.stop()
        self.result = result
        if self.thread is not None:
            self.thread.wait()
            debuglog.write(f"GPU の準備: {result}", "\n".join(self.setup.log))
        if result == "ok":
            for mark, bar in zip(self.marks, self.bars):
                mark.setText("✓")
                bar.setValue(100)
            self.message.setText("GPU の準備が終わりました。チャットで動画モデルを選んで動画を作れます。")
        else:
            if 0 <= self._current < len(self.marks):
                self.marks[self._current].setText("×")
            log = debuglog.log_file()
            self.message.setText(f"{failure_text(result)}\n詳しい記録: {log}")
            self.retry_button.setVisible(result != "unsupported")
        self.cancel_button.setEnabled(False)
        self.close_button.setEnabled(True)
        self.finished_with.emit(result)
        if self._close_after:
            self.close()

    def closeEvent(self, event):
        if self.running():
            # 動いている間は、止めてから閉じる（入れかけのまま裏に残さない）
            self._close_after = True
            self.cancel()
            event.ignore()
            return
        super().closeEvent(event)
