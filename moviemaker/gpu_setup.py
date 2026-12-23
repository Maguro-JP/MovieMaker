"""AI の準備（AI 用の Python 環境づくり）を、アプリの中で進める。

これまでは Setup-GPU.cmd を別の黒い窓で開いていたため、英語の出力しか出ず、
失敗しても何をすればよいかが分からなかった。ここでは同じ手順をアプリの中で動かし、
手順ごとの進み具合、出力の末尾、失敗の理由と次にすることを日本語で出す。

手順:
  1. nvidia-smi で NVIDIA の GPU を確かめる。見つからなければ CPU 用の環境を作る
     （立ち絵の待機、AI 作画、相談は CPU でも動くため、GPU の無い PC でも準備できるようにする）
  2. py -3.12 があれば使い、無ければ uv（1 つの exe）を取得して専用の Python 3.12 を入れる
  3. 専用の環境（venv）を作る。GPU 用は gpu-1.4、CPU 用は cpu-1.4
  4. PyTorch を入れる（GPU 用は CUDA 12.8 版、CPU 用は CPU 版）
  5. requirements-ai.txt の部品を入れる
  6. 動くかを確かめ、通ったときだけ準備済みの印（ready）を書く
     GPU はあるのに PyTorch から使えないとき（6 だけが通らないとき）は、続けて CPU 用の環境を作る
     （CPU で動く機能まで使えないままにしない）。準備済みの CPU 用の環境があれば、作り直さずに使う

Setup-GPU.cmd（GPU 用だけを作る）はスタートメニューの「MovieMaker GPU Setup」から使うので残す。
コマンドの実行（runner）とファイルの取得（download）は差し替えられ、Windows 以外でも試験できる。
"""
import http.client
import os
import queue
import socket
import subprocess
import sys
import threading
import traceback
import urllib.request
import zipfile
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QDialog, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar,
                               QPushButton, QVBoxLayout)

# 環境の名前は ai_movie.AI_ENVS（ai_python() が探す場所）と同じにする
ENV_NAME = "gpu-1.4"      # NVIDIA の GPU がある PC の環境
CPU_ENV_NAME = "cpu-1.4"  # NVIDIA の GPU が無い PC の環境
TORCH = ["torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu128"]
CPU_TORCH = ["torch==2.8.0", "--index-url", "https://download.pytorch.org/whl/cpu"]
# 上の版の、Windows の Python 3.12 用のファイルの大きさ（配布元の値）。取得する大きさと、展開したあとの大きさ。
# ほかの部品は、入れるときに合う版が決まるので、大きさを書けない
TORCH_SIZES = {"gpu": (3_461_384_651, 7_387_551_278), "cpu": (619_352_539, 3_145_679_901)}
UV_URL = "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip"
IMPORTS = ("import torch, onnxruntime, sentencepiece; "
           "from diffusers import LTXConditionPipeline, WanImageToVideoPipeline, LTXImageToVideoPipeline, WanVACEPipeline")
CHECK = IMPORTS + "; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()"
# CPU 用は GPU を求めない。CPU で動かす AI 作画と相談の部品が読めて、計算が 1 回通ることを見る
CPU_CHECK = (IMPORTS + "; from diffusers import StableDiffusionPipeline; "
             "from transformers import AutoModelForCausalLM; assert float(torch.ones(2).sum()) == 2.0")


def torch_bytes(mode):
    """（取得する大きさ, 入れる間に要る空き）。pip は、取得した物を作業用と控えの 2 か所に置いてから展開する。"""
    wheel, unpacked = TORCH_SIZES[mode]
    return wheel, wheel * 2 + unpacked


def _space_text(mode):
    return f"{-(-torch_bytes(mode)[1] // 10 ** 9)} GB 以上"


PIP = ["-m", "pip", "install", "--disable-pip-version-check"]

# 画面に出す手順の名前（キー, 表示名）。GPU 用の並び
STEPS = (
    ("gpu", "NVIDIA の GPU を確かめる"),
    ("python", "Python 3.12 を用意する"),
    ("venv", "専用の環境を作る"),
    ("torch", "PyTorch を入れる（約 3.5 GB）"),
    ("libs", "動画づくりの部品を入れる"),
    ("check", "GPU で動くか確かめる"),
)
# CPU 用の環境を作るときに名前が変わる手順
CPU_STEP_NAMES = {"torch": "PyTorch（CPU 版）を入れる（約 0.6 GB）", "check": "動くか確かめる"}


def steps(mode="gpu"):
    """その種類（"gpu"・"cpu"）の環境を作るときの手順（キー, 表示名）。"""
    if mode == "cpu":
        return tuple((key, CPU_STEP_NAMES.get(key, name)) for key, name in STEPS)
    return STEPS


# 失敗したときの理由と次にすること（キーは手順のキー）。GPU が見つからないときは失敗にせず、CPU 用を作る
FAILURES = {
    "gpu": ("NVIDIA の GPU を確かめる途中で止まりました。",
            "もう一度試してください。直らないときは、下の「詳しい記録」のファイルに原因が残っています。"),
    "python": ("Python 3.12 を入れるための uv を取得できませんでした。",
               "インターネットにつながっているかを確かめて、もう一度試してください。"),
    "venv": ("専用の Python 3.12 の環境を作れませんでした。",
             "インターネット接続とディスクの空きを確かめて、もう一度試してください。"),
    "torch": ("PyTorch を入れられませんでした。",
              f"インターネット接続と、ディスクの空き（{_space_text('gpu')}）を確かめて、もう一度試してください。"),
    "libs": ("動画づくりの部品（requirements-ai.txt）を入れられませんでした。",
             "インターネット接続とディスクの空きを確かめて、もう一度試してください。"),
    "check": ("部品は入りましたが、GPU で動かせませんでした。",
              "BF16 に対応した NVIDIA の GPU と、CUDA 12.8 に対応したドライバーが要ります。"
              "ドライバーを最新にしてから、もう一度試してください。"),
    # 手順のどれでもない所で止まったとき（空きの無いディスク、書き込めないフォルダーなど）
    "error": ("AI の準備が、想定していないエラーで止まりました。",
              "ディスクの空きを確かめて、もう一度試してください。"
              "直らないときは、下の「詳しい記録」のファイルに原因が残っています。"),
}
# CPU 用の環境を作るときに文が変わる失敗
CPU_FAILURES = {
    "torch": ("PyTorch（CPU 版）を入れられませんでした。",
              f"インターネット接続と、ディスクの空き（{_space_text('cpu')}）を確かめて、もう一度試してください。"),
    "check": ("部品は入りましたが、動かせませんでした。",
              "ディスクの空きを確かめて、もう一度試してください。直らないときは、下の「詳しい記録」のファイルに原因が残っています。"),
}
# 準備が終わったときに出す文（種類ごと）。"fallback" は、GPU はあるが PyTorch から使えず、CPU 用を作ったとき
DONE = {
    "gpu": "AI の準備が終わりました（GPU 用）。チャットで動画モデルを選んで動画を作れます。",
    "cpu": ("AI の準備が終わりました（CPU 用）。立ち絵の待機・AI 作画・相談が使えます。"
            "Wan や LTX などの動画モデルは、NVIDIA の GPU がある PC で使えます。"),
    "fallback": ("AI の準備が終わりました（CPU 用）。NVIDIA の GPU は見つかりましたが、PyTorch から使えませんでした。"
                 "今は、CPU で動く立ち絵の待機・AI 作画・相談が使えます。"
                 "GPU のドライバーを最新にしてから「AI の準備」をやり直すと、Wan や LTX などの動画モデルも使えるようになります"
                 "（BF16 に対応した NVIDIA の GPU が要ります）。"),
}
# GPU 用の確認が通らず CPU 用を作るときに、出力に出す文と、その先で止まったときに理由の前に付ける文
FALLBACK_LINES = ("NVIDIA の GPU は見つかりましたが、PyTorch から使えませんでした。CPU 用の環境を作ります。",
                  "CPU 用の環境では、立ち絵の待機・AI 作画・相談が使えます。GPU のドライバーを最新にしてから"
                  "「AI の準備」をやり直すと、Wan や LTX などの動画モデルも使えるようになります。")
# 同じ場面で、準備済みの CPU 用の環境が既にあるときに、出力に出す文
FALLBACK_KEPT_LINE = ("NVIDIA の GPU は見つかりましたが、PyTorch から使えませんでした。"
                      "準備済みの CPU 用の環境があるので、作り直さずにそのまま使います。")
FALLBACK_REASON = "NVIDIA の GPU は見つかりましたが、PyTorch から使えなかったため、CPU 用の環境を作っていました。"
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


def failure_text(key, mode="gpu", fallback=False):
    """失敗の理由と次にすることを、画面に出す 2 行の日本語にする。

    mode は作っていた環境の種類。fallback は、GPU 用の確認が通らずに CPU 用を作っていたとき。
    """
    if key == "cancelled":
        reason, action = CANCELLED
    elif key == "unsupported":
        reason, action = UNSUPPORTED
    else:
        reason, action = (CPU_FAILURES.get(key) if mode == "cpu" else None) or FAILURES[key]
        if fallback:
            # GPU のある PC で CPU 用の失敗だけを見せると、なぜ CPU 用なのかが分からない
            reason = FALLBACK_REASON + reason
    return f"{reason}\n次にすること: {action}"


def done_text(mode="gpu", fallback=False):
    """準備が終わったときに画面に出す文。引数は failure_text と同じ。"""
    return DONE["fallback" if fallback else mode]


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


class _Reader:
    """url の中身を別のスレッドで読み、届いた順に渡す。

    渡す物は、最初に全体の大きさ（分からなければ 0）、続けて中身、最後に空の中身。読む途中の例外も、順に渡す。
    回線が切れずに止まると、読み込みは待ち時間（60 秒）が過ぎるまで戻らない。受け取る側が同じスレッドで読むと、
    その間は中止に気づけないので、読む所だけを分ける。ファイルには触らない（置き去りにされても、何も壊さない）。
    """

    def __init__(self, url):
        self._items = queue.Queue(maxsize=8)
        self._closed = threading.Event()
        self._response = None
        threading.Thread(target=self._read, args=(url,), daemon=True).start()

    def _read(self, url):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                self._response = response
                self._put(int(response.headers.get("Content-Length") or 0))
                chunk = True
                while chunk and not self._closed.is_set():
                    chunk = response.read(1 << 16)
                    self._put(chunk)
        except BaseException as error:
            self._put(error)

    def _put(self, item):
        # 受け取る側が先にやめていたら、渡さずに終える（いっぱいの列の前で、待ち続けない）
        while not self._closed.is_set():
            try:
                self._items.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def take(self, is_cancelled):
        """次の物が届くまで待って返す。待つ間に中止されたら Cancelled、読む側が失敗していたら、その例外を出す。"""
        while True:
            if is_cancelled():
                raise Cancelled()
            try:
                item = self._items.get(timeout=0.1)
            except queue.Empty:
                continue
            if isinstance(item, BaseException):
                raise item
            return item

    def close(self):
        """読むのをやめさせる。止まった読み込みの中にいるスレッドは、接続を閉じて起こす。"""
        self._closed.set()
        try:
            self._response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
        except (AttributeError, OSError, ValueError):
            pass  # まだつながっていないか、もう閉じている。読む側は、待ち時間が過ぎれば自分で終わる


def download(url, dest, on_progress, is_cancelled):
    """url を dest に保存する。進み具合を 0〜100 で渡し、中止されたら途中で止める。

    回線が止まっている間の中止でも、すぐに止まる（通信を読む所は _Reader が別のスレッドで受け持つ）。
    """
    part = dest.with_suffix(dest.suffix + ".part")
    reader = _Reader(url)
    try:
        total = reader.take(is_cancelled)
        with part.open("wb") as out:
            done = 0
            while True:
                chunk = reader.take(is_cancelled)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                on_progress(min(99, done * 100 // total) if total else -1)
    finally:
        reader.close()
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
    """AI 用の環境を作る手順を順に進める。画面とは切り離し、通知は関数で受け取る。

    NVIDIA の GPU があれば GPU 用（gpu-1.4）、無ければ CPU 用（cpu-1.4）を作る。
    GPU はあるが PyTorch から使えないときは、GPU 用の確認のあとに CPU 用を作る（fallback が True になる）。
    そのときに準備済みの CPU 用の環境があれば、作り直さずにそのまま使う。
    """

    def __init__(self, root, requirements, *, runner=None, fetch=download, windows=None):
        self.root = Path(root)
        self.mode = "gpu"  # run() が nvidia-smi の結果で決め直す
        self.fallback = False  # GPU 用の確認が通らず、CPU 用に切り替えたか
        self.uv_dir = self.root / "uv"
        self.requirements = Path(requirements)
        self.runner = runner or ProcessRunner()
        self.fetch = fetch
        self.windows = os.name == "nt" if windows is None else windows
        self.cancelled = False
        self.log = []

    @property
    def env(self):
        return self.root / (CPU_ENV_NAME if self.mode == "cpu" else ENV_NAME)

    @property
    def python(self):
        return self.env / ("Scripts/python.exe" if self.windows else "bin/python")

    @property
    def ready_marker(self):
        return self.env / "ready"

    def cancel(self):
        """今の準備を止める。準備（run）がまだ始まっていなければ、次に始まる準備を、何も進めずに終わらせる。"""
        self.cancelled = True
        cancel = getattr(self.runner, "cancel", None)
        if cancel:
            try:
                cancel()
            except Exception as error:
                # 止める処理の失敗で、中止の操作（中止・Esc・×）を途切れさせない。中止は覚えたままにするので、
                # 止められなかったコマンドが終わった所で、準備は止まる
                self.log.append(f"動いているコマンドを止められませんでした: {type(error).__name__}: {error}")

    def run(self, on_step=lambda index: None, on_line=lambda text: None, on_progress=lambda pct: None,
            on_mode=lambda mode: None):
        """全手順を進め、"ok" か失敗のキー（"cancelled"、手順のキー）を返す。

        on_mode には、作る環境の種類（"gpu"・"cpu"）が決まったときに知らせる。
        GPU 用の確認が通らずに CPU 用へ切り替えたときは、もう 1 回知らせ、手順 2（環境づくり）からやり直す
        （準備済みの CPU 用の環境があるときは、やり直さずに終える）。
        """
        def line(text):
            self.log.append(text)
            on_line(text)

        self.key = None
        self.log = []
        self.mode = "gpu"
        self.fallback = False

        def step(index):
            key, name = steps(self.mode)[index]
            self.key = key
            line(f"== {name} ==")
            on_step(index)
            on_progress(-1)

        try:
            if self.cancelled:
                # 始まる前に届いていた中止。ここで中止の印を消して進むと、中止したのに準備が進むので、
                # 何も始めずに終える（前に作った環境にも触らない）
                raise Cancelled()
            # やり直しが失敗・中止で終わったときに、前回の準備済みの印を残さない
            self.ready_marker.unlink(missing_ok=True)
            step(0)
            if self._try(["nvidia-smi", "-L"], line) != 0:
                self.mode = "cpu"
                self.ready_marker.unlink(missing_ok=True)  # ここから作り直す CPU 用の印も、同じ理由で消す
                line("NVIDIA の GPU が見つかりませんでした。CPU 用の環境を作ります。")
                line("CPU 用の環境では、立ち絵の待機・AI 作画・相談が使えます。Wan や LTX などの動画モデルは使えません。")
            on_mode(self.mode)
            step(1)
            use_py = self._try(["py", "-3.12", "-c", ""], line) == 0
            if use_py:
                line("Python 3.12 が見つかりました。これを使います。")
            else:
                line("Python 3.12 が見つかりません。uv で専用の Python 3.12 を入れます。")
                self._ensure_uv(line, on_progress)

            def build():
                """今の種類（self.mode）の環境を作り、動くと確かめられたら準備済みの印を書く。"""
                step(2)
                if use_py:
                    self._call(["py", "-3.12", "-m", "venv", str(self.env)], line)
                else:
                    self._call([str(self.uv_dir / "uv.exe"), "venv", "--seed", "--python", "3.12",
                                "--python-preference", "only-managed", "--allow-existing", str(self.env)], line)
                step(3)
                self._call([str(self.python), *PIP, *(CPU_TORCH if self.mode == "cpu" else TORCH)], line)
                step(4)
                self._call([str(self.python), *PIP, "-r", str(self.requirements)], line)
                step(5)
                self._call([str(self.python), "-c", CPU_CHECK if self.mode == "cpu" else CHECK], line)
                self.ready_marker.write_text("OK\n", encoding="ascii")

            try:
                build()
            except Failed as error:
                if self.mode != "gpu" or error.key != "check":
                    raise
                # GPU はあるが PyTorch から使えない（古いドライバーなど）。ここで止めると、準備のたびに
                # 同じ所で止まり、CPU で動く機能も使えないままになるので、CPU 用の環境まで作る
                self.fallback = True
                self.mode = "cpu"
                if self.ready_marker.is_file() and self.python.is_file():
                    # 準備済みの CPU 用の環境は、作り直さずにそのまま使う。作り直すと、その途中の中止や失敗で、
                    # それまで使えていた CPU の機能（立ち絵の待機・AI 作画・相談）まで使えなくなる
                    line(FALLBACK_KEPT_LINE)
                    on_mode(self.mode)
                else:
                    self.ready_marker.unlink(missing_ok=True)  # ここから作り直す CPU 用の印も、前回の物を残さない
                    for text in FALLBACK_LINES:
                        line(text)
                    on_mode(self.mode)
                    build()
            line(done_text(self.mode, self.fallback))
            return "ok"
        except Cancelled:
            line("中止しました。")
            return "cancelled"
        except Failed as error:
            name = dict(steps(self.mode)).get(error.key, error.key)
            line(f"「{name}」で止まりました。")
            return error.key
        except Exception as error:
            # 手順の外の失敗も、結果として返す。例外のまま抜けると、画面に結果が届かず、理由も出ない
            if self.cancelled:
                line("中止しました。")
                return "cancelled"
            self.log.append(traceback.format_exc())
            line(f"想定していないエラーで止まりました: {type(error).__name__}: {error}")
            return "error"
        finally:
            # 中止は、その 1 回の準備だけを止める。続けて呼ばれた準備は、初めから進む
            self.cancelled = False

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
        # urllib の失敗（URLError）も OSError。取得の途中で通信が切れたとき（IncompleteRead）は HTTPException
        except (OSError, zipfile.BadZipFile, http.client.HTTPException) as error:
            line(f"uv を取得できませんでした: {error}")
            raise Failed("python") from error
        on_progress(100)


class SetupThread(QThread):
    step = Signal(int)
    line = Signal(str)
    progress = Signal(int)
    mode = Signal(str)
    done = Signal(str)

    def __init__(self, setup, parent=None):
        super().__init__(parent)
        self.setup = setup

    def run(self):
        try:
            result = self.setup.run(self.step.emit, self.line.emit, self.progress.emit, self.mode.emit)
        except BaseException:
            # 結果を返さずに終わると、画面は結果を待ち続ける。どんな準備（setup）でも、結果を必ず返す。
            # SystemExit もここで受ける（スレッドの外へ出すと、準備の失敗でアプリごと終わる）
            cause = traceback.format_exc()
            try:
                self.setup.log.append(cause)
            except Exception:
                from . import debuglog
                debuglog.write("AI の準備: 例外", cause)  # 記録の入れ物を持たない準備でも、原因を残す
            result = "error"
        self.done.emit(result)


class GpuSetupDialog(QDialog):
    """AI の準備を進める画面。手順ごとの進み具合、出力の末尾、中止、失敗の理由を出す。"""

    finished_with = Signal(str)

    def __init__(self, parent=None, *, setup=None, autostart=True, done_note=""):
        """done_note は、準備が成功したときの文の最後に足す 1 文（閉じたあとに続く動きがある所から開くとき）。

        できた環境の種類（"gpu"・"cpu"）で文を変えるときは、種類を受け取って文を返す関数を渡す。"""
        super().__init__(parent)
        self.setWindowTitle("AI の準備  |  MovieMaker")
        self.resize(680, 600)
        self.done_note = done_note
        self._make_setup = (lambda: setup) if setup else self._default_setup
        self.thread = None
        self.result = None
        self._close_after = False
        self._closed = False
        self._current = -1

        root = QVBoxLayout(self)
        root.addWidget(QLabel("AI の準備", objectName="heading"))
        lead = QLabel("AI の機能（立ち絵の待機、AI 作画、相談、動画モデル）を動かす部品を入れます。"
                      "NVIDIA の GPU がある PC では GPU 用、無い PC では CPU 用の環境を作ります。"
                      "回線によって 10〜30 分かかります。終わるまでこの画面を開いたままにしてください。")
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
        # Enter で押される既定のボタンを「閉じる」にし、「中止」は Enter では押されないようにする。動いている間は
        # 「閉じる」を押せないので、Enter では何も起きない（前の窓を Enter で進めた人が続けて Enter を押しても、
        # 始まった準備を中止にしない）。終わったあとは、Enter で閉じられる
        self.cancel_button.setAutoDefault(False)
        self.close_button.setDefault(True)

        # 進み具合の分からない手順（pip など）は棒を往復させ、止まって見えないようにする
        self._pulse = QTimer(self, interval=60)
        self._pulse_at = 0
        self._pulse.timeout.connect(self._tick)
        if autostart:
            self.close_button.setEnabled(False)  # 始まるまでの一瞬に届いた Enter でも、閉じない
            QTimer.singleShot(0, self._autostart)

    @staticmethod
    def _default_setup():
        return GpuSetup(data_root(), requirements_file())

    def running(self):
        return self.thread is not None and self.thread.isRunning()

    def _autostart(self):
        # 開いた直後に閉じられた画面では始めない（見えない画面のまま、準備を動かさない）
        if not self._closed:
            self.start()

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
        self._on_mode("gpu")
        self._current = -1
        if not available() and self._make_setup == self._default_setup:
            self._finish("unsupported")
            return
        self.setup = self._make_setup()
        # 前の回が終わったあとに届いた中止を、この回に持ち越さない。消すのはスレッドを始める前だけにする
        # （始めたあとに届いた中止は、準備が入口で見て、何も始めずに終わる）
        self.setup.cancelled = False
        self.thread = SetupThread(self.setup, self)
        self.thread.step.connect(self._on_step)
        self.thread.line.connect(self.output.appendPlainText)
        self.thread.progress.connect(self._on_progress)
        self.thread.mode.connect(self._on_mode)
        self.thread.done.connect(self._finish)
        self.thread.finished.connect(self._thread_ended)
        self.thread.start()

    def cancel(self):
        if self.running():
            self.cancel_button.setEnabled(False)
            self.message.setText("中止しています…")
            self.setup.cancel()

    def _on_step(self, index):
        if index <= self._current:
            # CPU 用を作り直すために手順が戻ったときは、戻った先から後ろを、まだの表示に戻す
            for mark, bar in zip(self.marks[index:], self.bars[index:]):
                mark.setText("○")
                bar.setValue(0)
        elif 0 <= self._current < len(self.bars):
            self.marks[self._current].setText("✓")
            self.bars[self._current].setValue(100)
        self._current = index
        self.marks[index].setText("▶")

    def _on_mode(self, mode):
        """作る環境の種類が決まったら、手順の名前をその種類の物にする。"""
        for row, (_, name) in enumerate(steps(mode)):
            self.names[row].setText(f"{row + 1}. {name}")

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
        try:
            if self.thread is not None:
                self.thread.wait()
                self._record(result)
            self._show_result(result)
        except Exception:
            # 文を組み立てられないとき（決まった結果のどれでもない、など）は、想定していないエラーの文を出す
            debuglog.write("AI の準備: 終わりの表示を組み立てられませんでした", traceback.format_exc())
            self.message.setText(f"{failure_text('error')}\n詳しい記録: {debuglog.log_file()}")
            self.retry_button.setVisible(True)
        finally:
            # ボタンの切り替えと終わりの知らせは、上で何が起きても必ず通す。通らないと、終わった画面に
            # 「閉じる」が出ず、閉じるのを待っている呼び出し側にも、終わったことが届かない
            self.cancel_button.setEnabled(False)
            self.close_button.setEnabled(True)
            self.finished_with.emit(result)
            if self._close_after:
                self.close()

    def _record(self, result):
        """準備の出力を、記録のファイルに残す。書けなくても、画面の終わり方は変えない（成功を、失敗の文にしない）。"""
        from . import debuglog
        try:
            # 差し替えた準備は、記録の入れ物（log）を持たないことも、文字列でない行を入れることもある
            lines = getattr(self.setup, "log", ())
            debuglog.write(f"AI の準備: {result}", "\n".join(str(line) for line in lines))
        except Exception:
            debuglog.write("AI の準備: 記録を書けませんでした", traceback.format_exc())

    def _show_result(self, result):
        """手順の印と文を、その結果の物にする。"""
        from . import debuglog
        setup = getattr(self, "setup", None)
        mode, fallback = getattr(setup, "mode", "gpu"), getattr(setup, "fallback", False)
        if result == "ok":
            for mark, bar in zip(self.marks, self.bars):
                mark.setText("✓")
                bar.setValue(100)
            note = self.done_note(mode) if callable(self.done_note) else self.done_note
            self.message.setText(done_text(mode, fallback) + ("\n" + note if note else ""))
        else:
            if 0 <= self._current < len(self.marks):
                self.marks[self._current].setText("×")
            log = debuglog.log_file()
            self.message.setText(f"{failure_text(result, mode, fallback)}\n詳しい記録: {log}")
            self.retry_button.setVisible(result != "unsupported")

    def _thread_ended(self):
        """結果を返さずに終わった準備を、失敗として終える（結果を待ち続けて、画面を閉じられなくしない）。

        結果（done）は、スレッドの終わり（finished）より先に届く。終わりが届いても結果が無いなら、もう届かない。
        """
        if self.sender() is self.thread and self.result is None:
            log = getattr(self.setup, "log", None)
            if isinstance(log, list):
                log.append("準備のスレッドが、結果を返さずに終わりました。")  # 記録から、終わり方を追えるように
            self._finish("error")

    def _cancel_before_closing(self):
        """結果がまだ届いていない間に閉じようとされたら、閉じるのを結果が届くまで待たせる。待たせたら True。

        動いている途中なら、止めてから閉じる（入れかけのまま裏に残さない）。スレッドが終わった直後で、
        結果が画面に届く前なら、届くのを待つ（成功した準備を、終わらなかった扱いにしない）。
        """
        if self.thread is None or self.result is not None:
            return False
        self._close_after = True
        self.cancel()  # 動いている間だけ効く
        return True

    def closeEvent(self, event):
        if self._cancel_before_closing():
            event.ignore()
            return
        super().closeEvent(event)

    def reject(self):
        # Esc も「閉じる」と同じ扱いにする（画面だけ消えて、準備が裏で動き続けないように）
        if not self._cancel_before_closing():
            super().reject()

    def done(self, code):
        self._closed = True  # 閉じたあとに、自動の開始（_autostart）を動かさないための印
        super().done(code)
