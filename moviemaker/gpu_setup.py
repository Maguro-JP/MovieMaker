"""AI の準備（AI 用の Python 環境づくり）を、アプリの中で進める。

これまでは Setup-GPU.cmd を別の黒い窓で開いていたため、英語の出力しか出ず、
失敗しても何をすればよいかが分からなかった。ここでは同じ手順をアプリの中で動かし、
手順ごとの進み具合、出力の末尾、失敗の理由と次にすることを日本語で出す。

手順:
  1. nvidia-smi で NVIDIA の GPU を確かめる。見つからないときと、入れる PyTorch が支えない世代かドライバーだと
     言い切れるときは、CPU 用の環境を作る（GPU 用の数 GB を取得してから、使えないと伝えない）
     （立ち絵の待機、AI 作画、相談は CPU でも動くため、GPU の無い PC でも準備できるようにする）
     nvidia-smi が失敗しても、準備済みの GPU 用の環境で GPU の計算が通るときは、GPU 用のまま進める
  2. アプリに同梱の一式（bundled_ai）があれば、GPU 用は、CUDA 版の PyTorch だけを取得して gpu-parts に入れ、6 へ進む。
     動かすときは、一式の Python に gpu-parts を先に読ませる。環境づくりと、ほかの部品の取得は通らない（止まり得る段を減らす）。
     GPU が無いか使えないときは、一式が CPU の作成をそのまま受け持つので、動くかだけを確かめる。
     前の版で作った gpu-1.4 が動くなら、準備済みの印が無くても、そのまま使い続ける。動かないときは、中に残っている
     CUDA 版の PyTorch を gpu-parts へ移し、取得しない。移せないときだけ取得する。
     一式が無いとき（ソースからの起動など）と、壊れているときは、下の 3 から 5 で環境を作る。
     そのために uv（1 つの exe）を取得する。PC に入っている Python は使わない。ストア版は書き込み先が別の場所へ回され、
     32 ビット版や ARM 版には PyTorch が無く、あとから消されることもあるため
  3. 専用の環境（venv）を作る。GPU 用は gpu-1.4、CPU 用は cpu-1.4。uv のときは、専用の Python 3.12（python フォルダー）も入れる
  4. PyTorch を入れる（GPU 用は CUDA 12.8 版、CPU 用は CPU 版）
  5. requirements-ai.txt の部品を入れ、Visual C++ の DLL を専用の Python の隣へ置く
     （PyTorch と ONNX Runtime は、この DLL を自分では持っていない）
  6. 動くかを確かめ、通ったときだけ準備済みの印（ready）を書く
     GPU はあるのに PyTorch から使えないとき（6 だけが通らないとき）は、続けて CPU 用の環境を作る
     （CPU で動く機能まで使えないままにしない）。準備済みの CPU 用の環境があれば、作り直さずに使う

スタートメニューの「MovieMaker GPU Setup」も、この画面を開く（MovieMaker.exe --ai-setup）。
Setup-GPU.cmd（GPU 用だけを作る）は、アプリを通さずに環境を作りたい開発者のために残す。
やり直しでは、使えていた環境と取得済みの部品を失わせない。環境を消して 1 回だけ作り直すのは、環境そのものが
壊れている証拠（動かない Python、欠けた部品）があるときだけにする。手を付ける前に止まった環境は、準備済みに戻す。
回線が切れたときは、少し待って続きから試す。それでもつながらないときは、Windows に聞いた中継サーバーと、Windows の証明書で
試す（_other_way）。止まったときは、コマンドの出力から原因を見分ける（CAUSES）。
コマンドの実行（runner）とファイルの取得（download）は差し替えられ、Windows 以外でも試験できる。
"""
import base64
import csv
import filecmp
import functools
import hashlib
import http.client
import os
import platform
import queue
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import zipfile
import zlib
from contextlib import contextmanager
from pathlib import Path

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (QApplication, QDialog, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar,
                               QPushButton, QVBoxLayout)

from . import bundled_ai, net_route
from .ai_parts import CPU_CHECK, CPU_TORCH, IMPORTS, PIP, PYTHON, RUNTIME_DLLS, TORCH, beside_command, isolated_env
from .disposal import own_work
from .window_fit import keep_inside

# 環境の名前は ai_movie.AI_ENVS（ai_python() が探す場所）と同じにする
ENV_NAME = "gpu-1.4"      # NVIDIA の GPU がある PC の環境
CPU_ENV_NAME = "cpu-1.4"  # NVIDIA の GPU が無い PC の環境
# 環境に入った TORCH の、入れた記録のフォルダーの名前
TORCH_INFO = f"{TORCH[0].replace('==', '-')}+{TORCH[-1].rpartition('/')[2]}.dist-info"
# ai_parts の TORCH と CPU_TORCH の版の、Windows の Python 3.12 用のファイルの大きさ（配布元の値）。取得する大きさと、展開したあとの大きさ。
# ほかの部品は、入れるときに合う版が決まるので、取得する大きさは書けない
TORCH_SIZES = {"gpu": (3_461_384_651, 7_387_551_278), "cpu": (619_352_539, 3_145_679_901)}
# PyTorch のほかに要る空き。2026-12-23 に入る版では、部品の取得 0.19 GB（作業用と控えの 2 か所）、展開 0.59 GB、
# Python が作る .pyc 0.18 GB、専用の Python と uv 0.15 GB の、合わせて約 1.3 GB
OTHER_SPACE = 1_300_000_000
# 同梱の一式に GPU 用の PyTorch だけを足すときの、PyTorch のほかに要る空き（読み込みで Python が作る .pyc など）
BESIDE_SPACE = 200_000_000
UV_URL = "https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip"
UV_VERSION = UV_URL.split("/download/")[1].split("/")[0]
# PyTorch の wheel がある 64 ビット版（x64）を名指しする。ARM の PC でも、x64 版は変換して動く
MANAGED_PYTHON = "cpython-3.12-windows-x86_64-none"
# 回線の切断とファイルの使用中は、待てば直ることが多い。もう一度試す前に待つ秒数（この数だけやり直す）
RETRY_WAITS = (5, 20)
# 確かめるだけのコマンドを待つ長さ（秒）。ドライバーが固まると、nvidia-smi も GPU の計算も、答えを返さずに待ち続ける。
# 部品の確認は、初めて読み込むときに、遅いディスクとセキュリティーソフトの検査で数分かかるので、その倍ほど待つ。
# 取得のコマンドには付けない（回線が遅いと何時間もかかり、止まっているのか進んでいるのかを、時間では見分けられない）
DRIVER_LIMIT, QUICK_LIMIT, CHECK_LIMIT = 60, 300, 600
NOTICE = 30  # 確かめるだけのコマンドが答えない間、まだ待っていることを画面に出す間隔（秒）
GRACE = 5  # コマンドが終わったか、止めたあとに、残りの出力を待つ秒数
TIMED_OUT = 0xC00000B5  # 待つ長さを過ぎて止めたときの終了コード（Windows の STATUS_IO_TIMEOUT）
LOCK_NAME = "setup.lock"  # 準備が動いている間だけ、OS の印（ロック）を付けておくファイル
# 支えない世代の GPU でも、2 つの問い合わせは True になる（BF16 は、値を置けるかだけを見る）。計算を 1 回通して確かめる
CHECK = (IMPORTS + "; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); "
         "x = torch.ones(8, 8, device='cuda', dtype=torch.bfloat16); assert float((x @ x).sum()) == 512.0")


def _span(seconds):
    """秒数を、画面に出す長さにする（90 なら「1 分 30 秒」）。"""
    minutes, rest = divmod(int(seconds), 60)
    return " ".join(([f"{minutes} 分"] if minutes else []) + ([f"{rest} 秒"] if rest or not minutes else []))


def torch_bytes(mode, beside=False):
    """（PyTorch を取得する大きさ, ほかの部品も入れて、入れる間に要る空き）。beside は、同梱の一式に PyTorch だけを足すとき。pip は、取得した物を作業用と控えの 2 か所に置いてから展開する。"""
    wheel, unpacked = TORCH_SIZES[mode]
    return wheel, wheel * 2 + unpacked + (BESIDE_SPACE if beside else OTHER_SPACE)


def _space_text(mode):
    return f"{-(-torch_bytes(mode)[1] // 10 ** 9)} GB 以上"


# 画面に出す手順の名前（キー, 表示名）。GPU 用の並び
STEPS = (
    ("gpu", "NVIDIA の GPU を確かめる"),
    ("python", "Python 3.12 を用意する"),
    ("venv", "専用の環境を作る"),
    ("torch", "PyTorch を入れる（約 3.5 GB）"),
    ("libs", "動画づくりの部品を入れる"),
    ("check", "GPU で動くか確かめる"),
)
ALL_ROWS = tuple(range(len(STEPS)))
CHECK_ROWS, BESIDE_ROWS = (0, 5), (0, 3, 5)  # 同梱の一式があるときに通る手順。確かめるだけのときと、GPU 用の PyTorch を足すとき
# CPU 用の環境を作るときに名前が変わる手順
CPU_STEP_NAMES = {"torch": "PyTorch（CPU 版）を入れる（約 0.6 GB）", "check": "動くか確かめる"}


def steps(mode="gpu"):
    """その種類（"gpu"・"cpu"）の環境を作るときの手順（キー, 表示名）。"""
    if mode == "cpu":
        return tuple((key, CPU_STEP_NAMES.get(key, name)) for key, name in STEPS)
    return STEPS


_NO_TUNNEL = "tunnel error: failed to create underlying connection"
# 出力から見分けられる原因。（キー, 出力の中の印, 理由, 次にすること）。同じ行に印が 2 つあるときは、上の物を採る。
# Windows のエラーの文は、表示の言語で変わるので、番号で見分ける
_CAUSES = (
    ("disk", r"Errno 28\b|(WinError|os error) (112|39)\b|No space left|not enough space",
     "ディスクの空きが足りません。", "要らないファイルを消して空きを増やしてから、もう一度試してください。"),
    ("longpath", r"(WinError|os error) 206\b|Long Path support",
     "ファイルの場所の名前が長すぎて、書き込めませんでした。",
     "Microsoft の説明（https://learn.microsoft.com/ja-jp/windows/win32/fileio/maximum-file-path-limitation）の"
     "手順で「長いパス」を有効にして PC を再起動してから、もう一度試してください。"),
    # DLL の読み込みの失敗（DLL load failed）には番号が付かないので、日本語と英語の文でも見分ける
    ("blocked", r"(WinError|os error) (225|226|577|1260|4551)\b|Application Control policy|アプリケーション制御ポリシー|"
                r"ウイルスまたは望ましくない|contains a virus|グループ ?ポリシーによ(って|り)ブロック|blocked by group policy",
     "Windows かセキュリティーソフトが、AI を動かす部品を止めました。",
     "Windows セキュリティの「保護の履歴」か、お使いのセキュリティーソフトの記録で、止められた物を許可してから、もう一度試してください。"),
    ("removed", None, "入れたばかりの部品が、消えています。セキュリティーソフトが、消すか隔離したようです。",
     "Windows セキュリティの「保護の履歴」か、お使いのセキュリティーソフトの記録で、止められた物を元に戻して許可してから、もう一度試してください。"),
    ("drive", r"(WinError|os error) (23|483|1117|1392|1393)\b",
     "ディスクの一部を、読み書きできませんでした。",
     "エクスプローラーでドライブ（ふつうは C）を右クリックし、「プロパティ」→「ツール」→「チェック」で直してから、もう一度試してください。"),
    # GPU の側の原因（GPU_SIDE）。video_preflight.gpu_blocked が、取得の前に見分けた物も、この文で伝える
    ("old_driver", r"driver on your system is too old|driver version is insufficient",
     "GPU のドライバーが古すぎます。",
     "NVIDIA のドライバーのページ（https://www.nvidia.com/ja-jp/drivers/）からドライバーを最新にして PC を再起動してから、もう一度試してください。"),
    ("gpu_model", r"no kernel image is available",
     "この GPU の世代は、AI を動かす部品（PyTorch）が対応していません。",
     "GeForce では GTX 10 シリーズから RTX 50 シリーズまでの、BF16 に対応した GPU の PC で使ってください。"),
    # 計算の途中の不足は「CUDA out of memory」、GPU を使い始める所の不足は「CUDA error: out of memory」と出る
    ("gpu_memory", r"OutOfMemoryError|CUDA (error: )?out of memory|CUBLAS_STATUS_ALLOC_FAILED",
     "GPU のメモリーが足りませんでした。",
     "ゲームや動画の編集など、GPU を使っているほかのソフトを閉じてから、もう一度試してください。"),
    ("memory", r"(WinError|os error) (8|14|1455)\b|^MemoryError|ページング ?ファイルが小さ|paging file is too small",
     "メモリーが足りず、部品を読み込めませんでした。",
     "ほかのソフトを閉じるか、PC を再起動してから、もう一度試してください。"),
    ("dll", r"(WinError|os error) (126|127)\b|DLL load failed|Error loading \".*\.dll\"",
     "部品が使う Windows の DLL を読み込めませんでした。",
     "Microsoft の Visual C++ 再頒布可能パッケージ（https://aka.ms/vs/17/release/vc_redist.x64.exe）を入れてから、もう一度試してください。"),
    ("tls", r"CERTIFICATE_VERIFY_FAILED|certificate verify failed|invalid peer certificate|UnknownIssuer",
     "通信の相手の証明書を確かめられませんでした。",
     "PC の日付と時刻が合っているかを確かめ、セキュリティーソフトの「暗号化された通信の検査」を止めてから、もう一度試してください。"),
    # ログインの要る中継サーバーか、動いていない中継サーバー。回線の切断と同じ案内では、どこを直せばよいかが分からない
    ("proxy", r"Tunnel connection failed: 407|407 Proxy Authentication|proxy authorization required|Cannot connect to proxy|"
              + _NO_TUNNEL,
     "インターネットとの間にある中継サーバー（プロキシ）を通れませんでした。",
     "会社や学校の PC では、別の回線（スマートフォンのテザリングなど）に替えてから、もう一度試してください。"
     "自分の PC では、Windows の「設定」→「ネットワークとインターネット」→「プロキシ」で、使っていないプロキシをオフにしてください。"),
    # つながった先が、部品の代わりに断りの答え（403 など）やログイン画面を返したとき。待っても直らない
    ("source", r"HTTP error 4(01|03|07|51)\b|status client error \(4(01|03|07|51)\b|"
               r"No matching distribution found|Could not find a version that satisfies",
     "部品の取得先から、部品を受け取れませんでした。回線のログインが済んでいないか、取得先への通信が止められているようです。",
     "公衆 Wi-Fi ではブラウザーでログインを済ませ、会社や学校の回線では別の回線に替えてから、もう一度試してください。"
     "取得先が一時的に止まっていることもあるので、そのときは時間を置いて試してください。"),
    ("network", r"ConnectionError|NewConnectionError|ProtocolError|Connection ?(broken|reset|aborted|refused)|Max retries|"
                r"timed out|TimeoutError|IncompleteRead|BadStatusLine|getaddrinfo|dns error|error sending request|"
                r"SSLError|SSLEOFError|(WinError|os error|Errno) (10[05]\d\d|110[01]\d)\b|HTTP error [45]\d\d|"
                r"status (client|server) error|DO NOT MATCH THE HASHES|incomplete-download|BadZipFile",
     "インターネットから取得している途中で、通信が切れました。",
     "インターネットにつながっているかを確かめて、もう一度試してください。取得し終えた分は使い回します。"),
    ("busy", r"(WinError|os error) (5|32|33|1224)\b|Errno 13\b|PermissionError",
     "ファイルがほかのソフトに使われているか、書き込みを止められています。",
     "PC を再起動してから、もう一度試してください。"),
    ("stuck", None, "長い時間待っても、確認の答えが返りませんでした。",
     "動いているほかのソフトを終え、PC を再起動してから、もう一度試してください。"),
    ("crash", None, "部品が、読み込みの途中で異常終了しました。",
     "Windows Update で Windows を最新にして PC を再起動してから、もう一度試してください。"),
    ("cpu", None, "この PC の CPU では、AI を動かす部品を使えません。",
     "もっと新しい CPU の PC で使ってください。AI を使わない編集は、この PC でもできます。"),
)
GPU_SIDE = ("old_driver", "gpu_model")
CAUSES = {key: (reason, action) for key, _, reason, action in _CAUSES}
_MARKS = tuple((key, re.compile(mark, re.IGNORECASE)) for key, mark, _, _ in _CAUSES if mark)
# 何も出さずに終わるときの終了コード（Windows の NTSTATUS）
_EXIT_CODES = {0xC0000135: "dll", 0xC0000139: "dll", 0xC0000005: "crash", 0xC0000409: "crash", 0xC000001D: "cpu",
               TIMED_OUT: "stuck"}
_ERROR_LINE = re.compile(r"^\s*(error\b|fatal\b|\w*(Error|Exception)\b|起動できませんでした)|error:", re.IGNORECASE)
_WARNING_LINE = re.compile(r"^\s*warn(ing)?\b", re.IGNORECASE)
# 理由まで書いてあるエラーの行（例外の名前か、エラーの番号がある）
_REASON = re.compile(r"\w(Error|Exception)\b|Errno|os error")
# pip は、取得先に断られても、つながらなくても、最後はこの行で終わる
_NOTHING_FOUND = re.compile(r"No matching distribution found|Could not find a version that satisfies")
# 環境の外に原因があるときは、環境を作り直しても直らない。消すと、入れ終わった部品まで失う
_OUTSIDE = frozenset(CAUSES) - {"dll", "crash"}
# 入れたばかりのファイルが、入れる途中で無くなったエラーの行
_VANISHED = re.compile(r"(Errno 2|WinError [23])\].*(site-packages|gpu-parts|pip-(unpack|install|ephem|target))")
# 環境の中の部品が欠けているか、壊れていると言い切れるエラーの行
_BROKEN = re.compile(r"ModuleNotFoundError|No module named|cannot import name|\bSyntaxError|null bytes|bad marshal data|"
                     r"(WinError|os error) 193\b|no RECORD file|Errno 2\].*site-packages")
# 部品は読めたうえで、GPU やドライバーの側が断ったエラーの行（AssertionError は、CHECK の最後の確認）
_GPU_REFUSED = re.compile(r"^AssertionError|CUDA|cuDNN|NVIDIA|driver", re.IGNORECASE)


# つなぎ方を替えれば通ることがある失敗（GpuSetup._other_way）
_LINE = ("network", "proxy")
# pip が、切れた取得を続きから取り直すときの行。1 つ目は、取得し終えた量
_RESUMING = re.compile(r"Attempting to resume incomplete download \(([^/]+)/")
STALLED = 5  # 1 バイトも進まない取り直しを、続けて何回まで待つか。1 回に約 1 分かかる
_CERTIFICATES, _PROXIES = net_route.CERTIFICATES, net_route.PROXIES
_PIP_HOST = "files.pythonhosted.org"  # Windows に、つなぎ方を聞く宛先（部品の取得先）


def proxy_script():
    """Windows の設定の「自動構成スクリプト」のアドレス。無ければ空。"""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings") as key:
            return str(winreg.QueryValueEx(key, "AutoConfigURL")[0] or "")
    except (ImportError, OSError):
        return ""


def _discard(folder):
    """作業用のフォルダーを消す。使用中で消せない物は、残したまま進む（次の準備の初めにも消す）。"""
    try:
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
    except OSError:
        pass


def keep_awake(on):
    """準備の間、放っておいた PC を眠らせない。眠ると、数 GB の取得が切れ、朝になっても終わっていない。画面は消えてよい。"""
    if os.name == "nt":
        import ctypes
        # ES_CONTINUOUS | ES_SYSTEM_REQUIRED。この設定は、頼んだスレッドが終わっても外れる
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001 if on else 0x80000000))


def awake_while(run):
    """長くかかるスレッドの run に付ける。動いている間だけ、PC を眠らせない。失敗で終わっても、眠れるように戻す。"""
    @functools.wraps(run)
    def wrapped(self):
        keep_awake(True)
        try:
            run(self)
        finally:
            keep_awake(False)
    return wrapped


def find_cause(lines, code):
    """失敗したコマンドの出力と終了コードから、CAUSES のキーを返す。見分けられないときは None。

    最後に出た物を採るので、終わりから読む。警告は、立ち直ったあとの別の失敗を通信のせいにしないように、
    止まる直前まで続いていて、エラーの行に理由が書かれていないときだけ使う。
    """
    if code & 0xFFFFFFFF in _EXIT_CODES:
        return _EXIT_CODES[code & 0xFFFFFFFF]
    at_end, explained, nothing_found = True, False, False
    for text in reversed(lines):
        warning = bool(_WARNING_LINE.match(text))
        if warning and (explained or not at_end):
            continue
        if _NOTHING_FOUND.search(text):
            nothing_found = True
            continue
        key = next((key for key, mark in _MARKS if mark.search(text)), None)
        if key:
            # uv は、中継サーバーにつながらなかったことを先に書き、回線の番号を最後に書く
            return "proxy" if key == "network" and any(_NO_TUNNEL in str(shown) for shown in lines[-6:]) else key
        if not warning:
            explained = explained or bool(_REASON.search(text))
            at_end = at_end and (not text.strip() or bool(_ERROR_LINE.search(text)))
        if nothing_found and not at_end:
            break
    return "source" if nothing_found else None


def last_error(lines):
    """出力の中の、最後のエラーの行。無ければ空。"""
    return next((text.strip()[:400] for text in reversed(lines)
                 if _ERROR_LINE.search(text) and not _WARNING_LINE.match(text)), "")


def _stated(cause, lines):
    """画面に渡す原因。取得先が断ったときは、何を取れなかったかが分かるように、その行を渡す。"""
    if cause == "source":
        mark = dict(_MARKS)["source"]
        return next(text.strip()[:400] for text in reversed(lines) if mark.search(text))
    return cause or last_error(lines)


def _known(cause):
    """原因（CAUSES のキーか、エラーの行）を、CAUSES のキーにする。見分けられなければ None。"""
    return cause if cause in CAUSES else find_cause([cause], 0) if cause else None


HIDDEN = "（伏せました）"


def redact(text):
    """記録から、個人の名前になる物（ユーザーのフォルダー名、ユーザー名、PC の名前、通信の認証情報）を伏せる。"""
    names = {os.environ.get(key, "") for key in ("USERNAME", "COMPUTERNAME", "USER")}
    names.add(re.split(r"[\\/]", os.environ.get("USERPROFILE", "").rstrip("\\/"))[-1])
    for name in sorted(names, key=len, reverse=True):
        if len(name) > 2:  # 1〜2 文字の名前を文の中で探すと、関係の無い語まで伏せる。下のフォルダー名では伏せる
            text = re.sub(re.escape(name), lambda _: HIDDEN, text, flags=re.IGNORECASE)
    text = re.sub(r"((?:[\\/]|^)(?:Users|home)[\\/]+)[^\\/\"'<>|:*?\r\n]+", lambda found: found[1] + HIDDEN, text,
                  flags=re.IGNORECASE | re.MULTILINE)
    return re.sub(r"(://)[^/@\s]+@", lambda found: found[1] + HIDDEN + "@", text)


def report_text(result, lines, folder=None):
    """止まった準備の記録を、人に渡せる形（名前を伏せ、PC の様子を頭に付けた文）にする。"""
    from . import __version__
    head = [f"MovieMaker {__version__} / {platform.platform()} / {platform.machine()}", f"結果: {result}"]
    try:
        head.append(f"空き: {shutil.disk_usage(folder).free / 1e9:.1f} GB")
    except (OSError, TypeError):
        pass  # 空きを読めない場所でも、記録は渡せるようにする
    return redact("\n".join([*head, "", *map(str, lines)]))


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
            "MiniMax H3 や Wan 2.2 A14B などの動画モデルは、NVIDIA の GPU がある PC で使えます。"),
    "fallback": ("AI の準備が終わりました（CPU 用）。{reason}"
                 "今は、CPU で動く立ち絵の待機・AI 作画・相談が使えます。{action}"),
}
FALLBACK_REASON = "NVIDIA の GPU は見つかりましたが、PyTorch から使えなかったため、CPU 用の環境を作っていました。"
# やり直しが止まっても、前の環境を使い続けられるときに、失敗の文に足す
KEPT = "前に準備した環境は、そのまま使えます。"


# GPU 用の準備が止まっても、同梱の一式で CPU の作成ができるときに、失敗の文に足す
BUNDLED_KEPT = "AI 作画・立ち絵の待機・相談は、アプリに同梱の部品で、このまま使えます。"


# GPU はあるのに使えず、CPU 用の環境を使うことにした理由（GpuSetup.fallback）を残す、CPU 用の環境の中のファイルの名前。
# 準備の画面を閉じたあとも、「はじめに」で、GPU を使うためにすることを伝えるための物
GPU_UNUSED = "gpu-unused.txt"
# GPU があるかを見ずに CPU 用を作ったことの印。GPU の要る生成モデルを選んだときに、GPU 用の準備を案内できるようにする
GPU_UNTRIED = "gpu-untried.txt"
_REFUSED = "refused"  # fallback が True（GPU の側が断った）のときに書く語


def gpu_unused(env):
    """CPU 用の環境 env に残した、GPU を使えなかった理由（値は GpuSetup.fallback）。残っていなければ空。"""
    try:
        cause = (Path(env) / GPU_UNUSED).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""
    return True if cause == _REFUSED else cause


def fallback_text(fallback):
    """GPU 用の確認が通らず、CPU 用に移った理由と、GPU を使うためにすること。

    ドライバーを勧めるのは、GPU の側が断ったとき（fallback が True）だけにする。DLL やメモリーで落ちたときに勧めると、
    関係の無い更新をさせて、直らないままになる。
    """
    if fallback is True:
        return ("NVIDIA の GPU は見つかりましたが、PyTorch から使えませんでした。",
                "GPU のドライバーを最新にしてから「AI の準備」をやり直すと、MiniMax H3 や Wan 2.2 A14B などの動画モデルも使えるようになります"
                "（BF16 に対応した NVIDIA の GPU が要ります）。")
    if fallback in GPU_SIDE:
        cause, action = CAUSES[fallback]
        if fallback == "gpu_model":  # この PC で直せることは無いので、やり直しを勧めない
            return "NVIDIA の GPU は見つかりましたが、使えません。" + cause, "MiniMax H3 や Wan 2.2 A14B などの動画モデルは、" + action
        return ("NVIDIA の GPU は見つかりましたが、使えません。" + cause,
                "GPU も使うには、" + action.replace("もう一度試してください", "「AI の準備」をやり直してください"))
    reason = "NVIDIA の GPU は見つかりましたが、GPU 用の確認が途中で止まりました。"
    if fallback in CAUSES:
        cause, action = CAUSES[fallback]
        return (reason + cause, "GPU も使うには、次のことをしてください: "
                + action.replace("もう一度試してください", "「AI の準備」をやり直してください"))
    return (f"{reason}最後のエラーは「{fallback}」です。",
            "GPU も使うには、「AI の準備」をやり直してください。"
            "直らないときは、「ヘルプ」→「ログのディレクトリを開く」の記録に、止まるまでの出力が残っています。")


RUNNING = ("AI の準備が、MovieMaker の別の画面で、もう進んでいます。同時に進めると部品が壊れるので、こちらでは始めませんでした。",
           "別の画面の準備が終わるのを待ってから、もう一度試してください。"
           "別の画面が見当たらないときは、PC を再起動してから、もう一度試してください。")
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
    """手順の失敗。cause は CAUSES のキー、見分けられなければ最後のエラーの行、それも無ければ空。"""

    def __init__(self, key, cause=""):
        super().__init__(key, cause)
        self.key, self.cause = key, cause

    @property
    def result(self):
        return f"{self.key}:{self.cause}" if self.cause else self.key


def failure_text(result, mode="gpu", fallback=False):
    """失敗の理由と次にすることを、画面に出す日本語にする。

    result は、手順のキーか、「手順のキー:原因」。原因が CAUSES に無いときは、最後のエラーの行として、そのまま見せる。
    mode は作っていた環境の種類。fallback は、GPU 用の確認が通らずに CPU 用を作っていたとき（値は GpuSetup.fallback）。
    """
    key, _, cause = result.partition(":")
    if key == "cancelled":
        reason, action = CANCELLED
    elif key == "unsupported":
        reason, action = UNSUPPORTED
    elif key == "running":
        reason, action = RUNNING
    else:
        reason, action = (CPU_FAILURES.get(key) if mode == "cpu" else None) or FAILURES[key]
        if fallback:
            # GPU のある PC で CPU 用の失敗だけを見せると、なぜ CPU 用なのかが分からない
            reason = (FALLBACK_REASON if fallback is True else
                      fallback_text(fallback)[0] + "続けて、CPU 用の環境を作っていました。") + reason
        if cause in CAUSES:
            reason, action = reason + CAUSES[cause][0], CAUSES[cause][1]
        elif cause:
            # 分からない原因を、決まった案内（接続や空き）のせいにしない
            known = _known(cause)
            reason += (CAUSES[known][0] if known else "") + f"\n最後のエラー: {cause}"
            action = CAUSES[known][1] if known else "もう一度試してください。直らないときは、下の「詳しい記録」に、止まるまでの出力が残っています。"
    return f"{reason}\n次にすること: {action}"


def done_text(mode="gpu", fallback=False):
    """準備が終わったときに画面に出す文。引数は failure_text と同じ。"""
    if fallback:
        reason, action = fallback_text(fallback)
        return DONE["fallback"].format(reason=reason, action=action)
    return DONE[mode]


class ProcessRunner:
    """コマンドを黒い窓を出さずに動かし、出力を 1 行ずつ渡す。cancel() で動いているコマンドを止める。"""

    STOP = object()  # 出力を受け取る関数がこれを返すと、コマンドを止める
    settings = {}  # コマンドに足して渡す環境変数（GpuSetup が決める）。None は、その変数を渡さない
    limit = None  # 次に動かすコマンドを待つ秒数（GpuSetup が決める）。None なら、終わるまで待つ
    waiting = None  # limit のあるコマンドを待つ間、NOTICE 秒ごとに、過ぎた秒数を渡す関数（GpuSetup が決める）

    def __init__(self):
        self._process = None
        self._lock = threading.Lock()
        self._cancelled = False

    def __call__(self, command, on_line):
        from .ai_movie import external_launch, without_bundle_paths
        env = {**isolated_env(without_bundle_paths(dict(os.environ))), **self.settings}
        env = {name: value for name, value in env.items() if value is not None}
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
        code = self._follow(self._process, on_line)
        with self._lock:
            self._process = None
        return code

    def _follow(self, process, on_line):
        """出力を渡しながら、終わりを待つ。

        読む所は別のスレッドに分ける。固まったドライバーを待つコマンドは、出力も終わりも返さないので、
        同じスレッドで読むと、待つ長さも中止も見られない。終わったコマンドの子が出力の口を持ったまま残ったときも、
        待ち続けない。書き込みをするコマンド（limit が無い物）は、中止のあとも、本当に終わるまで待つ。
        """
        lines, limit = queue.SimpleQueue(), self.limit

        def read():
            with process.stdout as out:
                for raw in out:
                    lines.put(raw)
            lines.put(None)
        threading.Thread(target=read, daemon=True).start()
        start, ended, stopped, reading = time.monotonic(), None, False, True
        notice = NOTICE
        while reading or process.poll() is None:
            try:
                raw = lines.get(timeout=0.1)
                reading = raw is not None
                if reading:
                    ended = None
                    if on_line(raw.decode("utf-8", errors="replace").rstrip()) is ProcessRunner.STOP and process.poll() is None:
                        self._kill(process)
            except queue.Empty:
                if process.poll() is None and not (limit and (stopped or self._cancelled)):
                    ended = None
                else:
                    ended = ended or time.monotonic()
                    if time.monotonic() - ended > GRACE:
                        break
            if not limit or stopped or process.poll() is not None:
                continue
            passed = time.monotonic() - start
            if passed > limit:
                stopped = True
                on_line(f"{_span(limit)}待っても終わらないので、止めます。")
                try:
                    self._kill(process)
                except (OSError, subprocess.SubprocessError) as error:  # 止められなくても、待つのはやめる
                    on_line(f"止められませんでした: {type(error).__name__}: {error}")
            elif self.waiting and passed >= notice:
                self.waiting(notice)
                notice += NOTICE
        code = process.poll()
        return TIMED_OUT if stopped else -1 if code is None else code

    def cancel(self):
        with self._lock:
            self._cancelled = True
            process = self._process
        if process is not None and process.poll() is None:
            self._kill(process)

    @staticmethod
    def _kill(process):
        if os.name == "nt":
            # pip が起こした子も含めて止める
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, timeout=15,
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
            # 通信を調べるソフトが SSLKEYLOGFILE を残した PC でも取得できるように、読まない作り方にする
            with urllib.request.urlopen(url, timeout=60, context=net_route.tls_context()) as response:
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


class Removed(OSError):
    """置いたばかりのファイルが、無くなっていた。"""


def extract_uv(archive, folder):
    """uv の zip から uv.exe などだけを folder の直下に出す（zip 内のパスはそのまま使わない）。"""
    placed = []
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            name = Path(info.filename.replace("\\", "/")).name
            if name.lower() in ("uv.exe", "uvx.exe", "uvw.exe"):
                (folder / name).write_bytes(bundle.read(info))
                placed.append(name.lower())
    if not (folder / "uv.exe").is_file():
        if "uv.exe" in placed:
            raise Removed("取り出した uv.exe が、すぐに消えました")
        raise OSError("uv.zip に uv.exe がありません")


def _long(path):
    """260 文字より長い場所も扱える形にした、path の文字列。"""
    return "\\\\?\\" + os.path.abspath(path) if os.name == "nt" else str(path)


class GpuSetup:
    """AI 用の環境を作る手順を順に進める。画面とは切り離し、通知は関数で受け取る。

    NVIDIA の GPU があれば GPU 用（gpu-1.4）、無ければ CPU 用（cpu-1.4）を作る。同梱の一式があるときは、環境を作らずに、
    GPU 用は一式に PyTorch だけを足し（gpu-parts）、CPU 用は一式をそのまま使う。
    GPU はあるが PyTorch から使えないときは、GPU 用の確認のあとに CPU 用を作る（fallback が True になる）。
    そのときに準備済みの CPU 用の環境があれば、作り直さずにそのまま使う。
    """

    def __init__(self, root, requirements, *, runner=None, fetch=download, windows=None, bundle=None):
        """bundle は、アプリに同梱した一式の Python（bundled_ai.find）。無ければ、uv で専用の Python を入れる。"""
        self.root = Path(root)
        self.bundle = bundle
        self._bundled = bundle  # 使えないと分かって bundle を None にしたあとも、gpu-parts を動かす Python を指す
        self._base = None  # この回に、環境の元にする同梱の Python。使えないと分かったら None に戻し、uv の道へ移る
        self._beside = bool(bundle)  # GPU 用を、同梱の一式に PyTorch だけを足す形（gpu-parts）で用意するか
        self._moved = []  # この回に、gpu-1.4 から gpu-parts へ移した物の（元の場所, 移した先）
        self.rows = ALL_ROWS  # この回に通る手順（STEPS の番号）
        self._no_uv, self._on_progress = False, lambda pct: None
        self.spare = False  # 止まったあとも、同梱の一式で CPU の作成ができるか
        self.mode = "gpu"  # run() が nvidia-smi の結果で決め直す
        self._refused_before = ""  # GPU を見ない準備で引き継ぐ、前の準備で GPU を使えなかった理由
        self.gpu_wanted = True  # 偽なら、GPU があっても CPU 用を作る（CPU で動く作り方だけを始める人に、大きい GPU 用を取らせない）
        # GPU 用の確認が通らず、CPU 用に切り替えたか。GPU の側が断ったときは True、ほかの理由のときは、その原因
        # （CAUSES のキーか、最後のエラーの行）
        self.fallback = False
        self.kept = False  # 止まったあとも、前に準備した環境を使えるか
        self._was_ready = {}  # この回が始まるまで準備済みだった環境と、そのときの _stamp
        self._fresh = False
        self._touched, self._failed_check = set(), set()  # この回に手を付けた環境と、確認が通らなかった環境
        self._not_running = set()  # この回に、使えるかを確かめて、動かなかった環境
        self._no_gpu = set()  # そのうち、手を付ける前の確認で、Python は起動でき、GPU の計算だけが通らなかった環境
        self._unanswered = set()  # 部品は入れ終わり、最後の確認の答えだけが返らなかった、準備済みだった環境
        self._claimed = None  # この準備が、ロックを付けて開いているファイル
        self._other_way_tried = set()  # この回に、もう試した、つなぎ方の替え方
        self._hidden = None  # Windows が答えた中継サーバーの名前。記録に残さない
        self._work = None  # pip などに使わせる作業用のフォルダー
        self._first_way = None  # 中継サーバーを替える前の設定。替えた先が通れないときに、1 度だけ戻す
        self._parts = {}  # Python をつなぎ直しただけで、部品はまだ変えていない、準備済みだった環境と、そのときの _part_names
        self.uv_dir = self.root / "uv"
        self.uv = self.uv_dir / "uv.exe"
        self.python_dir = self.root / "python"  # 専用の Python。uv の既定の場所に置くと、ほかの用途の uv の操作で消える
        self.requirements = Path(requirements)
        self.runner = runner or ProcessRunner()
        self.fetch = fetch
        self.windows = os.name == "nt" if windows is None else windows
        self._settings = self.runner.settings = {
            "UV_PYTHON_INSTALL_DIR": str(self.python_dir), "UV_CACHE_DIR": str(self.uv_dir / "cache"),
            "UV_PYTHON_INSTALL_REGISTRY": "0", "UV_PYTHON_INSTALL_BIN": "0"}
        self.cancelled = False
        self.log = []
        self._output, self._code = [], 0  # いちばん新しいコマンドの出力と終了コード

    @property
    def env(self):
        return self.root / (CPU_ENV_NAME if self.mode == "cpu" else bundled_ai.GPU_FOLDER if self._beside else ENV_NAME)

    @property
    def python(self):
        return self._python_of(self.env)

    @property
    def ready_marker(self):
        return self.env / "ready"

    def _python_of(self, env):
        if env.name == bundled_ai.GPU_FOLDER:
            return Path(self._bundled)
        return env / ("Scripts/python.exe" if self.windows else "bin/python")

    def _site(self, env):
        """環境の、部品の入っているフォルダー。無ければ None。"""
        if env.name == bundled_ai.GPU_FOLDER:
            return env if env.is_dir() else None
        return next(iter(env.glob("Lib/site-packages" if self.windows else "lib/python*/site-packages")), None)

    @staticmethod
    def _is_ready(env):
        if env.name == bundled_ai.GPU_FOLDER:
            return bundled_ai.gpu_marked(env, bundled_ai.GPU_READY)
        return (env / "ready").is_file()

    @staticmethod
    def _write_ready(env):
        beside = env.name == bundled_ai.GPU_FOLDER
        (env / "ready").write_text((bundled_ai.gpu_mark() if beside else "OK") + "\n", encoding="ascii")

    @contextmanager
    def _reading(self, env):
        """gpu-parts で動かす間だけ、一式の Python に、GPU 用の PyTorch を先に読ませる。作成のとき（ai_movie）と同じ渡し方にする。"""
        if env.name == bundled_ai.GPU_FOLDER:
            self.runner.settings = {**self.runner.settings, "PYTHONPATH": str(env)}
        try:
            yield
        finally:
            self.runner.settings = {name: value for name, value in self.runner.settings.items() if name != "PYTHONPATH"}

    def _stamp(self, env):
        """uv が環境に手を付けたかを見分けるための、置き換わるファイルの様子。"""
        found = []
        for path in (env / "pyvenv.cfg", self._python_of(env)):
            try:
                about = path.stat()
                found.append((about.st_mtime_ns, about.st_size))
            except OSError:
                found.append(None)
        return found

    def _part_names(self, env):
        """環境に入っている部品の名前の一覧。pip が部品を入れ替えると、途中でも変わる。"""
        folder = self._site(env)
        try:
            return sorted(os.listdir(folder)) if folder else None
        except OSError:
            return None

    def _unready(self):
        """今の種類の環境から、準備済みの印を外す。途中で止まった環境を、使える物として扱わせない。"""
        if self._is_ready(self.env):
            self._was_ready[self.env] = self._stamp(self.env)
        self.ready_marker.unlink(missing_ok=True)

    def _restore_ready(self, line, cancelled):
        """止まったあと、前から準備済みだった環境のうち、今も動く物を準備済みに戻す。

        手を付けていない環境は、そのまま戻す。手を付けた環境と、GPU が見つからなかった PC の GPU 用は、
        最後の確認をもう一度通してから戻す。最後の確認の答えだけが返らなかった環境は、また固まって待たせるので、
        確かめ直さずに戻す。中止のときは、待たせないように確かめない。そのかわり、部品がどれも
        前のままだと分かる環境（_parts）だけを戻す。部品を入れ替える途中だった環境は、使える物として扱わない。
        """
        for env, stamp in self._was_ready.items():
            untouched = env not in self._touched and stamp == self._stamp(env)
            if cancelled and self._parts.get(env):
                untouched = self._parts[env] == self._part_names(env)
            untouched = untouched or env in self._unanswered
            gpu = env.name != CPU_ENV_NAME
            if env in self._failed_check or cancelled and env in self._not_running or not self._python_of(env).is_file():
                continue
            if not untouched or gpu and self.mode == "cpu" and not cancelled:
                if cancelled:
                    continue
                line("前に準備した環境が、そのまま使えるかを確かめます。")
                runs = self._runs(env, line)
                if not runs and gpu and self._code == TIMED_OUT:
                    # GPU が答えないだけで部品が動くなら、再起動で戻る。GPU を使わない確認で決める
                    line("GPU の答えが返らないので、GPU を使わずに、部品が動くかを確かめます。")
                    with self._reading(env):
                        runs = self._try([str(self._python_of(env)), "-c", CPU_CHECK], line, CHECK_LIMIT) == 0
                if not runs:
                    self._not_running.add(env)
                    continue
            elif not cancelled and self._try([str(self._python_of(env)), "-c", "import sys"], line, QUICK_LIMIT) != 0:
                self._not_running.add(env)
                continue  # 手を付けていなくても、共有の Python が消えたり止められたりしていると動かない
            self._write_ready(env)
            if not self.kept:
                line(KEPT)
            self.kept = True

    def _runs(self, env, line):
        """環境の最後の確認が通るか。GPU のメモリー不足は、部品が動いて GPU に届いたあとの、ほかのソフトの都合なので、動くと見る。"""
        gpu = env.name != CPU_ENV_NAME
        with self._reading(env):
            code = self._try([str(self._python_of(env)), "-c", CHECK if gpu else CPU_CHECK], line, CHECK_LIMIT)
        return code == 0 or gpu and find_cause(self._output, code) == "gpu_memory"

    def _claim(self):
        """準備を始める印を付ける。もう 1 つの MovieMaker か別の画面が準備を進めているときは False。

        同じ環境へ 2 つの pip が書くと、部品が混ざって壊れる。ファイルの有無でなく OS のロックで見るので、
        途中で落ちた準備の印は残らない。印を付けられない場所では、これまでどおり進める（重なりは、まれなので）。
        """
        from .video_model_store import _lock_partial
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self._claimed = (self.root / LOCK_NAME).open("ab")
        except OSError as error:
            self.log.append(f"準備の重なりを防ぐ印を付けられませんでした: {type(error).__name__}: {error}")
            return True
        if _lock_partial(self._claimed.fileno()):
            return True
        self._claimed.close()
        self._claimed = None
        return False

    def _release(self):
        if self._claimed is None:
            return
        if (self.root / "tmp").is_dir():
            shutil.rmtree(self.root / "tmp", ignore_errors=True)
        if self._work is not None:
            _discard(self._work)
            self._work = None
        self._claimed.close()
        self._claimed = None

    def _choose_temp(self, line):
        """PC の作業用のフォルダー（TEMP）が小さい場所にあるときは、環境と同じ場所を、作業に使わせる。

        TEMP を RAM ディスクなどに移している PC では、環境を置くディスクが空いていても、pip が PyTorch を取得する途中で
        止まり、「空きが足りません」と出る。TEMP に入り切るときは、その中に専用のフォルダーを作る。止めた pip は、
        数 GB の取りかけを残すので、やり直しの前にまとめて消せるようにする。
        同梱の一式があるときは、いつも環境と同じ場所を使う。pip は、展開した 7 GB を作業用のフォルダーから置き場へ移すので、
        同じディスクなら名前を替えるだけで済み、別のディスクだと、写す時間と空きが要る。
        """
        self.runner.settings = self._settings
        if self._claimed is None:  # ほかの準備が使っている物を消さないと言い切れない
            return
        own = self.root / "tmp"
        if own.is_dir():  # 途中で落ちた準備の残り
            shutil.rmtree(own, ignore_errors=True)
        small = True
        try:
            common = Path(tempfile.gettempdir())
            free = shutil.disk_usage(common).free
            small = free < TORCH_SIZES["gpu"][0] + OTHER_SPACE and free < shutil.disk_usage(self.root).free
            if not small:
                # 名前を環境の場所から決めるので、途中で落ちた準備の残りも、次に消せる
                inside = common / f"moviemaker-setup-{zlib.crc32(str(self.root).encode('utf-8', 'surrogatepass')):08x}"
                _discard(inside)
                own = own if self.bundle else inside
        except OSError:
            pass  # 使える TEMP が無い
        try:
            own.mkdir(exist_ok=True)
            own_work(own)
        except OSError as error:
            self.log.append(f"作業用のフォルダーを作れませんでした: {type(error).__name__}: {error}")
            return
        self.runner.settings = {**self._settings, "TEMP": str(own), "TMP": str(own), "TMPDIR": str(own)}
        self._work = own
        if small:
            line(f"PC の作業用のフォルダー（TEMP）の空きが少ないので、代わりに {own} を使います。")

    def _clear_work(self):
        """失敗したコマンドの取りかけを消す。残すと、やり直しのたびに数 GB ずつ減り、空きが足りなくなる。"""
        if self._work is not None:
            _discard(self._work)
            try:
                self._work.mkdir(exist_ok=True)
                own_work(self._work)
            except OSError as error:
                self.log.append(f"作業用のフォルダーを作り直せませんでした: {type(error).__name__}: {error}")

    def _hide(self, text):
        """替えた中継サーバーの名前を伏せる。会社の中のサーバー名を、人に渡す記録に残さない。"""
        return net_route.hide(text, self._hidden)

    def _stop_if_cancelled(self):
        if self.cancelled:
            raise Cancelled()

    def _ready(self, line):
        """準備が済んだ結果を返す。GPU を使えなかった理由は、CPU 用のときに残し、GPU を見て使えたか無かったときに消す。"""
        if self.mode == "cpu":
            if self.gpu_wanted:  # GPU を見ていないときは、動いている GPU 用の準備を残す
                for name in (ENV_NAME, bundled_ai.GPU_FOLDER):  # 片方の印だけが残ると、アプリは GPU 用の準備が済んでいると答える
                    (self.root / name / "ready").unlink(missing_ok=True)
            if not self._served:
                try:
                    if self.gpu_wanted:
                        (self.env / GPU_UNTRIED).unlink(missing_ok=True)
                    else:
                        (self.env / GPU_UNTRIED).write_text("", encoding="utf-8")
                except OSError as error:
                    self.log.append(f"GPU を見ていない印を書けませんでした: {type(error).__name__}: {error}")
        self._keep_reason(self.fallback if self.gpu_wanted else self._refused_before,
                          self.env if self.mode == "cpu" and not self._served else self.root)
        line(done_text(self.mode, self.fallback))
        return "ok"

    def _keep_reason(self, cause, place, untouched=None):
        """GPU を使えなかった理由（空なら無し）を place に残し、ほかの置き場（untouched を除く）からは消す。

        残す所は、使う環境で変わる（getting_started.gpu_unused_cause）。
        """
        try:
            if cause:
                (place / GPU_UNUSED).write_text(_REFUSED if cause is True else cause, encoding="utf-8")
            for other in (self.root, self.root / CPU_ENV_NAME):
                if other != untouched and (not cause or other != place):
                    (other / GPU_UNUSED).unlink(missing_ok=True)
        except OSError as error:
            self.log.append(f"GPU を使えなかった理由を残せませんでした: {type(error).__name__}: {error}")  # 環境は使える

    def _ended(self, result, line):
        """止まった結果を返す。その前に、使えていた環境を準備済みに戻す。戻せなくても、結果は変えない。"""
        if result == "cancelled":
            self._not_running -= self._no_gpu  # 手を付けていないので、中止したあとは、始める前と同じにする
        try:
            try:
                self._restore_ready(line, result == "cancelled")
            except Cancelled:  # 確かめている間の中止。確かめずに分かる物だけを戻す。動かなかった物は戻さない
                self._failed_check |= self._not_running
                self._restore_ready(line, True)
        except Exception:
            self.log.append(traceback.format_exc())
        self.spare = bool(self.bundle) and not self.kept and bundled_ai.find() == self.bundle
        if self.spare:
            line(BUNDLED_KEPT)
        return result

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
        """全手順を進め、"ok"・"cancelled"・失敗した手順のキーを返す。

        止まった原因の手がかりがあれば、キーのあとに ":" と原因を付ける（読み方は failure_text）。

        on_mode には、作る環境の種類（"gpu"・"cpu"）が決まったときに知らせる。
        GPU 用の確認が通らずに CPU 用へ切り替えたときは、もう 1 回知らせ、手順 2（環境づくり）からやり直す
        （準備済みの CPU 用の環境が今も動くときは、やり直さずに終える）。
        """
        def line(text):
            self.log.append(text)
            on_line(text)

        self.key = None
        self.log = []
        self.mode = "gpu"
        self.fallback = self.kept = False
        self._was_ready, self._touched, self._failed_check, self._parts = {}, set(), set(), {}
        self._not_running, self._no_gpu, self._unanswered = set(), set(), set()
        self._fresh = False
        self._base, self._on_progress = self.bundle, on_progress
        self._beside, self._moved = bool(self.bundle) and not _former_in_use(self.root, self._python_of(self.root / ENV_NAME)), []
        self.rows = ALL_ROWS if not self.bundle else CHECK_ROWS if placed(self.root) else BESIDE_ROWS
        self.spare = self._served = False
        self._no_uv = bool(self.bundle)  # 同梱の Python で進める間は、uv を取得していない

        def step(index):
            key, name = steps(self.mode)[index]
            self.key = key
            if index not in self.rows:  # 見込みと違う道に移った
                self.rows = BESIDE_ROWS if index in BESIDE_ROWS else ALL_ROWS
            line(f"== {name} ==")
            on_step(index)
            on_progress(-1)

        def serve():
            """CPU の作成を、同梱の一式に任せられるか。動かして確かめ、動かなければ、次から使わない印を付ける。"""
            self.rows = CHECK_ROWS
            on_mode("cpu")
            line("CPU で動く作成には、アプリに同梱の部品を使います。動くかを確かめます。")
            step(5)
            code = self._try([self.bundle, "-c", CPU_CHECK], line, CHECK_LIMIT)
            line("部品の中身が、作ったときと同じかを確かめます。")
            if reason := bundled_ai.unusable(self._output, code, self._stop_if_cancelled):
                self._drop_bundle(reason, line)
                return False
            if code:  # メモリー不足など、PC の側の都合。同じ部品で環境を作っても、同じ所で止まる
                raise Failed("check", self._hide(_stated(find_cause(self._output, code), self._output)))
            bundled_ai.mark(False)
            self._served = True
            return True

        def to_cpu(cause):
            """GPU を使えないので、CPU 用に切り替える。これから環境を作るなら True、準備済みの物を使うなら False。"""
            self.fallback, self.mode = cause, "cpu"
            from .ai_movie import _base_gone
            reason, action = fallback_text(cause)
            if self.ready_marker.is_file() and self.python.is_file() and not _base_gone(self.env):
                # 準備済みの CPU 用の環境は、作り直さずにそのまま使う。作り直すと、その途中の中止や失敗で、
                # それまで使えていた CPU の機能（立ち絵の待機・AI 作画・相談）まで使えなくなる
                self.rows = CHECK_ROWS if self.bundle else self.rows
                on_mode(self.mode)
                step(5)
                if self._ready_cpu_runs(line):
                    line(reason + "準備済みの CPU 用の環境があるので、作り直さずにそのまま使います。")
                    return False
                self.ready_marker.unlink(missing_ok=True)  # 残すと、同梱の一式に任せたあとも、アプリは壊れた環境を使う
            if self.bundle and serve():
                return False
            self.ready_marker.unlink(missing_ok=True)  # ここから作り直す CPU 用の印も、前回の物を残さない
            line(reason + "CPU 用の環境を作ります。")
            line("CPU 用の環境では、立ち絵の待機・AI 作画・相談が使えます。" + action)
            on_mode(self.mode)
            return True

        try:
            if self.cancelled:
                # 始まる前に届いていた中止。ここで中止の印を消して進むと、中止したのに準備が進むので、
                # 何も始めずに終える（前に作った環境にも触らない）
                raise Cancelled()
            if not self._claim():
                line(RUNNING[0])
                return "running"  # 進んでいる準備の印や環境には、触らない
            self._choose_temp(line)
            self._other_way_tried, self._first_way, self._hidden = set(), None, None
            keep_awake(True)
            # やり直しが失敗・中止で終わったときに、前回の準備済みの印を残さない
            if not self.gpu_wanted:
                self.mode = "cpu"
                # この回は GPU を見ないので、前に断られた理由を引き継ぐ。CPU 用の環境は作り直すと中身が消えるので、
                # 途中で止まっても残るように、始める前に外へ写す
                self._refused_before = gpu_unused(self.env) or gpu_unused(self.root)
                if self._refused_before:
                    self._keep_reason(self._refused_before, self.root, self.env)
            self._unready()
            step(0)
            found = self.gpu_wanted and self._has_gpu(line)
            if found is None:
                line("NVIDIA のドライバーが答えません。")
                if self.env in self._was_ready:  # 準備済みの GPU 用があるなら、再起動で戻る。CPU 用に切り替えない
                    raise Failed("gpu", "stuck")
                if not to_cpu("stuck"):
                    return self._ready(line)
            elif not found and not (self.gpu_wanted and self._gpu_still_runs(line)):
                self.mode = "cpu"
                reason = "NVIDIA の GPU が見つかりませんでした。" if self.gpu_wanted else "これから使う作り方は、CPU で動きます。"
                if self.bundle and not self.ready_marker.is_file():
                    line(reason)
                    if serve():
                        return self._ready(line)
                self._unready()  # ここから作り直す CPU 用の印も、同じ理由で外す
                line(reason + "CPU 用の環境を作ります。")
                line("CPU 用の環境では、立ち絵の待機・AI 作画・相談が使えます。MiniMax H3 や Wan 2.2 A14B などの動画モデルは使えません。")
            else:
                blocked = self._gpu_blocked(line)
                if blocked and not to_cpu(blocked):
                    return self._ready(line)
            if not self.fallback:  # CPU 用に移ったときは、to_cpu が知らせている
                on_mode(self.mode)
            def beside():
                """同梱の一式に、GPU 用の PyTorch だけを足す。一式が壊れていて、使うのをやめたときは False。"""
                def place():
                    step(3)
                    self._place_beside(line)

                if not self._beside:
                    self.rows = CHECK_ROWS
                    step(5)
                    if self._former_runs(line):
                        return True
                    line("前の版で作った GPU 用の環境は直さずに、アプリに同梱の部品へ GPU 用の PyTorch を足す形に替えます。")
                    self._beside = True
                    self._unready()
                try:
                    kept = bundled_ai.gpu_marked(self.env, bundled_ai.GPU_INSTALLED) and not self.missing_part()
                    if kept:
                        line("GPU 用の PyTorch は、前の回に入れ終わっています。取得は要りません。")
                    elif not (kept := self._take_over(line)):
                        place()
                    step(5)
                    try:
                        self._check_env(line)
                    except Failed as error:
                        if not kept or not self._spoiled(error, line):
                            raise
                        place()
                        step(5)
                        self._check_env(line)
                except Failed as error:
                    if not (reason := self._bundle_fault(error, line)):
                        raise self._explained(error) from error
                    self._drop_bundle(reason, line)
                    return False
                self._write_ready(self.env)
                return True

            def ready_python():
                step(1)
                if self._base:
                    line("アプリに同梱の Python を使います。取得は要りません。")
                    on_progress(100)
                else:
                    self._ensure_uv(line, on_progress)

            def fill():
                """今の種類（self.mode）の環境に部品を入れ、動くと確かめられたら準備済みの印を書く。"""
                self._touched.add(self.env)
                step(3)
                self._call([str(self.python), *PIP, *(CPU_TORCH if self.mode == "cpu" else TORCH)], line)
                step(4)
                self._call([str(self.python), *PIP, "-r", str(self.requirements)], line)
                self._place_runtime(self.env, line)
                step(5)
                self._check_env(line)
                if self.env in self._was_ready:
                    self._put_back(line)
                self._write_ready(self.env)

            def build():
                try:
                    make()
                except Failed as error:
                    raise self._explained(error) from error

            def make():
                step(2)
                reused = self._make_env(line)
                try:
                    fill()
                except Failed as error:
                    if not reused or not self._broken(error, line):
                        raise
                    if not self.missing_part(contents=True):
                        # 入れた部品はそろっているので、壊れているのは共有の Python のほうかもしれない。
                        # 環境を消しても直らないので、先に Python を入れ直して、もう一度試す
                        line("入れた部品は壊れていないので、専用の Python を入れ直します。")
                        step(2)
                        self._reinstall_python(line)
                        self._venv(line)
                        try:
                            fill()
                            return
                        except Failed as again:
                            if not self._broken(again, line):
                                raise
                    line("前の準備の残りに、欠けたり壊れたりした部品があるので、環境を作り直します。")
                    step(2)
                    self._remove_env()
                    self._venv(line)
                    fill()

            try:
                if not (self.mode == "gpu" and self.bundle and beside()):
                    ready_python()
                    build()
            except Failed as error:
                if self.mode != "gpu" or error.key != "check":
                    raise
                if error.cause in ("gpu_memory", "stuck") and self.env in self._was_ready:
                    # 使えていた GPU 用の環境は、ほかのソフトが GPU を空けるか、固まったドライバーが再起動で戻れば使える。
                    # CPU 用に切り替えると、動画モデルが使えなくなったうえに、GPU 用に戻すには準備をやり直すことになる
                    raise
                # GPU はあるが PyTorch から使えない（古いドライバーなど）。ここで止めると、準備のたびに
                # 同じ所で止まり、CPU で動く機能も使えないままになるので、CPU 用の環境まで作る
                gpu_side = not error.cause or error.cause not in CAUSES and _GPU_REFUSED.search(error.cause)
                if to_cpu(True if gpu_side else error.cause):
                    build()
            return self._ready(line)
        except Cancelled:
            line("中止しました。")
            return self._ended("cancelled", line)
        except Failed as error:
            name = dict(steps(self.mode)).get(error.key, error.key)
            line(f"「{name}」で止まりました。")
            return self._ended(error.result, line)
        except Exception as error:
            # 手順の外の失敗も、結果として返す。例外のまま抜けると、画面に結果が届かず、理由も出ない
            if self.cancelled:
                line("中止しました。")
                return self._ended("cancelled", line)
            self.log.append(traceback.format_exc())
            line(f"想定していないエラーで止まりました: {type(error).__name__}: {error}")
            cause = find_cause([f"{type(error).__name__}: {error}"], 0)
            return self._ended(f"error:{cause}" if cause else "error", line)
        finally:
            # 中止は、その 1 回の準備だけを止める。続けて呼ばれた準備は、初めから進む
            self.cancelled = False
            keep_awake(False)
            self._release()

    def _former_runs(self, line):
        """前の版で作った GPU 用の環境を、そのまま使い続けられるか。

        入れ直しても変わらない失敗（GPU やメモリーの側）は、そのまま上へ渡す。環境そのものの壊れなら False。
        """
        line("前に準備した GPU 用の環境が、そのまま使えるかを確かめます。")
        try:
            self._check_env(line)
        except Failed as error:
            if _known(error.cause) in _OUTSIDE - {"blocked", "removed", "busy", "drive"} or self._refused(error):
                raise
            return False
        line("入れた部品が壊れていないかを、1 つずつ確かめます。")
        if missing := self.missing_part(contents=True):
            line(f"入れたはずのファイルが、無いか壊れています: {missing}")
            return False
        self._write_ready(self.env)
        return True

    def _ready_cpu_runs(self, line):
        """準備済みの印がある CPU 用の環境が、今も動くか。印と python.exe は、部品が消えたり壊れたりしても残る。

        メモリー不足など、PC の側の失敗は、入れ直しても直らないので、そのまま上へ渡す。環境は壊れていないので、印は残す。
        """
        line("準備済みの CPU 用の環境が、今も動くかを確かめます。")
        try:
            self._call([str(self.python), "-c", CPU_CHECK], line, CHECK_LIMIT)
        except Failed as error:
            if _known(error.cause) in _OUTSIDE - {"blocked", "removed", "busy", "drive"}:
                raise
            line("準備済みの CPU 用の環境が動かないので、使いません。")
            return False
        return True

    def _check_env(self, line):
        """今の種類の環境が動くかを、最後の確認で確かめる。"""
        try:
            with self._reading(self.env):
                self._call([str(self.python), "-c", CPU_CHECK if self.mode == "cpu" else CHECK], line, CHECK_LIMIT)
        except Failed as error:
            if error.cause == "stuck" and self.mode == "gpu" and self.env in self._was_ready:
                self._unanswered.add(self.env)
            elif error.cause != "gpu_memory":  # GPU が空いていないだけの環境は、使えないとは言えない
                self._failed_check.add(self.env)
            raise

    def _place_beside(self, line):
        """GPU 用の PyTorch を、gpu-parts に入れる。

        入れ終わるまで印を置かないので、途中で止まった残りは、作成には使われない。残りは、次に入れる前に消す。
        """
        self._touched.add(self.env)
        self._moved = []
        self._empty_parts()
        self._call(beside_command(self.bundle, self.env, TORCH), line)
        if not (self.env / "torch" / "__init__.py").is_file() or self.missing_part():
            raise Failed(self.key, "removed")  # pip が入れたと答えた物が、もう無い
        (self.env / bundled_ai.GPU_INSTALLED).write_text(bundled_ai.gpu_mark() + "\n", encoding="ascii")

    def _empty_parts(self):
        """gpu-parts を消す。途中で落とされても使える物に見えないように、印から先に外す。"""
        for name in (bundled_ai.GPU_READY, bundled_ai.GPU_INSTALLED):
            (self.env / name).unlink(missing_ok=True)
        self._remove_env()

    def _take_over(self, line):
        """前の版の環境（gpu-1.4）に残っている GPU 用の PyTorch を、取得せずに gpu-parts へ移す。移せたら True。

        同じディスクの中で名前を替えるだけなので、追加の空きは要らない。移せないときは元へ戻し、取得する道に任せる。
        入れ終わった印は最後に付けるので、途中で落とされた残りは作成に使われず、次の準備が取得して直す。
        """
        former = self.root / ENV_NAME
        if former in self._was_ready and former not in self._failed_check:
            return False  # 部品が欠けていても、確認の通った環境。このあとで止まったら、使い続ける
        site = self._site(former)
        names = _torch_names(site) if site else []
        if not names:
            return False
        line("前の版で作った環境に残っている GPU 用の PyTorch を、使い回せるかを確かめます。")
        if missing := next((name for name, _ in self._missing(False, site, f"{TORCH_INFO}/RECORD")), ""):
            line(f"入れたはずのファイルが、無いか壊れているので、使い回しません: {missing}")
            return False
        self._touched |= {self.env, former}
        whole = False
        try:
            self._empty_parts()
            self.env.mkdir(parents=True)
            (former / "ready").unlink(missing_ok=True)
            for name in names:
                self._rename(site / name, self.env / name)
                self._moved.append((site / name, self.env / name))
            whole = not self.missing_part()
            if whole:
                (self.env / bundled_ai.GPU_INSTALLED).write_text(bundled_ai.gpu_mark() + "\n", encoding="ascii")
        except Cancelled:
            self._give_back()
            raise
        except (OSError, Failed) as error:
            whole = False
            self.log.append(f"PyTorch を移せませんでした: {type(error).__name__}: {error}")
        if not whole:
            self._give_back()
            line("使い回せなかったので、GPU 用の PyTorch を取得します。")
            return False
        line("GPU 用の PyTorch を、前の版で作った環境から移しました。取得は要りません。")
        return True

    @staticmethod
    def _rename(source, target):
        for left in (2, 1, 0):
            try:
                os.rename(_long(source), _long(target))  # 別のディスクへは写さずに、失敗させる
                return
            except PermissionError:
                if not left:
                    raise
                time.sleep(0.5)  # セキュリティーソフトの検査が終われば移せる

    def _give_back(self):
        """この回に gpu-parts へ移した物を、前の版の環境へ戻す。"""
        moved, self._moved = self._moved, []
        try:
            if moved:
                (self.root / bundled_ai.GPU_FOLDER / bundled_ai.GPU_INSTALLED).unlink(missing_ok=True)
            for source, target in moved:  # 入れた記録は最後に戻す。途中で止まったとき、そろっている物に見せない
                self._rename(target, source)
        except OSError as error:
            self.log.append(f"移した PyTorch を戻せませんでした: {type(error).__name__}: {error}")

    def _refused(self, error):
        """部品は読めたうえで、GPU やドライバーの側が断った失敗か。"""
        return error.cause not in CAUSES and bool(_GPU_REFUSED.search(last_error(self._output)))

    def _spoiled(self, error, line):
        """前の回に入れた GPU 用の PyTorch の中身が、壊れているか。中身が正しければ、取得し直しても同じ所で止まる。"""
        if _known(error.cause) in _OUTSIDE or self._refused(error):
            return False
        line("入れた部品が壊れていないかを、1 つずつ確かめます。")
        if missing := self.missing_part(contents=True):
            line(f"入れたはずのファイルが、無いか壊れています: {missing}")
        return bool(missing)

    def _bundle_fault(self, error, line):
        """GPU 用の PyTorch を足せないのが、同梱の一式の側のせいなら、その理由。違うか、言い切れないときは空。"""
        started = not (self._output and str(self._output[-1]).startswith("起動できませんでした"))
        if started and (_known(error.cause) in _OUTSIDE or self._refused(error) or error.key == "check" and self.missing_part()):
            return ""
        line("同梱の部品の中身が、作ったときと同じかを確かめます。")
        return bundled_ai.unusable(self._output, self._code, self._stop_if_cancelled)

    def _drop_bundle(self, reason, line):
        """壊れた同梱の一式を使うのをやめ、環境を作る道へ移る。次からも使わないように、印を付ける。"""
        line(f"同梱の部品を使えないので、使わずに、環境を作ります: {reason}")
        bundled_ai.mark(True)
        self.bundle = self._base = None
        self._give_back()  # 環境を作る道は、gpu-1.4 に残っている物を使い回す
        self._beside = False

    def _try(self, command, line, limit=None):
        if self.cancelled:
            raise Cancelled()
        line("> " + subprocess.list2cmdline(command))
        self._output = output = []
        got, still = None, 0

        def keep(text):
            nonlocal got, still
            if str(text).startswith("Installing collected packages"):
                self._parts.pop(self.env, None)  # pip は、この行を出してから、部品を消したり入れたりする
            output.append(text)
            del output[:-400]  # 原因を読むのは終わりのほうだけ
            line(self._hide(text))
            resuming = _RESUMING.search(str(text))
            if resuming:
                got, still = resuming[1], still + 1 if got == resuming[1] else 0
                if still >= STALLED:
                    # 取り直しの回数を増やしたので、落ちたままの回線では、pip があきらめるまで 1 時間近くかかる
                    output.append("ConnectionError: 取り直しても進みません")
                    line("取り直しても進まないので、いったん止めます。")
                    return ProcessRunner.STOP
                if still:
                    line("通信が切れています。つながるのを待っています。")
            return None
        self.runner.limit = limit
        # 原因を読む出力（_output）には混ぜない
        self.runner.waiting = lambda passed: line(f"まだ確かめています（{_span(passed)}たちました。長くて {_span(limit)}待ちます）。")
        self._code = self.runner(command, keep)
        if self._code != 0:
            self._clear_work()
        if self.cancelled:
            raise Cancelled()
        return self._code

    def _call(self, command, line, limit=None):
        """コマンドを動かし、失敗を Failed にする。待てば直る失敗（回線、ファイルや GPU の使用中）は、待ってやり直す。"""
        inside = command[0] == str(self.python)
        waits = list(RETRY_WAITS)
        while True:
            code = self._try(command, line, limit)
            if code == 0:
                if inside:
                    self._not_running.discard(self.env)
                return
            line(f"終了コード {code}")
            cause = find_cause(self._output, code)
            if "--no-cache-dir" not in command and "pip" in command and any("DO NOT MATCH THE HASHES" in text for text in self._output):
                command = [*command, "--no-cache-dir"]  # 前に取得した控えが壊れていると、何度試しても同じ所で止まる
            if inside and cause == "busy":
                self._not_running.add(self.env)  # 環境の Python が起動できていない。待つ間に中止されても、準備済みに戻さない
            if command[0] == str(self.uv) and self._gone(self.uv):
                raise Failed(self.key, "removed")
            if cause in _LINE and "line" not in self._other_way_tried and proxy_script() and self._other_way(cause, line):
                continue  # 自動構成スクリプトのある PC では、待っても直らないことが多い
            if waits and cause in (*_LINE, "busy", "gpu_memory"):
                self._wait(waits.pop(0), CAUSES[cause][0], line)
                continue
            # 替えた中継サーバーが、断りのページや自分の証明書を返したときも、元のつなぎ方を試す
            back = self._first_way is not None and (command[0] == str(self.uv) or "pip" in command) and \
                cause in (None, "source", "tls")
            if not self._other_way("network" if back else cause, line):
                raise Failed(self.key, self._hide(_stated(cause, self._output)))

    def _gone(self, exe):
        """いま動かそうとした exe が無かったか。"""
        return bool(self._output) and str(self._output[-1]).startswith("起動できませんでした") and not exe.is_file()

    def _explained(self, error):
        """作り終えても動かない理由が、入れたばかりのファイルが消えたことなら、それを原因にする。

        pip が入れたと答えた物が無いのは、セキュリティーソフトの隔離のほかには、ほとんど無い。読み込みの失敗の行だけを
        見せると、Visual C++ の部品やドライバーなど、直しても変わらない所を直させることになる。
        """
        text = last_error(self._output)
        if _known(error.cause) in _OUTSIDE:
            return error
        if self._gone(self.python) or error.key in ("torch", "libs") and _VANISHED.search(text) or \
                error.key == "check" and not _GPU_REFUSED.search(text) and self.missing_part():
            return Failed(error.key, "removed")
        return error

    def _other_way(self, cause, line):
        """つなぎ方を替えて、もう一度試せるか。どの替え方も、1 回の準備で 1 度だけ試す。

        証明書は、PC に残った指定（SSL_CERT_FILE など）をやめて、Windows の検証に任せる。検証そのものは止めない。
        回線は、Windows に聞いた中継サーバーが、いま使っている物と違うときだけ替える。
        """
        way = "tls" if cause == "tls" else "line" if cause in _LINE else ""
        if way == "line" and self._first_way is not None:
            line("Windows の設定の中継サーバーでもつながらないので、元のつなぎ方に戻して、もう一度試します。")
            kept = {name: value for name, value in self.runner.settings.items() if name.upper() not in _PROXIES}
            self.runner.settings, self._first_way = {**kept, **self._first_way}, None
            return True
        if not way or not self.windows or way in self._other_way_tried:
            return False
        self._other_way_tried.add(way)
        used = isolated_env(dict(os.environ))
        used = {name: used[name] for name in used if name.upper() in (_CERTIFICATES if way == "tls" else _PROXIES)}
        if way == "tls":
            if not used:
                return False
            line("この PC に残っている証明書の指定では確かめられないので、Windows の証明書を使って、もう一度試します。")
            self.runner.settings = {**self.runner.settings, **dict.fromkeys(used)}
            return True
        line("Windows に、つなぎ方（中継サーバー）を聞きます。")
        output = self._output  # 止まった原因は、聞く前の出力から読む
        self._try(net_route.ask_command(_PIP_HOST),
                  lambda text: None if str(text).startswith("ROUTE") else line(text), DRIVER_LIMIT)  # 会社の中のサーバー名を、記録に残さない
        way = net_route.read_answer(self._output, _PIP_HOST)
        self._output = output
        if way is None or {value.rstrip("/") for value in used.values()} == ({way} if way else set()):
            return False
        line("Windows の設定に合わせて、" + ("中継サーバーを通して" if way else "中継サーバーを通さずに") + "取得します。")
        self._hidden = net_route.proxy_name(way)
        self._first_way = {name: value for name, value in self.runner.settings.items() if name.upper() in _PROXIES}
        self.runner.settings = {**self.runner.settings, **dict.fromkeys((*used, "ALL_PROXY", "PIP_PROXY")),
                                "HTTPS_PROXY": way or None, "HTTP_PROXY": way or None}
        return True

    def _wait(self, seconds, reason, line):
        line(f"{reason}{seconds} 秒待って、もう一度試します。")
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.cancelled:
                raise Cancelled()
            time.sleep(0.1)

    def _has_gpu(self, line):
        """nvidia-smi が動くか。答えが返らないときは None。PATH に無い PC では、ドライバーが置く決まった場所の物を使う。"""
        from .video_preflight import _driver_tool
        code = self._try(["nvidia-smi", "-L"], line, DRIVER_LIMIT)
        tool = _driver_tool() if code not in (0, TIMED_OUT) else None
        if tool:
            code = self._try([tool, "-L"], line, DRIVER_LIMIT)
        return None if code == TIMED_OUT else code == 0

    def _gpu_still_runs(self, line):
        """nvidia-smi が答えないときに、準備済みだった GPU 用の環境で、GPU の計算が今も通るか。

        nvidia-smi は、ドライバーの更新の途中などに、一時的に失敗する。その 1 回だけで CPU 用に移ると、
        使えていた GPU 用の環境が使われなくなる。計算が通れば GPU はあるので、GPU 用のまま進める。
        答えが返らないときは、GPU が無いとは言えない（ドライバーが固まっている）ので、環境を残して止まる。
        """
        if self.env not in self._was_ready or not self.python.is_file():
            return False
        line("nvidia-smi では GPU が見つかりませんでした。前に準備した GPU 用の環境で、GPU が動くかを確かめます。")
        if not self._runs(self.env, line):
            if self._code == TIMED_OUT:
                line("GPU の答えが返りません。")
                raise Failed("gpu", "stuck")
            # 起動もできない環境と、部品の欠けた環境は、このあと中止されても、準備済みに戻さない。
            # 起動の確認の間の中止では、まだ起動できないとは分からないので、印は確認のあとに付ける
            broken = _BROKEN.search("\n".join(self._output))
            if not broken and self._try([str(self.python), "-c", "import sys"], line, QUICK_LIMIT) == 0:
                self._no_gpu.add(self.env)
            self._not_running.add(self.env)
            if self.bundle and not self._beside and bundled_ai.gpu_marked(self.root / bundled_ai.GPU_FOLDER, bundled_ai.GPU_READY):
                self._beside = True  # 前の版の環境が壊れているだけのことがある。もう 1 つの準備済みの物でも確かめる
                self._unready()
                return self._gpu_still_runs(line)
            return False
        line("GPU が動いたので、GPU 用のまま進めます。")
        return True

    def _gpu_blocked(self, line):
        """この GPU が、入れる PyTorch では動かないと言い切れるときの理由。答えを待つ間も、中止を受け取る。"""
        from . import video_preflight
        answer, told = [], []
        thread = threading.Thread(target=lambda: answer.append(video_preflight.gpu_blocked(tell=told.append)), daemon=True)
        thread.start()
        while thread.is_alive():
            thread.join(0.1)
            if self.cancelled:
                raise Cancelled()
        for text in told:
            line(text)
        if self.cancelled:
            raise Cancelled()
        return answer[0] if answer else ""

    def _broken(self, error, line):
        """入れる途中か最後の確認での失敗が、前から残っている環境の部品の欠けや壊れのせいだと言い切れるか。

        言い切れない失敗（回線、取得先の拒否、GPU やドライバーの側、分からないエラー）で消すと、直らないうえに、
        入れ終わった部品を取り直すことになる。
        """
        text = last_error(self._output)
        if _known(error.cause) in _OUTSIDE:
            return False
        # 部品の読み込みの失敗は、包まれた形で届き、理由が次の行にあることがある
        start = max((at for at, shown in enumerate(self._output) if text and shown.strip()[:400] == text), default=0)
        if _BROKEN.search("\n".join(self._output[start:])):
            self._parts.pop(self.env, None)  # 壊れていると分かったので、このあと中止されても、準備済みに戻さない
            return True
        if error.cause not in CAUSES and _GPU_REFUSED.search(text):
            return False
        # 回線などの失敗では、時間を掛けない。書き込みの途中で電源が切れると、大きさが同じまま中身が空になるので、
        # 分からない失敗では、部品を入れる段でも中身まで見る
        contents = error.key in ("venv", "check") or error.cause not in CAUSES
        missing = self.missing_part()
        if missing:
            self._parts.pop(self.env, None)
        elif contents:
            line("入れた部品が壊れていないかを、1 つずつ確かめます。")
            missing = self.missing_part(contents=True)
        if missing:
            self._parts.pop(self.env, None)
            line(f"入れたはずのファイルが、無いか壊れています: {missing}")
        return bool(missing)

    def missing_part(self, contents=False):
        """pip が入れた記録（RECORD）にあるのに、無いか、途中までしか無いファイルを 1 つ返す。無ければ空。

        pip は、記録が残っているだけで「もう入っている」と答えるので、欠けたファイルは、入れ直しても戻らない。
        contents を付けると、大きさが同じまま中身だけが壊れたファイルも、記録のハッシュと比べて見つける。
        """
        return next((name for name, _ in self._missing(contents)), "")

    def _put_back(self, line):
        """準備済みだった環境のやり直しで、欠けたり壊れたりしている部品だけを入れ直す。

        最後の確認が読まない部品（短編の読み上げなど）が欠けていると、準備は何度でも通るのに、作成は同じ所で止まり続ける。
        確認が通って使えている環境なので、作り直さない。前の物を外さずに、上から入れる。
        """
        self.key = steps(self.mode)[4][0]  # ここでの失敗は、GPU を使えないせいではない。最後の確認の失敗だと、CPU 用に移ってしまう
        line("入れた部品が壊れていないかを、1 つずつ確かめます。")
        broken = {record.parent.name.removesuffix(".dist-info"): name for name, record in self._missing(contents=True)}
        for part, name in sorted(broken.items()):
            line(f"入れたはずのファイルが、無いか壊れています: {name}")
            package, _, version = part.rpartition("-")
            torch = package == "torch" or "+" in version
            index = (CPU_TORCH if self.mode == "cpu" else TORCH)[1:] if torch else []
            try:
                self._call([str(self.python), *PIP, "--ignore-installed", "--no-deps", f"{package}=={version}", *index], line)
            except Failed as error:
                if _known(error.cause) in _OUTSIDE:  # 回線や空きなど、直し方を伝えられる失敗。環境は、準備済みに戻る
                    raise
                line(f"{package} を入れ直せませんでした。ほかの部品は使えるので、準備を続けます。")

    def _missing(self, contents, folder=None, records="*.dist-info/RECORD"):
        """無いか壊れているファイルの（名前, 入れた記録の場所）を、順に返す。folder が無ければ、今の種類の環境を見る。"""
        folder = folder or self._site(self.env)
        if folder is None:
            return
        owner = {}
        sizes = {}  # 2 つの部品が同じファイルを入れることがあるので、記録にある大きさのうち、いちばん小さい物と比べる
        hashes = {}  # 同じ理由で、記録にあるハッシュのどれかに合えばよい
        for record in folder.glob(records):
            if self.cancelled:
                raise Cancelled()
            listed = False
            try:
                rows = list(csv.reader(record.read_text(encoding="utf-8").splitlines()))
            except (csv.Error, UnicodeDecodeError):
                rows = []
            except OSError:
                continue  # 読めないだけでは、壊れているとは言えない
            for row in rows:
                if len(row) == 3:
                    listed = True
                    # 大きさの無い行（あとで作られるファイル）と、環境の外から置き換わる Scripts の物は見ない
                    if len(row) == 3 and row[2].isdigit() and not row[0].startswith((".", "/")) and ":" not in row[0]:
                        sizes[row[0]] = min(int(row[2]), sizes.get(row[0], int(row[2])))
                        hashes.setdefault(row[0], set()).add(row[1])
                        owner[row[0]] = record
            if not listed:
                yield f"{record.parent.name}/{record.name}", record  # 記録そのものが壊れている（記録には、少なくとも自分の名前がある）
        base = _long(folder)
        for name, size in sizes.items():
            if self.cancelled:
                raise Cancelled()
            path = os.path.join(base, *name.split("/"))
            try:
                if os.stat(path).st_size < size:
                    yield name, owner[name]
                    continue
                if contents and all(one.startswith("sha256=") for one in hashes[name]):
                    with open(path, "rb") as part:
                        found = base64.urlsafe_b64encode(hashlib.file_digest(part, "sha256").digest()).decode().rstrip("=")
                    if f"sha256={found}" not in hashes[name]:
                        yield name, owner[name]
            except FileNotFoundError:
                yield name, owner[name]
            except OSError:
                pass  # 読めないだけでは、欠けているとは言えない

    def _venv(self, line):
        """環境を作る。前の環境があるときは、入っている部品を残したまま、Python だけをつなぎ直す。

        同梱の Python があれば、それから作る（何も取得しない）。作れないときは、uv で専用の Python を入れて作る。
        """
        if self._base:
            try:
                self._link([self._base, "-m", "venv", str(self.env)], line)
                return
            except Failed as error:
                if _known(error.cause) in _OUTSIDE - {"blocked", "removed", "busy"}:
                    raise  # 空きの不足など。別の Python から作っても、同じ所で止まる
                self._leave_bundle(line)
        if self._no_uv:
            self._ensure_uv(line, self._on_progress)
        self._link([str(self.uv), "venv", "--seed", "--python", MANAGED_PYTHON, "--python-preference", "only-managed",
                    *(["--no-cache"] if self._fresh else []), "--allow-existing", str(self.env)], line)

    def _leave_bundle(self, line):
        """この回は、同梱の Python から環境を作るのをやめ、uv で専用の Python を入れる道へ移る。"""
        line("同梱の Python から環境を作れないので、専用の Python を取得します。")
        self._base = None

    def _link(self, command, line):
        """環境を作るコマンドを動かし、環境のどこまで手を付けたかを覚える。"""
        before, first = self._stamp(self.env), self.env not in self._touched
        try:
            self._call(command, line)
            self._touched.add(self.env)
            if first and self.env in self._was_ready:
                self._parts[self.env] = self._part_names(self.env)
        finally:
            if self._stamp(self.env) != before:
                self._touched.add(self.env)

    def _pip_failure(self, line):
        """環境の Python と pip を動かしてみる。動けば None、動かなければ、その失敗を返す。"""
        try:
            self._call([str(self.python), "-m", "pip", "--version"], line, QUICK_LIMIT)
        except Failed as error:
            self._touched.add(self.env)  # 動かなかった環境は、もう一度動くと確かめるまで、準備済みに戻さない
            self._parts.pop(self.env, None)
            return error
        return None

    def _make_env(self, line):
        """環境を用意する。前の準備の残りを使ったときは True。"""
        reused, leftovers = self.env.exists(), self.env.exists() or self.python_dir.exists()
        unmade = None
        try:
            self._venv(line)
        except Failed as error:
            if _known(error.cause):
                raise
            if not leftovers:
                line("取得済みの控えが壊れていることがあるので、控えを使わずに、もう一度試します。")
                self._fresh = True
                self._venv(line)
                return False
            unmade = error
        if not leftovers:
            return False
        # uv は前に調べた Python の様子を覚えているので、ファイルが欠けていても成功する。残り物を使うときは動かして確かめる
        failure = self._pip_failure(line)
        if failure is None:
            if unmade is None:
                return reused
            if not self.missing_part():
                # 環境は動くので、uv の側の失敗。環境を消しても直らない。控えの壊れなら、控えを使わなければ通る
                line("取得済みの控えが壊れていることがあるので、控えを使わずに、もう一度試します。")
                self._fresh = True
                try:
                    self._venv(line)
                    return reused
                except Failed as error:
                    raise unmade from error
        elif _known(failure.cause) in _OUTSIDE:
            raise failure
        line("前の準備の残りが動かないので、専用の Python を入れ直します。")
        self._reinstall_python(line)
        if unmade is not None:  # つなぎ直しも失敗していたので、入れ直した Python でもう一度試す
            try:
                self._venv(line)
                unmade = None
            except Failed as error:
                if _known(error.cause):
                    raise
                unmade = error
        failure = self._pip_failure(line)
        if failure is None and unmade is None:
            return reused
        if reused and not (self.missing_part() if failure is None else self._broken(failure, line)):
            raise failure or unmade  # 環境が壊れている証拠が無い。消しても直るとは限らず、入れ終わった部品を失う
        line("Python を入れ直しても環境が直らないので、環境を作り直します。")
        self._remove_env()
        self._venv(line)
        return False

    def _reinstall_python(self, line):
        """専用の Python を入れ直す。GPU 用と CPU 用で共有しているので、消えた Visual C++ の DLL を、すぐに戻す。"""
        self._parts.clear()  # 途中で中止されると、Python が動くかどうかが分からない
        self._no_gpu.clear()  # 起動できたのは、入れ直す前の Python
        self._touched.add(self.env)  # 入れ直すほど動かなかった環境は、つなぎ直せても、最後の確認まで準備済みに戻さない
        if self._base:  # インストール先の物は入れ直せない。取得した Python につなぎ直す
            self._leave_bundle(line)
            self._venv(line)
            return
        try:
            self._call([str(self.uv), "python", "install", "--reinstall", MANAGED_PYTHON], line)
        finally:
            for name in (ENV_NAME, CPU_ENV_NAME):
                self._place_runtime(self.root / name, line)

    def _remove_env(self):
        """今の種類の環境のフォルダー（この準備が作った物）だけを消す。モデルや、もう一方の環境には触らない。"""
        def writable(function, path, _error):
            os.chmod(path, stat.S_IWRITE)  # 読み取り専用のファイルは、Windows では消せない
            function(path)
        self._was_ready.pop(self.env, None)
        self._fresh = True  # uv の控えは、環境とファイルを共有していて、いっしょに壊れていることがある。作り直しでは使わない
        folder = _long(self.env)
        for left in (2, 1, 0):
            if not os.path.lexists(folder):
                return
            try:
                shutil.rmtree(folder, onexc=writable)
                return
            except OSError as error:
                if not left:
                    self.log.append(f"前の環境を消せませんでした: {type(error).__name__}: {error}")
                    raise Failed(self.key, "busy") from error
                time.sleep(0.5)  # セキュリティーソフトの検査が終われば消せる

    def _place_runtime(self, env, line):
        """env が持つ Visual C++ の DLL を、専用の Python（python.exe）の隣に置く。

        環境の Scripts の python.exe は、専用の Python を起こすだけの物なので、Windows が DLL を探す
        「アプリのフォルダー」は、起こされる側になる。PC に古い版や、何も入っていないときも、ここの物が使われる。
        """
        try:
            config = (env / "pyvenv.cfg").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return
        found = re.search(r"(?m)^home\s*=\s*(.+?)\s*$", config)
        home = Path(found[1]) if found else None
        if home is not None and self.bundle and home.resolve() == Path(self.bundle).parent.resolve():
            return  # 同梱の Python の隣には、初めから置いてある
        if home is None or self.python_dir.resolve() not in home.resolve().parents:
            line("専用の Python ではないので、Visual C++ の部品は置きません。")
            return
        for name in RUNTIME_DLLS:
            source, target = env / "Scripts" / name, home / name
            try:
                if not source.is_file() or target.is_file() and filecmp.cmp(source, target, shallow=False):
                    continue
                part = target.with_suffix(".part")
                shutil.copyfile(source, part)
                os.replace(part, target)
                line(f"Visual C++ の部品を置きました: {name}")
            except OSError as error:
                # 動いている AI の処理が使っている間は替えられない。足りないかどうかは、最後の確認で分かる
                line(f"Visual C++ の部品を置けませんでした: {name} ({error})")

    def _ensure_uv(self, line, on_progress):
        self._no_uv = False
        if self.uv.is_file():
            code = self._try([str(self.uv), "--version"], line, QUICK_LIMIT)
            version = re.search(r"\buv (\d+\.\d+\.\d+)", "\n".join(self._output))
            if code == 0 and (not version or version[1] == UV_VERSION):
                return
            line("前に取得した uv が壊れているか、古い版なので、取得し直します。")
        line(f"uv を取得しています: {UV_URL}")
        archive = self.uv_dir / "uv.zip"
        for wait in (*RETRY_WAITS, None):
            try:
                self.uv_dir.mkdir(parents=True, exist_ok=True)
                self.fetch(UV_URL, archive, on_progress, lambda: self.cancelled)
                extract_uv(archive, self.uv_dir)
                archive.unlink(missing_ok=True)
                break
            except Cancelled:
                raise
            # urllib の失敗（URLError）も OSError。取得の途中で通信が切れたとき（IncompleteRead）は HTTPException
            except (OSError, zipfile.BadZipFile, http.client.HTTPException) as error:
                text = f"{type(error).__name__}: {error}"
                line(f"uv を取得できませんでした: {text}")
                cause = "removed" if isinstance(error, Removed) else find_cause([text], 0)
                if cause in _LINE and proxy_script() and self._other_way(cause, line):
                    if self._fetch_uv_with_curl(archive, line):
                        break
                    self._other_way(cause, line)  # 元のつなぎ方に戻し、待って取り直す
                if wait is not None and cause in (*_LINE, "busy"):
                    self._wait(wait, CAUSES[cause][0], line)
                    continue
                asked = self._other_way(cause, line)  # 替えたつなぎ方は、次の curl から使う
                if cause not in (*_LINE, "tls", "source") or not (self._fetch_uv_with_curl(archive, line) or (
                        asked and cause in _LINE and self._other_way(cause, line) and self._fetch_uv_with_curl(archive, line))):
                    raise Failed("python", _stated(cause, [text]) or text) from error
                break
        on_progress(100)

    def _fetch_uv_with_curl(self, archive, line):
        """Windows に付いている curl.exe で uv を取得する。取得できたら True。

        Python が信じるのは、Windows に今ある証明書だけ。curl.exe は Windows の検証を通すので、
        まだ取り寄せていない証明書の相手や、Windows の設定だけでつながる回線でも取得できる。
        """
        line("Windows の curl で、もう一度取得します。")
        archive.unlink(missing_ok=True)
        # 返事をしない中継サーバーを、何分も待たない
        command = ["curl.exe", "-fsSL", "--retry", "2", "--connect-timeout", "20",
                   "--speed-limit", "1", "--speed-time", "60", "-o", str(archive), UV_URL]
        if self._try(command, line) != 0:
            # 通信を検査する会社の回線では、証明書は正しくても、失効の一覧を取れないことがある（ブラウザーは、そのまま通す）
            if not re.search(r"0x8009201[23]|CRYPT_E_(NO_REVOCATION_CHECK|REVOCATION_OFFLINE)", "\n".join(self._output)):
                return False
            line("証明書の失効の一覧を取れないので、取れる分だけを確かめて、もう一度取得します。")
            if self._try([*command[:1], "--ssl-revoke-best-effort", *command[1:]], line) != 0:
                return False
        try:
            extract_uv(archive, self.uv_dir)
            archive.unlink(missing_ok=True)
        except (OSError, zipfile.BadZipFile) as error:
            line(f"uv を取り出せませんでした: {type(error).__name__}: {error}")
            return False
        return True


def _former_in_use(root, python):
    """前の版の「AI の準備」が作った GPU 用の環境（gpu-1.4）を、いま使っているか。

    準備済みの印が無い物は、部品が途中までしか入っていないことがあり、動かしてみても足りない部品の全部には気付けない。
    そのまま使わず、中の PyTorch だけを、部品のそろった同梱の一式へ移す。
    """
    from .ai_movie import _base_gone
    return (root / ENV_NAME / "ready").is_file() and python.is_file() and not _base_gone(root / ENV_NAME)


def _torch_names(site):
    """環境の部品のフォルダーにある PyTorch が、今の版（CUDA 版、同梱の Python と同じ版の Python 用）なら、その一式の名前。違えば空。

    名前は、入れた記録（RECORD）の先頭のフォルダーから決める。記録は、pip が入れ終わったときに書く。
    最後は記録のフォルダー。これが元の所にある間は、残りを移し終えていない。
    """
    info = site / TORCH_INFO
    try:
        fits = f"Tag: cp{PYTHON.replace('.', '')}-" in (info / "WHEEL").read_text(encoding="utf-8")
        files = [row[0] for row in csv.reader((info / "RECORD").read_text(encoding="utf-8").splitlines()) if row]
    except (OSError, ValueError, csv.Error):
        return []
    names = {name.split("/")[0] for name in files if not name.startswith((".", "/")) and ":" not in name}
    names -= {TORCH_INFO, "__pycache__"}
    if not fits or "torch" not in names or any("\\" in name or not (site / name).exists() for name in names):
        return []
    return [*sorted(names), TORCH_INFO]


def placed(root):
    """GPU 用の PyTorch を、もう取得し終わっている見込みか（前の版で作った環境か、gpu-parts）。残るのは、移すことと、動くかの確認だけ。"""
    return (_former_in_use(root, root / ENV_NAME / "Scripts" / "python.exe")
            or bundled_ai.gpu_marked(root / bundled_ai.GPU_FOLDER, bundled_ai.GPU_INSTALLED)
            or bool(_torch_names(root / ENV_NAME / "Lib" / "site-packages")))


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


COPY = "記録をコピー"
LEAD_END = "終わるまでこの画面を開いたままにしてください。"


class GpuSetupDialog(QDialog):
    """AI の準備を進める画面。手順ごとの進み具合、出力の末尾、中止、失敗の理由を出す。"""

    finished_with = Signal(str)

    def __init__(self, parent=None, *, setup=None, autostart=True, done_note=""):
        """done_note は、準備が成功したときの文の最後に足す 1 文（閉じたあとに続く動きがある所から開くとき）。

        できた環境の種類（"gpu"・"cpu"）で文を変えるときは、種類を受け取って文を返す関数を渡す。"""
        super().__init__(parent)
        self.setWindowTitle("AI の準備  |  MovieMaker")
        self.resize(680, 600)
        keep_inside(self)
        self.done_note = done_note
        self._make_setup = (lambda: setup) if setup else self._default_setup
        self.thread = None
        self.result = None
        self._close_after = False
        self._closed = False
        self.draw = False  # 準備をやめて、AI 作画で作ることにしたか。閉じたあとに、開いた側が続ける
        self._current = -1

        root = QVBoxLayout(self)
        root.addWidget(QLabel("AI の準備", objectName="heading"))
        self.lead = QLabel(self._lead_text() + LEAD_END)
        self.lead.setWordWrap(True)
        root.addWidget(self.lead)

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
        self._mode = "gpu"
        # 飛ばす手順（PyTorch の取得など）を並べると、これから大きな取得が始まるように見える
        if self._only_checks():
            self._mode, self._shown = "cpu", CHECK_ROWS
        elif bundled_ai.find():
            self._shown = CHECK_ROWS if self._placed() else BESIDE_ROWS
        else:
            self._shown = ALL_ROWS
        self._list_steps()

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
        # 準備が止まっても、固まって進まなくても、最初の動画へ進める出口。動いている間も押せる
        from .getting_started import DrawInstead, can_draw
        self.exit = DrawInstead(self.draw_instead) if can_draw() else None
        if self.exit:
            root.addWidget(self.exit)
            self.KEEP_ROWS = 2  # 低い画面でも、出口を、下のボタンと同じく、いつも見せておく（window_fit）

        row = QHBoxLayout()
        self.copy_button = QPushButton(COPY)
        self.copy_button.setToolTip("止まるまでの出力を、ユーザー名と PC の名前を伏せてコピーします。")
        self.copy_button.setAutoDefault(False)
        self.copy_button.clicked.connect(self.copy_record)
        self.copy_button.setVisible(False)
        row.addWidget(self.copy_button)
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
    def _only_checks():
        """同梱の部品が動くかを確かめるだけで終わる見込みか（GPU を使えないと分かっている PC）。"""
        from . import video_preflight
        return bool(bundled_ai.find()) and bool(video_preflight.known_blocked() or video_preflight.nvidia_absent())

    @staticmethod
    def _placed():
        root = data_root()
        return root is not None and placed(root)

    def _list_steps(self):
        """通る見込みの手順だけを、並べた順の番号で出す。同梱の部品を使えず、環境を作る道に移ったら、上の説明も合わせる。"""
        if self._shown == ALL_ROWS:
            self.lead.setText(self._lead_text(bundled=False) + LEAD_END)
        for row, (_, name) in enumerate(steps(self._mode)):
            shown = row in self._shown
            for part in (self.marks[row], self.names[row], self.bars[row]):
                part.setVisible(shown)
            if shown:
                self.names[row].setText(f"{list(self._shown).index(row) + 1}. {name}")

    @staticmethod
    def _lead_text(bundled=True):
        """これから何をするかの文。GPU を使えないと分かっている PC に、GPU 用の部品の取得を予告しない。"""
        if not bundled or not bundled_ai.find():
            return ("AI の機能（立ち絵の待機、AI 作画、相談、動画モデル）を動かす部品を入れます。"
                    "NVIDIA の GPU がある PC では GPU 用、無い PC では CPU 用の環境を作ります。回線によって 10〜30 分かかります。")
        ready = "立ち絵の待機、AI 作画、相談は、準備なしで使えます。"
        if GpuSetupDialog._only_checks():
            return ready + ("この PC では、動画モデルに使える NVIDIA の GPU が見つからないので、"
                            "アプリに同梱の部品が動くかを確かめます。部品が動けば、取得する物はありません。")
        if GpuSetupDialog._placed():
            return ready + ("ここでは、前に入れた NVIDIA の GPU 用の部品が動くかを確かめます。部品が動けば、取得する物はありません。"
                            "壊れているときは、GPU 用の PyTorch（約 3.5 GB）を入れ直します。")
        return ready + ("ここでは、MiniMax H3 や Wan 2.2 A14B などの動画モデルを使うために、NVIDIA の GPU 用の部品を入れます。"
                        "取得するのは PyTorch（約 3.5 GB）だけで、回線によって 10〜30 分かかります。")

    @staticmethod
    def _default_setup():
        return GpuSetup(data_root(), requirements_file(), bundle=bundled_ai.find())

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
        self.copy_button.setVisible(False)
        self.copy_button.setText(COPY)
        self.cancel_button.setEnabled(True)
        self.close_button.setEnabled(False)
        for mark, bar in zip(self.marks, self.bars):
            mark.setText("○")
            bar.setValue(0)
        self._on_mode("gpu")
        self._current = -1
        if self.exit:
            self.exit.show()
            self.exit.lead_with(False)
            self.close_button.setDefault(True)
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

    def draw_instead(self):
        """「AI 作画で作る」。動いている準備は、止めてから閉じる。"""
        self.draw = True
        self.exit.button.setEnabled(False)
        self.close()

    def cancel(self):
        if self.running():
            self.cancel_button.setEnabled(False)
            self.message.setText("中止しています…")
            self.setup.cancel()

    def _on_step(self, index):
        self._follow_rows()
        if index not in self._shown:  # 同梱の部品が動かず、環境を作る道に移った
            self._shown = BESIDE_ROWS if index in BESIDE_ROWS else ALL_ROWS
            self._list_steps()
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
        self._mode = mode
        self._follow_rows()
        self._list_steps()

    def _follow_rows(self):
        """準備が通る道を替えたら、並べる手順も合わせる。"""
        rows = getattr(getattr(self, "setup", None), "rows", None)
        if rows and rows != self._shown:
            self._shown = rows
            self._list_steps()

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
            if result != "cancelled":  # 自分で中止した人は、画面を見ている
                try:
                    from .getting_started import call_attention
                    call_attention(self)
                except Exception:
                    debuglog.write("AI の準備: 終わったことをタスクバーで知らせられませんでした", traceback.format_exc())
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
        from .getting_started import accent
        setup = getattr(self, "setup", None)
        mode, fallback = getattr(setup, "mode", "gpu"), getattr(setup, "fallback", False)
        if result == "ok":
            for mark, bar in zip(self.marks, self.bars):
                mark.setText("✓")
                bar.setValue(100)
            note = self.done_note(mode) if callable(self.done_note) else self.done_note
            self.message.setText(done_text(mode, fallback) + ("\n" + note if note else ""))
            if self.exit:
                self.exit.hide()
        else:
            if 0 <= self._current < len(self.marks):
                self.marks[self._current].setText("×")
            log = debuglog.log_file()
            kept = "\n" + KEPT if getattr(setup, "kept", False) else "\n" + BUNDLED_KEPT if getattr(setup, "spare", False) else ""
            self.message.setText(f"{failure_text(result, mode, fallback)}{kept}\n詳しい記録: {log}")
            self.retry_button.setVisible(result != "unsupported")
            self.copy_button.setVisible(result not in ("unsupported", "cancelled"))
            if self.exit:  # 止まった準備を繰り返させるより、いま作れる方を勧める
                self.exit.lead_with(True)
                accent(self.retry_button, False)
                self.exit.button.setDefault(True)
                self.exit.button.setFocus()

    def copy_record(self):
        """止まった準備の記録を、名前を伏せてクリップボードに入れる。"""
        QApplication.clipboard().setText(
            report_text(self.result, getattr(self.setup, "log", ()), getattr(self.setup, "root", None)))
        self.copy_button.setText("コピーしました")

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
