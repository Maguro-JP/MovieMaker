"""Windows 動画モデルの事前調査。ドライバ照会のみで取得や推論をしない。"""
from __future__ import annotations

from dataclasses import dataclass
import csv
import os
import re
from pathlib import Path
import shutil
import subprocess
import threading


@dataclass(frozen=True)
class NvidiaDevice:
    name: str
    total_mib: int
    free_mib: int


def parse_devices(output: str) -> tuple[NvidiaDevice, ...]:
    result = []
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) != 3:
            continue
        name, total, free = row
        try:
            total_mib, free_mib = int(total), int(free)
        except ValueError:
            continue
        if name.strip() and 0 <= free_mib <= total_mib and total_mib > 0:
            result.append(NvidiaDevice(name.strip(), total_mib, free_mib))
    return tuple(result)


def _driver_tool() -> str | None:
    if os.name != "nt":
        return shutil.which("nvidia-smi")
    roots = ((os.environ.get("SystemRoot"), ("System32",)),
             (os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles"),
              ("NVIDIA Corporation", "NVSMI")))
    for root, directories in roots:
        if root:
            tool = Path(root).joinpath(*directories, "nvidia-smi.exe")
            if tool.is_absolute() and tool.is_file():
                return str(tool)
    return None


def inspect_nvidia() -> tuple[NvidiaDevice, ...]:
    exe = _driver_tool()
    if not exe:
        return ()
    try:
        process = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, errors="replace", timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return ()
    return parse_devices(process.stdout) if process.returncode == 0 else ()


def nvidia_absent() -> bool:
    """NVIDIA の GPU が無いと言い切れるか。「AI の準備」と同じ問い合わせ（nvidia-smi -L）で見る。

    答えが遅いときや、起動できないときは、分からないので False を返す（GPU のある PC を止めない）。
    known_blocked が裏で聞いている間と、聞き終えたあとは、待たずに、いま分かっている答えを返す。
    """
    exe = _driver_tool() or shutil.which("nvidia-smi")
    if not exe or _known.absent:
        return True
    if _known.answer is not None or asking():
        return False
    return _no_device(exe, 3)


def _no_device(exe, timeout):
    try:
        return subprocess.run([exe, "-L"], capture_output=True, timeout=timeout,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode != 0
    except (OSError, subprocess.TimeoutExpired):
        return False


# 「AI の準備」で入れる PyTorch（2.8.0 の CUDA 12.8 版、Windows 用）が支える、いちばん古い世代（compute capability）。
# wheel に入っているのは sm_61・70・75・80・86・90・100・120
OLDEST_GPU = (6, 1)
# CUDA 12 を動かせる、いちばん古い Windows 用ドライバー（CUDA 12.0 GA の値）。これより古い物は CUDA 11 までしか動かせない
OLDEST_DRIVER = (527, 41)


# 527.41 まで上げられない古いドライバーは、世代（compute_cap）を答えられないことがある。そのときは、名前で見分ける。
# NVIDIA の一覧（https://developer.nvidia.com/cuda-legacy-gpus）で、OLDEST_GPU に届かない世代の名前
_OLD_NAMES = re.compile(r"GeForce (?:(?:GTX?|GTS) )?\d{3}(?!\d)|GeForce GTX TITAN|Quadro (?:[KM]?\d{3,4}|FX|NVS)(?!\d)|Tesla [CKM]\d|NVS \d")


def gpu_blocked(tell=lambda text: None, timeout=3, unknown=""):
    """NVIDIA の GPU が、入れる PyTorch では動かないと言い切れるときの理由。言い切れないときは空。

    "gpu_model" は支えない世代、"old_driver" は古すぎるドライバー（gpu_setup.CAUSES のキー）。
    数 GB を取得する前に伝えるための物。答えが無い、読めない、知らない世代のときは止めない（最後の確認で分かる）。
    tell には、聞いたコマンドと答えを渡す（判定が誤っていたときに、記録から確かめられるように）。
    unknown は、答えをもらえなかったときに返す値。画面のスレッドでは、待たない known_blocked() を使う。
    """
    exe = _driver_tool() or shutil.which("nvidia-smi")
    if not exe:
        return ""
    for fields in ("driver_version,compute_cap,name", "driver_version,name"):  # 古い nvidia-smi は、世代を答えられない
        command = [exe, f"--query-gpu={fields}", "--format=csv,noheader"]
        tell("> " + subprocess.list2cmdline(command))
        try:
            process = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=timeout,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as error:
            tell(f"{type(error).__name__}: {error}")
            return unknown
        tell((process.stdout + process.stderr).strip()[:2000])
        if process.returncode == 0:
            break
    else:
        return unknown

    def version(text):
        found = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)*", text.strip())
        return found and (int(found[1]), int(found[2]))
    rows = [line.split(",") for line in process.stdout.splitlines() if line.strip()]
    models = [version(row[1]) if len(row) > 1 else None for row in rows]
    # 1 枚でも使えるなら、PyTorch はそれを使う
    if rows and all(model < OLDEST_GPU if model else _OLD_NAMES.search(row[-1]) for row, model in zip(rows, models)):
        return "gpu_model"
    drivers = [version(row[0]) for row in rows]
    if drivers and all(driver and driver < OLDEST_DRIVER for driver in drivers):
        return "old_driver"
    return ""


class _Known:
    """gpu_blocked の答えと、GPU が無いと言い切れるかを、裏で 1 回だけ聞いて覚える。"""

    def __init__(self):
        self.answer, self.absent, self.thread, self.lock = None, False, None, threading.Lock()

    def ask(self, exe):
        answer = gpu_blocked(timeout=15, unknown=None)  # 裏なので、起動の直後の遅い答えも待てる
        if answer is None:
            self.absent = _no_device(exe, 15)
        self.answer = answer


_known = _Known()


def asking() -> bool:
    """known_blocked の答えを、いま聞いているところか。"""
    thread = _known.thread
    return thread is not None and thread.is_alive()


def known_blocked() -> str:
    """いま分かっている gpu_blocked の答え。待たないので、画面のスレッドから呼べる。

    まだ聞いていなければ裏で聞き始め、今回は空（分からない）を返す。答えをもらえなかったときは、次に呼ばれたときに聞き直す。
    """
    exe = _driver_tool() or shutil.which("nvidia-smi")
    if not exe:
        return ""
    with _known.lock:
        if _known.answer is None and not _known.absent and not asking():
            _known.thread = threading.Thread(target=_known.ask, args=(exe,), daemon=True)
            _known.thread.start()
    return _known.answer or ""


def describe(devices: tuple[NvidiaDevice, ...]) -> str:
    if not devices:
        return "NVIDIA GPUを確認できませんでした。動画生成モデルは自動取得しません。素材編集はそのまま使えます。"
    device = max(devices, key=lambda d: d.free_mib)
    card = (f"{device.name}：VRAM {device.total_mib / 1024:.1f} GiB、"
            f"空き {device.free_mib / 1024:.1f} GiB。")
    if device.total_mib >= 12000 and device.free_mib >= 11 * 1024:
        hint = "Wan 2.2 A14B に勧める VRAM（12 GB 以上）を満たします。CUDA・BF16と実生成の検証は別に必要です。"
    elif device.total_mib >= 8000:
        hint = "低メモリ向けの例はありますが、MovieMakerではまだ動作確認していません。"
    else:
        hint = "この構成で使える動画生成モデルは未確認です。"
    return card + hint
