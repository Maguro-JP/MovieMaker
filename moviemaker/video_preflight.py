"""Windows 動画モデルの事前調査。ドライバ照会のみで取得や推論をしない。"""
from __future__ import annotations

from dataclasses import dataclass
import csv
import os
import re
from pathlib import Path
import shutil
import subprocess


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
    """
    exe = _driver_tool() or shutil.which("nvidia-smi")
    if not exe:
        return True
    try:
        return subprocess.run([exe, "-L"], capture_output=True, timeout=3,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode != 0
    except (OSError, subprocess.TimeoutExpired):
        return False


# 「AI の準備」で入れる PyTorch（2.8.0 の CUDA 12.8 版、Windows 用）が支える、いちばん古い世代（compute capability）。
# wheel に入っているのは sm_61・70・75・80・86・90・100・120
OLDEST_GPU = (6, 1)
# CUDA 12 を動かせる、いちばん古い Windows 用ドライバー（CUDA 12.0 GA の値）。これより古い物は CUDA 11 までしか動かせない
OLDEST_DRIVER = (527, 41)


def gpu_blocked() -> str:
    """NVIDIA の GPU が、入れる PyTorch では動かないと言い切れるときの理由。言い切れないときは空。

    "gpu_model" は支えない世代、"old_driver" は古すぎるドライバー（gpu_setup.CAUSES のキー）。
    数 GB を取得する前に伝えるための物。答えが無い、読めない、知らない世代のときは止めない（最後の確認で分かる）。
    """
    exe = _driver_tool() or shutil.which("nvidia-smi")
    if not exe:
        return ""
    for fields in ("driver_version,compute_cap", "driver_version"):  # 古い nvidia-smi は、世代（compute_cap）を答えられない
        try:
            process = subprocess.run([exe, f"--query-gpu={fields}", "--format=csv,noheader"], capture_output=True, text=True,
                                     errors="replace", timeout=3, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired):
            return ""
        if process.returncode == 0:
            break
    else:
        return ""
    rows = [[re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)*", value.strip()) for value in line.split(",")]
            for line in process.stdout.splitlines() if line.strip()]
    values = [[found and (int(found[1]), int(found[2])) for found in row] for row in rows]
    models = [row[1] if len(row) > 1 else None for row in values]
    if models and all(model and model < OLDEST_GPU for model in models):  # 1 枚でも使えるなら、PyTorch はそれを使う
        return "gpu_model"
    if values and all(row[0] and row[0] < OLDEST_DRIVER for row in values):
        return "old_driver"
    return ""


def describe(devices: tuple[NvidiaDevice, ...]) -> str:
    if not devices:
        return "NVIDIA GPUを確認できませんでした。動画生成モデルは自動取得しません。素材編集はそのまま使えます。"
    device = max(devices, key=lambda d: d.free_mib)
    card = (f"{device.name}：VRAM {device.total_mib / 1024:.1f} GiB、"
            f"空き {device.free_mib / 1024:.1f} GiB。")
    if device.total_mib >= 12000 and device.free_mib >= 11 * 1024:
        hint = "Wan 2.1 のメモリ条件の目安を満たします。CUDA・BF16と実生成の検証は別に必要です。"
    elif device.total_mib >= 8000:
        hint = "低メモリ向けの例はありますが、MovieMakerではまだ動作確認していません。"
    else:
        hint = "この構成で使える動画生成モデルは未確認です。"
    return card + hint
