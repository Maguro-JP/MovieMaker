"""AI 作画に失敗した GPU を覚え、同じ状態の間は、始めから CPU で作画できるようにする。

覚えておかないと、GPU で動かない PC は、作成のたびに失敗を待ってから CPU で描き直すことになる。
GPU、ドライバーの版、AI 用の環境のどれかが変わると、失敗の原因も変わったかもしれないので、もう一度 GPU から試す。
"""
import json
import os
from pathlib import Path
import shutil
import subprocess

from . import debuglog, video_preflight

NAME = "gpu-failed.json"
_remembered = None  # ファイルに残せない PC でも、アプリを開いている間は覚えておく


def _file():
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "MovieMaker" / NAME if local else None


def installed():
    """いまの GPU の名前とドライバーの版。答えをもらえなければ空。"""
    tool = video_preflight._driver_tool() or shutil.which("nvidia-smi")
    if not tool:
        return ""
    try:
        done = subprocess.run([tool, "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True,
                              errors="replace", timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def _environment(python):
    """AI 用の環境の印。「AI の準備」をやり直すと変わる。"""
    try:
        made = (Path(python).parent.parent / "ready").stat().st_mtime_ns
    except OSError:
        made = 0
    return [str(python), made]


def _read():
    path = _file()
    try:
        found = json.loads(path.read_text(encoding="utf-8")) if path else None
    except (OSError, ValueError):
        found = None
    return found if isinstance(found, dict) else _remembered


def known(python):
    """この環境と、いまの GPU の組み合わせが、前に失敗しているか。GPU に聞くのは、失敗を覚えているときだけ。"""
    found = _read()
    if not found or found.get("environment") != _environment(python):
        return False
    now = installed()
    return not now or now == found.get("gpu")


def remember(python):
    global _remembered
    _remembered = {"environment": _environment(python), "gpu": installed()}
    debuglog.write("この GPU では作画できなかったため、次から CPU で作画します", json.dumps(_remembered, ensure_ascii=False))
    path = _file()
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_remembered, ensure_ascii=False), encoding="utf-8")
    except OSError as error:
        debuglog.write("GPU の失敗を記録できませんでした", f"{type(error).__name__}: {error}")


def forget():
    global _remembered
    _remembered = None
    path = _file()
    if path is not None:
        path.unlink(missing_ok=True)
