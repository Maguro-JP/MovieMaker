"""この PC で起きた失敗を覚え、同じ状態の間は、同じ失敗を繰り返さないようにする。

%LOCALAPPDATA%\\MovieMaker の JSON に残す。残せない PC でも、アプリを開いている間は覚えておく。
"""
import json
import os
from pathlib import Path

from . import debuglog

_kept = {}  # 名前ごとの、このアプリが最後に書いた中身。消した物は None


def _file(name):
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "MovieMaker" / name if local else None


def environment(python):
    """AI 用の環境の印。「AI の準備」をやり直すと変わる。"""
    from . import bundled_ai
    # 同梱の Python で GPU を使うときの印は、GPU 用の PyTorch の置き場にある
    parts = bundled_ai.gpu_parts() if bundled_ai.is_bundled(python) else None
    try:
        made = (Path(parts) if parts else Path(python).parent.parent).joinpath("ready").stat().st_mtime_ns
    except OSError:
        made = 0
    return [str(python), made]


def read(name):
    """覚えている中身（辞書）。無ければ None。"""
    if name in _kept:
        return _kept[name]
    path = _file(name)
    try:
        found = json.loads(path.read_text(encoding="utf-8")) if path else None
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def write(name, found, lasting=True):
    """覚える。lasting が偽なら、アプリを閉じるまでだけにする。"""
    forget(name)
    _kept[name] = found
    path = _file(name)
    if path is None or not lasting:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(found, ensure_ascii=False), encoding="utf-8")
    except OSError as error:
        debuglog.write("失敗の記録を残せませんでした", f"{name}: {type(error).__name__}: {error}")


def forget(name):
    if read(name) is None:
        return
    _kept[name] = None
    path = _file(name)
    try:
        if path is not None:
            path.unlink(missing_ok=True)
    except OSError as error:
        debuglog.write("失敗の記録を消せませんでした", f"{name}: {type(error).__name__}: {error}")
