"""この PC で起きた失敗を覚え、同じ状態の間は、同じ失敗を繰り返さないようにする。

%LOCALAPPDATA%\\MovieMaker の JSON に残す。残せない PC でも、アプリを開いている間は覚えておく。
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

from . import debuglog

_kept = {}  # 名前ごとの、このアプリが最後に書いた中身。消した物は None


def _file(name):
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "MovieMaker" / name if local else None


def environment(python):
    """AI 用の環境の印。「AI の準備」をやり直すか、自分で用意した Python の部品を入れ替えると変わる。

    2 つ目の値が 0 なら、変わったことを見分けられない環境。
    """
    from . import bundled_ai
    bundled = bundled_ai.is_bundled(python)
    # 同梱の Python で GPU を使うときの印は、GPU 用の PyTorch の置き場にある
    parts = bundled_ai.gpu_parts() if bundled else None
    try:
        made = (Path(parts) if parts else Path(python).parent.parent).joinpath("ready").stat().st_mtime_ns
    except OSError:
        made = 0 if bundled else _installed(python)
    return [str(python), made]


def _installed(python):
    """準備済みの印が無い（自分で用意した）Python に、入っている部品の印。PyTorch の置き場が分からなければ 0。

    pip は、部品を入れ替えると、記録のフォルダー（*.dist-info）を作り直す。Python を起動すると、作成のたびに待たせるので、
    フォルダーを見るだけにする。
    """
    found, seen = [], False
    for site in _sites(Path(shutil.which(str(python)) or python)):
        try:
            with os.scandir(site) as entries:
                found += [(entry.name, entry.stat().st_mtime_ns) for entry in entries if entry.name.endswith("-info")]
        except OSError:
            continue
        try:
            about = (site / "torch" / "__init__.py").stat()
        except OSError:
            continue
        found.append((about.st_size, about.st_mtime_ns))
        seen = True
    return hashlib.sha256(repr(sorted(map(str, found))).encode()).hexdigest() if seen else 0


def _sites(python):
    """部品の置き場になり得るフォルダー。"""
    home = python.parent.parent  # Scripts/python.exe・bin/python の 2 つ上が環境のフォルダー
    sites = [home / "Lib" / "site-packages", *home.glob("lib/python3*/site-packages"),
             python.parent / "Lib" / "site-packages"]  # 普通に入れた Python は、python.exe の隣
    # 管理者でない利用者の pip と、Microsoft Store の Python は、利用者のフォルダーに入れる
    for name, pattern in (("APPDATA", "Python/Python3*/site-packages"),
                          ("LOCALAPPDATA", "Packages/PythonSoftwareFoundation.Python*/LocalCache/local-packages/Python3*/site-packages")):
        if folder := os.environ.get(name):
            sites += Path(folder).glob(pattern)
    sites += [Path(folder) for folder in os.environ.get("PYTHONPATH", "").split(os.pathsep) if folder]
    return list(dict.fromkeys(sites))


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
