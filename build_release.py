"""配布物（Release に添付する zip）をビルドする。

使い方: python3 build_release.py
出力: dist/MovieMaker-v<版>.zip

中身は「展開してそのまま実行できる一式」: moviemaker パッケージ、
README・CHANGELOG・VERSION、起動スクリプト（CLI 用と画面用、
sh と bat）。実行に要るのは Python 3 と ffmpeg。
"""
from __future__ import annotations

import os
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))

_SH = '#!/bin/sh\ncd "$(dirname "$0")"\nexec python3 -m moviemaker "$@"\n'
_SH_SERVER = '#!/bin/sh\ncd "$(dirname "$0")"\nexec python3 -m moviemaker.server\n'
_BAT = '@echo off\r\ncd /d "%~dp0"\r\npython -m moviemaker %*\r\n'
_BAT_SERVER = '@echo off\r\ncd /d "%~dp0"\r\npython -m moviemaker.server\r\n'

LAUNCHERS = {
    "moviemaker.sh": _SH,
    "moviemaker.bat": _BAT,
    "moviemaker-server.sh": _SH_SERVER,
    "moviemaker-server.bat": _BAT_SERVER,
}

FILES = ["README.md", "CHANGELOG.md", "VERSION", "licenses/Depth-Anything-V2.txt", "licenses/PP-MobileSeg.txt"]


def build() -> str:
    with open(os.path.join(ROOT, "VERSION"), encoding="utf-8") as f:
        version = f.read().strip()
    name = f"MovieMaker-v{version}"
    dist = os.path.join(ROOT, "dist")
    os.makedirs(dist, exist_ok=True)
    out = os.path.join(dist, name + ".zip")
    pkg_dir = os.path.join(ROOT, "moviemaker")
    members = []
    for fn in sorted(os.listdir(pkg_dir)):
        if fn.endswith((".py", ".onnx")):  # .onnx は、絵を動かすときのモデル（tools/build_models.py depth と scene が置く）
            members.append((os.path.join(pkg_dir, fn), f"{name}/moviemaker/{fn}"))
    for fn in FILES:
        members.append((os.path.join(ROOT, fn), f"{name}/{fn}"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in members:
            z.write(src, arc)
        for fn, text in LAUNCHERS.items():
            info = zipfile.ZipInfo(f"{name}/{fn}")
            if fn.endswith(".sh"):
                info.external_attr = 0o755 << 16
            z.writestr(info, text)
    return out


if __name__ == "__main__":
    print(build())
