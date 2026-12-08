"""配布とPRで共用する、公開なしのローカルビルド・動作確認。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8771"


def build() -> Path:
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm",
                    "--name", "MovieMaker", "--paths", str(ROOT),
                    "--collect-data", "imageio_ffmpeg", "tools/packaged_app.py"],
                   cwd=ROOT, check=True)
    return ROOT / "dist" / "MovieMaker" / ("MovieMaker.exe" if os.name == "nt" else "MovieMaker")


def smoke(exe: Path) -> None:
    env = os.environ.copy()
    env.pop("IMAGEIO_FFMPEG_EXE", None)
    # システムのFFmpegへのフォールバックで誤って合格しないようにする。
    env["PATH"] = str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32") if os.name == "nt" else ""
    with TemporaryDirectory() as scratch, subprocess.Popen([str(exe)], cwd=scratch, env=env) as process:
        try:
            deadline = time.monotonic() + 60
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(URL + "/", timeout=2) as response:
                        page = response.read()
                    if b"<title>MovieMaker</title>" not in page:
                        raise RuntimeError("別のアプリが MovieMaker のポートで応答しました")
                    break
                except (URLError, TimeoutError):
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"MovieMaker が起動しませんでした: {process.poll()}")
            body = json.dumps(dict(instruction="a red ball", width=64, height=48,
                                   fps=8, seconds=0.5, keyframes=2)).encode()
            with urlopen(Request(URL + "/api/make", data=body,
                                 headers={"Content-Type": "application/json"}), timeout=30) as response:
                result = json.load(response)
            with urlopen(URL + result["video"], timeout=10) as response:
                if response.read(12)[4:8] != b"ftyp":
                    raise RuntimeError("同梱 FFmpeg が有効な MP4 を出力しませんでした")
            print("Packaged MovieMaker: server and bundled FFmpeg export OK")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == "__main__":
    smoke(build())
