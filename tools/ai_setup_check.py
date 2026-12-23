"""CI 用: 「AI の準備」を、NVIDIA の GPU が無い Windows で最後まで実際に動かして確かめる。

確かめること:
  1. Python が入っていない PC と同じ道（uv で専用の Python 3.12 を入れる）で、CPU 用の環境ができる
  2. アプリが、その環境を AI 用の Python として見つける（配布版でない起動でも）
  3. その環境で、AI の処理のスクリプトが部品の不足なく読み込める

py ランチャーと uv.exe は Windows でしか動かないので、手元の Linux ではなく CI の Windows で動かす。
使い方: python tools/ai_setup_check.py
"""
import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moviemaker import ai_movie, getting_started, gpu_setup  # noqa: E402

# 読み込むだけで処理が始まらないスクリプト（__main__ の中だけで動く物）
IMPORTABLE = ("generate_ai", "chat_worker", "story_worker")


class NoPyLauncher(gpu_setup.ProcessRunner):
    """py ランチャーが無い PC と同じ道を通す（CI のランナーには Python が入っているため）。"""

    def __call__(self, command, on_line):
        if command[0] == "py":
            on_line("（確認用）py ランチャーは無い物として進めます")
            return 9009
        return super().__call__(command, on_line)


def main():
    if not gpu_setup.available():
        raise SystemExit("この確認は Windows で動かします（アプリ内の準備が使える所だけ）。")
    setup = gpu_setup.GpuSetup(gpu_setup.data_root(), gpu_setup.requirements_file(), runner=NoPyLauncher())
    result = setup.run(on_line=lambda text: print(text, flush=True))
    if result != "ok":
        raise SystemExit(f"AI の準備が「{result}」で止まりました。\n{gpu_setup.failure_text(result, setup.mode, setup.fallback)}")
    if setup.mode != "cpu":
        raise SystemExit("NVIDIA の GPU が無いランナーなのに、GPU 用の環境になりました。")
    python, kind = ai_movie.managed_python()
    if (python, kind) != (str(setup.python), "cpu"):
        raise SystemExit(f"作った環境を見つけられません: {python!r} {kind!r}")
    if ai_movie.ai_python() != python:
        raise SystemExit(f"AI 用の Python が、作った環境になりません: {ai_movie.ai_python()!r}")
    state = getting_started.ai_state()
    if state[0] != "cpu":
        raise SystemExit(f"「はじめに」の「AI の準備」が CPU 用の準備済みになりません: {state!r}")
    workers = ROOT / "moviemaker"
    code = "import sys; sys.path.insert(0, sys.argv[1]); " + "; ".join(f"import {name}" for name in IMPORTABLE)
    subprocess.run([python, "-c", code, str(workers)], check=True)
    for script in sorted(workers.glob("*_worker.py")):
        py_compile.compile(str(script), doraise=True)
    print("OK: CPU 用の環境ができ、アプリから見つかり、AI の処理のスクリプトを読み込めました。")


if __name__ == "__main__":
    main()
