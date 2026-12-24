"""インストールした先の部品とモデルだけで、日本語の指示から 4 秒の動画を 1 本作り、作れることを確かめる。

利用者の PC で止まり得る条件を付ける。
- モデルの置き場は空で、環境変数は無い場所を指す
- 通信はできない（ここでは中継サーバーを塞がった所に向ける。リリースの手順では、Windows の側でも塞ぐ）
- 使えるメモリーに上限を付ける（メモリー 8 GB の PC で、ほかのアプリも動いている所を模す）

使い方: python tools/check_bundled_movie.py インストールした場所 [--limit 3]
インストールした場所には、ai-python と models がある。PySide6 と FFmpeg の使える Python で動かす。
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SECONDS = 4
PROMPT = "夕焼けの砂浜を犬が走る"


def limit_memory(size):
    """このプロセスと、これから動かす子の 1 つずつに、確保できる量の上限を付け、いちばん多く使った量を返す関数を返す。"""
    if os.name != "nt":
        import resource
        resource.setrlimit(resource.RLIMIT_DATA, (size, size))
        return lambda: resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wintypes.DWORD),
                    ("smallest", ctypes.c_size_t), ("largest", ctypes.c_size_t), ("processes", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("process_memory", ctypes.c_size_t),
                    ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = wintypes.LPVOID, wintypes.LPCWSTR
    kernel.SetInformationJobObject.argtypes = wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD
    kernel.QueryInformationJobObject.argtypes = wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID
    kernel.AssignProcessToJobObject.argtypes = wintypes.HANDLE, wintypes.HANDLE
    process_memory, extended = 0x100, 9  # JOB_OBJECT_LIMIT_PROCESS_MEMORY、JobObjectExtendedLimitInformation
    job, limits = kernel.CreateJobObjectW(None, None), Extended()
    limits.basic.flags, limits.process_memory = process_memory, size
    if not job or not kernel.SetInformationJobObject(job, extended, ctypes.byref(limits), ctypes.sizeof(limits)) \
            or not kernel.AssignProcessToJobObject(job, kernel.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())

    def peak():
        found = Extended()
        if not kernel.QueryInformationJobObject(job, extended, ctypes.byref(found), ctypes.sizeof(found), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return found.peak_process
    return peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("place", type=Path)
    parser.add_argument("--limit", type=float, default=3, help="1 つのプロセスが確保できる量の上限（GB）")
    options = parser.parse_args()
    place = options.place.resolve()
    from moviemaker import bundled_ai, bundled_models
    with tempfile.TemporaryDirectory(prefix="moviemaker 確認 ") as folder:
        nowhere, closed = str(Path(folder) / "無い場所"), "http://127.0.0.1:9"
        for name in [name for name in os.environ if name.startswith(("MOVIEMAKER_", "HF_"))]:
            del os.environ[name]
        os.environ.update(HF_HOME=nowhere, LLM_HOME=nowhere, TORCH_HOME=nowhere, MOVIEMAKER_TURBO=nowhere,
                          MOVIEMAKER_TRANSLATOR=nowhere, MOVIEMAKER_RIFE=nowhere, LOCALAPPDATA=str(Path(folder) / "local"),
                          HTTP_PROXY=closed, HTTPS_PROXY=closed, http_proxy=closed, https_proxy=closed)
        with (mock.patch.object(bundled_ai, "folder", return_value=place / bundled_ai.FOLDER),
              mock.patch.object(bundled_models, "folder", return_value=place / bundled_models.FOLDER)):
            from moviemaker import ai_movie, first_setup
            from moviemaker.instruction import Request
            plan = first_setup.Plan(None)
            if plan.items or plan.engine != "turbo":
                raise SystemExit(f"取得を求めています: {[item.name for item in plan.items]}、{plan.engine}")
            if not Path(ai_movie.ai_python()).is_relative_to(place):
                raise SystemExit(f"同梱の Python を使いません: {bundled_ai.problem(place / bundled_ai.FOLDER)}")
            peak = limit_memory(int(options.limit * 1e9))
            movie, shown, began = Path(folder) / "動画.mp4", [], time.monotonic()

            def stage(name, detail):
                if not shown or shown[-1] != (name, detail):
                    shown.append((name, detail))
                    print(f"{time.monotonic() - began:6.1f} 秒  {name}  {detail}", flush=True)
            ai_movie.generate(Request(PROMPT, None, SECONDS, 24, str(movie), engine="turbo"), movie, lambda: None, stage)
            print(f"できた動画: {movie.stat().st_size:,} バイト、{time.monotonic() - began:.0f} 秒", flush=True)
            print(f"1 つのプロセスが使ったメモリーの最大: {peak() / 1e9:.2f} GB（上限 {options.limit} GB）", flush=True)
            from moviemaker.full_check import look
            print(f"中身: {look(movie, SECONDS * 24)}", flush=True)
            told = " ".join(detail for _, detail in shown)
            if "取得できない" in told or "ぼやけ" in told:
                raise SystemExit("補間か超解像を使わずに作りました。")


if __name__ == "__main__":
    main()
