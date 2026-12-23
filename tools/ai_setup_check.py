"""CI 用: 「AI の準備」を、NVIDIA の GPU が無い Windows で最後まで実際に動かして確かめる。

確認用の PC で通っても、利用者の PC で通るとは限らないので、準備を難しくする物を先に置いてから動かす。

確かめること:
  1. 空白と日本語を含むユーザーのフォルダー、ほかの用途の pip・uv・Python の設定、前の準備の壊れた残りがあっても、
     PC に入っている Python（py ランチャー）を使わずに、CPU 用の環境ができる
  2. PyTorch と ONNX Runtime が、Windows の側の Visual C++ の部品を 1 つも使わずに読み込める
     （確認用の PC には入っているので、入っていない PC で足りるかは、読み込んだ DLL の場所で見分ける）
  3. アプリが、その環境を AI 用の Python として見つける（配布版でない起動でも）
  4. その環境で、AI の処理のスクリプトが部品の不足なく読み込める
  5. もう一度準備しても、入れ直さずに終わる

uv.exe と Windows の DLL は手元の Linux にはないので、CI の Windows で動かす。
使い方: python tools/ai_setup_check.py
"""
import os
import py_compile
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moviemaker import ai_movie, getting_started, gpu_setup  # noqa: E402

# 読み込むだけで処理が始まらないスクリプト（__main__ の中だけで動く物）
IMPORTABLE = ("generate_ai", "chat_worker", "story_worker")
# 準備が読んではいけない、利用者の設定。どれか 1 つでも効くと、取得も起動もできない
USER_SETTINGS = {"PIP_INDEX_URL": "http://127.0.0.1:9/simple", "PIP_USER": "1", "UV_INDEX_URL": "http://127.0.0.1:9/simple",
                 "UV_PYTHON": "3.9", "UV_OFFLINE": "1", "REQUESTS_CA_BUNDLE": r"C:\gone\ca.pem"}
# 読み込んだ DLL のうち、Visual C++ の部品の場所を書き出す
LOADED = """
import ctypes, sys
from ctypes import wintypes
import {module}
kernel, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
kernel.GetCurrentProcess.restype = wintypes.HANDLE
psapi.EnumProcessModules.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
kernel.GetModuleFileNameW.argtypes = [wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
handles, size = (wintypes.HMODULE * 4096)(), wintypes.DWORD()
assert psapi.EnumProcessModules(kernel.GetCurrentProcess(), handles, ctypes.sizeof(handles), ctypes.byref(size))
name = ctypes.create_unicode_buffer(32768)
for handle in handles[:size.value // ctypes.sizeof(wintypes.HMODULE)]:
    kernel.GetModuleFileNameW(handle, name, len(name))
    if name.value.replace("/", "\\\\").rsplit("\\\\", 1)[-1].lower().startswith(
            ("msvcp1", "vcruntime1", "concrt1", "vcomp1", "vccorlib1", "libomp")):  # msvcp_win.dll は Windows の部品
        print(name.value)
"""


class Recorder(gpu_setup.ProcessRunner):
    """動かしたコマンドを覚え、PC に入っている Python を使っていないかを見られるようにする。"""

    def __init__(self):
        super().__init__()
        self.commands = []

    def __call__(self, command, on_line):
        self.commands.append(command)
        return super().__call__(command, on_line)


def prepare():
    """準備をひと通り動かし、（準備, かかった秒数）を返す。"""
    setup = gpu_setup.GpuSetup(gpu_setup.data_root(), gpu_setup.requirements_file(), runner=Recorder())
    began = time.monotonic()
    result = setup.run(on_line=lambda text: print(text, flush=True))
    if result != "ok":
        raise SystemExit(f"AI の準備が「{result}」で止まりました。\n{gpu_setup.failure_text(result, setup.mode, setup.fallback)}")
    if setup.mode != "cpu":
        raise SystemExit("NVIDIA の GPU が無いランナーなのに、GPU 用の環境になりました。")
    return setup, time.monotonic() - began


def leave_a_broken_environment(root):
    """途中で止まった準備が残す形（消えた Python を指す環境と、書きかけの uv）を置く。"""
    env = root / gpu_setup.CPU_ENV_NAME
    (env / "Scripts").mkdir(parents=True)
    (env / "Scripts" / "python.exe").write_bytes(b"")
    (env / "pyvenv.cfg").write_text("home = C:\\gone\\Python312\nversion = 3.12.0\n", encoding="utf-8")
    (env / "Lib" / "site-packages" / "torch").mkdir(parents=True)
    (root / "uv").mkdir()
    (root / "uv" / "uv.exe").write_bytes(b"MZ")


def check_runtime(python, folder):
    """Visual C++ の部品が、どれも準備のフォルダーの中から読み込まれているか。"""
    inside = os.path.normcase(os.path.realpath(folder))
    for module in ("torch", "onnxruntime"):  # 先に読んだ側の DLL が使い回されるので、別々に見る
        listed = subprocess.run([python, "-X", "utf8", "-c", LOADED.format(module=module)], check=True,
                                capture_output=True, text=True, encoding="utf-8").stdout.splitlines()
        print(f"{module} が読み込んだ Visual C++ の部品:", *listed, sep="\n  ", flush=True)
        outside = [path for path in listed if not os.path.normcase(os.path.realpath(path)).startswith(inside + os.sep)]
        if outside or not any(Path(path).name.lower() == "msvcp140.dll" for path in listed):
            raise SystemExit(f"Visual C++ の部品が入っていない PC では、{module} を読み込めません: {outside or '見つかりません'}")


def check_app(setup):
    """アプリが環境を見つけ、AI の処理のスクリプトを読み込めるか。"""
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
    return python


def main():
    base = Path(tempfile.mkdtemp(dir=os.environ.get("RUNNER_TEMP"))) / "山田 太郎" / "AppData"
    (base / "Local").mkdir(parents=True)
    (base / "Roaming" / "pip").mkdir(parents=True)
    (base / "Roaming" / "pip" / "pip.ini").write_text("[global]\nuser = true\nindex-url = http://127.0.0.1:9/simple\n",
                                                      encoding="utf-8")
    os.environ.update(LOCALAPPDATA=str(base / "Local"), APPDATA=str(base / "Roaming"), PYTHONHOME=r"C:\gone",
                      **USER_SETTINGS)
    if not gpu_setup.available():
        raise SystemExit("この確認は Windows で動かします（アプリ内の準備が使える所だけ）。")
    root = gpu_setup.data_root()
    leave_a_broken_environment(root)
    launcher = subprocess.run(["py", "-3.12", "-c", ""], capture_output=True, env=gpu_setup.isolated_env(os.environ))
    print(f"この PC の py ランチャーは、Python 3.12 を{'見つけます' if launcher.returncode == 0 else '見つけません'}", flush=True)
    setup, seconds = prepare()
    used = [command for command in setup.runner.commands if command[0] != "nvidia-smi"
            and not Path(command[0]).is_relative_to(root) and Path(command[0]).name != "curl.exe"]
    if used:
        raise SystemExit(f"PC に入っているソフトを使って準備しました: {used}")
    # ここから先は、準備ではなくアプリと AI の処理を見る。効かないように分けた設定は、もう要らない
    for name in ("PYTHONHOME", *USER_SETTINGS):
        os.environ.pop(name)
    python = check_app(setup)
    check_runtime(python, root)
    stamp = os.stat(setup.env / "Lib" / "site-packages" / "torch" / "version.py").st_mtime_ns
    _, again = prepare()
    if os.stat(setup.env / "Lib" / "site-packages" / "torch" / "version.py").st_mtime_ns != stamp:
        raise SystemExit("もう一度準備したら、PyTorch を入れ直しました。")
    print(f"OK: CPU 用の環境ができ、アプリから見つかり、AI の処理のスクリプトを読み込めました。"
          f"（1 回目 {seconds:.0f} 秒、2 回目 {again:.0f} 秒）")


if __name__ == "__main__":
    main()
