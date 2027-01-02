"""アプリ内の AI の準備: 手順の順番、GPU 用と CPU 用の分かれ、py と uv の分かれ、準備済みの印、中止、日本語の失敗文。

コマンドの実行と取得は差し替えるので、Windows 以外でも、大きなファイルを作らずに試せる。
"""
import base64
import hashlib
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from http.client import BadStatusLine, IncompleteRead
from types import SimpleNamespace
from unittest import mock
from pathlib import Path

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from moviemaker import gpu_setup, video_preflight
from moviemaker.disposal import OWNER

APP = QApplication.instance() or QApplication([])


def setUpModule():
    """やり直しの前の待ち時間（合わせて 25 秒）を、試験では待たない。"""
    unittest.enterModuleContext(mock.patch.object(gpu_setup, "RETRY_WAITS", (0, 0)))
    # 動かす PC の GPU とドライバーで、結果を変えない
    unittest.enterModuleContext(mock.patch.object(video_preflight, "gpu_blocked", return_value=""))
    unittest.enterModuleContext(mock.patch.object(gpu_setup, "proxy_script", return_value=""))


class FakeRunner:
    """呼ばれたコマンドを記録し、決めた終了コードを返す。fail はコマンドの先頭語・部分文字列で決める。

    fail は、コマンドを受け取って失敗させるかを返す関数でもよい。says は、失敗したコマンド（says_for を渡したときは、
    それを含むコマンド）が出す行。"""

    def __init__(self, fail=(), on_call=None, says="", says_for=""):
        self.calls = []
        self.says, self.says_for = says, says_for
        self.fail = fail
        self.on_call = on_call
        self.cancelled = False

    def __call__(self, command, on_line):
        self.calls.append(command)
        on_line("output of " + command[0])
        if self.on_call:
            self.on_call(command)
        text = " ".join(command)
        failed = self.fail(command) if callable(self.fail) else any(f in text for f in self.fail)
        if self.says and (self.says_for in text if self.says_for else failed):
            on_line(self.says)
        if failed:
            return 1
        if "venv" in command:  # 本物の venv と同じく、環境のフォルダーができる
            Path(command[-1]).mkdir(parents=True, exist_ok=True)
        return 0

    def cancel(self):
        self.cancelled = True


class BrokenRunner(FakeRunner):
    """環境を作るコマンドで、終了コードを返さずに例外になる（空きの無いディスクなど）。"""

    def __init__(self, before=None, error=None):
        super().__init__()
        self.before = before
        self.error = error or OSError(28, "No space left on device")

    def __call__(self, command, on_line):
        if "venv" in command:
            if self.before:
                self.before()
            raise self.error
        return super().__call__(command, on_line)


class StuckRunner(FakeRunner):
    """PyTorch を入れるコマンドで止まったままになる。release を立てるまで戻らず、cancel() は例外になる。"""

    def __init__(self):
        super().__init__()
        self.started, self.release = threading.Event(), threading.Event()

    def __call__(self, command, on_line):
        if "cu128" in " ".join(command):
            self.started.set()
            self.release.wait(10)
            return -1
        return super().__call__(command, on_line)

    def cancel(self):
        super().cancel()
        raise PermissionError(13, "Access is denied")


def http_reply(body, length=None):
    """body を返す HTTP の応答。length は Content-Length に書く大きさ（False にすると、大きさを書かない）。"""
    length = len(body) if length is None else length
    size = "" if length is False else f"Content-Length: {length}\r\n"
    return f"HTTP/1.1 200 OK\r\n{size}Content-Type: application/zip\r\n\r\n".encode("ascii") + body


class LocalServer:
    """本物の取得（download）に当てる、手元の HTTP の口。つないできた相手に reply をそのまま送る。

    hold は、送ったあとも接続を閉じずに黙る（回線が切れずに止まった形）。gap は、reply を 3 つに分けて送るときの間の秒数。
    """

    def __init__(self, reply=b"", *, hold=False, gap=0.0):
        self.reply, self.hold, self.gap = reply, hold, gap
        self.hit, self.release = threading.Event(), threading.Event()
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}/uv.zip"
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with conn:
                try:
                    conn.recv(65536)
                    third = max(1, len(self.reply) // 3)
                    for start in range(0, len(self.reply), third):
                        conn.sendall(self.reply[start:start + third])
                        time.sleep(self.gap)
                except OSError:
                    pass  # 取得の側が先に閉じた
                self.hit.set()
                if self.hold:
                    self.release.wait(120)

    def close(self):
        self.release.set()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)  # 待ち受けの中にいるスレッドを起こす
        except OSError:
            pass
        self.sock.close()


def fake_fetch(url, dest, on_progress, is_cancelled):
    """uv.exe を 1 つだけ入れた小さな zip を作る（本物の取得はしない）。"""
    with zipfile.ZipFile(dest, "w") as bundle:
        bundle.writestr("uv-x86_64-pc-windows-msvc/uv.exe", b"MZ")
        bundle.writestr("../evil.exe", b"x")
    on_progress(50)


class GpuSetupLogicTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.req = self.root / "requirements-ai.txt"
        self.req.write_text("diffusers\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, runner, fetch=fake_fetch):
        return gpu_setup.GpuSetup(self.root, self.req, runner=runner, fetch=fetch, windows=True)

    def test_steps_run_in_order(self):
        runner = FakeRunner()
        setup = self.make(runner)
        steps = []
        self.assertEqual(setup.run(on_step=steps.append), "ok")
        self.assertEqual(steps, list(range(len(gpu_setup.STEPS))))
        python = str(self.root / "gpu-1.4" / "Scripts" / "python.exe")
        heads = [c[:3] for c in runner.calls]
        self.assertEqual(heads, [
            ["nvidia-smi", "-L"],
            [str(self.root / "uv" / "uv.exe"), "venv", "--seed"],
            [python, "-m", "pip"],
            [python, "-m", "pip"],
            [python, "-c", gpu_setup.CHECK],
        ])
        self.assertIn("https://download.pytorch.org/whl/cu128", runner.calls[2])
        self.assertIn(str(self.req), runner.calls[3])

    def test_uv_is_fetched_and_builds_the_environment(self):
        runner = FakeRunner()
        setup = self.make(runner)
        self.assertEqual(setup.run(), "ok")
        uv = str(self.root / "uv" / "uv.exe")
        venv = runner.calls[1]
        self.assertEqual(venv, [uv, "venv", "--seed", "--python", gpu_setup.MANAGED_PYTHON,
                                "--python-preference", "only-managed",
                                "--allow-existing", str(self.root / "gpu-1.4")])
        self.assertTrue((self.root / "uv" / "uv.exe").is_file())
        self.assertFalse((self.root / "uv" / "uv.zip").exists())
        self.assertFalse((self.root / "evil.exe").exists())
        self.assertFalse(any(c[0] == "py" and "venv" in c for c in runner.calls))

    def test_existing_uv_is_reused_without_download(self):
        (self.root / "uv").mkdir()
        (self.root / "uv" / "uv.exe").write_bytes(b"MZ")

        def no_fetch(*args):
            raise AssertionError("取得してはいけない")
        self.assertEqual(self.make(FakeRunner(), fetch=no_fetch).run(), "ok")

    def test_ready_marker_only_after_final_check(self):
        env = self.root / "gpu-1.4"
        env.mkdir()
        (env / "ready").write_text("OK", encoding="ascii")
        seen = []
        runner = FakeRunner(on_call=lambda c: seen.append((env / "ready").exists()))
        setup = self.make(runner)
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(seen, [False] * len(runner.calls))  # 古い印は最初に消え、確かめ終わるまで無い
        self.assertTrue((env / "ready").is_file())

    def test_failed_check_leaves_no_ready_marker(self):
        env = self.root / "gpu-1.4"
        env.mkdir()
        (env / "ready").write_text("OK", encoding="ascii")
        setup = self.make(FakeRunner(fail=("import torch",)))
        self.assertEqual(setup.run(), "check")
        self.assertFalse((env / "ready").exists())

    def test_each_failure_stops_at_its_step(self):
        for needle, key in (("uv.exe venv", "venv"), ("cu128", "torch"), ("-r ", "libs")):
            with self.subTest(key=key):
                runner = FakeRunner(fail=(needle,))
                self.assertEqual(self.make(runner).run(), key)
                self.assertNotIn("import torch", " ".join(runner.calls[-1]))

    def test_cpu_environment_is_built_when_nvidia_gpu_is_missing(self):
        """NVIDIA の GPU が無い PC では、失敗で終えずに CPU 用の環境を作る。"""
        runner = FakeRunner(fail=("nvidia-smi",))
        setup = self.make(runner)
        modes, lines = [], []
        self.assertEqual(setup.run(on_line=lines.append, on_mode=modes.append), "ok")
        self.assertEqual(modes, ["cpu"])
        python = str(self.root / "cpu-1.4" / "Scripts" / "python.exe")
        self.assertEqual([c[:3] for c in runner.calls], [
            ["nvidia-smi", "-L"],
            [str(self.root / "uv" / "uv.exe"), "venv", "--seed"],
            [python, "-m", "pip"],
            [python, "-m", "pip"],
            [python, "-c", gpu_setup.CPU_CHECK],
        ])
        self.assertEqual(runner.calls[1][-1], str(self.root / "cpu-1.4"))
        self.assertIn("https://download.pytorch.org/whl/cpu", runner.calls[2])
        self.assertIn(str(self.req), runner.calls[3])
        self.assertNotIn("cuda", gpu_setup.CPU_CHECK)
        self.assertTrue((self.root / "cpu-1.4" / "ready").is_file())
        self.assertFalse((self.root / "gpu-1.4").exists())
        self.assertTrue(any("CPU 用の環境を作ります" in text for text in lines))

    def test_gpu_environment_is_built_when_nvidia_gpu_is_present(self):
        modes = []
        self.assertEqual(self.make(FakeRunner()).run(on_mode=modes.append), "ok")
        self.assertEqual(modes, ["gpu"])
        self.assertTrue((self.root / "gpu-1.4" / "ready").is_file())
        self.assertFalse((self.root / "cpu-1.4").exists())

    def test_cpu_rerun_leaves_no_old_marker_until_final_check(self):
        for name in ("gpu-1.4", "cpu-1.4"):
            (self.root / name).mkdir()
            (self.root / name / "ready").write_text("OK", encoding="ascii")
        seen = []
        runner = FakeRunner(fail=("nvidia-smi", "import torch"),
                            on_call=lambda c: seen.append((self.root / "cpu-1.4" / "ready").exists()))
        self.assertEqual(self.make(runner).run(), "check")
        self.assertEqual(seen[1:], [False] * (len(runner.calls) - 1))  # GPU が無いと分かったあとは、CPU 用の古い印も無い
        self.assertFalse((self.root / "cpu-1.4" / "ready").exists())
        self.assertFalse((self.root / "gpu-1.4" / "ready").exists())

    def test_cpu_failure_stops_at_its_step(self):
        runner = FakeRunner(fail=("nvidia-smi", "whl/cpu"))
        self.assertEqual(self.make(runner).run(), "torch")
        self.assertFalse((self.root / "cpu-1.4" / "ready").exists())

    def test_gpu_that_pytorch_cannot_use_falls_back_to_the_cpu_environment(self):
        """NVIDIA の GPU はあるが PyTorch から使えない PC では、止まらずに CPU 用の環境まで作る。"""
        runner = FakeRunner(fail=("is_available",))
        setup = self.make(runner)
        steps, modes, lines = [], [], []
        self.assertEqual(setup.run(on_step=steps.append, on_line=lines.append, on_mode=modes.append), "ok")
        self.assertEqual(modes, ["gpu", "cpu"])
        self.assertEqual(steps, [0, 1, 2, 3, 4, 5, 2, 3, 4, 5])  # Python の用意までは使い回し、環境づくりからやり直す
        gpu = str(self.root / "gpu-1.4" / "Scripts" / "python.exe")
        cpu = str(self.root / "cpu-1.4" / "Scripts" / "python.exe")
        self.assertEqual([c[:3] for c in runner.calls], [
            ["nvidia-smi", "-L"],
            [str(self.root / "uv" / "uv.exe"), "venv", "--seed"],
            [gpu, "-m", "pip"],
            [gpu, "-m", "pip"],
            [gpu, "-c", gpu_setup.CHECK],
            [str(self.root / "uv" / "uv.exe"), "venv", "--seed"],
            [cpu, "-m", "pip"],
            [cpu, "-m", "pip"],
            [cpu, "-c", gpu_setup.CPU_CHECK],
        ])
        self.assertEqual(runner.calls[5][-1], str(self.root / "cpu-1.4"))
        self.assertIn("https://download.pytorch.org/whl/cpu", runner.calls[6])
        self.assertEqual((setup.mode, setup.fallback), ("cpu", True))
        self.assertTrue((self.root / "cpu-1.4" / "ready").is_file())
        self.assertFalse((self.root / "gpu-1.4" / "ready").exists())
        self.assertTrue(any("PyTorch から使えませんでした" in text and "CPU 用の環境を作ります" in text for text in lines))
        self.assertEqual(lines[-1], gpu_setup.done_text("cpu", True))

    def test_fallback_reuses_the_uv_python(self):
        fetched = []

        def fetch(*args):
            fetched.append(args[0])
            fake_fetch(*args)
        runner = FakeRunner(fail=("is_available",))
        self.assertEqual(self.make(runner, fetch=fetch).run(), "ok")
        self.assertEqual(len(fetched), 1)
        venvs = [c for c in runner.calls if "venv" in c]
        self.assertEqual([c[-1] for c in venvs], [str(self.root / "gpu-1.4"), str(self.root / "cpu-1.4")])
        self.assertTrue(all(c[0] == str(self.root / "uv" / "uv.exe") for c in venvs))

    def test_failures_before_the_gpu_check_do_not_fall_back(self):
        for needle, key in (("uv.exe venv", "venv"), ("cu128", "torch"), ("-r ", "libs")):
            with self.subTest(key=key):
                runner = FakeRunner(fail=(needle,))
                setup = self.make(runner)
                modes = []
                self.assertEqual(setup.run(on_mode=modes.append), key)
                self.assertEqual(modes, ["gpu"])
                self.assertFalse(setup.fallback)
                self.assertFalse(any("cpu-1.4" in " ".join(c) for c in runner.calls))

    def test_cancel_during_the_gpu_check_does_not_fall_back(self):
        holder = {}

        def on_call(command):
            if "is_available" in " ".join(command):
                holder["setup"].cancel()
        runner = FakeRunner(fail=("is_available",), on_call=on_call)
        setup = holder["setup"] = self.make(runner)
        self.assertEqual(setup.run(), "cancelled")
        self.assertFalse(any("cpu-1.4" in " ".join(c) for c in runner.calls))
        self.assertFalse((self.root / "cpu-1.4").exists())

    def test_fallback_failure_stops_at_its_step_and_says_why_the_cpu_build_was_made(self):
        runner = FakeRunner(fail=("is_available", "whl/cpu"))
        setup = self.make(runner)
        self.assertEqual(setup.run(), "torch")
        self.assertEqual((setup.mode, setup.fallback), ("cpu", True))
        self.assertFalse((self.root / "cpu-1.4" / "ready").exists())
        self.assertFalse((self.root / "gpu-1.4" / "ready").exists())
        text = gpu_setup.failure_text("torch", "cpu", True)
        self.assertIn("PyTorch から使えなかった", text)
        self.assertIn("PyTorch（CPU 版）を入れられませんでした", text)
        self.assertIn("次にすること: ", text)
        self.assertEqual(gpu_setup.failure_text("cancelled", "cpu", True), gpu_setup.failure_text("cancelled"))

    def test_rerun_after_the_driver_is_fixed_builds_the_gpu_environment(self):
        self.assertEqual(self.make(FakeRunner(fail=("is_available",))).run(), "ok")
        setup = self.make(FakeRunner())
        self.assertEqual(setup.run(), "ok")
        self.assertEqual((setup.mode, setup.fallback), ("gpu", False))
        self.assertTrue((self.root / "gpu-1.4" / "ready").is_file())

    def ready_cpu_environment(self, python=True):
        """前の準備でできた、準備済みの印がある CPU 用の環境。"""
        env = self.root / "cpu-1.4"
        (env / "Scripts").mkdir(parents=True)
        if python:
            (env / "Scripts" / "python.exe").write_bytes(b"")
        (env / "ready").write_text("OK\n", encoding="ascii")
        return env

    def test_fallback_keeps_a_cpu_environment_that_is_already_ready(self):
        """切り替えのやり直しでは、動いている CPU 用の環境を作り直さない（途中で止まっても、使える物を失わないように）。"""
        env = self.ready_cpu_environment()
        seen = []
        runner = FakeRunner(fail=("is_available",), on_call=lambda c: seen.append((env / "ready").is_file()))
        setup = self.make(runner)
        modes, lines = [], []
        self.assertEqual(setup.run(on_line=lines.append, on_mode=modes.append), "ok")
        self.assertEqual((setup.mode, setup.fallback), ("cpu", True))
        self.assertEqual(modes, ["gpu", "cpu"])
        gpu = str(self.root / "gpu-1.4" / "Scripts" / "python.exe")
        cpu = str(env / "Scripts" / "python.exe")
        self.assertEqual([c[:3] for c in runner.calls], [  # GPU 用の 5 本と、CPU 用の確認 1 本だけで、CPU 用を作るコマンドは無い
            ["nvidia-smi", "-L"],
            [str(self.root / "uv" / "uv.exe"), "venv", "--seed"],
            [gpu, "-m", "pip"],
            [gpu, "-m", "pip"],
            [gpu, "-c", gpu_setup.CHECK],
            [cpu, "-c", gpu_setup.CPU_CHECK],
        ])
        self.assertEqual(seen, [True] * 6)  # CPU 用の印は、一度も消えない
        self.assertTrue((env / "ready").is_file())
        self.assertFalse((self.root / "gpu-1.4" / "ready").exists())
        self.assertTrue(any("PyTorch から使えませんでした" in text and "そのまま使います" in text for text in lines))
        self.assertFalse(any("CPU 用の環境を作ります" in text for text in lines))
        self.assertEqual(lines[-1], gpu_setup.done_text("cpu", True))  # 終わりの文は、切り替えで作ったときと同じ

    def test_fallback_rebuilds_a_cpu_environment_whose_python_is_gone(self):
        env = self.ready_cpu_environment(python=False)
        runner = FakeRunner(fail=("is_available",))
        self.assertEqual(self.make(runner).run(), "ok")
        self.assertEqual(len(runner.calls), 10)  # GPU 用が 5 本、残っていた CPU 用の Python を確かめる 1 本、CPU 用が 4 本
        self.assertEqual([c[-1] for c in runner.calls if "venv" in c], [str(self.root / "gpu-1.4"), str(env)])
        self.assertTrue((env / "ready").is_file())

    def test_fallback_rebuilds_a_cpu_environment_without_the_ready_mark(self):
        """Python はあるが準備済みの印が無い（前の準備が途中で止まった）CPU 用の環境は、そのまま使わず作り直す。"""
        env = self.ready_cpu_environment()
        (env / "ready").unlink()
        runner = FakeRunner(fail=("is_available",))
        self.assertEqual(self.make(runner).run(), "ok")
        self.assertEqual(len(runner.calls), 10)  # GPU 用が 5 本、残っていた CPU 用の Python を確かめる 1 本、CPU 用が 4 本
        self.assertTrue((env / "ready").is_file())

    def test_unexpected_error_ends_with_a_result_and_stays_in_the_log(self):
        """手順のどれでもない所（空きの無いディスクなど）で止まっても、例外で抜けずに、結果と記録を返す。"""
        setup = self.make(BrokenRunner())
        lines = []
        self.assertEqual(setup.run(on_line=lines.append), "error:disk")
        self.assertIn("想定していないエラーで止まりました", lines[-1])
        self.assertIn("No space left on device", lines[-1])
        self.assertIn("Traceback", "\n".join(setup.log))
        self.assertFalse((self.root / "gpu-1.4" / "ready").exists())

    def test_unexpected_error_that_is_not_an_os_error_also_ends_with_a_result(self):
        """ディスクや通信の失敗（OSError）でない例外でも、同じように結果と記録を返す。"""
        setup = self.make(BrokenRunner(error=RuntimeError("部品の中で止まった")))
        lines = []
        self.assertEqual(setup.run(on_line=lines.append), "error")
        self.assertEqual(lines[-1], "想定していないエラーで止まりました: RuntimeError: 部品の中で止まった")
        self.assertIn("Traceback", "\n".join(setup.log))
        self.assertFalse((self.root / "gpu-1.4" / "ready").exists())

    def test_unexpected_error_after_cancel_ends_as_cancelled(self):
        """中止で止めたコマンドが例外になっても、頼んだとおり「中止しました」で終える。"""
        setup = self.make(None)
        setup.runner = BrokenRunner(before=setup.cancel)
        lines = []
        self.assertEqual(setup.run(on_line=lines.append), "cancelled")
        self.assertEqual(lines[-1], "中止しました。")

    def test_unexpected_error_that_is_not_an_os_error_after_cancel_ends_as_cancelled(self):
        setup = self.make(None)
        setup.runner = BrokenRunner(before=setup.cancel, error=RuntimeError("止められたコマンドが例外になった"))
        lines = []
        self.assertEqual(setup.run(on_line=lines.append), "cancelled")
        self.assertEqual(lines[-1], "中止しました。")

    def test_download_cut_in_the_middle_is_reported_as_the_uv_step(self):
        """uv の取得の途中で通信が切れたとき（OSError ではない例外）も、どの手順で止まったかを返す。"""
        def cut(url, dest, on_progress, is_cancelled):
            raise IncompleteRead(b"x" * 10, 90)
        setup = self.make(FakeRunner(), fetch=cut)
        lines = []
        self.assertEqual(setup.run(on_line=lines.append), "python:network")
        self.assertTrue(any("uv を取得できませんでした" in text for text in lines))

    def test_download_cut_before_the_reply_is_reported_as_the_uv_step(self):
        """応答の頭が壊れて届いたとき（途中で切れたのとは別の、OSError ではない例外）も、同じ手順の失敗にする。"""
        def cut(url, dest, on_progress, is_cancelled):
            raise BadStatusLine("")
        setup = self.make(FakeRunner(), fetch=cut)
        lines = []
        self.assertEqual(setup.run(on_line=lines.append), "python:network")
        self.assertTrue(any("uv を取得できませんでした" in text for text in lines))
        self.assertEqual(lines[-1], "「Python 3.12 を用意する」で止まりました。")

    def test_failure_text_for_an_unexpected_error_says_what_to_do(self):
        text = gpu_setup.failure_text("error")
        self.assertIn("想定していないエラーで止まりました", text)
        self.assertIn("次にすること", text)
        self.assertIn("詳しい記録", text)
        self.assertIn("CPU 用の環境を作っていました", gpu_setup.failure_text("error", "cpu", True))

    def test_done_text_after_fallback_says_what_happened_and_what_to_do(self):
        text = gpu_setup.done_text("cpu", True)
        self.assertIn("NVIDIA の GPU は見つかりましたが、PyTorch から使えませんでした", text)  # 何が起きたか
        self.assertRegex(text, r"ドライバーを.+「AI の準備」をやり直すと、.*動画モデルも使えるようになります")  # 次にすること
        self.assertIn("MiniMax H3", text)
        self.assertIn("Wan 2.2 A14B", text)
        self.assertNotIn("LTX", text)  # やめたモデルを勧めない
        self.assertIn("立ち絵の待機・AI 作画・相談が使えます", text)  # 今使える物
        self.assertEqual(gpu_setup.done_text("cpu"), gpu_setup.DONE["cpu"])
        self.assertEqual(gpu_setup.done_text("gpu"), gpu_setup.DONE["gpu"])
        self.assertNotIn("PyTorch から使えません", gpu_setup.DONE["cpu"])

    def test_cpu_failure_text_does_not_blame_the_gpu_driver(self):
        for key in ("torch", "check"):
            with self.subTest(key=key):
                text = gpu_setup.failure_text(key, "cpu")
                self.assertIn("次にすること: ", text)
                self.assertNotIn("ドライバー", text)
                self.assertNotIn("CUDA", text)
                self.assertNotEqual(text, gpu_setup.failure_text(key))
        self.assertEqual(gpu_setup.failure_text("libs", "cpu"), gpu_setup.failure_text("libs"))

    def test_cpu_step_names(self):
        names = dict(gpu_setup.steps("cpu"))
        self.assertEqual(list(names), [k for k, _ in gpu_setup.STEPS])
        self.assertIn("CPU 版", names["torch"])
        self.assertNotIn("GPU", names["check"])
        self.assertEqual(gpu_setup.steps("gpu"), gpu_setup.STEPS)

    # 入れる PyTorch が支えない GPU とドライバー
    def test_a_gpu_that_cannot_work_is_told_before_the_large_download(self):
        for cause, told, untold in (("gpu_model", "GeForce", "ドライバーを最新"), ("old_driver", "ドライバーを最新", "GeForce")):
            with self.subTest(cause=cause), mock.patch.object(video_preflight, "gpu_blocked", return_value=cause):
                runner, modes, lines = FakeRunner(), [], []
                setup = self.make(runner)
                self.assertEqual(setup.run(on_mode=modes.append, on_line=lines.append), "ok")
                self.assertEqual((setup.mode, setup.fallback, modes), ("cpu", cause, ["cpu"]))
                self.assertFalse(any("cu128" in " ".join(command) for command in runner.calls))
                self.assertTrue((self.root / "cpu-1.4" / "ready").is_file())
                self.assertFalse((self.root / "gpu-1.4").exists())
                self.assertIn(told, lines[-1])
                self.assertNotIn(untold, lines[-1])
                self.assertIn("使えます", lines[-1])
                self.assertNotIn("もう一度試して", lines[-1])
                self.assertIn(gpu_setup.CAUSES[cause][0], gpu_setup.failure_text("torch:network", "cpu", setup.fallback))
                shutil.rmtree(self.root / "cpu-1.4")

    def test_cancel_while_the_driver_is_asked_stops_the_setup(self):
        """使えない GPU の PC で、ドライバーの答えを待つ間に押した「中止」を、「終わりました」にしない。"""
        self.ready_cpu_environment()
        gpu = self.root / "gpu-1.4"
        (gpu / "Scripts").mkdir(parents=True)
        (gpu / "Scripts" / "python.exe").touch()
        (gpu / "ready").touch()
        setup, release = self.make(FakeRunner()), threading.Event()
        self.addCleanup(release.set)

        def slow(**_):
            setup.cancel()
            release.wait(10)
            return "gpu_model"
        began = time.monotonic()
        with mock.patch.object(video_preflight, "gpu_blocked", side_effect=slow):
            self.assertEqual(setup.run(), "cancelled")
        self.assertLess(time.monotonic() - began, 5)  # 答えが来るまで、中止を待たせない
        self.assertTrue((gpu / "ready").is_file())
        self.assertTrue((self.root / "cpu-1.4" / "ready").is_file())

    def test_what_the_driver_answered_stays_in_the_record(self):
        def blocked(tell):
            tell("475.14, GeForce GT 710")
            return "gpu_model"
        setup, lines = self.make(FakeRunner()), []
        with mock.patch.object(video_preflight, "gpu_blocked", side_effect=blocked):
            self.assertEqual(setup.run(on_line=lines.append), "ok")
        self.assertIn("475.14, GeForce GT 710", setup.log)
        self.assertIn("475.14, GeForce GT 710", lines)

    def test_a_gpu_that_cannot_work_keeps_the_cpu_environment_that_is_ready(self):
        env = self.ready_cpu_environment()
        runner = FakeRunner()
        with mock.patch.object(video_preflight, "gpu_blocked", return_value="gpu_model"):
            self.assertEqual(self.make(runner).run(), "ok")
        self.assertEqual(runner.calls, [["nvidia-smi", "-L"], [str(env / "Scripts" / "python.exe"), "-c", gpu_setup.CPU_CHECK]])
        self.assertTrue((env / "ready").is_file())

    def test_the_check_tells_an_unsupported_gpu_from_an_old_driver(self):
        """nvidia-smi で分からなかった物も、最後の確認の出力から、理由と次にすることを分けて伝える。"""
        warning = ("C:\\x\\torch\\cuda\\__init__.py:182: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old "
                   "(found version 11080). Please update your GPU driver")
        for output, cause in (
                ([warning, "  return torch._C._cuda_getDeviceCount() > 0", "Traceback (most recent call last):",
                  '  File "<string>", line 1, in <module>', "AssertionError"], "old_driver"),
                (["Traceback (most recent call last):", "RuntimeError: CUDA error: no kernel image is available for execution on the device",
                  "CUDA kernel errors might be asynchronously reported at some other API call"], "gpu_model")):
            with self.subTest(cause=cause):
                setup = self.make(FakeRunner(fail=("is_available",), says="\n".join(output)))
                original = setup.runner

                def runner(command, on_line, original=original):
                    return original(command, lambda text: [on_line(row) for row in text.split("\n")])
                runner.settings = {}
                setup.runner = runner
                self.assertEqual(setup.run(), "ok")
                self.assertEqual(setup.fallback, cause)
                shutil.rmtree(self.root / "gpu-1.4")
                shutil.rmtree(self.root / "cpu-1.4")

    def test_the_gpu_check_really_computes_on_the_gpu(self):
        """支えない GPU でも is_available と is_bf16_supported は True になる。計算を通さないと、準備済みになってしまう。"""
        ran = []

        class Tensor:
            def __matmul__(self, other):
                raise RuntimeError("CUDA error: no kernel image is available for execution on the device")

        def ones(*size, device=None, dtype=None):
            ran.append((device, dtype))
            return Tensor()
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
                                ones=ones, bfloat16="bf16")
        code = gpu_setup.CHECK.removeprefix(gpu_setup.IMPORTS + "; ")
        with self.assertRaisesRegex(RuntimeError, "no kernel image"):
            exec(code, {"torch": torch})
        self.assertEqual(ran, [("cuda", "bf16")])

    def test_setup_cmd_uses_the_same_check(self):
        text = (Path(__file__).parent / "Setup-GPU.cmd").read_text(encoding="ascii")
        self.assertIn(f'-c "{gpu_setup.CHECK}" || goto failed', text)

    def test_space_covers_the_other_parts_too(self):
        """2026-12-23 の配布元の値: ほかの部品は、取得 185 MB（作業用と控え）、展開 589 MB、.pyc 約 175 MB、Python と uv 約 150 MB。"""
        for mode in ("gpu", "cpu"):
            wheel, unpacked = gpu_setup.TORCH_SIZES[mode]
            others = 184_605_750 * 2 + 588_987_846 + 175_000_000 + 150_000_000
            self.assertGreaterEqual(gpu_setup.torch_bytes(mode)[1], unpacked + wheel + others)
            self.assertGreaterEqual(gpu_setup.torch_bytes(mode)[1], unpacked + wheel * 2 + 150_000_000)

    def test_setup_cmd_points_a_pc_without_nvidia_gpu_to_the_in_app_setup(self):
        text = (Path(__file__).parent / "Setup-GPU.cmd").read_text(encoding="ascii")
        self.assertIn("where nvidia-smi >nul 2>&1 || goto no_gpu", text)
        self.assertIn(":no_gpu", text)
        self.assertIn("CPU environment", text)

    def test_download_failure_is_python_step(self):
        def broken(*args):
            raise OSError("network down")
        self.assertEqual(self.make(FakeRunner(), fetch=broken).run(), "python:OSError: network down")

    def test_cancel_stops_and_kills_running_command(self):
        holder = {}

        def on_call(command):
            if "cu128" in " ".join(command):
                holder["setup"].cancel()
        runner = FakeRunner(on_call=on_call)
        setup = holder["setup"] = self.make(runner)
        self.assertEqual(setup.run(), "cancelled")
        self.assertTrue(runner.cancelled)
        self.assertFalse(any("-r" in c for c in runner.calls))
        self.assertFalse((self.root / "gpu-1.4" / "ready").exists())

    def test_cancel_before_the_run_starts_ends_as_cancelled_without_starting_anything(self):
        """始める前に届いていた中止を、始めるときに消さない（消すと、中止したのに準備が進む）。"""
        marker = self.root / "gpu-1.4" / "ready"
        marker.parent.mkdir()
        marker.write_text("OK\n", encoding="ascii")
        fetched = []
        runner = FakeRunner()
        setup = self.make(runner, fetch=lambda *args: fetched.append(args))
        setup.cancel()
        lines, steps = [], []
        self.assertEqual(setup.run(on_step=steps.append, on_line=lines.append), "cancelled")
        self.assertEqual(lines, ["中止しました。"])
        self.assertEqual((runner.calls, fetched, steps), ([], [], []))
        self.assertTrue(marker.is_file())  # 何も始めていないので、前に作った環境は使えるままにする

    def test_run_after_a_cancelled_run_starts_again(self):
        """中止は、その 1 回の準備だけを止める。次に run() を呼べば、初めから進む。"""
        for early in (True, False):
            with self.subTest(cancelled_before_the_run=early):
                runner = FakeRunner()
                setup = self.make(runner)
                if early:
                    setup.cancel()
                else:  # 1 つ目のコマンドの途中で中止する
                    runner.on_call = lambda command, runner=runner, setup=setup: len(runner.calls) == 1 and setup.cancel()
                self.assertEqual(setup.run(), "cancelled")
                self.assertEqual(setup.run(), "ok")
                self.assertTrue((self.root / "gpu-1.4" / "ready").is_file())
                (self.root / "gpu-1.4" / "ready").unlink()

    def test_cancel_that_cannot_stop_the_command_keeps_the_cancel_and_leaves_a_line_in_the_log(self):
        """動いているコマンドを止める処理が失敗しても、中止の操作を例外で途切れさせず、中止は覚えておく。"""
        runner = StuckRunner()
        setup = self.make(runner)
        setup.cancel()
        self.assertTrue(setup.cancelled)
        self.assertTrue(runner.cancelled)
        self.assertEqual(len(setup.log), 1)
        self.assertIn("止められませんでした", setup.log[0])
        self.assertIn("PermissionError", setup.log[0])
        self.assertIn("Access is denied", setup.log[0])

    def test_cancel_during_download(self):
        holder = {}

        def fetch(url, dest, on_progress, is_cancelled):
            holder["setup"].cancel()
            if is_cancelled():
                raise gpu_setup.Cancelled()
        setup = holder["setup"] = self.make(FakeRunner(), fetch=fetch)
        self.assertEqual(setup.run(), "cancelled")

    def test_failure_text_is_japanese_with_next_action(self):
        for key in [k for k, _ in gpu_setup.STEPS] + ["cancelled", "unsupported"]:
            with self.subTest(key=key):
                text = gpu_setup.failure_text(key)
                self.assertIn("次にすること: ", text)
                self.assertRegex(text, r"[ぁ-んァ-ン]")
                self.assertNotIn("Check the errors", text)
        self.assertIn("ドライバー", gpu_setup.failure_text("check"))
        self.assertIn("インターネット", gpu_setup.failure_text("python"))

    def test_step_names_are_japanese(self):
        self.assertEqual([k for k, _ in gpu_setup.STEPS], ["gpu", "python", "venv", "torch", "libs", "check"])
        for _, name in gpu_setup.STEPS:
            self.assertRegex(name, r"[ぁ-んァ-ン]")


class OtherPcTest(unittest.TestCase):
    """確認用の PC と違う PC（別の Python、壊れた環境、利用者の設定、切れる回線、足りない DLL）でも進めるか。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "山田 太郎" / "MovieMaker"
        self.root.mkdir(parents=True)
        self.req = self.root / "requirements-ai.txt"
        self.req.write_text("diffusers\n", encoding="utf-8")

    def make(self, runner, fetch=fake_fetch):
        return gpu_setup.GpuSetup(self.root, self.req, runner=runner, fetch=fetch, windows=True)

    def old_env(self, name="gpu-1.4", home=r"C:\gone\Python312"):
        env = self.root / name
        (env / "Scripts").mkdir(parents=True)
        (env / "Scripts" / "python.exe").write_bytes(b"old")
        (env / "pyvenv.cfg").write_text(f"home = {home}\n", encoding="utf-8")
        (env / "old.txt").write_text("前の準備の残り", encoding="utf-8")
        record = env / "Lib" / "site-packages" / "torch-2.8.0.dist-info" / "RECORD"
        record.parent.mkdir(parents=True)
        record.write_text("torch/lib/c10.dll,sha256=x,5\n", encoding="utf-8")  # 入れた記録だけが残り、実物が無い
        return env

    # 利用者の Python に頼らない
    def test_the_python_on_the_pc_is_never_used(self):
        """py が見つける Python は、ストア版・32 ビット・ARM 用のことがあり、環境が別の場所へできたり、PyTorch が無かったりする。"""
        runner = FakeRunner()
        self.assertEqual(self.make(runner).run(), "ok")
        self.assertFalse([c for c in runner.calls if c[0] == "py"])
        venv = next(c for c in runner.calls if "venv" in c)
        self.assertEqual(venv[0], str(self.root / "uv" / "uv.exe"))
        self.assertIn("only-managed", venv)
        self.assertIn("x86_64", venv[venv.index("--python") + 1])

    def test_the_managed_python_is_kept_in_the_folder_of_the_app(self):
        setup = self.make(FakeRunner())
        setup.run()
        self.assertEqual(setup.runner.settings["UV_PYTHON_INSTALL_DIR"], str(self.root / "python"))

    # 利用者の設定に引っ張られない
    def test_settings_of_the_user_do_not_reach_the_commands(self):
        user = {"PYTHONHOME": "C:\\x", "PYTHONPATH": "C:\\y", "PIP_INDEX_URL": "http://intra/", "PIP_USER": "1",
                "UV_INDEX_URL": "http://intra/", "UV_PYTHON": "3.9", "UV_OFFLINE": "1", "Pythonstartup": "x.py",
                "SSL_CERT_FILE": str(self.root / "gone.pem"), "PIP_CACHE_DIR": "D:\\pip", "SystemDrive": "C:"}
        env = gpu_setup.isolated_env(user)
        self.assertEqual(env["PIP_CONFIG_FILE"], os.devnull)
        self.assertEqual(env["UV_NO_CONFIG"], "1")
        self.assertEqual((env["PIP_CACHE_DIR"], env["SystemDrive"]), ("D:\\pip", "C:"))
        for name in user:
            if name not in ("PIP_CACHE_DIR", "SystemDrive"):
                self.assertNotIn(name, env)

    def test_a_certificate_file_that_exists_is_kept(self):
        env = gpu_setup.isolated_env({"SSL_CERT_FILE": str(self.req)})
        self.assertEqual(env["SSL_CERT_FILE"], str(self.req))

    def test_the_real_runner_starts_commands_with_the_isolated_settings(self):
        runner = gpu_setup.ProcessRunner()
        runner.settings = {"UV_PYTHON_INSTALL_DIR": "here"}
        lines = []
        code = "import os; print([os.environ.get(k) for k in ('PIP_USER', 'PIP_CONFIG_FILE', 'UV_PYTHON_INSTALL_DIR')])"
        with mock.patch.dict(os.environ, {"PIP_USER": "1", "PYTHONHOME": str(self.root)}):
            self.assertEqual(runner([sys.executable, "-c", code], lines.append), 0, lines)
        self.assertEqual(lines, [str([None, os.devnull, "here"])])

    # 壊れた残り物を作り直す
    def test_an_environment_whose_python_does_not_start_is_rebuilt(self):
        env = self.old_env()

        def broken(command):
            return "pip" in command and "--version" in command and (env / "old.txt").exists()
        runner = FakeRunner(fail=broken)
        self.assertEqual(self.make(runner).run(), "ok")
        self.assertFalse((env / "old.txt").exists())
        self.assertEqual(len([c for c in runner.calls if "venv" in c]), 2)

    def test_an_environment_that_uv_cannot_write_over_is_rebuilt(self):
        env = self.old_env()
        runner = FakeRunner(fail=lambda c: "venv" in c and (env / "old.txt").exists())
        self.assertEqual(self.make(runner).run(), "ok")
        self.assertFalse((env / "old.txt").exists())

    def test_a_managed_python_with_missing_files_is_installed_again(self):
        """uv は前に調べた結果を覚えているので、専用の Python のファイルが欠けていても、環境づくりまでは成功する。"""
        for reused in (True, False):
            with self.subTest(old_environment=reused):
                (self.root / "python").mkdir(exist_ok=True)
                env = self.root / "gpu-1.4"
                if reused:
                    self.old_env()
                fixed = []

                def broken(command):
                    fixed.extend(["yes"] if "--reinstall" in command else [])
                    return not fixed and "Scripts" in command[0]
                runner = FakeRunner(fail=broken)
                self.assertEqual(self.make(runner).run(), "ok")
                self.assertEqual(len([c for c in runner.calls if "--reinstall" in c]), 1)
                shutil.rmtree(env)

    def test_leftovers_that_break_a_later_step_are_rebuilt_once(self):
        for needle in ("whl/cu128", "-r ", "import torch"):
            with self.subTest(step=needle):
                env = self.old_env()
                runner = FakeRunner(fail=lambda c: needle in " ".join(c) and (env / "old.txt").exists())
                steps = []
                self.assertEqual(self.make(runner).run(on_step=steps.append), "ok")
                self.assertFalse((env / "old.txt").exists())
                self.assertEqual(steps.count(2), 2)
                shutil.rmtree(env)

    def test_a_new_environment_is_not_built_twice(self):
        runner = FakeRunner(fail=("cu128",))
        self.assertEqual(self.make(runner).run(), "torch")
        self.assertEqual(len([c for c in runner.calls if "venv" in c]), 1)

    def test_leftovers_are_kept_when_the_cause_is_outside_the_environment(self):
        """空きや回線のせいで止まったときに消すと、入れ終わった数 GB を取り直すことになる。"""
        for text, cause in (("OSError: [Errno 28] No space left on device", "disk"),
                            ("ReadTimeoutError: Read timed out.", "network"),
                            ("[WinError 32] 使用中です", "busy")):
            with self.subTest(cause=cause):
                env = self.old_env()
                self.assertEqual(self.make(FakeRunner(fail=("cu128",), says=text)).run(), f"torch:{cause}")
                self.assertTrue((env / "old.txt").exists())
                shutil.rmtree(env)

    def test_only_the_folder_of_the_environment_is_removed(self):
        env = self.old_env()
        other = self.old_env("cpu-1.4")
        models = self.root / "models"
        models.mkdir()
        self.make(FakeRunner(fail=lambda c: "whl/cu128" in " ".join(c) and (env / "old.txt").exists())).run()
        self.assertTrue((other / "old.txt").exists())
        self.assertTrue(models.is_dir())

    def test_folder_that_cannot_be_removed_is_reported_as_in_use(self):
        self.old_env()
        with mock.patch.object(gpu_setup.shutil, "rmtree", side_effect=PermissionError(13, "Access is denied")):
            result = self.make(FakeRunner(fail=("-r ",))).run()
        self.assertEqual(result, "venv:busy")  # 作り直しに戻った所で止まる

    def test_a_broken_or_old_uv_is_fetched_again(self):
        for says, fails in (("uv 0.5.1 (old)", ()), ("", ("uv.exe --version",))):
            with self.subTest(says=says):
                (self.root / "uv").mkdir(exist_ok=True)
                (self.root / "uv" / "uv.exe").write_bytes(b"broken")
                self.assertEqual(self.make(FakeRunner(fail=fails, says=says, says_for="--version")).run(), "ok")
                self.assertEqual((self.root / "uv" / "uv.exe").read_bytes(), b"MZ")

    # Visual C++ の部品
    def ready_runtime(self, version=b"new"):
        """本物の uv と pip のように、専用の Python と、環境の Scripts の DLL を置く。"""
        base = self.root / "python" / "cpython-3.12"
        base.mkdir(parents=True, exist_ok=True)
        (base / "vcruntime140.dll").write_bytes(b"old")

        def on_call(command):
            text = " ".join(command)
            env = self.root / "gpu-1.4"
            if "venv" in command:
                (env / "Scripts").mkdir(parents=True, exist_ok=True)
                (env / "pyvenv.cfg").write_text(f"home = {base}\nuv = 0.14.0\n", encoding="utf-8")
            if "-r " in text:
                for name in ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll"):
                    (env / "Scripts" / name).write_bytes(version)
        return base, on_call

    def test_the_visual_cpp_files_are_placed_beside_the_python_that_runs(self):
        """環境の python.exe は、専用の Python を起こすだけの物。DLL は、起こされる側の隣に無いと読まれない。"""
        base, on_call = self.ready_runtime()
        self.assertEqual(self.make(FakeRunner(on_call=on_call)).run(), "ok")
        self.assertEqual({p.name: p.read_bytes() for p in base.iterdir()},
                         {"msvcp140.dll": b"new", "msvcp140_1.dll": b"new", "vcruntime140.dll": b"new"})

    def test_the_visual_cpp_files_are_never_written_to_a_python_of_the_user(self):
        base, on_call = self.ready_runtime()
        users = Path(self.tmp.name) / "Python312"
        base.rename(users)

        def elsewhere(command):
            base.mkdir(exist_ok=True)
            on_call(command)
            (self.root / "gpu-1.4").mkdir(exist_ok=True)
            (self.root / "gpu-1.4" / "pyvenv.cfg").write_text(f"home = {users}\n", encoding="utf-8")
        self.assertEqual(self.make(FakeRunner(on_call=elsewhere)).run(), "ok")
        self.assertEqual([p.name for p in users.iterdir()], ["vcruntime140.dll"])
        self.assertEqual((users / "vcruntime140.dll").read_bytes(), b"old")

    def test_the_requirements_do_not_change_from_day_to_day(self):
        """版を決めていない部品があると、配布元の更新だけで、ある日から準備が止まる。PyTorch は、前の手順で版を決めて入れる。"""
        rows = [row for row in gpu_setup.requirements_file().read_text(encoding="utf-8").splitlines()
                if row.strip() and not row.startswith("#")]
        self.assertEqual([row for row in rows if not re.match(r"[\w-]+==[\w.]+(;|$)", row)], ["torch>=2.6,<3"])

    def test_pip_can_read_the_requirements_on_a_japanese_pc(self):
        """pip は、文字コードの印が無いと、PC の言語の文字コードで読むことがある。"""
        first = gpu_setup.requirements_file().read_bytes().split(b"\n")[0]
        self.assertEqual(re.search(rb"coding[:=]\s*([-\w.]+)", first)[1], b"utf-8")  # pip と同じ読み方

    def test_the_requirements_bring_the_visual_cpp_files(self):
        text = gpu_setup.requirements_file().read_text(encoding="utf-8")
        self.assertRegex(text, r'(?m)^msvc-runtime==\d+\.\d+\.\d+; sys_platform == "win32"$')

    # 回線
    def test_a_cut_line_is_tried_again(self):
        for needle in ("venv", "cu128", "-r "):
            with self.subTest(step=needle):
                tries = []

                def cut(command):
                    if needle in " ".join(command):
                        tries.append(command)
                        return len(tries) < 3
                    return False
                runner = FakeRunner(fail=cut, says="Connection broken: ConnectionResetError(10054)")
                self.assertEqual(self.make(runner).run(), "ok")
                self.assertEqual(len(tries), 3)

    def test_uv_is_fetched_again_after_a_cut_line(self):
        tries = []

        def fetch(*args):
            tries.append(1)
            if len(tries) < 3:
                raise ConnectionResetError(10054, "reset")
            fake_fetch(*args)
        self.assertEqual(self.make(FakeRunner(), fetch=fetch).run(), "ok")
        self.assertEqual(len(tries), 3)

    def test_uv_is_fetched_with_the_tool_of_windows_when_the_certificate_is_not_trusted(self):
        """Python は、Windows がまだ取り寄せていないルート証明書を知らない。curl.exe は Windows の検証を使う。"""
        def fetch(*args):
            raise OSError("<urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed>")

        def on_call(command):
            if "curl" in command[0]:
                fake_fetch("", Path(command[command.index("-o") + 1]), lambda pct: None, None)
        runner = FakeRunner(on_call=on_call)
        self.assertEqual(self.make(runner, fetch=fetch).run(), "ok")

    def test_cancel_while_waiting_to_try_again_stops_at_once(self):
        setup = self.make(FakeRunner(fail=("cu128",), says="Read timed out."))
        with mock.patch.object(gpu_setup, "RETRY_WAITS", (30, 30)):
            timer = threading.Timer(0.5, setup.cancel)
            timer.start()
            began = time.monotonic()
            self.assertEqual(setup.run(), "cancelled")
        self.assertLess(time.monotonic() - began, 5)

    # 止まった理由
    def test_the_cause_is_read_from_the_output(self):
        for text, cause in (
                ("ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device", "disk"),
                ("  Caused by: ディスクに十分な空き領域がありません。 (os error 112)", "disk"),
                ("WARNING: Retrying (Retry(total=4)) after connection broken by 'NewConnectionError(...)'", "network"),
                ("  Caused by: dns error: そのようなホストは不明です。 (os error 11001)", "network"),
                ("ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE", "network"),
                ("SSLError(SSLCertVerificationError(1, '[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed'))", "tls"),
                ("  Caused by: invalid peer certificate: UnknownIssuer", "tls"),
                ("PermissionError: [WinError 32] プロセスはファイルにアクセスできません。: 'c10.dll'", "busy"),
                ("ERROR: Could not install packages due to an OSError: [WinError 5] アクセスが拒否されました。", "busy"),
                ("起動できませんでした: uv.exe ([WinError 225] ウイルスまたは…)", "blocked"),
                ("ImportError: DLL load failed while importing _C: An Application Control policy has blocked this file.", "blocked"),
                ('OSError: [WinError 126] 指定されたモジュールが見つかりません。 Error loading "c10.dll"', "dll"),
                ("ImportError: DLL load failed while importing onnxruntime_pybind11_state: 指定された…", "dll"),
                ("OSError: [WinError 1455] ページング ファイルが小さすぎるため…", "memory"),
                ("ImportError: DLL load failed while importing _C: ページング ファイルが小さすぎるため、この操作を完了できません。", "memory"),
                ("ImportError: DLL load failed while importing _C: The paging file is too small for this operation to complete.",
                 "memory"),
                ("ImportError: DLL load failed while importing _C: このプログラムはグループ ポリシーによってブロックされています。", "blocked"),
                ("ImportError: DLL load failed while importing _C: ファイルにウイルスまたは望ましくない可能性のあるソフトウェアが含まれているため…",
                 "blocked"),
                ("OSError: [WinError 1392] ファイルまたはディレクトリが壊れているため、読み取ることができません。", "drive"),
                ("OSError('Tunnel connection failed: 407 Proxy Authentication Required')", "proxy"),
                ("URLError: <urlopen error Tunnel connection failed: 407 Proxy Authentication Required>", "proxy"),
                ("  cause: tunnel error: proxy authorization required", "proxy"),
                ("OSError: [WinError 206] ファイル名または拡張子が長すぎます。", "longpath")):
            with self.subTest(text=text):
                self.assertEqual(gpu_setup.find_cause(["始め", text, "ERROR: the command failed"], 1), cause)

    def test_a_proxy_that_does_not_answer_is_told_from_a_dead_line(self):
        lines = ["  cause: client error (Connect)", "  cause: tunnel error: failed to create underlying connection",
                 "  cause: tcp connect error", "  cause: 対象のコンピューターによって拒否されました。 (os error 10061)"]
        self.assertEqual(gpu_setup.find_cause(lines, 2), "proxy")
        self.assertEqual(gpu_setup.find_cause([lines[0], *lines[2:]], 2), "network")

    def test_the_last_reason_wins_over_a_line_that_recovered(self):
        lines = ["WARNING: Retrying after connection broken by 'ReadTimeoutError'",
                 "ERROR: Could not install packages due to an OSError: [Errno 28] No space left on device"]
        self.assertEqual(gpu_setup.find_cause(lines, 1), "disk")

    def test_the_cause_is_read_from_the_exit_code(self):
        for code, cause in ((0xC0000135, "dll"), (0xC0000005 - (1 << 32), "crash"), (0xC000001D, "cpu")):
            self.assertEqual(gpu_setup.find_cause([], code), cause)

    def test_an_unknown_reason_shows_the_last_error_line_as_it_is(self):
        error = "ERROR: No matching distribution found for torch==2.8.0"
        runner = FakeRunner(fail=("cu128",), says=error)
        result = self.make(runner).run()
        self.assertEqual(result, "torch:" + error)
        self.assertIn(error, gpu_setup.failure_text(result))
        self.assertIn("PyTorch を入れられませんでした", gpu_setup.failure_text(result))

    def test_each_cause_has_one_reason_and_one_action(self):
        actions = set()
        for cause in gpu_setup.CAUSES:
            text = gpu_setup.failure_text(f"torch:{cause}")
            self.assertEqual(text.count("次にすること: "), 1)
            self.assertNotEqual(text, gpu_setup.failure_text("torch"))
            actions.add(text.split("次にすること: ")[1])
        self.assertEqual(len(actions), len(gpu_setup.CAUSES))
        self.assertIn("vc_redist.x64.exe", gpu_setup.failure_text("check:dll", "cpu"))
        self.assertNotIn("インターネット", gpu_setup.failure_text("torch:disk"))

    def test_a_full_disk_outside_the_commands_is_named_too(self):
        self.assertEqual(self.make(BrokenRunner()).run(), "error:disk")

    # 記録のコピー
    def test_the_copied_record_has_no_name_of_the_user(self):
        home = r"C:\Users\Taro Yamada"
        with mock.patch.dict(os.environ, {"USERPROFILE": home, "USERNAME": "Taro Yamada", "COMPUTERNAME": "TARO-PC"}):
            text = gpu_setup.redact("\n".join((
                rf"> {home}\AppData\Local\MovieMaker\uv\uv.exe venv", r"c:\users\TAROYA~1\AppData\Local\Temp\pip-1",
                "OSError: 'C:\\\\Users\\\\Taro Yamada\\\\AppData\\\\x.dll'", "file:///C:/Users/" + "%E5%B1%B1/x",
                r"D:\作業\Taro Yamada\models", "host TARO-PC", "http://" + "taro:secret@proxy:8080", "/home/" + "taro/x")))
        for word in ("Taro", "TARO", "taro", "secret", "%E5"):
            self.assertNotIn(word, text)
        self.assertIn(r"\AppData\Local\MovieMaker\uv\uv.exe venv", text)
        self.assertIn(r"\models", text)

    def test_a_short_user_name_does_not_garble_the_record(self):
        home = r"C:\Users\a"
        with mock.patch.dict(os.environ, {"USERPROFILE": home, "USERNAME": "a", "COMPUTERNAME": "PC"}):
            self.assertEqual(gpu_setup.redact(rf"pip install at {home}\x"), r"pip install at C:\Users" + r"\（伏せました）\x")


class RuleRunner(FakeRunner):
    """rule がコマンドを受け取り、失敗させるときは（終了コード, 出力）を返す。uv は、環境の python.exe も作る。"""

    def __init__(self, rule=lambda text: None, on_call=None):
        super().__init__(on_call=on_call)
        self.rule = rule

    def __call__(self, command, on_line):
        code = super().__call__(command, on_line)
        found = self.rule(" ".join(command))
        if found:
            for text in found[1].splitlines():
                on_line(text)
            return found[0]
        if "venv" in command:
            python = Path(command[-1]) / "Scripts" / "python.exe"
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_bytes(b"new")
        return code

    def count(self, needle):
        return len([c for c in self.calls if needle in " ".join(c)])


REFUSED = ("ERROR: Could not find a version that satisfies the requirement msvc-runtime==14.51.36231 (from versions: none)\n"
           "ERROR: No matching distribution found for msvc-runtime==14.51.36231")
RETRYING = ("WARNING: Retrying (Retry(total=0, connect=None, read=None, redirect=None, status=None)) after connection broken "
            "by 'NewConnectionError(\"HTTPSConnection(host='pypi.org', port=443): Failed to establish a new connection\")'")


class KeepWhatWorksTest(unittest.TestCase):
    """準備のやり直しで、使えていた環境と、取得済みの大きな部品を失わせない。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "山田 太郎" / "MovieMaker"
        self.root.mkdir(parents=True)
        self.req = self.root / "requirements-ai.txt"
        self.req.write_text("diffusers\n", encoding="utf-8")

    def make(self, rule=lambda text: None, fetch=fake_fetch, on_call=None):
        return gpu_setup.GpuSetup(self.root, self.req, runner=RuleRunner(rule, on_call), fetch=fetch, windows=True)

    def ready_env(self, name="gpu-1.4", parts=()):
        """準備済みの環境。parts は、入れた記録（RECORD）にだけあって、実物が無いファイル。"""
        env = self.root / name
        info = env / "Lib" / "site-packages" / "torch-2.8.0.dist-info"
        info.mkdir(parents=True)
        (env / "Scripts").mkdir()
        (env / "Scripts" / "python.exe").write_bytes(b"old")
        (env / "pyvenv.cfg").write_text("home = C:\\Python312\n", encoding="utf-8")
        torch = info.parent / "torch"
        torch.mkdir()
        (torch / "version.py").write_bytes(b"12345678")
        (info / "METADATA").write_bytes(b"x")
        (info / "RECORD").write_text("".join(f"{name}\n" for name in (
            "torch/version.py,sha256=73l8gRjwLftklgfdXT-MdiMEjJwGPVMsyVxe16iYpk8,8", "torch/__pycache__/version.cpython-312.pyc,,", "../../Scripts/gone.exe,sha256=x,9",
            "torch-2.8.0.dist-info/RECORD,,", *parts)), encoding="utf-8")
        (env / "ready").write_text("OK\n", encoding="ascii")
        return env

    def assert_parts_kept(self, env, setup):
        self.assertTrue((env / "Lib" / "site-packages" / "torch" / "version.py").is_file())
        self.assertLessEqual(setup.runner.count("whl/cu128"), 1)

    # 環境を動かす確認（pip --version）の失敗
    def test_an_outside_cause_in_the_pip_check_keeps_the_environment(self):
        for text, cause in (("起動できませんでした: python.exe ([WinError 225] ウイルスまたは…)", "blocked"),
                            ("起動できませんでした: python.exe ([WinError 5] アクセスが拒否されました。)", "busy"),
                            ("MemoryError", "memory")):
            with self.subTest(cause=cause):
                env = self.ready_env()
                setup = self.make(lambda command, text=text: "pip --version" in command and (-1, text))
                self.assertEqual(setup.run(), f"venv:{cause}")
                self.assert_parts_kept(env, setup)
                self.assertEqual(setup.runner.count("--reinstall"), 0)
                shutil.rmtree(env)

    def test_a_part_the_last_check_does_not_use_is_put_back_alone(self):
        """最後の確認が読まない部品だけが欠けていると、準備は通るのに作成が止まる。その部品だけを入れ直す。"""
        def lose(site):
            (site / "accelerate" / "state.py").unlink()

        def spoil(site):
            (site / "accelerate" / "state.py").write_bytes(b"\0" * 5)
        for damage in (lose, spoil):
            with self.subTest(damage=damage.__name__):
                env = self.ready_env()
                site = env / "Lib" / "site-packages"
                info = site / "accelerate-1.16.0.dist-info"
                info.mkdir()
                (site / "accelerate").mkdir()
                (site / "accelerate" / "state.py").write_bytes(b"whole")
                digest = base64.urlsafe_b64encode(hashlib.sha256(b"whole").digest()).decode().rstrip("=")
                (info / "RECORD").write_text(f"accelerate/state.py,sha256={digest},5\naccelerate-1.16.0.dist-info/RECORD,,\n",
                                             encoding="utf-8")
                damage(site)

                def rule(command, site=site):
                    if "accelerate==1.16.0" in command:
                        (site / "accelerate" / "state.py").write_bytes(b"whole")
                setup = self.make(rule)
                self.assertEqual(setup.run(), "ok")
                self.assertEqual(setup.runner.count("accelerate==1.16.0"), 1)
                self.assertEqual(setup.missing_part(contents=True), "")
                self.assertTrue((env / "ready").is_file())
                self.assert_parts_kept(env, setup)
                shutil.rmtree(env)

    def test_a_part_that_cannot_be_put_back_keeps_the_environment(self):
        env = self.ready_env(parts=["torch/lost.py,sha256=x,3"])
        setup = self.make(lambda command: "--ignore-installed" in command and (1, "ConnectionError: [Errno 11001] getaddrinfo failed"))
        self.assertEqual(setup.run(), "libs:network")
        self.assertTrue((env / "Lib" / "site-packages" / "torch" / "version.py").is_file())
        self.assertTrue((env / "ready").is_file())  # 使えていた環境は、使えるまま残す
        self.assertIn("https://download.pytorch.org/whl/cu128", next(" ".join(c) for c in setup.runner.calls if "--ignore-installed" in c))

    def test_a_repaired_python_keeps_the_environment(self):
        """壊れていたのが専用の Python だけなら、入れ直せば動く。環境（展開後 約 7.4 GB）は消さない。"""
        env, fixed = self.ready_env(), []

        def rule(command):
            fixed.extend(["yes"] if "--reinstall" in command else [])
            return not fixed and "pip --version" in command and (106, "No Python at 'python.exe'")
        setup = self.make(rule)
        self.assertEqual(setup.run(), "ok")
        self.assert_parts_kept(env, setup)

    def test_a_python_that_cannot_be_installed_again_keeps_the_environment(self):
        env = self.ready_env()
        setup = self.make(lambda command: ("pip --version" in command and (1, "")) or
                          ("--reinstall" in command and (2, "  Caused by: dns error: (os error 11001)")))
        self.assertEqual(setup.run(), "venv:network")
        self.assert_parts_kept(env, setup)

    def test_uv_that_fails_for_an_unknown_reason_keeps_an_environment_that_runs(self):
        env = self.ready_env()
        setup = self.make(lambda command: "uv.exe venv" in command and (2, "error: something new"))
        self.assertEqual(setup.run(), "venv:error: something new")
        self.assert_parts_kept(env, setup)

    # 部品を入れる手順の失敗
    def test_a_refused_download_is_told_and_keeps_the_environment(self):
        for needle in ("whl/cu128", "-r "):
            with self.subTest(step=needle):
                env = self.ready_env()
                setup = self.make(lambda command: needle in command and (1, REFUSED))
                result = setup.run()
                self.assert_parts_kept(env, setup)
                self.assertEqual(setup.runner.count("uv.exe venv"), 1)
                text = gpu_setup.failure_text(result)
                self.assertIn("No matching distribution found for msvc-runtime", text)
                self.assertIn("別の回線", text.split("次にすること: ")[1])
                shutil.rmtree(env)

    def test_an_unknown_failure_keeps_the_environment(self):
        for needle, key in (("whl/cu128", "torch"), ("-r ", "libs")):
            for says in ("", "ERROR: Could not install packages due to an OSError: [Errno 22] Invalid argument"):
                with self.subTest(step=key, says=says):
                    env = self.ready_env()
                    setup = self.make(lambda command: needle in command and (1, says))
                    self.assertEqual(setup.run(), f"{key}:{says}".rstrip(":"))
                    self.assert_parts_kept(env, setup)
                    shutil.rmtree(env)

    def test_a_failure_on_the_side_of_the_gpu_keeps_the_environment_and_goes_to_the_cpu(self):
        for code, text in ((1, "RuntimeError: No CUDA GPUs are available"),
                           (0xC0000005, ""), (1, "AssertionError"),
                           (1, 'OSError: [WinError 126] 指定されたモジュールが見つかりません。 Error loading "c10.dll"'),
                           (1, "MemoryError"), (1, "ValueError: something new")):
            with self.subTest(text=text or hex(code)):
                env = self.ready_env()
                setup = self.make(lambda command: "is_available" in command and (code, text))
                self.assertEqual(setup.run(), "ok")
                self.assertEqual(setup.mode, "cpu")
                self.assertTrue(setup.fallback)
                self.assert_parts_kept(env, setup)
                self.assertFalse((env / "ready").exists())
                shutil.rmtree(env)
                shutil.rmtree(self.root / "cpu-1.4")

    def test_missing_parts_are_the_proof_that_rebuilds_the_environment(self):
        """pip は、入れた記録があるだけで「もう入っている」と答える。欠けが分かったときは、作り直さないと直らない。"""
        for parts, text in ((("torch/lib/c10.dll,sha256=x,5",), 'OSError: [WinError 126] … Error loading "c10.dll"'),
                            (("torch/version.py,sha256=x,8", "torch/gone.py,sha256=x,5"), "RuntimeError: broken"),
                            ((), "ModuleNotFoundError: No module named 'torch._utils'"),
                            ((), "OSError: [WinError 193] %1 は有効な Win32 アプリケーションではありません。 Error loading \"c10.dll\"")):
            with self.subTest(text=text):
                env = self.ready_env(parts=parts)
                old = env / "Lib"
                setup = self.make(lambda command: "is_available" in command and old.exists() and (1, text))
                self.assertEqual(setup.run(), "ok")
                self.assertEqual(setup.mode, "gpu")
                self.assertFalse(old.exists())
                shutil.rmtree(env)

    def test_a_file_cut_short_is_a_missing_part(self):
        env = self.ready_env()
        setup = self.make()
        self.assertEqual(setup.missing_part(), "")
        (env / "Lib" / "site-packages" / "torch" / "version.py").write_bytes(b"1234")
        self.assertEqual(setup.missing_part(), "torch/version.py")

    def test_a_python_that_does_not_start_for_an_unknown_reason_keeps_the_environment(self):
        """ほかのソフトに止められたときなど、原因の分からない失敗で消すと、直らないうえに、入れ終わった部品も失う。"""
        for code, text in ((1, ""), (0xC0000022, ""), (0xC0000142, ""), (1, "OSError: [Errno 22] Invalid argument")):
            with self.subTest(code=hex(code), text=text):
                env = self.ready_env()
                setup = self.make(lambda command: "pip --version" in command and (code, text))
                self.assertTrue(setup.run().startswith("venv"))
                self.assert_parts_kept(env, setup)
                shutil.rmtree(env)

    def test_a_broken_shared_python_keeps_the_environment_even_when_uv_failed_too(self):
        env, fixed = self.ready_env(), []

        def rule(command):
            fixed.extend(["yes"] if "--reinstall" in command else [])
            return not fixed and ("uv.exe venv" in command or "pip --version" in command) and (1, "error: something new")
        setup = self.make(rule)
        self.assertEqual(setup.run(), "ok")
        self.assert_parts_kept(env, setup)

    def test_pip_that_is_gone_rebuilds_the_environment(self):
        env = self.ready_env()
        old = env / "Lib"
        setup = self.make(lambda command: "pip --version" in command and old.exists() and (1, "python.exe: No module named pip"))
        self.assertEqual(setup.run(), "ok")
        self.assertFalse(old.exists())
        # 控えの uv のファイルも、環境といっしょに壊れていることがある
        self.assertIn("--no-cache", [c for c in setup.runner.calls if "venv" in c][-1])

    def test_a_part_broken_without_a_change_of_size_rebuilds_the_environment(self):
        env = self.ready_env()
        old = env / "Lib"
        (old / "site-packages" / "torch" / "version.py").write_bytes(bytes(8))
        setup = self.make(lambda command: "is_available" in command and old.exists() and
                          (1, "ImportError: DLL load failed while importing _C"))
        self.assertEqual((setup.run(), setup.mode), ("ok", "gpu"))
        self.assertFalse(old.exists())

    def test_the_reason_on_the_line_after_the_error_is_read(self):
        env = self.ready_env()
        old = env / "Lib"
        text = ("RuntimeError: Failed to import diffusers.pipelines because of the following error:\n"
                "source code string cannot contain null bytes")
        setup = self.make(lambda command: "is_available" in command and old.exists() and (1, text))
        self.assertEqual((setup.run(), setup.mode), ("ok", "gpu"))
        self.assertFalse(old.exists())

    def test_a_broken_copy_kept_by_pip_is_not_used_again(self):
        text = "ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE."
        setup = self.make(lambda command: "whl/cu128" in command and "--no-cache-dir" not in command and (1, text))
        with mock.patch.object(gpu_setup, "RETRY_WAITS", (0, 0)):
            self.assertEqual(setup.run(), "ok")

    def test_an_environment_whose_python_did_not_start_is_not_called_ready(self):
        env = self.ready_env()
        setup = self.make(lambda command: (("pip --version" in command or "is_available" in command) and (1, "")) or
                          ("--reinstall" in command and (2, "  Caused by: dns error: (os error 11001)")))
        with mock.patch.object(gpu_setup, "RETRY_WAITS", ()):
            self.assertEqual(setup.run(), "venv:network")
        self.assertFalse((env / "ready").exists())
        self.assertFalse(setup.kept)

    def test_a_standard_part_gone_from_the_shared_python_keeps_the_environment(self):
        """pip が使わない標準の部品だけが消えると、最後の確認で初めて分かる。環境を消しても、共有の Python は直らない。"""
        env, fixed = self.ready_env(), []

        def rule(command):
            fixed.extend(["yes"] if "--reinstall" in command else [])
            return not fixed and "is_available" in command and (1, "ModuleNotFoundError: No module named 'unittest'")
        setup = self.make(rule)
        self.assertEqual((setup.run(), setup.mode), ("ok", "gpu"))
        self.assertTrue((env / "Lib" / "site-packages" / "torch" / "version.py").is_file())

    def test_an_environment_that_does_not_start_is_not_called_usable_even_if_untouched(self):
        env = self.ready_env()
        setup = self.make(lambda command: ("uv.exe venv" in command and (2, "  Caused by: dns error: (os error 11001)")) or
                          ("import sys" in command and (103, "")))
        with mock.patch.object(gpu_setup, "RETRY_WAITS", ()):
            self.assertEqual(setup.run(), "venv:network")
        self.assertFalse((env / "ready").exists())
        self.assertFalse(setup.kept)

    def test_a_broken_record_is_a_broken_part(self):
        for content in (bytes(200_000), bytes(100), b"\xff\xfe\x80", b""):
            with self.subTest(size=len(content)):
                env = self.ready_env()
                (env / "Lib" / "site-packages" / "torch-2.8.0.dist-info" / "RECORD").write_bytes(content)
                self.assertEqual(self.make().missing_part(), "torch-2.8.0.dist-info/RECORD")
                shutil.rmtree(env)

    def test_a_broken_copy_kept_by_uv_does_not_stop_the_first_setup(self):
        setup = self.make(lambda command: "uv.exe venv" in command and "--no-cache" not in command and
                          (2, "error: Failed to install seed packages into virtual environment"))
        self.assertEqual(setup.run(), "ok")

    # 準備済みの印
    def test_an_environment_that_was_not_touched_stays_ready(self):
        def offline(*_args):
            raise OSError("<urlopen error [Errno 11001] getaddrinfo failed>")
        for rule, fetch, result in (
                (lambda command: "curl" in command and (6, ""), offline, "python:network"),
                (lambda command: "uv.exe venv" in command and (2, "  Caused by: dns error: (os error 11001)"),
                 fake_fetch, "venv:network")):
            with self.subTest(result=result):
                env = self.ready_env()
                setup = self.make(rule, fetch)
                self.assertEqual(setup.run(), result)
                self.assertTrue((env / "ready").is_file())
                self.assertTrue(setup.kept)
                shutil.rmtree(self.root / "uv", ignore_errors=True)
                shutil.rmtree(env)

    def test_a_cancel_before_the_environment_is_touched_keeps_it_ready(self):
        env, holder = self.ready_env(), {}
        setup = holder["setup"] = self.make(on_call=lambda command: holder["setup"].cancel())
        self.assertEqual(setup.run(), "cancelled")
        self.assertTrue((env / "ready").is_file())

    def test_a_touched_environment_is_ready_again_only_when_it_still_runs(self):
        for runs in (True, False):
            with self.subTest(runs=runs):
                env = self.ready_env()
                setup = self.make(lambda command: ("-r " in command and (1, "Connection broken: ConnectionResetError(10054)"))
                                  or ("is_available" in command and not runs and (1, "AssertionError")))
                self.assertEqual(setup.run(), "libs:network")
                self.assertEqual((env / "ready").is_file(), runs)
                self.assertEqual(setup.kept, runs)
                shutil.rmtree(env)

    def test_the_gpu_environment_is_not_lost_when_nvidia_smi_fails_once(self):
        """GPU が見つからず CPU 用を作る途中で止まったら、GPU 用がまだ動くかを確かめてから、準備済みに戻す。

        GPU 用が初めから動く PC では、CPU 用に移らない（次の試験）。ここでは、CPU 用に移ったあとで GPU が戻る。"""
        for runs in (True, False):
            with self.subTest(runs=runs):
                env, stopped = self.ready_env(), []

                def rule(command):
                    if "whl/cpu" in command:
                        stopped.append(command)
                        return 1, "Read timed out."
                    return ("nvidia-smi" in command and (1, "")) or (
                        "is_available" in command and not (runs and stopped) and (1, "AssertionError"))
                setup = self.make(rule)
                self.assertEqual(setup.run(), "torch:network")
                self.assertEqual((env / "ready").is_file(), runs)
                shutil.rmtree(env)

    def test_a_ready_gpu_environment_that_runs_is_used_when_nvidia_smi_fails(self):
        """nvidia-smi が答えなくても、準備済みの GPU 用で GPU の計算が通るなら、GPU はある。CPU 用に移らない。"""
        env, modes = self.ready_env(), []
        setup = self.make(lambda command: "nvidia-smi" in command and (1, ""))
        self.assertEqual(setup.run(on_mode=modes.append), "ok")
        self.assertEqual((setup.mode, modes), ("gpu", ["gpu"]))
        self.assertTrue((env / "ready").is_file())
        self.assertFalse((self.root / "cpu-1.4").exists())
        self.assertEqual(setup.runner.count("whl/cpu"), 0)

    def test_a_gpu_that_is_really_gone_still_gets_the_cpu_environment(self):
        env = self.ready_env()
        setup = self.make(lambda command: ("nvidia-smi" in command and (1, "")) or
                          ("is_available" in command and (1, "AssertionError")))
        self.assertEqual((setup.run(), setup.mode), ("ok", "cpu"))
        self.assertFalse((env / "ready").exists())
        self.assertTrue((self.root / "cpu-1.4" / "ready").is_file())

    def cancelled_at(self, needle, name, says="", then=None, before=lambda command: None):
        """name の環境のやり直しを、needle を含むコマンドの途中で中止する。says はそのコマンドの出力、then はその間に起きる事。"""
        holder = {}

        def rule(command):
            if name == "cpu-1.4" and "nvidia-smi" in command:
                return 1, ""
            if needle in command:
                if then:
                    then()
                holder["setup"].cancel()
                return -1, says
            return before(command)
        setup = holder["setup"] = self.make(rule)
        self.assertEqual(setup.run(), "cancelled")
        return setup

    def test_a_cancel_before_pip_changes_anything_keeps_the_environment_ready(self):
        """入っている部品を確かめているだけの間の中止では、使えていた環境を「まだ」に戻さない。"""
        for name, needle in (("cpu-1.4", "whl/cpu"), ("cpu-1.4", "-r "), ("cpu-1.4", "import torch"),
                             ("gpu-1.4", "whl/cu128"), ("gpu-1.4", "is_available"), ("cpu-1.4", "pip --version")):
            with self.subTest(name=name, needle=needle):
                env = self.ready_env(name)
                setup = self.cancelled_at(needle, name, "Requirement already satisfied: torch==2.8.0")
                self.assertTrue((env / "ready").is_file())
                self.assertTrue(setup.kept)
                shutil.rmtree(env)

    def test_a_cancel_while_pip_changes_the_parts_does_not_call_the_environment_ready(self):
        def replace(env):
            site = env / "Lib" / "site-packages"
            (site / "torch").rename(site / "~orch")
        for says, change in (("Installing collected packages: torch", None), ("", replace)):
            with self.subTest(says=says):
                env = self.ready_env("cpu-1.4")
                setup = self.cancelled_at("whl/cpu", "cpu-1.4", says, change and (lambda: change(env)))
                self.assertFalse((env / "ready").exists())
                self.assertFalse(setup.kept)
                shutil.rmtree(env)

    def test_a_cancel_while_the_kept_environment_is_checked_keeps_it_ready(self):
        """取得に失敗したあとの、前の環境が使えるかの確認を中止しても、部品が前のままなら、使える物を失わせない。"""
        env = self.ready_env("cpu-1.4")
        holder = {}

        def rule(command):
            if "import torch" in command:
                holder["setup"].cancel()
                return -1, ""
            return ("nvidia-smi" in command and (1, "")) or ("-r " in command and (1, "Read timed out."))
        setup = holder["setup"] = self.make(rule)
        self.assertEqual(setup.run(), "libs:network")
        self.assertTrue((env / "ready").is_file())

    def test_a_cancel_during_the_last_check_does_not_restore_what_failed_in_the_same_run(self):
        """GPU 用が動かないと分かったあとに中止しても、GPU 用を準備済みに戻さない（戻すと、動かないほうが先に使われる）。"""
        for cancel_at in ("float(torch.ones(2)", "is_available"):  # CPU 用を確かめる間、GPU 用をもう一度確かめる間
            with self.subTest(cancel_at=cancel_at):
                gpu, cpu, holder, stopped = self.ready_env(), self.ready_env("cpu-1.4"), {}, []

                def rule(command):
                    if stopped and cancel_at in command:
                        holder["setup"].cancel()
                        return -1, ""
                    if "whl/cpu" in command:
                        stopped.append(command)
                        return 1, "Read timed out."
                    return ("nvidia-smi" in command or "is_available" in command) and (1, "AssertionError")
                setup = holder["setup"] = self.make(rule)
                self.assertEqual(setup.run(), "torch:network")
                self.assertFalse((gpu / "ready").exists())
                self.assertTrue((cpu / "ready").is_file())  # 部品は前のままで、落ちてもいない
                self.assertEqual(setup.log.count(gpu_setup.KEPT), 1)
                shutil.rmtree(gpu)
                shutil.rmtree(cpu)

    def test_a_cancel_does_not_restore_an_environment_that_was_found_broken(self):
        """壊れていると分かった環境を、部品を 1 つずつ確かめている間に中止しても、「そのまま使えます」と伝えない。"""
        for text, parts in (("ModuleNotFoundError: No module named 'pip._vendor.rich'", ()),
                            ("ERROR: 分からない失敗", ("torch/gone.py,sha256=x,5",))):
            with self.subTest(text=text):
                env = self.ready_env("cpu-1.4", parts)
                setup = self.make(lambda command: ("nvidia-smi" in command and (1, "")) or
                                  ("whl/cpu" in command and (1, text)))
                find = setup.missing_part

                def stopped(contents=False):
                    if contents:
                        setup.cancel()
                    return find(contents)
                with mock.patch.object(setup, "missing_part", stopped):
                    self.assertEqual(setup.run(), "cancelled")
                self.assertFalse((env / "ready").exists())
                self.assertFalse(setup.kept)
                shutil.rmtree(env)

    def test_a_cancel_while_a_broken_python_is_repaired_does_not_call_the_environment_ready(self):
        env = self.ready_env("cpu-1.4")
        self.cancelled_at("--reinstall", "cpu-1.4", before=lambda command: "pip --version" in command and (106, "No Python"))
        self.assertFalse((env / "ready").exists())

    def test_a_cancel_after_a_repair_does_not_restore_an_environment_that_misses_a_part(self):
        """つなぎ直しに失敗し、部品の欠けも見つけた環境は、Python を入れ直したあとに中止しても、準備済みに戻さない。"""
        for moment in ("pip --version", "whl/cpu"):
            with self.subTest(moment=moment):
                env = self.ready_env("cpu-1.4", ("torch/gone.py,sha256=x,5",))
                seen = []

                def fails(command):
                    if "nvidia-smi" in command:
                        return 1, ""
                    if "--reinstall" in command:
                        seen.append(command)
                    elif "uv.exe venv" in command and not seen:
                        return 2, "ERROR: 分からない失敗"
                    elif moment in command and seen:
                        setup.cancel()
                    return None
                setup = self.make(fails)
                self.assertEqual(setup.run(), "cancelled")
                self.assertTrue(seen)
                self.assertFalse((env / "ready").exists())
                self.assertFalse(setup.kept)
                shutil.rmtree(env)

    def test_the_reason_the_gpu_was_not_used_is_kept_beside_the_cpu_environment(self):
        note = self.root / "cpu-1.4" / gpu_setup.GPU_UNUSED
        for text, cause in (("AssertionError", True), ("MemoryError", "memory"), ("ValueError: 新しい", "ValueError: 新しい")):
            with self.subTest(text=text):
                self.assertEqual(self.make(lambda command: "is_available" in command and (1, text)).run(), "ok")
                self.assertEqual(gpu_setup.gpu_unused(note.parent), cause)
        # GPU の無い PC として作り直したら、前の理由を残さない
        self.assertEqual(self.make(lambda command: "nvidia-smi" in command and (1, "")).run(), "ok")
        self.assertFalse(note.exists())
        self.assertEqual(gpu_setup.gpu_unused(note.parent), "")

    def test_the_screen_says_that_the_earlier_environment_still_works(self):
        self.ready_env()
        setup = self.make(lambda command: "uv.exe venv" in command and (2, "  Caused by: dns error: (os error 11001)"))
        with mock.patch.dict(os.environ, {"MOVIEMAKER_LOG_DIR": str(self.root / "logs")}):
            dialog = gpu_setup.GpuSetupDialog(setup=setup, autostart=False)
            dialog.start()
            dialog.thread.wait(10000)
            APP.processEvents()
        self.assertIn(gpu_setup.KEPT, dialog.message.text())

    # GPU 用と CPU 用で共有する Python
    def test_the_visual_cpp_files_return_at_once_after_the_shared_python_is_installed_again(self):
        """PyTorch の取得で止まっても、残っている CPU 用の環境は動くままにする。"""
        base = self.root / "python" / "cpython-3.12"
        base.mkdir(parents=True)
        for name in ("gpu-1.4", "cpu-1.4"):
            env = self.ready_env(name)
            (env / "pyvenv.cfg").write_text(f"home = {base}\n", encoding="utf-8")
        (env / "Scripts" / "msvcp140.dll").write_bytes(b"dll")
        (base / "msvcp140.dll").write_bytes(b"dll")
        seen = []

        def on_call(command):
            if "--reinstall" in command:
                (base / "msvcp140.dll").unlink()  # 本物の uv は、フォルダーごと置き換える
                seen.append("入れ直し")
            elif seen:
                seen.append((base / "msvcp140.dll").is_file())
        setup = self.make(lambda command: ("gpu-1.4" in command and "pip --version" in command and (1, "No module named pip")) or
                          ("whl/cu128" in command and (1, "Read timed out.")), on_call=on_call)
        self.assertEqual(setup.run(), "torch:network")
        self.assertTrue((self.root / "cpu-1.4" / "ready").is_file())
        self.assertEqual((base / "msvcp140.dll").read_bytes(), b"dll")
        self.assertGreater(len(seen), 1)
        self.assertTrue(all(seen))  # 次のコマンドが始まるときには、もう戻っている

    # 止まった理由
    def test_a_warning_that_recovered_is_not_the_cause(self):
        warning = "WARNING: Retrying (Retry(total=7)) after connection broken by 'ReadTimeoutError(\"Read timed out.\")'"
        for lines in ((warning, "Downloading torch.whl", "ERROR: Could not install packages due to an OSError: [Errno 22] Invalid argument"),
                      (warning, "ERROR: Could not install packages due to an OSError: [Errno 22] Invalid argument"),
                      (warning, "Collecting a", "ERROR: Cannot install a and b because these package versions have conflicting dependencies.")):
            self.assertIsNone(gpu_setup.find_cause(lines, 1))
            self.assertEqual(gpu_setup.last_error(lines), lines[-1])

    def test_a_refusal_and_a_dead_line_are_told_apart(self):
        """どちらでも、pip の最後の行は同じ「No matching distribution found」になる。"""
        refused = REFUSED.splitlines()
        self.assertEqual(gpu_setup.find_cause(refused, 1), "source")
        self.assertEqual(gpu_setup.find_cause([RETRYING, *refused], 1), "network")
        self.assertEqual(gpu_setup.find_cause([RETRYING, "Collecting numpy", *refused], 1), "source")
        self.assertEqual(gpu_setup.find_cause(["ERROR: HTTP error 403 while getting https://x/torch.whl"], 1), "source")
        self.assertEqual(gpu_setup.find_cause(["error: Failed to download", "  Caused by: HTTP status client error (403 Forbidden)"], 2), "source")
        self.assertEqual(gpu_setup.find_cause(["ERROR: HTTP error 503 while getting https://x/torch.whl"], 1), "network")

    # GPU を使えず CPU 用に移ったとき
    def test_the_driver_is_blamed_only_when_the_gpu_was_refused(self):
        for text, reason, blamed in (
                ("AssertionError", "PyTorch から使えませんでした", True),
                ("RuntimeError: No CUDA GPUs are available", "PyTorch から使えませんでした", True),
                ('OSError: [WinError 126] … Error loading "c10.dll"', gpu_setup.CAUSES["dll"][0], False),
                ("OSError: [WinError 1455] ページング ファイルが小さすぎるため…", gpu_setup.CAUSES["memory"][0], False),
                ("torch.OutOfMemoryError: CUDA out of memory.", "GPU のメモリーが足りません", False),
                ("ValueError: something new", "ValueError: something new", False)):
            with self.subTest(text=text):
                setup, lines = self.make(lambda command: "is_available" in command and (1, text)), []
                self.assertEqual(setup.run(on_line=lines.append), "ok")
                done = gpu_setup.done_text(setup.mode, setup.fallback)
                stopped = gpu_setup.failure_text("torch:network", setup.mode, setup.fallback)
                self.assertIn(reason, done)
                self.assertIn(gpu_setup.CAUSES["network"][0], stopped)
                self.assertIn("立ち絵の待機・AI 作画・相談が使えます", done)
                for shown in (done, stopped, "\n".join(line for line in lines if not line.startswith((">", "output")))):
                    self.assertEqual("ドライバー" in shown, blamed and shown is not stopped, shown)
                shutil.rmtree(self.root / "gpu-1.4")
                shutil.rmtree(self.root / "cpu-1.4")

    def test_the_long_path_advice_shows_where_the_steps_are(self):
        action = gpu_setup.CAUSES["longpath"][1]
        self.assertIn("https://learn.microsoft.com/ja-jp/windows/win32/fileio/maximum-file-path-limitation", action)
        self.assertNotIn("LongPathsEnabled", action)


class StopsOnOtherPcTest(unittest.TestCase):
    """ほかのソフトや、もう 1 つの MovieMaker との重なりで止まるとき。"""

    setUp, make, ready_env = KeepWhatWorksTest.setUp, KeepWhatWorksTest.make, KeepWhatWorksTest.ready_env

    # 準備の重なり
    def test_two_setups_do_not_write_the_same_environment_at_once(self):
        second, env = self.make(), self.ready_env()
        results = []

        def other(command):
            if "whl/cu128" in command:
                results.append(second.run())
            return None
        first = self.make(other)
        self.assertEqual(first.run(), "ok")
        self.assertEqual(results, ["running"])
        self.assertEqual(second.runner.calls, [])  # 何も動かさず、何も変えない
        self.assertIn("別の画面", "\n".join(second.log))
        text = gpu_setup.failure_text("running")
        self.assertIn("別の画面", text)
        self.assertIn("次にすること: ", text)
        self.assertTrue((env / "ready").is_file())
        self.assertEqual(second.run(), "ok")  # 終わったあとは進める

    def test_a_waiting_setup_does_not_take_the_ready_mark_away(self):
        first, second = self.make(), self.make()
        env = self.ready_env()
        self.assertTrue(first._claim())
        self.assertEqual(second.run(), "running")
        self.assertTrue((env / "ready").is_file())
        first._release()
        self.assertEqual(second.run(), "ok")

    def test_a_place_where_no_mark_can_be_made_does_not_stop_the_setup(self):
        (self.root / gpu_setup.LOCK_NAME).mkdir()
        self.assertEqual(self.make().run(), "ok")

    # GPU のメモリー不足
    def test_a_busy_gpu_keeps_the_ready_gpu_environment_and_says_what_to_do(self):
        for text in ("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 MiB.",
                     "RuntimeError: CUDA error: out of memory"):
            with self.subTest(text=text):
                env = self.ready_env()
                setup = self.make(lambda command: "is_available" in command and (1, text))
                self.assertEqual(setup.run(), "check:gpu_memory")
                self.assertEqual((setup.mode, setup.fallback, setup.kept), ("gpu", False, True))
                self.assertTrue((env / "ready").is_file())
                self.assertFalse((self.root / "cpu-1.4").exists())
                shown = gpu_setup.failure_text("check:gpu_memory", setup.mode, setup.fallback)
                self.assertIn("ほかのソフトを閉じて", shown)
                self.assertNotIn("ドライバー", shown)
                self.assertIn(text, "\n".join(setup.log))
                shutil.rmtree(env)

    def test_a_gpu_that_is_busy_for_a_moment_is_asked_again(self):
        seen = []

        def rule(command):
            if "is_available" in command:
                seen.append(command)
                return (1, "torch.OutOfMemoryError: CUDA out of memory.") if len(seen) == 1 else None
        setup = self.make(rule)
        self.assertEqual((setup.run(), setup.mode, len(seen)), ("ok", "gpu", 2))

    def test_a_busy_gpu_is_a_gpu_even_when_nvidia_smi_fails(self):
        env = self.ready_env()
        setup = self.make(lambda command: ("nvidia-smi" in command and (1, "")) or (
            "is_available" in command and (1, "torch.OutOfMemoryError: CUDA out of memory.")))
        self.assertEqual((setup.run(), setup.mode), ("check:gpu_memory", "gpu"))
        self.assertTrue((env / "ready").is_file())

    def test_a_busy_gpu_does_not_take_the_environment_away_when_another_step_failed(self):
        env = self.ready_env()
        setup = self.make(lambda command: ("-r " in command and (1, "Read timed out.")) or (
            "is_available" in command and (1, "torch.OutOfMemoryError: CUDA out of memory.")))
        self.assertEqual(setup.run(), "libs:network")
        self.assertTrue((env / "ready").is_file())

    def test_a_first_setup_on_a_busy_gpu_still_makes_the_cpu_environment(self):
        """まだ何も使えない PC では、待ってもだめなら、CPU で動く機能だけでも使えるようにする。"""
        setup = self.make(lambda command: "is_available" in command and (1, "RuntimeError: CUDA error: out of memory"))
        self.assertEqual((setup.run(), setup.mode, setup.fallback), ("ok", "cpu", "gpu_memory"))

    # 起動できなかった環境
    def test_a_cancel_while_waiting_for_a_python_that_did_not_start_does_not_call_it_ready(self):
        for needle in ("pip --version", "whl/cpu"):
            with self.subTest(needle=needle):
                env = self.ready_env("cpu-1.4")
                setup = self.make(lambda command: ("nvidia-smi" in command and (1, "")) or (
                    needle in command and (-1, "起動できませんでした: python.exe ([WinError 5] アクセスが拒否されました。)")))
                with mock.patch.object(setup, "_wait", lambda *_: (_ for _ in ()).throw(gpu_setup.Cancelled())):
                    self.assertEqual(setup.run(), "cancelled")
                self.assertFalse((env / "ready").exists())
                self.assertFalse(setup.kept)
                shutil.rmtree(env)

    def test_a_python_that_started_after_the_wait_is_ready_again_after_a_cancel(self):
        env, seen = self.ready_env("cpu-1.4"), []

        def rule(command):
            if "nvidia-smi" in command:
                return 1, ""
            if "pip --version" in command:
                seen.append(command)
                return (-1, "起動できませんでした: python.exe ([WinError 32] 使用中)") if len(seen) == 1 else None
            if "whl/cpu" in command:
                setup.cancel()
        setup = self.make(rule)
        self.assertEqual(setup.run(), "cancelled")
        self.assertTrue((env / "ready").is_file())

    def cancelled_after_the_gpu_check(self, check, start=None):
        """nvidia-smi も GPU 用の確認（check の結果）も通らず、CPU 用を作り始めた所で中止する。start は、Python の起動の結果。"""
        def rule(command):
            if "nvidia-smi" in command:
                return 1, ""
            if "is_available" in command:
                return check
            if command.endswith("import sys"):
                return start
            if "uv.exe" in command:
                setup.cancel()
        setup = self.make(rule)
        self.assertEqual(setup.run(), "cancelled")
        self.assertEqual(setup.mode, "cpu")
        return setup

    def test_a_cancel_after_the_gpu_environment_did_not_run_does_not_call_it_ready(self):
        """Python が起動できないか、部品が欠けていると分かった GPU 用は、中止のあとも準備済みに戻さない。"""
        blocked = (-1, "起動できませんでした: python.exe ([WinError 5] アクセスが拒否されました。)")
        gone = (103, "No Python at 'C:\\Python312\\python.exe'")
        for check, start in ((blocked, blocked), (gone, gone), ((1, "ModuleNotFoundError: No module named 'torch'"), None)):
            with self.subTest(check=check):
                env = self.ready_env()
                setup = self.cancelled_after_the_gpu_check(check, start)
                self.assertFalse((env / "ready").exists())
                self.assertFalse(setup.kept)
                shutil.rmtree(env)

    def test_a_cancel_after_only_the_gpu_did_not_answer_keeps_the_untouched_environment_ready(self):
        """GPU の計算だけが通らなかった GPU 用には、まだ手を付けていない。中止しただけで、使える環境を無くさない。"""
        for check in ((1, "AssertionError"), (1, "RuntimeError: No CUDA GPUs are available")):
            with self.subTest(check=check):
                env = self.ready_env()
                setup = self.cancelled_after_the_gpu_check(check)
                self.assertTrue((env / "ready").is_file())
                self.assertTrue(setup.kept)
                shutil.rmtree(env)

    def test_a_cancel_while_the_start_of_python_is_checked_keeps_the_untouched_environment_ready(self):
        """起動の確認の答えを待つ間の中止では、起動できないとは分かっていない。始める前と同じにする。"""
        env = self.ready_env()

        def rule(command):
            if "nvidia-smi" in command:
                return 1, ""
            if "is_available" in command:
                return 1, "AssertionError"
            if command.endswith("import sys"):
                setup.cancel()
                return -1, ""
        setup = self.make(rule)
        self.assertEqual(setup.run(), "cancelled")
        self.assertTrue((env / "ready").is_file())
        self.assertTrue(setup.kept)

    def test_a_cancel_while_the_shared_python_is_replaced_does_not_call_the_gpu_environment_ready(self):
        """専用の Python は GPU 用も使う。入れ直しの途中の中止では、GPU 用も動くとは言えない。"""
        env = self.ready_env()

        def rule(command):
            if "nvidia-smi" in command:
                return 1, ""
            if "is_available" in command:
                return 1, "AssertionError"
            if "--reinstall" in command:
                setup.cancel()
                return -1, ""
            if "pip --version" in command:
                return 106, "No Python"
        (self.root / "python").mkdir()
        setup = self.make(rule)
        self.assertEqual(setup.run(), "cancelled")
        self.assertEqual(setup.runner.count("--reinstall"), 1)
        self.assertFalse((env / "ready").exists())

    def test_a_cpu_environment_that_no_longer_starts_is_made_again(self):
        """GPU を使えずに準備済みの CPU 用へ移るとき、動かない物を「使えます」と伝えない（元の Python が消えた、など）。"""
        env = self.ready_env("cpu-1.4")
        for name in ("python.exe", "python"):
            (self.root / name).write_bytes(b"")
        for home, builds in ((self.root / "消えた Python", 1), (self.root, 0)):
            with self.subTest(home=home.name):
                (env / "pyvenv.cfg").write_text(f"home = {home}\n", encoding="utf-8")
                setup = self.make(lambda command: "is_available" in command and (1, "AssertionError"))
                self.assertEqual((setup.run(), setup.mode, setup.runner.count("whl/cpu")), ("ok", "cpu", builds))
                self.assertTrue((env / "ready").is_file())

    def started_cpu_env(self):
        """元の Python は残っている、準備済みの CPU 用の環境。"""
        env = self.ready_env("cpu-1.4")
        for name in ("python.exe", "python"):
            (self.root / name).write_bytes(b"")
        (env / "pyvenv.cfg").write_text(f"home = {self.root}\n", encoding="utf-8")
        return env

    def test_a_broken_cpu_environment_is_made_again_instead_of_called_ready(self):
        """印と python.exe だけが残った CPU 用の環境を「準備済み」と伝えると、作成を始めてから止まる。GPU を使えない、どの道でも確かめる。"""
        paths = {"確認が通らない": ("is_available", 1, "AssertionError", ""), "ドライバーが答えない": ("nvidia-smi", gpu_setup.TIMED_OUT, "", ""),
                 "使えない GPU": (None, 0, "", "gpu_model")}
        for name, (needle, code, says, blocked) in paths.items():
            with self.subTest(name=name):
                env = self.started_cpu_env()
                filled, marked = [], []

                def rule(command):
                    if needle and needle in command:
                        return code, says
                    if "whl/cpu" in command:
                        filled.append(command)
                        marked.append((env / "ready").exists())
                    if command.endswith(gpu_setup.CPU_CHECK) and not filled:
                        return 1, "ModuleNotFoundError: No module named 'torch'"
                setup = self.make(rule)
                with mock.patch.object(video_preflight, "gpu_blocked", return_value=blocked):
                    self.assertEqual((setup.run(), setup.mode), ("ok", "cpu"))
                self.assertEqual(marked, [False])  # 作り直す間は、準備済みの印が無い
                self.assertEqual(setup.runner.calls[-1][-1], gpu_setup.CPU_CHECK)
                self.assertTrue((env / "ready").is_file())
                self.assertFalse([text for text in setup.log if "そのまま使います" in text])
                shutil.rmtree(env)

    def test_a_broken_cpu_environment_that_cannot_be_made_again_says_why(self):
        env = self.started_cpu_env()
        setup = self.make(lambda command: ("is_available" in command and (1, "AssertionError"))
                          or (command.endswith(gpu_setup.CPU_CHECK) and (1, "ModuleNotFoundError: No module named 'torch'"))
                          or ("whl/cpu" in command and (1, "Read timed out.")))
        self.assertEqual((setup.run(), setup.mode, setup.fallback), ("torch:network", "cpu", True))
        self.assertFalse((env / "ready").exists())
        self.assertFalse(setup.kept)
        shown = gpu_setup.failure_text("torch:network", setup.mode, setup.fallback)
        self.assertIn(gpu_setup.CAUSES["network"][0], shown)
        self.assertIn("次にすること: ", shown)

    def test_a_pc_short_of_memory_does_not_lose_its_cpu_environment(self):
        """確認が止まった理由が PC の側なら、部品を入れ直しても直らない。大きな取得を始めず、環境を残して、理由を伝える。"""
        env = self.started_cpu_env()
        for code, says, cause in ((1, "OSError: [WinError 1455] paging file is too small", "memory"), (gpu_setup.TIMED_OUT, "", "stuck")):
            with self.subTest(cause=cause):
                setup = self.make(lambda command: ("is_available" in command and (1, "AssertionError"))
                                  or (command.endswith(gpu_setup.CPU_CHECK) and (code, says)))
                self.assertEqual((setup.run(), setup.mode), (f"check:{cause}", "cpu"))
                self.assertEqual(setup.runner.count("whl/cpu"), 0)
                self.assertEqual(len([c for c in setup.runner.calls if c[-1] == gpu_setup.CPU_CHECK]), 1)
                self.assertTrue((env / "ready").is_file())

    def test_a_cancel_while_the_cpu_environment_is_checked_keeps_it_ready(self):
        env = self.started_cpu_env()
        setup = self.make(lambda command: "is_available" in command and (1, "AssertionError"),
                          on_call=lambda command: command[-1] == gpu_setup.CPU_CHECK and setup.cancel())
        self.assertEqual(setup.run(), "cancelled")
        self.assertTrue((env / "ready").is_file())

    # 答えの返らないコマンド
    def test_a_driver_that_never_answers_does_not_stop_the_setup(self):
        setup = self.make(lambda command: "nvidia-smi" in command and (gpu_setup.TIMED_OUT, ""))
        self.assertEqual((setup.run(), setup.mode, setup.fallback), ("ok", "cpu", "stuck"))
        self.assertIn("再起動", gpu_setup.done_text(setup.mode, setup.fallback))
        self.assertEqual(setup.runner.count("nvidia-smi"), 1)

    def test_a_driver_that_never_answers_keeps_the_ready_gpu_environment(self):
        env = self.ready_env()
        setup = self.make(lambda command: "nvidia-smi" in command and (gpu_setup.TIMED_OUT, ""))
        self.assertEqual(setup.run(), "gpu:stuck")
        self.assertTrue((env / "ready").is_file())
        self.assertIn("再起動", gpu_setup.failure_text("gpu:stuck"))

    def test_a_last_check_that_never_answers_keeps_the_ready_gpu_environment(self):
        """GPU の計算が固まっただけなら、再起動で戻る。CPU 用に切り替えず、固まる確認を二度待たせない。"""
        for cpu in (False, True):
            with self.subTest(cpu=cpu):
                env = self.ready_env()
                if cpu:
                    self.ready_env("cpu-1.4")
                setup = self.make(lambda command: "is_available" in command and (gpu_setup.TIMED_OUT, ""))
                self.assertEqual(setup.run(), "check:stuck")
                self.assertEqual((setup.mode, setup.fallback, setup.kept), ("gpu", False, True))
                self.assertTrue((env / "ready").is_file())
                self.assertEqual(setup.runner.count("whl/cpu"), 0)
                self.assertEqual(setup.runner.count("is_available"), 1)
                shown = gpu_setup.failure_text("check:stuck", setup.mode, setup.fallback)
                self.assertIn("答えが返りませんでした", shown)
                self.assertIn("再起動", shown)
                self.assertNotIn("ドライバーを最新", shown)
                shutil.rmtree(env)

    def test_a_first_setup_whose_last_check_never_answers_still_makes_the_cpu_environment(self):
        setup = self.make(lambda command: "is_available" in command and (gpu_setup.TIMED_OUT, ""))
        self.assertEqual((setup.run(), setup.mode, setup.fallback), ("ok", "cpu", "stuck"))

    def test_a_gpu_that_never_answers_after_nvidia_smi_failed_is_not_called_missing(self):
        env = self.ready_env()
        setup = self.make(lambda command: ("nvidia-smi" in command and (1, "")) or (
            "is_available" in command and (gpu_setup.TIMED_OUT, "")))
        self.assertEqual(setup.run(), "gpu:stuck")
        self.assertEqual((setup.mode, setup.kept, setup.runner.count("is_available")), ("gpu", True, 1))
        self.assertTrue((env / "ready").is_file())
        self.assertFalse((self.root / "cpu-1.4").exists())
        self.assertNotIn("CPU 用の環境を作ります", "\n".join(setup.log))

    def test_a_gpu_that_never_answers_does_not_take_the_environment_away_when_another_step_failed(self):
        """ほかの段で止まったあとの確かめで GPU が固まったら、GPU を使わずに、部品が動くかだけを見て決める。"""
        for parts_run in (True, False):
            with self.subTest(parts_run=parts_run):
                env = self.ready_env()
                setup = self.make(lambda command: ("-r " in command and (1, "Read timed out.")) or (
                    "is_available" in command and (gpu_setup.TIMED_OUT, "")) or (
                    "torch.ones(2)" in command and not parts_run and (1, "ImportError: broken")))
                self.assertEqual(setup.run(), "libs:network")
                self.assertEqual((env / "ready").is_file(), parts_run)
                shutil.rmtree(env)

    def test_only_commands_that_answer_soon_have_a_limit(self):
        """取得は、回線が遅いと何時間もかかる。時間で止めるのは、確かめるだけのコマンドにする。"""
        limits = {}
        setup = self.make(lambda command: limits.setdefault(command, setup.runner.limit) and None)
        setup.run()
        for command, limit in limits.items():
            self.assertEqual(limit is None, "pip install" in command or " venv " in command, command)

    def test_the_screen_and_the_copied_record_tell_each_of_these_stops(self):
        busy = "torch.OutOfMemoryError: CUDA out of memory."
        for result, rule, clue in (
                ("running", lambda command: None, "別の画面"),
                ("gpu:stuck", lambda command: "nvidia-smi" in command and (gpu_setup.TIMED_OUT, ""), "ドライバーが答えません"),
                ("check:stuck", lambda command: "is_available" in command and (gpu_setup.TIMED_OUT, ""), "GPU で動くか確かめる"),
                ("check:gpu_memory", lambda command: "is_available" in command and (1, busy), busy)):
            with self.subTest(result=result), \
                    mock.patch.dict(os.environ, {"MOVIEMAKER_LOG_DIR": str(self.root / "logs")}):
                env, other = self.ready_env(), self.make()
                if result == "running":
                    self.assertTrue(other._claim())
                    self.addCleanup(other._release)
                dialog = gpu_setup.GpuSetupDialog(setup=self.make(rule), autostart=False)
                dialog.start()
                dialog.thread.wait(10000)
                APP.processEvents()
                other._release()
                self.assertEqual(dialog.result, result)
                self.assertIn("次にすること: ", dialog.message.text())
                self.assertTrue(dialog.retry_button.isVisibleTo(dialog))
                self.assertTrue(dialog.copy_button.isVisibleTo(dialog))
                dialog.copy_record()
                self.assertIn(clue, QApplication.clipboard().text())
                dialog.close()
                shutil.rmtree(env)

    # 作業用のフォルダー
    def test_a_small_temp_drive_is_not_used_for_the_large_files(self):
        """TEMP を小さい RAM ディスクなどに移している PC では、PC の空きが足りていても、取得の途中で止まる。"""
        ram, big = self.root.parent / "ram", self.root.parent / "big"
        for place, own in ((ram, True), (big, False)):
            with self.subTest(place=place.name):
                place.mkdir()
                free = {ram: 2 * 10 ** 9, big: 500 * 10 ** 9}
                seen = []

                def on_call(command):
                    folder = setup.runner.settings.get("TEMP")
                    seen.append((folder, bool(folder) and Path(folder).is_dir()))
                setup = self.make(on_call=on_call)
                with mock.patch.object(gpu_setup.tempfile, "gettempdir", return_value=str(place)), \
                        mock.patch.object(gpu_setup.shutil, "disk_usage",
                                          lambda path: SimpleNamespace(free=free.get(Path(path), 60 * 10 ** 9))):
                    self.assertEqual(setup.run(), "ok")
                self.assertEqual({there for _, there in seen}, {True})
                self.assertEqual({str(Path(folder).parent) for folder, _ in seen}, {str(self.root if own else place)})
                self.assertFalse((self.root / "tmp").exists())
                self.assertEqual(list(place.iterdir()), [])  # PC の TEMP にも、残り物を置いていかない

    def test_what_a_stopped_download_left_is_removed_before_the_next_try(self):
        """止めた pip は取りかけを残す。残すと、やり直しのたびに数 GB ずつ減る。"""
        left = []

        def on_call(command):
            folder = Path(setup.runner.settings["TEMP"])
            left.append(list(folder.iterdir()))
            (folder / "pip-unpack-x").mkdir(exist_ok=True)
        tries = []

        def cut(command):
            if "whl/cu128" in command:
                tries.append(command)
                return len(tries) < 3 and (1, "ConnectionError: x")
            return None
        # 同時に動くほかの試験の作業用のディレクトリを、数えない
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(tempfile, "tempdir", str(work)))
        setup = self.make(cut, on_call=on_call)
        before = set(work.glob("moviemaker-setup-*"))
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(len(tries), 3)
        first = next(i for i, call in enumerate(setup.runner.calls) if "https://download.pytorch.org/whl/cu128" in call)
        # 残るのは、作り直すたびに置く、このアプリの物だという目印だけ
        self.assertEqual([[path.name for path in each] for each in left[first + 1:first + 3]], [[OWNER], [OWNER]])
        self.assertEqual(set(work.glob("moviemaker-setup-*")), before)


class LineAndGuardTest(unittest.TestCase):
    """会社や学校の回線、残っている設定、セキュリティーソフト、途中で切れた電源の続きで止まるとき。"""

    setUp, make, ready_env = KeepWhatWorksTest.setUp, KeepWhatWorksTest.make, KeepWhatWorksTest.ready_env

    def on_pc(self, **settings):
        """回線と証明書の環境変数を、この試験の値だけにする。"""
        names = [name for name in os.environ if name.upper() in (*gpu_setup._PROXIES, *gpu_setup._CERTIFICATES)]
        patched = mock.patch.dict(os.environ, settings)
        patched.start()
        self.addCleanup(patched.stop)
        for name in names:
            if name not in settings:
                del os.environ[name]
        found = {"https": settings["HTTPS_PROXY"]} if "HTTPS_PROXY" in settings else {}
        proxies = mock.patch.object(gpu_setup.urllib.request, "getproxies", return_value=found)
        proxies.start()
        self.addCleanup(proxies.stop)

    @staticmethod
    def with_answer(answer, works):
        """Windows の答えが answer で、works(runner.settings) のときだけ取得が通る回線。"""
        holder = {}

        def rule(command):
            if "powershell" in command:
                return 0, answer
            if any(needle in command for needle in ("uv.exe venv", "whl/", " -r ", "curl.exe")):
                return None if works(holder["setup"].runner.settings) else (1, "tcp connect error (os error 10060)")
            return None
        return holder, rule

    # 中継サーバー
    def test_the_proxy_that_only_windows_knows_is_used(self):
        """自動構成スクリプトの中継サーバーは、Python も uv も pip も読まない。ブラウザーではつながるのに、準備だけが止まる。"""
        for script in ("", "http://intra/proxy.pac"):
            with self.subTest(script=script), mock.patch.object(gpu_setup, "proxy_script", return_value=script):
                self.on_pc()
                holder, rule = self.with_answer("ROUTE http://proxy.example:8080/",
                                                lambda settings: settings.get("HTTPS_PROXY") == "http://proxy.example:8080")

                def cut(*args):
                    raise OSError("<urlopen error [WinError 10060] timed out>")

                def on_call(command):
                    if command[0] == "curl.exe":
                        fake_fetch("", Path(command[command.index("-o") + 1]), lambda pct: None, None)
                setup = holder["setup"] = self.make(rule, fetch=cut, on_call=on_call)
                self.assertEqual(setup.run(), "ok")
                self.assertEqual(setup.runner.count("powershell"), 1)
                shutil.rmtree(self.root / "uv")

    def test_a_proxy_of_the_script_that_does_not_work_is_not_kept(self):
        """自動構成スクリプトの答えが使えない PC でも、直接つなげば取得できるなら、最後まで進む。"""
        self.on_pc()
        with mock.patch.object(gpu_setup, "proxy_script", return_value="http://127.0.0.1/old.pac"):
            holder, rule = self.with_answer("ROUTE http://127.0.0.1:1080/", lambda settings: not settings.get("HTTPS_PROXY"))
            setup = holder["setup"] = self.make(rule)
            self.assertEqual(setup.run(), "ok")
            self.assertEqual(setup.runner.count("powershell"), 0)  # 直接つながるなら、聞かない
            cuts = []

            def cut_once(command):
                """直接つなぐ回線が 1 度だけ切れ、替えた中継サーバーは通れない。"""
                if "powershell" in command:
                    return 0, "ROUTE http://127.0.0.1:1080/"
                if "whl/cu128" in command:
                    cuts.append(setup.runner.settings.get("HTTPS_PROXY"))
                    return len(cuts) < 5 and (1, "tcp connect error (os error 10061)")
                return None
            shutil.rmtree(self.root / "uv")
            setup, shown = self.make(cut_once), []
            self.assertEqual(setup.run(on_line=shown.append), "ok")
            self.assertIsNone(cuts[0])
            self.assertEqual(cuts[1:4], ["http://127.0.0.1:1080"] * 3)
            self.assertIsNone(cuts[-1])
            self.assertNotIn("127.0.0.1:1080", "\n".join(map(str, shown)))  # 社内のサーバー名を記録に残さない

    def test_uv_waits_for_the_line_when_the_other_way_fails_too(self):
        """替えた中継サーバーでも取れなければ、元のつなぎ方に戻し、いつもどおり待って取り直す。"""
        self.on_pc()
        tries = []

        def fetch(url, dest, on_progress, is_cancelled):
            tries.append(url)
            if len(tries) < 3:
                raise OSError("<urlopen error [WinError 10060] timed out>")
            fake_fetch(url, dest, on_progress, is_cancelled)
        with mock.patch.object(gpu_setup, "proxy_script", return_value="http://intra/proxy.pac"):
            setup = self.make(lambda command: (0, "ROUTE http://proxy.example:8080/") if "powershell" in command else
                              (7, "curl: (7) x") if "curl.exe" in command else None, fetch=fetch)
            self.assertEqual(setup.run(), "ok")
        self.assertEqual(len(tries), 3)
        self.assertFalse(setup.runner.settings.get("HTTPS_PROXY"))

    def test_a_proxy_that_answers_with_a_refusal_page_is_not_kept(self):
        """中継サーバーが部品の代わりに断りのページを返しても、元のつなぎ方に戻す。そのサーバーの名前は記録に残さない。"""
        self.on_pc()
        tries = []

        def rule(command):
            if "powershell" in command:
                return 0, "ROUTE http://px01.corp.example:8080/"
            if "whl/cu128" in command:
                tries.append(command)
                if len(tries) == 1:
                    return 1, "tcp connect error (os error 10060)"
                if setup.runner.settings.get("HTTPS_PROXY"):
                    return 1, "host='PX01.corp.example', port=8080\nERROR: No matching distribution found for torch"
            return None
        shown = []
        with mock.patch.object(gpu_setup, "proxy_script", return_value="http://intra/proxy.pac"):
            setup = self.make(rule)
            self.assertEqual(setup.run(on_line=shown.append), "ok")
        text = "\n".join(map(str, shown)).lower()
        self.assertIn("（中継サーバー）", text)
        self.assertNotIn("px01", text)

    def test_the_address_itself_is_not_a_proxy(self):
        """中継サーバーが無いとき、Windows は、聞いた宛先をそのまま答えることがある。"""
        self.on_pc()
        holder, rule = self.with_answer("ROUTE https://files.pythonhosted.org/", lambda settings: False)
        setup = holder["setup"] = self.make(rule)
        self.assertEqual(setup.run(), "venv:network")
        self.assertNotIn("HTTPS_PROXY", setup.runner.settings)

    def test_a_dead_proxy_left_in_the_settings_is_not_used(self):
        """消したソフトの中継サーバーが環境変数に残っていても、Windows が直接つなぐ PC なら、直接つなぐ。"""
        self.on_pc(HTTPS_PROXY="http://127.0.0.1:9", PIP_PROXY="http://127.0.0.1:9")
        holder, rule = self.with_answer("ROUTE direct", lambda settings: "HTTPS_PROXY" in settings and
                                        settings["HTTPS_PROXY"] is None and settings["PIP_PROXY"] is None)
        setup = holder["setup"] = self.make(rule)
        self.assertEqual(setup.run(), "ok")

    def test_a_line_that_is_only_cut_keeps_the_way_it_connects(self):
        """待てば戻る切断では、つなぎ方を替えない。どちらでもつながらないときは、元の原因を伝える。"""
        self.on_pc(HTTPS_PROXY="http://proxy.example:8080")
        for answer in ("ROUTE http://proxy.example:8080/", "", "ConstrainedLanguage の PC のエラー", "ROUTE direct"):
            with self.subTest(answer=answer):
                holder, rule = self.with_answer(answer, lambda settings: False)
                setup = holder["setup"] = self.make(rule)
                self.assertEqual(setup.run(), "venv:network")
                self.assertEqual(setup.runner.count("powershell"), 1)
                self.assertNotIn("HTTPS_PROXY", setup.runner.settings)  # 替えても通れなければ、元に戻す
        tries = []

        def once(command):
            if "whl/cu128" in command:
                tries.append(command)
                return len(tries) < 2 and (1, RETRYING)
        setup = self.make(once)
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(setup.runner.count("powershell"), 0)

    def test_a_proxy_that_asks_for_a_login_is_named(self):
        self.on_pc(HTTPS_PROXY="http://proxy.example:8080")
        setup = self.make(lambda command: "whl/cu128" in command and (1, "WARNING: Retrying (Retry(total=0)) after connection broken by "
                          "'OSError('Tunnel connection failed: 407 Proxy Authentication Required')'\n" + REFUSED))
        result = setup.run()
        self.assertEqual(result, "torch:proxy")
        self.assertIn("プロキシ", gpu_setup.failure_text(result))

    # 証明書
    def test_a_certificate_file_left_on_the_pc_is_not_used_when_it_does_not_match(self):
        """uv と pip は、SSL_CERT_FILE などがあると、Windows の証明書を見ない。会社の証明書の入っていない一覧だと、必ず止まる。"""
        old = self.root / "old.pem"
        old.write_text("", encoding="ascii")
        self.on_pc(SSL_CERT_FILE=str(old), REQUESTS_CA_BUNDLE=str(old))
        holder = {}

        def rule(command):
            settings = holder["setup"].runner.settings
            if "uv.exe venv" in command and settings.get("SSL_CERT_FILE", "そのまま") is not None:
                return 2, "  cause: invalid peer certificate: UnknownIssuer"
            return "whl/" in command and "REQUESTS_CA_BUNDLE" not in settings and (1, "CERTIFICATE_VERIFY_FAILED")
        setup = holder["setup"] = self.make(rule)
        self.assertEqual(setup.run(), "ok")

    def test_a_certificate_that_windows_refuses_too_still_stops(self):
        for left in ({}, {"SSL_CERT_FILE": str(self.req)}):
            with self.subTest(left=bool(left)):
                self.on_pc(**left)
                setup = self.make(lambda command: "uv.exe venv" in command and (2, "invalid peer certificate: UnknownIssuer"))
                self.assertEqual(setup.run(), "venv:tls")
                self.assertEqual(setup.runner.count("uv.exe venv"), 1 + bool(left))

    def test_a_revocation_list_that_cannot_be_reached_does_not_stop_curl(self):
        self.on_pc()

        def fetch(*args):
            raise OSError("<urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed>")

        def on_call(command):
            if "--ssl-revoke-best-effort" in command:
                fake_fetch("", Path(command[command.index("-o") + 1]), lambda pct: None, None)
        setup = self.make(lambda command: "curl.exe" in command and "best-effort" not in command and (
            35, "curl: (35) schannel: next InitializeSecurityContext failed: CRYPT_E_NO_REVOCATION_CHECK (0x80092012)"), fetch, on_call)
        self.assertEqual(setup.run(), "ok")
        setup = self.make(lambda command: "curl.exe" in command and (60, "curl: (60) SEC_E_UNTRUSTED_ROOT (0x80090325)"), fetch)
        shutil.rmtree(self.root / "uv")
        self.assertEqual(setup.run(), "python:tls")  # 信じられない証明書は、通さない
        self.assertEqual(setup.runner.count("curl.exe"), 1)

    def test_settings_that_stop_every_connection_are_dropped(self):
        gone = str(self.root / "gone")
        kept = gpu_setup.isolated_env({"SSLKEYLOGFILE": gone, "SSL_CERT_DIR": gone})
        self.assertFalse({"SSLKEYLOGFILE", "SSL_CERT_DIR"} & set(kept))
        both = os.pathsep.join((gone, str(self.root)))
        self.assertEqual(gpu_setup.isolated_env({"SSL_CERT_DIR": both})["SSL_CERT_DIR"], both)

    # セキュリティーソフト
    def test_a_program_taken_away_right_after_it_was_placed_is_named(self):
        def taken(needle, path):
            def rule(command):
                if needle in command:
                    path.unlink(missing_ok=True)
                    return -1, f"起動できませんでした: {path} ([WinError 2] 指定されたファイルが見つかりません。)"
            return rule
        cpu = self.root / "cpu-1.4" / "Scripts" / "python.exe"
        for needle, path, expected in (("uv.exe venv", self.root / "uv" / "uv.exe", "venv:removed"),
                                       ("whl/cpu", cpu, "torch:removed")):
            with self.subTest(path=path.name):
                rule = taken(needle, path)
                setup = self.make(lambda command: ("nvidia-smi" in command and (1, "")) or rule(command))
                result = setup.run()
                self.assertEqual(result, expected)
                self.assertIn("保護の履歴", gpu_setup.failure_text(result, "cpu").split("次にすること: ")[1])

    def test_uv_taken_away_while_it_is_placed_is_named(self):
        with mock.patch.object(Path, "is_file", lambda path: path.name != "uv.exe" and os.path.isfile(path)):
            self.assertEqual(self.make().run(), "python:removed")

    def test_a_part_taken_away_after_it_was_installed_is_named(self):
        """新しく作った環境で、入れたばかりの DLL が無い。Visual C++ の部品やドライバーのせいにしない。"""
        def rule(command):
            if " -r " in command:
                shutil.rmtree(self.root / "cpu-1.4", ignore_errors=True)
                self.ready_env("cpu-1.4", ("torch/lib/c10.dll,sha256=x,5",))
                (self.root / "cpu-1.4" / "ready").unlink()
            return ("nvidia-smi" in command and (1, "")) or (
                "StableDiffusionPipeline" in command and (1, 'OSError: [WinError 126] … Error loading "c10.dll"'))
        self.assertEqual(self.make(rule).run(), "check:removed")

    def test_a_part_that_only_does_not_load_is_not_called_taken(self):
        def rule(command):
            if " -r " in command:
                shutil.rmtree(self.root / "cpu-1.4", ignore_errors=True)
                self.ready_env("cpu-1.4")
            return ("nvidia-smi" in command and (1, "")) or (
                "StableDiffusionPipeline" in command and (1, 'OSError: [WinError 126] … Error loading "c10.dll"'))
        self.assertEqual(self.make(rule).run(), "check:dll")

    # 電源が切れた続き
    def test_a_part_emptied_by_a_power_cut_is_replaced_even_when_pip_stops_first(self):
        env = self.ready_env()
        torch = env / "Lib" / "site-packages" / "torch" / "version.py"
        torch.write_bytes(bytes(8))  # 大きさは同じまま、中身が空
        setup = self.make(lambda command: "whl/cu128" in command and torch.exists() and (2, "ERROR: Exception: 読めない部品"))
        self.assertEqual(setup.run(), "ok")
        self.assertFalse(torch.exists())

    def test_a_broken_copy_kept_by_uv_does_not_stop_an_environment_that_runs(self):
        env = self.ready_env()
        setup = self.make(lambda command: "uv.exe venv" in command and "--no-cache" not in command and
                          (2, "error: `RECORD` file is invalid"))
        self.assertEqual(setup.run(), "ok")
        self.assertTrue((env / "Lib" / "site-packages" / "torch" / "version.py").is_file())  # 部品は消さない

    def test_the_pc_does_not_sleep_only_while_the_setup_runs(self):
        for rule in (lambda command: None, lambda command: "whl/" in command and (1, "")):
            with mock.patch.object(gpu_setup, "keep_awake") as awake:
                self.make(rule).run()
            self.assertEqual([call.args[0] for call in awake.call_args_list], [True, False])


class RunnerTest(unittest.TestCase):
    """本物のコマンドを、本物の runner で動かす。"""

    def run_code(self, code, limit=None):
        runner, lines = gpu_setup.ProcessRunner(), []
        runner.limit = limit
        begin = time.monotonic()
        return runner([sys.executable, "-c", code], lines.append), lines, time.monotonic() - begin

    def test_a_setting_of_none_is_not_given_to_the_command(self):
        with mock.patch.dict(os.environ, {"SSL_CERT_FILE": sys.executable}):
            runner, lines = gpu_setup.ProcessRunner(), []
            command = [sys.executable, "-c", "import os; print(os.environ.get('SSL_CERT_FILE'))"]
            runner(command, lines.append)
            runner.settings = {"SSL_CERT_FILE": None}
            runner(command, lines.append)
        self.assertEqual(lines, [sys.executable, "None"])

    def test_a_download_that_does_not_move_is_stopped(self):
        """取り直しても進まない回線では、pip があきらめるのを待たない。少しでも進むなら、続ける。"""
        say = "print('WARNING: Attempting to resume incomplete download (%s MB/900.0 MB, attempt %d)' % ({}, n), flush=True)"
        with tempfile.TemporaryDirectory() as folder:
            for amount, code in (("1.0", -1), ("n", 0)):
                setup, shown, begin = gpu_setup.GpuSetup(folder, folder), [], time.monotonic()
                command = [sys.executable, "-c", f"import time\nfor n in range(12): {say.format(amount)}"
                           + ("\ntime.sleep(60)" if code else "")]
                result = setup._try(command, shown.append)
                self.assertLess(time.monotonic() - begin, 40)
                self.assertEqual(result == 0, code == 0)
                self.assertEqual("いったん止めます" in "\n".join(shown), code != 0)
                if code:
                    self.assertEqual(gpu_setup.find_cause(setup._output, result), "network")

    def test_a_command_that_never_ends_is_stopped_at_the_limit(self):
        code, lines, spent = self.run_code("import time; time.sleep(60)", limit=1.5)
        self.assertEqual(code, gpu_setup.TIMED_OUT)
        self.assertEqual(gpu_setup.find_cause(lines, code), "stuck")
        self.assertIn("止めます", "\n".join(lines))  # 止めたことが、記録に残る
        self.assertLess(spent, 40)

    def test_a_long_check_tells_that_it_is_still_running(self):
        """答えを待つ間は、画面の出力に、まだ確かめていることと、長くて何分待つかを出す。原因を読む出力には混ぜない。"""
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(gpu_setup, "NOTICE", 0.3):
            setup, shown = gpu_setup.GpuSetup(folder, folder), []
            command = [sys.executable, "-c", "import time; time.sleep(1.5); print('済んだ')"]
            self.assertEqual(setup._try(command, shown.append, 600), 0)
            told = [text for text in shown if "まだ確かめています" in text]
            self.assertTrue(told)
            self.assertIn("長くて 10 分", told[0])
            self.assertEqual(setup._output, ["済んだ"])
            shown.clear()
            self.assertEqual(setup._try(command, shown.append), 0)  # 取得のコマンドは、自分で進みを出す
            self.assertEqual(shown[1:], ["済んだ"])

    def test_the_time_that_passed_is_written_in_minutes(self):
        for seconds, text in ((30, "30 秒"), (60, "1 分"), (90, "1 分 30 秒"), (gpu_setup.CHECK_LIMIT, "10 分")):
            self.assertEqual(gpu_setup._span(seconds), text)

    def test_a_process_left_behind_does_not_keep_the_setup_waiting(self):
        """終わったコマンドの子が出力の口を持ったまま残っても、終わりを待ち続けない。"""
        code = ("import subprocess, sys; print('済んだ', flush=True); "
                "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])")
        with mock.patch.object(gpu_setup, "GRACE", 0.5):
            result, lines, spent = self.run_code(code)
        self.assertEqual((result, lines), (0, ["済んだ"]))
        self.assertLess(spent, 40)

    def test_all_output_and_the_exit_code_arrive(self):
        code, lines, _ = self.run_code("import sys; [print(n) for n in range(5000)]; sys.exit(3)")
        self.assertEqual((code, len(lines), lines[-1]), (3, 5000, "4999"))


class GpuSetupDialogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.req = self.root / "requirements-ai.txt"
        self.req.write_text("diffusers\n", encoding="utf-8")
        os.environ["MOVIEMAKER_LOG_DIR"] = str(self.root / "logs")

    def tearDown(self):
        os.environ.pop("MOVIEMAKER_LOG_DIR", None)
        self.tmp.cleanup()

    def run_dialog(self, runner):
        setup = gpu_setup.GpuSetup(self.root, self.req, runner=runner, fetch=fake_fetch, windows=True)
        dialog = gpu_setup.GpuSetupDialog(setup=setup, autostart=False)
        dialog.start()
        dialog.thread.wait(10000)
        APP.processEvents()
        return dialog

    def test_failure_shows_japanese_reason_and_logs_output(self):
        dialog = self.run_dialog(FakeRunner(fail=("cu128",)))
        self.assertEqual(dialog.result, "torch")
        self.assertIn("PyTorch を入れられませんでした", dialog.message.text())
        self.assertIn("次にすること", dialog.message.text())
        self.assertEqual(dialog.marks[3].text(), "×")
        self.assertEqual(dialog.marks[2].text(), "✓")
        self.assertTrue(dialog.retry_button.isVisibleTo(dialog))
        self.assertTrue(dialog.close_button.isEnabled())
        self.assertFalse(dialog.cancel_button.isEnabled())
        self.assertIn("output of", dialog.output.toPlainText())
        log = (self.root / "logs" / "moviemaker.log").read_text(encoding="utf-8")
        self.assertIn("AI の準備: torch", log)
        self.assertIn("cu128", log)

    def test_a_person_who_is_away_is_told_when_the_setup_ends(self):
        """単独で開いた「AI の準備」でも、済んだときと止まったときに知らせる。自分で中止した人には知らせない。"""
        for result, active, times in (("ok", None, 1), ("torch", None, 1), ("cancelled", None, 0), ("ok", APP, 0)):
            with self.subTest(result=result, active=active):
                dialog = self.dialog(autostart=False)
                ends = []
                dialog.finished_with.connect(ends.append)
                with mock.patch.object(QApplication, "activeWindow", return_value=active), \
                        mock.patch.object(QApplication, "alert") as alert:
                    dialog._finish(result)
                self.assertEqual([call.args[0] for call in alert.call_args_list], [dialog] * times)
                self.assertEqual(ends, [result])
        ends = []
        dialog = self.dialog(autostart=False)
        dialog.finished_with.connect(ends.append)
        with mock.patch("moviemaker.getting_started.call_attention", side_effect=RuntimeError("x")):
            dialog._finish("ok")  # 知らせられなくても、終わったことは呼び出し側に届き、閉じられる
        self.assertEqual(ends, ["ok"])
        self.assertTrue(dialog.close_button.isEnabled())

    def test_failure_offers_one_button_that_copies_the_record_without_names(self):
        """失敗した人が、名前を消す手間なしに、記録を 1 回の操作で渡せる。"""
        home = r"C:\Users\Hanako"
        with mock.patch.dict(os.environ, {"USERPROFILE": home, "USERNAME": "Hanako"}):
            dialog = self.run_dialog(FakeRunner(fail=("cu128",), says=rf"ERROR: {home}\AppData\Local\x が変です"))
            self.assertTrue(dialog.copy_button.isVisibleTo(dialog))
            self.assertIn("Hanako", dialog.message.text())  # 画面には、最後のエラーの行をそのまま出す
            QTest.mouseClick(dialog.copy_button, Qt.MouseButton.LeftButton)
        text = QApplication.clipboard().text()
        self.assertNotIn("Hanako", text)
        self.assertIn("が変です", text)
        self.assertIn("MovieMaker", text)
        self.assertIn("cu128", text)
        self.assertIn("コピーしました", dialog.copy_button.text())
        dialog.setup.runner = FakeRunner()
        dialog.start()
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertFalse(dialog.copy_button.isVisibleTo(dialog))

    def test_success_marks_all_steps(self):
        dialog = self.run_dialog(FakeRunner())
        self.assertEqual(dialog.result, "ok")
        self.assertEqual([m.text() for m in dialog.marks], ["✓"] * len(gpu_setup.STEPS))
        self.assertTrue((self.root / "gpu-1.4" / "ready").is_file())

    def test_cpu_setup_shows_cpu_steps_and_what_can_be_used(self):
        dialog = self.run_dialog(FakeRunner(fail=("nvidia-smi",)))
        self.assertEqual(dialog.result, "ok")
        self.assertEqual([m.text() for m in dialog.marks], ["✓"] * len(gpu_setup.STEPS))
        self.assertIn("CPU 版", dialog.names[3].text())
        self.assertIn("CPU 用", dialog.message.text())
        self.assertIn("動画モデル", dialog.message.text())
        self.assertTrue((self.root / "cpu-1.4" / "ready").is_file())

    def test_cpu_setup_failure_names_the_cpu_build(self):
        dialog = self.run_dialog(FakeRunner(fail=("nvidia-smi", "whl/cpu")))
        self.assertEqual(dialog.result, "torch")
        self.assertIn("PyTorch（CPU 版）を入れられませんでした", dialog.message.text())
        self.assertEqual(dialog.marks[3].text(), "×")

    def test_gpu_setup_keeps_gpu_step_names_and_message(self):
        dialog = self.run_dialog(FakeRunner())
        self.assertEqual([n.text() for n in dialog.names],
                         [f"{i + 1}. {name}" for i, (_, name) in enumerate(gpu_setup.STEPS)])
        self.assertIn("GPU 用", dialog.message.text())

    def test_cancel_button_cancels_running_step(self):
        import threading
        started, released = threading.Event(), threading.Event()

        class Blocking(FakeRunner):
            def __call__(self, command, on_line):
                if "cu128" in " ".join(command):  # PyTorch を入れている途中で止まったままにする
                    started.set()
                    released.wait(10)
                    return -1
                return super().__call__(command, on_line)

            def cancel(self):
                super().cancel()
                released.set()
        runner = Blocking()
        dialog = gpu_setup.GpuSetupDialog(setup=gpu_setup.GpuSetup(self.root, self.req, runner=runner,
                                                                   fetch=fake_fetch, windows=True), autostart=False)
        dialog.start()
        self.assertTrue(started.wait(10))
        self.assertFalse(dialog.close_button.isEnabled())
        dialog.cancel_button.click()
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertTrue(runner.cancelled)
        self.assertEqual(dialog.result, "cancelled")
        self.assertIn("中止しました", dialog.message.text())
        self.assertFalse((self.root / "gpu-1.4" / "ready").exists())

    def blocking_dialog(self, **options):
        """PyTorch を入れている途中で止まったままの準備の画面。中止されると先へ進む。"""
        import threading
        started, released = threading.Event(), threading.Event()

        class Blocking(FakeRunner):
            def __call__(self, command, on_line):
                if "cu128" in " ".join(command):
                    started.set()
                    released.wait(10)
                    return -1
                return super().__call__(command, on_line)

            def cancel(self):
                super().cancel()
                released.set()
        runner = Blocking()
        dialog = gpu_setup.GpuSetupDialog(setup=gpu_setup.GpuSetup(self.root, self.req, runner=runner,
                                                                   fetch=fake_fetch, windows=True),
                                          autostart=False, **options)
        # 試験が途中で落ちても、止めたままのスレッドを残して画面を捨てない（片付けは、足した順の逆に動く）
        self.addCleanup(lambda: dialog.thread.wait(10000))
        self.addCleanup(released.set)
        dialog.start()
        self.assertTrue(started.wait(10))
        return dialog, runner

    def test_escape_while_running_cancels_before_closing(self):
        """Esc で閉じても、準備を裏に残さない（残すと、次の準備が同じ環境に対して同時に動く）。"""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        dialog, runner = self.blocking_dialog()
        closed = []
        dialog.finished.connect(lambda _code: closed.append(dialog.running()))
        dialog.show()
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        self.assertEqual(closed, [])  # 動いている間は、閉じたことにしない
        self.assertTrue(dialog.isVisible())
        self.assertTrue(runner.cancelled)
        dialog.start()  # 止まり切る前にもう一度始めようとしても、2 本目は動かない
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertEqual(closed, [False])  # 閉じたと知らせるのは、準備が止まり切ったあと
        self.assertFalse(dialog.isVisible())
        self.assertEqual(dialog.result, "cancelled")
        self.assertEqual(sum(c[0] == "nvidia-smi" for c in runner.calls), 1)

    def test_escape_after_the_setup_ended_closes_at_once(self):
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        dialog = self.run_dialog(FakeRunner())
        closed = []
        dialog.finished.connect(closed.append)
        dialog.show()
        QTest.keyClick(dialog, Qt.Key.Key_Escape)
        self.assertEqual(len(closed), 1)
        self.assertFalse(dialog.isVisible())
        self.assertEqual(dialog.result, "ok")

    def dialog(self, runner=None, **options):
        setup = gpu_setup.GpuSetup(self.root, self.req, runner=runner or FakeRunner(), fetch=fake_fetch, windows=True)
        dialog = gpu_setup.GpuSetupDialog(setup=setup, **options)
        # 試験が途中で落ちても、動いているスレッドを残したまま画面を捨てない
        self.addCleanup(lambda: dialog.thread is not None and dialog.thread.wait(10000))
        return dialog

    def enter_keys(self, dialog):
        """Enter（文字の側とテンキーの側）を、フォーカスのある所・画面・出力の欄に送る。"""
        for target in {dialog.focusWidget() or dialog, dialog, dialog.output}:
            QTest.keyClick(target, Qt.Key.Key_Return)
            QTest.keyClick(target, Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier)

    def test_enter_while_running_does_not_cancel(self):
        """作成の前に聞く窓を Enter で進めた人が、続けて Enter を押しても、始まった準備を止めない。"""
        dialog, runner = self.blocking_dialog()
        dialog.show()
        self.enter_keys(dialog)
        QTest.keyClick(dialog.cancel_button, Qt.Key.Key_Return)  # Tab で「中止」に移っていても、Enter では止めない
        self.assertFalse(runner.cancelled)
        self.assertTrue(dialog.cancel_button.isEnabled())
        self.assertEqual(dialog.message.text(), "")
        self.assertTrue(dialog.isVisible())
        dialog.cancel_button.click()  # 「中止」は、押せば今までどおり効く
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertEqual(dialog.result, "cancelled")

    def test_enter_after_the_setup_ended_closes(self):
        for fail, result in (((), "ok"), (("cu128",), "torch")):
            with self.subTest(result=result):
                runner = FakeRunner(fail=fail)
                dialog = self.dialog(runner, autostart=False)
                closed = []
                dialog.finished.connect(closed.append)
                dialog.show()
                dialog.start()
                dialog.thread.wait(10000)
                APP.processEvents()
                self.assertEqual(dialog.result, result)
                calls = len(runner.calls)
                QTest.keyClick(dialog.focusWidget() or dialog, Qt.Key.Key_Return)
                self.assertEqual(len(closed), 1)
                self.assertFalse(dialog.isVisible())
                self.assertEqual(len(runner.calls), calls)  # 閉じるだけで、やり直しは始めない

    def test_enter_on_the_retry_button_retries(self):
        runner = FakeRunner(fail=("cu128",))
        dialog = self.dialog(runner, autostart=False)
        dialog.show()
        dialog.start()
        dialog.thread.wait(10000)
        APP.processEvents()
        dialog.retry_button.setFocus()
        QTest.keyClick(dialog.retry_button, Qt.Key.Key_Return)
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertTrue(dialog.isVisible())
        self.assertEqual([c[0] for c in runner.calls].count("nvidia-smi"), 2)  # 初めの手順から、もう 1 回
        self.assertEqual(dialog.result, "torch")

    def fire_pending_timers(self):
        """ここまでに予約された 0 ミリ秒のタイマーを、動かし切る（あとから予約した印が鳴るまで回す）。"""
        fired = []
        QTimer.singleShot(0, lambda: fired.append(True))
        while not fired:
            APP.processEvents()

    def test_setup_starts_by_itself_in_an_open_screen(self):
        runner = FakeRunner()
        dialog = self.dialog(runner)
        dialog.open()
        self.enter_keys(dialog)  # 始まる前に届いた Enter でも、閉じない
        self.assertTrue(dialog.isVisible())
        self.fire_pending_timers()
        self.assertIsNotNone(dialog.thread)
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertEqual(dialog.result, "ok")
        self.assertEqual(len(runner.calls), 5)

    def test_setup_does_not_start_in_a_screen_closed_before_the_start(self):
        """開いた直後に Esc・×で閉じた画面では、準備を始めない（見えない画面のまま動かさない）。"""
        for name, close in (("Esc", lambda d: QTest.keyClick(d, Qt.Key.Key_Escape)), ("×", lambda d: d.close())):
            with self.subTest(close=name):
                runner = FakeRunner()
                dialog = self.dialog(runner)
                closed = []
                dialog.finished.connect(closed.append)
                dialog.open()
                close(dialog)
                self.assertEqual(len(closed), 1)
                self.fire_pending_timers()
                self.assertIsNone(dialog.thread)
                self.assertFalse(dialog.running())
                self.assertEqual(runner.calls, [])

    def test_closing_before_the_result_arrives_waits_for_the_result(self):
        """準備のスレッドが終わった瞬間（結果が画面に届く前）に閉じても、成功を「終わらなかった」にしない。"""
        for name, close in (("Esc", lambda d: QTest.keyClick(d, Qt.Key.Key_Escape)), ("×", lambda d: d.close())):
            with self.subTest(close=name):
                dialog = self.dialog(autostart=False)
                seen = []
                dialog.finished.connect(lambda _code, dialog=dialog, seen=seen: seen.append(dialog.result))
                dialog.show()
                dialog.start()
                dialog.thread.wait(10000)  # スレッドは終わったが、イベントを回していないので、結果はまだ届いていない
                self.assertFalse(dialog.running())
                self.assertIsNone(dialog.result)
                close(dialog)
                self.assertEqual(seen, [])  # 結果が届くまでは、閉じたことにしない
                self.assertTrue(dialog.isVisible())
                APP.processEvents()
                self.assertEqual(seen, ["ok"])
                self.assertFalse(dialog.isVisible())

    CLOSINGS = (("Esc", lambda d: QTest.keyClick(d, Qt.Key.Key_Escape)), ("×", lambda d: d.close()))

    def test_unexpected_error_shows_a_reason_and_the_screen_can_be_closed(self):
        """手順の外で止まっても、理由と次にすることを出し、もう一度試すことも、閉じることもできる。"""
        for name, close in self.CLOSINGS:
            with self.subTest(close=name):
                dialog = self.dialog(BrokenRunner(), autostart=False)
                dialog.show()
                dialog.start()
                dialog.thread.wait(10000)
                APP.processEvents()
                self.assertEqual(dialog.result, "error:disk")
                self.assertIn("想定していないエラーで止まりました", dialog.message.text())
                self.assertIn("次にすること", dialog.message.text())
                self.assertEqual(dialog.marks[2].text(), "×")
                self.assertTrue(dialog.retry_button.isVisibleTo(dialog))
                self.assertTrue(dialog.close_button.isEnabled())
                self.assertFalse(dialog.cancel_button.isEnabled())
                log = (self.root / "logs" / "moviemaker.log").read_text(encoding="utf-8")
                self.assertIn("AI の準備: error", log)
                self.assertIn("No space left on device", log)
                close(dialog)
                self.assertFalse(dialog.isVisible())

    def test_setup_object_that_raises_still_ends_with_a_result(self):
        """GpuSetup 以外の準備（差し替えた物）が例外で終わっても、画面には結果が届く。"""
        class Raising:
            log, mode, fallback = [], "gpu", False

            def run(self, *callbacks):
                raise RuntimeError("boom")

            def cancel(self):
                pass

        dialog = gpu_setup.GpuSetupDialog(setup=Raising(), autostart=False)
        self.addCleanup(lambda: dialog.thread is not None and dialog.thread.wait(10000))
        dialog.start()
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertEqual(dialog.result, "error")
        self.assertIn("boom", (self.root / "logs" / "moviemaker.log").read_text(encoding="utf-8"))

    def test_thread_that_ends_without_a_result_does_not_lock_the_screen(self):
        """結果を返さずに終わったスレッドを待ち続けない。失敗として終え、閉じられるようにする。"""
        class Silent(gpu_setup.SetupThread):
            def run(self):
                pass

        for name, close in self.CLOSINGS:
            with self.subTest(close=name), mock.patch.object(gpu_setup, "SetupThread", Silent):
                dialog = self.dialog(autostart=False)
                closed = []
                dialog.finished.connect(closed.append)
                dialog.show()
                dialog.start()
                dialog.thread.wait(10000)
                close(dialog)  # 結果が届く前。成功の結果が届くかもしれないので、ここではまだ閉じない
                self.assertTrue(dialog.isVisible())
                APP.processEvents()
                self.assertEqual(dialog.result, "error")
                self.assertEqual(len(closed), 1)
                self.assertFalse(dialog.isVisible())
        with mock.patch.object(gpu_setup, "SetupThread", Silent):
            dialog = self.dialog(autostart=False)
            dialog.show()
            dialog.start()
            dialog.thread.wait(10000)
            APP.processEvents()
        self.assertEqual(dialog.result, "error")
        self.assertIn("想定していないエラーで止まりました", dialog.message.text())
        self.assertTrue(dialog.close_button.isEnabled())
        self.assertTrue(dialog.retry_button.isVisibleTo(dialog))

    def test_end_of_an_earlier_thread_does_not_end_the_running_setup(self):
        """やり直しの前のスレッドが終わった知らせで、今動いている準備を失敗にしない。"""
        class Idle(gpu_setup.SetupThread):
            def run(self):
                pass

        dialog, _runner = self.blocking_dialog()
        earlier = Idle(dialog.setup, dialog)
        earlier.finished.connect(dialog._thread_ended)
        earlier.start()
        earlier.wait(10000)
        APP.processEvents()
        self.assertIsNone(dialog.result)
        self.assertTrue(dialog.running())
        dialog.cancel()
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertEqual(dialog.result, "cancelled")

    PRESSES = (("中止", lambda d: d.cancel_button.click()),) + CLOSINGS

    def log_text(self):
        return (self.root / "logs" / "moviemaker.log").read_text(encoding="utf-8")

    def assert_ended(self, dialog, retry=True):
        """終わった画面の形: 「閉じる」を押せて、「中止」は押せない。失敗のあとは「もう一度試す」が出る。"""
        self.assertTrue(dialog.close_button.isEnabled())
        self.assertFalse(dialog.cancel_button.isEnabled())
        self.assertEqual(dialog.retry_button.isVisibleTo(dialog), retry)

    def test_cancel_right_after_the_start_is_not_lost(self):
        """スレッドが準備に入る前に押された中止（中止・Esc・×）でも、準備を進めない。"""
        class Late(gpu_setup.GpuSetup):
            def run(self, *callbacks):
                self.entered.set()
                self.gate.wait(10)  # スレッドは始まったが、準備にはまだ入っていない
                return super().run(*callbacks)

        for name, press in self.PRESSES:
            with self.subTest(press=name):
                entered, gate, fetched = threading.Event(), threading.Event(), []
                runner = FakeRunner(fail=("nvidia-smi", "py -3.12"))
                setup = Late(self.root, self.req, runner=runner, windows=True,
                             fetch=lambda *args, fetched=fetched: fetched.append(args))
                setup.entered, setup.gate = entered, gate
                dialog = gpu_setup.GpuSetupDialog(setup=setup, autostart=False)
                self.addCleanup(lambda dialog=dialog: dialog.thread.wait(10000))
                self.addCleanup(gate.set)
                closed = []
                dialog.finished.connect(lambda _code, dialog=dialog, closed=closed: closed.append(dialog.result))
                dialog.show()
                dialog.start()
                self.assertTrue(entered.wait(10))
                press(dialog)
                gate.set()
                dialog.thread.wait(10000)
                APP.processEvents()
                self.assertEqual(dialog.result, "cancelled")
                self.assertIn("中止しました", dialog.message.text())
                self.assertEqual((runner.calls, fetched), ([], []))
                self.assert_ended(dialog)
                self.assertEqual(closed, [] if name == "中止" else ["cancelled"])

    def test_retry_is_not_cancelled_by_a_cancel_that_arrived_after_the_end(self):
        """終わったあとに届いた中止を、次の「もう一度試す」に持ち越さない。"""
        runner = FakeRunner(fail=("cu128",))
        dialog = self.dialog(runner, autostart=False)
        dialog.show()
        dialog.start()
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertEqual(dialog.result, "torch")
        dialog.setup.cancel()
        runner.fail = ()
        dialog.retry_button.click()
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertEqual(dialog.result, "ok")
        self.assertTrue((self.root / "gpu-1.4" / "ready").is_file())

    def test_cancel_that_cannot_stop_the_command_waits_for_the_end_and_closes_with_a_result(self):
        """止める処理が失敗しても、中止・Esc・× を例外で途切れさせない。コマンドが終わったら、結果を知らせて閉じる。"""
        for name, press in self.PRESSES:
            with self.subTest(press=name):
                (self.root / "logs" / "moviemaker.log").unlink(missing_ok=True)
                runner = StuckRunner()
                dialog = self.dialog(runner, autostart=False)
                self.addCleanup(runner.release.set)
                closed = []
                dialog.finished.connect(lambda _code, dialog=dialog, closed=closed: closed.append(dialog.result))
                dialog.show()
                dialog.start()
                self.assertTrue(runner.started.wait(10))
                press(dialog)
                self.assertTrue(dialog.isVisible())  # 止まり切るまでは、閉じたことにしない
                self.assertEqual(closed, [])
                self.assertEqual(dialog.message.text(), "中止しています…")
                runner.release.set()  # 止められなかったコマンドが、自分で終わる
                dialog.thread.wait(10000)
                APP.processEvents()
                self.assertEqual(dialog.result, "cancelled")
                self.assertEqual(closed, [] if name == "中止" else ["cancelled"])
                self.assertEqual(dialog.isVisible(), name == "中止")
                self.assertIn("止められませんでした", self.log_text())
                self.assertIn("Access is denied", self.log_text())

    def test_setup_that_ends_with_a_system_exit_ends_as_a_failure_and_stays_in_the_log(self):
        """SystemExit などで終わった準備も、アプリごと終わらせずに失敗として終え、原因を記録に残す。"""
        for error in (KeyboardInterrupt(), BaseException("生の例外"), SystemExit(3)):
            with self.subTest(error=type(error).__name__):
                (self.root / "logs" / "moviemaker.log").unlink(missing_ok=True)
                dialog = self.dialog(BrokenRunner(error=error), autostart=False)
                dialog.show()
                dialog.start()
                dialog.thread.wait(10000)
                APP.processEvents()
                self.assertEqual(dialog.result, "error")
                self.assertIn("想定していないエラーで止まりました", dialog.message.text())
                self.assert_ended(dialog)
                self.assertIn("AI の準備: error", self.log_text())
                self.assertIn("Traceback", self.log_text())
                self.assertIn(type(error).__name__, self.log_text())

    def test_thread_that_ends_without_a_result_leaves_a_line_in_the_log(self):
        class Silent(gpu_setup.SetupThread):
            def run(self):
                pass

        with mock.patch.object(gpu_setup, "SetupThread", Silent):
            dialog = self.dialog(autostart=False)
            dialog.show()
            dialog.start()
            dialog.thread.wait(10000)
            APP.processEvents()
        self.assertEqual(dialog.result, "error")
        self.assertIn("AI の準備: error", self.log_text())
        self.assertIn("結果を返さずに終わりました", self.log_text())

    def ended_dialog(self, setup):
        dialog = gpu_setup.GpuSetupDialog(setup=setup, autostart=False)
        self.addCleanup(lambda: dialog.thread is not None and dialog.thread.wait(10000))
        results = []
        dialog.finished_with.connect(results.append)
        dialog.show()
        dialog.start()
        dialog.thread.wait(10000)
        APP.processEvents()
        return dialog, results

    def test_setup_object_without_a_log_still_ends_with_the_buttons_switched(self):
        """記録の入れ物（log）を持たない準備が例外で終わっても、終わった画面の形にし、原因を記録に残す。"""
        class NoLog:
            mode, fallback = "gpu", False

            def run(self, *callbacks):
                raise RuntimeError("boom")

            def cancel(self):
                pass

        dialog, results = self.ended_dialog(NoLog())
        self.assertEqual((dialog.result, results), ("error", ["error"]))
        self.assertIn("想定していないエラーで止まりました", dialog.message.text())
        self.assert_ended(dialog)
        self.assertIn("boom", self.log_text())
        self.assertIn("AI の準備: error", self.log_text())  # 入れ物が無くても、終わり方の行は残す
        self.assertNotIn("記録を書けませんでした", self.log_text())

    def test_unknown_result_still_ends_with_the_buttons_switched(self):
        """決まった結果のどれでもない物が返っても、理由の文を出し、終わった画面の形にする。"""
        class Odd:
            mode, fallback = "gpu", False

            def __init__(self):
                self.log = ["途中の出力"]

            def run(self, *callbacks):
                return "weird"

            def cancel(self):
                pass

        dialog, results = self.ended_dialog(Odd())
        self.assertEqual((dialog.result, results), ("weird", ["weird"]))
        self.assertIn("想定していないエラーで止まりました", dialog.message.text())
        self.assertIn("詳しい記録", dialog.message.text())
        self.assert_ended(dialog)
        self.assertIn("AI の準備: weird", self.log_text())
        self.assertIn("途中の出力", self.log_text())

    def test_buttons_switch_even_when_no_message_can_be_built(self):
        """理由の文をどうしても組み立てられないときも、「閉じる」を押せるようにし、終わったことを知らせる。"""
        seen = []
        with mock.patch.object(gpu_setup, "failure_text", side_effect=RuntimeError("文を作れない")), \
                mock.patch.object(sys, "excepthook", lambda *error: seen.append(error[0])):
            dialog, results = self.ended_dialog(
                gpu_setup.GpuSetup(self.root, self.req, runner=FakeRunner(fail=("cu128",)), fetch=fake_fetch, windows=True))
        self.assertEqual((dialog.result, results), ("torch", ["torch"]))
        self.assertTrue(dialog.close_button.isEnabled())
        self.assertFalse(dialog.cancel_button.isEnabled())
        self.assertEqual(seen, [RuntimeError])  # 握りつぶさずに、アプリの例外の受け口へ渡す

    def test_output_line_that_is_not_a_string_does_not_keep_the_buttons_from_switching(self):
        """文字列でない行が出力に混ざっても、成功した準備は、成功の文で終わる。"""
        class Talkative(FakeRunner):
            def __call__(self, command, on_line):
                on_line(12345)
                return super().__call__(command, on_line)

        dialog = self.run_dialog(Talkative())
        self.assertEqual(dialog.result, "ok")
        self.assertEqual(dialog.message.text(), gpu_setup.DONE["gpu"])
        self.assert_ended(dialog, retry=False)
        self.assertIn("AI の準備: ok", self.log_text())
        self.assertIn("12345", self.log_text())

    def test_setup_whose_output_cannot_be_recorded_still_ends_with_its_own_message(self):
        """記録のファイルに書けなくても、成功した準備を、失敗の文で終わらせない。"""
        with mock.patch("moviemaker.debuglog.write", side_effect=[ValueError("書けない字"), None]) as write:
            dialog = self.run_dialog(FakeRunner())
        self.assertEqual(dialog.result, "ok")
        self.assertEqual(dialog.message.text(), gpu_setup.DONE["gpu"])
        self.assert_ended(dialog, retry=False)
        self.assertEqual([call.args[0] for call in write.call_args_list],
                         ["AI の準備: ok", "AI の準備: 記録を書けませんでした"])
        self.assertIn("書けない字", write.call_args_list[1].args[1])

    def test_fallback_with_a_ready_cpu_environment_ends_like_a_fresh_fallback(self):
        env = self.root / "cpu-1.4"
        (env / "Scripts").mkdir(parents=True)
        (env / "Scripts" / "python.exe").write_bytes(b"")
        (env / "ready").write_text("OK\n", encoding="ascii")
        runner = FakeRunner(fail=("is_available",))
        dialog = self.run_dialog(runner)
        self.assertEqual(dialog.result, "ok")
        self.assertEqual(len(runner.calls), 6)  # GPU 用の 5 本と、CPU 用の確認 1 本
        self.assertEqual([m.text() for m in dialog.marks], ["✓"] * len(gpu_setup.STEPS))
        self.assertEqual([b.value() for b in dialog.bars], [100] * len(gpu_setup.STEPS))
        self.assertIn("CPU 版", dialog.names[3].text())
        self.assertEqual(dialog.message.text(), gpu_setup.done_text("cpu", True))
        self.assertTrue((env / "ready").is_file())

    def test_done_note_is_added_only_to_the_success_message(self):
        note = "「閉じる」を押すと、続きから作成します。"

        def run(runner, **options):
            setup = gpu_setup.GpuSetup(self.root, self.req, runner=runner, fetch=fake_fetch, windows=True)
            dialog = gpu_setup.GpuSetupDialog(setup=setup, autostart=False, **options)
            dialog.start()
            dialog.thread.wait(10000)
            APP.processEvents()
            return dialog.message.text()
        self.assertTrue(run(FakeRunner(), done_note=note).endswith(note))
        self.assertIn(gpu_setup.DONE["gpu"], run(FakeRunner(), done_note=note))
        self.assertNotIn(note, run(FakeRunner(fail=("cu128",)), done_note=note))
        self.assertEqual(run(FakeRunner()), gpu_setup.DONE["gpu"])

    def test_gpu_that_pytorch_cannot_use_ends_with_the_cpu_message(self):
        dialog = self.run_dialog(FakeRunner(fail=("is_available",)))
        self.assertEqual(dialog.result, "ok")
        self.assertEqual([m.text() for m in dialog.marks], ["✓"] * len(gpu_setup.STEPS))
        self.assertIn("CPU 版", dialog.names[3].text())
        self.assertEqual(dialog.message.text(), gpu_setup.done_text("cpu", True))
        self.assertTrue((self.root / "cpu-1.4" / "ready").is_file())

    def test_failure_after_fallback_says_why_the_cpu_build_was_made(self):
        dialog = self.run_dialog(FakeRunner(fail=("is_available", "whl/cpu")))
        self.assertEqual(dialog.result, "torch")
        self.assertIn("PyTorch から使えなかった", dialog.message.text())
        self.assertIn("PyTorch（CPU 版）を入れられませんでした", dialog.message.text())
        self.assertEqual([m.text() for m in dialog.marks], ["✓", "✓", "✓", "×", "○", "○"])

    def test_marks_are_cleared_when_the_steps_go_back_for_the_cpu_build(self):
        dialog = gpu_setup.GpuSetupDialog(autostart=False)
        for index in range(len(gpu_setup.STEPS)):
            dialog._on_step(index)
        dialog._on_mode("cpu")
        dialog._on_step(2)
        self.assertEqual([m.text() for m in dialog.marks], ["✓", "✓", "▶", "○", "○", "○"])
        self.assertEqual([b.value() for b in dialog.bars[2:]], [0, 0, 0, 0])
        dialog._on_step(3)
        self.assertEqual([m.text() for m in dialog.marks], ["✓", "✓", "✓", "▶", "○", "○"])

    def test_getting_started_no_longer_opens_external_window(self):
        source = (Path(__file__).parent / "moviemaker" / "getting_started.py").read_text(encoding="utf-8")
        self.assertIn("GpuSetupDialog", source)
        self.assertNotIn("QDesktopServices.openUrl", source)


class DownloadTest(unittest.TestCase):
    """本物の取得（download）を、手元の HTTP の口に当てる。普通の取得、途中で切れる取得、止まった回線での中止。"""

    BODY = bytes(range(256)) * 800  # 204,800 バイト

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dest = self.root / "uv.zip"
        # 手元の口へは、プロキシを通さずにつなぐ
        local = mock.patch.dict(os.environ, {"no_proxy": "127.0.0.1,localhost", "NO_PROXY": "127.0.0.1,localhost"})
        local.start()
        self.addCleanup(local.stop)

    def serve(self, *args, **options):
        server = LocalServer(*args, **options)
        self.addCleanup(server.close)
        return server

    def fetch(self, server, is_cancelled=lambda: False):
        progress = []
        gpu_setup.download(server.url, self.dest, progress.append, is_cancelled)
        return progress

    def test_download_saves_the_file_and_reports_progress(self):
        for name, gap in (("まとめて届く", 0.0), ("少しずつ届く", 0.2)):
            with self.subTest(arrival=name):
                self.dest.unlink(missing_ok=True)
                progress = self.fetch(self.serve(http_reply(self.BODY), gap=gap))
                self.assertEqual(self.dest.read_bytes(), self.BODY)
                self.assertFalse(self.dest.with_suffix(".zip.part").exists())
                self.assertTrue(progress)
                self.assertEqual(progress, sorted(progress))
                self.assertTrue(all(0 <= pct <= 99 for pct in progress))
                self.assertEqual(progress[-1], 99)

    def test_a_key_log_that_cannot_be_written_does_not_stop_the_download(self):
        """通信を調べるソフトが残した SSLKEYLOGFILE は、書けない場所を指すことがある。通信まで進むことを見る。"""
        server = self.serve(b"not TLS")
        server.url = server.url.replace("http:", "https:")
        with mock.patch.dict(os.environ, {"SSLKEYLOGFILE": str(self.root / "gone" / "keys.txt")}):
            with self.assertRaises(OSError) as raised:
                self.fetch(server)
        self.assertNotIsInstance(raised.exception, FileNotFoundError)
        self.assertTrue(server.hit.wait(5))

    def test_download_without_a_length_reports_an_unknown_progress(self):
        server = self.serve(http_reply(self.BODY, length=False))
        self.assertEqual(set(self.fetch(server)), {-1})
        self.assertEqual(self.dest.read_bytes(), self.BODY)

    def test_download_cut_in_the_middle_raises_and_leaves_no_file(self):
        """分けて送る形（chunked）の途中で切れた取得は、読み込みの例外になる。"""
        server = self.serve(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/zip\r\n\r\n"
                            b"1000\r\n" + b"P" * 0x1000 + b"\r\n2000\r\n" + b"K" * 100)
        with self.assertRaises(IncompleteRead):
            self.fetch(server)
        self.assertFalse(self.dest.exists())

    def test_download_from_a_port_that_does_not_answer_raises_an_os_error(self):
        with socket.socket() as unused:  # 待ち受けていない口の番号を得る
            unused.bind(("127.0.0.1", 0))
            port = unused.getsockname()[1]
        with self.assertRaises(OSError):
            gpu_setup.download(f"http://127.0.0.1:{port}/uv.zip", self.dest, lambda pct: None, lambda: False)
        self.assertFalse(self.dest.exists())
        self.assertFalse(self.dest.with_suffix(".zip.part").exists())

    def test_cancel_between_the_pieces_stops_the_download(self):
        server = self.serve(http_reply(self.BODY))
        seen = []
        with self.assertRaises(gpu_setup.Cancelled):
            gpu_setup.download(server.url, self.dest, seen.append, lambda: bool(seen))
        self.assertEqual(len(seen), 1)
        self.assertFalse(self.dest.exists())

    def cancel_after_the_stall(self, server, cancel):
        """口が黙り始めてから少し待って、中止する（取得が、止まった読み込みの中にいる間に届くように）。"""
        def press():
            server.hit.wait(10)
            time.sleep(0.3)
            cancel()
        threading.Thread(target=press, daemon=True).start()

    def test_download_stops_soon_when_cancelled_while_the_line_is_stalled(self):
        """回線が切れずに止まっている間の中止でも、読み込みの待ち時間（60 秒）を待たずに止まる。"""
        for name, reply in (("取得の途中で止まる", http_reply(b"P" * 70000, length=30_000_000)), ("応答が返らない", b"")):
            with self.subTest(stalled=name):
                server = self.serve(reply, hold=True)
                cancel = threading.Event()
                self.cancel_after_the_stall(server, cancel.set)
                started = time.monotonic()
                with self.assertRaises(gpu_setup.Cancelled):
                    self.fetch(server, cancel.is_set)
                # 待つ時間は CPU 時間では測れないので、時計で測る。直っていれば 1 秒かからず、直っていなければ 60 秒かかる
                self.assertLess(time.monotonic() - started, 20)
                self.assertFalse(self.dest.exists())

    def test_cancel_while_the_uv_download_is_stalled_ends_as_cancelled(self):
        server = self.serve(http_reply(b"P" * 70000, length=30_000_000), hold=True)
        req = self.root / "requirements-ai.txt"
        req.write_text("diffusers\n", encoding="utf-8")
        setup = gpu_setup.GpuSetup(self.root, req, runner=FakeRunner(), windows=True)
        self.cancel_after_the_stall(server, setup.cancel)
        lines = []
        started = time.monotonic()
        with mock.patch.object(gpu_setup, "UV_URL", server.url):
            self.assertEqual(setup.run(on_line=lines.append), "cancelled")
        self.assertLess(time.monotonic() - started, 20)
        self.assertEqual(lines[-1], "中止しました。")
        self.assertFalse((self.root / "uv" / "uv.exe").exists())


if __name__ == "__main__":
    unittest.main()
