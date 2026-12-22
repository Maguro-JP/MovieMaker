"""アプリ内の AI の準備: 手順の順番、GPU 用と CPU 用の分かれ、py と uv の分かれ、準備済みの印、中止、日本語の失敗文。

コマンドの実行と取得は差し替えるので、Windows 以外でも、大きなファイルを作らずに試せる。
"""
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from http.client import BadStatusLine, IncompleteRead
from unittest import mock
from pathlib import Path

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from moviemaker import gpu_setup

APP = QApplication.instance() or QApplication([])


class FakeRunner:
    """呼ばれたコマンドを記録し、決めた終了コードを返す。fail はコマンドの先頭語・部分文字列で決める。"""

    def __init__(self, fail=(), on_call=None):
        self.calls = []
        self.fail = fail
        self.on_call = on_call
        self.cancelled = False

    def __call__(self, command, on_line):
        self.calls.append(command)
        on_line("output of " + command[0])
        if self.on_call:
            self.on_call(command)
        text = " ".join(command)
        if any(f in text for f in self.fail):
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

    def test_steps_run_in_order_with_py_launcher(self):
        runner = FakeRunner()
        setup = self.make(runner)
        steps = []
        self.assertEqual(setup.run(on_step=steps.append), "ok")
        self.assertEqual(steps, list(range(len(gpu_setup.STEPS))))
        python = str(self.root / "gpu-1.4" / "Scripts" / "python.exe")
        heads = [c[:3] for c in runner.calls]
        self.assertEqual(heads, [
            ["nvidia-smi", "-L"],
            ["py", "-3.12", "-c"],
            ["py", "-3.12", "-m"],
            [python, "-m", "pip"],
            [python, "-m", "pip"],
            [python, "-c", gpu_setup.CHECK],
        ])
        self.assertIn("https://download.pytorch.org/whl/cu128", runner.calls[3])
        self.assertIn(str(self.req), runner.calls[4])
        self.assertFalse((self.root / "uv").exists())

    def test_uv_is_fetched_when_py_312_is_missing(self):
        runner = FakeRunner(fail=("py -3.12 -c",))
        setup = self.make(runner)
        self.assertEqual(setup.run(), "ok")
        uv = str(self.root / "uv" / "uv.exe")
        venv = runner.calls[2]
        self.assertEqual(venv, [uv, "venv", "--seed", "--python", "3.12", "--python-preference", "only-managed",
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
        self.assertEqual(self.make(FakeRunner(fail=("py -3.12",)), fetch=no_fetch).run(), "ok")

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
        for needle, key in (("-m venv", "venv"), ("cu128", "torch"), ("-r ", "libs")):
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
            ["py", "-3.12", "-c"],
            ["py", "-3.12", "-m"],
            [python, "-m", "pip"],
            [python, "-m", "pip"],
            [python, "-c", gpu_setup.CPU_CHECK],
        ])
        self.assertEqual(runner.calls[2][-1], str(self.root / "cpu-1.4"))
        self.assertIn("https://download.pytorch.org/whl/cpu", runner.calls[3])
        self.assertIn(str(self.req), runner.calls[4])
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
            ["py", "-3.12", "-c"],
            ["py", "-3.12", "-m"],
            [gpu, "-m", "pip"],
            [gpu, "-m", "pip"],
            [gpu, "-c", gpu_setup.CHECK],
            ["py", "-3.12", "-m"],
            [cpu, "-m", "pip"],
            [cpu, "-m", "pip"],
            [cpu, "-c", gpu_setup.CPU_CHECK],
        ])
        self.assertEqual(runner.calls[6][-1], str(self.root / "cpu-1.4"))
        self.assertIn("https://download.pytorch.org/whl/cpu", runner.calls[7])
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
        runner = FakeRunner(fail=("py -3.12 -c", "is_available"))
        self.assertEqual(self.make(runner, fetch=fetch).run(), "ok")
        self.assertEqual(len(fetched), 1)
        venvs = [c for c in runner.calls if "venv" in c]
        self.assertEqual([c[-1] for c in venvs], [str(self.root / "gpu-1.4"), str(self.root / "cpu-1.4")])
        self.assertTrue(all(c[0] == str(self.root / "uv" / "uv.exe") for c in venvs))

    def test_failures_before_the_gpu_check_do_not_fall_back(self):
        for needle, key in (("-m venv", "venv"), ("cu128", "torch"), ("-r ", "libs")):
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
        self.assertEqual([c[:3] for c in runner.calls], [  # GPU 用の 6 本だけで、CPU 用を作るコマンドは無い
            ["nvidia-smi", "-L"],
            ["py", "-3.12", "-c"],
            ["py", "-3.12", "-m"],
            [gpu, "-m", "pip"],
            [gpu, "-m", "pip"],
            [gpu, "-c", gpu_setup.CHECK],
        ])
        self.assertFalse(any("cpu-1.4" in " ".join(c) or "whl/cpu" in " ".join(c) for c in runner.calls))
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
        self.assertEqual(len(runner.calls), 10)
        self.assertEqual([c[-1] for c in runner.calls if "venv" in c], [str(self.root / "gpu-1.4"), str(env)])
        self.assertTrue((env / "ready").is_file())

    def test_fallback_rebuilds_a_cpu_environment_without_the_ready_mark(self):
        """Python はあるが準備済みの印が無い（前の準備が途中で止まった）CPU 用の環境は、そのまま使わず作り直す。"""
        env = self.ready_cpu_environment()
        (env / "ready").unlink()
        runner = FakeRunner(fail=("is_available",))
        self.assertEqual(self.make(runner).run(), "ok")
        self.assertEqual(len(runner.calls), 10)
        self.assertTrue((env / "ready").is_file())

    def test_unexpected_error_ends_with_a_result_and_stays_in_the_log(self):
        """手順のどれでもない所（空きの無いディスクなど）で止まっても、例外で抜けずに、結果と記録を返す。"""
        setup = self.make(BrokenRunner())
        lines = []
        self.assertEqual(setup.run(on_line=lines.append), "error")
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
        setup = self.make(FakeRunner(fail=("py",)), fetch=cut)
        lines = []
        self.assertEqual(setup.run(on_line=lines.append), "python")
        self.assertTrue(any("uv を取得できませんでした" in text for text in lines))

    def test_download_cut_before_the_reply_is_reported_as_the_uv_step(self):
        """応答の頭が壊れて届いたとき（途中で切れたのとは別の、OSError ではない例外）も、同じ手順の失敗にする。"""
        def cut(url, dest, on_progress, is_cancelled):
            raise BadStatusLine("")
        setup = self.make(FakeRunner(fail=("py",)), fetch=cut)
        lines = []
        self.assertEqual(setup.run(on_line=lines.append), "python")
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
        self.assertIn("Wan", text)
        self.assertIn("LTX", text)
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

    def test_setup_cmd_points_a_pc_without_nvidia_gpu_to_the_in_app_setup(self):
        text = (Path(__file__).parent / "Setup-GPU.cmd").read_text(encoding="ascii")
        self.assertIn("where nvidia-smi >nul 2>&1 || goto no_gpu", text)
        self.assertIn(":no_gpu", text)
        self.assertIn("CPU environment", text)

    def test_download_failure_is_python_step(self):
        def broken(*args):
            raise OSError("network down")
        self.assertEqual(self.make(FakeRunner(fail=("py -3.12",)), fetch=broken).run(), "python")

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
        runner = FakeRunner(fail=("py -3.12",))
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
        setup = holder["setup"] = self.make(FakeRunner(fail=("py -3.12",)), fetch=fetch)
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
        calls = len(runner.calls)
        QTest.keyClick(dialog.retry_button, Qt.Key.Key_Return)
        dialog.thread.wait(10000)
        APP.processEvents()
        self.assertTrue(dialog.isVisible())
        self.assertEqual(len(runner.calls), calls * 2)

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
        self.assertEqual(len(runner.calls), 6)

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
                self.assertEqual(dialog.result, "error")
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
        self.assertEqual(len(runner.calls), 6)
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
        setup = gpu_setup.GpuSetup(self.root, req, runner=FakeRunner(fail=("py -3.12",)), windows=True)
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
