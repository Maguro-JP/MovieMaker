"""アプリ内の AI の準備: 手順の順番、GPU 用と CPU 用の分かれ、py と uv の分かれ、準備済みの印、中止、日本語の失敗文。

コマンドの実行と取得は差し替えるので、Windows 以外でも、大きなファイルを作らずに試せる。
"""
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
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

    def test_getting_started_no_longer_opens_external_window(self):
        source = (Path(__file__).parent / "moviemaker" / "getting_started.py").read_text(encoding="utf-8")
        self.assertIn("GpuSetupDialog", source)
        self.assertNotIn("QDesktopServices.openUrl", source)


if __name__ == "__main__":
    unittest.main()
