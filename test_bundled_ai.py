"""同梱の AI 用の Python: 見つけ方、使う順、壊れたときの戻り方、GPU 用の準備での使い方。

一式は小さな偽物をその場で作る。動かす PC に入っている物（Python、GPU、準備の有無）では、結果が変わらない。
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from moviemaker import ai_movie, bundled_ai, first_setup, getting_started, gpu_setup, video_preflight

APP = QApplication.instance() or QApplication([])
ROOT = Path(__file__).resolve().parent


def make_bundle(place):
    """アプリの見分けに通る、いちばん小さい一式。"""
    python = bundled_ai.python_in(place)
    library = place / "Lib" / "torch.dll"
    for path in (python, library):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"MZ" + path.name.encode())
    files = {path.relative_to(place).as_posix(): path.stat().st_size for path in (python, library)}
    about = {"requirements": bundled_ai.requirements_mark(ROOT / "requirements-ai.txt"), "files": files}
    (place / bundled_ai.MANIFEST).write_text(json.dumps(about), encoding="utf-8")
    return library


class Runner:
    """準備のコマンドの代わり。fail に書いた語を含むコマンドを失敗させる。"""

    def __init__(self, *, gpu=True, fail=(), says=""):
        self.gpu, self.fail, self.says, self.calls = gpu, fail, says, []
        self.on_call = None

    def __call__(self, command, on_line):
        self.calls.append(command)
        if self.on_call:
            self.on_call(command)
        text = " ".join(command)
        if command[0] == "nvidia-smi":
            return 0 if self.gpu else 1
        if any(word in text for word in self.fail):
            on_line(self.says or "failed")
            return 1
        if "venv" in command:
            python = Path(command[-1]) / "Scripts" / "python.exe"
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_bytes(b"")
        return 0


class Case(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.place = self.root / "Program Files" / "MovieMaker" / "ai-python"
        self.library = make_bundle(self.place)
        self.data = self.root / "local" / "MovieMaker"
        self.enterContext(mock.patch.dict(os.environ, LOCALAPPDATA=str(self.root / "local"), LLM_HOME=str(self.root / "models")))
        for name in list(os.environ):
            if name.startswith("MOVIEMAKER_"):
                os.environ.pop(name)
        self.enterContext(mock.patch.object(bundled_ai, "folder", return_value=self.place))
        self.enterContext(mock.patch.object(gpu_setup, "available", return_value=True))
        self.enterContext(mock.patch.object(gpu_setup, "RETRY_WAITS", (0, 0)))
        self.enterContext(mock.patch.object(gpu_setup, "proxy_script", return_value=""))
        self.enterContext(mock.patch.object(video_preflight, "gpu_blocked", return_value=""))
        self.enterContext(mock.patch.object(video_preflight, "_driver_tool", return_value=None))
        self.absent = self.enterContext(mock.patch.object(video_preflight, "nvidia_absent", return_value=False))
        self.blocked = self.enterContext(mock.patch.object(video_preflight, "known_blocked", return_value=""))
        self.enterContext(mock.patch("moviemaker.debuglog.write"))
        bundled_ai.forget()
        self.addCleanup(bundled_ai.forget)
        self.python = str(bundled_ai.python_in(self.place))

    def ready(self, name):
        """準備済みの環境を置き、その Python の場所を返す。"""
        python = self.data / name / "Scripts" / "python.exe"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_bytes(b"")
        (self.data / name / "ready").write_text("OK\n", encoding="ascii")
        return str(python)


class FindTest(Case):
    def test_a_complete_bundle_is_found(self):
        self.assertEqual(bundled_ai.find(), self.python)

    def test_missing_and_short_files_are_noticed_without_running_anything(self):
        with mock.patch("subprocess.Popen", side_effect=AssertionError("Python を動かしました")):
            self.library.write_bytes(b"M")
            self.assertIsNone(bundled_ai.find())
            self.library.unlink()
            bundled_ai.forget()
            self.assertIsNone(bundled_ai.find())
        self.assertIn("torch.dll", bundled_ai.problem(self.place))

    def test_a_broken_manifest_is_not_used(self):
        for text in ("", "[]", "{}", '{"requirements": 1, "files": []}'):
            (self.place / bundled_ai.MANIFEST).write_text(text, encoding="utf-8")
            self.assertTrue(bundled_ai.problem(self.place), text)

    def test_parts_of_another_version_are_not_used(self):
        other = self.root / "requirements-ai.txt"
        text = (ROOT / "requirements-ai.txt").read_text(encoding="utf-8")
        other.write_text(text.replace("diffusers==", "diffusers==9"), encoding="utf-8")
        self.assertIn("版", bundled_ai.problem(self.place, other))
        # 説明と改行の形の違いは、部品の版の違いではない
        other.write_bytes(("# 別の説明\n" + text).replace("\n", "\r\n").encode())
        self.assertEqual(bundled_ai.problem(self.place, other), "")

    def test_a_bundle_known_to_be_broken_is_used_again_after_reinstalling(self):
        bundled_ai.mark(True)
        self.assertIsNone(bundled_ai.find())
        (self.place / bundled_ai.INSTALLED).write_text("[ai]\nat=20261224\n", encoding="utf-8")
        self.assertEqual(bundled_ai.find(), self.python)


class OrderTest(Case):
    def test_prepared_environments_come_before_the_bundle(self):
        self.assertEqual(ai_movie.managed_python(), (self.python, "cpu"))
        self.assertEqual(ai_movie.ai_python(), self.python)
        cpu = self.ready("cpu-1.4")
        self.assertEqual(ai_movie.managed_python(), (cpu, "cpu"))
        gpu = self.ready("gpu-1.4")
        self.assertEqual(ai_movie.managed_python(), (gpu, "gpu"))

    def test_the_python_of_the_user_comes_first(self):
        os.environ["MOVIEMAKER_AI_PYTHON"] = sys.executable
        self.assertEqual(ai_movie.ai_python(), sys.executable)
        self.assertFalse(getting_started.needs_gpu_setup())

    def test_personal_packages_are_not_read(self):
        """venv と違い、同梱の Python は、利用者のフォルダーに入れた部品を先に読む。版の違う部品が混ざらないようにする。"""
        env = ai_movie.without_python_settings(self.python, {"PYTHONPATH": "x", "PATH": "y"})
        self.assertEqual(env, {"PATH": "y", "PYTHONNOUSERSITE": "1"})
        self.assertNotIn("PYTHONNOUSERSITE", ai_movie.without_python_settings(sys.executable, {}))


class StateTest(Case):
    def test_no_setup_is_asked_for_work_on_the_cpu(self):
        kind, text = getting_started.ai_state()
        self.assertEqual(kind, "cpu")
        self.assertIn("準備なし", text)
        self.assertFalse(getting_started.needs_setup())
        for plan in (first_setup.Plan(None), first_setup.Plan("turbo"), first_setup.Plan(writer=True)):
            self.assertFalse(plan.setup)
            self.assertNotIn(None, [item.profile for item in plan.items])

    def test_a_broken_bundle_goes_back_to_the_setup(self):
        self.library.unlink()
        self.assertEqual(getting_started.ai_state()[0], "")
        self.assertTrue(getting_started.needs_setup())
        self.assertTrue(first_setup.Plan("turbo").setup)

    def test_only_a_model_for_the_gpu_asks_for_the_gpu_setup(self):
        self.assertEqual(getting_started.video_model_blocked(), "")
        for engine in getting_started.GPU_ENGINES:
            plan = first_setup.Plan(engine)
            self.assertTrue(plan.setup, engine)
            self.assertEqual((plan.kind, plan.items[0].profile), ("gpu", None))
            self.assertEqual(plan.items[0].size, gpu_setup.TORCH_SIZES["gpu"][0])

    def test_a_pc_without_a_usable_gpu_is_told_before_any_download(self):
        self.absent.return_value = True
        self.assertFalse(first_setup.Plan("wan22").setup)
        self.assertIn("見つからない", getting_started.video_model_blocked())
        self.absent.return_value = False
        self.blocked.return_value = "old_driver"
        self.assertFalse(first_setup.Plan("wan22").setup)
        self.assertIn("ドライバー", getting_started.video_model_blocked())

    def test_a_prepared_cpu_environment_keeps_its_own_words(self):
        self.ready("cpu-1.4")
        self.assertFalse(getting_started.needs_gpu_setup())
        self.assertIn("CPU 用", getting_started.video_model_blocked())

    def test_the_reason_the_gpu_was_refused_is_kept(self):
        self.data.mkdir(parents=True)
        (self.data / gpu_setup.GPU_UNUSED).write_text("old_driver", encoding="utf-8")
        self.assertFalse(getting_started.needs_gpu_setup())
        self.assertIn("ドライバー", getting_started.ai_state()[1])
        self.assertIn("ドライバー", getting_started.video_model_blocked())

    def test_learning_that_the_gpu_is_unusable_drops_the_setup(self):
        plan = first_setup.Plan("wan")
        self.blocked.return_value = "gpu_model"
        self.assertTrue(plan.learn())
        self.assertFalse(plan.setup)
        self.assertEqual(plan.engine, "turbo")
        self.assertNotIn(None, [item.profile for item in plan.items])

    def test_declining_and_stopping_tell_what_still_works(self):
        for outcome in ("later", "stopped"):
            with mock.patch.object(first_setup.FirstSetup, "open"):
                told = []
                dialog = getting_started.offer_setup(None, lambda: None, told.append, plan=first_setup.Plan("wan22", swap=False))
                dialog.outcome = outcome
                dialog.finished.emit(0)
            self.assertIn("AI 作画", told[0])
            self.assertIn("このまま使えます", told[0])


class SetupTest(Case):
    def setup_with(self, **settings):
        self.runner = Runner(**settings)
        self.fetch = mock.Mock(side_effect=self.fetched)
        return gpu_setup.GpuSetup(self.data, "req.txt", runner=self.runner, fetch=self.fetch, windows=True,
                                  bundle=bundled_ai.find())

    @staticmethod
    def fetched(_url, dest, _progress, _cancelled):
        import zipfile
        with zipfile.ZipFile(dest, "w") as bundle:
            bundle.writestr("uv.exe", b"MZ")

    def commands(self):
        return [" ".join(command) for command in self.runner.calls]

    def test_the_gpu_environment_is_made_from_the_bundled_python(self):
        setup = self.setup_with()
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(setup.mode, "gpu")
        self.fetch.assert_not_called()
        self.assertFalse([text for text in self.commands() if "uv.exe" in text])
        self.assertIn([self.python, "-m", "venv", str(setup.env)], self.runner.calls)
        self.assertEqual(ai_movie.managed_python()[1], "gpu")

    def test_a_pc_without_a_gpu_only_checks_the_bundle(self):
        setup, modes = self.setup_with(gpu=False), []
        self.assertEqual(setup.run(on_mode=modes.append), "ok")
        self.assertEqual((setup.mode, modes[-1]), ("cpu", "cpu"))
        self.assertEqual(self.runner.calls[-1], [self.python, "-c", gpu_setup.CPU_CHECK])
        self.assertFalse([text for text in self.commands() if "pip" in text or "venv" in text])
        self.fetch.assert_not_called()
        self.assertFalse((self.data / "cpu-1.4").exists())

    def test_a_refused_gpu_goes_on_with_the_bundle(self):
        setup = self.setup_with(fail=(gpu_setup.CHECK,), says="AssertionError")
        self.assertEqual(setup.run(), "ok")
        self.assertEqual((setup.mode, setup.fallback), ("cpu", True))
        self.assertFalse([text for text in self.commands() if "whl/cpu" in text])
        self.assertEqual(getting_started.gpu_unused_cause(), True)
        self.assertEqual(ai_movie.managed_python(), (self.python, "cpu"))
        # GPU が動いたら、前の理由は残さない
        again = self.setup_with()
        self.assertEqual(again.run(), "ok")
        self.assertEqual(again.mode, "gpu")
        (self.data / "gpu-1.4" / "ready").unlink()
        self.assertEqual(getting_started.gpu_unused_cause(), "")

    def test_a_failed_or_cancelled_gpu_setup_leaves_the_bundle_usable(self):
        setup = self.setup_with(fail=("cu128",), says="ConnectionError: gone")
        self.assertEqual(setup.run(), "torch:network")
        self.assertTrue(setup.spare)
        self.assertEqual(getting_started.ai_state()[0], "cpu")
        self.assertTrue(getting_started.needs_gpu_setup())
        dialog = gpu_setup.GpuSetupDialog(setup=setup, autostart=False)
        dialog.setup = setup
        dialog._show_result("torch:network")
        self.assertIn(gpu_setup.BUNDLED_KEPT, dialog.message.text())
        setup = self.setup_with()
        self.runner.on_call = lambda command: setup.cancel() if "cu128" in " ".join(command) else None
        self.assertEqual(setup.run(), "cancelled")
        self.assertTrue(setup.spare)
        self.assertEqual(ai_movie.managed_python(), (self.python, "cpu"))

    def test_the_former_way_is_taken_when_the_bundle_cannot_make_an_environment(self):
        setup = self.setup_with(fail=("-m venv",), says="Error: Unable to copy")
        self.assertEqual(setup.run(), "ok")
        self.fetch.assert_called_once()
        self.assertTrue([text for text in self.commands() if "uv.exe venv" in text])

    def test_a_full_disk_is_not_answered_with_another_way(self):
        setup = self.setup_with(fail=("-m venv",), says="OSError: [Errno 28] No space left on device")
        self.assertEqual(setup.run(), "venv:disk")
        self.fetch.assert_not_called()

    def test_a_bundle_that_does_not_run_is_replaced_by_a_prepared_environment(self):
        setup = self.setup_with(gpu=False, fail=(f"{self.python} -c",), says="ImportError: DLL load failed while importing _C")
        self.assertEqual(setup.run(), "ok")
        self.assertIsNone(bundled_ai.find())
        self.assertEqual(ai_movie.managed_python(), (str(self.data / "cpu-1.4" / "Scripts" / "python.exe"), "cpu"))
        self.assertTrue([text for text in self.commands() if "whl/cpu" in text])

    def test_a_refused_gpu_and_a_broken_bundle_still_end_with_a_cpu_environment(self):
        """一式から GPU 用を作れたあとで、一式の部品が読めないと分かる場合。uv は、そこで初めて取得する。"""
        setup = self.setup_with(fail=(gpu_setup.CHECK, f"{self.python} -c"), says="ImportError: DLL load failed while importing _C")
        self.assertEqual(setup.run(), "ok")
        self.fetch.assert_called_once()
        self.assertEqual(ai_movie.managed_python(), (str(self.data / "cpu-1.4" / "Scripts" / "python.exe"), "cpu"))

    def test_a_blocked_copy_is_answered_with_the_former_way(self):
        setup = self.setup_with(fail=("-m venv",), says="PermissionError: [WinError 5] Access is denied")
        self.assertEqual(setup.run(), "ok")
        self.fetch.assert_called_once()

    def test_running_the_setup_clears_an_old_mark(self):
        bundled_ai.mark(True)
        setup = self.setup_with(gpu=False)
        setup.bundle = self.python
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(bundled_ai.find(), self.python)


class ExamineTest(Case):
    def probe(self, code, *lines):
        def run(_self, command, on_line):
            self.asked.append(command)
            for text in lines:
                on_line(text)
            return code
        self.asked = []
        return mock.patch.object(gpu_setup.ProcessRunner, "__call__", run)

    def test_a_failure_of_the_parts_is_confirmed_by_running_the_bundle(self):
        with self.probe(1, "ImportError: DLL load failed while importing _C"):
            self.assertTrue(bundled_ai.examine(self.python, "ImportError: DLL load failed", 1))
        self.assertEqual(self.asked, [[self.python, "-c", gpu_setup.CPU_CHECK]])
        self.assertTrue(getting_started.needs_setup())

    def test_a_bundle_that_runs_is_kept(self):
        with self.probe(0):
            self.assertFalse(bundled_ai.examine(self.python, "ImportError: x", 1))
        self.assertEqual(bundled_ai.find(), self.python)

    def test_a_pc_short_of_memory_does_not_condemn_the_bundle(self):
        with self.probe(1, "OSError: [WinError 1455] paging file is too small"):
            self.assertFalse(bundled_ai.examine(self.python, "ImportError: x", 1))
        self.assertEqual(bundled_ai.find(), self.python)

    def test_other_failures_and_other_pythons_are_not_examined(self):
        with self.probe(1):
            self.assertFalse(bundled_ai.examine(self.python, "ValueError: 長すぎます", 1))
            self.assertFalse(bundled_ai.examine(sys.executable, "ImportError: x", 1))
        self.assertEqual(self.asked, [])

    def test_a_worker_that_cannot_load_its_parts_offers_the_setup(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(bundled_ai, "examine", return_value=True) as examine:
            script = Path(folder) / "worker.py"
            script.write_text("raise ImportError('DLL load failed')", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "壊れているか"):
                ai_movie.run_process([sys.executable, str(script)], Path(folder), lambda: None, lambda *_: None, {"engine": "rife_check"})
        self.assertIn("DLL load failed", examine.call_args.args[1])


class ShippingTest(unittest.TestCase):
    """作る物、入れる物、アプリが探す物の名前がずれると、同梱しても使われない。"""

    def test_the_installer_places_the_bundle_where_the_app_looks(self):
        text = (ROOT / "installer" / "moviemaker.iss").read_text(encoding="utf-8")
        self.assertIn(rf'DestDir: "{{app}}\{bundled_ai.FOLDER}"', text)
        self.assertIn(rf'Type: filesandordirs; Name: "{{app}}\{bundled_ai.FOLDER}"', text)
        self.assertIn(rf'{{app}}\{bundled_ai.FOLDER}\{bundled_ai.INSTALLED}', text)

    def test_the_release_builds_the_bundle_and_checks_the_installed_one(self):
        text = (ROOT / ".github" / "workflows" / "release-windows.yml").read_text(encoding="utf-8")
        self.assertIn("tools/build_ai_python.py", text)
        self.assertIn("/DAiPython", text)
        self.assertRegex(text, r"smoke_installer\.ps1 .*-AiPython")
        self.assertRegex(text, r"timeout-minutes: \d+")

    def test_the_bundled_python_matches_the_environments(self):
        text = (ROOT / "tools" / "build_ai_python.py").read_text(encoding="utf-8")
        self.assertIn('PYTHON_VERSION, PYTHON_BUILD = "3.12.', text)
        self.assertIn("cpython-3.12-", gpu_setup.MANAGED_PYTHON)

    def test_only_a_frozen_app_has_a_bundle(self):
        self.assertIsNone(bundled_ai.folder())
        with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(sys, "executable", str(Path("/app/MovieMaker.exe"))):
            self.assertEqual(bundled_ai.folder(), Path("/app") / bundled_ai.FOLDER)


if __name__ == "__main__":
    unittest.main()
