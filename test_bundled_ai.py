"""同梱の AI 用の Python: 見つけ方、使う順、壊れたときの戻り方、GPU 用の準備での使い方。

一式は小さな偽物をその場で作る。動かす PC に入っている物（Python、GPU、準備の有無）では、結果が変わらない。
"""
import ast
import base64
import errno
import hashlib
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from unittest import mock

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from moviemaker import ai_movie, ai_parts, bundled_ai, first_setup, getting_started, gpu_failure, gpu_setup, pc_memory, video_preflight

from tools import build_ai_python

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


TORCH_INFO = "torch-2.8.0+cu128.dist-info"


def put_torch(folder, tag="cp312"):
    """pip が --target で入れた PyTorch の、小さな代わり。入れた記録（RECORD）も、本物と同じ形で置く。"""
    rows = []
    texts = {"torch/version.py": "cuda: str = '12.8'\n", f"{TORCH_INFO}/WHEEL": f"Wheel-Version: 1.0\nTag: {tag}-{tag}-win_amd64\n"}
    for name in ("torch/__init__.py", "torch/lib/torch_cuda.dll", "torch/version.py", "torchgen/__init__.py", "functorch/__init__.py",
                 f"{TORCH_INFO}/WHEEL"):
        path, data = Path(folder) / name, texts.get(name, name).encode()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        rows.append(f"{name},sha256={digest},{len(data)}")
    record = Path(folder) / TORCH_INFO / "RECORD"
    record.write_text("\n".join([*rows, "../../bin/torchrun.exe,sha256=x,1", f"{TORCH_INFO}/RECORD,,"]) + "\n", encoding="utf-8")


class Runner:
    """準備のコマンドの代わり。fail に書いた語を含むコマンドを失敗させる。"""

    def __init__(self, *, gpu=True, fail=(), says=""):
        self.gpu, self.fail, self.says, self.calls = gpu, fail, says, []
        self.on_call, self.settings, self.read = None, {}, []

    def __call__(self, command, on_line):
        self.calls.append(command)
        self.read.append(self.settings.get("PYTHONPATH"))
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
        if "--target" in command:
            put_torch(command[command.index("--target") + 1])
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

    def spoil(self):
        """作ったあとで、一式の中身が変わった（大きさは同じ）ことにする。"""
        (self.place / bundled_ai.DIGESTS).write_text(json.dumps({"Lib/torch.dll": "0" * 64}), encoding="utf-8")

    def ready(self, name):
        """準備済みの環境を置き、その Python の場所を返す。"""
        python = self.data / name / "Scripts" / "python.exe"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_bytes(b"")
        (self.data / name / "ready").write_text("OK\n", encoding="ascii")
        return str(python)

    def beside(self, *marks):
        """GPU 用の PyTorch を入れた置き場を作り、その場所を返す。"""
        place = self.data / bundled_ai.GPU_FOLDER
        put_torch(place)
        for name in marks:
            (place / name).write_text(bundled_ai.gpu_mark() + "\n", encoding="ascii")
        return place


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

    def test_the_parts_for_the_gpu_are_read_before_the_bundle(self):
        place = self.beside(bundled_ai.GPU_INSTALLED, bundled_ai.GPU_READY)
        self.ready("cpu-1.4")
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))
        env = ai_movie.without_python_settings(self.python, {"PYTHONPATH": "x", "PATH": "y"})
        self.assertEqual(env, {"PATH": "y", "PYTHONNOUSERSITE": "1", "PYTHONPATH": str(place)})
        self.assertEqual(getting_started.ai_state(), ("gpu", "準備済みです（GPU 用）。"))
        self.assertFalse(getting_started.needs_gpu_setup())
        self.assertFalse(getting_started.bundle_in_use())
        self.assertFalse(first_setup.Plan("wan22").setup)
        # 前の版で作った環境が動いているなら、それを使い続ける。その Python には、足した物を読ませない
        former = self.ready("gpu-1.4")
        self.assertEqual(ai_movie.managed_python(), (former, "gpu"))
        self.assertNotIn("PYTHONPATH", ai_movie.without_python_settings(former, {}))

    def test_work_on_the_cpu_does_not_read_the_parts_for_the_gpu(self):
        """GPU 用の PyTorch は、GPU を隠しても、ドライバーの部品で固まったり落ちたりする。CPU での処理は、一式の物だけで動かす。"""
        place = self.beside(bundled_ai.GPU_INSTALLED, bundled_ai.GPU_READY)
        seen = []
        with mock.patch.object(ai_movie, "_run_once", lambda args, folder, env, *_: seen.append(env.get("PYTHONPATH"))):
            for config in ({"engine": "turbo"}, {"engine": "turbo", "cpu": True}):
                ai_movie.run_process([ai_movie.ai_python(gpu="cpu" not in config)], self.root, lambda: None, lambda *_: None, config)
        self.assertEqual(seen, [str(place), None])
        # GPU の要らない処理を、run_on_cpu を通さずに動かす所
        for name, told in (("chat.py", "gpu=False))"), ("story.py", "cpu=True)")):
            text = (ROOT / "moviemaker" / name).read_text(encoding="utf-8")
            self.assertEqual(text.count("ai_python(gpu=False)"), text.count(told), name)

    def test_the_drawing_is_tried_with_the_parts_and_then_without_them(self):
        place = self.beside(bundled_ai.GPU_INSTALLED, bundled_ai.GPU_READY)
        version = self.place / "Lib" / "site-packages" / "torch" / "version.py"
        version.parent.mkdir(parents=True, exist_ok=True)
        version.write_text("cuda: Optional[str] = None\n", encoding="utf-8")  # 一式の PyTorch は CPU 用
        seen = []

        def once(args, folder, env, check, stage, config=None, ways=None):
            seen.append((args[0], env.get("PYTHONPATH"), env.get("CUDA_VISIBLE_DEVICES")))
            if config.get("trial"):
                raise ai_movie.GpuFailed("動きません")
        with mock.patch.dict(pc_memory._kept, clear=True), mock.patch.object(ai_movie, "_run_once", once), \
                mock.patch.object(gpu_failure, "installed", return_value=""), mock.patch.dict(os.environ):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            for _ in range(2):
                ai_movie.run_drawing(self.root, lambda: None, lambda *_: None, {"engine": "turbo"})
            self.assertEqual(seen, [(self.python, str(place), None), (self.python, None, "-1"), (self.python, None, "-1")])
            os.utime(place / bundled_ai.GPU_READY, (1, 1))  # 「AI の準備」をやり直すと、もう一度 GPU から始める
            self.assertFalse(gpu_failure.known(self.python))

    def test_half_placed_or_outdated_parts_are_not_read(self):
        place = self.beside(bundled_ai.GPU_INSTALLED)
        for text in (None, "", "OK\n", bundled_ai.gpu_mark().replace("2.8.0", "2.7.0")):
            if text is not None:
                (place / bundled_ai.GPU_READY).write_text(text, encoding="utf-8")
            self.assertEqual(ai_movie.managed_python(), (self.python, "cpu"), text)
            self.assertNotIn("PYTHONPATH", ai_movie.without_python_settings(self.python, {}), text)
        self.beside(bundled_ai.GPU_READY)
        (place / "torch" / "__init__.py").unlink()  # 入れたあとで消された
        self.assertEqual(ai_movie.managed_python(), (self.python, "cpu"))

    def test_the_parts_alone_are_nothing_without_the_bundle(self):
        self.beside(bundled_ai.GPU_INSTALLED, bundled_ai.GPU_READY)
        self.library.unlink()
        self.assertEqual(ai_movie.managed_python(), (None, None))

    def test_no_worker_is_started_in_a_way_that_ignores_the_parts(self):
        """-I と -E と -s の起動では、PYTHONPATH が読まれない。どの worker も、環境を決める 1 か所を通ることも見る。"""
        for path in sorted((ROOT / "moviemaker").glob("*.py")):
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                if "ai_python()" in line or "process.start(python" in line:
                    self.assertNotRegex(line, r"""["']-[A-Za-z]*[IEsS]""", path.name)
            if "ai_python(), " in text or "process.start(python" in text:
                self.assertRegex(text, r"run_process\(|without_python_settings\(", path.name)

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
        plan = first_setup.Plan("wan14")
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
        self.assertFalse([text for text in self.commands() if "uv.exe" in text or "venv" in text or "req.txt" in text])
        place = self.data / bundled_ai.GPU_FOLDER
        self.assertEqual(self.runner.calls, [["nvidia-smi", "-L"], ai_parts.beside_command(self.python, place, gpu_setup.TORCH),
                                             [self.python, "-c", gpu_setup.CHECK]])
        self.assertEqual(self.runner.read, [None, None, str(place)])  # 足した物を読ませるのは、確認のときだけ
        self.assertIn("--no-deps", self.runner.calls[1])
        self.assertEqual(setup.rows, gpu_setup.BESIDE_ROWS)
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))

    def test_the_work_folder_is_on_the_disk_of_the_parts(self):
        """pip は、展開した 7 GB を作業用のフォルダーから移す。同じディスクなら、名前を替えるだけで済む。"""
        setup, seen = self.setup_with(), []
        self.runner.on_call = lambda command: seen.append(self.runner.settings.get("TEMP"))
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(seen[1], str(self.data / "tmp"))
        self.assertFalse((self.data / "tmp").exists())

    def test_a_second_setup_does_not_fetch_again(self):
        self.assertEqual(self.setup_with().run(), "ok")
        setup = self.setup_with()
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(setup.rows, gpu_setup.CHECK_ROWS)
        self.assertEqual(len(self.runner.calls), 2)
        # 確認が GPU の都合で止まった回のあとも、取得はやり直さない
        says = "torch.OutOfMemoryError: CUDA out of memory"
        self.assertEqual(self.setup_with(fail=(gpu_setup.CHECK,), says=says).run(), "check:gpu_memory")
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))
        self.assertFalse([text for text in self.commands() if "--target" in text])

    def test_a_driver_that_is_renewed_later_needs_no_download(self):
        self.assertEqual(self.setup_with(fail=(gpu_setup.CHECK,), says="AssertionError").run(), "ok")
        self.assertEqual(ai_movie.managed_python(), (self.python, "cpu"))
        self.assertEqual(first_setup._ai_item("gpu").size, 0)
        self.assertEqual(self.setup_with().run(), "ok")
        self.assertFalse([text for text in self.commands() if "--target" in text])
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))

    def test_leftovers_of_a_stopped_setup_are_replaced(self):
        place = self.beside()
        (place / "torch" / "old.py").write_text("x", encoding="utf-8")
        self.assertEqual(self.setup_with().run(), "ok")
        self.assertFalse((place / "torch" / "old.py").exists())
        # 印があっても、欠けた物は使わない
        (place / "torch" / "lib" / "torch_cuda.dll").unlink()
        self.assertEqual(self.setup_with().run(), "ok")
        self.assertTrue((place / "torch" / "lib" / "torch_cuda.dll").is_file())
        self.assertTrue([text for text in self.commands() if "--target" in text])

    def test_parts_spoiled_after_the_setup_are_replaced_once(self):
        place = self.beside(bundled_ai.GPU_INSTALLED, bundled_ai.GPU_READY)
        library = place / "torch" / "lib" / "torch_cuda.dll"
        good = library.read_bytes()
        library.write_bytes(b"\0" * len(good))
        setup = self.setup_with(says="ImportError: DLL load failed while importing _C")
        self.runner.on_call = lambda _command: setattr(self.runner, "fail", () if library.is_file() and library.read_bytes() == good
                                                       else (gpu_setup.CHECK,))
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(len([text for text in self.commands() if "--target" in text]), 1)
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))

    def test_parts_removed_right_after_placing_are_named(self):
        setup, place = self.setup_with(), put_torch

        def quarantined(folder):
            place(folder)
            (Path(folder) / "torch" / "lib" / "torch_cuda.dll").unlink()
        with mock.patch(f"{__name__}.put_torch", quarantined):
            self.assertEqual(setup.run(), "torch:removed")
        self.assertEqual(ai_movie.managed_python(), (self.python, "cpu"))

    def test_an_environment_of_a_former_version_is_kept(self):
        former = self.ready("gpu-1.4")
        setup = self.setup_with()
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(self.runner.calls, [["nvidia-smi", "-L"], [former, "-c", gpu_setup.CHECK]])
        self.assertEqual(self.runner.read, [None, None])
        self.assertEqual(setup.rows, gpu_setup.CHECK_ROWS)
        self.assertEqual(ai_movie.managed_python(), (former, "gpu"))

    def test_a_former_environment_that_stopped_working_gives_way_and_is_not_deleted(self):
        former = self.ready("gpu-1.4")
        setup = self.setup_with(fail=(f"{former} -c",), says="ModuleNotFoundError: No module named 'torch'")
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))
        self.assertTrue(Path(former).is_file())

    def test_a_missing_file_in_a_former_environment_does_not_take_it_away_when_the_download_stops(self):
        former = self.ready("gpu-1.4")
        put_torch(self.data / "gpu-1.4" / "Lib" / "site-packages")
        (self.data / "gpu-1.4" / "Lib" / "site-packages" / "torch" / "lib" / "torch_cuda.dll").unlink()
        setup = self.setup_with(fail=("--target",), says="ConnectionError: gone")
        self.assertEqual(setup.run(), "torch:network")
        self.assertTrue(setup.kept)
        self.assertEqual(ai_movie.managed_python(), (former, "gpu"))

    def test_a_busy_gpu_keeps_the_former_environment(self):
        former = self.ready("gpu-1.4")
        setup = self.setup_with(fail=(gpu_setup.CHECK,), says="torch.OutOfMemoryError: CUDA out of memory")
        self.assertEqual(setup.run(), "check:gpu_memory")
        self.assertFalse([text for text in self.commands() if "--target" in text])
        self.assertEqual(ai_movie.managed_python(), (former, "gpu"))

    def left(self, tag="cp312"):
        """前の版の準備が、PyTorch を入れたあとで止まった環境（準備済みの印が無い）を置き、部品のフォルダーを返す。"""
        self.former = self.ready("gpu-1.4")
        (self.data / "gpu-1.4" / "ready").unlink()
        site = self.data / "gpu-1.4" / "Lib" / "site-packages"
        put_torch(site, tag)
        (site / "numpy").mkdir(exist_ok=True)
        return site

    def fetches(self):
        return [text for text in self.commands() if "--target" in text]

    def half_built(self, **settings):
        """前の版の環境は部品が足りずに動かず、同梱の一式に足した形は動く準備。"""
        return self.setup_with(fail=(f"{self.former} -c",), says="ModuleNotFoundError: No module named 'diffusers'", **settings)

    def test_a_former_environment_without_the_mark_gives_only_its_torch(self):
        """GPU の側に断られて CPU 用に移った PC で、ドライバーを新しくしてやり直したとき。

        部品が途中までの環境も同じ形で残り、動かしてみても、足りない部品（accelerate など）に気付けないことがある。
        """
        site = self.left()
        (self.data / "gpu-1.4" / "ready").write_text("OK\n", encoding="ascii")
        self.assertEqual(self.setup_with(fail=(gpu_setup.CHECK,), says="AssertionError").run(), "ok")
        self.assertEqual(ai_movie.managed_python(), (self.python, "cpu"))
        setup = self.setup_with()
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(self.runner.calls, [["nvidia-smi", "-L"], [self.python, "-c", gpu_setup.CHECK]])
        self.assertEqual(setup.rows, gpu_setup.CHECK_ROWS)
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))
        self.assertFalse((site / "torch").exists())

    def test_the_torch_left_in_a_former_environment_is_moved_without_a_download(self):
        site = self.left()
        setup, place = self.half_built(), self.data / bundled_ai.GPU_FOLDER
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(self.runner.calls, [["nvidia-smi", "-L"], [self.python, "-c", gpu_setup.CHECK]])
        self.assertEqual(setup.rows, gpu_setup.CHECK_ROWS)
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))
        self.assertEqual(sorted(path.name for path in site.iterdir()), ["numpy"])  # PyTorch の物だけを移す
        self.assertEqual(sorted(path.name for path in place.iterdir()),
                         ["functorch", "installed", "ready", "torch", TORCH_INFO, "torchgen"])
        # 次は、確かめるだけ
        self.assertEqual(self.setup_with().run(), "ok")
        self.assertEqual(self.runner.calls, [["nvidia-smi", "-L"], [self.python, "-c", gpu_setup.CHECK]])

    def test_the_torch_is_moved_from_an_environment_whose_python_is_gone(self):
        self.left()
        Path(self.former).unlink()
        self.assertEqual(self.setup_with().run(), "ok")
        self.assertEqual(self.runner.calls, [["nvidia-smi", "-L"], [self.python, "-c", gpu_setup.CHECK]])
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))

    def test_the_torch_of_an_environment_that_stopped_working_is_moved(self):
        self.left()
        (self.data / "gpu-1.4" / "ready").write_text("OK\n", encoding="ascii")
        self.assertEqual(self.half_built().run(), "ok")
        self.assertFalse(self.fetches())
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))

    def test_a_torch_that_does_not_fit_is_left_and_fetched(self):
        def cut(site):
            (site / "torch" / "lib" / "torch_cuda.dll").write_bytes(b"x")

        def older(site):
            (site / TORCH_INFO).rename(site / "torch-2.7.1+cu128.dist-info")

        def unfinished(site):
            (site / TORCH_INFO / "RECORD").unlink()
        for name, tag, spoil in (("cut", "cp312", cut), ("older", "cp312", older), ("unfinished", "cp312", unfinished),
                                 ("python", "cp311", lambda site: None)):
            with self.subTest(name):
                site = self.left(tag)
                spoil(site)
                before = sorted(path.relative_to(site) for path in site.rglob("*"))
                if name != "cut":
                    self.assertGreater(first_setup._ai_item("gpu").size, 0)
                setup = self.half_built()
                self.assertEqual(setup.run(), "ok")
                self.assertEqual(len(self.fetches()), 1)
                self.assertEqual(setup.rows, gpu_setup.BESIDE_ROWS)
                self.assertEqual(sorted(path.relative_to(site) for path in site.rglob("*")), before)
                for folder in (self.data / "gpu-1.4", self.data / bundled_ai.GPU_FOLDER):
                    shutil.rmtree(folder)

    def test_a_move_that_fails_halfway_is_undone_and_fetched(self):
        site, real = self.left(), os.rename

        def rename(source, target):
            if Path(target).parts[-2:] == (bundled_ai.GPU_FOLDER, "torchgen"):  # Windows では、長いパスの接頭辞が付く
                raise PermissionError(13, "in use")
            real(source, target)
        before = sorted(path.relative_to(site) for path in site.rglob("*"))
        with mock.patch("moviemaker.gpu_setup.os.rename", rename), mock.patch("moviemaker.gpu_setup.time.sleep"):
            setup = self.half_built()
            self.assertEqual(setup.run(), "ok")
        self.assertEqual(len(self.fetches()), 1)
        self.assertEqual(sorted(path.relative_to(site) for path in site.rglob("*")), before)
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))

    def test_cancelling_while_moving_puts_the_torch_back(self):
        site, real = self.left(), os.rename
        setup = self.half_built()

        def rename(source, target):
            real(source, target)
            setup.cancelled = True
        before = sorted(path.relative_to(site) for path in site.rglob("*"))
        with mock.patch("moviemaker.gpu_setup.os.rename", rename):
            self.assertEqual(setup.run(), "cancelled")
        self.assertEqual(sorted(path.relative_to(site) for path in site.rglob("*")), before)
        self.assertEqual(self.half_built().run(), "ok")
        self.assertFalse(self.fetches())

    def test_being_killed_while_moving_is_cured_by_another_setup(self):
        class Killed(BaseException):
            pass
        real = os.rename
        for stop in range(1, 6):  # 4 つを移す間と、移し終えて印を書く前
            with self.subTest(stop=stop):
                self.left()
                done = []

                def rename(source, target):
                    if len(done) + 1 == stop:
                        raise Killed
                    real(source, target)
                    done.append(target)
                marking = mock.patch.object(gpu_setup.GpuSetup, "missing_part", side_effect=Killed) if stop == 5 else nullcontext()
                with mock.patch("moviemaker.gpu_setup.os.rename", rename), marking, self.assertRaises(Killed):
                    self.half_built().run()
                self.assertEqual(ai_movie.managed_python(), (self.python, "cpu"))
                self.assertEqual(self.half_built().run(), "ok")
                self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))
                for folder in (self.data / "gpu-1.4", self.data / bundled_ai.GPU_FOLDER):
                    shutil.rmtree(folder)

    def test_a_moved_torch_with_spoiled_contents_is_fetched_once(self):
        site = self.left()
        library = site / "torch" / "lib" / "torch_cuda.dll"
        good, moved = library.read_bytes(), self.data / bundled_ai.GPU_FOLDER / "torch" / "lib" / "torch_cuda.dll"
        library.write_bytes(b"\0" * len(good))
        setup = self.setup_with(says="ImportError: DLL load failed while importing _C")
        self.runner.on_call = lambda _command: setattr(
            self.runner, "fail", () if moved.is_file() and moved.read_bytes() == good else (gpu_setup.CHECK,))
        self.assertEqual(setup.run(), "ok")
        self.assertEqual(len(self.fetches()), 1)

    def test_a_running_former_environment_with_a_missing_part_keeps_its_torch(self):
        """使えている環境から PyTorch を抜くと、このあとで止まったときに、使えていた物まで失う。"""
        site = self.left()
        (self.data / "gpu-1.4" / "ready").write_text("OK\n", encoding="ascii")
        record = site / "numpy-2.0.dist-info" / "RECORD"
        record.parent.mkdir()
        record.write_text("numpy/__init__.py,sha256=x,1\n", encoding="utf-8")
        setup = self.setup_with(fail=("--target",), says="ConnectionError: gone")
        self.assertEqual(setup.run(), "torch:network")
        self.assertTrue((site / "torch" / "__init__.py").is_file())
        self.assertEqual(ai_movie.managed_python(), (self.former, "gpu"))

    def test_a_broken_bundle_found_after_moving_gives_the_torch_back(self):
        site = self.left()
        self.spoil()
        setup = self.setup_with(fail=(gpu_setup.CHECK,), says="ModuleNotFoundError: No module named 'diffusers'")
        self.runner.on_call = lambda command: "uv.exe" in " ".join(command) and setattr(self.runner, "fail", ())
        self.assertEqual(setup.run(), "ok")
        self.assertIsNone(bundled_ai.find())
        self.assertTrue((site / "torch" / "__init__.py").is_file())
        self.assertFalse((self.data / bundled_ai.GPU_FOLDER / bundled_ai.GPU_INSTALLED).exists())
        self.assertEqual(ai_movie.managed_python(), (self.former, "gpu"))

    def test_a_left_torch_asks_for_no_download_and_little_space(self):
        self.left()
        item = first_setup._ai_item("gpu")
        self.assertEqual((item.size, item.space, item.rough), (0, gpu_setup.BESIDE_SPACE, True))

    def test_a_refused_gpu_takes_the_marks_from_both_places(self):
        for gpu in (True, False):
            with self.subTest(gpu=gpu):
                self.left()
                (self.data / "gpu-1.4" / "ready").write_text("OK\n", encoding="ascii")
                self.beside(bundled_ai.GPU_INSTALLED, bundled_ai.GPU_READY)
                setup = self.setup_with(gpu=gpu, fail=(gpu_setup.CHECK,), says="AssertionError")
                self.assertEqual(setup.run(), "ok")
                self.assertEqual(setup.mode, "cpu")
                self.assertEqual(ai_movie.managed_python(), (self.python, "cpu"))
                self.assertEqual(getting_started.gpu_unused_cause(), True if gpu else "")
                self.assertEqual(getting_started.ai_state()[0], "cpu")

    def test_the_parts_answer_for_the_gpu_when_the_former_environment_is_broken(self):
        """nvidia-smi が答えない回でも、残りのどちらかで GPU が動けば、GPU 用のまま進める。"""
        self.left()
        (self.data / "gpu-1.4" / "ready").write_text("OK\n", encoding="ascii")
        self.beside(bundled_ai.GPU_INSTALLED, bundled_ai.GPU_READY)
        setup = self.half_built(gpu=False)
        self.assertEqual((setup.run(), setup.mode), ("ok", "gpu"))
        self.assertFalse(self.fetches())
        self.assertEqual(ai_movie.managed_python(), (self.python, "gpu"))

    def test_a_broken_bundle_found_while_placing_goes_to_the_former_way(self):
        self.spoil()
        setup = self.setup_with(fail=("--target",), says="ImportError: No module named pip")
        self.assertEqual(setup.run(), "ok")
        self.assertIsNone(bundled_ai.find())
        self.fetch.assert_called_once()
        self.assertEqual(setup.rows, gpu_setup.ALL_ROWS)
        self.assertEqual(ai_movie.managed_python(), (str(self.data / "gpu-1.4" / "Scripts" / "python.exe"), "gpu"))

    def test_a_sound_bundle_is_not_dropped_for_an_unknown_failure(self):
        setup = self.setup_with(fail=("--target",), says="ValueError: unknown")
        self.assertEqual(setup.run(), "torch:ValueError: unknown")
        self.assertEqual(bundled_ai.find(), self.python)
        self.fetch.assert_not_called()

    def test_a_full_disk_while_placing_is_told(self):
        setup = self.setup_with(fail=("--target",), says="OSError: [Errno 28] No space left on device")
        self.assertEqual(setup.run(), "torch:disk")
        self.fetch.assert_not_called()

    def test_only_the_space_of_the_parts_is_asked(self):
        item = first_setup._ai_item("gpu")
        wheel, unpacked = gpu_setup.TORCH_SIZES["gpu"]
        self.assertEqual((item.size, item.space), (wheel, wheel * 2 + unpacked + gpu_setup.BESIDE_SPACE))
        self.assertLess(item.space, gpu_setup.torch_bytes("gpu")[1])
        self.assertIn("PyTorch だけを取得します", first_setup.notes(first_setup.Plan("wan22")))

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
        (self.data / bundled_ai.GPU_FOLDER / "ready").unlink()
        self.assertEqual(getting_started.gpu_unused_cause(), "")

    def test_a_refused_gpu_uses_the_bundle_when_the_former_cpu_environment_is_broken(self):
        """前の版で作った CPU 用の環境が壊れていても、同梱の一式が動くなら、何も取得しない。動く環境は、そのまま使う。"""
        for broken in (True, False):
            with self.subTest(broken=broken):
                former = self.ready("cpu-1.4")
                setup = self.setup_with(fail=(gpu_setup.CHECK, *((f"{former} -c",) if broken else ())),
                                        says="ModuleNotFoundError: No module named 'torch'")
                self.assertEqual((setup.run(), setup.mode), ("ok", "cpu"))
                self.assertFalse([text for text in self.commands() if "whl/cpu" in text or "venv" in text])
                self.fetch.assert_not_called()
                self.assertEqual(ai_movie.managed_python(), (self.python if broken else former, "cpu"))

    def test_the_reason_the_gpu_was_refused_outlives_a_setup_that_does_not_look_at_it(self):
        """生成モデルを選ばない準備は GPU を見ない。前の理由を忘れると、また断られる取得を勧める。"""
        self.assertEqual(self.setup_with(fail=(gpu_setup.CHECK,), says="AssertionError").run(), "ok")
        self.assertFalse(getting_started.needs_gpu_setup())

        def for_cpu():
            setup = self.setup_with()
            setup.gpu_wanted = False
            return setup
        self.assertEqual(for_cpu().run(), "ok")  # 同梱の一式を使うとき
        self.assertEqual(getting_started.gpu_unused_cause(), True)
        bundled_ai.mark(True)  # 同梱の部品が壊れて、CPU 用の環境を作るとき
        self.assertIsNone(bundled_ai.find())
        stopped = for_cpu()
        self.runner.on_call = lambda command: stopped.cancel() if "req.txt" in " ".join(command) else None
        self.assertEqual(stopped.run(), "cancelled")
        self.assertEqual(for_cpu().run(), "ok")
        self.assertEqual(ai_movie.managed_python(), (str(self.data / "cpu-1.4" / "Scripts" / "python.exe"), "cpu"))
        self.assertEqual(getting_started.gpu_unused_cause(), True)
        self.assertFalse(getting_started.needs_gpu_setup())
        # 前に作った CPU 用の環境がある所で、途中でやめたときと、終えたとき
        stopped = for_cpu()
        self.runner.on_call = lambda command: stopped.cancel()
        self.assertEqual(stopped.run(), "cancelled")
        self.assertEqual(ai_movie.managed_python()[1], "cpu")
        self.assertEqual(getting_started.gpu_unused_cause(), True)
        self.assertEqual(for_cpu().run(), "ok")
        self.assertEqual(getting_started.gpu_unused_cause(), True)
        # GPU があるかを見た準備のあとは、前の理由を、どちらの置き場にも残さない
        self.assertEqual(self.setup_with(gpu=False).run(), "ok")
        self.assertEqual(getting_started.gpu_unused_cause(), "")
        self.assertFalse(list(self.data.rglob(gpu_setup.GPU_UNUSED)))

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
        """同梱の Python から venv を作るのは、前の版で作った CPU 用の環境をつなぎ直すときだけ。"""
        self.ready("cpu-1.4")
        setup = self.setup_with(gpu=False, fail=("-m venv",), says="Error: Unable to copy")
        self.assertEqual(setup.run(), "ok")
        self.fetch.assert_called_once()
        self.assertTrue([text for text in self.commands() if "uv.exe venv" in text])

    def test_a_full_disk_is_not_answered_with_another_way(self):
        self.ready("cpu-1.4")
        setup = self.setup_with(gpu=False, fail=("-m venv",), says="OSError: [Errno 28] No space left on device")
        self.assertEqual(setup.run(), "venv:disk")
        self.fetch.assert_not_called()

    def test_a_bundle_that_does_not_run_is_replaced_by_a_prepared_environment(self):
        self.spoil()
        setup = self.setup_with(gpu=False, fail=(f"{self.python} -c",), says="ImportError: DLL load failed while importing _C")
        self.assertEqual(setup.run(), "ok")
        self.assertIsNone(bundled_ai.find())
        self.assertEqual(ai_movie.managed_python(), (str(self.data / "cpu-1.4" / "Scripts" / "python.exe"), "cpu"))
        self.assertTrue([text for text in self.commands() if "whl/cpu" in text])

    def test_a_refused_gpu_and_a_broken_bundle_still_end_with_a_cpu_environment(self):
        """一式から GPU 用を作れたあとで、一式の部品が読めないと分かる場合。uv は、そこで初めて取得する。"""
        self.spoil()
        setup = self.setup_with(fail=(gpu_setup.CHECK, f"{self.python} -c"), says="ImportError: DLL load failed while importing _C")
        self.assertEqual(setup.run(), "ok")
        self.fetch.assert_called_once()
        self.assertEqual(ai_movie.managed_python(), (str(self.data / "cpu-1.4" / "Scripts" / "python.exe"), "cpu"))

    def test_a_blocked_copy_is_answered_with_the_former_way(self):
        self.ready("cpu-1.4")
        setup = self.setup_with(gpu=False, fail=("-m venv",), says="PermissionError: [WinError 5] Access is denied")
        self.assertEqual(setup.run(), "ok")
        self.fetch.assert_called_once()

    def test_a_pc_that_cannot_run_a_sound_bundle_is_told_why(self):
        """同じ部品で環境を作り直しても、同じ所で止まる。大きな取得を始めずに、理由を伝える。"""
        setup = self.setup_with(gpu=False, fail=(f"{self.python} -c",), says="OSError: [WinError 1455] paging file is too small")
        self.assertEqual(setup.run(), "check:memory")
        self.fetch.assert_not_called()
        self.assertEqual(bundled_ai.find(), self.python)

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
        self.spoil()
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

    def test_a_bundle_with_sound_contents_is_kept_whatever_the_probe_says(self):
        """メモリー不足の止まり方は部品ごとに違うので、文と終了コードではなく、中身で決める。"""
        (self.place / bundled_ai.DIGESTS).write_text(
            json.dumps({"Lib/torch.dll": hashlib.sha256(self.library.read_bytes()).hexdigest()}), encoding="utf-8")
        for code, text in ((1, "ImportError: Exception caught: std::bad_alloc"), (-6, "std::bad_alloc"), (0xC0000017, ""),
                           (0xC000012D, ""), (-9, ""), (1, "DefaultCPUAllocator: not enough memory")):
            with self.subTest(code=code, text=text), self.probe(code, text):
                self.assertFalse(bundled_ai.examine(self.python, "ImportError: x", 1))
                self.assertEqual(bundled_ai.find(), self.python)
        self.library.write_bytes(b"\0" * self.library.stat().st_size)
        with self.probe(1, "std::bad_alloc"):
            self.assertTrue(bundled_ai.examine(self.python, "ImportError: x", 1))

    def test_parts_stopped_by_the_pc_go_back_to_the_setup(self):
        with self.probe(1, "OSError: [WinError 225] contains a virus"):
            self.assertTrue(bundled_ai.examine(self.python, "ImportError: x", 1))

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


class WorkerFailureTest(Case):
    """本物の worker が部品を読めずに止まったとき、一式の壊れに気付いて、準備の道に戻せるか。

    worker は例外を受け止めて標準出力で知らせるので、作り物の worker では、壊れに気付かない不具合を見逃す。
    """
    SOUND = "def __getattr__(name): return name\n"

    def setUp(self):
        super().setUp()
        self.site = self.root / "parts"
        self.site.mkdir()
        # 一式の Python の代わりに、試験を動かしている Python に、作り物の部品を先に読ませる
        self.enterContext(mock.patch.object(bundled_ai, "python_in", return_value=Path(sys.executable)))
        for name, text in (("torch", self.SOUND), ("diffusers", self.SOUND), ("transformers", self.SOUND)):
            self.part(name, text)
        os.environ.update(PYTHONPATH=str(self.site), MOVIEMAKER_WRITER=str(self.root))
        self.enterContext(mock.patch("moviemaker.writer_model_store.worker_folder", return_value=None))
        self.enterContext(mock.patch("moviemaker.net_route.Ways.other", return_value=False))
        self.repair = self.enterContext(mock.patch("moviemaker.model_repair.repair", return_value=""))
        self.probed = []

        def probe(_self, command, on_line):
            self.probed.append(command)
            return self.probe_code
        self.probe_code = 1
        self.enterContext(mock.patch.object(gpu_setup.ProcessRunner, "__call__", probe))

    def part(self, name, text):
        # 本物の部品と同じく、Lib/site-packages の下で失敗させる
        place = self.site / "lib" / "site-packages"
        (place / name).mkdir(parents=True, exist_ok=True)
        (place / name / "__init__.py").write_text(text, encoding="utf-8")
        (self.site / f"{name}.py").write_text(
            f"import sys\nsys.path.insert(0, {str(place)!r})\ndel sys.modules[{name!r}]\n"
            f"import importlib\nsys.modules[{name!r}] = importlib.import_module({name!r})\n", encoding="utf-8")

    def make(self, worker):
        script = Path(ai_movie.__file__).with_name(worker)
        config = ({"task": "scenario", "brief": "海", "count": 2, "output": str(self.root / "out.txt")}
                  if worker == "story_worker.py" else
                  {"engine": "turbo", "folder": str(self.root), "prompt": "sea", "size": [512, 512]})
        with self.assertRaises(RuntimeError) as failed:
            ai_movie.run_process([sys.executable, "-u", str(script)], self.root, lambda: None, lambda *_: None, config)
        return str(failed.exception)

    def test_a_part_that_cannot_be_read_sends_both_workers_back_to_the_setup(self):
        failures = {
            "部品が無い": "import moviemaker_missing_part",
            "DLL の中身が違う（Windows の torch の形）":
                "raise OSError(22, '[WinError 193] %1 is not a valid Win32 application. Error loading \"torch_cpu.dll\"')",
            "ファイルの途中が欠けている": "import collections\ncollections.gone",
            "中身が 0 になっている": "\0\0\0",
        }
        self.spoil()
        for name, text in failures.items():
            for worker in ("story_worker.py", "generate_ai.py"):
                with self.subTest(name, worker=worker):
                    bundled_ai.mark(False)
                    self.probed.clear()
                    self.part("torch", text)
                    if name.startswith("中身"):
                        (self.site / "lib" / "site-packages" / "torch" / "__init__.py").write_bytes(b"\0" * 64)
                    said = self.make(worker)
                    self.assertIn(bundled_ai.BROKEN, said)
                    self.assertEqual(len(self.probed), 1)
                    self.assertTrue(bundled_ai.marked_broken(self.place))
                    self.assertTrue(getting_started.needs_setup())

    def test_a_bundle_that_runs_and_is_whole_is_kept(self):
        self.probe_code = 0
        self.part("torch", "raise ImportError('DLL load failed')")
        self.assertIn("部品が足りないか壊れています", self.make("story_worker.py"))
        self.assertFalse(bundled_ai.marked_broken(self.place))

    def test_a_part_that_the_probe_does_not_read_is_found_by_its_contents(self):
        """アプリの確認が読まない部品の壊れ。確認が通っても、作ったときと中身が違えば、一式は使えない。"""
        self.probe_code = 0
        part = self.place / "Lib" / "attention.py"
        part.write_bytes(b"x = 1\n")
        (self.place / bundled_ai.DIGESTS).write_text(json.dumps({"Lib/attention.py": hashlib.sha256(b"x = 1\n").hexdigest()}))
        self.part("torch", "raise ImportError('attention')")
        self.make("story_worker.py")
        self.assertFalse(bundled_ai.marked_broken(self.place))
        part.write_bytes(b"\0" * 6)
        self.assertIn(bundled_ai.BROKEN, self.make("story_worker.py"))
        self.assertTrue(bundled_ai.marked_broken(self.place))

    def test_an_unexplained_failure_with_sound_models_looks_at_the_bundle(self):
        """部品の中のデータの壊れは、読み込みではなく、使う所で、部品ごとに違う失敗になる。"""
        self.part("transformers", "class AutoTokenizer:\n    def from_pretrained(*_, **__): raise RuntimeError('odd table')\n"
                                  "AutoModelForCausalLM = StoppingCriteria = StoppingCriteriaList = AutoTokenizer\n")
        self.part("torch", "set_num_threads = lambda *_: None\n")
        self.repair.return_value = "モデルが壊れています。"
        self.assertEqual(self.make("story_worker.py"), "モデルが壊れています。")
        self.assertEqual(self.probed, [])
        self.repair.return_value = ""
        self.assertNotIn(bundled_ai.BROKEN, self.make("story_worker.py"))  # 中身が正しければ、動かなくても残す
        self.spoil()
        self.assertIn(bundled_ai.BROKEN, self.make("story_worker.py"))


class ConsultTest(Case):
    def test_an_unexplained_failure_with_sound_models_is_told_as_a_broken_bundle(self):
        import time
        from PySide6.QtCore import QSettings
        from moviemaker import chat
        session = chat.Conversation(QSettings(str(self.root / "chat.ini"), QSettings.Format.IniFormat))
        self.addCleanup(session.deleteLater)
        for broken, words in ((True, bundled_ai.BROKEN), (False, "いつもの文")):
            session._python = self.python
            session.entries.clear()
            with mock.patch("moviemaker.model_repair.repair", return_value=""), \
                    mock.patch.object(bundled_ai, "examine", return_value=broken) as examine:
                session._look_for_damage("いつもの文")
                limit = time.monotonic() + 10
                while len(session.entries) < 2 and time.monotonic() < limit:
                    APP.processEvents()
                    time.sleep(.01)
            self.assertIn(words, session.entries[-1]["content"])
            self.assertEqual(examine.call_args.args, (self.python, None, 1))


class ContentsTest(Case):
    def setUp(self):
        super().setUp()
        self.digests = {"Lib/torch.dll": hashlib.sha256(self.library.read_bytes()).hexdigest()}
        (self.place / bundled_ai.DIGESTS).write_text(json.dumps(self.digests), encoding="utf-8")

    def test_changed_missing_and_unlisted_contents(self):
        self.assertEqual(bundled_ai.damage(self.place), "")
        size = self.library.stat().st_size
        self.library.write_bytes(b"\0" * size)
        self.assertEqual(bundled_ai.problem(self.place), "")  # 大きさでは分からない
        self.assertIn("torch.dll", bundled_ai.damage(self.place))
        self.library.unlink()
        self.assertIn("torch.dll", bundled_ai.damage(self.place))
        (self.place / bundled_ai.DIGESTS).write_text("{", encoding="utf-8")
        self.assertTrue(bundled_ai.damage(self.place))

    def test_a_file_in_use_does_not_condemn_the_bundle(self):
        library, read = self.library, Path.open

        def refuse(error):
            def opened(path, *args, **kwargs):
                if path == library:
                    raise error
                return read(path, *args, **kwargs)
            return mock.patch.object(Path, "open", opened)
        for number in (errno.EACCES, errno.EIO, errno.ENOMEM, errno.EMFILE, errno.EINVAL):  # 待てば読めることがある失敗
            with self.subTest(number=number), refuse(OSError(number, "x")):
                self.assertEqual(bundled_ai.damage(self.place), "")
        with refuse(FileNotFoundError(errno.ENOENT, "x")):
            self.assertIn("torch.dll", bundled_ai.damage(self.place))

    def test_cancelling_stops_the_comparison(self):
        with self.assertRaises(KeyboardInterrupt):
            bundled_ai.damage(self.place, mock.Mock(side_effect=KeyboardInterrupt))

    def test_the_setup_finds_contents_that_the_probe_does_not_read(self):
        self.library.write_bytes(b"\0" * self.library.stat().st_size)
        runner = Runner(gpu=False)
        fetch = mock.Mock(side_effect=SetupTest.fetched)
        setup = gpu_setup.GpuSetup(self.data, "req.txt", runner=runner, fetch=fetch, windows=True, bundle=bundled_ai.find())
        self.assertEqual(setup.run(), "ok")
        self.assertTrue(bundled_ai.marked_broken(self.place))
        self.assertEqual(ai_movie.managed_python(), (str(self.data / "cpu-1.4" / "Scripts" / "python.exe"), "cpu"))


class DialogTest(Case):
    def lead(self):
        dialog = gpu_setup.GpuSetupDialog(autostart=False)
        self.addCleanup(dialog.deleteLater)
        return dialog.lead.text()

    def test_the_words_match_what_the_setup_will_do(self):
        self.assertIn("NVIDIA の GPU 用の部品を入れます", self.lead())
        self.assertIn("10〜30 分", self.lead())
        for absent, blocked in ((True, ""), (False, "old_driver")):
            self.absent.return_value, self.blocked.return_value = absent, blocked
            text = self.lead()
            self.assertIn("動くかを確かめます", text)
            self.assertNotIn("GPU 用の部品を入れます", text)
            self.assertNotIn("10〜30 分", text)
        self.library.unlink()
        bundled_ai.forget()
        self.assertIn("CPU 用の環境を作ります", self.lead())


    def test_a_refused_gpu_ends_without_steps_that_did_not_run(self):
        runner = Runner(fail=(gpu_setup.CHECK,), says="AssertionError")
        setup = gpu_setup.GpuSetup(self.data, "req.txt", runner=runner, windows=True, bundle=bundled_ai.find())
        dialog = gpu_setup.GpuSetupDialog(setup=setup, autostart=False)
        self.addCleanup(dialog.deleteLater)
        dialog.setup = setup
        # スレッドを使わずに、同じ順で画面へ伝える
        self.assertEqual(setup.run(dialog._on_step, dialog.output.appendPlainText, dialog._on_progress, dialog._on_mode), "ok")
        dialog._finish("ok")
        shown = [(mark.text(), name.text()) for mark, name in zip(dialog.marks, dialog.names) if not name.isHidden()]
        self.assertEqual(shown, [("✓", "1. " + gpu_setup.STEPS[0][1]), ("✓", "2. " + dict(gpu_setup.steps("cpu"))["check"])])

    def run_in(self, setup):
        """スレッドを使わずに、同じ順で画面へ伝える。"""
        dialog = gpu_setup.GpuSetupDialog(setup=setup, autostart=False)
        self.addCleanup(dialog.deleteLater)
        dialog.setup = setup
        first = dialog.lead.text()
        self.assertEqual(setup.run(dialog._on_step, dialog.output.appendPlainText, dialog._on_progress, dialog._on_mode), "ok")
        dialog._finish("ok")
        return first, dialog.lead.text(), [name.text() for name in dialog.names if not name.isHidden()]

    def test_the_words_follow_when_the_bundle_turns_out_to_be_broken(self):
        self.spoil()
        runner = Runner(fail=("--target",), says="ImportError: No module named pip")
        setup = gpu_setup.GpuSetup(self.data, "req.txt", runner=runner, fetch=SetupTest.fetched, windows=True, bundle=bundled_ai.find())
        first, last, listed = self.run_in(setup)
        self.assertIn("だけ", first)
        self.assertEqual(len(listed), len(gpu_setup.STEPS))
        self.assertNotIn("だけ", last)
        self.assertNotIn("準備なしで使えます", last)
        self.assertIn("環境を作ります", last)
        self.assertIn("開いたままにしてください", last)

    def test_a_left_torch_is_told_as_a_check(self):
        former = self.ready("gpu-1.4")
        (self.data / "gpu-1.4" / "ready").unlink()
        put_torch(self.data / "gpu-1.4" / "Lib" / "site-packages")
        runner = Runner(fail=(f"{former} -c",), says="ModuleNotFoundError: No module named 'diffusers'")
        setup = gpu_setup.GpuSetup(self.data, "req.txt", runner=runner, windows=True, bundle=bundled_ai.find())
        first, last, listed = self.run_in(setup)
        self.assertIn("取得する物はありません", first)
        self.assertEqual(first, last)
        self.assertEqual(listed, ["1. " + gpu_setup.STEPS[0][1], "2. " + gpu_setup.STEPS[5][1]])

    def test_steps_that_will_be_skipped_are_not_listed(self):
        def listed(dialog):
            return [name.text() for name in dialog.names if not name.isHidden()]
        dialog = gpu_setup.GpuSetupDialog(autostart=False)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(listed(dialog), ["1. " + gpu_setup.STEPS[0][1], "2. " + gpu_setup.STEPS[3][1], "3. " + gpu_setup.STEPS[5][1]])
        place = self.beside(bundled_ai.GPU_INSTALLED)
        dialog = gpu_setup.GpuSetupDialog(autostart=False)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(listed(dialog), ["1. " + gpu_setup.STEPS[0][1], "2. " + gpu_setup.STEPS[5][1]])
        self.assertIn("取得する物はありません", dialog.lead.text())
        dialog._on_step(3)  # 入れてあった物が壊れていて、入れ直す
        self.assertEqual(len(listed(dialog)), 3)
        (place / bundled_ai.GPU_INSTALLED).unlink()
        self.absent.return_value = True
        dialog = gpu_setup.GpuSetupDialog(autostart=False)
        self.addCleanup(dialog.deleteLater)
        self.assertEqual(listed(dialog), ["1. " + gpu_setup.STEPS[0][1], "2. " + dict(gpu_setup.steps("cpu"))["check"]])
        dialog._on_mode("cpu")
        dialog._on_step(5)
        self.assertEqual(len(listed(dialog)), 2)
        dialog._on_step(1)  # 同梱の部品が動かず、環境を作る道に移った
        self.assertEqual(listed(dialog)[1], "2. " + gpu_setup.steps("cpu")[1][1])
        self.assertEqual(len(listed(dialog)), len(gpu_setup.STEPS))


class TrimTest(unittest.TestCase):
    """使わない物を外すときに、要る物を巻き込まないか。Windows は、名前の大文字と小文字を区別しない。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.place = Path(temp.name)
        self.enterContext(mock.patch.object(build_ai_python, "WINDOWS", True))

    def put(self, *names):
        for name in names:
            path = self.place / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")

    def windows_python(self):
        self.put(*(f"Lib/{name}.py" for name in sys.stdlib_module_names if name not in build_ai_python.UNUSED_STDLIB),
                 *(f"Lib/{name}/__init__.py" for name in build_ai_python.UNUSED_STDLIB if name != "_tkinter"),
                 "DLLs/_tkinter.pyd", "DLLs/tcl86t.dll", "DLLs/tk86t.dll", "DLLs/_ssl.pyd", "DLLs/sqlite3.dll", "tcl/tcl8.6/init.tcl",
                 "include/Python.h", "libs/python312.lib", "Scripts/pip.exe", "python.exe",
                 "Lib/site-packages/torch/__init__.py", "Lib/site-packages/torch/lib/torch_cpu.dll",
                 "Lib/site-packages/torch/lib/torch_cpu.lib", "Lib/site-packages/numpy/tests/test_a.py")

    def test_every_standard_module_stays_where_names_ignore_case(self):
        self.windows_python()
        real = Path.glob

        def ignoring_case(path, pattern, **_):
            return real(path, pattern, case_sensitive=False)
        before = build_ai_python.modules(self.place)
        with mock.patch.object(Path, "glob", ignoring_case):
            build_ai_python.trim(self.place)
        for name in sys.stdlib_module_names - set(build_ai_python.UNUSED_STDLIB):
            self.assertTrue((self.place / "Lib" / f"{name}.py").is_file(), name)
        for name in ("DLLs/_ssl.pyd", "DLLs/sqlite3.dll", "Lib/site-packages/torch/lib/torch_cpu.dll"):
            self.assertTrue((self.place / name).is_file(), name)
        for name in ("tcl", "Scripts", "DLLs/_tkinter.pyd", "DLLs/tcl86t.dll", "Lib/tkinter", "Lib/site-packages/numpy/tests",
                     "Lib/site-packages/torch/lib/torch_cpu.lib"):
            self.assertFalse((self.place / name).exists(), name)
        self.assertEqual(build_ai_python.lost(before, build_ai_python.modules(self.place)), [])

    def test_removing_a_needed_module_stops_the_build(self):
        self.windows_python()
        before = build_ai_python.modules(self.place)
        (self.place / "Lib" / "threading.py").unlink()
        (self.place / "Lib" / "site-packages" / "torch" / "__init__.py").unlink()
        self.assertEqual(build_ai_python.lost(before, build_ai_python.modules(self.place)), ["threading", "torch"])

    def test_a_cache_that_python_wrote_by_itself_is_made_again(self):
        """部品を入れる間に Python が書いた .pyc は、時刻で古さを決める。残すと、インストールした先で使われない。"""
        self.put("Lib/part.py", "Lib/site-packages/torch/__init__.py")
        source = self.place / "Lib" / "part.py"
        cache = Path(py_compile.compile(str(source)))
        self.assertEqual(build_ai_python.dated_caches(self.place), [cache])
        torch = self.place / "Lib" / "site-packages" / "torch" / "__pycache__" / "__init__.cpython-312.pyc"
        torch.parent.mkdir()
        torch.write_bytes(b"\0\0\0\0\1\0\0\0")
        with mock.patch.object(bundled_ai, "python_in", return_value=Path(sys.executable)):
            build_ai_python.compile_all(self.place)
        self.assertEqual(build_ai_python.dated_caches(self.place), [])

    def test_the_compilers_do_not_write_dated_caches_of_their_own(self):
        """並べて動く処理が、起動するときに読んだ標準の部品の .pyc を、時刻で決める形で書くと、作り直した物を上書きする。"""
        torch = self.place / "Lib" / "site-packages" / "torch" / "__pycache__" / "__init__.cpython-312.pyc"
        torch.parent.mkdir(parents=True)
        made = lambda *_, **__: torch.write_bytes(b"\0\0\0\0\1\0\0\0")
        with mock.patch.object(build_ai_python.subprocess, "run", side_effect=made) as run:
            build_ai_python.compile_all(self.place)
        self.assertEqual(run.call_args.kwargs["env"].get("PYTHONDONTWRITEBYTECODE"), "1")

    def test_a_cache_in_use_is_never_replaced(self):
        """Windows では、ほかの処理が読んでいるファイルを置き換えられない。並べて動く処理は、起動するときに標準の部品の
        .pyc を読むので、前の .pyc が残っていると、作り直しが、ときどき黙って失敗する。"""
        torch = "Lib/site-packages/torch/__pycache__/__init__.cpython-312.pyc"
        self.put("Lib/part.py", torch, "Lib/site-packages/only.pyc")  # 元のファイルの無い部品（only.pyc）は、消すと動かなくなる
        py_compile.compile(str(self.place / "Lib" / "part.py"))
        left = []

        def compiling(*_, **__):
            left.extend(path.name for path in self.place.rglob("*.pyc"))
            (self.place / torch).write_bytes(b"\0\0\0\0\1\0\0\0")
        with mock.patch.object(build_ai_python, "dated_caches", return_value=[]), \
                mock.patch.object(build_ai_python.subprocess, "run", side_effect=compiling):
            build_ai_python.compile_all(self.place)
        self.assertEqual(left, ["only.pyc"])

    def test_the_build_compares_what_was_removed_and_imports_what_remains(self):
        text = (ROOT / "tools" / "build_ai_python.py").read_text(encoding="utf-8")
        built = text[text.index("def build("):text.index("def main(")]
        self.assertLess(built.index("modules(work)"), built.index("trim(work)"))
        self.assertIn("lost(", built)

    def test_the_import_check_names_the_modules_it_could_not_read(self):
        done = subprocess.run([sys.executable, "-c", build_ai_python.STDLIB_CHECK, json.dumps(["json", "no_such_module"])],
                              capture_output=True, encoding="utf-8")
        self.assertEqual(json.loads(done.stdout), ["json"], done.stderr)


class CoverageTest(unittest.TestCase):
    """一式の中身や使い方を変えた PR で、一式の確認が動くか。動かないと、壊れたことがリリースの途中で初めて分かる。"""
    SOURCE = ROOT / "tools" / "build_ai_python.py"

    @staticmethod
    def imported(text):
        """（読み込む部品の先頭の名前, 読み込むこのリポジトリのファイル）"""
        tops, own = set(), set()
        for node in ast.walk(ast.parse(text)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                # from moviemaker import x と from moviemaker.x import y の、どちらの形も拾う
                names = [node.module or "", *(f"{node.module}.{alias.name}" for alias in node.names if node.module)]
            for name in names:
                parts = name.split(".")
                if parts[0] in ("moviemaker", "tools") and len(parts) > 1:
                    path = "/".join(parts[:2]) + ".py"
                    own.update({path} if (ROOT / path).is_file() else ())
                elif (ROOT / "moviemaker" / f"{parts[0]}.py").is_file():
                    own.add(f"moviemaker/{parts[0]}.py")
                elif parts[0] and parts[0] not in sys.stdlib_module_names | {"moviemaker", "tools"}:
                    tops.add(parts[0])
        return tops, own

    def test_every_file_that_decides_the_bundle_starts_the_check(self):
        workflow = (ROOT / ".github" / "workflows" / "ai-bundle-check.yml").read_text(encoding="utf-8")
        paths = set(re.findall(r"^ +- '([^']+)'$", workflow, re.M))
        own = self.imported(self.SOURCE.read_text(encoding="utf-8"))[1]
        self.assertIn("moviemaker/bundled_ai.py", own)
        self.assertLessEqual(own | {"requirements-ai.txt", "tools/build_ai_python.py"}, paths)
        # 版と DLL の一覧は、よく変わる画面のファイルから分けてある
        self.assertNotIn("moviemaker/gpu_setup.py", own)

    def test_the_setup_check_follows_the_shared_values(self):
        for name in ("ai-setup-check.yml", "full-check.yml"):
            self.assertIn("'moviemaker/ai_parts.py'", (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8"), name)

    def test_a_part_that_a_worker_starts_to_use_must_be_added_to_the_check(self):
        """worker を変えただけでは、重い確認は動かない。新しい部品を使い始めたら、確認の側を直さないと、ここで止まる。"""
        checked = self.imported(build_ai_python.CHECK)[0]
        for name in build_ai_python.WORKERS:
            tops, own = self.imported((ROOT / "moviemaker" / f"{name}.py").read_text(encoding="utf-8"))
            self.assertLessEqual(tops, checked, name)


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
        self.assertTrue(build_ai_python.PYTHON_VERSION.startswith(ai_parts.PYTHON + "."))

    def test_the_build_checks_the_parts_placed_beside_the_bundle(self):
        """GPU は CI に無い。入れ方と読ませ方だけは、Windows の本物の一式で確かめる。"""
        text = (ROOT / "tools" / "build_ai_python.py").read_text(encoding="utf-8")
        checked = text[text.index("def check("):text.index("def build(")]
        self.assertIn("ai_parts.beside_command(python, beside, ai_parts.CPU_TORCH)", checked)
        self.assertIn("PYTHONPATH=str(beside)", checked)

    def test_only_a_frozen_app_has_a_bundle(self):
        self.assertIsNone(bundled_ai.folder())
        with mock.patch.object(sys, "frozen", True, create=True), mock.patch.object(sys, "executable", str(Path("/app/MovieMaker.exe"))):
            self.assertEqual(bundled_ai.folder(), Path("/app") / bundled_ai.FOLDER)


if __name__ == "__main__":
    unittest.main()
