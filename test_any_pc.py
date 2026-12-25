"""GPU・補間・保存先・作業用のフォルダーのどれが使えない PC でも、AI 作画の動画ができて残ることの試験。

AI 用の部品は、大きさだけを持つ代役（test_ai_worker_e2e.STUBS）を使い、作成の処理は本物の子のプロセスで動かす。
書けない場所は、親がファイルになっているフォルダーと、長すぎる名前で作る（権限に頼ると、管理者で動く検査で通ってしまう）。
"""
import ast
import errno
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker import ai_movie, bundled_ai, cutting, getting_started, gpu_failure, pc_memory, save_location, story
from moviemaker.ai_movie import generate
from moviemaker.instruction import InstructionJob, Request
from moviemaker.media_check import require_decodable_video
from test_ai_worker_e2e import STUBS

# 代役の torch に、GPU の側の失敗の仕方を足す。どれも、GPU を隠されると（CPU では）うまく動く
FAILING = '''
import json as _json, os as _os, sys as _sys, time as _time
_gpu = _os.environ.get("CUDA_VISIBLE_DEVICES") != "-1"
_how = _os.environ.get("FAKE_GPU", "")
_part = _os.path.basename(_sys.argv[0])
with open(_os.environ["FAKE_LOG"], "a", encoding="utf8") as _f:
    _f.write(_json.dumps({"torch": "gpu" if _gpu else "cpu"}) + "\\n")
if _gpu and _how == "dll":
    raise ImportError("DLL load failed while importing _C")
if _gpu and _how == "import":
    _time.sleep(600)
_Cuda.is_available = staticmethod(lambda: _gpu)
'''
FAILING_PIPE = '''
_plain_load, _plain_call = _Base.from_pretrained.__func__, _Base.__call__
def _on_gpu():
    return os.environ.get("CUDA_VISIBLE_DEVICES") != "-1"
def _load(cls, model, **kw):
    if _on_gpu() and os.environ.get("FAKE_GPU") == "oom":
        import torch
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
    return _plain_load(cls, model, **kw)
def _call(self, **kw):
    how = os.environ.get("FAKE_GPU") if _on_gpu() else ""
    made = _plain_call(self, **kw)
    if how == "crash":
        os._exit(-1073741819 if os.name == "nt" else 139)
    if how == "stuck":
        import time
        time.sleep(600)
    if how == "black":
        from PIL import Image
        black = [Image.new("RGB", image.size) for image in made.images]
        return SimpleNamespace(frames=[black], images=black)
    return made
_Base.from_pretrained, _Base.__call__ = classmethod(_load), _call
'''


class Case(unittest.TestCase):
    def setUp(self):
        for patcher in (patch("moviemaker.net_route.ask", return_value=[]), patch.dict(os.environ), patch.object(tempfile, "tempdir", None),
                        patch.dict(pc_memory._kept, clear=True), patch("moviemaker.debuglog.write")):
            started = patcher.start()
            self.addCleanup(patcher.stop)
        self.written = started
        self.root = Path(tempfile.mkdtemp(prefix="mm 作業 ")).resolve()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.local = self.root / "local"
        os.environ["LOCALAPPDATA"] = str(self.local)
        # Windows では、作りかけのファイルの記録が LOCALAPPDATA に入る。残った物を数える試験に混ざらない所に置く
        logs = tempfile.TemporaryDirectory()
        self.addCleanup(logs.cleanup)
        os.environ["MOVIEMAKER_LOG_DIR"] = logs.name
        ai_movie.forget_rife_failure()
        self.addCleanup(ai_movie.forget_rife_failure)
        self.stages = []

    def stage(self, *said):
        self.stages.append(said)

    def said(self, text):
        return [detail for _, detail in self.stages if text in str(detail)]

    def blocked(self):
        """どの PC でも書けない場所。親がフォルダーでなく、ファイルになっている。"""
        (self.root / "ファイル").write_bytes(b"x")
        return self.root / "ファイル" / "動画"


class GpuFailureTest(Case):
    def setUp(self):
        super().setUp()
        self.stubs = stubs = self.root / "stubs"
        for name, text in {**STUBS, "torch/__init__.py": STUBS["torch/__init__.py"] + FAILING,
                           "diffusers/__init__.py": STUBS["diffusers/__init__.py"] + FAILING_PIPE}.items():
            path = stubs / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf8")
        rife = self.root / "rife.onnx"
        rife.write_bytes(b"FAKE-RIFE")
        self.log = self.root / "log.jsonl"
        turbo = self.root / "turbo"
        turbo.mkdir()
        os.environ.update(MOVIEMAKER_AI_PYTHON=sys.executable, PYTHONPATH=str(stubs), FAKE_HUB=str(self.root / "hub"),
                          FAKE_LOG=str(self.log), MOVIEMAKER_RIFE=str(rife), MOVIEMAKER_TURBO=str(turbo))
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        for name, value in (("torch_build", "cuda"),):
            patcher = patch.object(getting_started, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.card = "NVIDIA GeForce GTX 1050, 555.10"
        self.free = 1200
        self.drawing = None  # 絵を描き終えたときまでの記録
        for name, answer in (("installed", lambda: self.card), ("free_memory", lambda: self.free)):
            patcher = patch.object(gpu_failure, name, side_effect=answer)
            patcher.start()
            self.addCleanup(patcher.stop)

    def make(self, name="a", **fields):
        out = self.root / f"{name}.mp4"
        req = Request(fields.pop("prompt", "a red ball"), None, 1, 24, str(out), size=(640, 360), engine="turbo", **fields)
        self.log.write_text("", encoding="utf8")
        self.drawing = None
        move = ai_movie.move_picture

        def drawn(*args):
            self.drawing = self.log.read_text(encoding="utf8")
            move(*args)
        with patch.object(ai_movie, "move_picture", drawn):
            generate(req, out, lambda: None, self.stage)
        require_decodable_video(out)

    def tried(self):
        """絵を描くために torch を読み込んだ順。絵を動かす処理は、いつも CPU で動くので数えない。"""
        log = self.log.read_text(encoding="utf8") if self.drawing is None else self.drawing
        lines = [json.loads(line) for line in log.splitlines()]
        return [line["torch"] for line in lines if "torch" in line]

    def test_every_failure_of_the_gpu_ends_with_a_video_and_is_remembered(self):
        for how in ("oom", "black", "dll", "crash"):
            with self.subTest(how):
                os.environ["FAKE_GPU"] = how
                self.make(how)
                self.assertEqual(self.tried(), ["gpu", "cpu"])
                self.assertTrue(self.said(ai_movie.GPU_RETRY))
                self.make(how + "2")
                self.assertEqual(self.tried(), ["cpu"], "2 回目も GPU を試しました")
                self.assertTrue(self.said(ai_movie.GPU_KNOWN))
                gpu_failure.forget()
                self.stages.clear()

    def test_a_gpu_that_never_answers_is_given_up(self):
        for how in ("stuck", "import"):  # 描いている間と、GPU の部品を読み込んでいる間
            for fetched in (True, False):  # モデルの場所が分かっているかで、見切り方を変えない
                with self.subTest(how, fetched=fetched), patch.object(ai_movie, "GPU_SILENCE", 1.5):
                    os.environ["FAKE_GPU"] = how
                    if fetched:
                        os.environ["MOVIEMAKER_TURBO"] = str(self.root / "turbo")
                    else:
                        del os.environ["MOVIEMAKER_TURBO"]
                    self.make(f"{how}{fetched}")
                    self.assertEqual(self.tried(), ["gpu", "cpu"])
                    gpu_failure.forget()

    def test_a_slow_download_is_not_taken_for_a_silent_gpu(self):
        del os.environ["MOVIEMAKER_TURBO"]
        path = self.stubs / "huggingface_hub.py"
        path.write_text(path.read_text(encoding="utf8") + """
_plain = snapshot_download
def snapshot_download(repo, allow_patterns=None, local_files_only=False, **kw):
    if local_files_only:
        raise FileNotFoundError(repo)
    import time
    time.sleep(4)
    return _plain(repo, allow_patterns=allow_patterns, **kw)
""", encoding="utf8")
        with patch.object(ai_movie, "GPU_SILENCE", 2.):
            self.make()
        self.assertEqual(self.tried(), ["gpu"])
        self.assertFalse([said for said in self.stages if "fetching" in said])  # 画面には出さない

    def test_a_working_gpu_is_used_once_and_nothing_is_remembered(self):
        self.make()
        self.assertEqual(self.tried(), ["gpu"])
        self.assertFalse(list(self.local.rglob("*.json")) if self.local.exists() else [])

    def test_a_new_driver_or_a_new_setup_tries_the_gpu_again(self):
        os.environ["FAKE_GPU"] = "oom"
        self.make()
        os.environ["FAKE_GPU"] = ""
        self.card = ""  # 答えが無いだけでは、変わったと見なさない
        self.make("b")
        self.assertEqual(self.tried(), ["cpu"])
        pc_memory._kept.clear()  # アプリを開き直しても覚えている
        self.make("c")
        self.assertEqual(self.tried(), ["cpu"])
        self.card = "NVIDIA GeForce GTX 1050, 560.00"
        self.make("d")
        self.assertEqual(self.tried(), ["gpu"])

    def test_another_torch_in_a_python_of_the_user_tries_the_gpu_again(self):
        """自分で指定した Python には、準備済みの印が無い。入っている部品で見分ける。"""
        os.environ["FAKE_GPU"] = "oom"
        info = self.stubs / "torch-2.8.0+cpu.dist-info"
        info.mkdir()
        self.make()
        pc_memory._kept.clear()
        self.make("b")
        self.assertEqual(self.tried(), ["cpu"])  # 入れ替えていなければ、覚えたまま
        os.environ["FAKE_GPU"] = ""
        info.rename(self.stubs / "torch-2.8.0+cu128.dist-info")
        self.make("c")
        self.assertEqual(self.tried(), ["gpu"])

    def test_the_parts_are_found_where_windows_puts_them(self):
        """venv、普通に入れた Python、管理者でない利用者の pip、Microsoft Store の Python の、どの置き場でも見分ける。"""
        os.environ["APPDATA"], os.environ["PYTHONPATH"] = str(self.root / "roaming"), ""
        for python, site in (("env/Scripts/python.exe", "env/Lib/site-packages"), ("py/python.exe", "py/Lib/site-packages"),
                             ("py2/python.exe", "roaming/Python/Python312/site-packages"),
                             ("store/python.exe", "local/Packages/PythonSoftwareFoundation.Python.3.12_x/LocalCache/local-packages/Python312/site-packages")):
            with self.subTest(site):
                python, site = self.root / python, self.root / site
                python.parent.mkdir(parents=True, exist_ok=True)
                python.write_bytes(b"")
                self.assertEqual(pc_memory.environment(python), [str(python), 0])
                (site / "torch").mkdir(parents=True)
                (site / "torch" / "__init__.py").write_text("", encoding="utf-8")
                before = pc_memory.environment(python)
                self.assertNotEqual(before[1], 0)
                self.assertEqual(pc_memory.environment(python), before)
                (site / "torch-2.9.0+cu128.dist-info").mkdir()
                self.assertNotEqual(pc_memory.environment(python), before)
                shutil.rmtree(site)

    def test_a_python_whose_parts_cannot_be_found_is_remembered_only_until_the_app_is_closed(self):
        """部品の置き場が分からないと、入れ替えたことにも気付けない。"""
        os.environ["APPDATA"], os.environ["PYTHONPATH"] = str(self.root / "roaming"), ""
        python = self.root / "nowhere" / "python.exe"
        gpu_failure.remember(python, {"gpu": self.card, "free": self.free})
        self.assertTrue(gpu_failure.known(python))
        pc_memory._kept.clear()
        self.assertFalse(gpu_failure.known(python))

    def test_the_gpu_is_tried_again_when_another_app_let_its_memory_go(self):
        os.environ["FAKE_GPU"] = "oom"
        real = ai_movie.run_on_cpu

        def closed_meanwhile(*args):  # CPU で描いている間に、ゲームを閉じた
            if args[-1]["engine"] == "turbo":
                self.free = 3600
            return real(*args)
        with patch.object(ai_movie, "run_on_cpu", closed_meanwhile):
            self.make()
        os.environ["FAKE_GPU"] = ""
        self.free = 1300  # 画面の描画だけの増減では、試し直さない
        self.make("b")
        self.assertEqual(self.tried(), ["cpu"])
        self.free = 3600
        self.make("c")
        self.assertEqual(self.tried(), ["gpu"])
        self.free = 1200  # GPU でできたので、前の失敗は忘れている
        self.make("d")
        self.assertEqual(self.tried(), ["gpu"])
        self.assertIn("ほかのアプリを閉じる", ai_movie.GPU_KNOWN)

    def test_a_gpu_that_tells_nothing_is_remembered_only_until_the_app_is_closed(self):
        os.environ["FAKE_GPU"] = "oom"
        self.free = None
        self.make()
        self.make("b")
        self.assertEqual(self.tried(), ["cpu"])
        pc_memory._kept.clear()
        self.make("c")
        self.assertEqual(self.tried(), ["gpu", "cpu"])

    def test_stopping_does_not_start_the_cpu(self):
        os.environ["FAKE_GPU"] = "stuck"

        def check():
            if self.said("下絵を描いています"):
                raise InterruptedError("中止")
        with self.assertRaises(InterruptedError):
            generate(Request("a ball", None, 1, 24, "", size=(640, 360), engine="turbo"), self.root / "x.mp4", check, self.stage)
        self.assertEqual(self.tried(), ["gpu"])

    def test_a_failure_on_the_cpu_too_is_told_and_blames_no_gpu(self):
        with patch.object(ai_movie, "_run_once", side_effect=lambda args, folder, env, check, stage, config=None, ways=None: (
                self.fail_once(config))), self.assertRaisesRegex(RuntimeError, "CPU の失敗"):
            ai_movie.run_drawing(self.root, lambda: None, self.stage, dict(engine="turbo"))
        self.assertFalse(gpu_failure.known(sys.executable))

    @staticmethod
    def fail_once(config):
        raise ai_movie.GpuFailed("GPU の失敗") if config.get("trial") else RuntimeError("CPU の失敗")

    def test_a_model_that_cannot_be_reached_is_not_asked_for_twice(self):
        os.environ["FAKE_GPU"] = ""
        (self.root / "stubs" / "diffusers" / "__init__.py").write_text(
            "class ConnectionError(Exception): pass\nraise ConnectionError('Max retries exceeded')\n", encoding="utf8")
        with self.assertRaisesRegex(RuntimeError, "インターネット"):
            self.make()
        self.assertEqual(self.tried(), ["gpu"])

    def test_drawings_from_a_reference_are_made_on_the_cpu_too(self):
        from PIL import Image
        art = self.root / "絵.png"
        Image.new("RGB", (64, 64), "red").save(art)
        calls = []

        def run(args, folder, check, stage, config=None):
            calls.append((config["provider"], config.get("trial"), config.get("cpu")))
            if config.get("trial"):
                raise ai_movie.GpuFailed("GPU")
            for i in range(6 if config["provider"] == "openai_full" else 4):
                (Path(folder) / f"key{i}.png").write_bytes(b"x")
            (Path(folder) / "request.json").write_text("{}")
        canvas = next(iter(story.CANVASES))
        with patch.object(ai_movie, "run_process", run), patch.object(story, "run_process", run):
            self.assertEqual(len(story.generate_drawings(str(art), "歩く", "local", canvas, 1, self.root, lambda: None, lambda _: None)), 4)
            self.assertEqual(calls, [("local", True, None), ("local", None, True)])
            calls.clear()  # 料金のかかる依頼は、失敗しても送り直さない
            story.generate_drawings(str(art), "歩く", "openai", canvas, 1, self.root, lambda: None, lambda _: None)
            self.assertEqual([call[0] for call in calls], ["openai"])


class PythonChoiceTest(Case):
    """印だけが残った、動かない GPU 用の環境があっても、同梱の CPU 用で動く。"""

    def setUp(self):
        super().setUp()
        for name in ("MOVIEMAKER_AI_PYTHON",):
            os.environ.pop(name, None)
        env = self.local / "MovieMaker" / "gpu-1.4"
        self.gpu = env / "Scripts" / "python.exe"
        self.gpu.parent.mkdir(parents=True)
        self.gpu.write_bytes(b"")
        (env / "ready").write_text("ok")
        self.bundle = str(self.root / "ai-python" / "python.exe")
        patcher = patch.object(bundled_ai, "find", side_effect=lambda: self.bundle)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_with(self, broken=()):
        calls = []

        def once(args, folder, env, check, stage, config=None, ways=None):
            if config:
                calls.append((config["engine"], args[0], env.get("CUDA_VISIBLE_DEVICES")))
                if args[0] in broken:
                    if args[0] == self.bundle:
                        self.bundle = None
                    raise (ai_movie.GpuFailed if config.get("trial") else RuntimeError)("動きません")
        with patch.object(ai_movie, "_run_once", once):
            yield calls

    def test_work_without_the_gpu_never_touches_the_gpu_environment(self):
        self.assertEqual(ai_movie.ai_python(), str(self.gpu))
        self.assertEqual(ai_movie.ai_python(gpu=False), self.bundle)
        for calls in self.run_with():
            self.assertTrue(ai_movie.rife_ready(self.root, lambda: None, self.stage, optional=True))
            self.assertEqual(calls, [("rife_check", self.bundle, "-1")])

    def test_a_gpu_environment_that_only_has_its_mark_falls_back_to_the_bundle(self):
        bundle = self.bundle
        with patch.object(gpu_failure, "installed", return_value=""):
            for calls in self.run_with(broken=(str(self.gpu),)):
                ai_movie.run_drawing(self.root, lambda: None, self.stage, dict(engine="turbo"))
                ai_movie.run_drawing(self.root, lambda: None, self.stage, dict(engine="turbo"))
                self.assertEqual(calls, [("turbo", str(self.gpu), None), ("turbo", bundle, "-1"), ("turbo", bundle, "-1")])
                # 「AI の準備」をやり直すと、もう一度 GPU から始める
                os.utime(self.gpu.parent.parent / "ready", (1, 1))
                self.assertFalse(gpu_failure.known(str(self.gpu)))

    def test_the_real_launch_of_a_broken_environment_is_noticed(self):
        with patch.object(ai_movie.subprocess, "Popen", side_effect=OSError(errno.ENOEXEC, "Exec format error")), \
                self.assertRaises(ai_movie.GpuFailed):
            ai_movie.run_process([str(self.gpu)], self.root, lambda: None, self.stage, dict(engine="turbo", trial=True))

    def test_a_broken_bundle_hands_over_to_the_other_environment(self):
        bundle = self.bundle
        for calls in self.run_with(broken=(bundle,)):
            ai_movie.run_on_cpu(self.root, lambda: None, self.stage, dict(engine="rife"))
            self.assertEqual([python for _, python, _ in calls], [bundle, str(self.gpu)])


class GpuAnswerTest(unittest.TestCase):
    def test_the_answers_of_the_driver_are_read(self):
        for text, free in (("1234\n", 1234), ("1000\n500\n", 1500), ("[N/A]\n", None), ("", None)):
            with self.subTest(text), patch.object(gpu_failure.video_preflight, "_driver_tool", return_value="nvidia-smi"), \
                    patch.object(gpu_failure.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=text)):
                self.assertEqual(gpu_failure.free_memory(), free)


class AdviceTest(unittest.TestCase):
    def test_a_crash_without_a_gpu_does_not_ask_for_a_new_driver(self):
        for code in (0xC0000005, -11):
            self.assertIn("ドライバー", ai_movie.crash_message(code, ""))
            self.assertNotIn("GPU", ai_movie.crash_message(code, "", gpu=False))


class InterpolationTest(Case):
    """描き終えた絵は、あとの処理が失敗しても捨てない。"""

    def make(self, fault, engine="wan", **fields):
        from moviemaker.pngcodec import write_png
        out = self.root / "a.mp4"
        out.unlink(missing_ok=True)
        size = (128, 72)
        self.commands = []

        def run(args, folder, check, stage, config=None):
            if config is None:
                self.commands.append(args)
                return real(args, folder, check, stage)
            if config["engine"] == fault[0]:
                return fault[1](Path(folder), config)
            if config["engine"] in ("turbo", "wan", "rife", "parallax"):
                w, h = size
                for i in range(config.get("count") or len(config["path"])):
                    write_png(str(Path(folder) / f"{i:04d}.png"), w, h, bytes([200, 40, 40]) * (w * h))
        real = ai_movie.run_process
        req = Request("海", None, 1, 24, str(out), size=size, engine=engine, **fields)
        with patch.object(ai_movie, "run_process", run):
            poster = generate(req, out, lambda: None, self.stage)
        require_decodable_video(out)
        self.assertEqual((poster.width, poster.height), size)
        self.assertGreater(poster.data[0], 150)

    @staticmethod
    def failing(exc, frames=0):
        def fault(folder, config):
            for i in range(frames):
                (folder / f"{i:04d}.png").write_bytes("途中まで".encode())
            if exc:
                raise exc
        return fault

    def test_any_failure_of_the_interpolation_ends_with_blended_pictures(self):
        for exc, frames in ((RuntimeError("中割りに失敗しました。"), 5), (RuntimeError("メモリーが足りず"), 0),
                            (OSError(errno.ENOSPC, "No space left on device"), 3), (None, 7)):
            with self.subTest(exc=exc):
                ai_movie.forget_rife_failure()
                self.make(("rife", self.failing(exc, frames)))
                self.assertTrue(self.said(ai_movie.RIFE_STOPPED_KEPT))
                self.assertIn("framerate=fps=24", " ".join(self.commands[-1]))
        # 補間が止まった原因が同梱の一式の壊れで、ほかに AI 用の Python が無くなっても、絵は仕上げる
        for engine in ("wan",):
            with self.subTest(engine), patch.object(ai_movie, "ai_python", side_effect=RuntimeError(ai_movie.NO_AI_PYTHON)), \
                    patch.object(ai_movie, "rife_ready", return_value=True), \
                    patch.object(ai_movie, "run_drawing", lambda folder, check, stage, config: ai_movie.run_process([], folder, check, stage, config)), \
                    patch.object(ai_movie, "run_on_cpu", side_effect=RuntimeError(bundled_ai.BROKEN)):
                ai_movie.forget_rife_failure()
                # 作画までは Python があり、補間の間に使えなくなる
                ai_movie.ai_python.side_effect = [sys.executable, *[RuntimeError(ai_movie.NO_AI_PYTHON)] * 9]
                self.make(("", None), engine=engine)
                self.assertFalse(ai_movie.rife_keeps_stopping())
        self.assertIn(ai_movie.RIFE_STOPPED, ai_movie.BLEND_NOTICES)  # 短編は、補間で作った場面と分けて保存する

    def test_a_broken_model_does_not_stop_work_that_can_go_on_without_it(self):
        def ready(fault):
            def run(args, folder, check, stage, config=None):
                fault(folder, config)
            with patch.object(ai_movie, "run_process", run):
                return ai_movie.rife_ready(self.root, lambda: None, self.stage, optional=True)
        self.assertFalse(ready(self.failing(RuntimeError("RIFE 4.22 Lite のモデルが一致しません。"))))
        self.assertTrue(self.said(ai_movie.RIFE_STOPPED))
        self.assertFalse(ready(self.failing(AssertionError("すぐに確認し直しました"))))
        self.assertTrue(self.said(ai_movie.RIFE_STOPPED_AGAIN))
        # AI 作画は、補間モデルを確かめもしない
        self.make(("rife_check", self.failing(AssertionError("確認しました"))), engine="turbo")

    def test_long_work_of_a_video_model_is_kept_without_drawing_it_again(self):
        self.make(("rife", self.failing(RuntimeError("x"))), engine="wan")
        self.assertTrue(self.said(ai_movie.RIFE_STOPPED_KEPT))
        # 短編がこの知らせで場面を作り直すと、何時間もかかる作成を繰り返す
        self.assertNotIn(ai_movie.RIFE_STOPPED_KEPT, ai_movie.BLEND_NOTICES)

    def scene(self, **faults):
        """短編の 1 場面を、いまの補間の状態で作る。faults は、途中で止まる処理。"""
        self.engines, self.progress = [], []
        shot = story.Shot("海", seconds=1)
        from moviemaker.pngcodec import write_png
        real = ai_movie.run_process

        def run(args, folder, check, stage, config=None):
            if config is None:
                return real(args, folder, check, stage)
            self.engines.append(config["engine"])
            if config["engine"] in faults:
                raise faults[config["engine"]]
            w, h = config.get("output") or config.get("size") or (0, 0)
            for i in range(config.get("count") or len(config.get("path", ()))):
                write_png(str(Path(folder) / f"{i:04d}.png"), w, h, bytes([200, 40, 40]) * (w * h))
        with patch.object(ai_movie, "run_process", run), patch.dict(story.CANVASES, {"横 16:9": ((128, 72), "横 1920 × 1080")}):
            return story.visual(story.Story("海", (shot,)), shot, self.root, lambda: None, self.progress.append)

    def blended_scene(self):
        """前の版が、補間モデルを使えずに、絵の重ね合わせで作った場面を置く。"""
        made = self.scene()
        old = story.blended_path(made)
        made.replace(old)
        self.make(("rife", self.failing(RuntimeError("中割りに失敗しました。"))))  # この PC では、いまも補間が止まる
        return old

    def later(self):
        """少し前の失敗を覚えている時間が過ぎた。"""
        ai_movie._rife_failed_at = None

    def test_an_old_blended_scene_is_drawn_again_even_while_the_interpolation_stops(self):
        """今の AI 作画は補間を使わない。補間が止まる PC でも、補間モデルを確かめずに作り直せる。"""
        old = self.blended_scene()
        self.assertTrue(story.is_blended(old))
        made = self.scene()
        self.assertFalse(story.is_blended(made))
        self.assertEqual(self.engines, ["turbo", "parallax"])
        self.assertEqual(self.progress[0], story.BLEND_REMAKE)
        self.assertEqual(self.scene(), made)
        self.assertEqual(self.engines, [], "作り直した映像があれば、もう作りません。")

    def test_the_scene_is_drawn_again_once_the_interpolation_worked(self):
        for how in ("別の動画", "新しい版"):
            with self.subTest(how):
                shutil.rmtree(self.root / "素材", ignore_errors=True)
                self.blended_scene()
                self.later()
                if how == "別の動画":
                    self.make(("なし", None))
                    self.assertFalse(story.is_blended(self.scene()))
                else:
                    with patch.object(ai_movie, "__version__", "9.9.9"):
                        self.assertFalse(story.is_blended(self.scene()))
                self.assertIn(story.BLEND_REMAKE, self.progress)

    def test_the_color_fix_is_skipped_when_it_fails(self):
        self.make(("lighting", self.failing(RuntimeError("x"))), stabilize=True, density=4)
        self.assertTrue(self.said(ai_movie.LIGHTING_SKIPPED))

    def test_the_color_fix_leaves_the_pictures_alone_until_all_are_ready(self):
        from PIL import Image
        from moviemaker import lighting
        for i in range(3):
            Image.new("RGB", (64, 64), (100 + 20 * i, 90, 80)).save(self.root / f"{i:04d}.png")
        before = [(self.root / f"{i:04d}.png").read_bytes() for i in range(3)]
        real, saved = Image.Image.save, []

        def save(image, path, **options):
            saved.append(path)
            if len(saved) == 2:
                raise OSError(errno.ENOSPC, "No space left on device")
            return real(image, path, **options)
        with patch.object(Image.Image, "save", save), self.assertRaises(OSError):
            lighting.stabilize(self.root, 3, lambda *_: None)
        self.assertEqual([(self.root / f"{i:04d}.png").read_bytes() for i in range(3)], before)
        lighting.stabilize(self.root, 3, lambda *_: None)
        self.assertNotEqual((self.root / "0000.png").read_bytes(), before[0])
        self.assertEqual(len(list(self.root.glob("*.png"))), 3)

    def test_stopping_during_the_interpolation_still_stops(self):
        def stopped(folder, config):
            raise InterruptedError("中止")
        with self.assertRaises(InterruptedError):
            self.make(("rife", stopped))


class SavingTest(Case):
    def spare(self):
        return self.local / "MovieMaker" / "videos"

    def make(self, path, build=None, **options):
        self.built = 0

        def write(tmp):
            self.built += 1
            Path(tmp).write_bytes(b"MOVIE")
        return Path(save_location.save_video(path, build or write, **options))

    def test_a_writable_place_is_used_as_asked(self):
        path = self.root / "動画.mp4"
        self.assertEqual(self.make(path), path)
        self.assertEqual(path.read_bytes(), b"MOVIE")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["動画.mp4"])
        self.assertEqual(save_location.moved_note(path, path), "")

    def test_places_that_cannot_be_written_keep_the_video_elsewhere(self):
        for asked in (self.blocked() / "海.mp4", self.root / ("長" * 300 + ".mp4"), self.root / ("a" * 300 + ".mp4")):
            with self.subTest(asked.name[:9]):
                kept = self.make(asked)
                self.assertEqual((kept.parent, kept.read_bytes(), self.built), (self.spare(), b"MOVIE", 1))
                self.assertLess(len(kept.name), 80)
                self.assertIn(str(kept), save_location.moved_note(asked, kept))
        self.assertEqual(len(list(self.spare().iterdir())), 3)  # 同じ名前でも、前の動画を上書きしない

    def test_a_place_lost_while_making_keeps_the_video_and_makes_it_once(self):
        folder = self.root / "外付け"
        folder.mkdir()

        def publish(tmp, destination):
            if Path(destination).parent != folder:
                return os.replace(tmp, destination)
            shutil.rmtree(folder)
            raise PermissionError(errno.EACCES, "Permission denied")
        kept = self.make(folder / "海.mp4", publish=publish)
        self.assertEqual((kept.parent, kept.read_bytes(), self.built), (self.spare(), b"MOVIE", 1))

    def test_a_file_held_for_a_moment_does_not_move_the_video(self):
        path, tries = self.root / "海.mp4", []

        def publish(tmp, destination):
            tries.append(1)
            if len(tries) < 2:
                raise PermissionError(errno.EACCES, "使用中")
            os.replace(tmp, destination)
        with patch.object(save_location, "PAUSE", 0):
            self.assertEqual(self.make(path, publish=publish), path)

    def test_stopping_and_an_existing_name_are_passed_on(self):
        for exc in (InterruptedError("中止"), FileExistsError("同名")):
            def publish(tmp, destination):
                raise exc
            with self.subTest(exc), self.assertRaises(type(exc)):
                self.make(self.root / "a.mp4", publish=publish)
        self.assertFalse(self.spare().exists())

    def test_a_place_that_fills_up_while_writing_keeps_the_video_elsewhere(self):
        """作りかけのファイルを消すと空きが戻るので、失敗のあとに調べても、満杯だったとは分からない。"""
        folder = self.root / "小さい"
        folder.mkdir()
        for reason in (ValueError("av_interleaved_write_frame(): No space left on device"), OSError(errno.ENOSPC, "No space left on device"),
                       "続き"):
            with self.subTest(reason=reason):
                full = [folder]

                def write(tmp):
                    if Path(tmp).parent in full:
                        if reason != "続き":
                            raise reason
                        try:  # ffmpeg の理由を書く所も満杯だったとき（cutting.run_ffmpeg）
                            raise OSError(errno.ENOSPC, "No space left on device")
                        except OSError as exc:
                            raise ValueError("空きがありません。") from exc
                    Path(tmp).write_bytes(b"MOVIE")
                kept = self.make(folder / "海.mp4", write, again=True)
                self.assertEqual((kept.parent, kept.read_bytes()), (self.spare(), b"MOVIE"))
                other = self.root / "ほかの場所"  # 1 つ目の代わりの場所も満杯なら、次へ進む
                full.append(self.spare())
                with patch.object(save_location, "spare_folders", return_value=[self.spare(), other]):
                    self.assertEqual(self.make(folder / "海.mp4", write, again=True).parent, other)
                shutil.rmtree(other)
                self.assertEqual(list(folder.iterdir()), [])

    def test_a_preview_is_not_left_in_another_place(self):
        def write(tmp):
            raise ValueError("No space left on device")
        with self.assertRaises(ValueError):
            self.make(self.root / "preview.mp4", write, again=True, elsewhere=False)
        with self.assertRaises(ValueError):
            self.make(self.blocked() / "preview.mp4", elsewhere=False)
        self.assertFalse(self.spare().exists())

    def test_stopping_is_kept_while_the_video_goes_to_another_place(self):
        folder = self.root / "同期"
        folder.mkdir()
        out = folder / "海.mp4"
        job = InstructionJob(Request("赤いボール", None, 1, 8, str(out)), None)
        results, answers = [], []
        job.outcome.connect(lambda *args: results.append(args))
        real = save_location.atomic_output

        def write(path, build, suffix, *, publish=None):
            if Path(path).parent == folder:
                raise PermissionError(errno.EACCES, "Permission denied")
            answers.append(job.stop())  # 代わりの場所へ写す直前に「中止」を押した
            return real(path, build, suffix, publish=publish)
        with patch.object(save_location, "atomic_output", write), patch.object(save_location, "PAUSE", 0):
            job.run()
        self.assertEqual((answers, results), ([True], [("", "", True)]))
        self.assertEqual(list(self.spare().iterdir()), [])

    def test_stopping_while_copying_is_kept_by_every_way_of_making(self):
        from moviemaker import omni
        from moviemaker.motion_plan import MotionPlan
        art = self.root / "絵.png"
        art.write_bytes(b"ART")
        from hashlib import sha256
        plan = MotionPlan(sha256(b"ART").hexdigest(), (1, 1, 1, 1), 0, False, 3)
        canvas = next(iter(story.CANVASES))
        movie = cutting.Movie((cutting.Clip(str(art), 1000, 1000),) * 2)
        out = self.root / "a.mp4"
        ways = {
            "待機": lambda check: plan.render(art, out, check, lambda _: None),
            "原画": lambda check: story.correct_motion([], 1, canvas, out, False, check, lambda _: None),
            "Wan": lambda check: story.wan_idle_take(art, "歩く", 1, 1, (512, 768), out, check, lambda _: None),
            "Google": lambda check: omni.render(b"\x89PNG\r\n\x1a\n", "歩く", 3, "9:16", out, check, lambda _: None),
            "続き": lambda check: cutting.continue_movie(movie, 0, out, False, "歩く", 1, "vace_cpu", lambda _: None, lambda: bool(self.stopped)),
        }
        real = shutil.copyfile
        for name, way in ways.items():
            self.stopped = []

            def copy(source, target):
                self.stopped.append(1)  # 写している間に「中止」を押した
                return real(source, target)

            def check():
                if self.stopped:
                    raise InterruptedError("中止")

            def generate(req, tmp, *args, **options):
                Path(tmp).write_bytes(b"MOVIE")

            def cut(args, cancelled):
                for i in range(1, 6):
                    Path(args[-1] % i).write_bytes(b"x")
            with self.subTest(name), patch.object(save_location.shutil, "copyfile", copy), patch.object(story, "generate", generate), \
                    patch.object(ai_movie, "generate", generate), patch.object(story, "require_decodable_video"), \
                    patch.object(cutting, "require_decodable_video"), patch.object(omni, "require_decodable_video"), \
                    patch.object(cutting, "run_ffmpeg", cut), patch.object(cutting, "reading", return_value=([], "null", 0)), \
                    patch.object(cutting, "source_color", return_value=""), \
                    patch.object(omni, "output_video", return_value=b"MOVIE"), patch.object(omni.json, "load"), \
                    patch.object(omni.urllib.request, "build_opener"), patch.dict(os.environ, GEMINI_API_KEY="x"):
                with self.assertRaises(InterruptedError):
                    way(check)
                self.assertTrue(self.stopped)
                self.assertEqual(sorted(path.name for path in self.root.iterdir()), ["絵.png"])

    def test_an_idle_asked_from_any_window_is_kept_elsewhere(self):
        """動作設定は動画より先に書くので、短編の画面と制作チャットから頼んでも、設定の所で止まらない。"""
        from hashlib import sha256
        from moviemaker.motion_plan import MotionPlan
        art = self.root / "絵.png"
        art.write_bytes(b"ART")
        plan = MotionPlan(sha256(b"ART").hexdigest(), (1, 1, 1, 1), 0, False, 3)
        self.spare().mkdir(parents=True)
        (self.spare() / "idle.motion.json").write_text("前の動画の設定")
        with patch.object(story, "generate", lambda req, tmp, *args, **options: Path(tmp).write_bytes(b"MOVIE")), \
                patch.object(story, "require_decodable_video"):
            kept = Path(plan.render(art, str(self.blocked() / "idle.mp4"), lambda: None, lambda _: None))
        self.assertEqual((kept.parent, kept.read_bytes()), (self.spare(), b"MOVIE"))
        self.assertEqual(MotionPlan.load(kept.with_suffix(".motion.json"), plan.source_sha256), plan)

    def test_the_windows_tell_why_the_video_is_elsewhere(self):
        from PySide6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])
        from moviemaker.story_view import StoryView
        from moviemaker.studio import MotionJob, Studio
        from PySide6.QtCore import QSettings
        asked, kept = self.root / "外付け" / "a.mp4", self.root / "a.mp4"
        self.assertIn("書き込めないため", StoryView.saved_at(kept, asked))
        self.assertIn(str(kept), StoryView.saved_at(kept, asked))
        self.assertEqual(StoryView.saved_at(kept, kept), f"候補の保存先  {kept}")

        InstructionJob(Request("赤いボール", None, 1, 8, str(kept)), None).run()
        clip = cutting.probe(kept)
        window = Studio(QSettings(str(self.root / "s.ini"), QSettings.Format.IniFormat), None)
        self.addCleanup(window.deleteLater)
        window.add_paths([str(kept)])
        for warning in ("", "動画が白く飛んでいます。"):
            job = MotionJob(window.movie, str(asked), False, window)
            job.options, job.loop = (0, False, "歩く", 1, "vace_cpu", False), False
            with patch("moviemaker.studio.continue_movie", return_value=clip), \
                    patch("moviemaker.media_check.clipping_warning", return_value=warning):
                job.run()
            window.insert_motion(job)
            self.assertIn("書き込めないため", window.status.text())
            self.assertIn(str(kept), window.status.text())
            self.assertIn(warning or "新しい動画を挿入しました", window.status.text())

    def test_a_failure_of_the_making_itself_is_not_called_a_save_problem(self):
        def broken(tmp):
            raise ValueError("再生できない動画です。")
        for again in (False, True):
            with self.assertRaisesRegex(ValueError, "^再生できない動画です。$"):
                self.make(self.root / "a.mp4", broken, again=again)
        self.assertFalse(self.spare().exists())

    def test_nowhere_to_write_is_told_in_japanese(self):
        with patch.object(save_location, "spare_folders", return_value=[self.blocked()]), \
                self.assertRaisesRegex(ValueError, "保存先のフォルダーが見つかりません|書き込む権限がありません|保存できませんでした"):
            self.make(self.blocked() / "海.mp4")

    def test_the_editor_is_given_the_real_place(self):
        asked = self.blocked() / "海.mp4"
        job = InstructionJob(Request("青空の下で赤いボール", None, 1, 8, str(asked)), None)
        results = []
        job.outcome.connect(lambda *args: results.append(args))
        job.run()
        self.assertEqual(results[0][1:], ("", False))
        kept = Path(results[0][0])
        require_decodable_video(kept)
        self.assertEqual((kept.parent, job.request.destination), (self.spare(), str(kept)))
        self.assertIn(str(kept), job.moved)

    def test_an_edited_movie_is_kept_when_the_place_refuses_it(self):
        out = self.root / "素材.mp4"
        job = InstructionJob(Request("赤いボール", None, 1, 8, str(out)), None)
        job.run()
        folder = self.root / "同期"
        folder.mkdir()
        movie = cutting.Movie((cutting.probe(out),))
        real = save_location.can_write
        for refused in ("始めから", "途中から"):
            with self.subTest(refused):
                times = []

                def can_write(path):
                    if Path(path).parent != folder:
                        return real(path)
                    times.append(1)
                    return refused == "途中から" and len(times) <= 2

                def publish(tmp, destination):
                    if Path(destination).parent == folder:
                        raise PermissionError(errno.EACCES, "Permission denied", str(tmp))
                    os.replace(tmp, destination)
                with patch.object(save_location, "can_write", can_write), patch.object(cutting, "publish_new_file", publish):
                    kept = Path(cutting.render(movie, folder / "海.mp4"))
                self.assertEqual(kept.parent, self.spare())
                require_decodable_video(kept)

    def test_the_settings_of_an_idle_follow_the_video(self):
        from hashlib import sha256
        from moviemaker.motion_plan import MotionPlan
        art = self.root / "絵.png"
        art.write_bytes(b"ART")
        plan = MotionPlan(sha256(b"ART").hexdigest(), (1, 1, 1, 1), 0, False, 3)
        asked, kept = self.root / "a.mp4", self.root / "別" / "b.mp4"
        kept.parent.mkdir()

        def take(*args, **options):
            kept.write_bytes(b"MOVIE")
            return kept
        with patch.object(story, "portrait_take", take):
            self.assertEqual(plan.render(art, asked, lambda: None, lambda _: None), kept)
        self.assertEqual(MotionPlan.load(kept.with_suffix(".motion.json"), plan.source_sha256), plan)
        self.assertFalse(asked.with_suffix(".motion.json").exists())


class WorkFolderTest(Case):
    def test_the_usual_folder_is_kept_when_it_works(self):
        usual = tempfile.gettempdir()
        self.assertEqual(save_location.ready_work_folder(), usual)

    def test_a_folder_that_cannot_be_written_or_is_full_is_replaced(self):
        work = self.local / "MovieMaker" / "work"
        full = self.root / "満杯"
        full.mkdir()
        usage = shutil.disk_usage
        for usual in (self.blocked(), full):
            with self.subTest(usual.name), patch.object(tempfile, "tempdir", str(usual)), \
                    patch.object(save_location.shutil, "disk_usage",
                                 lambda path: SimpleNamespace(free=1000) if Path(path) == full else SimpleNamespace(free=usage(self.root).free + 10**10)):
                self.assertEqual(save_location.ready_work_folder(), str(work))
                with tempfile.TemporaryDirectory() as made:
                    self.assertEqual(Path(made).parent, work)

    def test_the_drive_of_the_video_is_the_last_place(self):
        self.local.write_bytes(b"x")  # アプリのフォルダーにも書けない
        with patch.object(tempfile, "tempdir", str(self.blocked())):
            self.assertEqual(save_location.ready_work_folder(self.root / "a.mp4"), str(self.root))

    def test_the_least_full_place_is_used_when_all_are_nearly_full(self):
        usual = self.root / "usual"
        usual.mkdir()
        with patch.object(tempfile, "tempdir", str(usual)), patch.object(
                save_location.shutil, "disk_usage", lambda path: SimpleNamespace(free=9_000_000 if Path(path) == usual else 8_000_000)):
            self.assertEqual(save_location.ready_work_folder(self.root / "a.mp4"), str(usual))

    def test_every_way_of_making_checks_the_work_folder_first(self):
        """一時ファイルを作る所は、どれも、TEMP に書けるかを先に試す。足した所が試し忘れたら、ここで落ちる。"""
        allowed = {
            "save_location.work_folder", "desktop.main", "desktop._desktop_smoke",  # インストール後の検査
            "cutting.run_ffmpeg",  # 呼び出し元の書き出しと作成が、先に試している
            "pipeline.make_animation", "pipeline.make_from_keyframes",  # 画面からは save_video の中で動く
        }
        found = set()
        for path in sorted(Path(save_location.__file__).parent.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf8"))
            for function in ast.walk(tree):
                if not isinstance(function, ast.FunctionDef):
                    continue
                calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
                ready = min((node.lineno for node in calls if getattr(node.func, "id", "") == "ready_work_folder"), default=10**9)
                for node in calls:
                    if (getattr(node.func, "attr", "") in ("TemporaryDirectory", "mkdtemp", "TemporaryFile", "NamedTemporaryFile", "mkstemp")
                            and not any(word.arg == "dir" for word in node.keywords) and node.lineno < ready):
                        found.add(f"{path.stem}.{function.name}")
        self.assertEqual(found - allowed, set())

    def test_an_idle_and_a_story_are_made_with_a_broken_temp(self):
        from hashlib import sha256
        from moviemaker.motion_plan import MotionPlan
        art = self.root / "絵.png"
        art.write_bytes(b"ART")
        plan = MotionPlan(sha256(b"ART").hexdigest(), (1, 1, 1, 1), 0, False, 3)
        broken = str(self.blocked())
        with patch.object(tempfile, "tempdir", broken), patch.object(story, "require_decodable_video"), \
                patch.object(story, "generate", lambda req, tmp, *args, **options: Path(tmp).write_bytes(b"MOVIE")):
            self.assertTrue(Path(plan.render(art, self.root / "a.mp4", lambda: None, lambda _: None)).is_file())
        folders = []
        with patch.object(story, "run_process", lambda args, folder, *rest: folders.append(Path(folder).is_dir())):
            with patch.object(tempfile, "tempdir", broken):
                story.worker(dict(task="audio"), lambda: None, lambda _: None)
        self.assertEqual(folders, [True])
        InstructionJob(Request("赤いボール", None, 1, 8, str(self.root / "b.mp4")), None).run()
        clip = cutting.probe(self.root / "b.mp4")
        with patch.object(tempfile, "tempdir", broken):
            self.assertIn(cutting.same_motion(cutting.Movie((clip, clip)), 0, lambda _: None, lambda: False), (True, False))

    def test_a_video_is_made_with_a_broken_temp(self):
        out = self.root / "a.mp4"
        with patch.object(tempfile, "tempdir", str(self.blocked())):
            job = InstructionJob(Request("赤いボール", None, 1, 8, str(out)), None)
            job.run()
        require_decodable_video(out)


if __name__ == "__main__":
    unittest.main()
