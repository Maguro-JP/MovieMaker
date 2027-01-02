"""AI 動画の別プロセス（generate_ai.py）を、GPU ライブラリの代役で最後まで動かす。

本物の torch・diffusers の代わりに、指定サイズの単色フレームを返すだけの小さな
モジュールを PYTHONPATH に置く。引数の受け渡し、モデルの場所、翻訳の設定、
コマの書き出し、ffmpeg での動画化、親への結果とエラーの報告までを通しで確かめる。
画質や GPU での実際の推論は、この試験では確かめられない。
"""
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from moviemaker.wan_a14b import DREW_SMALL
from moviemaker import ai_movie
from moviemaker.ai_movie import generate, run_process
from moviemaker.generate_ai import wan_size
from moviemaker.instruction import Request
from moviemaker.media_check import require_decodable_video
from moviemaker.story import CANVASES

HERE = Path(__file__).resolve().parent
RIFE_CHECKSUM = "a87479275b07bd529fcfcd3b7229f4b0504e1ea8b56b68698c00e44e82b56e1b"

# 代役のモジュール群。ファイル名 → 中身。
STUBS = {
    "torch/__init__.py": '''
import contextlib, os
float16, float32, bfloat16 = "float16", "float32", "bfloat16"
class _Cuda:
    @staticmethod
    def is_available(): return True
    @staticmethod
    def is_bf16_supported(): return True
    @staticmethod
    def empty_cache(): pass
cuda = _Cuda()
class OutOfMemoryError(RuntimeError): pass
class Generator:
    def __init__(self, device="cpu"): self.device = device
    def manual_seed(self, seed): return self
def set_num_threads(n): pass
def get_num_threads(): return 8
def randn(shape, generator=None, device=None, dtype=None):
    return Tensor(shape)
class Tensor:
    # 描き足し（VAE と UNet の往復）の計算を通すための、大きさだけを持つ代役
    dtype = device = None
    def __init__(self, shape): self.shape = tuple(shape)
    def _same(self, *_): return self
    __add__ = __radd__ = __sub__ = __mul__ = __rmul__ = __truediv__ = to = isfinite = _same
    def all(self): return True
inference_mode = no_grad = contextlib.nullcontext
''',
    # 重みを小さいまま持つ部品（light_model）の代役。本物の重みでの計算は test_light_model が確かめる
    "torch/nn.py": "class Linear: pass\nclass Conv2d: pass\nclass Embedding: pass\n",
    "accelerate.py": "from contextlib import nullcontext as init_empty_weights\n",
    "transformers.py": '''
class CLIPTextConfig:
    @classmethod
    def from_pretrained(cls, folder): return cls()
class CLIPTextModel:
    def __init__(self, config): pass
    def named_modules(self): return []
    def named_parameters(self): return []
    def eval(self): return self
''',
    "safetensors.py": '''
class safe_open:
    def __init__(self, path, framework, device): pass
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def keys(self): return []
''',
    "diffusers/__init__.py": '''
import json, os
from pathlib import Path
from types import SimpleNamespace
def _log(entry):
    with open(os.environ["FAKE_LOG"], "a", encoding="utf8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\\n")
class _Base:
    @classmethod
    def from_pretrained(cls, model, **kw):
        _log({"load": cls.__name__, "model": str(model),
              "local_files_only": kw.get("local_files_only", False)})
        if kw.get("local_files_only") and not Path(model).is_dir():
            raise OSError("missing local model")
        if os.environ.get("FAKE_FAIL") == "oom":
            import torch
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        obj = cls()
        obj.vae = SimpleNamespace(enable_tiling=lambda: None, config=SimpleNamespace(patch_size=None))
        obj.unet = SimpleNamespace(config=SimpleNamespace(in_channels=4))
        if cls.__name__ == "StableDiffusionPipeline":
            obj._add_detail_parts()
        return obj
    def _add_detail_parts(self):
        from PIL import Image
        from torch import OutOfMemoryError, Tensor
        def encode(pixels):
            if os.environ.get("FAKE_FAIL") == "detail":
                raise OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
            h, w = pixels.shape
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: Tensor((1, 4, h // 8, w // 8))))
        def unet(noisy, step, encoder_hidden_states=None): return SimpleNamespace(sample=noisy)
        unet.config = SimpleNamespace(in_channels=4)
        unet.named_modules = lambda: []
        self.unet = unet
        self.vae = SimpleNamespace(config=SimpleNamespace(scaling_factor=.18), encode=encode,
                                   decode=lambda z: SimpleNamespace(sample=Tensor((z.shape[2] * 8, z.shape[3] * 8))))
        self.scheduler = SimpleNamespace(alphas_cumprod=[.5] * 1000)
        self.image_processor = SimpleNamespace(
            preprocess=lambda image: Tensor(image.size[::-1]),
            postprocess=lambda t: [Image.new("RGB", t.shape[::-1], (40, 90, 160))])
    def enable_model_cpu_offload(self): pass
    def set_progress_bar_config(self, **_): pass
    def to(self, device): return self
    def encode_prompt(self, *a, **k): return (None,)
    def __call__(self, **kw):
        from PIL import Image
        _log({"call": type(self).__name__, "prompt": kw.get("prompt"),
              "size": [kw["width"], kw["height"]], "num_frames": kw.get("num_frames")})
        if kw.get("callback_on_step_end"):
            kw["callback_on_step_end"](self, 0, 0, {})
        frames = [Image.new("RGB", (kw["width"], kw["height"]), (40 + i % 100, 90, 160))
                  for i in range(kw.get("num_frames") or 1)]
        return SimpleNamespace(frames=[frames], images=frames)
class UNet2DConditionModel:
    def named_modules(self): return []
    def named_parameters(self): return []
    def eval(self): return self
    @classmethod
    def load_config(cls, folder): return {}
    @classmethod
    def from_config(cls, config): return cls()
class StableDiffusionPipeline(_Base): pass
class StableDiffusionImg2ImgPipeline(_Base): pass
class _Wan(_Base):
    # 本物の Wan 2.1 / VACE は、縦横が 16 の倍数でないと生成を始める前に止まる。
    def __call__(self, **kw):
        if kw["width"] % 16 or kw["height"] % 16:
            raise ValueError(f"`height` and `width` have to be divisible by 16 but are {kw['height']} and {kw['width']}.")
        room = int(os.environ.get("FAKE_ROOM") or 0)
        if getattr(self, "stuck", False) or room and kw["width"] * kw["height"] > room:
            import torch
            self.stuck = True  # 途中で止まった部品は、降ろすまで GPU に残る
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return super().__call__(**kw)
    def maybe_free_model_hooks(self): self.stuck = False
class WanPipeline(_Wan): pass
class WanVACEPipeline(_Wan): pass
class WanImageToVideoPipeline(_Base): pass
class AutoencoderKLWan(_Base): pass
class LTXImageToVideoPipeline(_Base): pass
class LTXConditionPipeline(_Base): pass
''',
    "diffusers/pipelines/__init__.py": "",
    "diffusers/pipelines/ltx/__init__.py": "",
    "diffusers/pipelines/ltx/pipeline_ltx_condition.py": '''
class LTXVideoCondition:
    def __init__(self, image=None, frame_index=0): self.image, self.frame_index = image, frame_index
''',
    "huggingface_hub.py": '''
import os
from pathlib import Path
class LocalEntryNotFoundError(Exception): pass
def hf_hub_download(repo, name, **kw):
    # 補間モデルが手元に無く、配布元にも届かないときの失敗
    raise LocalEntryNotFoundError("outgoing traffic has been disabled")
def snapshot_download(repo, allow_patterns=None, local_files_only=False, **kw):
    root = Path(os.environ["FAKE_HUB"]) / repo.replace("/", "--")
    for name in allow_patterns or []:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.exists() or path.write_bytes(b"x")
    return str(root)
''',
    "onnxruntime.py": '''
import numpy as np
def disable_telemetry_events(): pass
class SessionOptions: pass
class InferenceSession:
    def __init__(self, path, *a, **k): self.path = str(path)
    def run(self, names, feeds):
        if "encoder" in self.path:
            return [np.zeros((1, feeds["input_ids"].shape[1], 4), dtype=np.float32)]
        if "decoder" in self.path:
            n = feeds["input_ids"].shape[1]
            logits = np.zeros((1, n, 4), dtype=np.float32)
            logits[0, -1, 3 if n < 3 else 1] = 1.0
            return [logits]
        t = feeds["timestep"].reshape(())
        import json, os
        with open(os.environ["FAKE_LOG"], "a", encoding="utf8") as f:
            f.write(json.dumps({"rife": list(feeds["img0"].shape)}) + "\\n")
        return [feeds["img0"] * (1 - t) + feeds["img1"] * t]
''',
    "sentencepiece.py": '''
class SentencePieceProcessor:
    def __init__(self, model_proto=None): pass
    # 語彙に無いピースは捨てられるので、語彙（vocab.json）にあるピースを返す。
    def encode(self, text, out_type=str): return ["\\u2581sea"] * len(text)
    def decode(self, pieces): return " ".join(p.strip("\\u2581") for p in pieces)
''',
    # 本物の RIFE の重みは持てないため、代役のファイルだけ照合を通す。
    "sitecustomize.py": f'''
import hashlib
_real = hashlib.sha256
class _Fixed:
    def hexdigest(self): return "{RIFE_CHECKSUM}"
def sha256(data=b"", *a, **k):
    return _Fixed() if data == b"FAKE-RIFE" else _real(data, *a, **k)
hashlib.sha256 = sha256
''',
}


class WorkerEndToEndTest(unittest.TestCase):
    def setUp(self):
        # 動かす PC の Windows に、つなぎ方を聞かない
        asking = patch("moviemaker.net_route.ask", return_value=[])
        asking.start()
        self.addCleanup(asking.stop)
        tmp = tempfile.TemporaryDirectory(prefix="mm 作業 ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        stubs = self.root / "stubs"
        for name, text in STUBS.items():
            path = stubs / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf8")
        translator = self.root / "翻訳 モデル"
        (translator / "onnx").mkdir(parents=True)
        for name in ("source.spm", "target.spm", "onnx/encoder_model.onnx", "onnx/decoder_model.onnx"):
            (translator / name).write_bytes(b"x")
        (translator / "vocab.json").write_text(json.dumps(
            {"<pad>": 0, "</s>": 1, "<unk>": 2, "\u2581sea": 3}), encoding="utf8")
        rife = self.root / "rife.onnx"
        rife.write_bytes(b"FAKE-RIFE")
        self.log = self.root / "log.jsonl"
        env = dict(MOVIEMAKER_AI_PYTHON=sys.executable, PYTHONPATH=str(stubs),
                   FAKE_HUB=str(self.root / "hub"), FAKE_LOG=str(self.log),
                   MOVIEMAKER_TRANSLATOR=str(translator), MOVIEMAKER_RIFE=str(rife))
        patcher = patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("FAKE_FAIL", None)
        # 「きれいな絵」の計算は test_fine_picture が確かめる。ここでは、描く所を、代役の部品で動く軽いモデルの処理に替える
        self.enterContext(patch.object(ai_movie, "draw_fine", lambda *args: ai_movie.run_drawing(*args)))
        from PIL import Image
        self.reference = self.root / "資料 絵.png"
        Image.new("RGBA", (512, 768), (200, 100, 50, 255)).save(self.reference)

    def make(self, name, **fields):
        destination = self.root / f"出力 {name}.mp4"
        stages = []
        fields.setdefault("prompt", "夕焼けの海")
        req = Request(fields.pop("prompt"), None, fields.pop("seconds", 1), fields.pop("fps"),
                      str(destination), **fields)
        poster = generate(req, destination, lambda: None, lambda *a: stages.append(a))
        require_decodable_video(destination)
        self.assertEqual((poster.width, poster.height), req.size)
        return stages

    def calls(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf8").splitlines()]

    def test_each_engine_writes_a_playable_video(self):
        cases = {
            "turbo": dict(fps=8, size=(640, 360), engine="turbo"),
            "turbo_24": dict(fps=24, size=(640, 360), engine="turbo"),
            "wan": dict(fps=16, size=(640, 360), engine="wan"),
            "wan_rife": dict(fps=24, size=(640, 360), engine="wan"),
            "wan22": dict(fps=24, size=(512, 768), engine="wan22", reference=str(self.reference)),
            "ltx": dict(fps=24, size=(512, 768), engine="ltx", reference=str(self.reference)),
            "ltx_anchor": dict(fps=24, size=(512, 768), engine="ltx", anchor=True,
                               reference=str(self.reference)),
            "vace": dict(fps=16, size=(512, 768), engine="vace", reference=str(self.reference)),
        }
        for name, fields in cases.items():
            with self.subTest(name):
                stages = self.make(name, **fields)
                # 日本語の指示は翻訳を通ってからモデルに渡る。
                self.assertIn(("英訳", "sea sea, sunset"), stages)
                if name == "wan_rife":
                    self.assertTrue(any(title == "RIFE" for title, _ in stages))
        prompts = [c["prompt"] for c in self.calls() if "call" in c and c["prompt"]]
        self.assertTrue(prompts and all("sea" in p for p in prompts))

    def test_turbo_ends_with_a_moving_picture_even_without_the_parts_for_depth(self):
        # 代役の torch では、奥行きの処理を始められない。描き直しが途中で止まっても、どちらも同じ絵の動きで仕上げる。
        for failure in ("", "detail"):
            with self.subTest(failure=failure):
                os.environ["FAKE_FAIL"] = failure
                stages = self.make(f"turbo 1280 {failure}", fps=24, size=(1280, 720), engine="turbo")
                self.assertIn(("動き", ai_movie.MOVE_FLAT), stages)
                told = [detail for title, detail in stages if "描き直せない" in str(detail)]
                self.assertEqual(len(told), 1 if failure else 0, stages)
                self.assertFalse([title for title, _ in stages if title == "logged"], "ログに残す理由は、画面に出しません。")

    def test_turbo_makes_a_video_without_the_interpolation_model(self):
        # 補間モデルが手元に無く、取得もできない PC でも、SD-Turbo は同じ作り方で動画を作る。
        os.environ.pop("MOVIEMAKER_RIFE")
        stages = self.make("turbo offline", fps=24, size=(640, 360), engine="turbo")
        self.assertFalse([detail for title, detail in stages if "補間" in title + str(detail)])
        self.assertFalse([c for c in self.calls() if "rife" in c])

    def test_other_engines_name_the_missing_rife_model(self):
        # 補間が欠かせない方式は止まる。足りない物が補間モデル（約 19 MB）だと分かる文にする。
        os.environ.pop("MOVIEMAKER_RIFE")
        with self.assertRaises(RuntimeError) as caught:
            self.make("wan offline", fps=24, size=(640, 360), engine="wan")
        self.assertIn("補間モデル", str(caught.exception))
        self.assertIn("約 19 MB", str(caught.exception))
        self.assertNotIn("数 GB", str(caught.exception))

    def test_wan_and_vace_draw_every_story_canvas(self):
        for name, (size, _) in CANVASES.items():
            for engine, fields in (("wan", {}), ("vace", dict(reference=str(self.reference))),
                                   ("vace", dict(reference=str(self.reference), anchor=True))):
                with self.subTest(canvas=name, engine=engine, anchor="anchor" in fields):
                    self.make(f"{engine} {size[0]}x{size[1]} {len(fields)}", fps=16, size=size,
                              engine=engine, **fields)

    def test_out_of_memory_is_reported_in_japanese(self):
        os.environ["FAKE_FAIL"] = "oom"
        with self.assertRaises(RuntimeError) as caught:
            self.make("oom", fps=16, size=(640, 360), engine="wan")
        self.assertIn("GPU のメモリーが不足", str(caught.exception))
        self.assertNotIn("CUDA out of memory", str(caught.exception))

    def test_a_movie_too_big_for_the_gpu_is_drawn_smaller(self):
        """メモリーの少ない GPU でも、頼まれた寸法の動画が最後まで出来て、縮めて描いたことが分かる。"""
        with patch.dict(os.environ, FAKE_ROOM="250000"):
            stages = self.make("wan small", fps=16, size=(640, 360), engine="wan")
        self.assertEqual([c["size"] for c in self.calls() if c.get("call")], [[640, 368]])
        self.assertIn("640×368", dict(stages)[DREW_SMALL])

    def test_a_gpu_too_small_for_any_size_is_told_with_what_to_do(self):
        with patch.dict(os.environ, FAKE_ROOM="1"), self.assertRaises(RuntimeError) as caught:
            self.make("wan none", fps=16, size=(640, 360), engine="wan")
        self.assertIn("GPU のメモリーが不足", str(caught.exception))


class WanSizeTest(unittest.TestCase):
    """Wan に渡す寸法は、短編のどの画面比率でも 16 の倍数になる。"""

    def test_every_story_canvas_is_a_multiple_of_16(self):
        for name, (size, _) in CANVASES.items():
            for reference in (False, True):
                with self.subTest(canvas=name, reference=reference):
                    width, height = wan_size(size, reference)
                    self.assertEqual((width % 16, height % 16), (0, 0))

    def test_reference_size_is_rounded_up_only_when_needed(self):
        for size, expected in (((640, 360), (640, 368)), ((360, 640), (368, 640)),
                               ((640, 640), (640, 640)), ((512, 768), (512, 768))):
            with self.subTest(size=size):
                self.assertEqual(wan_size(size, True), expected)


class FrozenLaunchTest(unittest.TestCase):
    """配布版から AI 用 Python を起動するとき、同梱の DLL 検索先を引き継がせない。"""

    def test_dll_directory_is_reset_only_while_starting_the_worker(self):
        events = []
        class Kernel:
            def SetDllDirectoryW(self, path):
                events.append(("dll", path))
                return 1
        import ctypes
        real_popen = subprocess.Popen
        def popen(args, **kwargs):
            events.append(("start", kwargs["env"]["PATH"]))
            return real_popen(args, **kwargs)
        bundle = os.path.join(tempfile.gettempdir(), "MovieMaker", "_internal")
        path = os.pathsep.join([bundle, os.path.join(bundle, "PySide6"), "/usr/bin"])
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(sys, "frozen", True, create=True), \
                patch.object(sys, "_MEIPASS", bundle, create=True), \
                patch.object(sys, "platform", "win32"), \
                patch.object(ctypes, "windll", type("W", (), {"kernel32": Kernel()})(), create=True), \
                patch.dict(os.environ, {"PATH": path}), \
                patch.object(ai_movie.subprocess, "Popen", popen):
            run_process([sys.executable, "-c", "pass"], Path(tmp), lambda: None, lambda *a: None)
        self.assertEqual(events, [("dll", None), ("start", "/usr/bin"), ("dll", bundle)])

    def test_development_run_leaves_environment_alone(self):
        with patch.dict(os.environ, {"PATH": "/a" + os.pathsep + "/b"}):
            self.assertEqual(ai_movie.without_bundle_paths(dict(os.environ))["PATH"],
                             "/a" + os.pathsep + "/b")


class WorkerBundleTest(unittest.TestCase):
    """AI 用 Python が読み込む同梱のモジュールが、配布物に入っているか。"""

    def test_every_worker_import_is_bundled(self):
        spec = (HERE / "MovieMaker.spec").read_text(encoding="utf8")
        bundled = set(re.findall(r'"moviemaker/(\w+)\.py",\s*"moviemaker"', spec))
        local = {p.stem for p in (HERE / "moviemaker").glob("*.py")}
        pending, seen = ["generate_ai", "chat_worker", "story_worker"], set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            tree = ast.parse((HERE / "moviemaker" / f"{name}.py").read_text(encoding="utf8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module in local:
                    pending.append(node.module)
                elif isinstance(node, ast.Import):
                    pending.extend(a.name for a in node.names if a.name in local)
        self.assertEqual(sorted(seen - bundled), [])


if __name__ == "__main__":
    unittest.main()
