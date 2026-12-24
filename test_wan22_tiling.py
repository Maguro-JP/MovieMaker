"""Wan 2.2 の生成が、VAE の tiling で止まらないことを確かめる。

Wan 2.2 用の VAE（config の patch_size がある物）は、requirements-ai.txt で固定している
diffusers では tiling を有効にすると encode も decode も落ちる。ワーカーの準備（wan_idle.infer）が、
この VAE では tiling を使わず、Wan 2.1 用の VAE では今までどおり使うことを見る。
"""
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

WORKER_DIR = Path(__file__).resolve().parent / "moviemaker"


def load_wan_idle():
    """ワーカーと同じく、パッケージを通さずに単体のモジュールとして読む。"""
    spec = importlib.util.spec_from_file_location("wan_idle", WORKER_DIR / "wan_idle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_infer(module, size, count):
    config = {"prompt": "idle", "size": size, "count": count, "seed": 1}
    reference = Image.new("RGB", size, (120, 90, 60))
    return module.infer(config, reference, lambda *_: None, lambda text: text)


class TilingChoiceTest(unittest.TestCase):
    """diffusers が無い環境でも動く。パイプラインと VAE は代役。"""

    def infer_with(self, vae_config):
        calls = []
        vae = SimpleNamespace(config=vae_config, enable_tiling=lambda: calls.append("tiling"),
                              decode=lambda *args, **kwargs: None)

        class Vae:
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return vae

        class Pipe:
            def __init__(self, vae):
                self.vae = vae

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls(kwargs["vae"])

            def encode_prompt(self, **_): return None, None

            def enable_model_cpu_offload(self):
                pass

            def set_progress_bar_config(self, **_):
                pass

            def __call__(self, **kwargs):
                frame = kwargs["image"]
                return SimpleNamespace(frames=[[frame] * kwargs["num_frames"]])

        torch = ModuleType("torch")
        torch.cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True)
        torch.float32, torch.bfloat16 = "float32", "bfloat16"
        torch.Generator = lambda device: SimpleNamespace(manual_seed=lambda seed: seed)
        diffusers = ModuleType("diffusers")
        diffusers.AutoencoderKLWan = Vae
        diffusers.WanImageToVideoPipeline = Pipe
        with patch.dict(sys.modules, {"torch": torch, "diffusers": diffusers}), \
                patch.dict("os.environ", {}, clear=False) as env:
            env.pop("MOVIEMAKER_WAN22", None)
            frames = run_infer(load_wan_idle(), (768, 512), 5)
        self.assertEqual(len(frames), 5)
        return calls

    def test_wan22_vae_with_patch_size_is_not_tiled(self):
        self.assertEqual(self.infer_with(SimpleNamespace(patch_size=2)), [])

    def test_wan21_vae_without_patch_size_is_tiled(self):
        self.assertEqual(self.infer_with(SimpleNamespace(patch_size=None)), ["tiling"])

    def test_vae_config_without_the_key_is_tiled(self):
        # patch_size を持たない古い形の config は、Wan 2.1 用の VAE と同じに扱う。
        self.assertEqual(self.infer_with(SimpleNamespace()), ["tiling"])


try:
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
except Exception:  # AI 用の Python が無い環境（CI）では、本物の VAE を作れない。
    torch = None


@unittest.skipIf(torch is None, "torch と diffusers のある AI 用の Python でだけ動かします。")
class RealVaeTest(unittest.TestCase):
    """本物の AutoencoderKLWan を極小の大きさで作り、ワーカーの準備のあとで encode と decode を通す。"""

    # タイルの一辺（256 画素）を縦も横も超える大きさ。Wan 2.2 の決まりに合わせて 32 の倍数にする。
    SIZE = (320, 288)
    COUNT = 5

    def infer_with(self, vae):
        seen = {}

        class Pipe:
            def __init__(self, vae):
                self.vae = vae

            def encode_prompt(self, **_): return None, None

            def enable_model_cpu_offload(self):
                pass

            def set_progress_bar_config(self, **_):
                pass

            def __call__(self, **kwargs):
                image, count = kwargs["image"], kwargs["num_frames"]
                data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
                pixels = data.view(image.height, image.width, 3).permute(2, 0, 1).float() / 127.5 - 1
                with torch.no_grad():
                    first = self.vae.encode(pixels[None, :, None]).latent_dist.mode()
                    latents = first.repeat(1, 1, (count - 1) // 4 + 1, 1, 1)
                    video = self.vae.decode(latents).sample
                seen.update(latent=tuple(first.shape), video=tuple(video.shape))
                return SimpleNamespace(frames=[[image] * video.shape[2]])

        module = load_wan_idle()
        with patch.object(torch.cuda, "is_available", lambda: True), \
                patch.object(torch.cuda, "is_bf16_supported", lambda *a, **k: True), \
                patch.object(AutoencoderKLWan, "from_pretrained", classmethod(lambda cls, *a, **k: vae)), \
                patch.object(WanImageToVideoPipeline, "from_pretrained",
                             classmethod(lambda cls, *a, **k: Pipe(k["vae"]))), \
                patch.dict("os.environ", {}, clear=False) as env:
            env.pop("MOVIEMAKER_WAN22", None)
            frames = run_infer(module, self.SIZE, self.COUNT)
        self.assertEqual(len(frames), self.COUNT)
        return seen

    def test_wan22_vae_encodes_and_decodes_beyond_one_tile(self):
        torch.manual_seed(0)
        vae = AutoencoderKLWan(base_dim=3, z_dim=48, dim_mult=[1, 1, 1, 1], num_res_blocks=1, attn_scales=[],
                               temperal_downsample=[False, True, True], in_channels=12, out_channels=12,
                               patch_size=2, is_residual=True, scale_factor_spatial=16,
                               latents_mean=[0.0] * 48, latents_std=[1.0] * 48).eval()
        seen = self.infer_with(vae)
        width, height = self.SIZE
        self.assertEqual(seen["latent"], (1, 48, 1, height // 16, width // 16))
        self.assertEqual(seen["video"], (1, 3, self.COUNT, height, width))

    def test_wan21_vae_still_runs_tiled(self):
        torch.manual_seed(0)
        vae = AutoencoderKLWan(base_dim=4, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1, attn_scales=[],
                               temperal_downsample=[False, True, True]).eval()
        seen = self.infer_with(vae)
        width, height = self.SIZE
        self.assertTrue(vae.use_tiling)
        self.assertEqual(seen["latent"], (1, 16, 1, height // 8, width // 8))
        self.assertEqual(seen["video"], (1, 3, self.COUNT, height, width))


if __name__ == "__main__":
    unittest.main()
