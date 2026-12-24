"""Wan 2.2 の最後の段階（decode）を、区画に分けて行うことを確かめる。

Wan 2.2 用の VAE は、映像をまるごと decode すると、寸法に比例して GPU のメモリーを使う。
ワーカーは、潜在を重なりのある区画に分け、区画ごとに decode して、重なりを線形に混ぜる。
メモリー不足のときは、区画を小さくしてやり直す。ここでは、分け方、混ぜ方、やり直し方、
ワーカーの 2 つの入口（wan_idle.infer と generate_ai.wan_frames）がこの処理を通ることを見る。
"""
import contextlib
import importlib.util
import io
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

WORKER_DIR = Path(__file__).resolve().parent / "moviemaker"
SCALE = 16  # Wan 2.2 用の VAE は、潜在の 1 マスを 16 画素にする。


def load_worker(name):
    """ワーカーと同じく、パッケージを通さずに単体のモジュールとして読む。"""
    spec = importlib.util.spec_from_file_location(name, WORKER_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Array(np.ndarray):
    """torch の無い環境で、テンソルの代わりにする numpy の配列。"""

    def cpu(self):
        return self


def array(data):
    return np.asarray(data, dtype=np.float32).view(Array)


class OutOfMemoryError(RuntimeError):
    """torch.OutOfMemoryError の代役。ワーカーは、型の名前で見分ける。"""


def fake_torch(events):
    torch = ModuleType("torch")
    torch.zeros = lambda *shape: np.zeros(shape[0] if isinstance(shape[0], tuple) else shape, dtype=np.float32).view(Array)
    torch.ones = lambda count: np.ones(count, dtype=np.float32).view(Array)
    torch.arange = lambda *args: np.arange(*args).view(Array)
    torch.cuda = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"),
                                 is_available=lambda: True, is_bf16_supported=lambda: True)
    torch.float32, torch.bfloat16 = "float32", "bfloat16"
    torch.Generator = lambda device: SimpleNamespace(manual_seed=lambda seed: seed)
    torch.OutOfMemoryError = OutOfMemoryError
    return torch


def upscale(latents):
    """周りを見ない decode の代役: 潜在の 1 マスを、同じ値の 16x16 画素にする。"""
    return array(latents[:, :3]).repeat(SCALE, axis=-2).repeat(SCALE, axis=-1).view(Array)


class Vae:
    """decode の呼ばれ方を記録する、Wan 2.2 用の VAE の代役。fail が真を返した区画では、例外を投げる。"""

    def __init__(self, patch_size=2, fail=lambda latents: None):
        self.config = SimpleNamespace(patch_size=patch_size)
        self.fail = fail
        self.tiles = []
        self.events = []

    def enable_tiling(self):
        self.events.append("library_tiling")

    def clear_cache(self):
        self.events.append("clear_cache")

    def decode(self, latents, return_dict=True):
        self.tiles.append(latents.shape[-2:])
        error = self.fail(latents)
        if error:
            raise error
        return (upscale(latents),) if not return_dict else SimpleNamespace(sample=upscale(latents))


def latents_of(height, width, frames=2):
    rng = np.random.default_rng(3)
    return array(rng.normal(size=(1, 48, frames, height, width)))


class SpansTest(unittest.TestCase):
    def setUp(self):
        self.module = load_worker("wan_idle")

    def test_length_within_the_limit_is_one_span(self):
        self.assertEqual(self.module.tile_spans(24, 24), [(0, 24)])
        self.assertEqual(self.module.tile_spans(5, 24), [(0, 5)])

    def test_sizes_the_app_offers_are_split(self):
        # アプリが選べる寸法（512x768、768x512、640x640、1280x704、704x1280）の潜在の辺の長さ。
        counts = {length: len(self.module.tile_spans(length, 24)) for length in (32, 40, 44, 48, 80)}
        self.assertEqual(counts, {32: 2, 40: 2, 44: 2, 48: 3, 80: 4})

    def test_spans_cover_the_length_with_equal_sides_and_enough_overlap(self):
        overlap = self.module.TILE_OVERLAP
        for limit in self.module.TILE_LIMITS:
            for length in range(1, 200):
                spans = self.module.tile_spans(length, limit)
                with self.subTest(limit=limit, length=length):
                    self.assertEqual(spans[0][0], 0)
                    self.assertEqual(spans[-1][1], length)
                    self.assertEqual(len({end - start for start, end in spans}), 1)
                    self.assertLessEqual(spans[0][1] - spans[0][0], limit)
                    for (_, end), (start, _) in zip(spans, spans[1:]):
                        self.assertGreaterEqual(end - start, overlap)

    def test_limits_shrink_and_stay_wider_than_the_overlap(self):
        limits = self.module.TILE_LIMITS
        self.assertEqual(list(limits), sorted(limits, reverse=True))
        self.assertGreater(min(limits), 2 * self.module.TILE_OVERLAP)


def run_decode(vae, latents, **kwargs):
    """ワーカーの準備（enable_tiling）のあとで vae.decode を通し、映像と、torch の片付けの呼び出しを返す。"""
    events = []
    module = load_worker("wan_idle")
    with patch.dict(sys.modules, {"torch": fake_torch(events)}):
        module.enable_tiling(vae, **kwargs)
        video = vae.decode(latents, return_dict=False)[0]
    return video, events


class BlendTest(unittest.TestCase):
    """torch が無くても動く。テンソルは numpy の配列で代える。"""

    def test_split_decode_matches_the_whole_decode_when_tiles_need_no_context(self):
        # 768x512 の潜在。周りを見ない decode なら、分けても混ぜても、まるごとの結果と同じになる。
        latents = latents_of(32, 48)
        vae = Vae()
        video, _ = run_decode(vae, latents)
        self.assertEqual(video.shape, (1, 3, 2, 32 * SCALE, 48 * SCALE))
        self.assertLess(float(np.abs(video - upscale(latents)).max()), 1e-5)
        self.assertEqual(len(vae.tiles), 6)
        self.assertTrue(all(height <= 24 and width <= 24 for height, width in vae.tiles), vae.tiles)
        self.assertEqual(vae.events, [])

    def test_largest_size_is_decoded_in_tiles_no_larger_than_the_limit(self):
        latents = latents_of(44, 80, frames=1)
        vae = Vae()
        video, _ = run_decode(vae, latents)
        self.assertEqual(video.shape, (1, 3, 1, 704, 1280))
        self.assertLess(float(np.abs(video - upscale(latents)).max()), 1e-5)
        self.assertEqual(len(vae.tiles), 8)
        self.assertLessEqual(max(height * width for height, width in vae.tiles), 24 * 24)

    def test_latents_within_one_tile_are_decoded_whole(self):
        latents = latents_of(16, 24)
        vae = Vae()
        video, _ = run_decode(vae, latents)
        self.assertEqual(vae.tiles, [(16, 24)])
        self.assertTrue(np.array_equal(video, upscale(latents)))

    def test_three_overlapping_tiles_keep_the_brightness(self):
        # 上限が小さいと、3 つの区画が同じ画素に重なる。重みの合計で割るので、値は変わらない。
        module = load_worker("wan_idle")
        self.assertEqual(module.tile_spans(15, 9), [(0, 8), (3, 11), (7, 15)])
        latents = latents_of(8, 15, frames=1)
        with patch.dict(sys.modules, {"torch": fake_torch([])}):
            video = module.decode_in_tiles(upscale, latents, 9)
        self.assertLess(float(np.abs(video - upscale(latents)).max()), 1e-5)

    def test_overlap_is_blended_linearly_without_a_step(self):
        # 区画ごとに違う一定の値を返す decode。重なりの中は、隣の値へ少しずつ変わる。
        latents = latents_of(8, 40, frames=1)
        values = iter((0.0, 1.0))
        vae = Vae()
        vae.decode = lambda tile, return_dict=True: (array(np.full((1, 3, 1, 8 * SCALE, tile.shape[-1] * SCALE), next(values))),)
        video, _ = run_decode(vae, latents)
        row = np.asarray(video[0, 0, 0, 0], dtype=np.float64)
        (_, first_end), (second_start, _) = load_worker("wan_idle").tile_spans(40, 24)
        width = (first_end - second_start) * SCALE
        self.assertTrue(np.all(row[:second_start * SCALE] == 0.0))
        self.assertTrue(np.all(row[first_end * SCALE:] == 1.0))
        steps = np.diff(row)
        self.assertTrue(np.all(steps >= -1e-6))
        self.assertLessEqual(float(steps.max()), 1 / (width + 1) + 1e-6)

    def test_return_dict_gives_an_output_with_the_sample(self):
        events = []
        module = load_worker("wan_idle")
        vae = Vae()
        latents = latents_of(32, 48)
        output = ModuleType("diffusers.models.autoencoders.vae")
        output.DecoderOutput = lambda sample: SimpleNamespace(sample=sample)
        with patch.dict(sys.modules, {"torch": fake_torch(events), "diffusers.models.autoencoders.vae": output}):
            module.enable_tiling(vae)
            video = vae.decode(latents).sample
        self.assertLess(float(np.abs(video - upscale(latents)).max()), 1e-5)


class OutOfMemoryTest(unittest.TestCase):
    def retry_with(self, error):
        # 一辺が 16 マスを超える区画では、GPU のメモリーが足りない場面。
        vae = Vae(fail=lambda tile: error if max(tile.shape[-2:]) > 16 else None)
        notes = []
        latents = latents_of(32, 48)
        video, events = run_decode(vae, latents, notify=lambda: notes.append("retry"))
        self.assertLess(float(np.abs(video - upscale(latents)).max()), 1e-5)
        # 1 回目は最初の区画で止まり、2 回目は 16 マス以下の区画だけで終わる。
        self.assertGreater(max(vae.tiles[0]), 16)
        self.assertTrue(all(max(tile) <= 16 for tile in vae.tiles[1:]), vae.tiles)
        self.assertEqual(notes, ["retry"])
        # やり直す前に、失敗した区画の途中結果を手放す。
        self.assertEqual(vae.events, ["clear_cache"])
        self.assertEqual(events, ["empty_cache"])

    def test_out_of_memory_error_retries_with_smaller_tiles(self):
        self.retry_with(OutOfMemoryError("CUDA out of memory. Tried to allocate 2.10 GiB."))

    def test_out_of_memory_runtime_error_retries_with_smaller_tiles(self):
        self.retry_with(RuntimeError("CUDA error: out of memory"))

    def test_out_of_memory_at_every_size_reports_what_to_do_in_japanese(self):
        vae = Vae(fail=lambda tile: OutOfMemoryError("CUDA out of memory. Tried to allocate 2.10 GiB."))
        notes = []
        with self.assertRaises(OutOfMemoryError) as caught:
            run_decode(vae, latents_of(32, 48), notify=lambda: notes.append("retry"))
        module = load_worker("wan_idle")
        self.assertEqual(len(vae.tiles), len(module.TILE_LIMITS))
        self.assertEqual(len(notes), len(module.TILE_LIMITS) - 1)
        message = load_worker("generate_ai").friendly_error(caught.exception)
        self.assertIn("GPU のメモリーが不足しました", message)
        self.assertIn("秒数や画面サイズを小さく", message)

    def test_other_errors_are_not_retried(self):
        vae = Vae(fail=lambda tile: ValueError("boom"))
        notes = []
        with self.assertRaises(ValueError):
            run_decode(vae, latents_of(32, 48), notify=lambda: notes.append("retry"))
        self.assertEqual(len(vae.tiles), 1)
        self.assertEqual(notes, [])


class Pipe:
    """生成の最後に vae.decode を呼ぶ、パイプラインの代役。"""

    latent_size = (32, 48)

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
        video = self.vae.decode(latents_of(*self.latent_size), return_dict=False)[0]
        frame = Image.new("RGB", (video.shape[-1], video.shape[-2]), (90, 120, 60))
        return SimpleNamespace(frames=[[frame] * kwargs["num_frames"]])


class WorkerRouteTest(unittest.TestCase):
    """ワーカーの 2 つの入口が、VAE の種類に合ったタイル処理を選ぶことを見る。"""

    def modules(self, vae, stages):
        diffusers = ModuleType("diffusers")
        diffusers.AutoencoderKLWan = SimpleNamespace(from_pretrained=lambda *args, **kwargs: vae)
        diffusers.WanImageToVideoPipeline = diffusers.WanPipeline = Pipe
        return {"torch": fake_torch(stages), "diffusers": diffusers}

    def test_wan22_worker_decodes_in_tiles_and_reports_the_retry(self):
        vae = Vae(fail=lambda tile: OutOfMemoryError("CUDA out of memory.") if max(tile.shape[-2:]) > 16 else None)
        stages = []
        module = load_worker("wan_idle")
        config = {"prompt": "idle", "size": (768, 512), "count": 5, "seed": 1}
        with patch.dict(sys.modules, self.modules(vae, [])), patch.dict("os.environ", {}, clear=False) as env:
            env.pop("MOVIEMAKER_WAN22", None)
            frames = module.infer(config, Image.new("RGB", (768, 512)), lambda *args: stages.append(args), lambda text: text)
        self.assertEqual(len(frames), 5)
        self.assertEqual(frames[0].size, (768, 512))
        self.assertTrue(all(max(tile) <= 16 for tile in vae.tiles[1:]), vae.tiles)
        self.assertNotIn("library_tiling", vae.events)
        retries = [detail for name, detail in stages if "やり直して" in detail]
        self.assertEqual(len(retries), 1, stages)
        self.assertIn("GPU のメモリー", retries[0])

    def run_wan_frames(self, vae):
        with patch.dict(sys.modules, self.modules(vae, [])), patch.object(sys, "path", [str(WORKER_DIR), *sys.path]), \
                patch.dict("os.environ", {"MOVIEMAKER_WAN": "local-model", "MOVIEMAKER_WAN_LOCAL_ONLY": "1"}), \
                contextlib.redirect_stdout(io.StringIO()):
            return list(load_worker("generate_ai").wan_frames("a cat walks", (832, 480), 5, 1))

    def test_wan22_model_given_by_the_environment_variable_is_decoded_in_tiles(self):
        # MOVIEMAKER_WAN に Wan 2.2 のモデルの場所を指定した場合。ライブラリーのタイル処理は、この VAE では例外になる。
        vae = Vae()
        frames = self.run_wan_frames(vae)
        self.assertEqual(len(frames), 5)
        self.assertNotIn("library_tiling", vae.events)
        self.assertEqual(len(vae.tiles), 6)

    def test_wan21_model_keeps_the_library_tiling(self):
        vae = Vae(patch_size=None)
        frames = self.run_wan_frames(vae)
        self.assertEqual(len(frames), 5)
        self.assertEqual(vae.events, ["library_tiling"])
        # decode は差し替えず、まるごと 1 回だけ呼ばれる（分けるのはライブラリーの側）。
        self.assertEqual(vae.tiles, [Pipe.latent_size])


try:
    import torch
    from diffusers import AutoencoderKLWan
except Exception:  # AI 用の Python が無い環境（CI）では、本物の VAE を作れない。
    torch = None


@unittest.skipIf(torch is None, "torch と diffusers のある AI 用の Python でだけ動かします。")
class RealVaeTest(unittest.TestCase):
    """本物の AutoencoderKLWan（Wan 2.2 と同じ作りで、極小の重み）で、分けた decode の中身を見る。"""

    def setUp(self):
        torch.manual_seed(0)
        self.vae = AutoencoderKLWan(base_dim=3, z_dim=48, dim_mult=[1, 1, 1, 1], num_res_blocks=1, attn_scales=[],
                                    temperal_downsample=[False, True, True], in_channels=12, out_channels=12,
                                    patch_size=2, is_residual=True, scale_factor_spatial=16,
                                    latents_mean=[0.0] * 48, latents_std=[1.0] * 48).eval()
        torch.manual_seed(1)

    def test_split_decode_is_each_tile_outside_the_overlap_and_a_blend_inside(self):
        module = load_worker("wan_idle")
        # 640x128、5 コマぶんの潜在。横だけ、2 つの区画に分かれる。
        latents = torch.randn(1, 48, 2, 8, 40)
        (_, first_end), (second_start, _) = module.tile_spans(40, module.TILE_LIMITS[0])
        begin, end = second_start * SCALE, first_end * SCALE
        with torch.no_grad():
            whole = self.vae.decode(latents).sample
            first = self.vae.decode(latents[..., :first_end]).sample
            second = self.vae.decode(latents[..., second_start:]).sample
            module.enable_tiling(self.vae)
            self.assertFalse(self.vae.use_tiling)
            split = self.vae.decode(latents, return_dict=False)[0]
            self.assertTrue(torch.equal(self.vae.decode(latents).sample, split))
        self.assertEqual(tuple(split.shape), (1, 3, 5, 128, 640))
        self.assertEqual(tuple(split.shape), tuple(whole.shape))
        self.assertLess(float((split[..., :begin] - first[..., :begin]).abs().max()), 1e-6)
        self.assertLess(float((split[..., end:] - second[..., end - begin:]).abs().max()), 1e-6)
        # 重なりの中は、2 つの区画の値の間にあり、端では、その側の区画の値にほぼ等しい。
        left, right, mixed = first[..., begin:], second[..., :end - begin], split[..., begin:end]
        low, high = torch.minimum(left, right), torch.maximum(left, right)
        self.assertTrue(bool(((mixed >= low - 1e-6) & (mixed <= high + 1e-6)).all()))
        gap = (left - right).abs()
        share = 1 / (end - begin + 1)
        self.assertTrue(bool(((mixed - left).abs()[..., 0] <= gap[..., 0] * share + 1e-6).all()))
        self.assertTrue(bool(((mixed - right).abs()[..., -1] <= gap[..., -1] * share + 1e-6).all()))
        # 重なりの真ん中では、2 つの区画の平均になる。混ぜずに切り替えると、ここがどちらかの値のままになる。
        middle = (end - begin) // 2
        average = (left[..., middle] + right[..., middle]) / 2
        self.assertTrue(bool(((mixed[..., middle] - average).abs() <= gap[..., middle] * share + 1e-6).all()))

    def test_split_decode_keeps_the_frames_and_the_size_of_the_whole_decode(self):
        module = load_worker("wan_idle")
        # 512x448、5 コマぶんの潜在。縦にも横にも分かれる。
        latents = torch.randn(1, 48, 2, 28, 32)
        with torch.no_grad():
            whole = self.vae.decode(latents).sample
            module.enable_tiling(self.vae)
            split = self.vae.decode(latents, return_dict=False)[0]
        self.assertEqual(tuple(split.shape), (1, 3, 5, 448, 512))
        self.assertEqual(tuple(split.shape), tuple(whole.shape))
        self.assertFalse(bool(torch.isnan(split).any()))
        self.assertLessEqual(float(split.abs().max()), 1.0)


if __name__ == "__main__":
    unittest.main()
