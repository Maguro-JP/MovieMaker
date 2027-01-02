"""文章から動画（Wan 2.2 A14B）の処理（moviemaker/wan_a14b.py）と、その取得（wan_a14b_model_store.py）。

本物の重みは約 34 GB あるので、同じ形の小さいモデルを作り、圧縮した重み、差分の重み、2 つの重みの切り替え、mp4 を書くところまでを
CPU で本当に動かす。画の良し悪しは、ここでは分からない。torch と diffusers の無い所では、取得の試験だけを動かす。
"""
import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from moviemaker import vace_model_store, video_model_store, wan21_model_store, wan22_model_store, wan_a14b
from moviemaker import wan_a14b_model_store as model
# I2V builds its shared manifest from T2V at import time. Import before any test mocks T2V.
from moviemaker import wan_i2v_model_store
from test_fine_picture import write_gguf

HERE = Path(__file__).resolve().parent
HAVE = all(importlib.util.find_spec(name) for name in ("torch", "diffusers", "transformers", "safetensors", "tokenizers", "ftfy", "PIL"))
if HAVE:
    import torch

SHAPE = dict(patch_size=[1, 2, 2], num_attention_heads=2, attention_head_dim=128, in_channels=16, out_channels=16, text_dim=32, freq_dim=256,
             ffn_dim=512, num_layers=2, cross_attn_norm=True, qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024)


def half(values):
    return values.to(torch.float16).contiguous().view(torch.uint8).view(len(values), -1)


def packed(value, kind):
    """重みを、配布元と同じ形（11 は 3 ビット、12 は 4 ビット、13 は 5 ビット、14 は 6 ビット、1 は 16 ビット）に圧縮する。圧縮した中身と、読んだときの正しい値を返す。"""
    if kind == 1:
        value = value.to(torch.float16).contiguous()
        return value.numpy().tobytes(), value.float()
    rows = value.contiguous().view(-1, 256)
    pairs = lambda q: q[..., :q.shape[-1] // 2] | q[..., q.shape[-1] // 2:] << 4
    if kind == 12:  # 値 = 倍率 × 目盛り − 下駄。中の 8 つの倍率は、どれも 1 にする
        low = (-rows.amin(1, keepdim=True)).clamp_min(0).to(torch.float16).float()
        step = ((rows.amax(1, keepdim=True) + low) / 15).to(torch.float16).float()
        q = ((rows + low) / step).round().clamp(0, 15).to(torch.uint8)
        ones = torch.tensor([1] * 8 + [0x11] * 4, dtype=torch.uint8).expand(len(rows), -1)
        raw = torch.cat([half(step), half(low), ones, pairs(q.view(-1, 4, 64)).flatten(1)], 1)
        return raw.numpy().tobytes(), (q.float() * step - low).view(value.shape)
    spread = lambda q: sum(q.view(-1, 8, 32)[:, bit] << bit for bit in range(8)).to(torch.uint8)  # 1 ビットずつを、8 つ飛びに詰める
    if kind == 13:  # 4 ビットの物に、5 ビット目の並びが加わる
        low = (-rows.amin(1, keepdim=True)).clamp_min(0).to(torch.float16).float()
        step = ((rows.amax(1, keepdim=True) + low) / 31).to(torch.float16).float()
        q = ((rows + low) / step).round().clamp(0, 31).to(torch.uint8)
        ones = torch.tensor([1] * 8 + [0x11] * 4, dtype=torch.uint8).expand(len(rows), -1)
        raw = torch.cat([half(step), half(low), ones, spread(q >> 4), pairs((q & 15).view(-1, 4, 64)).flatten(1)], 1)
        return raw.numpy().tobytes(), (q.float() * step - low).view(value.shape)
    if kind == 11:  # 中の 16 個の倍率は、どれも 1（32 の下駄を履いた 33）にする
        step = (rows.abs().amax(1, keepdim=True) / 4).to(torch.float16).float()
        q = ((rows / step).round() + 4).clamp(0, 7).to(torch.uint8)
        fine = (q & 3).view(-1, 2, 4, 32)
        low = fine[:, :, 0] | fine[:, :, 1] << 2 | fine[:, :, 2] << 4 | fine[:, :, 3] << 6
        ones = torch.tensor([0x11] * 8 + [0xAA] * 4, dtype=torch.uint8).expand(len(rows), -1)
        raw = torch.cat([spread(q >> 2), low.flatten(1), ones, half(step)], 1)
        return raw.numpy().tobytes(), ((q.float() - 4) * step).view(value.shape)
    step = (rows.abs().amax(1, keepdim=True) / 31).to(torch.float16).float()
    q = ((rows / step).round() + 32).clamp(0, 63).to(torch.uint8)
    fine = q.view(-1, 2, 4, 32) >> 4
    high = fine[:, :, 0] | fine[:, :, 1] << 2 | fine[:, :, 2] << 4 | fine[:, :, 3] << 6
    raw = torch.cat([pairs((q & 15).view(-1, 2, 128)).flatten(1), high.flatten(1), torch.ones(len(rows), 16, dtype=torch.uint8), half(step)], 1)
    return raw.numpy().tobytes(), ((q.float() - 32) * step).view(value.shape)


def publisher_names():
    """配布元の重みの名前と形。"""
    wide, deep = SHAPE["num_attention_heads"] * SHAPE["attention_head_dim"], SHAPE["ffn_dim"]
    made = {"patch_embedding.weight": (wide, 16, 1, 2, 2), "patch_embedding.bias": (wide,), "head.head.weight": (64, wide), "head.head.bias": (64,),
            "head.modulation": (1, 2, wide)}
    for name, out, into in (("text_embedding.0", wide, 32), ("text_embedding.2", wide, wide), ("time_embedding.0", wide, 256),
                            ("time_embedding.2", wide, wide), ("time_projection.1", wide * 6, wide)):
        made[name + ".weight"], made[name + ".bias"] = (out, into), (out,)
    for at in range(SHAPE["num_layers"]):
        block = f"blocks.{at}."
        made[block + "modulation"] = 1, 6, wide
        made[block + "norm3.weight"] = made[block + "norm3.bias"] = (wide,)
        for part in ("self_attn", "cross_attn"):
            for name in "qkvo":
                made[f"{block}{part}.{name}.weight"], made[f"{block}{part}.{name}.bias"] = (wide, wide), (wide,)
            made[f"{block}{part}.norm_q.weight"] = made[f"{block}{part}.norm_k.weight"] = (wide,)
        for name, out, into in (("ffn.0", deep, wide), ("ffn.2", wide, deep)):
            made[f"{block}{name}.weight"], made[f"{block}{name}.bias"] = (out, into), (out,)
    return made


def eight(value, scaled):
    """8 ビットの小数にした重みと、倍率と、読んだときの正しい値。"""
    scale = value.abs().max() / 448 if scaled else torch.tensor(1.0)  # 448 は、この形で表せるいちばん大きい値
    small = (value / scale).to(torch.float8_e4m3fn)
    return small, scale, small.float() * scale


def write_painter(root, weights, fast, seed, form=None):
    """片方の重みを書き、差分を足し終えた正しい重み（配布元の名前から値へ）を返す。

    form は、別の圧縮と形式。11 と 13 は GGUF の 3 ビットと 5 ビット、"fp8" と "fp8_scaled" は safetensors。省くと配布元の組み合わせ。"""
    from safetensors.torch import save_file
    front = {"fp8": "diffusion_model.", "fp8_scaled": "model.diffusion_model."}.get(form)
    maker, tensors, right, extra = torch.Generator().manual_seed(seed), {}, {}, {}
    for name, shape in publisher_names().items():
        value = torch.randn(shape, generator=maker) * (1 if len(shape) == 1 and "norm" in name else shape[-1] ** -0.5)
        kind = 1 if len(shape) != 2 or shape[-1] % 256 or not name.startswith("blocks") else form if isinstance(form, int) else 14 if ".v." in name or "ffn.2" in name else 12
        if front is None:
            data, right[name] = packed(value, kind)
            tensors[name] = shape, kind, data
        elif form == "fp8" or kind != 1:
            tensors[front + name], scale, right[name] = eight(value, form == "fp8_scaled")
            if form == "fp8_scaled":  # 倍率の形は、配る人によって、数 1 つか、長さ 1 の並び
                stem = front + name.removesuffix(".weight")
                tensors[stem + ".scale_weight"] = scale if ".q." in name else scale.view(1)
                tensors[stem + ".scale_input"] = torch.tensor(1.0)
        else:
            tensors[front + name] = value.half()
            right[name] = value.half().float()
        if name.startswith("blocks") and len(shape) == 2:  # 差分は、注意と全結合の層にだけ付く
            down, up = torch.randn(4, shape[1], generator=maker) * 0.3, torch.randn(shape[0], 4, generator=maker) * 0.3
            stem = "diffusion_model." + name.removesuffix(".weight")
            extra.update({stem + ".lora_down.weight": down, stem + ".lora_up.weight": up, stem + ".alpha": torch.tensor(1)})
            right[name] = right[name] + 0.25 * up @ down  # 倍率は、alpha 1 ÷ 階数 4
    if front is None:
        write_gguf(root / weights, tensors)
    else:
        if form == "fp8_scaled":
            tensors[front + "scaled_fp8"] = torch.zeros(0, dtype=torch.float8_e4m3fn)
        (root / weights).parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(root / weights), metadata={"format": "pt"})
    save_file(extra, str(root / fast))
    return right


def write_reader(root, count=3):
    """文を読む部品と語彙。比べるための transformers のモデルを返す。"""
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import UMT5Config, UMT5EncoderModel
    folder = root / "text_encoder"
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(3)
    config = UMT5Config(vocab_size=16, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4, dropout_rate=0.0, feed_forward_proj="gated-gelu")
    reader = UMT5EncoderModel(config).eval()
    (folder / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    weights = {name: value.to(torch.bfloat16 if count == 3 else torch.float32).contiguous().clone() for name, value in reader.state_dict().items()
               if name != "encoder.embed_tokens.weight"}
    names = sorted(weights)
    for at in range(count):
        save_file({name: weights[name] for name in names[at::count]}, str(folder / f"model-{at + 1:05d}-of-{count:05d}.safetensors"))
    reader.load_state_dict({**{name: value.float() for name, value in weights.items()}, "encoder.embed_tokens.weight": weights["shared.weight"].float()})
    vocab = {word: at for at, word in enumerate(("<pad>", "</s>", "<unk>", "a", "cat", "runs", "in", "the", "rain"))}
    words = Tokenizer(models.WordLevel(vocab, "<unk>"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()
    words.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    (root / "tokenizer").mkdir(exist_ok=True)
    words.save(str(root / "tokenizer/tokenizer.json"))
    (root / "tokenizer/tokenizer_config.json").write_text(json.dumps(
        {"tokenizer_class": "T5Tokenizer", "pad_token": "<pad>", "eos_token": "</s>", "unk_token": "<unk>", "extra_ids": 0}), encoding="utf-8")
    return reader


def write_own_reader(path, reader):
    """文を読む部品を、ほかのアプリの 1 つのファイルの形で書く。reader の重みも、書いた値に合わせる。"""
    from safetensors.torch import save_file
    tensors = {"scaled_fp8": torch.zeros(0, dtype=torch.float8_e4m3fn), "spiece_model": torch.zeros(9, dtype=torch.uint8)}
    right = {}
    for name, value in reader.state_dict().items():
        if name == "encoder.embed_tokens.weight":
            continue
        if value.ndim == 2 and "bias" not in name:
            tensors[name], scale, right[name] = eight(value, True)
            tensors[name.removesuffix("weight") + "scale_weight"] = scale
        else:
            tensors[name], right[name] = value.half().contiguous(), value.half().float()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))
    reader.load_state_dict({**right, "encoder.embed_tokens.weight": right["shared.weight"]})


def write_model(root):
    """作成の処理が読む一式を、小さく作る。前半と後半の、正しい重みを返す。"""
    from diffusers import AutoencoderKLWan
    (root / "transformer").mkdir(parents=True)
    (root / wan_a14b.SHAPE).write_text(json.dumps({"_class_name": "WanTransformer3DModel", **SHAPE}), encoding="utf-8")
    right = [write_painter(root, *names, seed) for seed, names in enumerate(((wan_a14b.HIGH, wan_a14b.HIGH_FAST), (wan_a14b.LOW, wan_a14b.LOW_FAST)))]
    write_reader(root)
    torch.manual_seed(4)
    AutoencoderKLWan(base_dim=8, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1).save_pretrained(root / "vae")
    return right


def reference(right):
    """diffusers のモデルに、差分を足し終えた重みを、ふつうに入れた物。"""
    from diffusers import WanTransformer3DModel
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
    made = WanTransformer3DModel(**SHAPE).eval()
    made.load_state_dict(convert_wan_transformer_to_diffusers(dict(right)))
    return made


@unittest.skipUnless(HAVE, "AI 用の部品がありません")
class PaintTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(wan_a14b, "gpu", lambda: "cpu"))
        self.enterContext(mock.patch.object(wan_a14b, "WORK", "float32"))  # CPU によっては、BF16 の計算でプロセスごと止まる

    def test_the_answer_is_the_one_of_the_reference_model(self):
        """圧縮の戻し方、差分の足し方、重みの名前のどれが違っても、止まらずに崩れた映像になる。参照の実装の答えと、数で比べる。"""
        right = write_model(self.root)
        picture, words = torch.randn(1, 16, 3, 8, 6), torch.randn(1, 12, 32)
        answers = []
        for names, weights in zip(((wan_a14b.HIGH, wan_a14b.HIGH_FAST), (wan_a14b.LOW, wan_a14b.LOW_FAST)), right):
            # 値を戻す区切りと、点の区切りを小さくしても、答えは変わらない
            for piece, tokens in ((wan_a14b.PIECE, wan_a14b.TOKENS), (1024, 7)):
                with self.subTest(names=names, piece=piece), torch.inference_mode(), mock.patch.multiple(wan_a14b, PIECE=piece, TOKENS=tokens):
                    painter = wan_a14b.Painter(self.root, *names, torch.device("cpu"), torch.float32)
                    self.addCleanup(painter.close)
                    found = painter(picture, words, 937.5)
                    expected = reference(weights)(picture, torch.tensor([937.5]), words, return_dict=False)[0]
                    self.assertLess(float((found - expected).norm() / expected.norm()), 1e-4)
            answers.append(expected)
        self.assertGreater(float((answers[0] - answers[1]).norm() / answers[0].norm()), 0.1)  # 2 つの重みは別物

    def test_the_difference_weights_change_the_answer(self):
        """差分が効いていないと、4 回の計算では仕上がらない。"""
        write_model(self.root)
        picture, words, found = torch.randn(1, 16, 1, 8, 8), torch.randn(1, 5, 32), []
        for change in (False, True):
            with torch.inference_mode(), mock.patch.object(wan_a14b.Source, "take", self.without) if change else mock.MagicMock():
                painter = wan_a14b.Painter(self.root, wan_a14b.HIGH, wan_a14b.HIGH_FAST, torch.device("cpu"), torch.float32)
                self.addCleanup(painter.close)
                found.append(painter(picture, words, 1000.0))
        self.assertGreater(float((found[0] - found[1]).norm() / found[0].norm()), 0.01)

    @staticmethod
    def without(source, part, device, dtype):
        file, name = source.found[part]
        return wan_a14b.restore(file.packed(name), device, dtype)

    def test_the_words_become_the_same_numbers_as_the_reference_model(self):
        """3 つに分けた物でも、取得済みの 5 つに分けた物でも、同じ読み方になる。語の無い所は 0。"""
        for count in (3, 5):
            root = self.root / str(count)
            reader = write_reader(root, count)
            with self.subTest(count=count), torch.inference_mode():
                found = wan_a14b.read_prompt(root, "a  cat runs", torch.device("cpu"))
                right = reader(torch.tensor([[3, 4, 5, 1]]), torch.ones(1, 4)).last_hidden_state
                self.assertEqual(tuple(found.shape), (1, 512, 32))
                self.assertLess(float((found[:, :4] - right).abs().max()), 1e-4)
                self.assertEqual(float(found[:, 4:].abs().max()), 0)

    def test_the_times_and_the_switch_are_the_ones_of_the_publisher(self):
        for found, right in zip(wan_a14b.times(), (1, 0.9375, 5 / 6, 0.625, 0), strict=True):
            self.assertAlmostEqual(found, right)
        write_model(self.root)
        used, real = [], wan_a14b.Painter

        class Watched(real):
            def __init__(painter, root, weights, fast, *rest):
                painter.opened = weights, fast
                self.assertTrue(all(one.closed for one in opened))  # 前半と後半は、同時に開かない
                super().__init__(root, weights, fast, *rest)
                opened.extend(file.stream for file in painter.files)

            def __call__(painter, picture, words, time):
                used.append((*painter.opened, round(time, 1)))
                return super().__call__(picture, words, time)

        opened, said = [], []
        with mock.patch.object(wan_a14b, "Painter", Watched):
            made = wan_a14b.frames(self.root, "a cat", (32, 32), 5, 1, lambda *text: said.append(text))
        self.assertEqual(used, [(wan_a14b.HIGH, wan_a14b.HIGH_FAST, 1000.0), (wan_a14b.HIGH, wan_a14b.HIGH_FAST, 937.5),
                                (wan_a14b.LOW, wan_a14b.LOW_FAST, 833.3), (wan_a14b.LOW, wan_a14b.LOW_FAST, 625.0)])
        self.assertTrue(all(one.closed for one in opened))
        self.assertEqual((len(made), made[0].size), (5, (32, 32)))
        self.assertEqual([detail for _, detail in said if "ステップ" in detail], [f"{at} / 4 ステップ" for at in (1, 2, 3, 4)])

    def test_the_whole_calculation_is_the_one_of_the_reference_loop(self):
        """2 つの重みを替えながら、ノイズから映像になるまでの値を、参照のモデルで同じ手順を踏んだ物と比べる。"""
        from diffusers import AutoencoderKLWan
        high, low = map(reference, write_model(self.root))
        kept = []
        with mock.patch.object(wan_a14b, "_show", lambda root, picture, notify: kept.append(picture) or []), \
                mock.patch.object(wan_a14b, "WORK", "float32"):
            wan_a14b.frames(self.root, "a cat", (32, 32), 5, 9, lambda *_: None)
        with torch.inference_mode():
            words = wan_a14b.read_prompt(self.root, "a cat", torch.device("cpu"))
            picture = torch.randn(1, 16, 2, 4, 4, generator=torch.Generator().manual_seed(9))
            for painter, now, after in ((high, 1, .9375), (high, .9375, 5 / 6), (low, 5 / 6, .625), (low, .625, 0)):
                picture = picture + (after - now) * painter(picture, torch.tensor([now * 1000]), words, return_dict=False)[0]
            self.assertLess(float((kept[0] - picture).norm() / picture.norm()), 1e-3)
            vae = AutoencoderKLWan.from_pretrained(self.root / "vae")
            mean, spread = (torch.tensor(value).view(1, 16, 1, 1, 1) for value in (vae.config.latents_mean, vae.config.latents_std))
            video = vae.decode(picture * spread + mean, return_dict=False)[0]
            shown = wan_a14b._show(self.root, picture, lambda: None)
        from PIL import Image
        import numpy
        right = ((video[0, :, 0].permute(1, 2, 0) / 2 + .5).clamp(0, 1) * 255).round().numpy().astype(numpy.uint8)
        self.assertLessEqual(numpy.abs(numpy.asarray(shown[0]).astype(int) - numpy.asarray(Image.fromarray(right)).astype(int)).max(), 1)

    def test_a_missing_or_mismatched_weight_is_told_as_a_broken_model(self):
        """足りない重みや合わない差分を黙って飛ばすと、崩れた映像になるだけで、取り直しが始まらない。"""
        from safetensors.torch import load_file, save_file
        write_model(self.root)
        path = self.root / wan_a14b.HIGH_FAST
        whole = load_file(str(path))
        first = next(name for name in whole if name.endswith(".lora_up.weight"))
        cases = {"片方だけ": {name: value for name, value in whole.items() if name != first},
                 "知らない名前": {**whole, "diffusion_model.blocks.9.ffn.0.lora_up.weight": torch.zeros(2, 2)},
                 "形の違い": {**whole, first: torch.zeros(3, 4)}}
        for name, weights in cases.items():
            save_file(weights, str(path))
            with self.subTest(name), self.assertRaises(wan_a14b.Damaged) as raised:
                wan_a14b.Painter(self.root, wan_a14b.HIGH, wan_a14b.HIGH_FAST, torch.device("cpu"), torch.float32)
            self.assertTrue(raised.exception.model_broken)
        for data in (b"", path.read_bytes()[:-100], b"\xff" * 64):
            path.write_bytes(data)
            with self.subTest(size=len(data)), self.assertRaises(wan_a14b.Damaged):
                wan_a14b.Plain(path)

    def test_a_full_gpu_is_told_with_what_to_do(self):
        write_model(self.root)
        with mock.patch.object(wan_a14b, "Painter", side_effect=RuntimeError("CUDA out of memory. Tried to allocate")), \
                self.assertRaises(ValueError) as raised:
            wan_a14b.frames(self.root, "a cat", (32, 32), 5, 1, lambda *_: None)
        self.assertEqual(str(raised.exception), wan_a14b.FULL)
        self.assertIn("12 GB", wan_a14b.FULL)

    def test_a_gpu_too_small_for_the_size_still_makes_the_movie(self):
        """メモリーの少ない GPU で、長い計算のあとに何も残らないのを避ける。"""
        write_model(self.root)
        tried, real, said = [], wan_a14b.Painter, []

        class Small(real):
            def __call__(painter, picture, words, time):
                tried.append(tuple(picture.shape[-2:]))
                if picture.shape[-1] > 6:
                    raise RuntimeError("CUDA out of memory. Tried to allocate")
                return super().__call__(picture, words, time)

        with mock.patch.object(wan_a14b, "Painter", Small):
            made = wan_a14b.frames(self.root, "a cat", (64, 32), 5, 1, lambda *text: said.append(text))
        self.assertEqual(tried[:2], [(4, 8), (4, 6)])
        self.assertEqual((len(made), made[0].size), (5, (48, 32)))
        self.assertTrue(any("縮めて描き直しています" in detail for _, detail in said))
        self.assertEqual(said[-1][0], wan_a14b.DREW_SMALL)
        self.assertIn("48×32", said[-1][1])

    def test_smaller_sizes_keep_the_shape_the_model_takes(self):
        for size in ((832, 480), (480, 832), (624, 624)):
            sizes = wan_a14b.smaller_sizes(size)
            self.assertEqual((sizes[0], len(sizes)), (size, 3))
            for width, height in sizes:
                self.assertEqual((width % 16, height % 16), (0, 0))
                self.assertLess(abs(width / height / (size[0] / size[1]) - 1), .05)

    def test_an_error_other_than_memory_is_not_tried_again(self):
        write_model(self.root)
        with mock.patch.object(wan_a14b, "Painter", side_effect=RuntimeError("cuFFT error")) as painter, self.assertRaisesRegex(RuntimeError, "cuFFT"):
            wan_a14b.frames(self.root, "a cat", (64, 32), 5, 1, lambda *_: None)
        self.assertEqual(painter.call_count, 1)

    def test_an_unfetched_model_is_told_with_where_to_get_it(self):
        for root in (None, "", self.root / "無い"):
            with self.subTest(root=root), self.assertRaisesRegex(ValueError, "モデル一覧…"):
                wan_a14b.frames(root, "a cat", (32, 32), 5, 1, lambda *_: None)


SMALL_PAINTER = dict(width=256, deep=512, text=32, layers=2)
SMALL_READER = dict(words=16, width=32, deep=64, heads=4, layers=2)


@unittest.skipUnless(HAVE, "AI 用の部品がありません")
class OwnTest(unittest.TestCase):
    """ほかのアプリで使っている、別の圧縮と形式のファイルを、元の場所から読む。"""

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.object(wan_a14b, "gpu", lambda: "cpu"))
        self.enterContext(mock.patch.object(wan_a14b, "WORK", "float32"))  # CPU によっては、BF16 の計算でプロセスごと止まる
        self.enterContext(mock.patch.multiple(model, _PAINTER=SMALL_PAINTER, _READER=SMALL_READER))
        self.cache, self.mine = self.folder / "hub", self.folder / "ほかのアプリ"
        self.root = model.snapshot_root(self.cache)

    def write(self, form):
        """アプリの一式を作り、大きい重みを、手元の別の形の物に替える。前半と後半の正しい重みと、文を読む部品を返す。"""
        shutil.rmtree(self.root, ignore_errors=True)
        write_model(self.root)
        ending = ".gguf" if isinstance(form, int) else ".safetensors"
        paths = [self.mine / f"wan2.2_t2v_{name}_noise_14B_{form}{ending}" for name in ("high", "low")]
        right = [write_painter(self.root, path, fast, seed, form)
                 for seed, (path, fast) in enumerate(zip(paths, (wan_a14b.HIGH_FAST, wan_a14b.LOW_FAST)))]
        reader = write_reader(self.root)
        write_own_reader(self.mine / "umt5.safetensors", reader)
        for path in (*self.root.glob("transformer/*.gguf"), *self.root.glob("text_encoder/*.safetensors")):
            path.unlink()
        return right, reader, [*paths, self.mine / "umt5.safetensors"]

    def test_every_form_gives_the_answer_of_the_reference_model(self):
        """形式ごとに、文を読む所から映像になるまでを、参照のモデルで同じ手順を踏んだ物と、数で比べる。"""
        for form in (11, 13, "fp8", "fp8_scaled"):
            with self.subTest(form=form):
                right, reader, paths = self.write(form)
                before = {path: path.read_bytes() for path in paths}
                self.assertEqual(model.use_own(paths, self.cache), dict(zip(("high", "low", "reader"), map(str, paths))))
                kept = []
                with mock.patch.object(wan_a14b, "_show", lambda root, picture, notify: kept.append(picture) or []), \
                        mock.patch.object(wan_a14b, "WORK", "float32"):
                    wan_a14b.frames(self.root, "a cat", (32, 32), 5, 9, lambda *_: None)
                high, low = map(reference, right)
                with torch.inference_mode():
                    words = torch.zeros(1, 512, 32)
                    words[:, :3] = reader(torch.tensor([[3, 4, 1]]), torch.ones(1, 3)).last_hidden_state
                    picture = torch.randn(1, 16, 2, 4, 4, generator=torch.Generator().manual_seed(9))
                    for painter, now, after in ((high, 1, .9375), (high, .9375, 5 / 6), (low, 5 / 6, .625), (low, .625, 0)):
                        picture = picture + (after - now) * painter(picture, torch.tensor([now * 1000]), words, return_dict=False)[0]
                self.assertLess(float((kept[0] - picture).norm() / picture.norm()), 1e-3)
                self.assertEqual({path: path.read_bytes() for path in paths}, before)
                self.assertFalse(list(self.root.glob("transformer/*.gguf")))  # 写していない

    def test_a_lost_or_broken_own_file_is_told_with_what_to_do(self):
        _, _, paths = self.write("fp8")
        model.use_own(paths, self.cache)
        paths[1].write_bytes(b"\xff" * paths[1].stat().st_size)  # 大きさは同じまま、中身だけが壊れた物
        with self.assertRaises(ValueError) as raised:
            wan_a14b.frames(self.root, "a cat", (32, 32), 5, 1, lambda *_: None)
        self.assertIn(str(paths[1]), str(raised.exception))
        self.assertFalse(getattr(raised.exception, "model_broken", False))  # アプリの一式の照合では直らない
        paths[1].unlink()
        with self.assertRaisesRegex(ValueError, "モデル一覧…"):
            wan_a14b.frames(self.root, "a cat", (32, 32), 5, 1, lambda *_: None)


@unittest.skipUnless(HAVE, "AI 用の部品がありません")
class MovieTest(unittest.TestCase):
    """アプリの側から頼み、別のプロセスで描かせ、mp4 を受け取るところまで。"""

    def lend(self, name, module):
        """この試験の間だけ、name の部品として module を読ませる。mock.patch.dict だと、間に読み込まれた PyTorch の部品まで消えてしまう。"""
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name, None)

    def test_a_movie_is_written_from_a_sentence(self):
        from moviemaker import ai_movie
        if not importlib.util.find_spec("PySide6"):  # AI 用の Python には、画面の部品が無い。保存先の用意だけを差し替える
            self.lend("moviemaker.save_location", SimpleNamespace(ready_work_folder=lambda path: None, saving=lambda **_: contextlib.nullcontext()))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        root, worker, out = folder / "model", folder / "worker.py", folder / "できた動画.mp4"
        write_model(root)
        # GPU の有無、途中の値の型、映像の寸法だけを差し替える。ほかは、本番と同じプログラムを動かす
        worker.write_text(f"""import json, sys
sys.path.insert(0, {str(HERE / 'moviemaker')!r})
import generate_ai, wan_a14b
wan_a14b.gpu = lambda: "cpu"
wan_a14b.WORK = "float32"
generate_ai.wan_size = lambda size, reference: (48, 32)
generate_ai.main(json.loads(sys.stdin.buffer.readline()))
""", encoding="utf-8")
        said = []
        request = SimpleNamespace(prompt="a cat runs in the rain", size=(48, 32), seconds=1, fps=16, engine="wan14", source="", seed=5, density=2,
                                  crf=18, motion=1)
        with mock.patch.dict(os.environ, {"MOVIEMAKER_WAN14": str(root), "MOVIEMAKER_AI_PYTHON": sys.executable}), \
                mock.patch.object(ai_movie, "_worker", return_value=str(worker)):
            frame = ai_movie.generate(request, out, lambda: None, lambda *text: said.append(text))
        self.assertEqual((frame.width, frame.height), (48, 32))
        self.assertIn(("動画生成", "4 / 4 ステップ"), said)
        shown = subprocess.run([ai_movie.FFMPEG, "-v", "error", "-i", str(out), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True)
        size = 48 * 32 * 3
        self.assertEqual(len(shown.stdout), 16 * size)
        self.assertGreater(len({shown.stdout[at:at + size] for at in range(0, 16 * size, size)}), 1)  # 止まった絵ではない

    def test_the_type_used_on_the_gpu_goes_through_every_step(self):
        """本番の BF16 で、型の食い違いが無いこと。

        本番の計算は GPU でする。ここでは CPU で代わりに計算するので、PyTorch の BF16 の部品が CPU に無い命令を使うと、
        プロセスごと止まる（0xC000001D）。別のプロセスで動かし、その止まり方だけを、PC の側の理由として見分ける。"""
        root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "model"
        write_model(root)
        self.assertEqual(wan_a14b.WORK, "bfloat16")
        done = subprocess.run([sys.executable, "-c", f"""import sys
sys.path.insert(0, {str(HERE / 'moviemaker')!r})
import wan_a14b
wan_a14b.gpu = lambda: "cpu"
print("frames:", len(wan_a14b.frames({str(root)!r}, "a cat", (32, 32), 5, 1, lambda *_: None)))
"""], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode & 0xFFFFFFFF == 0xC000001D or done.returncode == -4:
            self.skipTest("この PC の CPU では、PyTorch の BF16 の計算を動かせません")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("frames: 5", done.stdout)

    def test_without_a_gpu_it_stops_before_the_long_work(self):
        from moviemaker import generate_ai
        self.lend("wan_a14b", wan_a14b)
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
                mock.patch.object(generate_ai, "translate") as translate, self.assertRaisesRegex(ValueError, "NVIDIA GPU"):
            generate_ai.main(dict(engine="wan14", prompt="猫", size=(832, 480), count=17, seed=1, folder="."))
        translate.assert_not_called()


def small(item, data):
    return dataclasses.replace(item, size=len(data), sha256=hashlib.sha256(data).hexdigest())


class ReaderChoiceTest(unittest.TestCase):
    def test_worker_uses_the_complete_reader_variant_accepted_by_the_store(self):
        from moviemaker import local_video, wan_i2v_model_store
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp).resolve()
            for module, engine, profile in ((model, "wan14", "wan22-a14b"),
                                             (wan_i2v_model_store, "wan14i", "wan22-i2v-a14b")):
                with self.subTest(engine=engine), contextlib.ExitStack() as stack:
                    data = {}
                    for item in (*module._FILES, *module._FULL_FILES):
                        if item.path == wan_a14b.SHAPE:
                            data[item.path] = json.dumps({"in_channels": module.INPUTS, "out_channels": 16}).encode()
                        elif item.path.startswith("text_encoder/model-"):
                            # A valid small safetensors file, parsed by the real worker without torch.
                            header = json.dumps({item.path: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
                            data[item.path] = struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0)
                        else:
                            data[item.path] = item.path.encode()
                    files, full = (tuple(small(item, data[item.path]) for item in group) for group in (module._FILES, module._FULL_FILES))
                    stack.enter_context(mock.patch.multiple(module, _FILES=files, _FULL_FILES=full))
                    primary = [item for item in files if item.path.startswith("text_encoder/model-")]
                    alternate = [item for item in full if item.path.startswith("text_encoder/model-")]
                    sizes = {3: tuple(item.size for item in primary), 5: tuple(item.size for item in alternate)}
                    stack.enter_context(mock.patch.object(wan_a14b, "READER_SIZES", sizes))
                    root = module.snapshot_root(cache)
                    for item in (*files, *full):
                        path = root / item.path
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(data[item.path])
                    broken = root / primary[1].path
                    broken.write_bytes(data[primary[1].path][:-1])  # all 3 names exist, one is truncated
                    self.assertTrue(module.fetched(root))
                    self.assertEqual(module.verified_root(cache), root)
                    module.require_complete(root)
                    env = {}
                    local_video.configure({"engine": engine, "model_profile": profile, "model_path": str(root)}, env)
                    chosen = wan_a14b.reader_files(Path(env[local_video.ENV_KEYS[engine]]))
                    self.assertEqual(chosen, [root / item.path for item in alternate])
                    for path in chosen:
                        with wan_a14b.opened(path) as opened:
                            self.assertEqual(len(opened.places), 1)
                    self.assertEqual(broken.read_bytes(), data[primary[1].path][:-1])
                    # Do not switch away from a checked 5-shard set just because names reappear.
                    # A new full verification may prefer a restored 3-shard set; no data is removed.
                    broken.write_bytes(data[primary[1].path])
                    self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in alternate])
                    self.assertEqual(module.verified_root(cache), root)
                    self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in primary])
                    # A same-size symlink is not accepted as an app-managed shard, but an ordinary
                    # full alternative remains usable. Skip this subcase if the OS refuses symlinks.
                    linked = cache / f"{engine}-linked.safetensors"
                    linked.write_bytes(data[primary[1].path])
                    broken.unlink()
                    try:
                        broken.symlink_to(linked)
                    except OSError:
                        broken.write_bytes(data[primary[1].path])
                    else:
                        self.assertEqual(module.verified_root(cache), root)
                        self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in alternate])
                        self.assertTrue(broken.is_symlink())
                        broken.unlink()
                        broken.write_bytes(data[primary[1].path])
                    # User-owned model still takes priority over both official variants.
                    owned = cache / f"{engine}-user.safetensors"
                    owned.write_bytes(data[primary[0].path])
                    (root / wan_a14b.OWN).write_text(json.dumps({"reader": str(owned), "sizes": {"reader": owned.stat().st_size}}), encoding="utf8")
                    self.assertEqual(wan_a14b.reader_files(root), [owned])

    def test_custom_reader_sizes_remain_supported(self):
        # A user-supplied folder need not have the byte lengths of the official model.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "text_encoder/model-00001-of-00003.safetensors"
            first.parent.mkdir()
            paths = [first.with_name(f"model-{at:05d}-of-00003.safetensors") for at in range(1, 4)]
            for path in paths:
                path.write_bytes(b"custom")
            self.assertEqual(wan_a14b.reader_files(root), paths)

    def test_pinned_reader_sizes_are_shared_by_both_model_manifests(self):
        expected = {3: (4935812536, 4983103192, 1442935480),
                    5: (4972389712, 4899225672, 4966309504, 4999880704, 2885866152)}
        self.assertEqual(wan_a14b.READER_SIZES, expected)
        for module in (model, wan_i2v_model_store):
            for count, files in ((3, module._FILES), (5, module._FULL_FILES)):
                self.assertEqual(tuple(item.size for item in files if item.path.startswith("text_encoder/model-")), expected[count])


class HashReaderChoiceTest(unittest.TestCase):
    """Both sets have the right sizes, but only the 5-shard reader is byte-correct."""

    def setup_model(self, module, stack, cache):
        data = {}
        for item in (*module._FILES, *module._FULL_FILES):
            if item.path == wan_a14b.SHAPE:
                data[item.path] = json.dumps({"in_channels": module.INPUTS, "out_channels": 16}).encode()
            elif item.path.startswith("text_encoder/model-"):
                header = json.dumps({item.path: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
                data[item.path] = struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0)
            else:
                data[item.path] = item.path.encode()
        files, full = (tuple(small(item, data[item.path]) for item in group) for group in (module._FILES, module._FULL_FILES))
        stack.enter_context(mock.patch.multiple(module, _FILES=files, _FULL_FILES=full))
        primary = [item for item in files if item.path.startswith("text_encoder/model-")]
        alternate = [item for item in full if item.path.startswith("text_encoder/model-")]
        stack.enter_context(mock.patch.object(wan_a14b, "READER_SIZES", {3: tuple(item.size for item in primary), 5: tuple(item.size for item in alternate)}))
        root = module.snapshot_root(cache)
        for item in (*files, *full):
            path = root / item.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data[item.path])
        broken = root / primary[1].path
        broken.write_bytes(b"?" * len(data[primary[1].path]))
        return root, broken, data, primary, alternate

    def test_declared_reader_choice_survives_selection_and_worker_restart(self):
        from moviemaker import local_video, wan_i2v_model_store
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp).resolve()
            for module, engine, profile in ((model, "wan14", "wan22-a14b"), (wan_i2v_model_store, "wan14i", "wan22-i2v-a14b")):
                with self.subTest(engine=engine), contextlib.ExitStack() as stack:
                    root, broken, data, primary, alternate = self.setup_model(module, stack, cache)
                    self.assertTrue(video_model_store.files_present(root, module._FILES))
                    self.assertTrue(video_model_store.files_present(root, module._FULL_FILES))
                    with mock.patch.object(video_model_store, "_check", wraps=video_model_store._check) as checks:
                        self.assertEqual(module.verified_root(cache), root)
                    # The common files were not read a second time during fallback.
                    paths = [call.args[1].path for call in checks.call_args_list]
                    self.assertEqual(len(paths), len(set(paths)))
                    self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))
                    env = {}
                    with mock.patch.object(video_model_store, "_hash_open", side_effect=AssertionError("no per-job hashing")):
                        local_video.configure({"engine": engine, "model_profile": profile, "model_path": str(root)}, env)
                        self.assertEqual(wan_a14b.reader_files(env[local_video.ENV_KEYS[engine]]), [root / item.path for item in alternate])
                    # Run the same worker module in a fresh interpreter to exclude an in-memory selection.
                    sizes = json.dumps(wan_a14b.READER_SIZES)
                    code = ("import json,sys,wan_a14b; wan_a14b.READER_SIZES={int(k):tuple(v) for k,v in json.loads(sys.argv[2]).items()};"
                            "print(json.dumps([p.name for p in wan_a14b.reader_files(sys.argv[1])]))")
                    got = subprocess.check_output([sys.executable, "-c", code, str(root), sizes], cwd=HERE / "moviemaker", text=True)
                    self.assertEqual(json.loads(got), [Path(item.path).name for item in alternate])
                    self.assertEqual(module.wanted(cache), module._FULL_FILES)
                    # A recovered primary file must not be locked out by the old choice.
                    broken.write_bytes(data[primary[1].path])
                    os.utime(broken, ns=(broken.stat().st_atime_ns, broken.stat().st_mtime_ns + 2_000_000_000))
                    with self.assertRaisesRegex(ValueError, "確認後に変わりました"):
                        wan_a14b.reader_files(root)
                    with self.assertRaisesRegex(video_model_store.ModelStoreError, "確認後に変わりました"):
                        module.require_complete(root)
                    self.assertEqual(module.verified_root(cache), root)
                    self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in primary])

    def test_changed_alternate_is_not_used_until_verified_again(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            self.assertEqual(model.verified_root(cache), root)
            self.assertTrue(model.fetched(root))
            with mock.patch.object(model.os, "replace", side_effect=PermissionError("readonly")) as writing:
                self.assertEqual(model.verified_root(cache), root)
                writing.assert_not_called()
            changed = root / alternate[0].path
            changed.write_bytes(b"x" * len(data[alternate[0].path]))
            os.utime(changed, ns=(changed.stat().st_atime_ns, changed.stat().st_mtime_ns + 2_000_000_000))
            self.assertFalse(model.fetched(root))
            with self.assertRaisesRegex(video_model_store.ModelStoreError, "確認後に変わりました"):
                model.require_complete(root)
            with self.assertRaisesRegex(ValueError, "確認後に変わりました"):
                wan_a14b.reader_files(root)
            with self.assertRaisesRegex(video_model_store.ModelStoreError, alternate[0].path):
                model.verified_root(cache)
            changed.write_bytes(data[alternate[0].path])
            self.assertEqual(model.verified_root(cache), root)
            self.assertTrue(model.fetched(root))
            self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in alternate])
            with mock.patch.object(video_model_store, "_request_stream", side_effect=AssertionError("already present")):
                self.assertEqual(model.download(confirmed_revision=model.REVISION, cache=cache), root)
            self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))

    def test_bad_replacement_and_damaged_receipt_require_explicit_reverification(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            self.assertEqual(model.verified_root(cache), root)
            note = root / wan_a14b.READER_CHOICE
            replaced = broken.with_suffix(".replacement")
            replaced.write_bytes(b"z" * len(data[primary[1].path]))
            os.replace(replaced, broken)  # different corrupt bytes, still exactly the official size
            self.assertFalse(model.fetched(root))
            with self.assertRaisesRegex(ValueError, "確認後に変わりました"):
                wan_a14b.reader_files(root)
            with self.assertRaisesRegex(video_model_store.ModelStoreError, "確認後に変わりました"):
                model.require_complete(root)
            self.assertEqual(model.verified_root(cache), root)
            self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in alternate])
            # Malformed internal receipt must never make the worker silently go back to the bad primary.
            note.write_bytes(b"{damage")
            self.assertFalse(model.fetched(root))
            with self.assertRaisesRegex(ValueError, "確認後に変わりました"):
                wan_a14b.reader_files(root)
            with self.assertRaisesRegex(video_model_store.ModelStoreError, "確認後に変わりました"):
                model.require_complete(root)
            with mock.patch.object(model.os, "replace", side_effect=PermissionError("readonly")):
                with self.assertRaisesRegex(video_model_store.ModelStoreError, "控えを保存できません"):
                    model.verified_root(cache)
            self.assertEqual(note.read_bytes(), b"{damage")
            self.assertFalse(list(root.glob(".reader-choice-*.tmp")))
            self.assertEqual(model.verified_root(cache), root)
            self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in alternate])
            # A correctly repaired primary still requires verification, and an unwritable receipt cannot claim success.
            broken.write_bytes(data[primary[1].path])
            os.utime(broken, ns=(broken.stat().st_atime_ns, broken.stat().st_mtime_ns + 2_000_000_000))
            with mock.patch.object(model.os, "replace", side_effect=PermissionError("readonly")):
                with self.assertRaisesRegex(video_model_store.ModelStoreError, "控えを保存できません"):
                    model.verified_root(cache)
            with self.assertRaisesRegex(ValueError, "確認後に変わりました"):
                wan_a14b.reader_files(root)
            self.assertEqual(model.verified_root(cache), root)
            self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in primary])
            self.assertEqual(json.loads(note.read_text(encoding="utf8"))["count"], 3)

    def test_receipt_write_failure_does_not_claim_success_or_leave_partial_note(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            with mock.patch.object(model.os, "replace", side_effect=PermissionError("readonly")):
                with self.assertRaisesRegex(video_model_store.ModelStoreError, "控えを保存できません"):
                    model.verified_root(cache)
            self.assertFalse((root / wan_a14b.READER_CHOICE).exists())
            self.assertFalse(list(root.glob(".reader-choice-*.tmp")))
            self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))
            self.assertEqual([(root / item.path).read_bytes() for item in alternate], [data[item.path] for item in alternate])

    def test_cancelled_verification_never_publishes_a_reader_choice(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            with self.assertRaises(video_model_store.ModelDownloadCancelled):
                model.verified_root(cache, cancel=lambda: True)
            self.assertFalse((root / wan_a14b.READER_CHOICE).exists())
            self.assertFalse(list(root.glob(".reader-choice-*.tmp")))
            self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))
            # Cancel after the temp receipt was written, immediately before publishing it.
            calls = iter((False, True))
            with self.assertRaises(video_model_store.ModelDownloadCancelled):
                model._save_reader_choice(root, 5, [wan_a14b.reader_stamp(root / item.path) for item in alternate],
                                          lambda: next(calls), (broken.name, wan_a14b.reader_stamp(broken)))
            self.assertFalse((root / wan_a14b.READER_CHOICE).exists())
            self.assertFalse(list(root.glob(".reader-choice-*.tmp")))

    def test_download_refreshes_a_stale_reader_receipt_without_an_extra_hash_pass(self):
        import io
        from moviemaker import local_video, wan_i2v_model_store
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp).resolve()
            for module, engine in ((model, "wan14"), (wan_i2v_model_store, "wan14i")):
                with self.subTest(engine=engine), contextlib.ExitStack() as stack:
                    root, broken, data, primary, alternate = self.setup_model(module, stack, cache)
                    self.assertEqual(module.verified_root(cache), root)
                    missing = root / alternate[0].path
                    missing.unlink()
                    asked = []
                    def stream(item, *, start=0, repository, revision):
                        asked.append(item.sha256)
                        return io.BytesIO(data[alternate[0].path][start:])
                    with mock.patch.object(video_model_store, "_request_stream", side_effect=stream), \
                            mock.patch.object(video_model_store, "_hash_open", wraps=video_model_store._hash_open) as hashes:
                        self.assertEqual(module.download(confirmed_revision=module.REVISION, cache=cache, files=module._FULL_FILES), root)
                        # _install already hashes existing files before fetching and all files after, but no third pass is needed.
                        counts = {item.path: sum(call.args[1].path == item.path for call in hashes.call_args_list) for item in module._FULL_FILES}
                        self.assertTrue(all(count == (1 if name == alternate[0].path else 2) for name, count in counts.items()), counts)
                    self.assertEqual(asked, [alternate[0].sha256])
                    self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))
                    self.assertTrue(module.fetched(root))
                    with mock.patch.object(video_model_store, "_hash_open", side_effect=AssertionError("no per-job hash")):
                        env = {}
                        local_video.use_fetched({"engine": engine}, env, cache)
                        self.assertEqual(wan_a14b.reader_files(env[local_video.ENV_KEYS[engine]]), [root / item.path for item in alternate])

    def test_a_known_bad_primary_is_not_offered_as_the_cheapest_download(self):
        from moviemaker import model_download_view, wan_i2v_model_store
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp).resolve()
            for module, make in ((model, model_download_view.wan_a14b_profile), (wan_i2v_model_store, model_download_view.wan_i2v_profile)):
                with self.subTest(module=module.__name__), contextlib.ExitStack() as stack:
                    root, broken, data, primary, alternate = self.setup_model(module, stack, cache)
                    self.assertEqual(module.verified_root(cache), root)
                    (root / alternate[0].path).unlink()
                    profile = make(cache)
                    self.assertEqual(profile.files, module._FULL_FILES)
                    self.assertEqual(profile.others, ())
                    self.assertEqual(profile.file_count, len(module._FULL_FILES))
                    self.assertEqual(model_download_view.remaining(profile, cache), alternate[0].size)
                    from moviemaker import first_setup
                    from PySide6.QtWidgets import QApplication
                    app = QApplication.instance() or QApplication([])
                    with mock.patch.object(first_setup, "hub_folder", return_value=cache):
                        item = first_setup._model_item("model", profile)
                        self.assertEqual((item.size, item.space), (alternate[0].size, alternate[0].size))
                    dialog = model_download_view.ModelDownloadView(cache=cache, profile=profile)
                    self.assertIn(video_model_store.partial_size_text(alternate[0].size), dialog.info.text())
                    dialog.close()
                    job = model_download_view.Transfer(cache, True, None, profile)
                    job.pick((profile, *profile.others))
                    self.assertEqual(job.profile.files, module._FULL_FILES)
                    self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))

    def test_explicit_full_download_publishes_choice_when_primary_is_ambiguous(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            self.assertFalse((root / wan_a14b.READER_CHOICE).exists())
            with mock.patch.object(video_model_store, "_request_stream", side_effect=AssertionError("no download needed")), \
                    mock.patch.object(video_model_store, "_hash_open", wraps=video_model_store._hash_open) as hashes:
                self.assertEqual(model.download(confirmed_revision=model.REVISION, cache=cache, files=model._FULL_FILES), root)
                self.assertEqual(hashes.call_count, len(model._FULL_FILES))
            self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in alternate])
            self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))

    def test_download_does_not_publish_stamps_after_sha_if_the_files_change(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            self.assertEqual(model.verified_root(cache), root)
            note = root / wan_a14b.READER_CHOICE
            previous = note.read_bytes()
            # A race after the existing downloader's final verification must never create a fresh receipt.
            real_install = video_model_store._install
            changed = root / alternate[0].path
            def raced(*args, **kwargs):
                result = real_install(*args, **kwargs)
                changed.write_bytes(b"z" * len(data[alternate[0].path]))
                os.utime(changed, ns=(changed.stat().st_atime_ns, changed.stat().st_mtime_ns + 2_000_000_000))
                return result
            with mock.patch.object(video_model_store, "_install", side_effect=raced):
                with self.assertRaisesRegex(video_model_store.ModelStoreError, "確認後に変わりました"):
                    model.download(confirmed_revision=model.REVISION, cache=cache, files=model._FULL_FILES)
            self.assertEqual(note.read_bytes(), previous)
            self.assertFalse(model.fetched(root))
            self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))
            with self.assertRaisesRegex(ValueError, "確認後に変わりました"):
                wan_a14b.reader_files(root)

    def test_download_never_invents_identity_when_sha_did_not_provide_it(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, _, data, primary, alternate = self.setup_model(model, stack, cache)
            self.assertEqual(model.verified_root(cache), root)
            note = root / wan_a14b.READER_CHOICE
            previous = note.read_bytes()
            real_install = video_model_store._install
            def ambiguous(*args, **kwargs):
                result = real_install(*args, **kwargs)
                return (dataclasses.replace(result[0], identity=None), *result[1:])
            with mock.patch.object(video_model_store, "_install", side_effect=ambiguous):
                with self.assertRaisesRegex(video_model_store.ModelStoreError, "確認後に変わりました"):
                    model.download(confirmed_revision=model.REVISION, cache=cache, files=model._FULL_FILES)
            self.assertEqual(note.read_bytes(), previous)

    def test_failed_or_cancelled_download_preserves_receipt_and_user_files(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            self.assertEqual(model.verified_root(cache), root)
            note = root / wan_a14b.READER_CHOICE
            previous = note.read_bytes()
            missing = root / alternate[0].path
            missing.unlink()
            keep = {root / item.path: (root / item.path).read_bytes() for item in (*primary, *alternate[1:])}
            with mock.patch.object(video_model_store, "_request_stream", side_effect=video_model_store.ModelStoreError("offline")):
                with self.assertRaises(video_model_store.ModelStoreError):
                    model.download(confirmed_revision=model.REVISION, cache=cache)
            self.assertEqual(note.read_bytes(), previous)
            self.assertEqual({path: path.read_bytes() for path in keep}, keep)
            missing.write_bytes(data[alternate[0].path])
            stop = False
            real_install = video_model_store._install
            def completed(*args, **kwargs):
                nonlocal stop
                result = real_install(*args, **kwargs)
                stop = True
                return result
            with mock.patch.object(video_model_store, "_install", side_effect=completed):
                with self.assertRaises(video_model_store.ModelDownloadCancelled):
                    model.download(confirmed_revision=model.REVISION, cache=cache, cancel=lambda: stop)
            self.assertEqual(note.read_bytes(), previous)
            self.assertEqual({path: path.read_bytes() for path in keep}, keep)

    def test_repaired_primary_can_be_download_selected_and_user_reader_remains_independent(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            self.assertEqual(model.verified_root(cache), root)
            broken.write_bytes(data[primary[1].path])
            os.utime(broken, ns=(broken.stat().st_atime_ns, broken.stat().st_mtime_ns + 2_000_000_000))
            self.assertIn(model._FILES, model.download_sets(root))
            self.assertEqual(model.download(confirmed_revision=model.REVISION, cache=cache, files=model._FILES), root)
            self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in primary])
            self.assertEqual([(root / item.path).read_bytes() for item in alternate], [data[item.path] for item in alternate])
            owned = cache / "my-reader.safetensors"
            owned.write_bytes(b"my reader")
            (root / wan_a14b.OWN).write_text(json.dumps({"reader": str(owned), "sizes": {"reader": owned.stat().st_size}}), encoding="utf8")
            note = root / wan_a14b.READER_CHOICE
            previous = note.read_bytes()
            self.assertEqual(model.download(confirmed_revision=model.REVISION, cache=cache), root)
            self.assertEqual(note.read_bytes(), previous)
            self.assertEqual(owned.read_bytes(), b"my reader")
            self.assertEqual(wan_a14b.reader_files(root), [owned])

    def test_readonly_receipt_failure_reports_failure_not_new_ready(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, _, data, primary, alternate = self.setup_model(model, stack, cache)
            self.assertEqual(model.verified_root(cache), root)
            note = root / wan_a14b.READER_CHOICE
            previous = note.read_bytes()
            changed = root / alternate[0].path
            changed.write_bytes(data[alternate[0].path])
            os.utime(changed, ns=(changed.stat().st_atime_ns, changed.stat().st_mtime_ns + 2_000_000_000))
            with mock.patch.object(model.os, "replace", side_effect=PermissionError("readonly")):
                with self.assertRaisesRegex(video_model_store.ModelStoreError, "控えを保存できません"):
                    model.download(confirmed_revision=model.REVISION, cache=cache)
            self.assertEqual(note.read_bytes(), previous)
            self.assertFalse(list(root.glob(".reader-choice-*.tmp")))
            self.assertFalse(model.fetched(root))

    def test_catalog_download_and_first_setup_distinguish_size_from_verified_model(self):
        from PySide6.QtWidgets import QApplication
        from moviemaker import first_setup, getting_started, model_catalog_view, model_download_view, wan_i2v_model_store
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp).resolve()
            for module, make, model_id, engine in ((model, model_download_view.wan_a14b_profile, "wan22-a14b", "wan14"),
                    (wan_i2v_model_store, model_download_view.wan_i2v_profile, "wan22-i2v-a14b", "wan14i")):
                with self.subTest(engine=engine), contextlib.ExitStack() as stack:
                    root, broken, data, primary, alternate = self.setup_model(module, stack, cache)
                    entry = next(entry for entry in model_catalog_view.ENTRIES if entry.model_id == model_id)
                    stack.enter_context(mock.patch.object(model_catalog_view, "hub_folder", return_value=cache))
                    stack.enter_context(mock.patch.object(first_setup, "hub_folder", return_value=cache))
                    stack.enter_context(mock.patch.dict(model_catalog_view.PROFILES, {model_id: lambda: make(cache)}))
                    stack.enter_context(mock.patch.object(model_download_view, first_setup.MODELS[engine], lambda: make(cache)))
                    stack.enter_context(mock.patch.object(getting_started, "ai_state", return_value=("gpu", "")))
                    stack.enter_context(mock.patch.object(getting_started, "needs_setup", return_value=False))
                    stack.enter_context(mock.patch.object(getting_started, "needs_gpu_setup", return_value=False))
                    stack.enter_context(mock.patch.object(video_model_store, "SMALL_FILE", 0))  # real weights are not small
                    with mock.patch.object(video_model_store, "_hash_open", side_effect=AssertionError("no paint-time SHA")):
                        self.assertIn("確認が必要", model_catalog_view.fetched_mark(entry))
                        dialog = model_download_view.ModelDownloadView(cache=cache, profile=make(cache))
                        self.assertIn("確認が必要", dialog.message.text())
                        dialog.close()
                        self.assertFalse(first_setup.model_ready(engine))
                        plan = first_setup.Plan(engine, japanese=False)
                        self.assertEqual(len(plan.items), 1)
                        self.assertEqual(plan.items[0].size, 0)
                        table = first_setup.PlanTable(plan)
                        self.assertIn("確認", table.rows[0][2].text())
                        table.close()
                    self.assertEqual(module.verified_root(cache), root)
                    with mock.patch.object(video_model_store, "_hash_open", side_effect=AssertionError("no ready SHA")):
                        self.assertIn("照合済み", model_catalog_view.fetched_mark(entry))
                        self.assertTrue(first_setup.model_ready(engine))
                        self.assertFalse(first_setup.Plan(engine, japanese=False).items)
                        dialog = model_download_view.ModelDownloadView(cache=cache, profile=make(cache))
                        self.assertIn("照合済み", dialog.message.text())
                        self.assertIn("動作確認", dialog.message.text())
                        dialog.close()
                    from moviemaker import local_video
                    with mock.patch.object(video_model_store, "_hash_open", side_effect=AssertionError("no select-time SHA")):
                        self.assertEqual(module.select_root(cache), root)
                        env = {}
                        local_video.configure({"engine": engine, "model_profile": model_id, "model_path": str(root)}, env)
                        self.assertIn(local_video.ENV_KEYS[engine], env)
                    changed = root / wan_a14b.SHAPE
                    changed.write_bytes(b"?" * len(data[wan_a14b.SHAPE]))
                    os.utime(changed, ns=(changed.stat().st_atime_ns, changed.stat().st_mtime_ns + 2_000_000_000))
                    self.assertIn("確認が必要", model_catalog_view.fetched_mark(entry))
                    self.assertFalse(first_setup.model_ready(engine))
                    from moviemaker import model_manage
                    self.assertEqual(model_manage.usage(model_id, cache).state, model_manage.FETCHED)
                    # A persisted official folder must also have a confirmation stage when AI setup is still needed.
                    with mock.patch.object(getting_started, "ai_state", return_value=("", "")), \
                            mock.patch.object(getting_started, "needs_setup", return_value=True):
                        plan = first_setup.Plan(engine, japanese=False, model_path=str(root))
                        plan.add_lost(engine, str(root))
                        self.assertTrue(plan.setup)
                        self.assertEqual(len([item for item in plan.items if item.profile and item.profile.forms]), 1)
                    with mock.patch.object(video_model_store, "_hash_open", side_effect=AssertionError("no preflight SHA")):
                        with self.assertRaisesRegex(ValueError, "もう一度"):
                            local_video.configure({"engine": engine, "model_profile": model_id, "model_path": str(root)}, {})
                        env = {}
                        local_video.use_fetched({"engine": engine}, env, cache)
                        self.assertNotIn(local_video.ENV_KEYS[engine], env)

    def test_qt_first_setup_confirmation_never_downloads_even_on_retry(self):
        from PySide6.QtWidgets import QApplication
        from moviemaker import first_setup, getting_started, model_download_view
        import time
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            stack.enter_context(mock.patch.object(first_setup, "hub_folder", return_value=cache))
            make = model_download_view.wan_a14b_profile
            stack.enter_context(mock.patch.object(model_download_view, "wan_a14b_profile", lambda: make(cache)))
            for name, value in (("ai_state", ("gpu", "")), ("needs_setup", False), ("needs_gpu_setup", False)):
                stack.enter_context(mock.patch.object(getting_started, name, return_value=value))
            plan = first_setup.Plan("wan14", japanese=False)
            self.assertEqual(len(plan.items), 1)
            self.assertEqual(plan.items[0].size, 0)
            self.assertTrue(plan.items[0].confirm_only)
            self.assertIn("通信量: 0", first_setup.time_text(plan))
            dialog = first_setup.FirstSetup(None, plan, work="作成")
            self.addCleanup(dialog.close)
            self.assertEqual(dialog.start_button.text(), "確認して作る")
            both_bad = root / alternate[0].path
            both_bad.write_bytes(b"?" * len(data[alternate[0].path]))
            def attempt():
                dialog.start_button.click()
                deadline = time.monotonic() + 10
                while dialog.running() and time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(.005)
                self.assertFalse(dialog.running())
            with mock.patch.object(video_model_store, "_request_stream", side_effect=AssertionError("never network")) as network, \
                    mock.patch.object(dialog, "_on_check", wraps=dialog._on_check) as progress:
                attempt()
                self.assertEqual(dialog.outcome, "stopped")
                self.assertIn("通信での取得は行っていません", dialog.message.text())
                self.assertEqual(dialog.start_button.text(), "もう一度確認する")
                self.assertFalse(plan.items[0].done)
                self.assertFalse((root / wan_a14b.READER_CHOICE).exists())
                self.assertFalse(model.ready(root))
                self.assertGreater(progress.call_count, 0)
                self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))
                self.assertEqual(both_bad.read_bytes(), b"?" * len(data[alternate[0].path]))
                missing = root / alternate[1].path
                missing.unlink()
                attempt()  # Even now, retry confirmation has not authorized a download.
                self.assertIn("通信での取得は行っていません", dialog.message.text())
                self.assertFalse(missing.exists())
                self.assertFalse(plan.items[0].done)
                missing.write_bytes(data[alternate[1].path])
                both_bad.write_bytes(data[alternate[0].path])
                attempt()
                self.assertEqual(dialog.outcome, "ok")
                self.assertTrue(plan.items[0].done)
                self.assertTrue(model.ready(root))
                network.assert_not_called()
            dialog.close()

    def test_legacy_reader_only_receipt_is_not_full_model_verification(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            self.assertEqual(model.verified_root(cache), root)
            note = root / wan_a14b.READER_CHOICE
            old = json.loads(note.read_text(encoding="utf8"))
            del old["model"]
            note.write_text(json.dumps(old), encoding="utf8")
            self.assertTrue(wan_a14b.reader_record(root).valid)
            self.assertEqual(wan_a14b.reader_files(root), [root / item.path for item in alternate])
            self.assertEqual(model.readiness(root), "check")
            with self.assertRaisesRegex(video_model_store.ModelStoreError, "確認"):
                model.require_ready(root)
            with mock.patch.object(video_model_store, "_hash_open", wraps=video_model_store._hash_open) as hashes:
                self.assertEqual(model.select_root(cache), root)
            self.assertEqual(hashes.call_count, len(model._FULL_FILES))
            self.assertEqual(model.readiness(root), "verified")
            self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))
            with mock.patch.object(video_model_store, "_hash_open", side_effect=AssertionError("not a new verification")):
                self.assertEqual(model.select_root(cache), root)

    def test_qt_cancel_after_download_hash_leaves_complete_files_unconfirmed(self):
        from PySide6.QtWidgets import QApplication
        from moviemaker import model_download_view
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, _, data, primary, alternate = self.setup_model(model, stack, cache)
            for item in primary:
                (root / item.path).unlink()
            dialog = model_download_view.ModelDownloadView(cache=cache, profile=model_download_view.wan_a14b_profile(cache))
            self.addCleanup(dialog.close)
            real = model._download_reader_choice
            def cancel_before_receipt(*args):
                dialog.worker.cancel.set()
                return real(*args)
            with mock.patch.object(model, "_download_reader_choice", side_effect=cancel_before_receipt), \
                    mock.patch.object(video_model_store, "_request_stream", side_effect=AssertionError("no network")):
                dialog.consent.setChecked(True)
                dialog.start(True)
                import time
                deadline = time.monotonic() + 10
                while dialog.worker is not None and time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(.005)
                self.assertIsNone(dialog.worker)
                self.assertIn("中止", dialog.message.text())
                self.assertIn("確認が必要", dialog.message.text())
            self.assertTrue(video_model_store.files_present(root, model._FULL_FILES))
            self.assertFalse((root / wan_a14b.READER_CHOICE).exists())
            self.assertEqual(model.readiness(root), "check")
            self.assertEqual([(root / item.path).read_bytes() for item in alternate], [data[item.path] for item in alternate])
            dialog.close()

    def test_qt_explicit_verify_persists_verified_choice_and_select_does_not_hash(self):
        from PySide6.QtWidgets import QApplication
        from moviemaker import model_download_view
        import time
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, broken, data, primary, alternate = self.setup_model(model, stack, cache)
            dialog = model_download_view.ModelDownloadView(cache=cache, profile=model_download_view.wan_a14b_profile(cache))
            self.addCleanup(dialog.close)
            def wait():
                deadline = time.monotonic() + 10
                while dialog.worker is not None and time.monotonic() < deadline:
                    app.processEvents()
                    time.sleep(.005)
                self.assertIsNone(dialog.worker)
            with mock.patch.object(video_model_store, "_request_stream", side_effect=AssertionError("no network")):
                dialog.start(False)
                wait()
                self.assertIn(f"{len(model._FULL_FILES)}点を照合済み", dialog.message.text())
                self.assertEqual(model.readiness(root), "verified")
                self.assertEqual(dialog.profile.files, model._FULL_FILES)
                with mock.patch.object(video_model_store, "_hash_open", side_effect=AssertionError("already verified")):
                    dialog.start(False, selecting=True)
                    wait()
                self.assertEqual(dialog.selected_folder, root)
            self.assertEqual(broken.read_bytes(), b"?" * len(data[primary[1].path]))

    def test_shared_corruption_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            cache = Path(tmp).resolve()
            root, _, data, _, _ = self.setup_model(model, stack, cache)
            path = root / wan_a14b.SHAPE
            path.write_bytes(b"?" * len(data[wan_a14b.SHAPE]))
            with self.assertRaisesRegex(video_model_store.ModelStoreError, "transformer/config.json"):
                model.verified_root(cache)

class FetchTest(unittest.TestCase):
    """通信の代わりに、短い中身を返して、取得と使い回しを確かめる。"""

    def setUp(self):
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.cache)}))
        self.data, by_sum = {}, {}
        for module in (model, wan21_model_store, wan22_model_store, vace_model_store):
            for name in ("_FILES", "_FULL_FILES"):
                items = []
                for item in getattr(module, name, ()):
                    data = f"{item.sha256}:{'x' * (item.size // 50_000_000)}".encode()
                    by_sum.setdefault(item.sha256, data)
                    items.append(small(item, data))
                    self.data[items[-1].sha256] = data
                if items:
                    self.enterContext(mock.patch.object(module, name, tuple(items)))
        self.asked = []

        def stream(item, *, start=0, repository, revision):
            import io
            self.asked.append((repository, revision, item.path))
            return io.BytesIO(self.data[item.sha256][start:])
        self.enterContext(mock.patch.object(video_model_store, "_request_stream", stream))

    def put(self, module, root=None):
        root = root or module.snapshot_root(self.cache)
        for item in module._FILES:
            (root / item.path).parent.mkdir(parents=True, exist_ok=True)
            (root / item.path).write_bytes(self.data[item.sha256])
        return root

    def fetch(self):
        return model.download(confirmed_revision=model.REVISION, cache=self.cache)

    def test_each_file_comes_from_its_own_publisher(self):
        root = self.fetch()
        self.assertTrue(model.fetched(root))
        self.assertEqual(model.verified_root(self.cache), root)
        model.require_complete(root)
        self.assertEqual(len(self.asked), len(model._FILES))
        self.assertIn((model.REPOSITORY, model.REVISION, "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf"), self.asked)
        self.assertIn(("lightx2v/Wan2.2-Lightning", model._FAST[1], "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0/low_noise_model.safetensors"), self.asked)
        with self.assertRaises(video_model_store.ModelStoreError):
            model.download(confirmed_revision="main", cache=self.cache)

    def test_the_files_of_the_other_models_are_used_again_without_the_line(self):
        """文を読む部品（約 11 GB）と、映像に戻す部品は、取得済みなら取り直さない。どちらを消しても、残りは使える。"""
        for other in (wan22_model_store, vace_model_store, wan21_model_store):
            with self.subTest(other.__name__):
                place = self.put(other)
                self.asked.clear()
                files = model.wanted(self.cache)
                self.assertIs(files, model._FULL_FILES if other is wan21_model_store else model._FILES)
                self.assertGreater(model.held(self.cache, files), 0)
                root = self.fetch()
                self.assertFalse([path for _, _, path in self.asked if path.startswith("text_encoder/model")])
                self.assertEqual(len(self.asked), sum(video_model_store.files_present(root, (item,)) for item in files)
                                 - sum((root / item.path).stat().st_nlink > 1 for item in files))
                import shutil
                shutil.rmtree(place)
                self.assertEqual(model.verified_root(self.cache), root)
                shutil.rmtree(root)

    def test_the_shared_place_of_other_programs_is_used_too(self):
        """Hugging Face の置き場では、ファイルが、別の場所の実体へのリンクになっている。"""
        blobs = self.put(wan22_model_store, self.cache / "blobs")
        shared = self.cache / ("models--" + wan22_model_store.REPOSITORY.replace("/", "--")) / "snapshots" / wan22_model_store.REVISION
        for item in wan22_model_store._FILES:
            (shared / item.path).parent.mkdir(parents=True, exist_ok=True)
            try:
                (shared / item.path).symlink_to(blobs / item.path)
            except OSError:
                self.skipTest("この PC では、リンクを作れません")
        root = self.fetch()
        self.assertFalse([path for _, _, path in self.asked if path.startswith("text_encoder/model")])
        self.assertFalse(any(path.is_symlink() for path in root.rglob("*")))

    def test_a_broken_file_of_the_other_model_is_fetched_instead(self):
        """壊れた物をつなげたまま止まると、置いた覚えのないファイルを移すよう、利用者に求めることになる。"""
        place = self.put(wan22_model_store)
        name = "text_encoder/model-00002-of-00003.safetensors"
        (place / name).write_bytes(b"?" * (place / name).stat().st_size)
        root = self.fetch()
        self.assertEqual(model.verified_root(self.cache), root)
        self.assertIn(name, [path for _, _, path in self.asked])
        self.assertEqual((place / name).read_bytes()[:1], b"?")  # ほかのモデルのファイルには触らない

    def test_a_file_set_aside_as_broken_is_not_linked_again(self):
        place, root = self.put(wan22_model_store), self.fetch()
        name = "text_encoder/model-00002-of-00003.safetensors"
        (root / name).rename(root / (name + video_model_store.ASIDE))
        item = next(item for item in model._FILES if item.path == name)
        self.assertIsNone(model._held(root, self.cache, item))
        self.assertTrue((place / name).samefile(root / (name + video_model_store.ASIDE)))

    def test_a_place_without_links_copies_without_the_line(self):
        """つなげられない保存先でも、画面が見せた量より多くを通信しない。Wan 2.1 の人では、約 23 GB 多くなっていた。"""
        for other in (wan21_model_store, wan22_model_store, vace_model_store):
            with self.subTest(other.__name__), mock.patch.object(model, "_link", side_effect=OSError(1, "no links")):
                place = self.put(other)
                self.asked.clear()
                files = model.wanted(self.cache)
                shown = sum(item.size for item in files) - model.held(self.cache, files)
                root = self.fetch()
                sizes = {(item.source, item.name or item.path): item.size for item in files}
                self.assertEqual(sum(sizes[(repository, revision), path] for repository, revision, path in self.asked), shown)
                self.assertEqual(model.verified_root(self.cache), root)
                self.assertTrue(all(path.stat().st_nlink == 1 for path in root.rglob("*") if path.is_file()))
                import shutil
                shutil.rmtree(place)
                shutil.rmtree(root)

    def test_a_broken_file_is_not_copied_from_the_other_model(self):
        place = self.put(wan22_model_store)
        name = "text_encoder/model-00002-of-00003.safetensors"
        (place / name).write_bytes(b"?" * (place / name).stat().st_size)
        with mock.patch.object(model, "_link", side_effect=OSError(1, "no links")):
            root = self.fetch()
        self.assertEqual(model.verified_root(self.cache), root)
        self.assertEqual([path for _, _, path in self.asked if path.startswith("text_encoder/model")], [name])

    def test_a_stopped_copy_goes_on(self):
        self.put(wan22_model_store)
        name = "text_encoder/model-00002-of-00003.safetensors"
        with mock.patch.object(model, "_link", side_effect=OSError(1, "no links")):
            seen = []
            with self.assertRaises(video_model_store.ModelDownloadCancelled):
                model.download(confirmed_revision=model.REVISION, cache=self.cache, cancel=lambda: bool(seen),
                               progress=lambda item, done, size: seen.append(item) if item.path == name else None)
            part = model.snapshot_root(self.cache) / (name + ".part")
            self.assertGreater(part.stat().st_size, 0)
            part.write_bytes(part.read_bytes()[:20])
            root = self.fetch()
        self.assertEqual(model.verified_root(self.cache), root)
        self.assertFalse([path for _, _, path in self.asked if path.startswith("text_encoder/model")])

    def test_the_screen_counts_only_what_will_come_over_the_line(self):
        self.put(vace_model_store)
        files = model._FILES
        same = {item.sha256 for item in vace_model_store._FILES}
        self.assertEqual(model.held(self.cache, files), sum(item.size for item in files if item.sha256 in same))

    def lend_own(self, *roles):
        """手元のファイルを作り、見分けた役を返す代わりを入れる。"""
        folder = self.cache.parent / (self.cache.name + "-own")
        folder.mkdir(exist_ok=True)
        self.addCleanup(shutil.rmtree, folder, True)
        paths = {role: folder / f"{role}.gguf" for role in roles}
        for path in paths.values():
            path.write_bytes(b"mine")
        self.enterContext(mock.patch.object(model, "recognize", lambda path: Path(path).stem.split("-")[0]))
        return paths

    def test_what_the_user_already_has_is_not_fetched(self):
        paths = self.lend_own("high", "low", "reader")
        self.assertFalse(model.fetched(model.snapshot_root(self.cache)))
        self.assertEqual(set(model.use_own(paths.values(), self.cache)), {"high", "low", "reader"})
        root, files = model.snapshot_root(self.cache), model.wanted(self.cache)
        self.assertEqual(files, model.files_for(root))
        self.assertEqual({item.path for item in files}, {item.path for item in model._COMMON} - {wan_a14b.HIGH, wan_a14b.LOW})
        root = self.fetch()
        self.assertEqual(len(self.asked), len(files))
        self.assertTrue(model.fetched(root))
        model.require_complete(root)
        self.assertEqual(model.verified_root(self.cache), root)
        from moviemaker import local_video
        self.assertEqual(local_video.identify(root), "wan14")
        env = {}
        local_video.use_fetched({"engine": "wan14"}, env, self.cache)
        self.assertEqual(env, {"MOVIEMAKER_WAN14": str(root)})
        env = {}
        local_video.configure({"engine": "wan14", "model_path": str(root), "model_profile": "wan22-a14b"}, env)
        self.assertEqual(env["MOVIEMAKER_WAN14"], str(root))

    def test_a_lost_or_changed_own_file_is_fetched_again(self):
        paths = self.lend_own("high", "low", "reader")
        model.use_own(paths.values(), self.cache)
        root = self.fetch()
        paths["low"].write_bytes(b"another size")
        self.assertEqual(set(model.own(root)), {"reader"})  # 片方だけでは、作れない
        self.assertFalse(model.fetched(root))
        with self.assertRaises(video_model_store.ModelStoreError):
            model.require_complete(root)
        self.asked.clear()
        self.fetch()
        self.assertEqual({path.partition("/")[0] for _, _, path in self.asked}, {"HighNoise", "LowNoise"})
        self.assertTrue(model.fetched(root))
        model.forget_own(self.cache)
        self.assertEqual(model.own(root), {})
        self.assertFalse(model.fetched(root))
        self.assertTrue(paths["reader"].is_file())
        model.forget_own(self.cache)  # 覚えていないときに呼んでも、止まらない

    def test_only_the_reader_or_only_the_painter_can_be_lent(self):
        paths = self.lend_own("high", "low", "reader")
        model.use_own([paths["reader"]], self.cache)
        self.assertEqual({item.path for item in model.wanted(self.cache)}, {item.path for item in model._COMMON})
        self.assertEqual(model.use_own([paths["high"]], self.cache), {})  # 片方だけは、使わない
        self.assertEqual(set(model.own(model.snapshot_root(self.cache))), {"reader"})
        model.use_own([paths["high"], paths["low"]], self.cache)  # 前に覚えた物は残る
        self.assertEqual(set(model.own(model.snapshot_root(self.cache))), {"high", "low", "reader"})
        model.forget_own(self.cache)
        model.use_own([paths["high"], paths["low"]], self.cache)
        for other, files in ((wan21_model_store, model._FULL_FILES), (wan22_model_store, model._FILES)):
            place = self.put(other)  # 取得済みの物を使い回せる方を選ぶのは、これまでどおり
            self.assertEqual({item.path for item in model.wanted(self.cache)}, {item.path for item in files} - {wan_a14b.HIGH, wan_a14b.LOW})
            shutil.rmtree(place)

    def test_the_finer_of_the_same_role_is_taken_and_the_apps_own_copy_is_not(self):
        paths = self.lend_own("high", "low", "low-fine", "low-unknown")
        paths["low-fine"].write_bytes(b"mine, and finer")
        self.assertEqual(model.use_own(paths.values(), self.cache)["low"], str(paths["low-fine"]))
        model.forget_own(self.cache)
        root = self.fetch()
        copies = [root / "transformer" / name for name in ("high.gguf", "low.gguf")]
        for path in copies:
            path.write_bytes(b"x")
        self.assertEqual(model.use_own(copies, self.cache), {})  # アプリの置き場の物を「手元の物」と覚えると、取り直しも片付けもできなくなる
        self.assertIs(model.files_for(root), model._FILES)

    def test_the_people_with_the_whole_set_see_no_change(self):
        root = self.fetch()
        self.assertIs(model.wanted(self.cache), model._FILES)
        self.assertIs(model.files_for(root), model._FILES)
        self.assertEqual(model.own(root), {})
        self.assertEqual(model.use_own([], self.cache), {})
        self.assertFalse((root / wan_a14b.OWN).exists())

    def test_a_broken_note_is_read_as_nothing(self):
        root = self.fetch()
        for text in ("", "[]", "{", '{"high": 3, "low": null, "sizes": 5}', '{"reader": "x"}', '{"reader": "\\u0000", "sizes": {"reader": 1}}'):
            (root / wan_a14b.OWN).write_text(text, encoding="utf-8")
            with self.subTest(text):
                self.assertEqual(model.own(root), {})
                self.assertEqual(model.snapshot_root(self.cache), root)

    def test_a_place_that_cannot_be_written_keeps_the_note_in_the_spare_place(self):
        """保存先に書けない PC では、代わりの場所に覚え、取得もそこへ入る。覚えた物と取得した物が別れると、作成が見つけられない。"""
        paths = self.lend_own("high", "low", "reader")
        home = model.snapshot_root(self.cache)
        spare = self.cache.parent / (self.cache.name + "-spare")
        self.addCleanup(shutil.rmtree, spare, True)
        (home.parents[1]).write_bytes(b"")  # フォルダーの名前のファイルがあり、中を作れない
        with mock.patch.object(video_model_store, "spare_hubs", lambda: (spare,)), \
                mock.patch.object(video_model_store, "hub_folder", lambda: self.cache):
            model.use_own(paths.values(), self.cache)
            root = model.snapshot_root(self.cache)
            self.assertIn(spare.resolve(), root.parents)
            self.assertEqual(self.fetch(), root)
            self.assertEqual(len(self.asked), len(model._COMMON) - 2)
            self.assertEqual(set(wan_a14b.own(root)), {"high", "low", "reader"})
            model.require_complete(root)
            model.forget_own(self.cache)
            self.assertEqual(wan_a14b.own(root), {})


def heads(**change):
    """T2V A14B の、重みの名前と形。"""
    shape = {**model._PAINTER, "input": 16, **change}
    wide, deep = shape["width"], shape["deep"]
    with mock.patch.dict(SHAPE, num_attention_heads=1, attention_head_dim=wide, ffn_dim=deep, num_layers=shape["layers"]):
        made = publisher_names()
    made["patch_embedding.weight"] = wide, shape["input"], 1, 2, 2
    made["text_embedding.0.weight"] = wide, shape["text"]
    return made


def write_heads(path, shapes, form="F16", **more):
    """中身がどれも 0 の safetensors。"""
    made, at = {"__metadata__": {"format": "pt"}}, 0
    for name, shape in shapes.items():
        size = {"F16": 2}.get(form, 1)
        for side in shape:
            size *= side
        made[name] = {"dtype": form, "shape": list(shape), "data_offsets": [at, at + size]}
        at += size
    text = json.dumps({**made, **more}).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"\0" * at)
    return path


class RecognizeTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_the_sizes_are_the_ones_of_the_published_model(self):
        """本物の大きさの形で見分ける。1 つでも違えば、別のモデル。"""
        names = {"wan2.2_t2v_high_noise_14B_fp16.safetensors": "high", "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q5_K_M.gguf": "high",
                 "LowNoise/model.gguf": "low", "Wan2_2-T2V-A14B-LOW_fp8_e4m3fn_scaled_KJ.safetensors": "low", "wan22T2VHigh_v1.safetensors": "high",
                 "HIGH/wan_low_noise.safetensors": "low",  # ファイルの名前を先に見る
                 "Wan2_1-T2V-14B_fp8.safetensors": "", "wan_t2v_slowflow_14B.safetensors": "", "wan_high_low.safetensors": "",
                 "wan_t2v_14B_low_vram.safetensors": "", "Wan2_1-T2V-14B_high.safetensors": "",
                 "Wan2_2-T2V-A14B-HIGH_4_steps-250928-dyno-lightx2v_fp8.safetensors": "", "wan2.2_t2v_high_noise_lightning.safetensors": "",
                 "wan2.2-rapid-high.safetensors": "", "wan2.2_high_4steps.safetensors": "", "wan2.2_high_8-step.safetensors": ""}
        for name, role in names.items():
            with self.subTest(name):
                self.assertEqual(model._role(heads(), Path("モデル") / name), role)
        good = Path("wan2.2_t2v_high_noise_14B.safetensors")
        for change in (dict(input=36), dict(input=48, width=3072, deep=14336, layers=30), dict(layers=41), dict(text=512)):
            with self.subTest(change):
                self.assertEqual(model._role(heads(**change), good), "")
        self.assertEqual(model._role({**heads(), "vace_blocks.0.norm3.weight": (5120,)}, good), "")
        lacking = heads()
        del lacking["blocks.39.ffn.2.bias"]
        self.assertEqual(model._role(lacking, good), "")

    def reader(self, layers=24, words=256384):
        wide = model._READER["width"]
        made = {"shared.weight": (words, wide), "encoder.final_layer_norm.weight": (wide,)}
        for at in range(layers):
            block = f"encoder.block.{at}.layer."
            made.update({f"{block}0.SelfAttention.{name}.weight": (wide, wide) for name in "qkvo"})
            made.update({f"{block}1.DenseReluDense.{name}.weight": (model._READER["deep"], wide) for name in ("wi_0", "wi_1")})
            made[block + "1.DenseReluDense.wo.weight"] = wide, model._READER["deep"]
            made[block + "0.SelfAttention.relative_attention_bias.weight"] = 32, model._READER["heads"]
            made[block + "0.layer_norm.weight"] = made[block + "1.layer_norm.weight"] = (wide,)
        return made

    def test_the_reader_is_recognized_by_its_shape_alone(self):
        path = Path("なんでも.safetensors")
        self.assertEqual(model._role(self.reader(), path), "reader")
        self.assertEqual(model._role(self.reader(layers=23), path), "")
        self.assertEqual(model._role(self.reader(layers=25), path), "")
        self.assertEqual(model._role(self.reader(words=32128), path), "")  # 別の言葉の表を持つ、同じ形のモデル

    def test_files_are_told_apart_by_their_headings(self):
        small = dict(width=8, deep=16, text=4, layers=2)
        with mock.patch.multiple(model, _PAINTER=small, _READER=dict(words=16, width=8, deep=16, heads=2, layers=2)):
            shapes = heads()
            place = self.folder / "HighNoise" / "a.safetensors"
            for front in ("", "diffusion_model.", "model.diffusion_model."):
                write_heads(place, {front + name: shape for name, shape in shapes.items()}, "F8_E4M3")
                with self.subTest(front):
                    self.assertEqual(model.recognize(place), "high")
                    self.assertEqual(model.recognize(str(place)), "high")
            self.assertEqual(model.recognize(write_heads(self.folder / "umt5.safetensors", self.reader(2, 16))), "reader")
            self.assertEqual(model.recognize(write_heads(place, shapes, "F8_E5M2")), "")  # 読めない型
            whole = write_heads(place, shapes).read_bytes()
            for data in (whole[:-1], whole[:50], b"", b"\xff" * 64, struct.pack("<Q", 2) + b"[]", struct.pack("<Q", 8) + b'{"a": 1}',
                         b"GGUF", b"GGUF" + b"\xff" * 64, struct.pack("<Q", len(whole) - 8) + whole[8:]):
                place.write_bytes(data)
                with self.subTest(size=len(data)):
                    self.assertEqual(model.recognize(place), "")
            for path in (self.folder, self.folder / "無い.gguf", "", "\0"):
                with self.subTest(path=path):
                    self.assertEqual(model.recognize(path), "")

    def test_a_long_number_at_the_top_does_not_read_the_whole_file(self):
        """見出しの長さに見える所が大きい、別の種類のファイルで、数 GB をメモリーに読まない。"""
        path = self.folder / "high.bin"
        path.write_bytes(struct.pack("<Q", 4000) + b" " * 4000)
        with mock.patch.object(wan_a14b, "LONGEST_HEAD", 3999), mock.patch.object(wan_a14b.json, "loads", side_effect=AssertionError("読んだ")):
            self.assertEqual(model.recognize(path), "")

    def test_the_screen_can_ask_without_loading_the_ai_parts(self):
        path = write_heads(self.folder / "high.safetensors", {"a": (2,)})
        code = "import sys; from moviemaker import wan_a14b_model_store as m; m.recognize(sys.argv[1]); sys.exit('torch' in sys.modules)"
        self.assertEqual(subprocess.run([sys.executable, "-c", code, str(path)], cwd=HERE).returncode, 0)


if __name__ == "__main__":
    unittest.main()
