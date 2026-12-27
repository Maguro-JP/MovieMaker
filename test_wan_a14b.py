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
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from moviemaker import vace_model_store, video_model_store, wan21_model_store, wan22_model_store, wan_a14b
from moviemaker import wan_a14b_model_store as model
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
    """重みを、配布元と同じ形（12 は 4 ビット、14 は 6 ビット、1 は 16 ビット）に圧縮する。圧縮した中身と、読んだときの正しい値を返す。"""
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


def write_painter(root, weights, fast, seed):
    """片方の重みを書き、差分を足し終えた正しい重み（配布元の名前から値へ）を返す。"""
    from safetensors.torch import save_file
    maker, tensors, right, extra = torch.Generator().manual_seed(seed), {}, {}, {}
    for name, shape in publisher_names().items():
        value = torch.randn(shape, generator=maker) * (1 if len(shape) == 1 and "norm" in name else shape[-1] ** -0.5)
        kind = 1 if len(shape) != 2 or shape[-1] % 256 or not name.startswith("blocks") else 14 if ".v." in name or "ffn.2" in name else 12
        data, right[name] = packed(value, kind)
        tensors[name] = shape, kind, data
        if name.startswith("blocks") and len(shape) == 2:  # 差分は、注意と全結合の層にだけ付く
            down, up = torch.randn(4, shape[1], generator=maker) * 0.3, torch.randn(shape[0], 4, generator=maker) * 0.3
            stem = "diffusion_model." + name.removesuffix(".weight")
            extra.update({stem + ".lora_down.weight": down, stem + ".lora_up.weight": up, stem + ".alpha": torch.tensor(1)})
            right[name] = right[name] + 0.25 * up @ down  # 倍率は、alpha 1 ÷ 階数 4
    write_gguf(root / weights, tensors)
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
        # GPU の有無と、映像の寸法だけを差し替える。ほかは、本番と同じプログラムを動かす
        worker.write_text(f"""import json, sys
sys.path.insert(0, {str(HERE / 'moviemaker')!r})
import generate_ai, wan_a14b
wan_a14b.gpu = lambda: "cpu"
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

    def test_without_a_gpu_it_stops_before_the_long_work(self):
        from moviemaker import generate_ai
        self.lend("wan_a14b", wan_a14b)
        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
                mock.patch.object(generate_ai, "translate") as translate, self.assertRaisesRegex(ValueError, "NVIDIA GPU"):
            generate_ai.main(dict(engine="wan14", prompt="猫", size=(832, 480), count=17, seed=1, folder="."))
        translate.assert_not_called()


def small(item, data):
    return dataclasses.replace(item, size=len(data), sha256=hashlib.sha256(data).hexdigest())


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


if __name__ == "__main__":
    unittest.main()
