"""「きれいな絵」を描く処理（moviemaker/fine_picture.py）。小さく作ったモデルで、実際に文を読み、描いて、絵を書くところまで動かす。

torch と diffusers のある所（AI 用の Python）だけで動く。無い所では飛ばす。
"""
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

HAVE = all(importlib.util.find_spec(name) for name in ("torch", "diffusers", "transformers", "safetensors", "tokenizers"))
if HAVE:
    import torch
    from moviemaker import fine_picture as fine

HALF = 0.25, -1.5  # 倍率と、足す値。16 ビットで誤差なく書ける数にする


def half(value):
    return struct.pack("<e", value)


def nibbles(values):
    """前半を下 4 ビット、後半を上 4 ビットに詰める。"""
    middle = len(values) // 2
    return bytes(low | high << 4 for low, high in zip(values[:middle], values[middle:]))


def block(kind, maker):
    """圧縮された 1 まとまりと、その正しい値。ggml の決まりを、そのまま 1 個ずつ計算する。"""
    d, m = HALF
    if kind in (2, 3, 6, 7):
        top = 16 if kind in (2, 3) else 32
        q = [maker.randrange(top) for _ in range(32)]
        fifth = struct.pack("<I", sum((v >> 4) << i for i, v in enumerate(q))) if top == 32 else b""
        head = half(d) + (half(m) if kind in (3, 7) else b"")
        values = [d * v + m if kind in (3, 7) else d * (v - top // 2) for v in q]
        return head + fifth + nibbles([v & 15 for v in q]), values
    if kind == 8:
        q = [maker.randrange(-128, 128) for _ in range(32)]
        return half(d) + struct.pack("<32b", *q), [d * v for v in q]
    if kind == 12:
        scales, floors = ([maker.randrange(64) for _ in range(8)] for _ in range(2))
        q = [maker.randrange(16) for _ in range(256)]
        packed = bytes(s & 63 | (scales[i + 4] >> 4) << 6 for i, s in enumerate(scales[:4]))
        packed += bytes(f & 63 | (floors[i + 4] >> 4) << 6 for i, f in enumerate(floors[:4]))
        packed += bytes(s & 15 | (f & 15) << 4 for s, f in zip(scales[4:], floors[4:]))
        body = b"".join(nibbles(q[at:at + 64]) for at in range(0, 256, 64))
        return half(d) + half(0.5) + packed + body, [d * scales[i // 32] * v - 0.5 * floors[i // 32] for i, v in enumerate(q)]
    if kind == 14:
        q = [maker.randrange(64) for _ in range(256)]
        scales = [maker.randrange(-128, 128) for _ in range(16)]
        low = b"".join(nibbles([v & 15 for v in q[at:at + 128]]) for at in (0, 128))
        high = b"".join(bytes(sum((q[at + 32 * part + i] >> 4) << 2 * part for part in range(4)) for i in range(32)) for at in (0, 128))
        return low + high + struct.pack("<16b", *scales) + half(d), [d * scales[i // 16] * (v - 32) for i, v in enumerate(q)]


def write_gguf(path, tensors, notes=b"", count=0):
    """tensors は、名前から（形, 型, 中身）へ。"""
    text = lambda name: struct.pack("<Q", len(name)) + name.encode()
    head, body = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), count) + notes, b""
    for name, (shape, kind, data) in tensors.items():
        head += text(name) + struct.pack(f"<I{len(shape)}Q", len(shape), *reversed(shape)) + struct.pack("<IQ", kind, len(body))
        body += data + b"\0" * (-len(data) % 32)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(head + b"\0" * (-len(head) % 32) + body)


def plain(weights):
    return {name: (tuple(value.shape), 0, value.detach().float().contiguous().numpy().tobytes()) for name, value in weights.items()}


@unittest.skipUnless(HAVE, "AI 用の部品がありません")
class FineTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))


class WeightsTest(FineTest):
    def test_every_packed_form_returns_the_value_the_format_defines(self):
        import random
        maker = random.Random(3)
        for kind in (2, 3, 6, 7, 8, 12, 14):
            with self.subTest(kind=kind):
                many = fine._BLOCKS[kind][0]
                raw, right = zip(*(block(kind, maker) for _ in range(6)))
                self.assertEqual(len(raw[0]), fine._BLOCKS[kind][1])
                right = torch.tensor(right).view(3, many * 2)
                write_gguf(self.folder / "a.gguf", {"first.weight": ((1,), 0, b"\0" * 4), "w": ((3, many * 2), kind, b"".join(raw))})
                with fine.Weights(self.folder / "a.gguf") as store, mock.patch.object(fine, "PIECE", many * 2):  # 1 行ずつ戻しても同じ
                    self.assertTrue(torch.equal(store.dense("w"), right))
                    self.assertTrue(torch.equal(store.rows("w", [2, 0]), right[[2, 0]]))
                    kept, scale = store.eight("w")
                    self.assertLessEqual(float((kept.float() * scale[:, None] - right).abs().max()), float(scale.max()) * 0.51)

    def test_the_notes_before_the_weights_are_skipped(self):
        """語の一覧のような長い控えがあっても、重みの場所がずれない。"""
        text = lambda name: struct.pack("<Q", len(name)) + name.encode()
        notes = text("words") + struct.pack("<IIQ", 9, 8, 2) + text("ab") + text("c") + text("sizes") + struct.pack("<IIQ3H", 9, 2, 3, 1, 2, 3)
        write_gguf(self.folder / "a.gguf", {"w": ((2,), 0, struct.pack("<2f", 1, 2))}, notes, 2)
        with fine.Weights(self.folder / "a.gguf") as store:
            self.assertEqual(store.dense("w").tolist(), [1, 2])

    def test_a_broken_file_is_told_as_a_broken_model(self):
        """壊れた物は、アプリが照合して取り直せるように、その印の付いた例外で止まる。"""
        path = self.folder / "a.gguf"
        write_gguf(path, {"w": ((64,), 0, b"\0" * 256)})
        whole = path.read_bytes()
        for data in (whole[:-300], whole[:40], b"", b"\0" * len(whole), whole[:24] + b"\xff" * (len(whole) - 24)):
            path.write_bytes(data)
            with self.subTest(size=len(data)), open(path, "rb") as stream, mock.patch.object(fine, "open", create=True, return_value=stream):
                with self.assertRaises(fine.Damaged) as raised, fine.Weights(path) as store:
                    store.dense("w")
                self.assertTrue(raised.exception.model_broken)
                self.assertTrue(stream.closed)  # 開いたままだと、Windows では、壊れたファイルの名前を変えられない
        path.write_bytes(whole)
        with fine.Weights(path) as store, self.assertRaises(fine.Damaged):
            store.dense("無い名前")


class ProductTest(FineTest):
    def test_a_loud_token_does_not_coarsen_the_quiet_ones(self):
        product = fine.pick_product()
        maker = torch.Generator().manual_seed(1)
        kept, scale = torch.randint(-127, 128, (128, 512), generator=maker, dtype=torch.int8), torch.rand(128, generator=maker) + 0.1
        x = torch.randn(8, 512, generator=maker)
        x[0] *= 1000
        right = x @ (kept.float() * scale[:, None]).T
        wrong = (product(kept, scale, x) - right).norm(dim=1) / right.norm(dim=1)
        self.assertLess(float(wrong.max()), 0.05)

    def test_a_pc_without_the_integer_kernels_still_calculates(self):
        """整数の計算の部品が無いか、値がおかしい PC では、止めずに 32 ビットで計算し、理由を記録に残す。"""
        for change in (dict(side_effect=RuntimeError("no kernel")), dict(return_value=torch.zeros(8, 64))):
            said = []
            with self.subTest(change=change), mock.patch.object(fine, "_quick", **change):
                self.assertIs(fine.pick_product(said.append), fine._dense)
            self.assertEqual(len(said), 1)
            self.assertIn("32 ビットで計算します", said[0])


def words(path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {word: i for i, word in enumerate(("?", "user", "a", "cat", "runs", "assistant", "|", "<", ">", "im_start", "im_end"))}
    made = Tokenizer(models.WordLevel(vocab, "?"))
    made.pre_tokenizer = pre_tokenizers.Whitespace()
    path.parent.mkdir(parents=True, exist_ok=True)
    made.save(str(path))
    return made


def reader(path, layers=3, size=64):
    """文を読む部品と同じ形の、小さい重みを書き、比べるための transformers のモデルを返す。"""
    from transformers import Qwen3Config, Qwen3Model
    torch.manual_seed(5)
    model = Qwen3Model(Qwen3Config(vocab_size=16, hidden_size=size, intermediate_size=96, num_hidden_layers=layers, num_attention_heads=32,
                                   num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6, rope_theta=1e6)).eval()
    names = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
             "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm", "input_layernorm": "attn_norm",
             "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
    out = {}
    for name, value in model.state_dict().items():
        if name.startswith("layers."):
            _, number, rest = name.split(".", 2)
            out[f"blk.{number}.{names[rest.removesuffix('.weight')]}.weight"] = value
        elif name.startswith("embed"):
            out["token_embd.weight"] = value
    write_gguf(path, plain(out))
    return model


class ReadTest(FineTest):
    def test_the_words_become_the_same_numbers_as_the_reference_model(self):
        made, model = words(self.folder / fine.WORDS), reader(self.folder / fine.READER)
        with torch.inference_mode():
            found = fine.read_prompt(self.folder, "a cat runs")
            ids = made.encode("<|im_start|>user\na cat runs<|im_end|>\n<|im_start|>assistant\n").ids
            right = model(torch.tensor([ids]), output_hidden_states=True).hidden_states[-2][0]
        self.assertEqual(found.shape, right.shape)
        self.assertLess(float((found - right).abs().max()), 1e-4)


class DrawTest(FineTest):
    """小さいモデルで、文から PNG まで通す。"""

    def setUp(self):
        super().setUp()
        from diffusers import AutoencoderKL
        from safetensors.torch import save_file
        self.enterContext(mock.patch.multiple(fine.Painter, WIDTH=32, HEADS=2, AXES=(4, 6, 6)))
        self.enterContext(mock.patch.object(fine, "HEAVY", 1000))
        words(self.folder / fine.WORDS)
        reader(self.folder / fine.READER)
        torch.manual_seed(2)
        made, extra = {}, {}

        def layer(name, wide, deep, bias=False):
            made[name + ".weight"] = torch.randn(wide, deep) / deep ** 0.5
            if bias:
                made[name + ".bias"] = torch.zeros(wide)

        for at in ("noise_refiner.0.", "context_refiner.0.", "layers.0.", "layers.1."):
            for name, wide, deep in (("attention.qkv", 96, 32), ("attention.out", 32, 32), ("feed_forward.w1", 80, 32), ("feed_forward.w2", 32, 80),
                                     ("feed_forward.w3", 80, 32)):
                layer(at + name, wide, deep)
            for name, size in (("attention.q_norm", 16), ("attention.k_norm", 16), ("attention_norm1", 32), ("attention_norm2", 32),
                               ("ffn_norm1", 32), ("ffn_norm2", 32)):
                made[f"{at}{name}.weight"] = torch.ones(size)
            if not at.startswith("context"):
                layer(at + "adaLN_modulation.0", 128, 256, True)
            for name in ("attention.to_q", "attention.to_k", "attention.to_v", "attention.to_out.0"):
                extra[f"transformer.{at}{name}.lora_A.weight"] = torch.randn(4, 32)
                extra[f"transformer.{at}{name}.lora_B.weight"] = torch.randn(32, 4)
        for name, wide, deep in (("t_embedder.mlp.0", 48, 256), ("t_embedder.mlp.2", 256, 48), ("x_embedder", 32, 64), ("cap_embedder.1", 32, 64),
                                 ("final_layer.linear", 64, 32), ("final_layer.adaLN_modulation.1", 32, 256)):
            layer(name, wide, deep, True)
        made.update({"cap_embedder.0.weight": torch.ones(64), "x_pad_token": torch.ones(1, 32), "cap_pad_token": torch.ones(1, 32)})
        write_gguf(self.folder / fine.PAINTER, plain(made))
        save_file(extra, str(self.folder / fine.STEADY))
        shape = dict(block_out_channels=[32] * 4, latent_channels=16, scaling_factor=0.36, shift_factor=0.11, use_quant_conv=False,
                     use_post_quant_conv=False, down_block_types=["DownEncoderBlock2D"] * 4, up_block_types=["UpDecoderBlock2D"] * 4, layers_per_block=1)
        (self.folder / "vae").mkdir()
        (self.folder / fine.SCREEN_SHAPE).write_text(json.dumps(shape))
        save_file({name: value.contiguous() for name, value in AutoencoderKL(**shape).state_dict().items()}, str(self.folder / fine.SCREEN))
        self.out = self.folder / "絵.png"

    def draw(self, seed=1, **rest):
        return fine.draw("a cat runs", 272, 256, seed, self.out, root=self.folder, **rest)

    def test_one_picture_is_written_and_repeats_for_the_same_seed(self):
        from PIL import Image
        told = []
        self.assertEqual(self.draw(progress=lambda done, text: told.append((done, text))), (272, 256))
        with Image.open(self.out) as picture:
            self.assertEqual((picture.size, picture.mode), ((272, 256), "RGB"))
        first = self.out.read_bytes()
        self.assertEqual([done for done, _ in told], sorted(done for done, _ in told))
        self.assertEqual((told[0][0], told[-1][0]), (0, 1))
        self.assertIn("絵を描いています（2/2 回目）", [text for _, text in told])
        self.draw()
        self.assertEqual(self.out.read_bytes(), first)
        self.draw(seed=2)
        self.assertNotEqual(self.out.read_bytes(), first)
        with mock.patch.dict(fine.STEADY_SCALE, {2: (0.0, 0.0)}):  # 1 回目に足す差分の重みが、効いているか
            self.draw()
        self.assertNotEqual(self.out.read_bytes(), first)

    def test_stopping_leaves_no_picture_and_no_open_file(self):
        """どの段でも、次の層までに止まる。開いたままだと、Windows では、そのあとモデルを消せない。"""
        for stop in (0, 2, 6, 11):
            left, opened = [stop], []
            real = fine.Weights

            class Watched(real):
                def __init__(self, path):
                    super().__init__(path)
                    opened.append(self.stream)

            def cancel():
                left[0] -= 1
                return left[0] < 0

            with self.subTest(stop=stop), mock.patch.object(fine, "Weights", Watched), self.assertRaises(fine.Cancelled):
                self.draw(cancel=cancel)
            self.assertEqual(left, [-1])  # 止めたあとは、もう聞きに来ない
            self.assertTrue(all(stream.closed for stream in opened))
            self.assertEqual([path.name for path in self.folder.iterdir() if path.is_file()], [])

    def test_the_parts_are_never_open_together(self):
        """文を読む部品を捨ててから、描く部品を開く。メモリーに同時に載せないため。"""
        real, live = fine.Weights, []

        class Watched(real):
            def __init__(self, path):
                super().__init__(path)
                live.append(self)
                Watched.most = max(getattr(Watched, "most", 0), sum(not one.stream.closed for one in live))

        with mock.patch.object(fine, "Weights", Watched):
            self.draw()
        self.assertEqual((len(live), Watched.most), (2, 1))

    def test_a_broken_part_is_told_as_a_broken_model(self):
        for name in (fine.WORDS, fine.READER, fine.STEADY, fine.PAINTER, fine.SCREEN):
            path = self.folder / name
            whole = path.read_bytes()
            path.write_bytes(whole[:len(whole) // 2])
            with self.subTest(name=name), self.assertRaises(fine.Damaged):
                self.draw()
            path.write_bytes(whole)
            self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
