"""「きれいな絵」を描く処理（moviemaker/fine_picture.py）。小さく作ったモデルで、実際に文を読み、描いて、絵を書くところまで動かす。

torch と diffusers のある所（AI 用の Python）だけで動く。無い所では飛ばす。
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import zlib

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
    if kind == 11:  # 値 = 倍率 × 目盛り × (0〜7 の数 − 4)。3 ビット目だけが、別の所に 1 ビットずつある
        q = [maker.randrange(8) for _ in range(256)]
        scales = [maker.randrange(64) for _ in range(16)]
        top = bytes(sum((q[32 * bit + i] >> 2) << bit for bit in range(8)) for i in range(32))
        low = b"".join(bytes(sum((q[at + 32 * part + i] & 3) << 2 * part for part in range(4)) for i in range(32)) for at in (0, 128))
        packed = nibbles([s & 15 for s in scales]) + bytes(sum((scales[4 * part + i] >> 4) << 2 * part for part in range(4)) for i in range(4))
        return top + low + packed + half(d), [d * (scales[i // 16] - 32) * (v - 4) for i, v in enumerate(q)]
    if kind in (12, 13):
        scales, floors = ([maker.randrange(64) for _ in range(8)] for _ in range(2))
        q = [maker.randrange(16 if kind == 12 else 32) for _ in range(256)]
        packed = bytes(s & 63 | (scales[i + 4] >> 4) << 6 for i, s in enumerate(scales[:4]))
        packed += bytes(f & 63 | (floors[i + 4] >> 4) << 6 for i, f in enumerate(floors[:4]))
        packed += bytes(s & 15 | (f & 15) << 4 for s, f in zip(scales[4:], floors[4:]))
        body = b"".join(nibbles([v & 15 for v in q[at:at + 64]]) for at in range(0, 256, 64))
        if kind == 13:
            body = bytes(sum((q[32 * bit + i] >> 4) << bit for bit in range(8)) for i in range(32)) + body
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
        for kind in (2, 3, 6, 7, 8, 11, 12, 13, 14):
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

    def test_eight_bit_floats_return_the_value_the_format_defines(self):
        """符号 1 ビット、指数 4 ビット（下駄 7）、仮数 3 ビット。無限は無く、いちばん大きい並びだけが非数。"""
        def value(code):
            sign, power, rest = -1 if code & 128 else 1, code >> 3 & 15, code & 7
            return sign * (rest * 2.0 ** -9 if not power else (1 + rest / 8) * 2.0 ** (power - 7))
        codes = [code for code in range(256) if code & 127 != 127]
        found = fine.decode(fine.FLOAT8, torch.tensor(codes, dtype=torch.uint8).view(-1, 1))
        self.assertEqual(found.flatten().tolist(), [value(code) for code in codes])
        self.assertTrue(fine.decode(fine.FLOAT8, torch.tensor([[127]], dtype=torch.uint8)).isnan().all())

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

    def test_every_broken_heading_is_told_as_a_broken_model(self):
        """見出しの数字がどう壊れても、壊れたモデルとして止まる。ほかの例外だと、アプリが取り直しを始めない。"""
        text = lambda name: struct.pack("<Q", len(name)) + name.encode()
        start = lambda tensors, notes: struct.pack("<4sIQQ", b"GGUF", 3, tensors, notes)
        weight = lambda sizes, kind=0, at=0: text("w") + struct.pack(f"<I{len(sizes)}Q", len(sizes), *sizes) + struct.pack("<IQ", kind, at)
        align = lambda kind, value: start(0, 1) + text("general.alignment") + struct.pack("<I", kind) + value
        cases = {
            "そろえる幅が 0": align(4, struct.pack("<I", 0)),
            "そろえる幅が負": align(5, struct.pack("<i", -32)),
            "そろえる幅が文": align(8, text("abc")),
            "そろえる幅が小数": align(6, struct.pack("<f", 32)) ,
            "一覧の一覧が続く": start(0, 1) + text("n") + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 5000,
            "長すぎる一覧": start(0, 1) + text("n") + struct.pack("<IIQ", 9, 4, 2 ** 61 - 1),
            "長すぎる文": start(0, 1) + struct.pack("<Q", 2 ** 62),
            "知らない型の控え": start(0, 1) + text("n") + struct.pack("<I", 99),
            "形が無い": start(1, 0) + weight([]),
            "行が 0": start(1, 0) + weight([4, 0]),
            "まとまりの途中で終わる行": start(1, 0) + weight([33, 1], 2),
            "知らない型の重み": start(1, 0) + weight([4], 99),
            "遠すぎる場所": start(1, 0) + weight([4], 0, 2 ** 63),
            "多すぎる次元": start(1, 0) + text("w") + struct.pack("<I", 2 ** 32 - 1),
        }
        for name, data in cases.items():
            (self.folder / "a.gguf").write_bytes(data + b"\0" * 4096)
            with self.subTest(name), self.assertRaises(fine.Damaged):
                fine.Weights(self.folder / "a.gguf").close()

    def test_the_pieces_are_shared_out_without_waiting_for_each_other(self):
        """重みを戻す間は、1 つの計算を 1 スレッドで済ませ、まとまりごとに手分けする。計算 1 つずつをそろえて待つと、混んだ PC で、手分けしない方が速くなる。"""
        right = torch.randn(64, 256, generator=torch.Generator().manual_seed(1))
        write_gguf(self.folder / "a.gguf", {"w": ((64, 256), 0, right.numpy().tobytes())})
        before, real, seen, kept = torch.get_num_threads(), fine.decode, [], []
        both = threading.Barrier(2, timeout=60)
        self.addCleanup(torch.set_num_threads, before)

        def watched(*args):
            seen.append(torch.get_num_threads())
            if threads == 2:
                both.wait()  # 2 つが同時に動いていなければ、時間切れで落ちる
            return real(*args)

        with fine.Weights(self.folder / "a.gguf") as store, mock.patch.multiple(fine, PIECE=1024, decode=watched):
            for threads in (1, 2):
                torch.set_num_threads(threads)
                with torch.inference_mode():
                    kept.append(store.eight("w"))
                    self.assertTrue(torch.equal(store.dense("w"), right))
                self.assertEqual(torch.get_num_threads(), threads)
            self.assertTrue(all(torch.equal(*pair) for pair in zip(*kept)))
            with mock.patch.object(fine, "decode", side_effect=fine.Damaged("壊れた")), self.assertRaises(fine.Damaged):
                store.dense("w")
            self.assertEqual(torch.get_num_threads(), 2)
        self.assertEqual(set(seen), {1})


class ProductTest(FineTest):
    def test_a_loud_token_does_not_coarsen_the_quiet_ones(self):
        product = fine.pick_product()
        print(f"選ばれた掛け算: {product.__name__}（{torch.backends.quantized.engine}、{torch.backends.cpu.get_cpu_capability()}）", file=sys.stderr, flush=True)
        maker = torch.Generator().manual_seed(1)
        kept, scale = torch.randint(-127, 128, (128, 512), generator=maker, dtype=torch.int8), torch.rand(128, generator=maker) + 0.1
        x = torch.randn(8, 512, generator=maker)
        x[0] *= 1000
        right = x @ (kept.float() * scale[:, None]).T
        wrong = (product(kept, scale, x) - right).norm(dim=1) / right.norm(dim=1)
        self.assertLess(float(wrong.max()), 0.05)

    def test_a_kernel_that_kills_the_process_is_never_used_here(self):
        """CPU に無い命令を使う部品は、例外ではなくプロセスごと止める。別のプロセスで試し、止まった部品をこのプロセスで動かさない。"""
        said, ran = [], []
        def watched(*args):
            ran.append(torch.backends.quantized.engine)
            return quick(*args)
        quick = fine._quick
        have = [name for name in fine.ENGINES if name in torch.backends.quantized.supported_engines]
        dies = "import os, sys; sys.argv[1] in {} and os.kill(os.getpid(), 9); "
        fine._survives.cache_clear()
        self.addCleanup(fine._survives.cache_clear)
        with mock.patch.object(fine, "_TRIAL", dies.format(have[:1]) + fine._TRIAL), mock.patch.object(fine, "_quick", watched):
            fine.pick_product(said.append)
        self.assertNotIn(have[0], ran)
        fine._survives.cache_clear()
        ran.clear()
        with mock.patch.object(fine, "_TRIAL", dies.format(have) + fine._TRIAL), mock.patch.object(fine, "_quick", watched):
            self.assertIs(fine.pick_product(said.append), fine._dense)
        self.assertEqual(ran, [])
        self.assertIn("この CPU では動きません", said[-1])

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

    def test_a_long_prompt_is_cut_and_noted(self):
        """読む語の数には上限がある。切ったことを記録に残さないと、後ろの指示が絵に出ない理由が分からない。"""
        words(self.folder / fine.WORDS), reader(self.folder / fine.READER, layers=2)
        for text, count, notes in (("cat " * 600, 512, 1), ("a cat runs", None, 0)):
            said = []
            with self.subTest(count=count), torch.inference_mode():
                found = fine.read_prompt(self.folder, text, log=said.append)
                self.assertEqual(len(said), notes)
                if count:
                    self.assertEqual(len(found), count)
                    self.assertIn("512", said[0])


def wave(name, *shape):
    """名前と形だけで決まる、-1 から 1 の値。乱数の作り方は PyTorch の版で変わり得るので使わない。"""
    first = zlib.crc32(name.encode()) % 1000
    return torch.tensor([math.sin(first + 1.7 * at) for at in range(math.prod(shape))], dtype=torch.float64).view(shape).float()


def fixed_painter():
    """値の決まった、小さい描く部品の重み。"""
    made = {}

    def layer(name, wide, deep, bias=False):
        made[name + ".weight"] = wave(name, wide, deep) * 1.5 / deep ** 0.5
        if bias:
            made[name + ".bias"] = wave(name + "+", wide) * 0.3

    for at in ("noise_refiner.0.", "context_refiner.0.", "layers.0.", "layers.1."):
        for name, wide, deep in (("attention.qkv", 96, 32), ("attention.out", 32, 32), ("feed_forward.w1", 85, 32), ("feed_forward.w2", 32, 85),
                                 ("feed_forward.w3", 85, 32)):
            layer(at + name, wide, deep)
        for name, size in (("attention.q_norm", 16), ("attention.k_norm", 16), ("attention_norm1", 32), ("attention_norm2", 32), ("ffn_norm1", 32),
                           ("ffn_norm2", 32)):
            made[f"{at}{name}.weight"] = 1 + wave(at + name, size) * 0.3
        if not at.startswith("context"):
            layer(at + "adaLN_modulation.0", 128, 32, True)
    for name, wide, deep in (("t_embedder.mlp.0", 1024, 256), ("t_embedder.mlp.2", 32, 1024), ("x_embedder", 32, 64), ("cap_embedder.1", 32, 8),
                             ("final_layer.linear", 64, 32), ("final_layer.adaLN_modulation.1", 32, 32)):
        layer(name, wide, deep, True)
    made.update({"cap_embedder.0.weight": 1 + wave("cap_embedder.0", 8) * 0.3, "x_pad_token": wave("x_pad_token", 1, 32), "cap_pad_token": wave("cap_pad_token", 1, 32)})
    return made


class PainterTest(FineTest):
    # diffusers 0.43 の ZImageTransformer2DModel に、同じ重みと入力を渡したときの答え（61 個おき）
    RIGHT = (-0.15613, -0.07805, -1.44197, -0.69682, 0.14029, -1.64803, 0.81121, -0.19863,
             1.01798, 0.69675, -0.10218, -0.33747, 1.31769, -0.26534, 1.01395, 1.52428)

    def test_the_answer_is_the_one_of_the_reference_model(self):
        """縦と横、点の並べ方、足す強さのどれが違っても、絵は崩れるだけで、止まりはしない。参照の実装の答えと、数で比べる。"""
        write_gguf(self.folder / "a.gguf", plain(fixed_painter()))
        with mock.patch.multiple(fine.Painter, WIDTH=32, HEADS=2, AXES=(4, 6, 6)), torch.inference_mode():
            painter = fine.Painter(self.folder / "a.gguf", fine._dense)
            self.addCleanup(painter.close)
            found = painter(wave("picture", 16, 6, 10), wave("words", 5, 8), 0.6)
        self.assertEqual(tuple(found.shape), (16, 6, 10))
        self.assertLess(float((found.flatten()[::61] - torch.tensor(self.RIGHT)).abs().max()), 1e-4)

    def test_a_scene_sees_the_sample_and_the_sample_sees_nothing(self):
        """見本は、1 枚だけで計算したとき（最初の場面の絵）と同じ。並べて計算した絵には、見本の見た目が写る。"""
        write_gguf(self.folder / "a.gguf", plain(fixed_painter()))
        pictures, texts = [wave("sample", 16, 6, 10), wave("picture", 16, 6, 10)], [wave("other", 7, 8), wave("words", 5, 8)]
        with mock.patch.multiple(fine.Painter, WIDTH=32, HEADS=2, AXES=(4, 6, 6)), torch.inference_mode():
            painter = fine.Painter(self.folder / "a.gguf", fine._dense)
            self.addCleanup(painter.close)
            alone = [painter(picture, text, 0.6) for picture, text in zip(pictures, texts)]
            sample, scene = painter.together(pictures, texts, 0.6)
            again = painter(pictures[1], texts[1], 0.6)
        self.assertLess(float((sample - alone[0]).abs().max()), 1e-5)
        self.assertGreater(float((scene - alone[1]).abs().max()), 1e-3)
        self.assertLess(float((again - alone[1]).abs().max()), 1e-5, "見本は、次の絵に残りません。")

    def test_a_kept_sample_makes_the_same_scene(self):
        write_gguf(self.folder / "a.gguf", plain(fixed_painter()))
        pictures, texts = [wave("sample", 16, 6, 10), wave("picture", 16, 6, 10)], [wave("other", 7, 8), wave("words", 40, 8)]
        place = self.folder / "見本"
        with mock.patch.multiple(fine.Painter, WIDTH=32, HEADS=2, AXES=(4, 6, 6)), torch.inference_mode():
            painter = fine.Painter(self.folder / "a.gguf", fine._dense)
            self.addCleanup(painter.close)
            painter.look = 2
            wanted = painter.together(pictures, texts, 0.6)[1]
            store = fine._Kept(place, ["印"])
            painter.keeping(store, texts[0], pictures[0], 1)
            painter(pictures[0], texts[0], 0.6)
            store.finish()
            painter.keep, painter.kept = None, fine._Kept(place, ["印"])
            self.assertTrue(painter.kept.find())
            scene = painter(pictures[1], texts[1], 0.6)
            painter.kept.close()
        self.assertFalse(fine._Kept(place, ["別の印"]).find())
        self.assertLess(float((scene - wanted).abs().max()), 1e-3 * float(wanted.abs().max()))

    def test_the_sample_is_seen_at_the_left_of_the_scene(self):
        """同じ位置に重ねて見せると、人や服だけでなく、構図まで写る。横に並べた 2 枚の、左の絵として見せる。"""
        write_gguf(self.folder / "a.gguf", plain(fixed_painter()))
        pictures, texts = [wave("sample", 16, 6, 10), wave("picture", 16, 6, 10)], [wave("other", 7, 8), wave("words", 40, 8)]
        seen, real = [], torch.nn.functional.scaled_dot_product_attention

        def watched(q, k, v, attn_mask=None, **rest):
            seen.append((k[0].transpose(0, 1), attn_mask))
            return real(q, k, v, attn_mask=attn_mask, **rest)
        with mock.patch.multiple(fine.Painter, WIDTH=32, HEADS=2, AXES=(4, 6, 6)), torch.inference_mode(), \
                mock.patch("torch.nn.functional.scaled_dot_product_attention", watched):
            painter = fine.Painter(self.folder / "a.gguf", fine._dense)
            self.addCleanup(painter.close)
            painter.look = 2
            painter.together(pictures, texts, 0.6)
            (own, _), (scene, mask) = seen[-2:]  # 終わりの層の、見本と場面
            points, front = 15, 32  # 3 段 5 列の点。文は、32 個の倍数にそろえる

            def turned(ahead, aside):
                places = torch.tensor([[ahead + 1, at // 5, at % 5 + aside] for at in range(points)], dtype=torch.float32)
                return painter._turns(places)[:, None]
            plainly = torch.view_as_complex(own[:points].reshape(points, 2, -1, 2)) * turned(front, 0).conj()
            placed = torch.view_as_complex(scene[-points:].reshape(points, 2, -1, 2)) * turned(2 * front, -5).conj()
        self.assertLess(float((plainly - placed).abs().max()), 1e-5)
        self.assertEqual(len(scene), 32 + 2 * front + points)
        self.assertTrue(torch.allclose(mask[..., -points:].exp(), torch.tensor(2.)) and bool((mask[..., :-points] == 0).all()))

    def test_the_times_are_the_ones_of_the_publisher(self):
        self.assertEqual(fine.times(1), [1, 0])
        first, second, last = fine.times(2)
        self.assertEqual((first, last), (1, 0))
        self.assertAlmostEqual(second, 6 / 7)


class SizeTest(FineTest):
    def test_the_picture_keeps_the_ratio_and_has_enough_dots(self):
        """点が少ないと、人の体の形が崩れる。頼まれた寸法は、比だけを使う。"""
        for asked, right in (((768, 432), (1024, 576)), ((1920, 1080), (1024, 576)), ((432, 768), (576, 1024)), ((512, 512), (768, 768)),
                             ((832, 480), (1008, 576)), ((4000, 100), (2304, 256)), ((1, 5000), (256, 2304)), ((0, 0), (768, 768))):
            with self.subTest(asked=asked):
                self.assertEqual(fine.picture_size(*asked), right)
        self.assertEqual(fine.picture_size(1920, 1080, 768 * 432), (768, 432))


class DrawTest(FineTest):
    """小さいモデルで、文から PNG まで通す。"""

    def setUp(self):
        super().setUp()
        from diffusers import AutoencoderKL
        from safetensors.torch import save_file
        self.enterContext(mock.patch.multiple(fine.Painter, WIDTH=32, HEADS=2, AXES=(4, 6, 6)))
        self.enterContext(mock.patch.object(fine, "HEAVY", 1000))
        self.enterContext(mock.patch.object(fine, "AREA", 272 * 256))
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

    def test_a_scene_is_drawn_beside_the_sample(self):
        """場面の絵は、最初の場面の絵（文とシード）を見本にして描く。"""
        def made(**rest):
            self.draw(**rest)
            return self.out.read_bytes()
        told = []
        beside = made(look=("a cat", 1), progress=lambda done, text: told.append((done, text)))
        self.assertEqual([done for done, _ in told], sorted(done for done, _ in told))
        self.assertEqual((told[0][0], told[-1][0]), (0, 1))
        self.assertTrue(made(look=("a cat", 1)) == beside)
        for other in (dict(), dict(look=("runs", 1)), dict(look=("a cat", 2)), dict(look=("a cat", 1), seed=2), dict(look=("a cat", 1, 2))):
            self.assertFalse(made(**other) == beside, other)

    def latent(self, **rest):
        """絵に戻す前の数値。絵に戻す段は時間がかかるので、差し替える。"""
        found = []
        with mock.patch.object(fine, "_show", lambda root, latent, tick: found.append(latent) or torch.zeros(8, 8, 3, dtype=torch.uint8).numpy()):
            self.draw(**rest)
        return found[0]

    def test_the_sample_is_calculated_once_for_a_whole_movie(self):
        """最初の場面を描くときに、見本の数値をファイルに残す。次からの場面は、それを読むので、1 枚分の時間で描ける。"""
        kept, counted, real = self.folder / "見本.kept", [], fine.Painter._layer

        def layer(painter, at, *rest):
            counted.append(at)
            return real(painter, at, *rest)
        alone, wanted = self.latent(seed=1), self.latent(seed=2, look=("a cat runs", 1, 2))
        # 数を丸めずに置けば、見本も一緒に計算した絵と、同じ数値になる
        with mock.patch.object(fine.Painter, "_layer", layer), mock.patch.multiple(fine._Kept, KIND="float32", SIZE=4):
            first = self.latent(seed=1, kept=kept)
            one = len(counted)
            self.assertTrue(torch.equal(first, alone) and kept.is_file())
            scene = self.latent(seed=2, look=("a cat runs", 1, 2), kept=kept)
            self.assertEqual(len(counted), 2 * one, "見本を、もう一度計算しています。")
        self.assertTrue(torch.equal(scene, wanted))
        self.assertEqual([path.name for path in self.folder.glob("*.part")], [])

    def test_a_kept_sample_of_another_picture_is_not_used(self):
        kept = self.folder / "見本.kept"
        self.latent(seed=1, kept=kept)
        for look in (("a cat", 1, 2), ("a cat runs", 2, 2)):
            with self.subTest(look):
                self.assertTrue(torch.equal(self.latent(seed=3, look=look, kept=kept), self.latent(seed=3, look=look)))
        self.latent(seed=3, look=("a cat", 1, 2), kept=kept)  # 場面を描くときに計算した見本も、次の場面のために残す
        with mock.patch.object(fine, "read_prompt", wraps=fine.read_prompt) as read:
            self.latent(seed=4, look=("a cat", 1, 2), kept=kept)
        self.assertEqual([call.args[1] for call in read.call_args_list], ["a cat runs"])

    def test_a_picture_is_drawn_even_when_the_sample_cannot_be_kept(self):
        import shutil
        kept = self.folder / "見本.kept"
        wanted = self.latent(seed=2, look=("a cat", 1, 2))
        self.latent(seed=1, look=("a cat", 1), kept=kept)
        whole = kept.read_bytes()
        for broken in (b"", whole[:100], whole[:-10], b"x" * len(whole)):
            kept.write_bytes(broken)
            self.assertTrue(torch.equal(self.latent(seed=2, look=("a cat", 1, 2), kept=kept), wanted))
            self.assertEqual(kept.stat().st_size, len(whole))
        kept.unlink()
        with mock.patch.object(shutil, "disk_usage", return_value=mock.Mock(free=10 ** 9)):  # 空きが少ない
            self.assertTrue(torch.equal(self.latent(seed=2, look=("a cat", 1, 2), kept=kept), wanted))
        self.assertFalse(kept.exists())
        for place in (self.folder / "無い" / "見本.kept", self.folder):
            self.assertTrue(torch.equal(self.latent(seed=2, look=("a cat", 1, 2), kept=place), wanted))
        self.assertEqual([path.name for path in self.folder.glob("*.part")], [])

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

    def refused(self, kind):
        """文を読み始める前に、kind で止まる。"""
        with mock.patch.object(fine, "read_prompt", side_effect=AssertionError("描き始めた")), self.assertRaises(kind) as raised:
            self.draw()
        self.assertEqual([path.name for path in self.folder.iterdir() if path.is_file()], [])
        return raised.exception

    def test_a_missing_or_broken_part_is_found_before_drawing(self):
        """描き終えてから読む部品の壊れも、先に見つける。数分待たせたあとで失敗させない。"""
        for name in (fine.WORDS, fine.READER, fine.STEADY, fine.PAINTER, fine.SCREEN, fine.SCREEN_SHAPE):
            path = self.folder / name
            aside = path.with_suffix(".aside")
            path.rename(aside)
            with self.subTest(missing=name):
                self.refused(fine.Damaged)
            aside.rename(path)
        shape = json.loads((self.folder / fine.SCREEN_SHAPE).read_text())
        for name, data in ((fine.SCREEN_SHAPE, b""), (fine.SCREEN_SHAPE, b"\0" * 300), (fine.SCREEN_SHAPE, b"\xff"), (fine.SCREEN_SHAPE, b"[]"),
                           (fine.SCREEN_SHAPE, b"[" * 100000), (fine.SCREEN_SHAPE, b"{}"),
                           (fine.SCREEN_SHAPE, json.dumps({**shape, "scaling_factor": 0}).encode()),
                           (fine.SCREEN_SHAPE, json.dumps({**shape, "shift_factor": None}).encode()),
                           (fine.SCREEN_SHAPE, json.dumps({**shape, "scaling_factor": math.nan}).encode()),
                           (fine.SCREEN_SHAPE, json.dumps({**shape, "layers_per_block": 2}).encode()),
                           (fine.SCREEN, (self.folder / fine.SCREEN).read_bytes()[:-8]), (fine.SCREEN, b"\0" * 500),
                           (fine.STEADY, (self.folder / fine.STEADY).read_bytes()[:-8]), (fine.STEADY, (self.folder / fine.SCREEN).read_bytes())):
            path = self.folder / name
            whole = path.read_bytes()
            path.write_bytes(data)
            with self.subTest(name=name, data=data[:30]):
                self.refused(fine.Damaged)
            path.write_bytes(whole)

    def test_the_check_works_in_a_process_that_has_just_started(self):
        """作成のたびに新しいプロセスで動くので、diffusers をここで初めて読み込む。この試験のプロセスでは、もう読み込んである。"""
        code = ("import sys; from pathlib import Path; from moviemaker import fine_picture as fine; import torch\n"
                "with torch.inference_mode(): fine._ready(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[2] + '.half'))")
        done = subprocess.run([sys.executable, "-B", "-c", code, str(self.folder), str(self.out)], cwd=Path(__file__).parent, capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[-2000:])

    def test_an_output_that_cannot_be_written_is_found_before_drawing(self):
        """出力先の問題は、モデルの壊れとは分ける。取り直しても直らないため。"""
        self.out = self.folder / "無い" / "絵.png"
        self.assertFalse(getattr(self.refused(OSError), "model_broken", False))
        self.out = self.folder / "絵.png"
        self.out.mkdir()
        self.refused(OSError)

    def test_stopping_works_while_the_picture_is_restored(self):
        """絵に戻す段は 1 分近くかかる。その途中でも、書く直前でも止まる。"""
        texts, steps = [], []
        self.draw(progress=lambda done, text: texts.append(text), cancel=lambda: steps.append(len(texts)) and False)
        restoring = [number for number, told in enumerate(steps) if "絵に戻しています" in texts[told - 1:told]]
        self.assertGreater(len(restoring), 20)
        self.assertEqual(texts.count("絵を描いています（1/2 回目）"), 5)  # 4 つの層の前と、終わり
        self.out.unlink()
        for stop in (restoring[0], restoring[len(restoring) // 2], len(steps) - 1):
            left = [stop]

            def cancel():
                left[0] -= 1
                return left[0] < 0

            with self.subTest(stop=stop), self.assertRaises(fine.Cancelled):
                self.draw(cancel=cancel)
            self.assertEqual(left, [-1])
            self.assertEqual([path.name for path in self.folder.iterdir() if path.is_file()], [])

    def test_stopping_works_after_the_file_is_written_and_before_it_is_placed(self):
        with self.assertRaises(fine.Cancelled):
            self.draw(cancel=self.out.with_name(self.out.name + ".half").exists)
        self.assertEqual([path.name for path in self.folder.iterdir() if path.is_file()], [])

    def test_a_picture_that_cannot_be_placed_leaves_nothing_behind(self):
        with mock.patch.object(fine.os, "replace", side_effect=PermissionError("使用中")), self.assertRaises(PermissionError):
            self.draw()
        self.assertEqual([path.name for path in self.folder.iterdir() if path.is_file()], [])


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "アプリの部品がありません")
class CleanupTest(unittest.TestCase):
    def test_the_model_is_not_offered_while_a_picture_is_being_made(self):
        """「きれいな絵」は AI 作画の中で使う。作成中に消せると、作成が途中で失敗する。"""
        from moviemaker import cleanup, fine_model_store
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"MOVIEMAKER_FINE": "", "MOVIEMAKER_TURBO": ""}):
            hub = Path(os.path.realpath(folder)) / "hub"
            path = fine_model_store.snapshot_root(str(hub)) / fine_model_store._FILES[0].path
            path.parent.mkdir(parents=True)
            with open(path, "wb") as file:
                file.truncate(2_000_000)
            for using, offered in ((), 1), (("wan",), 1), (("turbo",), 0), (("fine",), 0):
                with self.subTest(using=using):
                    self.assertEqual(len(list(cleanup.models(cleanup.Places(hub=str(hub), using=frozenset(using)), lambda: None))), offered)


if __name__ == "__main__":
    unittest.main()
