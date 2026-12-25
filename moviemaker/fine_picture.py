"""「きれいな絵」: 文章から、質の高い絵を 1 枚描く。NitroFusion2（Z-Image-Turbo を 2 回の計算で描けるようにした物）を CPU で動かす。

AI 用の Python に入る版の diffusers と transformers は、このモデルを知らない。版を上げると、GPU で動画を作る道まで変わるので、
要る計算だけをここに持つ。moviemaker のほかのモジュールを読まない。ファイルの一覧と取得は fine_model_store.py が持つ。

メモリーの使い方:
- 文を読む部品（約 40 億個の重み）は、1 層ずつファイルから読んで使い、すぐに捨てる。通すのは 1 回だけなので、手元に置く意味が無い。
- 描く部品（約 60 億個）も、1 層ずつ読んで使い、捨てる。全部を持つと 6 GB を超え、読み直しをやめて減る時間は 2 割ほど。
  空きのメモリーで道を分けないので、どの PC でも同じ動きになる。
- 文を読む部品と、描く部品と、絵に戻す部品は、同時に持たない。

計算の形（Painter、read_prompt）は、次の公開の実装と同じ結果になるように書いた。どちらも Apache License 2.0。
- diffusers の ZImageTransformer2DModel: Copyright 2025 Alibaba Z-Image Team and The HuggingFace Team
- transformers の Qwen3Model: Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team
許諾の全文: https://www.apache.org/licenses/LICENSE-2.0
"""
import gc
import json
import math
import os
from pathlib import Path
import struct

READER = "text_encoder/Qwen3-4B-Q4_K_M.gguf"
PAINTER = "transformer/nf2-Q4_0.gguf"
STEADY = "transformer/nf2-dedistill-lora.safetensors"
WORDS = "tokenizer/tokenizer.json"
SCREEN = "vae/diffusion_pytorch_model.safetensors"
SCREEN_SHAPE = "vae/config.json"

STEPS = 2
SHIFT = {1: 3.0, 2: 6.0}                     # 配布元の値。ノイズの多い側に時刻を寄せる強さ
STEADY_SCALE = {1: (0.0,), 2: (0.5, 0.0)}    # 配布元の値。2 回で描くとき、1 回目だけ STEADY を半分の強さで足す
LONGEST_PROMPT = 512
HEAVY = 2_000_000  # これより個数の少ない重みは、丸めずに持ち続ける
PIECE = 1 << 20  # 重みを一度に戻す個数。CPU のキャッシュに収まる大きさだと、まとめて戻すより速い


class Damaged(ValueError):
    """モデルのファイルの中身が読めない。model_broken は、アプリに照合と取り直しをさせる印（generate_ai.tell_broken）。"""
    model_broken = True


class Cancelled(RuntimeError):
    """途中で止めた。"""


# --- 重みのファイル（GGUF）を読む ------------------------------------------------

# 型の番号: 値を何個ずつまとめ、それが何バイトか
_BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
           12: (256, 144), 14: (256, 210), 30: (1, 2)}
_PLAIN = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _half(raw):
    import torch
    return raw.contiguous().view(torch.float16).float()


def _nibbles(raw):
    """1 バイトの下 4 ビットを前半、上 4 ビットを後半に並べる。"""
    import torch
    count = raw.shape[-1]
    out = torch.empty(*raw.shape[:-1], count * 2, dtype=torch.float32)
    out[..., :count] = raw & 15
    out[..., count:] = raw >> 4
    return out


def _fifth_bits(raw):
    import torch
    places = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)
    return (raw[..., None] & places).ne(0).flatten(-2)


def decode(kind, raw):
    """まとまりごとに圧縮された重み（uint8、[まとまり, バイト]）を、32 ビットの値に戻す。並びは ggml の決まりのとおり。"""
    import torch
    if kind == 0:
        return raw.contiguous().view(torch.float32)
    if kind == 1:
        return _half(raw)
    if kind == 30:
        return raw.contiguous().view(torch.bfloat16).float()
    if kind == 2:
        return _nibbles(raw[:, 2:]).sub_(8).mul_(_half(raw[:, :2]))
    if kind == 3:
        return _nibbles(raw[:, 4:]).mul_(_half(raw[:, :2])).add_(_half(raw[:, 2:4]))
    if kind == 6:
        return _nibbles(raw[:, 6:]).add_(_fifth_bits(raw[:, 2:6]), alpha=16).sub_(16).mul_(_half(raw[:, :2]))
    if kind == 7:
        return _nibbles(raw[:, 8:]).add_(_fifth_bits(raw[:, 4:8]), alpha=16).mul_(_half(raw[:, :2])).add_(_half(raw[:, 2:4]))
    if kind == 8:
        return raw[:, 2:].contiguous().view(torch.int8).float().mul_(_half(raw[:, :2]))
    if kind == 12:
        low, mid, high = raw[:, 4:8], raw[:, 8:12], raw[:, 12:16]
        scale = torch.cat([low & 63, (high & 15) | ((low >> 2) & 48)], 1).float() * _half(raw[:, :2])
        floor = torch.cat([mid & 63, (high >> 4) | ((mid >> 2) & 48)], 1).float() * _half(raw[:, 2:4])
        values = _nibbles(raw[:, 16:].reshape(-1, 4, 32)).view(-1, 8, 32)
        return values.mul_(scale[..., None]).sub_(floor[..., None])
    if kind == 14:
        low = _nibbles(raw[:, :128].reshape(-1, 2, 64)).view(-1, 8, 32)
        high = raw[:, 128:192].reshape(-1, 2, 1, 32)
        high = torch.cat([(high >> shift) & 3 for shift in (0, 2, 4, 6)], 2).view(-1, 8, 32)
        scale = raw[:, 192:208].contiguous().view(torch.int8).float() * _half(raw[:, 208:210])
        return low.add_(high, alpha=16).sub_(32).view(-1, 16, 16).mul_(scale[..., None])
    raise Damaged(f"この形の重みは読めません: {kind}")


class Weights:
    """GGUF のファイル。重みは、名前で頼まれたときに、その分だけを読む。"""

    def __init__(self, path):
        self.path = Path(path)
        self.places = {}
        self.stream = open(self.path, "rb")
        try:
            self._index()
        except (struct.error, KeyError, UnicodeDecodeError, OverflowError, MemoryError) as exc:
            self.close()
            raise Damaged(f"モデルのファイルが壊れています: {self.path.name}") from exc
        except BaseException:
            self.close()
            raise

    def close(self):
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _take(self, form):
        size = struct.calcsize("<" + form)
        return struct.unpack("<" + form, self.stream.read(size))

    def _text(self):
        return self.stream.read(self._take("Q")[0]).decode("utf-8", "replace")

    def _value(self, kind):
        if kind == 8:
            return self._text()
        if kind == 9:
            inner, count = self._take("IQ")
            if inner in (8, 9):
                for _ in range(count):  # 語の一覧は使わないので、読み飛ばす
                    self._value(inner)
            else:
                self.stream.seek(struct.calcsize("<" + _PLAIN[inner]) * count, os.SEEK_CUR)
            return None
        return self._take(_PLAIN[kind])[0]

    def _index(self):
        magic, version, tensors, notes = self._take("4sIQQ")
        if magic != b"GGUF" or version not in (2, 3):
            raise Damaged(f"モデルのファイルの形が違います: {self.path.name}")
        align = 32
        for _ in range(notes):
            name = self._text()
            value = self._value(self._take("I")[0])
            if name == "general.alignment":
                align = value
        found = []
        for _ in range(tensors):
            name = self._text()
            sizes = self._take(f"{self._take('I')[0]}Q")
            kind, start = self._take("IQ")
            found.append((name, tuple(reversed(sizes)), kind, start))
        base = -(-self.stream.tell() // align) * align
        end = self.path.stat().st_size
        for name, shape, kind, start in found:
            many, size = _BLOCKS[kind]
            bytes_ = math.prod(shape) // many * size
            if base + start + bytes_ > end:
                raise Damaged(f"モデルのファイルが途中で切れています: {self.path.name}")
            self.places[name] = (shape, kind, base + start, bytes_)

    def _pieces(self, name):
        """重み 1 つを、数行ずつ 32 ビットに戻して、（始まりの行, 値）で返す。"""
        import torch
        shape, kind, start, size = self._place(name)
        raw = torch.empty(size, dtype=torch.uint8)
        self.stream.seek(start)
        if self.stream.readinto(memoryview(raw.numpy())) != size:
            raise Damaged(f"モデルのファイルが途中で切れています: {self.path.name}")
        rows, width = shape[0], size // shape[0]
        step = max(1, PIECE * rows // math.prod(shape))
        for row in range(0, rows, step):
            piece = raw[row * width:(row + step) * width].view(-1, _BLOCKS[kind][1])
            yield row, decode(kind, piece).reshape(-1, *shape[1:])

    def _place(self, name):
        if name not in self.places:
            raise Damaged(f"モデルの重みが足りません: {name}")
        return self.places[name]

    def dense(self, name):
        """重み 1 つを、32 ビットで返す。"""
        import torch
        out = torch.empty(self._place(name)[0])
        for row, piece in self._pieces(name):
            out[row:row + len(piece)] = piece
        return out

    def eight(self, name):
        """重み 1 つを、8 ビットの整数と、出力 1 つごとの倍率で返す。"""
        import torch
        shape = self._place(name)[0]
        out, scale = torch.empty(shape, dtype=torch.int8), torch.empty(shape[0])
        for row, piece in self._pieces(name):
            low, high = torch.aminmax(piece, dim=1)
            size = torch.maximum(-low, high).clamp_min_(1e-12).div_(127)
            out[row:row + len(piece)] = piece.div_(size[:, None]).round_()
            scale[row:row + len(piece)] = size
        return out, scale

    def rows(self, name, numbers):
        """頼まれた行だけを、32 ビットで返す（語の表のように、一部だけ要るとき）。"""
        import torch
        shape, kind, start, size = self._place(name)
        width, out = size // shape[0], []
        for number in numbers:
            self.stream.seek(start + number * width)
            raw = bytearray(self.stream.read(width))
            if len(raw) != width:
                raise Damaged(f"モデルのファイルが途中で切れています: {self.path.name}")
            out.append(decode(kind, torch.frombuffer(raw, dtype=torch.uint8).view(-1, _BLOCKS[kind][1])).reshape(1, -1))
        return torch.cat(out)


# --- 掛け算 ----------------------------------------------------------------------

def _dense(kept, scale, x):
    """8 ビットの重みを、掛ける直前に 32 ビットに戻す。整数の計算が使えない PC で使う。"""
    import torch
    from torch.nn import functional
    return functional.linear(x, kept.to(torch.float32).mul_(scale[:, None]))


def _quick(kept, scale, x):
    """8 ビットの整数どうしの掛け算。AVX2 だけの CPU でも、32 ビットの約 5 倍の速さになる。

    入力も丸める。1 つの倍率を全部の点で分け合うと、値の大きい点に引きずられて、ほかの点が粗くなるので、点ごとに大きさをそろえてから渡す。
    """
    import torch
    held = torch._make_per_channel_quantized_tensor(kept, scale.double(), torch.zeros(len(scale), dtype=torch.long), 0)
    packed = torch.ops.quantized.linear_prepack(held, None)
    size = x.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    # True は、入力を 7 ビットに収める印。VNNI の無い CPU では、8 ビットのままだと途中の足し算があふれて、値が壊れる
    return torch.ops.quantized.linear_dynamic(x / size, packed, True).mul_(size)


def pick_product(log=lambda text: None):
    """この PC で、値が正しく出る、いちばん速い掛け算を選ぶ。整数の計算が無いか、値が合わなければ、32 ビットに戻す形にする。"""
    import torch
    maker = torch.Generator().manual_seed(1)
    kept = torch.randint(-127, 128, (64, 256), generator=maker, dtype=torch.int8)
    scale = torch.linspace(0.001, 0.01, 64)
    x = torch.randn(8, 256, generator=maker)
    right = _dense(kept, scale, x)
    reasons = []
    for engine in ("onednn", "x86", "fbgemm"):
        try:
            if engine not in torch.backends.quantized.supported_engines:
                continue
            torch.backends.quantized.engine = engine
            wrong = float((_quick(kept, scale, x) - right).norm() / right.norm())
            if wrong < 0.05:
                return _quick
            reasons.append(f"{engine}: 値の違い {wrong:.3f}")
        except (RuntimeError, AttributeError, NotImplementedError) as exc:
            reasons.append(f"{engine}: {str(exc).splitlines()[0][:200] if str(exc) else type(exc).__name__}")
    log("8 ビットの計算を使えないため、32 ビットで計算します。時間が長くなります（" + ("、".join(reasons) or "この PC の PyTorch に部品がありません") + "）")
    return _dense


# --- 文を読む --------------------------------------------------------------------

def _rms(x, scale, eps):
    import torch
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * scale


def read_prompt(root, prompt, tick=lambda done: None):
    """文を、描く部品が読む数値の列（[語, 2560]）にする。Qwen3-4B の、最後の 1 つ手前の層の出力。"""
    import torch
    from tokenizers import Tokenizer
    from torch.nn import functional
    try:
        words = Tokenizer.from_file(str(Path(root) / WORDS))
    except Exception as exc:  # tokenizers は、壊れたファイルを、種類を分けない例外で伝える
        raise Damaged(f"モデルのファイルが壊れています: {WORDS}") from exc
    ids = words.encode(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids[:LONGEST_PROMPT]
    count, heads, shared, width = len(ids), 32, 8, 128
    freqs = torch.outer(torch.arange(count).float(), 1e6 ** (-torch.arange(0, width, 2).float() / width))
    cos, sin = freqs.cos().repeat(1, 2), freqs.sin().repeat(1, 2)

    def turn(x):
        left, right = x.chunk(2, -1)
        return x * cos + torch.cat([-right, left], -1) * sin

    with Weights(Path(root) / READER) as store:
        layers = sum(name.endswith(".attn_q.weight") for name in store.places)
        x = store.rows("token_embd.weight", ids)

        def through(name, value):
            return functional.linear(value, store.dense(name))

        for number in range(layers - 1):
            tick(number / (layers - 1))
            at = f"blk.{number}."
            y = _rms(x, store.dense(at + "attn_norm.weight"), 1e-6)
            q, k, v = (through(f"{at}attn_{part}.weight", y).view(count, -1, width).transpose(0, 1) for part in "qkv")
            q = turn(_rms(q, store.dense(at + "attn_q_norm.weight"), 1e-6))
            k = turn(_rms(k, store.dense(at + "attn_k_norm.weight"), 1e-6))
            k, v = (part.repeat_interleave(heads // shared, 0) for part in (k, v))
            y = functional.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
            x = x + through(at + "attn_output.weight", y.transpose(0, 1).reshape(count, -1))
            y = _rms(x, store.dense(at + "ffn_norm.weight"), 1e-6)
            x = x + through(at + "ffn_down.weight", functional.silu(through(at + "ffn_gate.weight", y)) * through(at + "ffn_up.weight", y))
    tick(1.0)
    return x


# --- 絵を描く --------------------------------------------------------------------

class _Steady:
    """2 回で描くときの 1 回目に足す、差分の重み（配布元の LoRA）。描く部品の重みには混ぜず、掛け算の横で足す。"""

    PARTS = {"attention.qkv": ("attention.to_q", "attention.to_k", "attention.to_v"), "attention.out": ("attention.to_out.0",)}

    def __init__(self, path):
        from safetensors.torch import load_file
        try:
            self.held = load_file(str(path))
        except Exception as exc:  # safetensors は、壊れたファイルを自分の種類の例外で伝える
            raise Damaged(f"モデルのファイルが壊れています: {Path(path).name}") from exc

    def __call__(self, name, x):
        import torch
        place, _, part = name.partition(".attention.")
        parts = [f"{place}.{one}" for one in self.PARTS["attention." + part]] if part else [name]
        out = []
        for one in parts:
            down, up = (self.held.get(f"transformer.{one}.lora_{side}.weight") for side in "AB")
            if down is None or up is None:
                return None
            out.append((x @ down.float().T) @ up.float().T)
        return torch.cat(out, -1)


class Painter:
    """Z-Image の描く部品。絵の点と文の語を 1 列に並べて、34 の層に通す。"""

    WIDTH, HEADS, AXES, ROUND = 3840, 30, (32, 48, 48), 32

    def __init__(self, path, product, steady=None):
        self.store, self.product, self.steady = Weights(path), product, steady
        self.held, self.strength = {}, 0.0  # held は、小さい重みだけ

    def close(self):
        self.held.clear()
        self.steady = None
        self.store.close()

    def _plain(self, name):
        if name not in self.held:
            self.held[name] = self.store.dense(name)
        return self.held[name]

    def _through(self, name, x):
        """重み name を掛ける。"""
        from torch.nn import functional
        weight = name + ".weight"
        if math.prod(self.store._place(weight)[0]) > HEAVY:
            out = self.product(*self.store.eight(weight), x)
        else:
            out = functional.linear(x, self._plain(weight))
        if name + ".bias" in self.store.places:
            out = out + self._plain(name + ".bias")
        if self.strength and self.steady is not None:
            extra = self.steady(name, x)
            if extra is not None:
                out = out + extra * self.strength
        return out

    def _norm(self, name, x):
        return _rms(x, self._plain(name + ".weight"), 1e-5)

    def _turns(self, places):
        """位置（[点, 3]）ごとの、回す角度。"""
        import torch
        found = [torch.outer(places[:, axis].double(), 256.0 ** (-torch.arange(0, size, 2).double() / size)).float()
                 for axis, size in enumerate(self.AXES)]
        angle = torch.cat(found, 1)
        return torch.polar(torch.ones_like(angle), angle)

    def _attend(self, at, x, turns):
        import torch
        from torch.nn import functional
        count = len(x)
        q, k, v = (part.view(count, self.HEADS, -1) for part in self._through(at + "qkv", x).chunk(3, -1))

        def turn(part, name):
            part = _rms(part, self._plain(at + name), 1e-5)
            pairs = torch.view_as_complex(part.reshape(count, self.HEADS, -1, 2))
            return torch.view_as_real(pairs * turns[:, None]).flatten(2)

        q, k = turn(q, "q_norm.weight"), turn(k, "k_norm.weight")
        out = functional.scaled_dot_product_attention(*(part.transpose(0, 1)[None] for part in (q, k, v)))[0]
        return self._through(at + "out", out.transpose(0, 1).reshape(count, -1))

    def _layer(self, at, x, turns, moment=None):
        from torch.nn import functional
        scale = gate = scale2 = gate2 = 1
        if moment is not None:
            scale, gate, scale2, gate2 = self._through(at + "adaLN_modulation.0", moment).chunk(4, -1)
            scale, gate, scale2, gate2 = 1 + scale, gate.tanh(), 1 + scale2, gate2.tanh()
        x = x + gate * self._norm(at + "attention_norm2", self._attend(at + "attention.", self._norm(at + "attention_norm1", x) * scale, turns))
        y = self._norm(at + "ffn_norm1", x) * scale2
        y = functional.silu(self._through(at + "feed_forward.w1", y)) * self._through(at + "feed_forward.w3", y)
        return x + gate2 * self._norm(at + "ffn_norm2", self._through(at + "feed_forward.w2", y))

    def _padded(self, x, name):
        import torch
        left = -len(x) % self.ROUND
        return torch.cat([x, self._plain(name).view(1, -1).expand(left, -1)]) if left else x

    def __call__(self, picture, words, sigma, tick=lambda done: None):
        """ノイズの混ざった絵 picture（[16, 高さ, 幅]）を見て、きれいな絵へ向かう向きを返す。"""
        import torch
        from torch.nn import functional
        deep, high, wide = picture.shape
        rows, cols = high // 2, wide // 2
        moment = (1 - sigma) * 1000 * torch.exp(-math.log(10000) * torch.arange(128).float() / 128)
        moment = torch.cat([moment.cos(), moment.sin()])[None]
        moment = self._through("t_embedder.mlp.2", functional.silu(self._through("t_embedder.mlp.0", moment)))

        words = self._through("cap_embedder.1", self._norm("cap_embedder.0", words))
        words = self._padded(words, "cap_pad_token")
        places = torch.zeros(len(words), 3)
        places[:, 0] = torch.arange(1, len(words) + 1)
        word_turns = self._turns(places)

        x = picture.view(deep, rows, 2, cols, 2).permute(1, 3, 2, 4, 0).reshape(rows * cols, -1)
        x = self._padded(self._through("x_embedder", x), "x_pad_token")
        places = torch.zeros(len(x), 3)  # 数を合わせる分は、位置を 0 のままにする
        places[:rows * cols, 0] = len(words) + 1
        places[:rows * cols, 1] = torch.arange(rows).repeat_interleave(cols)
        places[:rows * cols, 2] = torch.arange(cols).repeat(rows)
        turns = self._turns(places)

        names = [name[:-len("attention.qkv.weight")] for name in self.store.places if name.endswith("attention.qkv.weight")]
        layers = {kind: sorted((name for name in names if name.startswith(kind + ".")), key=lambda name: int(name.split(".")[1]))
                  for kind in ("noise_refiner", "context_refiner", "layers")}
        done = 0
        for at in layers["noise_refiner"]:
            tick(done / len(names)); done += 1
            x = self._layer(at, x, turns, moment)
        for at in layers["context_refiner"]:
            tick(done / len(names)); done += 1
            words = self._layer(at, words, word_turns)
        x, turns = torch.cat([x, words]), torch.cat([turns, word_turns])
        for at in layers["layers"]:
            tick(done / len(names)); done += 1
            x = self._layer(at, x, turns, moment)
        tick(1.0)
        x = x[:rows * cols]
        x = functional.layer_norm(x, (self.WIDTH,), eps=1e-6) * (1 + self._through("final_layer.adaLN_modulation.1", functional.silu(moment)))
        x = self._through("final_layer.linear", x)
        return x.view(rows, cols, 2, 2, deep).permute(4, 0, 2, 1, 3).reshape(deep, high, wide)


def _show(root, latent):
    """描いた数値を、絵に戻す。"""
    import torch
    from diffusers import AutoencoderKL
    from safetensors.torch import load_file
    shape = json.loads((Path(root) / SCREEN_SHAPE).read_text(encoding="utf-8"))
    vae = AutoencoderKL.from_config(shape)
    vae.encoder = None  # 使うのは、絵に戻す側だけ
    try:
        weights = load_file(str(Path(root) / SCREEN))
        vae.decoder.load_state_dict({name[len("decoder."):]: value for name, value in weights.items() if name.startswith("decoder.")})
    except Exception as exc:
        raise Damaged(f"モデルのファイルが壊れています: {SCREEN}") from exc
    vae.to(torch.float32).eval()
    x = vae.decode(latent[None] / shape["scaling_factor"] + shape["shift_factor"], return_dict=False)[0][0]
    return (x.clamp(-1, 1) + 1).mul_(127.5).round_().to(torch.uint8).permute(1, 2, 0).numpy()


def times(steps):
    """描く時刻の並び。1 がノイズだけ、0 ができた絵。"""
    shift = SHIFT[steps]
    raw = [1 - number / steps for number in range(steps)]
    return [shift * t / (1 + (shift - 1) * t) for t in raw] + [0.0]


def draw(prompt_en, width, height, seed, out_path, progress=lambda done, text: None, cancel=lambda: False, *, root=None, steps=STEPS,
         log=lambda text: None):
    """prompt_en の絵を 1 枚描き、out_path に PNG で置く。width と height は 16 の倍数にそろえる。使った寸法を返す。

    文を読む部品は日本語も読めるので、prompt_en には、英語に訳す前の指示をそのまま渡してよい（訳で落ちる「湯気」なども絵に出る）。

    progress は、進み（0〜1）と、画面に出せる短い文を受け取る。cancel が真を返したら、1 層の計算の区切りで Cancelled を送出し、
    書きかけの絵を残さない。root は、fine_model_store が取得した場所（省くと環境変数 MOVIEMAKER_FINE）。
    """
    import torch
    from PIL import Image
    root = Path(root or os.environ["MOVIEMAKER_FINE"])
    width, height = (max(256, round(side / 16) * 16) for side in (width, height))
    # 進みの割合は、かかる時間の割合に合わせてある
    reading, painting = 0.12, 0.93

    def tick(start, end, text):
        def tell(done):
            if cancel():
                raise Cancelled("中止しました")
            progress(start + (end - start) * done, text)
        return tell

    with torch.inference_mode():
        tick(0, 0, "指示を読んでいます")(0)
        words = read_prompt(root, prompt_en, tick(0, reading, "指示を読んでいます"))
        gc.collect()
        sigmas = times(steps)
        x = torch.randn((1, 16, height // 8, width // 8), generator=torch.Generator().manual_seed(int(seed)))[0]
        painter = Painter(root / PAINTER, pick_product(log), _Steady(root / STEADY) if any(STEADY_SCALE[steps]) else None)
        try:
            for number in range(steps):
                painter.strength = STEADY_SCALE[steps][number]
                span = (painting - reading) / steps
                told = tick(reading + span * number, reading + span * (number + 1), f"絵を描いています（{number + 1}/{steps} 回目）")
                x = x + (sigmas[number] - sigmas[number + 1]) * painter(x, words, sigmas[number], told)
        finally:
            painter.close()
            del painter
            gc.collect()
        tick(painting, 1, "絵に戻しています")(0)
        picture = Image.fromarray(_show(root, x))
    out_path = Path(out_path)
    half = out_path.with_name(out_path.name + ".half")
    try:
        picture.save(half, "PNG")
        os.replace(half, out_path)
    finally:
        half.unlink(missing_ok=True)
    progress(1.0, "絵ができました")
    return width, height
