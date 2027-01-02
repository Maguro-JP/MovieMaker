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
from concurrent.futures import ThreadPoolExecutor
import errno
from functools import lru_cache
import gc
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

READER = "text_encoder/Qwen3-4B-Q4_K_M.gguf"
PAINTER = "transformer/nf2-Q4_0.gguf"
STEADY = "transformer/nf2-dedistill-lora.safetensors"
WORDS = "tokenizer/tokenizer.json"
SCREEN = "vae/diffusion_pytorch_model.safetensors"
SCREEN_SHAPE = "vae/config.json"

STEPS = 2
SHIFT = {1: 3.0, 2: 6.0}                     # 配布元の値。ノイズの多い側に時刻を寄せる強さ
STEADY_SCALE = {1: (0.0,), 2: (0.5, 0.0)}    # 配布元の値。2 回で描くとき、1 回目だけ STEADY を半分の強さで足す
ANOTHER = .5                                 # 見本と違うシードで描くとき（場面の作り直し）に、ノイズのうち、そのシードの物に替える割合
LONGEST_PROMPT = 512
AREA = 1024 * 576  # 描く絵の点の数。768×432 では、人の体の形が崩れることがある
HEAVY = 2_000_000  # これより個数の少ない重みは、丸めずに持ち続ける
# この処理を動かすプロセスの環境変数。PyTorch のスレッドが、次の計算を待つ間に CPU を回し続けないようにする。混んだ PC で、待つだけの
# スレッドが計算を遅らせるため。PyTorch を読み込むときに読まれるので、起動する側が渡す（1 つ目は GCC、2 つ目は Windows の PyTorch の部品用）
WORKER_ENV = {"OMP_WAIT_POLICY": "PASSIVE", "KMP_BLOCKTIME": "0"}
PIECE = 1 << 20  # 重みを一度に戻す個数。CPU のキャッシュに収まる大きさだと、まとめて戻すより速い


class Damaged(ValueError):
    """モデルのファイルの中身が読めない。model_broken は、アプリに照合と取り直しをさせる印（generate_ai.tell_broken）。"""
    model_broken = True


class Cancelled(RuntimeError):
    """途中で止めた。"""


# --- 重みのファイル（GGUF）を読む ------------------------------------------------

FLOAT8 = -1  # 8 ビットの小数（float8_e4m3fn）。safetensors だけにあり、GGUF の番号が無い。GGUF の番号は 0 以上なので、ぶつからない
# 型の番号: 値を何個ずつまとめ、それが何バイトか
_BLOCKS = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
           11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2), FLOAT8: (1, 1)}
_PLAIN = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _half(raw):
    import torch
    return raw.contiguous().view(torch.float16).float()


def _nibbles(raw):
    """1 バイトの下 4 ビットを前半、上 4 ビットを後半に並べる。"""
    import torch
    count = raw.shape[-1]
    out = torch.empty(*raw.shape[:-1], count * 2, dtype=torch.float32, device=raw.device)
    out[..., :count] = raw & 15
    out[..., count:] = raw >> 4
    return out


def _fifth_bits(raw):
    import torch
    places = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=raw.device)
    return (raw[..., None] & places).ne(0).flatten(-2)


def _spread_bits(raw):
    """32 バイトから、256 個の値の 1 ビットずつを出す。i 番目の値のビットは、i % 32 バイト目の、下から i // 32 個目にある。"""
    import torch
    return torch.stack([(raw >> shift) & 1 for shift in range(8)], 1)


def decode(kind, raw):
    """まとまりごとに圧縮された重み（uint8、[まとまり, バイト]）を、32 ビットの値に戻す。並びは ggml の決まりのとおり。"""
    import torch
    if kind == 0:
        return raw.contiguous().view(torch.float32)
    if kind == 1:
        return _half(raw)
    if kind == 30:
        return raw.contiguous().view(torch.bfloat16).float()
    if kind == FLOAT8:
        return raw.contiguous().view(torch.float8_e4m3fn).float()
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
    if kind == 11:
        low = raw[:, 32:96].reshape(-1, 2, 1, 32)
        low = torch.cat([(low >> shift) & 3 for shift in (0, 2, 4, 6)], 2).view(-1, 8, 32)
        values = low.float().add_(_spread_bits(raw[:, :32]), alpha=4).sub_(4).view(-1, 16, 16)
        scale = torch.cat([raw[:, 96:104] & 15, raw[:, 96:104] >> 4], 1)
        scale = scale | torch.cat([((raw[:, 104:108] >> shift) & 3) << 4 for shift in (0, 2, 4, 6)], 1)
        return values.mul_((scale.float().sub_(32) * _half(raw[:, 108:110]))[..., None])
    if kind in (12, 13):  # 13 は、間に、5 ビット目だけの並びが入る
        low, mid, high = raw[:, 4:8], raw[:, 8:12], raw[:, 12:16]
        scale = torch.cat([low & 63, (high & 15) | ((low >> 2) & 48)], 1).float() * _half(raw[:, :2])
        floor = torch.cat([mid & 63, (high >> 4) | ((mid >> 2) & 48)], 1).float() * _half(raw[:, 2:4])
        values = _nibbles(raw[:, -128:].reshape(-1, 4, 32)).view(-1, 8, 32)
        if kind == 13:
            values.add_(_spread_bits(raw[:, 16:48]), alpha=16)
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
        except Damaged:
            self.close()
            raise
        except (struct.error, LookupError, ArithmeticError, ValueError, TypeError, RecursionError, MemoryError) as exc:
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

    def _within(self, size):
        """ここから size バイトが、ファイルの中にあるか確かめる。壊れた数字のとおりに、大きなメモリーを取らないため。"""
        if self.stream.tell() + size > self.end:
            raise Damaged(f"モデルのファイルが途中で切れています: {self.path.name}")
        return size

    def _take(self, form):
        return struct.unpack("<" + form, self.stream.read(self._within(struct.calcsize("<" + form))))

    def _text(self):
        return self.stream.read(self._within(self._take("Q")[0])).decode("utf-8", "replace")

    def _value(self, kind):
        if kind == 8:
            return self._text()
        if kind == 9:
            inner, count = self._take("IQ")
            if inner in (8, 9):
                for _ in range(count):  # 語の一覧は使わないので、読み飛ばす
                    self._value(inner)
            else:
                self.stream.seek(self._within(struct.calcsize("<" + _PLAIN[inner]) * count), os.SEEK_CUR)
            return None
        return self._take(_PLAIN[kind])[0]

    def _index(self):
        self.end = self.path.stat().st_size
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
        if not isinstance(align, int) or align <= 0:
            raise Damaged(f"モデルのファイルが壊れています: {self.path.name}")
        base = -(-self.stream.tell() // align) * align
        for name, shape, kind, start in found:
            many, size = _BLOCKS[kind]
            if not shape or 0 in shape or shape[-1] % many:
                raise Damaged(f"モデルのファイルが壊れています: {self.path.name}")
            bytes_ = math.prod(shape) // many * size
            if base + start + bytes_ > self.end:
                raise Damaged(f"モデルのファイルが途中で切れています: {self.path.name}")
            self.places[name] = (shape, kind, base + start, bytes_)

    def packed(self, name):
        """重み 1 つを、圧縮されたまま返す。（uint8 の並び、型の番号、形）。"""
        import torch
        shape, kind, start, size = self._place(name)
        raw = torch.empty(size, dtype=torch.uint8)
        self.stream.seek(start)
        if self.stream.readinto(memoryview(raw.numpy())) != size:
            raise Damaged(f"モデルのファイルが途中で切れています: {self.path.name}")
        return raw, kind, shape

    def _each(self, name, put):
        """重み 1 つを、数行ずつ 32 ビットに戻して、put(行の範囲, 値) に渡す。

        何行ずつかを単位に、スレッドで手分けする。PyTorch は、足し算 1 つごとに全部のスレッドの終わりを待つので、ほかの処理で混んだ PC では、
        1 スレッドの倍の時間がかかる。手分けの中の計算は 1 スレッドにして、待ち合わせを、重み 1 つにつき 1 回にする。
        """
        import torch
        raw, kind, shape = self.packed(name)
        size = len(raw)
        rows, width = shape[0], size // shape[0]
        step = max(1, PIECE * rows // math.prod(shape))
        starts = range(0, rows, step)

        def one(row):
            with torch.inference_mode():  # この印はスレッドごとなので、手分けした先でも付ける
                piece = raw[row * width:(row + step) * width].view(-1, _BLOCKS[kind][1])
                put(slice(row, min(row + step, rows)), decode(kind, piece).reshape(-1, *shape[1:]))

        threads = torch.get_num_threads()
        hands = min(threads, len(starts))
        torch.set_num_threads(1)  # 新しいスレッドは、始まったときのこの数を引き継ぐ
        try:
            if hands == 1:
                for row in starts:
                    one(row)
            else:
                with ThreadPoolExecutor(hands) as pool:
                    list(pool.map(one, starts))
        finally:
            torch.set_num_threads(threads)

    def _place(self, name):
        if name not in self.places:
            raise Damaged(f"モデルの重みが足りません: {name}")
        return self.places[name]

    def dense(self, name):
        """重み 1 つを、32 ビットで返す。"""
        import torch
        out = torch.empty(self._place(name)[0])
        self._each(name, lambda rows, piece: out[rows].copy_(piece))
        return out

    def eight(self, name):
        """重み 1 つを、8 ビットの整数と、出力 1 つごとの倍率で返す。"""
        import torch
        shape = self._place(name)[0]
        out, scale = torch.empty(shape, dtype=torch.int8), torch.empty(shape[0])

        def put(rows, piece):
            low, high = torch.aminmax(piece, dim=1)
            size = torch.maximum(-low, high).clamp_min_(1e-12).div_(127)
            out[rows] = piece.div_(size[:, None]).round_().to(torch.int8)
            scale[rows] = size

        self._each(name, put)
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


ENGINES = ("onednn", "x86", "fbgemm")  # 速い順
# 引数は、部品の名前と、このファイルのあるディレクトリ。Windows では、止まったときのダイアログを出さない（0x8003 は、エラーの窓を出さない印）
_TRIAL = """import sys
if sys.platform == "win32":
    import ctypes
    ctypes.windll.kernel32.SetErrorMode(0x8003)
sys.path.insert(0, sys.argv[2])
import fine_picture
fine_picture._error_of(sys.argv[1])
"""


def _error_of(engine):
    """engine で掛けた値の、正しい値との違いの割合。"""
    import torch
    maker = torch.Generator().manual_seed(1)
    kept = torch.randint(-127, 128, (64, 256), generator=maker, dtype=torch.int8)
    scale = torch.linspace(0.001, 0.01, 64)
    x = torch.randn(8, 256, generator=maker)
    right = _dense(kept, scale, x)
    torch.backends.quantized.engine = engine
    return float((_quick(kept, scale, x) - right).norm() / right.norm())


@lru_cache(maxsize=None)
def _survives(engine):
    """engine の計算を、別のプロセスで最後まで動かせるか。

    部品が CPU に無い命令を使うと、例外にならずにプロセスごと止まる。このプロセスで試すと、作成がそこで終わる。
    """
    try:
        return subprocess.run([sys.executable, "-B", "-c", _TRIAL, engine, str(Path(__file__).resolve().parent)], stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def pick_product(log=lambda text: None):
    """この PC で、値が正しく出る、いちばん速い掛け算を選ぶ。整数の計算が無いか、値が合わなければ、32 ビットに戻す形にする。"""
    import torch
    reasons = []
    for engine in ENGINES:
        try:
            if engine not in torch.backends.quantized.supported_engines:
                continue
            if not _survives(engine):
                reasons.append(f"{engine}: この CPU では動きません")
                continue
            wrong = _error_of(engine)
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


def read_prompt(root, prompt, tick=lambda done: None, log=lambda text: None):
    """文を、描く部品が読む数値の列（[語, 2560]）にする。Qwen3-4B の、最後の 1 つ手前の層の出力。"""
    import torch
    from tokenizers import Tokenizer
    from torch.nn import functional
    try:
        words = Tokenizer.from_file(str(Path(root) / WORDS))
    except Exception as exc:  # tokenizers は、壊れたファイルを、種類を分けない例外で伝える
        raise Damaged(f"モデルのファイルが壊れています: {WORDS}") from exc
    ids = words.encode(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids
    if len(ids) > LONGEST_PROMPT:
        log(f"指示が長いため、初めの {LONGEST_PROMPT} 語だけを使います（全部で {len(ids)} 語）。後ろの指示は、絵に出ません。")
        ids = ids[:LONGEST_PROMPT]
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


class _Kept:
    """見本の、層ごとの（鍵, 値）を置くファイル。1 本の動画では、どの場面も同じ見本を見るので、計算は 1 回で済ませる。

    1024×576 の 2 回の計算で 2.1 GB になる（半分の精度）。置けないときは、置かずに描く。どの場面も、見本を自分で計算できる。"""

    SPARE = 4 * 10 ** 9  # 置いたあとに残しておく空き
    KIND, SIZE = "float16", 2  # 1 つの数の型と、バイト数

    def __init__(self, path, mark):
        self.path, self.mark = Path(path), mark
        self.part = self.path.with_name(self.path.name + ".part")
        self.stream, self.front, self.shape = None, 0, None

    def find(self):
        """この見本の数値が、そろって置いてあれば、読む用意をして True。"""
        try:
            self.stream = self.path.open("rb")
            top = json.loads(self.stream.readline(10000))
            self.front, self.shape = top["front"], top["shape"]
            if top["mark"] == self.mark and self.path.stat().st_size == self.stream.tell() + top["parts"] * self.SIZE * math.prod(self.shape):
                return True
        except (OSError, ValueError, KeyError, TypeError):
            pass
        self.close()
        return False

    def start(self, front, shape, parts):
        """書き始める。parts は、置く（鍵, 値）の数の合計（鍵と値で 2）。空きが少ないか、書けなければ False。"""
        try:
            if shutil.disk_usage(self.path.parent).free < parts * self.SIZE * math.prod(shape) + self.SPARE or self.path.is_dir():
                return False
            self.stream = self.part.open("wb")
            self.stream.write(json.dumps({"mark": self.mark, "front": front, "shape": shape, "parts": parts}).encode() + b"\n")
            return True
        except OSError:
            self.close()
            return False

    def put(self, *values):
        import torch
        try:
            for value in values if self.stream else ():
                value.contiguous().to(getattr(torch, self.KIND)).numpy().tofile(self.stream)
        except OSError:  # 途中で空きが無くなったなど。見本を置かないだけで、絵は描き続ける
            self.close()

    def take(self):
        import numpy
        import torch
        count = math.prod(self.shape)
        return tuple(torch.from_numpy(numpy.fromfile(self.stream, self.KIND, count)).float().view(self.shape) for _ in range(2))

    def finish(self):
        """書き終えた物を、次の場面が見つけられる名前にする。"""
        if self.stream:
            try:
                self.stream.close()
                os.replace(self.part, self.path)
            except OSError:
                pass
        self.close()

    def close(self):
        if self.stream:
            try:
                self.stream.close()
            except OSError:
                pass
            self.stream = None
        try:
            self.part.unlink(missing_ok=True)
        except OSError:
            pass


class Painter:
    """Z-Image の描く部品。絵の点と文の語を 1 列に並べて、34 の層に通す。"""

    WIDTH, HEADS, AXES, ROUND = 3840, 30, (32, 48, 48), 32

    def __init__(self, path, product, steady=None):
        self.store, self.product, self.steady = Weights(path), product, steady
        self.held, self.strength = {}, 0.0  # held は、小さい重みだけ
        self.seen, self.sample, self.aside = None, False, None  # seen は、見本の点の（鍵, 値）。sample は、見本を計算している間だけ真
        self.look = 1  # 見本の点を、描く絵の点の何倍重く見るか。10 倍では、場面の人が消える
        self.keep = self.kept = None  # 計算した見本を置くファイルと、置いてある見本を読むファイル（_Kept）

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
        weight = None
        if at.startswith("layers."):
            if self.sample:
                self.seen = k[:self.points], v[:self.points]
                if self.keep:
                    self.keep.put(*self.seen)
            elif self.kept or self.seen is not None:
                key, value = self.kept.take() if self.kept else self.seen
                # 描く絵の左隣に並べた絵として見せる。同じ位置に重ねて見せると、人や服だけでなく、構図まで写る
                moved = torch.view_as_complex(key.reshape(self.points, self.HEADS, -1, 2)) * self.aside[:, None]
                k, v = torch.cat([k, torch.view_as_real(moved).flatten(2)]), torch.cat([v, value])
                weight = torch.zeros(1, 1, 1, len(k))
                weight[..., count:] = math.log(self.look)
        out = functional.scaled_dot_product_attention(*(part.transpose(0, 1)[None] for part in (q, k, v)), attn_mask=weight)[0]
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
        return self.together([picture], [words], sigma, tick)[0]

    def _layers(self):
        names = [name[:-len("attention.qkv.weight")] for name in self.store.places if name.endswith("attention.qkv.weight")]
        return {kind: sorted((name for name in names if name.startswith(kind + ".")), key=lambda name: int(name.split(".")[1]))
                for kind in ("noise_refiner", "context_refiner", "layers")}

    def together(self, pictures, words, sigma, tick=lambda done: None):
        """pictures と words の組ごとの向きを、並べた順に返す。2 枚なら、前が見本で、後ろの絵に見本の見た目を写す。

        1 層ずつ代わる代わる計算する。見本を先に全部計算してメモリーに取っておくと、途中の数値だけで 2 GB になる。"""
        import torch
        fronts = list(map(self.front, words))
        self.aside = self._turns(torch.tensor([[fronts[-1] - (self.kept.front if self.kept else fronts[0]), 0, -(pictures[0].shape[-1] // 2)]]))
        passes = [self._pass(picture, text, sigma) for picture, text in zip(pictures, words)]
        layers = sum(map(len, self._layers().values()))
        try:
            for done in range(-1, layers):  # 始めの 1 回は、層の前まで
                found = []
                for number, one in enumerate(passes):
                    if done >= 0:
                        tick((done + number / len(passes)) / layers)
                    self.sample = number + 1 < len(passes) or self.keep is not None and number == 0
                    found.append(next(one))
                self.seen = None
            tick(1.0)
            return found
        finally:
            self.seen, self.sample = None, False

    def front(self, words):
        """絵の点の位置は、文の点の数だけ後ろになる。"""
        return -(-len(words) // self.ROUND) * self.ROUND

    def keeping(self, store, words, picture, steps):
        """これから計算する見本を、store に置く。steps は、計算の回数。"""
        _, high, wide = picture.shape
        shape = [high // 2 * (wide // 2), self.HEADS, self.WIDTH // self.HEADS]
        self.keep = store if store.start(self.front(words), shape, 2 * steps * len(self._layers()["layers"])) else None

    def _pass(self, picture, words, sigma):
        """1 枚の絵の計算。層の前ごとに止まって None を、終わりに向きを渡す。"""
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
        self.points, layers = rows * cols, self._layers()
        for at in layers["noise_refiner"]:
            yield None
            x = self._layer(at, x, turns, moment)
        for at in layers["context_refiner"]:
            yield None
            words = self._layer(at, words, word_turns)
        x, turns = torch.cat([x, words]), torch.cat([turns, word_turns])
        for at in layers["layers"]:
            yield None
            x = self._layer(at, x, turns, moment)
        x = x[:rows * cols]
        x = functional.layer_norm(x, (self.WIDTH,), eps=1e-6) * (1 + self._through("final_layer.adaLN_modulation.1", functional.silu(moment)))
        x = self._through("final_layer.linear", x)
        yield x.view(rows, cols, 2, 2, deep).permute(4, 0, 2, 1, 3).reshape(deep, high, wide)


def _screen(root, device="cpu"):
    """絵に戻す部品の、設定と、重みを入れる前の形。device が meta なら、形だけを作り、メモリーを使わない。"""
    import torch
    from diffusers import AutoencoderKL
    try:
        shape = json.loads((Path(root) / SCREEN_SHAPE).read_text(encoding="utf-8"))
        if not (math.isfinite(shape["scaling_factor"]) and shape["scaling_factor"] and math.isfinite(shape["shift_factor"])):
            raise ValueError("絵に戻す倍率がおかしい")
        with torch.device(device):  # diffusers の読み込みは、この外で済ませる。meta の中で初めて読み込むと、失敗する
            vae = AutoencoderKL.from_config(shape)
    except Exception as exc:  # 設定の値がどうおかしいかで、diffusers の例外の種類が変わる
        raise Damaged(f"モデルのファイルが壊れています: {SCREEN_SHAPE}") from exc
    vae.encoder = None  # 使うのは、絵に戻す側だけ
    return shape, vae


def _heading(path):
    """safetensors の、重みの名前と形。中身は読まない。長さが足りないファイルも、ここで分かる。"""
    from safetensors import safe_open
    try:
        with safe_open(str(path), "pt") as held:
            return {name: tuple(held.get_slice(name).get_shape()) for name in held.keys()}
    except Exception as exc:
        raise Damaged(f"モデルのファイルが壊れています: {path.name}") from exc


def _ready(root, out_path, half):
    """描き始める前に、最後まで描けるかを確かめる。描き終えてから読む部品と出力先の問題を、数分待たせたあとで知らせないため。"""
    for name in (WORDS, READER, STEADY, PAINTER, SCREEN, SCREEN_SHAPE):
        if not (root / name).is_file():
            raise Damaged(f"モデルのファイルがありません: {name}")
    if not any(name.endswith(".lora_A.weight") for name in _heading(root / STEADY)):
        raise Damaged(f"モデルのファイルが壊れています: {STEADY}")
    vae = _screen(root, "meta")[1]
    found = _heading(root / SCREEN)
    if {"decoder." + name: tuple(value.shape) for name, value in vae.decoder.state_dict().items()} != {
            name: size for name, size in found.items() if name.startswith("decoder.")}:
        raise Damaged(f"モデルのファイルが壊れています: {SCREEN_SHAPE}、{SCREEN}")
    # 出力先の問題は、モデルを取り直しても直らないので、Damaged にしない
    if out_path.is_dir():
        raise IsADirectoryError(errno.EISDIR, "同じ名前のフォルダーがあるため、絵を保存できません", str(out_path))
    half.open("wb").close()
    half.unlink()


def _show(root, latent, tick=lambda done: None):
    """描いた数値を、絵に戻す。計算 1 つごとに tick を呼ぶ（1 分近くかかるので、途中でも止められるようにする）。"""
    import torch
    from safetensors.torch import load_file
    shape, vae = _screen(root)
    try:
        weights = load_file(str(Path(root) / SCREEN))
        vae.decoder.load_state_dict({name[len("decoder."):]: value for name, value in weights.items() if name.startswith("decoder.")})
    except Exception as exc:
        raise Damaged(f"モデルのファイルが壊れています: {SCREEN}") from exc
    vae.to(torch.float32).eval()
    parts, done = [part for part in vae.decoder.modules() if not any(part.children())], []

    def before(*_):
        tick(min(1.0, len(done) / len(parts)))
        done.append(1)

    for part in parts:
        part.register_forward_pre_hook(before)
    x = vae.decode(latent[None] / shape["scaling_factor"] + shape["shift_factor"], return_dict=False)[0][0]
    return (x.clamp(-1, 1) + 1).mul_(127.5).round_().to(torch.uint8).permute(1, 2, 0).numpy()


def _stamp(path):
    """ファイルの中身が替わったかを見分ける印。"""
    found = path.stat()
    return [found.st_size, found.st_mtime_ns]


def times(steps):
    """描く時刻の並び。1 がノイズだけ、0 ができた絵。"""
    shift = SHIFT[steps]
    raw = [1 - number / steps for number in range(steps)]
    return [shift * t / (1 + (shift - 1) * t) for t in raw] + [0.0]


def picture_size(width, height, area=None):
    """頼まれた寸法と同じ比で、点の数が area（省くと AREA）に近い、描く寸法を返す。どちらの辺も 16 の倍数で、256 以上。"""
    area = area or AREA
    ratio = max(1, width) / max(1, height)
    limit = area / 256 ** 2  # これより細長いと、短い辺が 256 を割る
    ratio = min(max(ratio, 1 / limit), limit)
    return tuple(max(256, round(math.sqrt(area * part) / 16) * 16) for part in (ratio, 1 / ratio))


def draw(prompt_en, width, height, seed, out_path, progress=lambda done, text: None, cancel=lambda: False, *, root=None, steps=STEPS,
         log=lambda text: None, area=None, look=None, kept=None):
    """prompt_en の絵を 1 枚描き、out_path に PNG で置く。描いた絵の寸法を返す。

    width と height は、縦横の比だけを使い、描く寸法は picture_size が決める。小さい動画でも、絵は形の崩れにくい大きさで描く。

    文を読む部品は日本語も読めるので、prompt_en には、英語に訳す前の指示をそのまま渡してよい（訳で落ちる「湯気」なども絵に出る）。

    look（見本の絵の、文とシード。続けて、見本を見る重み）があれば、見本も一緒に計算して、人と服と画風を見本にそろえる。時間は倍になる。
    kept（ファイルの場所）があれば、計算した見本をそこに置き、同じ見本の次の絵は、それを読んで 1 枚分の時間で描く。look が無いときは、この絵を見本として置く。

    描き始める前に、モデルの一式と出力先を確かめる。モデルが欠けているか壊れていれば Damaged、出力先に書けなければ OSError を送出する。

    progress は、進み（0〜1）と、画面に出せる短い文を受け取る。cancel が真を返したら、計算の区切りで Cancelled を送出し、
    書きかけの絵を残さない。root は、fine_model_store が取得した場所（省くと環境変数 MOVIEMAKER_FINE）。
    """
    import torch
    from PIL import Image
    root = Path(root or os.environ["MOVIEMAKER_FINE"])
    out_path = Path(out_path)
    half = out_path.with_name(out_path.name + ".half")
    width, height = picture_size(width, height, area)
    # 進みの割合は、かかる時間の割合に合わせてある
    reading, painting = 0.05, 0.88

    def tick(start, end, text):
        def tell(done):
            if cancel():
                raise Cancelled("中止しました")
            progress(start + (end - start) * done, text)
        return tell

    with torch.inference_mode():
        tick(0, 0, "指示を読んでいます")(0)
        _ready(root, out_path, half)
        first, first_seed = look[:2] if look else (prompt_en, seed)
        store = _Kept(kept, [first, int(first_seed), width, height, steps, *(_stamp(root / name) for name in (READER, PAINTER, STEADY))]) if kept else None
        known = bool(look and store and store.find())
        beside = look and not known
        words = [read_prompt(root, first, tick(0, reading / 2, "指示を読んでいます"))] if beside else []
        words.append(read_prompt(root, prompt_en, tick(reading / 2 if beside else 0, reading, "指示を読んでいます"), log))
        gc.collect()
        sigmas = times(steps)

        def noise(number):
            return torch.randn((1, 16, height // 8, width // 8), generator=torch.Generator().manual_seed(int(number)))[0]
        pictures = [noise(first_seed)]
        if look:
            pictures.append(pictures[0] if first_seed == seed else math.sqrt(1 - ANOTHER ** 2) * pictures[0] + ANOTHER * noise(seed))
        pictures = pictures[-len(words):]  # 置いてある見本を読むときは、場面の絵だけを計算する
        painter = Painter(root / PAINTER, pick_product(log), _Steady(root / STEADY) if any(STEADY_SCALE[steps]) else None)
        painter.look = look[2] if look and len(look) > 2 else 1
        try:
            if known:
                painter.kept = store
            elif store:
                painter.keeping(store, words[0], pictures[0], steps)
            for number in range(steps):
                painter.strength = STEADY_SCALE[steps][number]
                span = (painting - reading) / steps
                told = tick(reading + span * number, reading + span * (number + 1), f"絵を描いています（{number + 1}/{steps} 回目）")
                ways = painter.together(pictures, words, sigmas[number], told)
                pictures = [x + (sigmas[number] - sigmas[number + 1]) * way for x, way in zip(pictures, ways)]
            if painter.keep:
                store.finish()
        finally:
            if store:
                store.close()
            painter.close()
            del painter
            gc.collect()
        told = tick(painting, 1, "絵に戻しています")
        told(0)
        picture = Image.fromarray(_show(root, pictures[-1], told))
    try:
        picture.save(half, "PNG")
        told(1)
        os.replace(half, out_path)
    finally:
        half.unlink(missing_ok=True)
    progress(1.0, "絵ができました")
    return width, height
