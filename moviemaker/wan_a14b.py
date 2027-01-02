"""Wan 2.2 A14B: 文章から（T2V）、または 1 枚の絵と文章から（I2V）動画を作る。ノイズの多い前半と少ない後半で、別の重み（約 143 億個ずつ）を使い、4 回の計算で仕上げる。

圧縮した重み（GGUF）と、4 回で仕上げるための差分の重み（LoRA）を、足りない部品を入れずに読む。gguf や peft を足すと、
取得済みの AI 用の Python を、全員が入れ直すことになるため。ほかのアプリで使っている、別の圧縮や形式のファイルは、own.json に書かれた
場所から、写さずに読む。moviemaker のほかのモジュールは、fine_picture（GGUF の読み方）と
wan_idle（区画に分けた decode）だけを読む。ファイルの一覧と取得は wan_a14b_model_store.py が持つ。

GPU のメモリーの使い方:
- 重みは、1 つずつファイルから読み、圧縮されたまま GPU に送り、使う直前に戻し、すぐに捨てる。空きの量で道を分けないので、
  どの PC でも同じ動きになる。読み直しは、メモリーが空いていれば、Windows が持つ控えから届く。
- 文を読む部品、前半の重み、後半の重み、映像に戻す部品は、同時に載せない。
- いちばん場所を取る途中の値（全結合層の中）は、点をいくつかに区切って計算する。

T2V と I2V は、同じ形の別の重み。I2V は、ノイズの混ざった映像と一緒に、「どのコマが決まっているか」の印と、最初のコマだけを入れた映像を受け取る。
どちらの一式かは、保存先の config.json の入力の数で見分ける。

LoRA は、戻した重みに、その場で足す。圧縮し直さないので、足した分が粗くならない。式と倍率（alpha / 階数）、時刻、2 つの重みを
替える所は、配布元の推論の作りに合わせた。
"""
from contextlib import suppress
from typing import NamedTuple
import gc
import json
import math
import os
from pathlib import Path
import re
import stat
import struct

try:
    from fine_picture import _BLOCKS, FLOAT8, Damaged, Weights, decode
except ImportError:
    from moviemaker.fine_picture import _BLOCKS, FLOAT8, Damaged, Weights, decode

HIGH, LOW = "transformer/high-noise-Q4_K_M.gguf", "transformer/low-noise-Q4_K_M.gguf"
HIGH_FAST, LOW_FAST = "transformer/high-noise-4steps-lora.safetensors", "transformer/low-noise-4steps-lora.safetensors"
SHAPE = "transformer/config.json"
OWN = "own.json"  # 利用者が前から持っているファイルの場所を、保存先に覚えておく控え
# 公式の 3/5 分割の大きさ。取得の一覧もこの値を使い、作成で選ぶ一式と食い違わせない。
READER_SIZES = {3: (4935812536, 4983103192, 1442935480),
                5: (4972389712, 4899225672, 4966309504, 4999880704, 2885866152)}

STEPS, SHIFT, BOUNDARY = 4, 5.0, 0.875  # 配布元の値。時刻が BOUNDARY 以上の間は、ノイズの多い側の重みを使う
BOUNDARY_FROM_PICTURE = 0.9  # 絵から作る重みの、配布元の値
LONGEST_PROMPT = 512
WORK = "bfloat16"  # 途中の値の型
PIECE = 1 << 24   # 重みを一度に戻す個数。戻す途中の 32 ビットの値が、GPU のメモリーを取りすぎないようにする
TOKENS = 4096     # 全結合層を一度に計算する点の数
MEMORY = "VRAM が 12 GB 以上の GPU を勧めます。"
FULL_OTHER = "GPU のメモリーが不足しました。秒数を短くするか、ほかの GPU を使うアプリを閉じてから試してください。"
FULL = FULL_OTHER + MEMORY
# GPU のメモリーに入らないときに、縦横をこの割合に縮めて描き直す。人や物の形が保てる大きさ（480×272 前後）で止める
SMALLER = (1, 0.77, 0.58)
DREW_SMALL = "縮めて作成"  # 縮めて描いたことを、画面に伝える知らせの名前（desktop.py が会話に出す）
NO_GPU = "Wan 2.2 A14B には BF16 対応の NVIDIA GPU と CUDA 版 PyTorch が必要です。"
NO_PICTURE = "資料絵を選んでください。Wan 2.2 A14B の「画像から動画」は、選んだ絵を最初のコマにして動かします。"
NOT_FETCHED = "Wan 2.2 A14B のモデルがまだありません。ヘルプメニューの「モデル一覧…」で取得してください。"
OWN_BROKEN = "手元のモデルのファイルを読めません: {}。ヘルプメニューの「モデル一覧…」で、ほかのファイルを選ぶか、モデルを取得してください。"
LONGEST_HEAD = 100_000_000  # safetensors の決まりにある、見出しの長さの上限


# --- 利用者が前から持っているファイル --------------------------------------------------

def own(root):
    """root で使うと覚えた、手元のファイル。役（high、low、reader）から場所へ。

    今も在って、覚えたときと大きさの同じ物だけを返す。前半と後半は、片方だけでは作れないので、両方あるときだけ返す。
    保存先に書けず、代わりの場所に取得した一式では、もとの保存先（隣の .from に書いてある。video_model_store）の控えも見る。"""
    root, found = Path(root), {}
    for home in (lambda: root, lambda: Path(root.with_name(root.name + ".from").read_text(encoding="utf-8"))):
        try:
            kept = json.loads((home() / OWN).read_text(encoding="utf-8"))
            found = {role: kept[role] for role in ("high", "low", "reader")
                     if role in kept and os.path.isfile(kept[role]) and os.path.getsize(kept[role]) == kept["sizes"][role]}
            break
        except (OSError, ValueError, TypeError, LookupError, RecursionError):  # 控えが無いか、壊れている
            continue
    if ("high" in found) != ("low" in found):
        found.pop("high", None), found.pop("low", None)
    return found


# --- 重みを読む --------------------------------------------------------------------

def _bare(places):
    """名前の前に付くことのある、入れ物の名前を外す。ほかのアプリの一式から取り出したファイルに付いている。"""
    return {re.sub(r"^(model\.)?diffusion_model\.", "", name): value for name, value in places.items()}


class Packed(Weights):
    """GGUF のファイル。"""

    def _index(self):
        super()._index()
        self.places = _bare(self.places)


class Plain(Weights):
    """safetensors のファイル。GGUF と同じ形で、名前で頼まれた分だけを読む。

    8 ビットの小数の重みには、重みごとに 1 つの倍率（X.weight に対する X.scale_weight）が付くことがある。戻した値に掛けると、
    もとの大きさになる。倍率を無視しても止まらず、崩れた映像になるだけなので、読めない形の倍率なら断る。"""
    KINDS = {"F32": 0, "F16": 1, "BF16": 30, "F8_E4M3": FLOAT8}
    ASIDE = "scaled_fp8", "spiece_model"  # 重みではない物。8 ビットの小数の印と、一緒に入っている語彙

    def _index(self):
        self.end = self.path.stat().st_size
        size = self._take("Q")[0]
        if size > LONGEST_HEAD:  # 別の種類のファイル。大きな数字のとおりに、中身を全部読まない
            raise Damaged(f"モデルのファイルの形が違います: {self.path.name}")
        heads = json.loads(self.stream.read(self._within(size)))
        if not isinstance(heads, dict):
            raise Damaged(f"モデルのファイルが壊れています: {self.path.name}")
        self.numbers, self.scales = {}, {}
        for name, item in heads.items():
            if name == "__metadata__" or name.rpartition(".")[2] in self.ASIDE or name.endswith(".scale_input"):
                continue  # scale_input は、入力も 8 ビットに丸めるときの物で、ここでは丸めない
            (start, stop), shape = item["data_offsets"], tuple(item["shape"])
            start, stop = start + 8 + size, stop + 8 + size
            if not 8 + size <= start <= stop <= self.end:
                raise Damaged(f"モデルのファイルが途中で切れています: {self.path.name}")
            if name.endswith(".alpha"):
                self.stream.seek(start)
                self.numbers[name] = float(struct.unpack({"I64": "<q", "F32": "<f"}[item["dtype"]], self.stream.read(stop - start))[0])
                continue
            if name.endswith(".scale_weight"):
                if math.prod(shape) != 1:
                    raise Damaged(f"この形の重みは読めません: {name}")
                self.stream.seek(start)
                self.scales[name.removesuffix("scale_weight") + "weight"] = float(
                    struct.unpack({"F16": "<e", "F32": "<f"}[item["dtype"]], self.stream.read(stop - start))[0])
                continue
            kind = self.KINDS[item["dtype"]]
            if not shape or 0 in shape or math.prod(shape) * _BLOCKS[kind][1] != stop - start:
                raise Damaged(f"モデルのファイルが壊れています: {self.path.name}")
            self.places[name] = (shape, kind, start, stop - start)
        self.places, self.numbers, self.scales = map(_bare, (self.places, self.numbers, self.scales))

    def rows(self, name, numbers):
        return super().rows(name, numbers) * self.scales.get(name, 1)


def opened(path, mine=False):
    """重みのファイルを開く。形式は、名前ではなく中身で見分ける。mine は、利用者が前から持っているファイルの印。

    手元のファイルが読めないときは、アプリの一式の照合と取り直しでは直らないので、壊れたモデル（Damaged）とは別に、どのファイルかを伝える。"""
    try:
        with open(path, "rb") as stream:
            packed = stream.read(4) == b"GGUF"
        return (Packed if packed else Plain)(path)
    except (Damaged, OSError) as exc:
        if not mine:
            raise
        raise ValueError(OWN_BROKEN.format(path)) from exc


def restore(packed, device, dtype, extra=None, size=1):
    """圧縮された重みを、device の上で dtype に戻す。extra は、足す差分の（up, down, 倍率）。size は、戻した値に掛ける倍率。"""
    import torch
    raw, kind, shape = packed
    raw = raw.to(device)
    out = torch.empty(shape, dtype=dtype, device=device)
    rows, width = shape[0], len(raw) // shape[0]
    step = max(1, PIECE * rows // math.prod(shape))
    for row in range(0, rows, step):
        piece = decode(kind, raw[row * width:(row + step) * width].view(-1, _BLOCKS[kind][1])).reshape(-1, *shape[1:])
        if size != 1:
            piece = piece * size
        if extra is not None:
            up, down, scale = extra
            piece = torch.addmm(piece, up[row:row + step], down, alpha=scale)
        out[row:row + step] = piece
    return out


class Source:
    """部品の名前から重みを出す。files は重みのファイル、names は、部品の名前からファイルの中の名前へ、fast は足す差分。"""

    def __init__(self, files, rename=lambda name: name, fast=None):
        self.files, self.fast = list(files), fast
        self.found = {rename(name): (file, name) for file in self.files for name in file.places}
        self.extra = {}
        if fast is None:
            return
        names = {name: part for part, (_, name) in self.found.items()}
        for name in fast.places:
            stem, ending = name, None
            for ending in (".lora_down.weight", ".lora_up.weight"):
                if name.endswith(ending):
                    stem = name[:-len(ending)].removeprefix("diffusion_model.") + ".weight"
                    break
            if stem not in names:  # 黙って飛ばすと、4 回では仕上がらない、ぼやけた映像になる
                raise Damaged(f"モデルの差分の重みが合いません: {name}")
            self.extra.setdefault(names[stem], {})[ending] = name
        for part, pair in self.extra.items():
            shape = self.shape(part)
            down, up = (fast._place(pair.get(ending, part + ending))[0] for ending in (".lora_down.weight", ".lora_up.weight"))
            if up != (shape[0], down[0]) or down[1:] != shape[1:]:
                raise Damaged(f"モデルの差分の重みの形が合いません: {part}")

    def close(self):
        for file in (*self.files, *filter(None, (self.fast,))):
            file.close()

    def shape(self, part):
        if part not in self.found:
            raise Damaged(f"モデルの重みが足りません: {part}")
        file, name = self.found[part]
        return file.places[name][0]

    def take(self, part, device, dtype):
        import torch
        self.shape(part)
        file, name = self.found[part]
        extra = None
        if pair := self.extra.get(part):
            down, up = (restore(self.fast.packed(pair[ending]), device, torch.float32) for ending in (".lora_down.weight", ".lora_up.weight"))
            alpha = self.fast.numbers.get(pair[".lora_down.weight"].removesuffix(".lora_down.weight") + ".alpha", len(down))
            extra = up, down, alpha / len(down)
        return restore(file.packed(name), device, dtype, extra, getattr(file, "scales", {}).get(name, 1))


# --- 部品に、重みを使う直前に渡す -----------------------------------------------------

def _streamed():
    """torch を読み込んだあとに作る、重みを持たない全結合層。"""
    import torch
    from torch.nn import functional

    class Streamed(torch.nn.Module):
        weight = None  # transformers は、層の重みの型を見る。無い物として通す

        def __init__(self, source, name, old):
            super().__init__()
            self.source, self.name, self.has_bias = source, name, old.bias is not None
            if source.shape(name + ".weight") != (old.out_features, old.in_features):
                raise Damaged(f"モデルの重みの形が合いません: {name}")

        def take(self, x):
            return (self.source.take(self.name + ".weight", x.device, x.dtype),
                    self.source.take(self.name + ".bias", x.device, x.dtype) if self.has_bias else None)

        def forward(self, x):
            return functional.linear(x, *self.take(x))

    class Wide(torch.nn.Module):
        """2 つの全結合層。中の値は入力の約 2.7 倍の大きさになるので、点を区切って計算する。重みを戻すのは 1 回だけ。"""

        def __init__(self, first, second):
            super().__init__()
            self.first, self.second = first, second

        def forward(self, x):
            first, second = self.first.take(x), self.second.take(x)
            out = torch.empty_like(x)
            for at in range(0, x.shape[1], TOKENS):
                out[:, at:at + TOKENS] = functional.linear(
                    functional.gelu(functional.linear(x[:, at:at + TOKENS], *first), approximate="tanh"), *second)
            return out

    return Streamed, Wide


def _fill(model, source, device, dtype, exact=()):
    """model の全結合層を、使う直前に読む物に替え、残りの小さな重みを device に置く。exact は、32 ビットで持つ物の名前。"""
    import torch
    Streamed, _ = _streamed()
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and not any(part in exact for part in name.split(".")):
            model.get_submodule(name.rpartition(".")[0]).add_module(name.rpartition(".")[2], Streamed(source, name, module))
    for name, old in list(model.named_parameters()):
        if source.shape(name) != tuple(old.shape):
            raise Damaged(f"モデルの重みの形が合いません: {name}")
        kind = torch.float32 if any(part in exact for part in name.split(".")) else dtype
        parent, _, leaf = name.rpartition(".")
        model.get_submodule(parent)._parameters[leaf] = torch.nn.Parameter(source.take(name, device, kind), requires_grad=False)


# --- 文を読む ----------------------------------------------------------------------

READER_CHOICE = ".moviemaker-reader-choice.json"
READER_CHANGED = "文を読む部品のファイルが確認後に変わりました。モデル一覧で「このモデルを使う」を押し、もう一度確かめてください。"


def reader_paths(root, count):
    return [Path(root) / f"text_encoder/model-{at:05d}-of-{count:05d}.safetensors" for at in range(1, count + 1)]


def reader_stamp(path):
    """中身を読み直さずに、照合した時のファイルかを見分ける。"""
    try:
        info = Path(path).lstat()
        if stat.S_ISREG(info.st_mode) and not getattr(info, "st_reparse_tag", 0) & 0x20000000:
            return [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino]
    except OSError:
        pass
    return None


class ReaderRecord(NamedTuple):
    count: int
    bad: str | None
    stamp: list | None
    valid: bool
    model: dict | None = None  # 旧版の控えは文を読む部品だけ。モデル全体の照合済みとはみなさない


def reader_record(root):
    """照合して選んだ一式の控え。無いときだけ None、変わった/読めない控えは無効と答える。

    既知破損のファイルが入れ替わっても、直ったと確かめるまでは元の 3 分割に戻らない。
    """
    root = Path(root)
    invalid = ReaderRecord(0, None, None, False)
    note = root / READER_CHOICE
    try:
        note.lstat()
    except FileNotFoundError:
        return None
    except OSError:
        return invalid
    try:
        if reader_stamp(note) is None:
            return invalid
        with note.open("rb") as stream:
            raw = stream.read(16385)
        if len(raw) > 16384:
            return invalid
        data = json.loads(raw)
        count, name, bad, good = data["count"], data["bad"], data["stamp"], data["files"]
        if data["version"] != 1 or type(count) is not int or count not in (3, 5):
            return invalid
        if name is not None:
            if count != 5 or name not in [path.name for path in reader_paths(root, 3)]:
                return invalid
            if bad is None or reader_stamp(root / "text_encoder" / name) != bad:
                return invalid
        elif bad is not None:
            return invalid
        stamps = [reader_stamp(path) for path in reader_paths(root, count)]
        valid = all(one is not None for one in stamps) and stamps == good
        model = data.get("model")
        return ReaderRecord(count, name, bad, valid, model if isinstance(model, dict) else None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return invalid


def reader_files(root):
    """文を読む部品の重み。手元の 1 つのファイルがあれば、それを使う。無ければ、アプリの 3 つに分けた物か、前からある 5 つに分けた物の、
    そろっている方を使う。どれも同じモデル。"""
    if "reader" in (held := own(root)):
        return [Path(held["reader"])]
    if record := reader_record(root):
        if record.valid:
            return reader_paths(root, record.count)
        raise ValueError(READER_CHANGED)
    other = None
    for count, sizes in READER_SIZES.items():
        found = reader_paths(root, count)
        try:
            if not all(path.is_file() for path in found):
                continue
            infos = [path.lstat() for path in found]
        except OSError:
            continue
        if (tuple(info.st_size for info in infos) == sizes
                and all(stat.S_ISREG(info.st_mode) and not getattr(info, "st_reparse_tag", 0) & 0x20000000 for info in infos)):
            return found  # 公式の一式がそろう方。名前だけある途中の物は、先に読まない
        if other is None:
            other = found
    if other is not None:
        return other  # 自分で用意した、公式とは容量の違う一式も、従来の読み方を保つ
    raise ValueError(NOT_FETCHED)


def read_prompt(root, prompt, device):
    """文を、映像を描く部品が読む数値の列（[1, 512, 幅]）にする。語の無い所は 0。"""
    import torch
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    from transformers import T5TokenizerFast, UMT5Config, UMT5EncoderModel
    root = Path(root)
    words = T5TokenizerFast.from_pretrained(str(root / "tokenizer"), local_files_only=True)
    ids = words(prompt_clean(prompt), max_length=LONGEST_PROMPT, truncation=True).input_ids
    files = []
    source = None
    try:
        for path in reader_files(root):
            files.append(opened(path, root not in path.parents))
        source = Source(files)
        with torch.device("meta"):
            model = UMT5EncoderModel(UMT5Config.from_pretrained(str(root / "text_encoder"), local_files_only=True)).eval()
        # 語の表（約 10 億個）は、使う行だけを読む。残りの部品には、行の無い表として渡す
        shared, name = source.found.get("shared.weight", (None, None))
        if shared is None:
            raise Damaged("モデルの重みが足りません: shared.weight")
        table = shared.rows(name, ids).to(device)
        model.shared = model.encoder.embed_tokens = torch.nn.Identity()
        _fill(model, source, device, torch.float32)
        found = model(inputs_embeds=table[None], attention_mask=torch.ones(1, len(ids), device=device)).last_hidden_state
        out = found.new_zeros(1, LONGEST_PROMPT, found.shape[-1])
        out[:, :len(ids)] = found
        return out
    finally:
        for file in files:
            file.close()


# --- 映像を描く --------------------------------------------------------------------

# ファイルの中の名前から、diffusers の部品の名前へ。上から順に置き換える
_NAMES = (("time_embedding.0.", "condition_embedder.time_embedder.linear_1."), ("time_embedding.2.", "condition_embedder.time_embedder.linear_2."),
          ("text_embedding.0.", "condition_embedder.text_embedder.linear_1."), ("text_embedding.2.", "condition_embedder.text_embedder.linear_2."),
          ("time_projection.1.", "condition_embedder.time_proj."), ("head.head.", "proj_out."), ("head.modulation", "scale_shift_table"),
          (".modulation", ".scale_shift_table"), (".self_attn.", ".attn1."), (".cross_attn.", ".attn2."), (".q.", ".to_q."), (".k.", ".to_k."),
          (".v.", ".to_v."), (".o.", ".to_out.0."), (".ffn.0.", ".ffn.net.0.proj."), (".ffn.2.", ".ffn.net.2."),
          (".norm3.", ".norm2."))  # 本家は、2 つ目の注意の前の物を norm3 と呼ぶ
_EXACT = ("time_embedder", "scale_shift_table", "norm2")  # diffusers が 32 ビットで持つ物。粗くすると、明るさや色がずれる


def part_name(name):
    for old, new in _NAMES:
        name = name.replace(old, new)
    return name


class Painter:
    """片方の重みで、ノイズの混ざった映像から、進む向きを計算する。weights は、root の中の名前か、手元のファイルの絶対パス。"""

    def __init__(self, root, weights, fast, device, dtype):
        import torch
        from diffusers import WanTransformer3DModel
        from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed
        root = Path(root)
        config = json.loads((root / SHAPE).read_text(encoding="utf-8"))
        with torch.device("meta"):
            self.model = WanTransformer3DModel.from_config(config).eval()
        shape = self.model.config
        self.model.rope = WanRotaryPosEmbed(shape.attention_head_dim, shape.patch_size, shape.rope_max_seq_len).to(device)
        self.files = [opened(root / weights, Path(weights).is_absolute())]
        try:
            self.files.append(Plain(root / fast))
            source = Source(self.files[:1], part_name, self.files[1])
            _fill(self.model, source, device, dtype, _EXACT)
        except BaseException:
            self.close()
            raise
        _, Wide = _streamed()
        for block in self.model.blocks:
            block.ffn = Wide(block.ffn.net[0].proj, block.ffn.net[2])
        self.device, self.dtype = device, dtype

    def close(self):
        for file in self.files:
            file.close()

    def __call__(self, picture, words, time):
        import torch
        return self.model(picture.to(self.dtype), torch.tensor([time], device=self.device, dtype=torch.float32), words.to(self.dtype),
                          return_dict=False)[0].float()


def times(steps=STEPS, shift=SHIFT):
    """ノイズの割合を、初めの 1 から最後の 0 まで並べる。shift は、ノイズの多い側に寄せる強さ。"""
    return [shift * at / (1 + (shift - 1) * at) for at in (1 - step / steps for step in range(steps))] + [0.0]


def _release():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _codec(root, device, notify):
    """映像と潜在の値を行き来する部品と、潜在の値の平均と幅。"""
    import torch
    from diffusers import AutoencoderKLWan
    try:
        from wan_idle import enable_tiling
    except ImportError:
        from moviemaker.wan_idle import enable_tiling
    vae = AutoencoderKLWan.from_pretrained(str(root), subfolder="vae", torch_dtype=torch.float32, use_safetensors=True,
                                           local_files_only=True).to(device)
    enable_tiling(vae, notify)
    size = 1, vae.config.z_dim, 1, 1, 1
    mean, spread = (torch.tensor(values, device=device, dtype=torch.float32).view(size)
                    for values in (vae.config.latents_mean, vae.config.latents_std))
    return vae, mean, spread


def _show(root, picture, notify):
    """潜在の映像を、コマに戻す。"""
    from diffusers.video_processor import VideoProcessor
    vae, mean, spread = _codec(root, picture.device, notify)
    video = vae.decode(picture * spread + mean, return_dict=False)[0]
    return VideoProcessor(vae_scale_factor=8).postprocess_video(video.cpu(), output_type="pil")[0]


def _start(root, image, size, count, device):
    """絵から作る重みに、ノイズと一緒に渡す値。4 つの印（1 は、決まっているコマ）と、最初のコマだけが絵で、残りが灰色の映像。

    潜在の 1 コマは、映像の 4 コマなので、印も 4 つある。最初の潜在のコマは、映像の 1 コマ目だけでできていて、4 つとも 1 になる。"""
    import torch
    from diffusers.video_processor import VideoProcessor
    width, height = size
    first = VideoProcessor(vae_scale_factor=8).preprocess(image, height=height, width=width).to(device, torch.float32)
    movie = torch.zeros(1, 3, count, height, width, device=device)
    movie[:, :, 0] = first
    vae, mean, spread = _codec(root, device, lambda: None)
    held = (vae.encode(movie).latent_dist.mode() - mean) / spread
    marks = torch.zeros(1, 4, *held.shape[2:], device=device)
    marks[:, :, 0] = 1
    return torch.cat((marks, held), 1)


def gpu():
    """計算に使う GPU。使えなければ、指示の翻訳のような時間のかかることを始める前に、理由を伝えて止める。"""
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError(NO_GPU)
    return "cuda"


def smaller_sizes(size):
    """描く寸法の候補を、頼まれた大きさから順に並べる。どれも、モデルが受け取れる 16 の倍数。"""
    return list(dict.fromkeys(tuple(max(16, round(side * scale / 16) * 16) for side in size) for scale in SMALLER))


def shrinking(size, draw, stage, unload=lambda: None):
    """draw(寸法) のコマを返す。GPU のメモリーに入らなければ、小さい寸法で描き直す。どの寸法でも入らなければ None。

    unload は、やり直す前に、GPU に残った部品を降ろす。
    寸法の違うコマは、呼ぶ側が頼まれた寸法に合わせる（generate_ai.fit_frame）。"""
    sizes = smaller_sizes(size)
    for at, drawn in enumerate(sizes):
        try:
            made = draw(drawn)
            if at:
                stage(DREW_SMALL, f"GPU のメモリーが足りなかったため、{drawn[0]}×{drawn[1]} で描いて引き伸ばしました。細部は粗くなります。")
            return made
        except Exception as exc:
            if type(exc).__name__ != "OutOfMemoryError" and "out of memory" not in str(exc).lower():
                raise
        # 例外を持ったままだと、途中の値が GPU に残るので、except を出てから空ける
        if at + 1 < len(sizes):
            unload()
        with suppress(RuntimeError):
            _release()
        if at + 1 < len(sizes):
            stage("動画生成", "GPU のメモリーが足りないため、{}×{} に縮めて描き直しています。".format(*sizes[at + 1]))
    return None


def frames(root, prompt, size, count, seed, stage, image=None):
    """prompt（英語）の映像を、PIL のコマの列で返す。size は 16 の倍数の（幅, 高さ）。

    image は、最初のコマにする絵（size と同じ縦横比）。絵から作る重みのときに要り、文章だけの重みでは使わない。"""
    import torch
    device = torch.device(gpu())
    if not root or not (Path(root) / SHAPE).is_file():
        raise ValueError(NOT_FETCHED)
    held = own(root)
    if any(name not in held and not (Path(root) / path).is_file() for name, path in (("high", HIGH), ("low", LOW))):
        raise ValueError(NOT_FETCHED)  # 手元のファイルが動かされていた。長い計算の途中で止まる前に伝える
    if _from_picture(root) != (image is not None):  # 混ぜて渡すと、長い準備のあとで、形の違いの英語の失敗になる
        raise ValueError(NO_PICTURE if image is None else NOT_FETCHED)
    made = shrinking(size, lambda drawn: _draw(root, prompt, drawn, count, seed, stage, device, image), stage)
    if made is None:
        raise ValueError(FULL)
    return made


def _from_picture(root):
    """root の重みが、絵から作る物か。ノイズの混ざった映像のほかに、印と、最初のコマの映像を受け取る。"""
    shape = json.loads((Path(root) / SHAPE).read_text(encoding="utf-8"))
    return shape["in_channels"] > shape["out_channels"]


def _draw(root, prompt, size, count, seed, stage, device, image=None):
    import torch
    width, height = size
    length = -(-(count - 1) // 4) + 1  # 潜在の 1 コマが、映像の 4 コマになる（最初だけ 1 コマ）
    with torch.inference_mode():
        stage("Wan 2.2 A14B", "指示を読んでいます。")
        words = read_prompt(root, prompt, device)
        _release()
        config = json.loads((Path(root) / SHAPE).read_text(encoding="utf-8"))
        picture = torch.randn(1, config["out_channels"], length, height // 8, width // 8,
                              generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32).to(device)
        start = None
        if image is not None:
            stage("Wan 2.2 A14B", "資料絵を読み込んでいます。")
            start = _start(root, image, size, (length - 1) * 4 + 1, device).to(getattr(torch, WORK))
            _release()
        boundary = BOUNDARY if image is None else BOUNDARY_FROM_PICTURE
        levels, painter, used, held = times(), None, None, own(root)
        stage("動画生成", "映像の計算を始めています。1 回目が終わると、残り時間の目安が出ます。")
        try:
            for step, (now, after) in enumerate(zip(levels, levels[1:])):
                wanted = (held.get("high", HIGH), HIGH_FAST) if now >= boundary else (held.get("low", LOW), LOW_FAST)
                if wanted != used:
                    if painter is not None:
                        painter.close()
                        painter = None
                        _release()
                    painter, used = Painter(root, *wanted, device, getattr(torch, WORK)), wanted
                picture = picture + (after - now) * painter(
                    picture if start is None else torch.cat((picture.to(start), start), 1), words, now * 1000)
                stage("動画生成", f"{step + 1} / {STEPS} ステップ")
        finally:
            if painter is not None:
                painter.close()
        painter = words = start = None
        _release()
        stage("動画生成", "映像をコマに戻しています。")
        return _show(root, picture, lambda: None)[:count]
