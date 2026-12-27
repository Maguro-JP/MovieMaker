"""Wan 2.2 T2V A14B: 文章から動画を作る。ノイズの多い前半と少ない後半で、別の重み（約 143 億個ずつ）を使い、4 回の計算で仕上げる。

圧縮した重み（GGUF）と、4 回で仕上げるための差分の重み（LoRA）を、足りない部品を入れずに読む。gguf や peft を足すと、
取得済みの AI 用の Python を、全員が入れ直すことになるため。moviemaker のほかのモジュールは、fine_picture（GGUF の読み方）と
wan_idle（区画に分けた decode）だけを読む。ファイルの一覧と取得は wan_a14b_model_store.py が持つ。

GPU のメモリーの使い方:
- 重みは、1 つずつファイルから読み、圧縮されたまま GPU に送り、使う直前に戻し、すぐに捨てる。空きの量で道を分けないので、
  どの PC でも同じ動きになる。読み直しは、メモリーが空いていれば、Windows が持つ控えから届く。
- 文を読む部品、前半の重み、後半の重み、映像に戻す部品は、同時に載せない。
- いちばん場所を取る途中の値（全結合層の中）は、点をいくつかに区切って計算する。

LoRA は、戻した重みに、その場で足す。圧縮し直さないので、足した分が粗くならない。式と倍率（alpha / 階数）、時刻、2 つの重みを
替える所は、配布元の推論の作りに合わせた。
"""
from contextlib import suppress
import gc
import json
import math
from pathlib import Path
import struct

try:
    from fine_picture import _BLOCKS, Damaged, Weights, decode
except ImportError:
    from moviemaker.fine_picture import _BLOCKS, Damaged, Weights, decode

HIGH, LOW = "transformer/high-noise-Q4_K_M.gguf", "transformer/low-noise-Q4_K_M.gguf"
HIGH_FAST, LOW_FAST = "transformer/high-noise-4steps-lora.safetensors", "transformer/low-noise-4steps-lora.safetensors"
SHAPE = "transformer/config.json"

STEPS, SHIFT, BOUNDARY = 4, 5.0, 0.875  # 配布元の値。時刻が BOUNDARY 以上の間は、ノイズの多い側の重みを使う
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
NOT_FETCHED = "Wan 2.2 A14B のモデルがまだありません。ヘルプメニューの「モデル一覧…」で取得してください。"


# --- 重みを読む --------------------------------------------------------------------

class Plain(Weights):
    """safetensors のファイル。GGUF と同じ形で、名前で頼まれた分だけを読む。"""
    KINDS = {"F32": 0, "F16": 1, "BF16": 30}

    def _index(self):
        self.end = self.path.stat().st_size
        size = self._take("Q")[0]
        heads = json.loads(self.stream.read(self._within(size)))
        self.numbers = {}
        for name, item in heads.items():
            if name == "__metadata__":
                continue
            (start, stop), shape = item["data_offsets"], tuple(item["shape"])
            start, stop = start + 8 + size, stop + 8 + size
            if not 8 + size <= start <= stop <= self.end:
                raise Damaged(f"モデルのファイルが途中で切れています: {self.path.name}")
            if name.endswith(".alpha"):
                self.stream.seek(start)
                self.numbers[name] = float(struct.unpack({"I64": "<q", "F32": "<f"}[item["dtype"]], self.stream.read(stop - start))[0])
                continue
            kind = self.KINDS[item["dtype"]]
            if not shape or 0 in shape or math.prod(shape) * _BLOCKS[kind][1] != stop - start:
                raise Damaged(f"モデルのファイルが壊れています: {self.path.name}")
            self.places[name] = (shape, kind, start, stop - start)


def restore(packed, device, dtype, extra=None):
    """圧縮された重みを、device の上で dtype に戻す。extra は、足す差分の（up, down, 倍率）。"""
    import torch
    raw, kind, shape = packed
    raw = raw.to(device)
    out = torch.empty(shape, dtype=dtype, device=device)
    rows, width = shape[0], len(raw) // shape[0]
    step = max(1, PIECE * rows // math.prod(shape))
    for row in range(0, rows, step):
        piece = decode(kind, raw[row * width:(row + step) * width].view(-1, _BLOCKS[kind][1])).reshape(-1, *shape[1:])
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
        return restore(file.packed(name), device, dtype, extra)


# --- 部品に、重みを使う直前に渡す -----------------------------------------------------

def _streamed():
    """torch を読み込んだあとに作る、重みを持たない全結合層。"""
    import torch
    from torch.nn import functional

    class Packed(torch.nn.Module):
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

    return Packed, Wide


def _fill(model, source, device, dtype, exact=()):
    """model の全結合層を、使う直前に読む物に替え、残りの小さな重みを device に置く。exact は、32 ビットで持つ物の名前。"""
    import torch
    Packed, _ = _streamed()
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and not any(part in exact for part in name.split(".")):
            model.get_submodule(name.rpartition(".")[0]).add_module(name.rpartition(".")[2], Packed(source, name, module))
    for name, old in list(model.named_parameters()):
        if source.shape(name) != tuple(old.shape):
            raise Damaged(f"モデルの重みの形が合いません: {name}")
        kind = torch.float32 if any(part in exact for part in name.split(".")) else dtype
        parent, _, leaf = name.rpartition(".")
        model.get_submodule(parent)._parameters[leaf] = torch.nn.Parameter(source.take(name, device, kind), requires_grad=False)


# --- 文を読む ----------------------------------------------------------------------

def reader_files(root):
    """文を読む部品の重み。3 つに分けた物と、前からある 5 つに分けた物は、同じモデルなので、そろっている方を使う。"""
    for count in (3, 5):
        found = [Path(root) / f"text_encoder/model-{at:05d}-of-{count:05d}.safetensors" for at in range(1, count + 1)]
        if all(path.is_file() for path in found):
            return found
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
            files.append(Plain(path))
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
    """片方の重みで、ノイズの混ざった映像から、進む向きを計算する。"""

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
        self.files = [Weights(root / weights)]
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


def _show(root, picture, notify):
    """潜在の映像を、コマに戻す。"""
    import torch
    from diffusers import AutoencoderKLWan
    from diffusers.video_processor import VideoProcessor
    try:
        from wan_idle import enable_tiling
    except ImportError:
        from moviemaker.wan_idle import enable_tiling
    vae = AutoencoderKLWan.from_pretrained(str(root), subfolder="vae", torch_dtype=torch.float32, use_safetensors=True,
                                           local_files_only=True).to(picture.device)
    enable_tiling(vae, notify)
    size = 1, vae.config.z_dim, 1, 1, 1
    mean, spread = (torch.tensor(values, device=picture.device, dtype=torch.float32).view(size)
                    for values in (vae.config.latents_mean, vae.config.latents_std))
    video = vae.decode(picture * spread + mean, return_dict=False)[0]
    return VideoProcessor(vae_scale_factor=8).postprocess_video(video.cpu(), output_type="pil")[0]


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


def frames(root, prompt, size, count, seed, stage):
    """prompt（英語）の映像を、PIL のコマの列で返す。size は 16 の倍数の（幅, 高さ）。"""
    import torch
    device = torch.device(gpu())
    if not root or not (Path(root) / SHAPE).is_file():
        raise ValueError(NOT_FETCHED)
    made = shrinking(size, lambda drawn: _draw(root, prompt, drawn, count, seed, stage, device), stage)
    if made is None:
        raise ValueError(FULL)
    return made


def _draw(root, prompt, size, count, seed, stage, device):
    import torch
    width, height = size
    length = -(-(count - 1) // 4) + 1  # 潜在の 1 コマが、映像の 4 コマになる（最初だけ 1 コマ）
    with torch.inference_mode():
        stage("Wan 2.2 A14B", "指示を読んでいます。")
        words = read_prompt(root, prompt, device)
        _release()
        config = json.loads((Path(root) / SHAPE).read_text(encoding="utf-8"))
        picture = torch.randn(1, config["in_channels"], length, height // 8, width // 8,
                              generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32).to(device)
        levels, painter, used = times(), None, None
        stage("動画生成", "映像の計算を始めています。1 回目が終わると、残り時間の目安が出ます。")
        try:
            for step, (now, after) in enumerate(zip(levels, levels[1:])):
                wanted = (HIGH, HIGH_FAST) if now >= BOUNDARY else (LOW, LOW_FAST)
                if wanted != used:
                    if painter is not None:
                        painter.close()
                        painter = None
                        _release()
                    painter, used = Painter(root, *wanted, device, getattr(torch, WORK)), wanted
                picture = picture + (after - now) * painter(picture, words, now * 1000)
                stage("動画生成", f"{step + 1} / {STEPS} ステップ")
        finally:
            if painter is not None:
                painter.close()
        painter = words = None
        _release()
        stage("動画生成", "映像をコマに戻しています。")
        return _show(root, picture, lambda: None)[:count]
