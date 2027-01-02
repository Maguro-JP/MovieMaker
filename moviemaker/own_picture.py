"""手持ちの画像モデル（ComfyUI や Stable Diffusion web UI で使う 1 ファイルの .safetensors）で、AI 作画の絵を描く。

前の半分は画面の側（見分け、覚える、寸法）、後ろの半分は AI 用の Python の側（draw）が使う。
AI 用の Python では、moviemaker の中の単体のスクリプトとして読まれるので、ほかのモジュールは使う所で読む。
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import gc
import gzip
from itertools import count
import json
import math
import os
from pathlib import Path
import re

OWN = 7  # 依頼の「作画」の値。前の版でも読める範囲（1〜8）で、ほかの作り方（1、4、6、前の版の 8）と重ならない物
NAME = "手持ちのモデル"
RECORD = "own-picture.json"
FILTER = "画像モデル (*.safetensors)"
SDXL, SD15 = "sdxl", "sd15"
KINDS = {SDXL: "SDXL 系", SD15: "SD 1.5 系"}

_held = ContextVar("held", default="")

_UNET = "model.diffusion_model."
_HEADER_LIMIT = 100_000_000  # バイト。safetensors の決まりの上限。これより大きい値は、別の形式か壊れたファイル
_READABLE = {"F16", "BF16", "F32", "F64"}  # GGUF 風の 8 ビットの重みは、そのままでは計算できない

BROKEN = "ファイルが壊れているか、途中までしかありません。コピーか取得をやり直してください。"
NOT_SAFE = "使えるのは「.safetensors」のファイルだけです。「.ckpt」は、開くだけで別のプログラムが動くことがあるため、読みません。"
LORA = "LoRA は画像モデルに足して使う部品なので、これだけでは絵を描けません。"
PARTS = "文を読む部品（CLIP）か、絵に戻す部品（VAE）が入っていないファイルです。全部が 1 つに入った物を選んでください。"
SPECIAL = "塗り直し専用（inpainting）や仕上げ専用（refiner）のモデルなので、文章だけからは絵を描けません。"
SMALL = "重みを 8 ビットなどに縮めたファイルは読めません。16 ビット（fp16）の物を選んでください。"
OTHER = "使えるのは、SDXL 系か SD 1.5 系の画像モデルだけです。"


def _header(path):
    """safetensors の見出し（重みの名前、形、型）。中身は読まない。壊れているか別の形式なら ValueError。"""
    size = os.path.getsize(path)
    with open(path, "rb") as source:
        length = int.from_bytes(source.read(8), "little")
        if not 2 <= length <= min(_HEADER_LIMIT, size - 8):
            raise ValueError("見出しの長さが合いません。")
        rows = json.loads(source.read(length))
    rows.pop("__metadata__", None)
    if not rows or max(row["data_offsets"][1] for row in rows.values()) > size - 8 - length:
        raise ValueError("途中で終わっています。")
    return rows


def _look(path):
    """（種類, 使えない理由）。どちらかは空。"""
    if Path(path).suffix.lower() != ".safetensors":
        return "", NOT_SAFE
    rows = _header(path)

    def shape(name):
        return list((rows.get(name) or {}).get("shape") or ())

    def has(start):
        return any(name.startswith(start) for name in rows)
    first = shape(_UNET + "input_blocks.0.0.weight")
    if not first:
        return "", LORA if any("lora" in name.lower() for name in rows) else OTHER
    if len(first) != 4 or first[0] not in (320, 384):
        return "", OTHER
    if first[0] == 384 or first[1] != 4:
        return "", SPECIAL
    # 文を読む部品の出力の幅。SD 2 系は 1024 で、SD 1.5 と形がほとんど同じなので、幅で分ける
    if shape(_UNET + "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight")[1:] == [768]:
        kind, readers = SD15, ("cond_stage_model.transformer.text_model.",)
    elif (shape(_UNET + "input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight")[1:] == [2048]
          and shape(_UNET + "input_blocks.8.1.transformer_blocks.9.attn2.to_k.weight")):  # 層を減らした小型の物は、形が合わない
        kind, readers = SDXL, ("conditioner.embedders.0.transformer.text_model.", "conditioner.embedders.1.model.")
    else:
        return "", OTHER
    if not all(map(has, (*readers, "first_stage_model.decoder."))):
        return "", PARTS
    if any(row.get("dtype") not in _READABLE for name, row in rows.items() if name.startswith(_UNET) and len(row["shape"]) > 1):
        return "", SMALL
    return kind, ""


def examine(path):
    """（種類, 使えない理由の文）。使えるなら理由は空。例外は出さない。"""
    try:
        return _look(path)
    except OSError:
        return "", "ファイルを読めません。場所と、読み取りの許可を確かめてください。"
    except Exception:  # 壊れた見出しは、どんな形にもなり得る
        return "", BROKEN


def recognize(path):
    """画像モデルの種類。"sdxl"、"sd15"、使えなければ ""。見出しだけを読むので、数 GB のファイルでもすぐに終わる。"""
    return examine(path)[0]


def remember(path):
    """選んだファイルを覚える。モデルは写さず、置いてある場所のまま使う。"""
    from . import pc_memory
    pc_memory.write(RECORD, {"path": str(path)})


def chosen():
    """選んであるファイルの場所。選んでいなければ空。ファイルが今あるかは見ない（外したドライブの分も、選んだままにする）。"""
    if held := _held.get():
        return held
    from . import pc_memory
    path = (pc_memory.read(RECORD) or {}).get("path")
    return path if isinstance(path, str) else ""


@contextmanager
def kept():
    """この間は、選び直されても、始めたときのモデルを chosen で返す。"""
    token = _held.set(chosen())
    try:
        yield
    finally:
        _held.reset(token)


def label(path=None):
    """欄、作成中の行、作成履歴に出す名前。"""
    path = chosen() if path is None else path
    return f"手持ち・{Path(path).stem}" if path else NAME


def drawn_size(kind, size, scale=1.):
    """描く寸法。出力の縦横比に近い 64 の倍数で、そのモデルが学習した広さにする。離れた広さで描くと、人が 2 人に増えたり、形が崩れたりする。"""
    area = 1024 * 1024 if kind == SDXL else 400_000
    ratio = min(max(size[0] / size[1], .5), 2.)
    return tuple(max(320, round(math.sqrt(area * part) * scale / 64) * 64) for part in (ratio, 1 / ratio))


# ---- ここから下は、AI 用の Python の側 ----

NEGATIVE = "worst quality, low quality, blurry, bad anatomy, bad hands, extra limbs, text, watermark"
STEPS, GUIDANCE = 25, {SDXL: 6., SD15: 7.}
# 少ない歩数で描くように作り直したモデル。ふつうの歩数と強さで描くと、色が焼けたように濃くなる。見出しには印が無いので、名前で見分ける
_FEW = re.compile(r"lightning|turbo|lcm|dmd|hyper[-_ ]?sd|(?<![a-z])hyper(?![a-z])", re.I)
FEW_STEPS, FEW_GUIDANCE = 8, 1.5
SCALES = (1., .8, .65)  # メモリーが足りないときに、順に下げる寸法
LOOKING = 1.  # 見本のある絵で、見本を見せる割合（歩数のうち、始めからこの割合）
# 見本のある絵を、見本と違うシードで描くとき（場面の作り直し）に、ノイズのうち、そのシードの物に替える割合。
# 実物の絵で比べた。1 にすると、構図ごと替わって、人と場所も別の物になる。小さいと、前とほとんど同じ絵になる
ANOTHER = .5
SLOW = {SDXL: "GPU を使わずに描くため、1 枚に数十分から 1 時間以上かかることがあります。",
        SD15: "GPU を使わずに描くため、1 枚に 10 分以上かかることがあります。"}

# 1 ファイルのモデルには部品の形が書かれていない。diffusers は、形の設定を配布元から取ろうとするので、
# 通信が要らないように、同じ値をここに持つ（値は、SDXL base 1.0 と SD 1.5 の公開されている設定と同じ）
_BETAS = dict(beta_start=.00085, beta_end=.012, beta_schedule="scaled_linear", num_train_timesteps=1000, steps_offset=1,
              prediction_type="epsilon", timestep_spacing="leading")
_READER = dict(model_type="clip_text_model", vocab_size=49408, max_position_embeddings=77, layer_norm_eps=1e-5,
               bos_token_id=0, eos_token_id=2, pad_token_id=1)
_SMALL_READER = dict(_READER, hidden_act="quick_gelu", hidden_size=768, intermediate_size=3072, num_attention_heads=12,
                     num_hidden_layers=12, projection_dim=768)
_BIG_READER = dict(_READER, hidden_act="gelu", hidden_size=1280, intermediate_size=5120, num_attention_heads=20,
                   num_hidden_layers=32, projection_dim=1280)
_PAINTER = dict(_class_name="UNet2DConditionModel", in_channels=4, out_channels=4, layers_per_block=2, act_fn="silu", norm_num_groups=32)


def _vae(**fields):
    return dict(_class_name="AutoencoderKL", block_out_channels=[128, 256, 512, 512], down_block_types=["DownEncoderBlock2D"] * 4,
                up_block_types=["UpDecoderBlock2D"] * 4, layers_per_block=2, latent_channels=4, in_channels=3, out_channels=3,
                act_fn="silu", norm_num_groups=32, **fields)


CONFIGS = {
    SDXL: {
        "model_index.json": dict(
            _class_name="StableDiffusionXLPipeline", force_zeros_for_empty_prompt=True, scheduler=["diffusers", "EulerDiscreteScheduler"],
            text_encoder=["transformers", "CLIPTextModel"], text_encoder_2=["transformers", "CLIPTextModelWithProjection"],
            tokenizer=["transformers", "CLIPTokenizer"], tokenizer_2=["transformers", "CLIPTokenizer"],
            unet=["diffusers", "UNet2DConditionModel"], vae=["diffusers", "AutoencoderKL"]),
        "scheduler/scheduler_config.json": dict(_BETAS, _class_name="EulerDiscreteScheduler"),
        "text_encoder/config.json": _SMALL_READER,
        "text_encoder_2/config.json": _BIG_READER,
        "unet/config.json": dict(
            _PAINTER, sample_size=128, block_out_channels=[320, 640, 1280], cross_attention_dim=2048, attention_head_dim=[5, 10, 20],
            down_block_types=["DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"],
            up_block_types=["CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"], transformer_layers_per_block=[1, 2, 10],
            use_linear_projection=True, addition_embed_type="text_time", addition_time_embed_dim=256,
            projection_class_embeddings_input_dim=2816),
        # force_upcast: SDXL の VAE は 16 ビットで計算すると値があふれて黒い絵になる。絵に戻す所だけを 32 ビットにさせる
        "vae/config.json": _vae(sample_size=1024, scaling_factor=.13025, force_upcast=True)},
    SD15: {
        "model_index.json": dict(
            _class_name="StableDiffusionPipeline", requires_safety_checker=False, scheduler=["diffusers", "PNDMScheduler"], text_encoder=["transformers", "CLIPTextModel"],
            tokenizer=["transformers", "CLIPTokenizer"], unet=["diffusers", "UNet2DConditionModel"], vae=["diffusers", "AutoencoderKL"],
            safety_checker=[None, None], feature_extractor=[None, None]),
        "scheduler/scheduler_config.json": dict(_BETAS, _class_name="PNDMScheduler", skip_prk_steps=True, set_alpha_to_one=False),
        "text_encoder/config.json": _SMALL_READER,
        "unet/config.json": dict(
            _PAINTER, sample_size=64, block_out_channels=[320, 640, 1280, 1280], cross_attention_dim=768, attention_head_dim=8,
            down_block_types=["CrossAttnDownBlock2D"] * 3 + ["DownBlock2D"], up_block_types=["UpBlock2D"] + ["CrossAttnUpBlock2D"] * 3),
        "vae/config.json": _vae(sample_size=512, scaling_factor=.18215, force_upcast=False)}}


def word_table(merges):
    """語の区切り方の表から、語の番号の表を作る。番号は「文字、語の終わりの文字、つなげた語、始まりと終わりの印」の順と決まっている。"""
    shown = [*range(33, 127), *range(161, 173), *range(174, 256)]
    letters = [chr(code) for code in shown] + [chr(256 + number) for number in range(256 - len(shown))]
    joined = ["".join(line.split()) for line in merges.splitlines()[1:] if line.strip()]
    words = [*letters, *(letter + "</w>" for letter in letters), *joined, "<|startoftext|>", "<|endoftext|>"]
    return {word: number for number, word in enumerate(words)}


def write_configs(kind, folder):
    """diffusers が読む設定を folder に書く。"""
    for name, fields in CONFIGS[kind].items():
        path = Path(folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fields), encoding="utf-8")
    merges = gzip.decompress(Path(__file__).with_name("clip-merges.txt.gz").read_bytes()).decode("utf-8")
    # 2 つ目の文を読む部品は、余りの場所を「!」（0 番）で埋めて学習してある
    for part, filler in (("tokenizer", "<|endoftext|>"), *((("tokenizer_2", "!"),) if kind == SDXL else ())):
        place = Path(folder) / part
        place.mkdir(parents=True, exist_ok=True)
        (place / "merges.txt").write_text(merges, encoding="utf-8", newline="\n")
        (place / "vocab.json").write_text(json.dumps(word_table(merges)), encoding="utf-8")
        (place / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "CLIPTokenizer", "model_max_length": 77, "bos_token": "<|startoftext|>", "eos_token": "<|endoftext|>",
            "unk_token": "<|endoftext|>", "pad_token": filler}), encoding="utf-8")


def recipe(path):
    """描き方（歩数、指示の強さの上書き、ノイズの減らし方の名前）。"""
    rows = _header(path)
    if "v_pred" in rows:  # 予測する値が違うモデルの印。ふつうの描き方では、砂嵐になる
        return STEPS, None, "v0" if "ztsnr" in rows else "v"
    if _FEW.search(Path(path).stem):
        return FEW_STEPS, FEW_GUIDANCE, "few"
    return STEPS, None, "karras"


def _sampler(way, config):
    from diffusers import DPMSolverMultistepScheduler, EulerDiscreteScheduler
    if way in ("v", "v0"):  # 「ztsnr」の印がある物は、始まりを完全なノイズにして学習してある
        return EulerDiscreteScheduler.from_config(config, prediction_type="v_prediction", rescale_betas_zero_snr=way == "v0")
    if way == "few":
        return EulerDiscreteScheduler.from_config(config, timestep_spacing="trailing")
    return DPMSolverMultistepScheduler.from_config(config, use_karras_sigmas=True)  # DPM++ 2M Karras


def _out_of_memory(exc):
    text = str(exc).lower()
    return isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError" or "out of memory" in text or "not enough memory" in text


def _pipeline(path, kind, folder, way):
    """path の重みで描く一式。通信はしない。"""
    import torch
    import diffusers
    write_configs(kind, folder)
    maker = diffusers.StableDiffusionXLPipeline if kind == SDXL else diffusers.StableDiffusionPipeline
    # 重みは 16 ビットのまま持つ。32 ビットにすると、SDXL は 13 GB を超え、多くの PC でメモリーに載らない
    pipe = maker.from_single_file(str(path), config=str(folder), local_files_only=True, torch_dtype=torch.float16)
    pipe.scheduler = _sampler(way, pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _place(pipe, kind):
    """一式を GPU か主記憶に置く。GPU を使うなら True。"""
    import torch
    if torch.cuda.is_available():
        free = torch.cuda.mem_get_info()[0]
        whole = 12e9 if kind == SDXL else 6e9
        if free >= whole:
            pipe.to("cuda")
        else:  # 計算する部品だけを順に GPU へ載せ、絵に戻す所は分けて計算する
            pipe.enable_model_cpu_offload()
            pipe.vae.enable_tiling()
        return True
    try:
        from light_model import lighten
    except ImportError:
        from moviemaker.light_model import lighten
    for part in ("text_encoder", "text_encoder_2", "unet"):
        if getattr(pipe, part, None) is not None:
            lighten(getattr(pipe, part))
    pipe.vae.to(torch.float32)
    return False


@contextmanager
def same_look(unet):
    """見本の絵の、人と場所と画風を、次に描く絵に写す。showing(True) のあとに見本を、showing(False) のあとに絵を計算する。

    絵の各点が、絵の中の似た所を見る段（自己注意）で、見本の同じ段の点も一緒に見せる。見た目を決める後ろ半分の層だけに見せるので、
    出来事と構図は、指示のとおりに描かれる。"""
    import torch
    kept, sample = {}, [None]

    def share(module, args, kwargs):
        if sample[0]:
            kept[module] = args[0]
        elif module in kept:
            return args, {**kwargs, "encoder_hidden_states": torch.cat([args[0], kept.pop(module)], 1)}

    def showing(turn):
        sample[0] = turn
    hooks = [module.register_forward_pre_hook(share, with_kwargs=True)
             for name, module in unet.named_modules() if name.startswith("up_blocks.") and name.endswith(".attn1")]
    try:
        yield showing
    finally:
        for hook in hooks:
            hook.remove()


def noises(noise, first, seed):
    """見本と絵の、始めのノイズ。noise はシードからノイズを作る関数、first は見本のシード、seed は絵のシード。"""
    sample = noise(first)
    return sample, sample if first == seed else math.sqrt(1 - ANOTHER ** 2) * sample + ANOTHER * noise(seed)


@contextmanager
def beside_the_sample(unet, rounds):
    """（見本, 絵）の 2 枚を並べて頼んだ計算を、見本、絵の順に 1 枚ずつ進めて、絵に見本の見た目を写す。

    並べたまま計算すると、倍のメモリーが要り、多くの GPU で、続きの場面だけが小さい絵になる。
    rounds は、見本を見せる歩数。そのあとは、絵だけを計算する。"""
    import torch
    forward, passed = unet.forward, count()
    with same_look(unet) as showing:
        def each(points, moment, *args, **kwargs):
            def part(value, at):
                if isinstance(value, dict):
                    return {name: part(held, at) for name, held in value.items()}
                return value[at::2] if isinstance(value, torch.Tensor) and value.dim() and len(value) == len(points) else value

            def one(at):
                return forward(points[at::2], moment, *(part(value, at) for value in args), **part(kwargs, at))[0]
            looking = next(passed) < rounds
            showing(looking)
            sample = one(0) if looking else torch.zeros_like(points[::2])
            showing(False)
            return (torch.stack([sample, one(1)], 1).flatten(0, 1),)
        unet.forward = each
        try:
            yield
        finally:
            unet.forward = forward


def draw(path, words, size, seed, folder, stage, fetching="fetching", enlarger=lambda small: None, look=None):
    """手持ちのモデル path で 1 枚を描いて返す。words は英語。folder は設定を書く作業用の場所。

    stage は進み具合を伝える関数、fetching は、長い読み込みの間を「止まった」と数えさせないための知らせの名前。
    look（見本の絵の、英語の文とシード）があれば、見本も一緒に計算して、人と場所と画風をそろえる。"""
    import torch
    kind, reason = examine(path)
    if not kind:
        raise ValueError(f"「{Path(path).name}」を使えません。{reason}")
    steps, guidance, way = recipe(path)
    shapes = list(dict.fromkeys(drawn_size(kind, size, scale) for scale in SCALES))
    # 拡大のモデルを取れないときの動かし直しは、描く前なら待ち時間を失わない
    enlarge = enlarger(shapes[0]) if any(side < want for side, want in zip(shapes[0], size)) else None
    stage(NAME, f"{Path(path).stem}（{KINDS[kind]}）を読み込んでいます。")
    stage(fetching, True)
    pipe = _pipeline(path, kind, folder, way)
    stage(fetching, False)
    gpu = _place(pipe, kind)
    if not gpu:
        stage(NAME, SLOW[kind])

    def tell(_pipe, step, _time, kept):
        stage(NAME, f"{step + 1} / {steps} ステップ")
        return kept

    def noise(number):  # シードだけを渡したときに diffusers が作る物と同じ。見本が、最初の場面の絵と同じになる
        return torch.randn((1, 4, height // 8, width // 8), generator=torch.Generator("cpu").manual_seed(number), dtype=pipe.unet.dtype)
    for number, (width, height) in enumerate(shapes):
        if look:
            told = dict(prompt=[look[0], words], negative_prompt=[NEGATIVE] * 2, latents=torch.cat(noises(noise, look[1], seed)))
            drawing = beside_the_sample(pipe.unet, math.ceil(steps * LOOKING))
        else:
            told, drawing = dict(prompt=words, negative_prompt=NEGATIVE), nullcontext()
        try:
            with torch.inference_mode(), drawing:
                image = pipe(width=width, height=height, num_inference_steps=steps,
                             guidance_scale=guidance or GUIDANCE[kind], generator=torch.Generator("cpu").manual_seed(seed),
                             callback_on_step_end=tell, **told).images[-1]
            break
        except Exception as exc:
            if not _out_of_memory(exc) or number + 1 == len(shapes):
                raise
        # 例外が計算の途中の値をつかんでいるので、except を抜けてからメモリーを空ける
        if gpu:
            pipe.maybe_free_model_hooks()
            gc.collect()
            torch.cuda.empty_cache()
        else:
            gc.collect()
        stage(NAME, "メモリーが足りないため、{}×{} に下げて描き直しています。".format(*shapes[number + 1]))
    image = image.convert("RGB")
    grow = max(want / side for side, want in zip(image.size, size))
    if grow > 1 and enlarge:
        try:
            image = enlarge(image, tuple(round(side * grow) for side in image.size))
        except Exception as exc:  # 拡大の仕上がりだけの違いなので、描けた絵で続ける
            stage("logged", f"超解像を使えませんでした: {type(exc).__name__}: {exc}")
    return image
