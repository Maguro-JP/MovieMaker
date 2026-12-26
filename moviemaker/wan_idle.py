"""Local, single-shot Wan 2.2 TI2V inference using the reference as frame zero."""
import re

import os
from pathlib import Path

MODEL = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
REVISION = "b8fff7315c768468a5333511427288870b2e9635"
IDLE = ("Locked camera, one continuous full-body anime shot. The character breathes "
        "gently, glances slightly left and blinks once, then looks back. The ends of "
        "the hair and sleeves follow a light breeze. Both feet remain planted. "
        "Return to the initial pose at the end. Preserve the original proportions, "
        "face, hand pose, costume and background throughout.")
FOX = IDLE + " The pair of fox ears twitch slightly and the single fluffy tail slowly swishes."
NEGATIVE = ("static frame, zoom, camera shake, cuts, flicker, morphing, duplicate character, "
            "extra fingers, distorted hands, extra limbs, extra tails, sliding feet, text")
_NEARER = re.compile(r"\b(?:zoom\w*|dolly\w*|camera\b[^.,;]{0,20}\b(?:mov|push|pull|glid|slid|com|go|draw|back)\w*\b[^.,;]{0,20}\b(?:closer|forward|towards?|back(?:ward)?s?|away|in|out)\b)", re.I)
_SHAKEN = re.compile(r"\b(?:hand-?held|shak(?:e|es|ing|y)\b[^.,;]{0,20}\bcamera|camera\b[^.,;]{0,20}\bshak(?:e|es|ing|y))", re.I)
_REFUSED = re.compile(r"\b(?:no|not|without|never|don't|doesn't|avoid)\b[^.,;]*", re.I)


def negative_for(prompt):
    """避ける物の語。指示で頼まれたカメラの動きは、避ける物から外す。残すと、頼んだ動きを打ち消し合う。"""
    asked = _REFUSED.sub("", prompt)
    dropped = {word for word, found in (("zoom", _NEARER), ("camera shake", _SHAKEN)) if found.search(asked)}
    return ", ".join(word for word in NEGATIVE.split(", ") if word not in dropped)


def condition(image, size):
    from PIL import ImageOps, Image
    ratio = image.width*size[1]/(image.height*size[0])
    if max(ratio,1/ratio) <= 1.03:
        # 16:9 と 1280x704 のようなわずかな比の差は、細い帯を足さずに端を切って合わせる。
        return ImageOps.fit(image,size,method=Image.Resampling.LANCZOS)
    return ImageOps.pad(image,size,method=Image.Resampling.LANCZOS,color=image.getpixel((0,0)))


def sample(pipe, image, prompt, count, seed, stage):
    import torch
    def report(_,index,timestep,args):
        stage("Wan 2.2",f"{index+1} / 50")
        return args
    frames = pipe(image=image,prompt=prompt,negative_prompt=negative_for(prompt),
                  width=image.width,height=image.height,num_frames=count,
                  num_inference_steps=50,guidance_scale=5.0,
                  generator=torch.Generator("cpu").manual_seed(seed),
                  callback_on_step_end=report,output_type="pil").frames[0]
    if len(frames)!=count:
        raise ValueError("生成フレーム数が指定と一致しません。")
    return frames


# Wan 2.2 用の VAE の decode を分ける区画の、一辺の上限（潜在のマスの数。1 マスは 16 画素）。
# decode が使うメモリーは区画の広さに比例するので、メモリー不足のときは、次に小さい値でやり直す。
TILE_LIMITS = (24, 16, 12)
# 隣り合う区画を重ねる幅（潜在のマスの数）。重なりの中で線形に混ぜて、境目に段差を残さない。
TILE_OVERLAP = 4
RETRY = "GPU のメモリーが足りないため、映像を小さい区画に分けてやり直しています。"


def tile_spans(length, limit, overlap=TILE_OVERLAP):
    """長さ length を、一辺が limit 以下で、隣と overlap 以上重なる、同じ大きさの区画に分ける。(始まり, 終わり) を並べて返す。"""
    if length <= limit:
        return [(0, length)]
    count = -(-(length - overlap) // (limit - overlap))
    # 端に細い区画を残さないように、必要な数の区画で、全体を均等に覆う。
    side = -(-(length + (count - 1) * overlap) // count)
    starts = [index * (length - side) // (count - 1) for index in range(count)]
    return [(start, start + side) for start in starts]


def tile_weight(spans, index, scale):
    """区画 index の画素ごとの重み（1 方向）。隣の区画と重なる所は、端へ向かって線形に下げる。"""
    import torch
    start, end = spans[index]
    weight = torch.ones((end - start) * scale)
    if index:
        width = (spans[index - 1][1] - start) * scale
        weight[:width] *= torch.arange(1, width + 1) / (width + 1)
    if index + 1 < len(spans):
        width = (end - spans[index + 1][0]) * scale
        weight[-width:] *= torch.arange(width, 0, -1) / (width + 1)
    return weight


def decode_in_tiles(decode, latents, limit):
    """潜在を重なりのある区画に分け、区画ごとに decode して、重なりを線形に混ぜた映像を返す。

    GPU に同時に載るのは 1 区画ぶんなので、最大のメモリーは、映像の寸法ではなく区画の広さで決まる。
    混ぜた結果は CPU に置く。パイプラインは、このあとコマを CPU で画像にする。
    """
    import torch
    rows = tile_spans(latents.shape[-2], limit)
    columns = tile_spans(latents.shape[-1], limit)
    if len(rows) == len(columns) == 1:
        return decode(latents)
    video = total = None
    for row, (top, bottom) in enumerate(rows):
        for column, (left, right) in enumerate(columns):
            tile = decode(latents[..., top:bottom, left:right]).cpu()
            scale = tile.shape[-1] // (right - left)
            if video is None:
                height, width = latents.shape[-2] * scale, latents.shape[-1] * scale
                video = torch.zeros(*tile.shape[:-2], height, width)
                total = torch.zeros(height, width)
            weight = tile_weight(rows, row, scale)[:, None] * tile_weight(columns, column, scale)[None, :]
            area = (slice(top * scale, bottom * scale), slice(left * scale, right * scale))
            video[(..., *area)] += tile * weight
            total[area] += weight
    # 重みの合計で割るので、3 つ以上の区画が重なる所でも、明るさは変わらない。
    video /= total
    return video


def out_of_memory(error):
    return type(error).__name__ == "OutOfMemoryError" or (
        isinstance(error, RuntimeError) and "out of memory" in str(error).lower())


TEXT_ON_CPU = "GPU のメモリーが足りないため、文を読む部品を CPU で動かしてやり直しています。数分かかることがあります。"


def encode_on_cpu_when_full(pipe, notify=lambda: None):
    """pipe が文を読む処理（encode_prompt）を、GPU のメモリーが足りなければ CPU でやり直す物に差し替える。

    文を読む部品は、動画モデルの中でいちばん大きいことが多い（Wan では約 11 GB）。使うのは初めの 1 回だけなので、
    そこで止めずに、遅くても CPU で読み、GPU は絵を描く部品だけに使う。
    パイプラインの中から、いつもの引数と勾配なしのまま呼ばれるので、GPU で足りる PC の結果は変わらない。
    """
    import torch
    whole = pipe.encode_prompt

    def encode(*args, **options):
        try:
            return whole(*args, **options)
        except Exception as error:
            if not out_of_memory(error):
                raise
        # 例外を持っている間は、途中まで載せた重みが GPU に残る。except を抜けてから手放す。
        import gc
        notify()
        device = options.pop("device", None) or pipe._execution_device
        pipe.remove_all_hooks()  # 付けたままだと、呼ぶたびに GPU へ載せ直される
        pipe.text_encoder.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()
        embeds = whole(*args, device=torch.device("cpu"), **options)
        # もう使わないので手放す。残すと、フックの無い部品があることで、パイプラインが CPU で動く物と見なされる。
        pipe.text_encoder = None
        gc.collect()
        pipe.enable_model_cpu_offload()
        return tuple(part if part is None else part.to(device) for part in embeds)

    pipe.encode_prompt = encode


def split_decode(vae, notify=lambda: None):
    """vae.decode を、区画に分けて行う物に差し替える。メモリー不足のときは、区画を小さくしてやり直す。

    区画ごとの decode には、VAE の元の decode（タイル処理なし）をそのまま使うので、
    ライブラリーの版が変わっても、VAE の中の作りに合わせ直さずに済む。
    """
    whole = vae.decode

    def sample(latents):
        return whole(latents, return_dict=False)[0]

    def decode(latents, return_dict=True):
        for attempt, limit in enumerate(TILE_LIMITS):
            try:
                video = decode_in_tiles(sample, latents, limit)
            except Exception as error:
                if not out_of_memory(error) or attempt + 1 == len(TILE_LIMITS):
                    raise
            else:
                break
            # 例外を持っている間は、失敗した区画のテンソルが GPU に残る。except を抜けてから手放す。
            import gc
            import torch
            vae.clear_cache()
            gc.collect()
            torch.cuda.empty_cache()
            notify()
        if not return_dict:
            return (video,)
        from diffusers.models.autoencoders.vae import DecoderOutput
        return DecoderOutput(sample=video)

    vae.decode = decode


def enable_tiling(vae, notify=lambda: None):
    """Wan 用の VAE（AutoencoderKLWan）をタイルに分けて処理させ、メモリーを節約する。

    config の patch_size で見分けるので、ほかの種類の VAE には使わない（LTX-Video の VAE は、patch_size があってもタイル処理が通る）。
    notify は、メモリー不足で区画を小さくしてやり直すときに呼ぶ。
    """
    if getattr(vae.config, "patch_size", None) is None:
        vae.enable_tiling()
        return
    # Wan 2.2 用の VAE（config に patch_size がある物）は、requirements-ai.txt で固定している
    # diffusers のタイル処理が patch への畳み込みと展開を通さないため、有効にすると encode も
    # decode も例外になる。メモリーを多く使う decode だけを、こちらで区画に分ける。
    split_decode(vae, notify)


def infer(config, image, stage, translate):
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("Wan 2.2 には BF16 対応の NVIDIA GPU と CUDA 版 PyTorch が必要です。"
                         "CPU では「表情・待機」を選んでください。")
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    local = os.environ.get("MOVIEMAKER_WAN22")
    if local and not (Path(local)/"model_index.json").is_file():
        raise ValueError("MOVIEMAKER_WAN22 のモデルフォルダーを確認してください。")
    options = {"local_files_only":True} if local else {"revision":REVISION}
    prompt = translate(config["prompt"])
    stage("Wan 2.2","モデルを読み込んでいます。資料絵は端末内で処理します。")
    vae = AutoencoderKLWan.from_pretrained(local or MODEL,subfolder="vae",torch_dtype=torch.float32,
                                           use_safetensors=True,**options)
    pipe = WanImageToVideoPipeline.from_pretrained(local or MODEL,vae=vae,torch_dtype=torch.bfloat16,
                                                   use_safetensors=True,expand_timesteps=True,**options)
    pipe.enable_model_cpu_offload()
    encode_on_cpu_when_full(pipe, lambda: stage("Wan 2.2", TEXT_ON_CPU))
    enable_tiling(pipe.vae, lambda: stage("Wan 2.2", RETRY))
    pipe.set_progress_bar_config(disable=True)
    return sample(pipe,condition(image,tuple(config["size"])),prompt,
                  config["count"],config["seed"],stage)
