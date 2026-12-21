"""Separate Python worker for local text-to-video inference. No Qt dependency."""
import json
import math
import os
from pathlib import Path
import re
import sys

TURBO = "stabilityai/sd-turbo"
# ダウンロードする版を固定する。上流の更新で中身や形式が変わり、生成が壊れるのを防ぐ。
HUB_REVISIONS = {
    TURBO: "b261bac6fd2cf515557d5d0707481eafa0485ec2",
    "Xenova/opus-mt-ja-en": "1a906cfaaf7c8f4193f67f5885c082aa6dbd9d16",
    "Helsinki-NLP/opus-mt-ja-en": "0770961a39ba6bd66305b149c3f4110bcafca2e6",
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": "0fad780a534b6463e45facd96134c9f345acfa5b",
    "Wan-AI/Wan2.1-VACE-1.3B-diffusers": "ec4d2cb062b548996b179d493fdd05340de702a1",
}
WAN = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"


def stage(name, detail):
    print(json.dumps([name, detail], ensure_ascii=True), flush=True)


def model_dir(repo, files, *, local_only=False):
    from huggingface_hub import snapshot_download
    pin = {"revision": HUB_REVISIONS[repo]} if repo in HUB_REVISIONS else {}
    try:
        cached = Path(snapshot_download(repo, allow_patterns=files, local_files_only=True, **pin))
        if all((cached / file).is_file() for file in files):
            return cached
    except FileNotFoundError:
        pass
    if local_only:
        raise FileNotFoundError(f"Local files are incomplete: {repo}")
    return Path(snapshot_download(repo, allow_patterns=files, **pin))


_TRANSLATOR_WEIGHTS = ["onnx/encoder_model_quantized.onnx",
                       "onnx/decoder_model_quantized.onnx"]
_TRANSLATOR_VOCAB = ["source.spm", "target.spm", "vocab.json"]


def translator_assets():
    local_only = any(os.environ.get(k) == "1" for k in
                     ("MOVIEMAKER_TRANSLATOR_LOCAL_ONLY", "MOVIEMAKER_WAN_LOCAL_ONLY"))
    folder = os.environ.get("MOVIEMAKER_TRANSLATOR")
    try:
        if folder:
            weights = vocab_dir = Path(folder)
            if local_only and not all((weights / f).is_file()
                                      for f in _TRANSLATOR_WEIGHTS + _TRANSLATOR_VOCAB):
                raise FileNotFoundError(folder)
        else:
            weights = model_dir("Xenova/opus-mt-ja-en", _TRANSLATOR_WEIGHTS,
                                local_only=local_only)
            vocab_dir = model_dir("Helsinki-NLP/opus-mt-ja-en", _TRANSLATOR_VOCAB,
                                  local_only=local_only)
    except FileNotFoundError as exc:
        if local_only:
            raise ValueError("日本語の翻訳モデルが見つかりません。"
                             "モデル一覧で翻訳モデルを取得するか、英語で指示してください。") from exc
        raise
    return weights, vocab_dir


def translate(text):
    if not re.search(r"[ぁ-ヿ一-鿿]", text):
        return text
    stage("日本語", "翻訳モデルを準備しています")
    weights, vocab_dir = translator_assets()
    import numpy as np
    import onnxruntime as ort
    import sentencepiece as sp
    ort.disable_telemetry_events()
    vocab = json.loads((vocab_dir / "vocab.json").read_text(encoding="utf8"))
    tokens = {v: k for k, v in vocab.items()}
    source = sp.SentencePieceProcessor(model_proto=(vocab_dir / "source.spm").read_bytes())
    target = sp.SentencePieceProcessor(model_proto=(vocab_dir / "target.spm").read_bytes())
    pieces = source.encode(text, out_type=str)
    if len(pieces) > 480:
        raise ValueError("日本語の指示を短くしてください。")
    ids = np.array([[vocab.get(p, vocab["<unk>"]) for p in pieces] + [vocab["</s>"]]], dtype=np.int64)
    mask = np.ones_like(ids)
    def session(kind):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        return ort.InferenceSession(str(weights / "onnx" / f"{kind}_model_quantized.onnx"),
                                    options, providers=["CPUExecutionProvider"])
    hidden = session("encoder").run(None, {"input_ids": ids, "attention_mask": mask})[0]
    decoder = session("decoder")
    result = [vocab["<pad>"]]
    for _ in range(128):
        logits = decoder.run(["logits"], {"input_ids": np.array([result], dtype=np.int64),
                             "encoder_attention_mask": mask, "encoder_hidden_states": hidden})[0]
        logits[0, -1, vocab["<pad>"]] = -np.inf
        token = int(logits[0, -1].argmax())
        if token == vocab["</s>"]:
            break
        result.append(token)
    translated = target.decode([tokens[i] for i in result[1:]]).strip()
    if not translated:
        raise ValueError("翻訳できませんでした。英語の指示を試してください。")
    stage("英訳", translated)
    return translated


def turbo_model(image_input=False):
    import torch
    from diffusers import StableDiffusionPipeline
    stage("SD-Turbo", "画像生成モデルを準備しています")
    local = os.environ.get("MOVIEMAKER_TURBO")
    if not local:
        local = model_dir(TURBO, ["model_index.json", "scheduler/scheduler_config.json",
                                 "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json",
                                 "tokenizer/special_tokens_map.json", "text_encoder/config.json", "unet/config.json",
                                 "vae/config.json", "text_encoder/model.fp16.safetensors",
                                 "unet/diffusion_pytorch_model.fp16.safetensors",
                                 "vae/diffusion_pytorch_model.fp16.safetensors"])
    variant = "fp16" if (Path(local) / "text_encoder/model.fp16.safetensors").exists() else None
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    dtype = torch.float16 if cuda else torch.float32
    if image_input:
        from diffusers import StableDiffusionImg2ImgPipeline
        pipeline = StableDiffusionImg2ImgPipeline
    else:
        pipeline = StableDiffusionPipeline
    pipe = pipeline.from_pretrained(
        local, local_files_only=True, use_safetensors=True, variant=variant, torch_dtype=dtype)
    pipe.set_progress_bar_config(disable=True)
    pipe.to(device)
    return pipe, device, dtype


def turbo_frames(prompt, size, count, seed, motion, draft=False):
    import torch
    pipe, device, dtype = turbo_model()
    w, h = size
    scale = (320 if draft else 512) / max(w, h)
    width, height = [round(side * scale / 8) * 8 for side in size]
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (1, pipe.unet.config.in_channels, height // 8, width // 8)
    # Reuse the composition while varying the noise field smoothly in time.
    base, change = [torch.randn(shape, generator=generator, device=device, dtype=dtype) for _ in range(2)]
    with torch.inference_mode():
        embed = pipe.encode_prompt(prompt, device, 1, False)[0]
        for index in range(count):
            phase = index / (count - 1)
            angle = phase * motion
            noise = math.cos(angle) * base + math.sin(angle) * change
            stage("AI作画", f"{index + 1} / {count} 枚")
            image = pipe(prompt_embeds=embed, latents=noise, width=width, height=height,
                         generator=torch.Generator(device=device).manual_seed(seed),
                         num_inference_steps=1, guidance_scale=0.0).images[0]
            yield image


VACE = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"


def reference_image(path):
    from PIL import Image, ImageOps
    with Image.open(path, formats=["PNG", "JPEG", "WEBP"]) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        canvas = Image.new("RGB", image.size, "white")
        canvas.paste(image, mask=image.getchannel("A"))
        return canvas


def wan_frames(prompt, size, count, seed, reference=None, context=None, anchor=False):
    import torch
    from diffusers import WanPipeline, AutoencoderKLWan
    options = {}
    pipeline = WanPipeline
    model = os.environ.get("MOVIEMAKER_WAN", WAN)
    if reference is not None or context:
        from diffusers import WanVACEPipeline
        pipeline = WanVACEPipeline
        model = os.environ.get("MOVIEMAKER_VACE", VACE)
        if reference:
            ref = reference_image(reference)
            prompt = "The character in the reference image. " + prompt
        prompt += ". Continuous motion, one uninterrupted shot."
    stage("Wan 2.1", f"{model} を準備しています")
    local_flag = ("MOVIEMAKER_WAN_LOCAL_ONLY" if pipeline is WanPipeline
                  else "MOVIEMAKER_VACE_LOCAL_ONLY")
    local = {"local_files_only": True} if os.environ.get(local_flag) == "1" else {}
    if model in HUB_REVISIONS:
        local["revision"] = HUB_REVISIONS[model]
    vae = AutoencoderKLWan.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32,
                                           use_safetensors=True, **local)
    pipe = pipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16,
                                    use_safetensors=True, **local)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    def step(_pipe, i, t, args):
        stage("動画生成", f"{i + 1} / 30 ステップ")
        return args
    w, h = size
    width, height = (832, 480) if w > h else (480, 832) if h > w else (624, 624)
    if reference:
        width, height = size
        from reference_video import reference_conditions
        options = reference_conditions(ref,count,(width,height),anchor)
    if context:
        from reference_video import video_conditions
        options = video_conditions(context,count,(width,height))
    frames = pipe(prompt=prompt, width=width, height=height, num_frames=len(options["video"]) if context else count, guidance_scale=5.,
                  num_inference_steps=30, generator=torch.Generator("cpu").manual_seed(seed),
                  callback_on_step_end=step, output_type="pil", **options).frames[0]
    yield from (frames[5:5+count] if context else frames)


def main(config):
    if config["engine"] == "lighting":
        from lighting import stabilize
        stabilize(config["folder"],config["count"],stage)
        return
    if config["engine"] == "portrait":
        from portrait import draw
        draw(config, stage)
        return
    if config["engine"] == "drawing":
        from drawing_worker import draw
        draw(config,stage,translate,turbo_model)
        return
    if config["engine"] == "rife_check":
        # 本生成の前に補間モデルを取得・照合し、失敗なら長い生成を始めない。
        from key_motion import model_path
        stage("RIFE", "補間モデルを確認しています。")
        model_path()
        return
    if config["engine"] == "rife":
        from key_motion import draw
        draw(config, stage)
        return
    import torch
    from PIL import Image
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if config["engine"] in ("wan", "vace") and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError("Wan 2.1 には BF16 対応の NVIDIA GPU と CUDA 版 PyTorch が必要です。")
    if config["engine"] == "vace_cpu":
        from types import SimpleNamespace
        from reference_video import encode, render
        folder = Path(config["folder"])
        if config["phase"] == "encode":
            stage("VACE CPU", "指示を解析中。初回のモデル取得には約19 GB必要です。")
            if not config.get("context"):
                reference_image(config["reference"])
            prompt = translate(config["prompt"])
            encode(("Continuous motion. " if config.get("context") else "The character in the reference image. ") + prompt, folder / "prompt.safetensors")
        else:
            stage("VACE CPU", "資料絵を参照して動画を生成中")
            args = SimpleNamespace(anchor=config.get("anchor",False), image=config.get("reference"), context=config.get("context"), prompt=config["prompt"],
                                   frames=config["count"], seed=config["seed"], steps=22)
            render(args, folder, desktop_size=config["size"], progress=lambda msg: stage("VACE CPU", msg))
            stage("preview", 0)
        return
    prompt = config["prompt"] if config["engine"]=="wan22" else translate(config["prompt"])
    size = config["size"]
    count = config["count"]
    if config["engine"] == "ltx":
        from ltx_video import infer
        frames = infer(config,reference_image(config["reference"]),prompt,stage)
    elif config["engine"] == "wan22":
        from wan_idle import infer
        frames = infer(config,reference_image(config["reference"]),stage,translate)
    elif config["engine"] == "vace":
        frames = wan_frames(prompt, size, count, config["seed"], config.get("reference"), config.get("context"), config.get("anchor",False))
    elif config["engine"] == "wan":
        frames = wan_frames(prompt, size, count, config["seed"])
    else:
        frames = turbo_frames(prompt, size, count, config["seed"], config["motion"], config["draft"])
    from idle_review import sample_check, warning
    review = sample_check(config)
    for i, image in enumerate(frames):
        image = image.convert("RGB")
        if config["engine"] == "ltx":
            if image.size != tuple(size):
                raise ValueError("LTX の出力サイズが指定と一致しないため、拡縮せず停止しました。")
        else:
            image = image.resize(tuple(size), Image.Resampling.LANCZOS)
        if review and i < count-1:
            review.add(image, i)
        if image.convert("L").getextrema()[1] < 4:
            raise ValueError("生成した映像が黒いため停止しました。指示やシードを変更してください。")
        image.save(Path(config["folder"]) / f"{i:04d}.png")
        if config["engine"] == "turbo" or i % 8 == 0:
            stage("preview", i)
    if review and review.failures:
        stage("要確認", warning(review, 16 if config["engine"]=="vace" else 24))
    stage("完了", f"{count} 枚の描画が完了しました")


_NETWORK_ERRORS = {"ConnectionError", "ConnectTimeout", "ReadTimeout", "Timeout", "LocalEntryNotFoundError",
                   "OfflineModeIsEnabled", "MaxRetryError", "NewConnectionError", "NameResolutionError"}


def friendly_error(exc):
    """よくある失敗を、利用者が次に何をすればよいか分かる日本語にする。当てはまらなければ None。"""
    name = type(exc).__name__
    text = str(exc).lower()
    if name == "OutOfMemoryError" or "out of memory" in text:
        return ("GPU のメモリーが不足しました。秒数や画面サイズを小さくするか、"
                "ほかの GPU を使うアプリを閉じてから試してください。")
    if isinstance(exc, OSError) and getattr(exc, "errno", None) == 28:
        return ("ディスクの空きが足りず、モデルや動画を保存できませんでした。"
                "不要なファイルを消して空きを作ってから、もう一度試してください。")
    chain, seen = exc, set()
    while chain is not None and id(chain) not in seen:
        seen.add(id(chain))
        if type(chain).__name__ in _NETWORK_ERRORS:
            return ("モデルをダウンロードできませんでした。インターネットにつながっているかを確かめてから、"
                    "もう一度試してください。初回はモデルの取得に数 GB の通信が必要です。")
        chain = chain.__cause__ or chain.__context__
    return None


if __name__ == "__main__":
    try:
        main(json.loads(sys.stdin.buffer.readline()))
    except ModuleNotFoundError as exc:
        stage("エラー", f"AI 環境に {exc.name} がありません。ヘルプメニューの「はじめに・使い方…」から GPU の準備をもう一度行ってください。")
        sys.exit(1)
    except Exception as exc:
        stage("エラー", friendly_error(exc) or str(exc)[:700] or type(exc).__name__)
        sys.exit(1)
