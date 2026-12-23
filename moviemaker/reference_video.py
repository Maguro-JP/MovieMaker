"""Render a reference-conditioned Wan VACE clip. Split phases to release UMT5 RAM."""
import argparse
import os
from pathlib import Path
import subprocess


MODEL = os.getenv("MOVIEMAKER_VACE") or "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
REV = "ec4d2cb062b548996b179d493fdd05340de702a1"
SAMPLE = ("Anime close-up of the golden haired fox woman in the reference image, "
          "white and red kimono. She turns her head to the left, closes her eyes "
          "and smiles softly, her hair flowing gently. Fixed camera. Single continuous shot.")
NEGATIVE = "still image, slideshow, captions, text, collage, distorted face, multiple people, flicker"


def encode(prompt, output):
    import torch
    from transformers import AutoTokenizer, UMT5EncoderModel
    from safetensors.torch import save_file
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, subfolder="tokenizer")
    model = UMT5EncoderModel.from_pretrained(MODEL, revision=REV, subfolder="text_encoder",
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, use_safetensors=True).eval()
    inputs = tok([prompt, NEGATIVE], return_tensors="pt", padding="max_length",
                 max_length=512, truncation=True, return_attention_mask=True)
    with torch.no_grad():
        states = model(inputs.input_ids, attention_mask=inputs.attention_mask).last_hidden_state
        states = states * inputs.attention_mask.unsqueeze(-1)
    save_file({"states": states.contiguous()}, str(output))


def reference_conditions(ref, count, size, anchor, visible=None):
    """In idle mode condition the denoising process on both endpoint poses.

    visible は、size で作ったあとに、真ん中から切り出して使う寸法（size 以下）。
    資料絵をその範囲の中に置き、切り落とす端に絵が掛からないようにする。
    """
    from PIL import Image, ImageOps
    if not anchor:
        return {"reference_images": [ref]}
    color = ref.getpixel((0,0))
    inner = tuple(visible or size)
    frame = ImageOps.pad(ref, inner, color=color, method=Image.Resampling.LANCZOS)
    if inner != tuple(size):
        framed = Image.new("RGB", size, color)
        framed.paste(frame, ((size[0]-inner[0])//2, (size[1]-inner[1])//2))
        frame = framed
    keep = Image.new("RGB", size, "black")
    fill = Image.new("RGB", size, "white")
    gray = Image.new("RGB", size, "gray")
    return dict(video=[frame]+[gray]*(count-2)+[frame],
                mask=[keep]+[fill]*(count-2)+[keep],reference_images=[ref])


def visible_size(size, final):
    """size の中に置ける、final と同じ縦横の比の、いちばん大きい寸法。"""
    scale = min(size[0]/final[0], size[1]/final[1])
    return tuple(round(side*scale) for side in final)


def middle(image, size):
    """image の中央から、size と同じ縦横の比の、いちばん大きい範囲を切り出す。"""
    width, height = visible_size(image.size, size)
    left, top = (image.width-width)//2, (image.height-height)//2
    return image.crop((left, top, left+width, top+height))


def video_conditions(context, count, size, visible=None):
    """Keep five preceding and optionally four following frames, generate only the gap.

    visible は、size で作ったあとに、真ん中から切り出して使う寸法。コマの帯を除いた映像をその範囲に置き、
    外側は端の色を伸ばして埋める。黒で埋めると、切り出したあとの端に黒がにじむ。
    """
    import numpy as np
    from PIL import Image
    def place(image):
        if not visible:
            return image.resize(size, Image.Resampling.LANCZOS)
        inner = middle(image, visible).resize(visible, Image.Resampling.LANCZOS)
        left, top = (size[0]-visible[0])//2, (size[1]-visible[1])//2
        around = ((top, size[1]-visible[1]-top), (left, size[0]-visible[0]-left), (0, 0))
        return Image.fromarray(np.pad(np.asarray(inner), around, mode="edge"))
    def load(paths):
        result = []
        for path in paths:
            with Image.open(path) as source:
                result.append(place(source.convert("RGB")))
        return result
    left, right = load(context["left"]), load(context["right"])
    if len(left) != 5 or len(right) not in (0, 4) or count % 4:
        raise ValueError("動画の接続用フレームが不足しています。")
    blank = Image.new("RGB", size, "gray")
    keep, fill = Image.new("RGB", size, "black"), Image.new("RGB", size, "white")
    return dict(video=left + [blank]*count + right,
                mask=[keep]*len(left) + [fill]*count + [keep]*len(right))


def render(args, folder, *, desktop_size=None, progress=print):
    import torch
    from diffusers import WanVACEPipeline, AutoencoderKLWan, WanVACETransformer3DModel, UniPCMultistepScheduler
    from PIL import Image, ImageOps
    from safetensors.torch import load_file
    context = getattr(args, "context", None)
    if not context:
        with Image.open(args.image, formats=["PNG","JPEG","WEBP"]) as src:
            rgba = ImageOps.exif_transpose(src).convert("RGBA")
            ref = Image.new("RGB", rgba.size, "white")
            ref.paste(rgba, mask=rgba.getchannel("A"))
    states = load_file(str(folder / "prompt.safetensors"))["states"]
    vae = AutoencoderKLWan.from_pretrained(MODEL, revision=REV, subfolder="vae",
        torch_dtype=torch.float32, use_safetensors=True)
    net = WanVACETransformer3DModel.from_pretrained(MODEL, revision=REV, subfolder="transformer",
        torch_dtype=torch.float32, use_safetensors=True, low_cpu_mem_usage=True)
    scheduler = UniPCMultistepScheduler.from_pretrained(MODEL, revision=REV, subfolder="scheduler")
    pipe = WanVACEPipeline(text_encoder=None, tokenizer=None, vae=vae, transformer=net, scheduler=scheduler)
    pipe.vae.enable_tiling()
    def step(pipe, i, timestep, kwargs):
        progress(f"生成の段階 {i+1}/{args.steps}")
        return kwargs
    # Diffusers 0.35.2 insists on a string prompt even with precomputed embeddings.
    # Supply the two saved UMT5 outputs at its encode_prompt boundary.
    pipe.encode_prompt = lambda **kwargs: (states[:1], states[1:])
    width, height = (320, 192) if desktop_size else (args.size, args.size)
    if desktop_size and desktop_size[0] < desktop_size[1]:
        width, height = height, width
    elif desktop_size and desktop_size[0] == desktop_size[1]:
        width = height = 320
    anchor = getattr(args,"anchor",False)
    # 前後の映像か、始めと終わりの資料絵を手掛かりにするときは、頼まれた寸法と同じ比の範囲に置いて、そこだけを使う。
    # 手掛かりが無いとき（資料絵だけ）は、切ると頭や足が欠けることがあるので、全体を伸ばして使う。
    visible = visible_size((width,height),desktop_size) if desktop_size and (context or anchor) else None
    options = video_conditions(context,args.frames,(width,height),visible) if context else reference_conditions(ref,args.frames,(width,height),anchor,visible)
    frames = pipe(prompt=args.prompt, **options, height=height, width=width,
        num_frames=len(options["video"]) if context else args.frames, guidance_scale=5., num_inference_steps=args.steps,
        generator=torch.Generator("cpu").manual_seed(args.seed),
        callback_on_step_end=step, output_type="pil").frames[0]
    if context:
        frames = frames[5:5+args.frames]
    if len(frames) != args.frames or len({f.tobytes() for f in frames}) < args.frames//2:
        raise RuntimeError("生成したコマがほとんど同じ絵になりました。指示を具体的にするか、シード値を変えてもう一度生成してください。")
    for i, frame in enumerate(frames):
        if frame.convert("L").getextrema()[1] < 5:
            raise RuntimeError(f"{i+1} コマ目が真っ黒になりました。メモリー不足の可能性があります。ほかのアプリを閉じるか、秒数を短くしてもう一度生成してください。")
        if desktop_size:
            if visible:
                frame = middle(frame, visible)
            frame = frame.resize(tuple(desktop_size), Image.Resampling.LANCZOS)
        frame.save(folder / f"{i:04d}.png")
    if desktop_size:
        return
    subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-y","-framerate","16",
        "-i",str(folder/"%04d.png"),"-frames:v",str(args.frames),"-pix_fmt","yuv420p","-crf","15","-movflags","+faststart",
        str(folder/"reference.mp4")],check=True)


def extract_context(path, following, folder, size):
    """Read clean boundaries of already trimmed clips at Wan's native frame rate."""
    def frames(filename, tail):
        n = 5 if tail else 4
        prefix = "prior" if tail else "following"
        pattern = str(folder / (prefix + "%d.png"))
        # Decode the final second to avoid seeking beyond the last decoded video frame.
        vf = f"fps=16,scale={size}:{size}:force_original_aspect_ratio=decrease,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2"
        if tail:
            vf += ",reverse,trim=end_frame=5,reverse"
        for i in range(1,n+1):
            Path(pattern%i).unlink(missing_ok=True)
        subprocess.run(["ffmpeg","-nostdin","-v","error","-y",
                        *(["-sseof","-1"] if tail else []),"-i",filename,
                        "-vf",vf,"-frames:v",str(n),pattern], check=True)
        paths = [pattern%i for i in range(1,n+1)]
        if not all(Path(x).is_file() for x in paths):
            raise ValueError("つなぎ先の動画が短すぎて、動きの続きを読み取れません。1 秒以上ある動画を選んでください。")
        return paths
    return {"left":frames(path,True), "right":frames(following,False) if following else []}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["encode","render"])
    ap.add_argument("--image", default="reference.png")
    ap.add_argument("--prompt", default=os.getenv("MOTION") or SAMPLE)
    ap.add_argument("--continue-from")
    ap.add_argument("--to")
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--steps", type=int, default=22)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--output", type=Path, default=Path("render"))
    args = ap.parse_args()
    if args.to and not args.continue_from:
        ap.error("--to requires --continue-from")
    if args.frames%4 != (0 if args.continue_from else 1) or args.frames < 4 or args.size%16 or args.steps < 2:
        ap.error("Expected 4n frames for an insert or 4n+1 frames for a reference, a multiple of 16 pixels and at least 2 steps")
    args.output.mkdir(exist_ok=True, parents=True)
    if args.phase == "encode":
        encode(args.prompt, args.output/"prompt.safetensors")
    else:
        if args.continue_from:
            args.context = extract_context(args.continue_from, args.to, args.output, args.size)
        render(args, args.output)
