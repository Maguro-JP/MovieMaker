"""Render a reference-conditioned Wan VACE clip. Split phases to release UMT5 RAM."""
import argparse
import os
from pathlib import Path
import subprocess


MODEL = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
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


def render(args, folder):
    import torch
    from diffusers import WanVACEPipeline, AutoencoderKLWan, WanVACETransformer3DModel, UniPCMultistepScheduler
    from PIL import Image, ImageOps
    from safetensors.torch import load_file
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
        print(f"Step {i+1}/{args.steps}", flush=True)
        return kwargs
    # Diffusers 0.35.2 insists on a string prompt even with precomputed embeddings.
    # Supply the two saved UMT5 outputs at its encode_prompt boundary.
    pipe.encode_prompt = lambda **kwargs: (states[:1], states[1:])
    frames = pipe(prompt=args.prompt, reference_images=[ref], height=args.size, width=args.size,
        num_frames=args.frames, guidance_scale=5., num_inference_steps=args.steps,
        generator=torch.Generator("cpu").manual_seed(args.seed),
        callback_on_step_end=step, output_type="pil").frames[0]
    if len(frames) != args.frames or len({f.tobytes() for f in frames}) < args.frames//2:
        raise RuntimeError("Too few distinct frames")
    for i, frame in enumerate(frames):
        if frame.convert("L").getextrema()[1] < 5:
            raise RuntimeError("Black frame")
        frame.save(folder / f"{i:04d}.png")
    subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-y","-framerate","16",
        "-i",str(folder/"%04d.png"),"-pix_fmt","yuv420p","-crf","15","-movflags","+faststart",
        str(folder/"reference.mp4")],check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["encode","render"])
    ap.add_argument("--image", default="reference.png")
    ap.add_argument("--prompt", default=os.getenv("MOTION") or SAMPLE)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--steps", type=int, default=22)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--output", type=Path, default=Path("render"))
    args = ap.parse_args()
    if args.frames%4 != 1 or args.frames < 5 or args.size%16 or args.steps < 2:
        ap.error("Expected 4n+1 frames, a multiple of 16 pixels and at least 2 steps")
    args.output.mkdir(exist_ok=True, parents=True)
    if args.phase == "encode":
        encode(args.prompt, args.output/"prompt.safetensors")
    else:
        render(args, args.output)
