"""CPU regression run for the same endpoint conditioning used in MovieMaker."""
import argparse
import json
from pathlib import Path
import subprocess

import torch
from PIL import Image
from safetensors.torch import load_file, save_file

from moviemaker.ltx_video import inputs

BASE = "Lightricks/LTX-Video"
REV = "8984fa25007f376c1a299016d0957a37a2f797bb"
DISTILLED = "multimodalart/ltxv-2b-0.9.6-distilled"
DIST_REV = "95a53e100c6cb5df44a269094ffd7bff57b61d7d"
PROMPT = ("A continuous full body shot in detailed Japanese illustration style shows a golden haired adult fox woman "
          "wearing a red and white kimono standing on a plain beige background. The camera remains completely still. "
          "Her feet stay planted as she shifts her weight gently onto one leg. Her shoulders rise and fall as she breathes. "
          "She blinks softly. Long hair and the tips of her sleeves sway gently, her single fox tail swishes slowly, "
          "and she settles into her original stance, facing the camera with the same calm expression.")
COUNT = 241
SIZE = (320,480)


@torch.inference_mode()
def encode():
    from transformers import T5EncoderModel, T5Tokenizer
    tokenizer = T5Tokenizer.from_pretrained(BASE, revision=REV, subfolder="tokenizer")
    encoder = T5EncoderModel.from_pretrained(BASE, revision=REV, subfolder="text_encoder",
        use_safetensors=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).eval()
    tokens = tokenizer([PROMPT], max_length=256, padding="max_length", truncation=True, return_tensors="pt")
    mask = tokens.attention_mask.bool()
    embeddings = encoder(tokens.input_ids, attention_mask=mask)[0]
    assert torch.isfinite(embeddings).all()
    save_file(dict(prompt_embeds=embeddings.float(),prompt_attention_mask=mask),"text.safetensors")


@torch.inference_mode()
def render():
    from diffusers import AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler, LTXConditionPipeline, LTXVideoTransformer3DModel
    net = LTXVideoTransformer3DModel.from_pretrained(DISTILLED, revision=DIST_REV,
        subfolder="transformer", variant="bf16", use_safetensors=True, torch_dtype=torch.float32)
    vae = AutoencoderKLLTXVideo.from_pretrained(BASE, revision=REV, subfolder="vae", use_safetensors=True)
    vae.enable_tiling()
    vae.use_framewise_decoding = True
    # Diffusers 0.35.2 LTXConditionPipeline passes negative velocity to
    # compensate for reversed dt in the deterministic per-token Euler update.
    # The stochastic update instead evaluates x0 = x - sigma * velocity.
    class DistilledScheduler(FlowMatchEulerDiscreteScheduler):
        def step(self, model_output, timestep, sample, **kwargs):
            if self.config.stochastic_sampling and kwargs.get("per_token_timesteps") is not None:
                model_output = -model_output
            return super().step(model_output, timestep, sample, **kwargs)

    torch.manual_seed(41)
    scheduler = DistilledScheduler.from_pretrained(DISTILLED, revision=DIST_REV, subfolder="scheduler")
    pipe = LTXConditionPipeline(vae=vae, transformer=net, scheduler=scheduler, tokenizer=None, text_encoder=None)
    source = Image.open("examples/idle/03-fox.png").convert("RGB").resize(SIZE, Image.Resampling.LANCZOS)
    frames = pipe(**inputs(source,dict(anchor=True,count=COUNT)), **load_file("text.safetensors"),
        num_frames=COUNT, width=SIZE[0], height=SIZE[1], frame_rate=24, guidance_scale=1.0,
        num_inference_steps=8, timesteps=[1000,993,987,981,975,909,725,421],
        generator=torch.Generator("cpu").manual_seed(41), output_type="pil").frames[0]
    if len(frames)!=COUNT:
        raise ValueError(len(frames))
    root = Path("render")
    root.mkdir(exist_ok=True)
    for i,frame in enumerate(frames):
        frame.save(root/f"{i:04d}.png")
    subprocess.run(["ffmpeg","-v","error","-y","-framerate","24","-i","render/%04d.png","-frames:v","240",
                    "-c:v","libx264","-crf","15","-pix_fmt","yuv420p","-movflags","+faststart","render/idle.mp4"],check=True)
    (root/"request.json").write_text(json.dumps(dict(model=DISTILLED,revision=DIST_REV,base=REV,seed=41,
        prompt=PROMPT,size=SIZE,frames=COUNT,fps=24),indent=2))


def smooth():
    from moviemaker.key_motion import draw
    root = Path("render")
    out = root/"smooth"
    out.mkdir(exist_ok=True)
    draw(dict(folder=out,drawings=[root/f"{i:04d}.png" for i in range(COUNT)],
              size=SIZE,count=600,video=True),print)
    subprocess.run(["ffmpeg","-v","error","-y","-framerate","60","-i","render/smooth/%04d.png",
                    "-c:v","libx264","-crf","16","-pix_fmt","yuv420p","-movflags","+faststart","render/idle60.mp4"],check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["encode","render","smooth"])
    args = parser.parse_args()
    {"encode":encode,"render":render,"smooth":smooth}[args.phase]()
