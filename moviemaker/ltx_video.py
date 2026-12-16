"""LTX-Video image conditioning, executed in the isolated video worker."""
import os
from pathlib import Path


def infer(config,image,prompt,stage):
    import torch
    from diffusers import LTXImageToVideoPipeline
    from wan_idle import condition, NEGATIVE
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("LTX-Video には BF16 対応 NVIDIA GPU が必要です。")
    local = os.getenv("MOVIEMAKER_LTX")
    if local and not (Path(local)/"model_index.json").is_file():
        raise ValueError("MOVIEMAKER_LTX に Diffusers 形式のフォルダーを指定してください。")
    stage("LTX-Video","モデルを準備しています")
    pipe = LTXImageToVideoPipeline.from_pretrained(
        local or "Lightricks/LTX-Video", torch_dtype=torch.bfloat16,
        use_safetensors=True,local_files_only=bool(local))
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)

    def progress(_,index,timestep,args):
        stage("LTX-Video",f"{index+1} / 50")
        return args

    w,h = config["size"]
    frames = pipe(image=condition(image,(w,h)),prompt=prompt,negative_prompt=NEGATIVE,
                  width=w,height=h,num_frames=config["count"],frame_rate=24,
                  num_inference_steps=50,callback_on_step_end=progress,
                  generator=torch.Generator("cpu").manual_seed(config["seed"]),output_type="pil").frames[0]
    if len(frames)!=config["count"]:
        raise ValueError("LTX の生成枚数が指定と一致しません。")
    return frames
