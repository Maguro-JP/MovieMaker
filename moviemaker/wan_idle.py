"""Local, single-shot Wan 2.2 TI2V inference using the reference as frame zero."""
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
    frames = pipe(image=image,prompt=prompt,negative_prompt=NEGATIVE,
                  width=image.width,height=image.height,num_frames=count,
                  num_inference_steps=50,guidance_scale=5.0,
                  generator=torch.Generator("cpu").manual_seed(seed),
                  callback_on_step_end=report,output_type="pil").frames[0]
    if len(frames)!=count:
        raise ValueError("生成フレーム数が指定と一致しません。")
    return frames


def enable_tiling(vae):
    """Wan 用の VAE（AutoencoderKLWan）をタイルに分けて処理させ、メモリーを節約する。分けると落ちる VAE では何もしない。

    config の patch_size で見分けるので、ほかの種類の VAE には使わない（LTX-Video の VAE は、patch_size があってもタイル処理が通る）。
    """
    # Wan 2.2 用の VAE（config に patch_size がある物）は、requirements-ai.txt で固定している
    # diffusers のタイル処理が patch への畳み込みと展開を通さないため、有効にすると encode も
    # decode も例外になる。メモリーの節約より、生成が始まることを優先する。
    if getattr(vae.config, "patch_size", None) is None:
        vae.enable_tiling()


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
    enable_tiling(pipe.vae)
    pipe.set_progress_bar_config(disable=True)
    return sample(pipe,condition(image,tuple(config["size"])),prompt,
                  config["count"],config["seed"],stage)
