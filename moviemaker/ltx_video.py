"""LTX-Video image conditioning, executed in the isolated video worker."""
import os
from pathlib import Path

# ltx_model_store と同じ版に固定する。上流の更新で中身が変わり、生成が壊れるのを防ぐ。
HUB_REPOSITORY = "Lightricks/LTX-Video-0.9.5"
HUB_REVISION = "e58e28c39631af4d1468ee57a853764e11c1d37e"


def inputs(image, config):
    if not config.get("anchor"):
        return {"image": image}
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
    return {"conditions": [LTXVideoCondition(image=image, frame_index=i)
                           for i in (0, config["count"]-1)]}


def infer(config,image,prompt,stage):
    import torch
    managed = config.get("model_profile") == "ltx-0.9.5"
    if managed or config.get("anchor"):
        from diffusers import LTXConditionPipeline as Pipeline
        if config.get("anchor"):
            stage("LTX-Video","待機動作の開始と終了に資料絵を指定します")
    else:
        from diffusers import LTXImageToVideoPipeline as Pipeline
    from wan_idle import NEGATIVE
    from ltx_input import pad_reference
    reference = pad_reference(image, config["size"])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("LTX-Video には BF16 対応 NVIDIA GPU が必要です。")
    local = os.getenv("MOVIEMAKER_LTX")
    if managed and not local:
        raise ValueError("管理対象の LTX-Video 0.9.5 が見つかりません。")
    if local and not (Path(local)/"model_index.json").is_file():
        raise ValueError("MOVIEMAKER_LTX に Diffusers 形式のフォルダーを指定してください。")
    stage("LTX-Video","モデルを準備しています")
    pipe = Pipeline.from_pretrained(
        local or HUB_REPOSITORY, torch_dtype=torch.bfloat16,
        use_safetensors=True,local_files_only=bool(local),
        **({} if local else {"revision": HUB_REVISION}))
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)

    def progress(_,index,timestep,args):
        stage("LTX-Video",f"{index+1} / 50")
        return args

    # Upstream recommendations for timestep-aware, non-distilled LTX variants.
    preset = dict(decode_timestep=0.05, image_cond_noise_scale=0.025, guidance_scale=5.0) if managed else {}
    w,h = config["size"]
    frames = pipe(**inputs(reference,config),prompt=prompt,negative_prompt=NEGATIVE,
                  width=w,height=h,num_frames=config["count"],frame_rate=24,
                  num_inference_steps=50,callback_on_step_end=progress,
                  generator=torch.Generator("cpu").manual_seed(config["seed"]),output_type="pil",**preset).frames[0]
    if len(frames)!=config["count"]:
        raise ValueError("LTX の生成枚数が指定と一致しません。")
    return frames
