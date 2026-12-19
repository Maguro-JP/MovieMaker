"""Hunyuan Dev inference entry for the pinned local text and image snapshots."""
from pathlib import Path
from hunyuan15_snapshot_verify import verify_snapshot
from hunyuan15_condition import condition, read_rgb


def render_request(req, *, _torch=None, _pipeline=None, _verify=verify_snapshot, _bucket_fn=None):
    mode=req.get("mode")
    if mode not in ("text","image"):
        raise ValueError("invalid Hunyuan mode")
    source=read_rgb(req.get("image")) if mode == "image" else None
    cache=req.get("cache")
    if not isinstance(cache,str) or not Path(cache).is_absolute():
        raise ValueError("a managed model cache is required")
    if _torch is None:
        import torch as _torch
    if not (_torch.cuda.is_available() and _torch.version.cuda
            and _torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("native NVIDIA CUDA BF16 is required")
    snapshot=_verify(cache,mode)
    if _pipeline is None:
        if mode == "text":
            from diffusers import HunyuanVideo15Pipeline as _pipeline
        else:
            from diffusers import HunyuanVideo15ImageToVideoPipeline as _pipeline
    pipe=_pipeline.from_pretrained(str(snapshot),local_files_only=True,use_safetensors=True,
                                   torch_dtype=_torch.bfloat16)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()
    g=_torch.Generator(device="cpu").manual_seed(req.get("seed",0))
    if mode=="image":
        canvas=condition(source,pipe.video_processor,pipe.target_size,_bucket_fn=_bucket_fn)
        profile={"image":canvas,"num_frames":121,"num_inference_steps":12}
    else:
        profile={"width":832,"height":480,"num_frames":61,"num_inference_steps":30}
    with _torch.inference_mode():
        response=pipe(prompt=req["prompt"],generator=g,output_type="np",**profile)
    if len(response.frames)!=1:
        raise ValueError("the model did not return exactly one video")
    return response.frames[0]
