"""App-owned video backends: explicit selection, immutable weights, no fallback."""
from .video_model_store import ModelFile, ModelManifest, WAN_MANIFEST

DEFAULT_BACKEND = "wan22-ti2v-5b"
HUNYUAN_T2V = "hunyuan15-480p-t2v"

MODEL_LABELS = {DEFAULT_BACKEND: "Wan 2.2 TI2V 5B", HUNYUAN_T2V: "HunyuanVideo 1.5 480p T2V（実験）"}

BACKENDS = {
    DEFAULT_BACKEND: WAN_MANIFEST,
    HUNYUAN_T2V: ModelManifest(
        "Comfy-Org/Hunyuan-Video-1.5", "1405a2b738c29b890cf6d03fc038d8d3e92eeed7", (
            ModelFile("split_files/diffusion_models/hunyuanvideo1.5_480p_t2v_fp16.safetensors",
                      16653368128, "6889f79cf053812e22afa8095cec77c4ad913b43f112dd10a425845f44e3234b"),
            ModelFile("split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors",
                      9384670680, "cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4"),
            ModelFile("split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors",
                      438643184, "516910bb4c9b225370290e40585d1b0e6c8cd3583690f7eec2f7fb593990fb48"),
            ModelFile("split_files/vae/hunyuanvideo15_vae_fp16.safetensors",
                      2521292758, "e7c3091949c27e2d55ae6d5df917b99dadfebbf308e5a50d0ade0d16c90297ae"),
        )),
}


def text_graph(model_id, prompt, **generation):
    from .comfy_video import workflow
    if model_id == DEFAULT_BACKEND:
        return workflow(prompt, **generation)
    if model_id != HUNYUAN_T2V:
        raise ValueError("Unsupported video model")
    # Use shared limits and output contract, then install the selected sampler and loaders.
    # An exact verified manifest is used for both the local snapshot and the graph names.
    files = BACKENDS[model_id].files
    names = [file.path.rsplit("/", 1)[1] for file in files]
    generation.setdefault("width", 832)
    generation.setdefault("height", 480)
    generation.setdefault("fps", 24)
    steps = generation.pop("steps", 50)
    if type(steps) is not int or not 4 <= steps <= 50:
        raise ValueError("生成ステップは4〜50にしてください。")
    graph = workflow(prompt, steps=min(steps, 28), **generation)
    graph["1"]["inputs"]["unet_name"] = names[0]
    graph["2"] = {"class_type": "DualCLIPLoader", "inputs": {
        "clip_name1": names[1], "clip_name2": names[2], "type": "hunyuan_video_15", "device": "default"}}
    graph["3"]["inputs"]["vae_name"] = names[3]
    graph["4"]["inputs"]["shift"] = 5.0
    graph["7"]["class_type"] = "EmptyHunyuanVideo15Latent"
    graph["7"]["inputs"].pop("vae")
    graph["8"]["inputs"].update(steps=steps, cfg=6.0, sampler_name="euler", scheduler="simple")
    return graph

MODEL_TERMS = {HUNYUAN_T2V: "https://huggingface.co/tencent/HunyuanVideo-1.5/blob/main/LICENSE"}
