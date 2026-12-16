"""App-owned video backends: explicit selection, immutable weights, no fallback."""
from .minimax_h3_candidate import MINIMAX_H3_LOCAL, MINIMAX_H3_MANIFEST, MINIMAX_H3_TERMS, MINIMAX_H3_TEXT, text_plan
from types import MappingProxyType

from .video_model_store import ModelFile, ModelManifest, WAN_MANIFEST, WAN21_MANIFEST

DEFAULT_BACKEND = "wan22-ti2v-5b"
WAN21_T2V = "wan21-t2v-1.3b-fp16"
WAN21_PROFILE = MappingProxyType(dict(width=832, height=480, frames=33, fps=16, steps=30))
HUNYUAN_T2V = "hunyuan15-480p-t2v"
HUNYUAN_I2V = "hunyuan15-480p-i2v-distilled"
IMAGE_BACKENDS = frozenset({DEFAULT_BACKEND, HUNYUAN_I2V, MINIMAX_H3_LOCAL})
TEXT_BACKENDS = frozenset({DEFAULT_BACKEND, HUNYUAN_T2V, MINIMAX_H3_TEXT, WAN21_T2V})

MODEL_LABELS = {DEFAULT_BACKEND: "Wan 2.2 TI2V 5B", HUNYUAN_T2V: "HunyuanVideo 1.5 480p T2V（実験）"}

MODEL_LABELS[HUNYUAN_I2V] = "HunyuanVideo 1.5 480p I2V Distilled（実験）"
MODEL_LABELS[WAN21_T2V] = "Wan 2.1 T2V 1.3B FP16（ローカル実験）"
MODEL_LABELS[MINIMAX_H3_LOCAL] = "MiniMax H3 Base 画像→動画・音声（ローカル実験）"
MODEL_LABELS[MINIMAX_H3_TEXT] = "MiniMax H3 Base 文章→動画・音声（ローカル実験）"

BACKENDS = {
    DEFAULT_BACKEND: WAN_MANIFEST,
    WAN21_T2V: WAN21_MANIFEST,
    MINIMAX_H3_LOCAL: MINIMAX_H3_MANIFEST,
    MINIMAX_H3_TEXT: MINIMAX_H3_MANIFEST,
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

_T2V_MANIFEST = BACKENDS[HUNYUAN_T2V]
BACKENDS[HUNYUAN_I2V] = ModelManifest(
    _T2V_MANIFEST.repository, _T2V_MANIFEST.revision, (
        ModelFile("split_files/diffusion_models/hunyuanvideo1.5_480p_i2v_step_distilled_fp16.safetensors",
                  16662813912, "ebe7c60253c8369e02a0e9a8adb49f11f3003dff01954c250b7650330551edc3"),
        *_T2V_MANIFEST.files[1:],
        ModelFile("split_files/clip_vision/sigclip_vision_patch14_384.safetensors",
                  856505640, "1fee501deabac72f0ed17610307d7131e3e9d1e838d0363aa3c2b97a6e03fb33"),
    ))


def text_graph(model_id, prompt, **generation):
    from .comfy_video import workflow
    if model_id == DEFAULT_BACKEND:
        return workflow(prompt, **generation)
    if model_id == WAN21_T2V:
        return wan21_text_graph(prompt, **generation)
    if model_id == MINIMAX_H3_TEXT:
        return text_plan(prompt, **generation)
    if model_id != HUNYUAN_T2V:
        raise ValueError("Unsupported video model")
    return _hunyuan_base(model_id, prompt, **generation)


def wan21_text_graph(prompt, **generation):
    """Official Wan 2.1 1.3B T2V topology with MovieMaker's MP4 output."""
    from .comfy_video import workflow

    for key, value in WAN21_PROFILE.items():
        selected = generation.pop(key, value)
        if type(selected) is not int or selected != value:
            raise ValueError("Wan 2.1 1.3Bは固定の検証用動画設定のみ対応しています。")
    profile = dict(WAN21_PROFILE)
    steps = profile.pop("steps")
    graph = workflow(prompt, **profile, **generation)
    unet, clip, vae = (entry.path.rsplit("/", 1)[1] for entry in WAN21_MANIFEST.files)
    graph["1"]["inputs"]["unet_name"] = unet
    graph["2"]["inputs"]["clip_name"] = clip
    graph["3"]["inputs"]["vae_name"] = vae
    graph["7"]["class_type"] = "EmptyHunyuanLatentVideo"
    graph["7"]["inputs"].pop("vae")
    graph["8"]["inputs"].update(steps=steps, cfg=6.0)
    return graph


def _hunyuan_base(model_id, prompt, **generation):
    from .comfy_video import workflow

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

MODEL_TERMS[HUNYUAN_I2V] = MODEL_TERMS[HUNYUAN_T2V]
MODEL_TERMS[MINIMAX_H3_LOCAL] = MINIMAX_H3_TERMS
MODEL_TERMS[MINIMAX_H3_TEXT] = MINIMAX_H3_TERMS
MODEL_TERMS[WAN21_T2V] = "https://github.com/Wan-Video/Wan2.1/blob/main/LICENSE.txt"


def hunyuan_image_graph(prompt, **generation):
    from .i2v_probe import CONDITION_FILE

    generation.setdefault("steps", 12)
    if generation["steps"] not in (8, 12):
        raise ValueError("Hunyuan画像動画は8または12ステップに対応します。")
    graph = _hunyuan_base(HUNYUAN_I2V, prompt, **generation)
    graph["4"]["inputs"]["shift"] = 7.0
    graph["11"] = {"class_type": "LoadImage", "inputs": {"image": CONDITION_FILE}}
    vision_name = BACKENDS[HUNYUAN_I2V].files[-1].path.rsplit("/", 1)[1]
    graph["13"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": vision_name}}
    graph["14"] = {"class_type": "CLIPVisionEncode", "inputs": {
        "clip_vision": ["13", 0], "image": ["11", 0], "crop": "center"}}
    graph["7"]["class_type"] = "HunyuanVideo15ImageToVideo"
    graph["7"]["inputs"].update(positive=["5", 0], negative=["6", 0], vae=["3", 0],
                                  start_image=["11", 0], clip_vision_output=["14", 0])
    graph["8"]["inputs"].update(positive=["7", 0], negative=["7", 1], latent_image=["7", 2], cfg=1.0)
    return graph
