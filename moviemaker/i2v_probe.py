"""Original-size Wan TI2V reference conditioning for the experimental worker."""
from .comfy_video import workflow
from .frames import Frame, pad_original

CONDITION_FILE = "condition.png"
MIN_DIMENSION = 192
MAX_DIMENSION = 832


def image_conditioning_plan(prompt: str, frame: Frame, *, minimum=(192, 192), model_id=None, **generation):
    """Return original-size RGB on a padded canvas, plus the separate I2V graph.

    The caller would write the returned frame to CONDITION_FILE inside its
    private ComfyUI input dir before running the graph. This function does not
    write files, start ComfyUI, download weights, or run a model.
    """
    if not isinstance(frame, Frame) or any(type(axis) is not int or axis < 1
                                           for axis in (frame.width, frame.height)):
        raise ValueError("元絵には有効なRGB画像を指定してください。")
    if len(minimum) != 2 or any(type(axis) is not int or axis < MIN_DIMENSION for axis in minimum):
        raise ValueError("画像の出力幅・高さの下限は192以上の整数にしてください。")
    width, height = (
        ((max(original, least) + 31) // 32) * 32
        for original, least in zip((frame.width, frame.height), minimum)
    )
    if width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise ValueError("元絵が対応範囲を超えています。縮小や切り抜きはしません。")
    from .video_backends import DEFAULT_BACKEND, HUNYUAN_I2V, hunyuan_image_graph

    if model_id == HUNYUAN_I2V:
        # The pinned native node bilinearly upscales/crops only if dimensions differ.
        # Sending this exact-size RGB canvas keeps the VAE input's original pixels.
        return pad_original(frame, width, height, edge=True), hunyuan_image_graph(
            prompt, width=width, height=height, **generation)
    if model_id not in (None, DEFAULT_BACKEND):
        raise ValueError("選択した動画モデルでは画像入力を使用できません。")
    graph = workflow(prompt, width=width, height=height, **generation)
    graph["11"] = {"class_type": "LoadImage", "inputs": {"image": CONDITION_FILE}}
    graph["7"]["inputs"]["start_image"] = ["11", 0]
    return pad_original(frame, width, height, edge=True), graph
