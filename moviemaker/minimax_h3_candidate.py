"""Local MiniMax H3 FL2VA candidate; no hosted Context-IR, upscaler or partner node."""
from .frames import Frame, pad_original
from .video_model_store import ModelFile, ModelManifest

MINIMAX_H3_LOCAL = "minimax-h3-local-fl2va"
MINIMAX_H3_TEXT = "minimax-h3-local-t2v"
TEXT_SIZE = (640, 640)
MINIMAX_H3_TERMS = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"
MINIMAX_H3_MANIFEST = ModelManifest(
    "Comfy-Org/MiniMax-H3", "4b53a35191437de05370da548e59aeabe2a5a09a", (
        ModelFile("diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                  20970379616, "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"),
        ModelFile("text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                  15687142551, "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"),
        ModelFile("vae/minimax_h3_video_vae_int8_convrot.safetensors",
                  2811065184, "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e"),
        ModelFile("vae/minimax_h3_audio_vae_fp32.safetensors",
                  605254808, "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
    ))
VIDEO_FPS = 24
VIDEO_FRAMES = 124  # Native 17k+5 grid; roughly 5.17 seconds.
MAX_SIDE = 1344
MAX_AREA = 768 * 1344

def image_plan(prompt, source, *, seed=7, minimum=(640, 640)):
    """Return private RGB input pixels and a local API graph, without executing it."""
    if not isinstance(source, Frame) or min(source.width, source.height) < 1:
        raise ValueError("元絵には有効なRGB画像を指定してください。")
    if len(minimum) != 2 or any(type(v) is not int or v < 32 for v in minimum):
        raise ValueError("動画の幅と高さが範囲外です。")
    width, height = (
        ((max(axis, least) + 31) // 32) * 32
        for axis, least in zip((source.width, source.height), minimum)
    )
    if max(width, height) > MAX_SIDE or width * height > MAX_AREA:
        raise ValueError("元絵は縮小・切り抜きしません。動画の対応範囲を超えています。")
    # Native MiniMaxH3ImageToVideo stretches first_frame to the requested geometry.
    # Staging this already correctly sized image makes that transform an identity.
    condition = pad_original(source, width, height, edge=True)
    return condition, _graph(prompt, width, height, seed, with_image=True)


def text_plan(prompt, *, seed=7, width=TEXT_SIZE[0], height=TEXT_SIZE[1],
              frames=VIDEO_FRAMES, fps=VIDEO_FPS, steps=20):
    """Native FL2VA without either keyframe; this selects the local t2va task."""
    requested = (width, height, frames, fps, steps)
    if any(type(v) is not int for v in requested) or requested != (*TEXT_SIZE, VIDEO_FRAMES, VIDEO_FPS, 20):
        raise ValueError("MiniMax H3の文章動画は固定の検証用設定のみ対応しています。")
    return _graph(prompt, width, height, seed, with_image=False)


def _graph(prompt, width, height, seed, *, with_image):
    from .comfy_video import OUTPUT_NODE
    from .i2v_probe import CONDITION_FILE

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("動画の指示を入力してください。")
    if type(seed) is not int or not 0 <= seed < (1 << 64):
        raise ValueError("生成シードが範囲外です。")
    unet, clip, video_vae, audio_vae = (p.path.rsplit("/", 1)[1] for p in MINIMAX_H3_MANIFEST.files)
    g = {}
    def add(i, typ, **inputs):
        g[str(i)] = {"class_type": typ, "inputs": inputs}
        return [str(i), 0]
    model = add(1, "UNETLoader", unet_name=unet, weight_dtype="default")
    encoder = add(2, "CLIPLoader", clip_name=clip, type="minimax", device="default")
    vvae = add(3, "VAELoader", vae_name=video_vae)
    avae = add(4, "VAELoader", vae_name=audio_vae)
    inputs = {"first_frame": add(11, "LoadImage", image=CONDITION_FILE)} if with_image else {}
    positive = add(7, "MiniMaxH3ImageToVideo", clip=encoder, vae=vvae, prompt=prompt,
                   width=width, height=height, length=VIDEO_FRAMES, **inputs)
    latent = ["7", 1]
    sigmas = add(5, "BasicScheduler", model=model, scheduler="simple", steps=20, denoise=1.0)
    sampler = add(6, "KSamplerSelect", sampler_name="res_multistep")
    sampled = add(8, "SamplerCustomAdvanced", noise=add(13, "RandomNoise", noise_seed=seed),
                  guider=add(14, "BasicGuider", model=model, conditioning=positive),
                  sampler=sampler, sigmas=sigmas, latent_image=latent)
    frames = add(9, "VAEDecode", samples=sampled, vae=vvae)
    audio = add(15, "VAEDecodeAudio", samples=sampled, vae=avae)
    video = add(10, "CreateVideo", images=frames, fps=VIDEO_FPS, audio=audio)
    add(OUTPUT_NODE, "SaveVideo", video=video, filename_prefix="MovieMaker/creation",
        format="mp4", **{"format.codec": "h264"})
    return g
