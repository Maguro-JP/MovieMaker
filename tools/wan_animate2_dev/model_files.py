"""Dev: pinned Wan Animate 2 template weights. No inference or UI registration."""
from pathlib import Path

from moviemaker import video_model_store as store

REPOSITORY = "Comfy-Org/Wan-Animate-2"
REVISION = "e7181fe1896b7f2ce34120d1a3663413548240d7"
TEMPLATE_REVISION = "eabca39e45ea28b45ebba760e0d39aad3433acfb"
FILES = (
    store.ModelFile('diffusion_models/wan_animate_2_int8_convrot.safetensors',
                    16_653_175_528, '0580ecdd65e47e97c30df9670d13a6c4a131d26de5a1faf2ccc78392d5167584'),
    store.ModelFile('loras/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors',
                    738_005_744, '85c4a61c30e0497aa44b91d93a893b624708461a56fe5485183b28fa07e2dfb3'),
    store.ModelFile('text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors',
                    6_735_906_897, 'c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68'),
    store.ModelFile('clip_vision/clip_vision_h.safetensors',
                    1_264_219_396, '64a7ef761bfccbadbaa3da77366aac4185a6c58fa5de5f589b42a65bcc21f161'),
    store.ModelFile('vae/Wan2_1_VAE_bf16.safetensors',
                    253_806_278, '1ab9a32cc2c740f6e39d80d367ce5dcc28db8c71b79b28670546b8973e9d75f9'),
)
TOTAL_BYTES = sum(artifact.size for artifact in FILES)


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return Path(raw).expanduser().resolve() / "moviemaker-video" / "Comfy-Org--Wan-Animate-2" / REVISION


def _open(artifact, start=0):
    return store._request_stream(artifact, start=start, repository=REPOSITORY, revision=REVISION)


def download(*, confirmed_revision, cache=None, progress=None, cancel=None):
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("Wan Animate 2 のこの版の取得を明示的に確認してください。")
    root = snapshot_root(cache)
    store._install(root, FILES, _open, progress, cancel, resume=_open)
    return root


def verify(cache=None, *, cancel=None):
    """Offline, full-size and SHA-256 checks, without writing any files."""
    root = snapshot_root(cache)
    return tuple(store._check(root, item, cancel) for item in FILES)
