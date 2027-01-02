"""Pinned Wan 2.2 TI2V 5B Diffusers download; separate from Comfy assets."""
from dataclasses import dataclass
from pathlib import Path

from . import video_model_store as store
from .local_video import require_pinned_reader

REPOSITORY = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
REVISION = "b8fff7315c768468a5333511427288870b2e9635"


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str


_FILES = (
    _Artifact("model_index.json", 499, "6a72faeb564b0e894aea8fc4ef27241106eb739e8584e869b61589a65473add7"),
    _Artifact("scheduler/scheduler_config.json", 820, "571a3eed68bcd943a61b9fea8efa9e141472216ada59f928c8b5128ce24b32e0"),
    _Artifact("text_encoder/config.json", 855, "a2bcb24699f6c009a2427432bdd483ef8b2b42a712abc9503759cdc77d171f07"),
    _Artifact("text_encoder/model-00001-of-00003.safetensors", 4935812536, "a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58"),
    _Artifact("text_encoder/model-00002-of-00003.safetensors", 4983103192, "d57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7"),
    _Artifact("text_encoder/model-00003-of-00003.safetensors", 1442935480, "0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f"),
    _Artifact("text_encoder/model.safetensors.index.json", 22476, "31c4c7bcce679eaa0dd4667462394ddb013dc2f748e0bffc893dc9146a320dab"),
    _Artifact("tokenizer/special_tokens_map.json", 7079, "456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270"),
    _Artifact("tokenizer/spiece.model", 4548313, "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458"),
    _Artifact("tokenizer/tokenizer.json", 16837459, "20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef"),
    _Artifact("tokenizer/tokenizer_config.json", 61758, "1d8d2a216bf8e70ac15b7ddcea566c4dd0433c024b39a58ca5e4c66bd78defbd"),
    _Artifact("transformer/config.json", 495, "dc00d9866e72cf77db6b531aaa33be4dc7148fef9338442bd0ae9181f7075e9b"),
    _Artifact("transformer/diffusion_pytorch_model-00001-of-00005.safetensors", 4978254344, "511bec832a201caa410d09c5ce7dbbf8ad2708c345d82038f684fc74cce982be"),
    _Artifact("transformer/diffusion_pytorch_model-00002-of-00005.safetensors", 4846784976, "7c42724912b1911429125dc50c0e9a49ccbada5a601b657d4ed2e15e7597c193"),
    _Artifact("transformer/diffusion_pytorch_model-00003-of-00005.safetensors", 4972658392, "e9c3d0c76de786566382f8258101fea973ae37681c6e9fe0e5fe1fb93b806424"),
    _Artifact("transformer/diffusion_pytorch_model-00004-of-00005.safetensors", 4846785080, "a331121771790939678db6f585553fd5184609f7d02593c699a4d241b0d834c5"),
    _Artifact("transformer/diffusion_pytorch_model-00005-of-00005.safetensors", 354751840, "78b655685c47efdb2349f36826bb101264e9f212a16325d584aeb5f53c88e719"),
    _Artifact("transformer/diffusion_pytorch_model.safetensors.index.json", 73297, "d6c1f72d86fbddef8fb5ef1c03f5b56b2bfdb6ae58032db98c6019fd1dae9021"),
    _Artifact("vae/config.json", 1701, "d996c340fe9a7df5d7371f76a7d8d6956f6c98256080074d8434fa5eeac11360"),
    _Artifact("vae/diffusion_pytorch_model.safetensors", 2818777808, "62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b"),
)
TOTAL_BYTES = sum(item.size for item in _FILES)


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return store.settled(Path(raw).expanduser().resolve()
                         / "moviemaker-video" / "Wan-AI--Wan2.2-TI2V-5B-Diffusers" / REVISION, _FILES)


def _open(artifact, start=0):
    return store._request_stream(artifact, start=start, repository=REPOSITORY,
                                 revision=REVISION)


def download(*, confirmed_revision, cache=None, progress=None, cancel=None):
    """Called only after explicit consent; returns a path only for a verified set."""
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("公式モデルのこの版の取得を明示的に確認してください。")
    root = snapshot_root(cache)
    store._cancelled(cancel)
    require_pinned_reader(root, _FILES)
    store._install(root, _FILES, _open, progress, cancel, resume=_open)
    root = snapshot_root(cache)  # 書けない保存先では、代わりの場所に入っている
    store._cancelled(cancel)
    require_pinned_reader(root, _FILES)
    return root


def verified_root(cache=None, *, cancel=None):
    """Offline; raises on incomplete sets. Call from a worker, not the UI thread."""
    root = snapshot_root(cache)
    store._cancelled(cancel)
    require_pinned_reader(root, _FILES)
    for artifact in _FILES:
        if store._check(root, artifact, cancel).status != "verified":
            raise store.ModelStoreError(f"Wan 2.2 のファイルが揃っていません: {artifact.path}")
    store._cancelled(cancel)
    require_pinned_reader(root, _FILES)
    return root


def require_complete(root):
    """Cheap per-job preflight. Full SHA-256 checking remains opt-in during selection."""
    store.require_sizes(root, _FILES, "Wan 2.2 Diffusers")
