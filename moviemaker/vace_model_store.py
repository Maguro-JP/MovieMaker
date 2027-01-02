"""Pinned GPU Chat Wan VACE 1.3B downloader."""
from dataclasses import dataclass
from pathlib import Path

from . import video_model_store as store
from .local_video import require_pinned_reader

REPOSITORY = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
REVISION = "ec4d2cb062b548996b179d493fdd05340de702a1"


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str


_FILES = (
    _Artifact("model_index.json", 408, "078a0c056f61edae212c2e7e78fcb061e48a9bc886c08fb245bf5e165e371ea2"),
    _Artifact("scheduler/scheduler_config.json", 751, "070dc020808eec985634b83015c1596425c264d8fa80afe22aa1e02e9e903e6c"),
    _Artifact("text_encoder/config.json", 850, "6de5b5703cea483f528659de1e9f3b81955833a027b2a785d3c0f17dc07a938c"),
    _Artifact("text_encoder/model-00001-of-00003.safetensors", 4935812536, "a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58"),
    _Artifact("text_encoder/model-00002-of-00003.safetensors", 4983103192, "d57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7"),
    _Artifact("text_encoder/model-00003-of-00003.safetensors", 1442935480, "0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f"),
    _Artifact("text_encoder/model.safetensors.index.json", 22476, "31c4c7bcce679eaa0dd4667462394ddb013dc2f748e0bffc893dc9146a320dab"),
    _Artifact("tokenizer/special_tokens_map.json", 7079, "456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270"),
    _Artifact("tokenizer/spiece.model", 4548313, "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458"),
    _Artifact("tokenizer/tokenizer.json", 16837459, "20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef"),
    _Artifact("tokenizer/tokenizer_config.json", 61786, "89bef11d01c80a229079666dd470d536aba87b8eaa00b51cc481ba625be59269"),
    _Artifact("transformer/config.json", 662, "58a07adcbe6ae67624d66918ca2ba65615f931c4a26d8f384ae8ac1e68de0608"),
    _Artifact("transformer/diffusion_pytorch_model-00001-of-00002.safetensors", 4999964504, "192804a4e10b5bb0a13f5c224bc4ec9707b3b8cc0def8eea005dbce7c9d6752a"),
    _Artifact("transformer/diffusion_pytorch_model-00002-of-00002.safetensors", 2146103400, "dadaf1d5e9ccf826e2c497aa9fc2756a044f606d0aa919e5405a734a121bcf7e"),
    _Artifact("transformer/diffusion_pytorch_model.safetensors.index.json", 114130, "2ed4b491e7a7f3e8185526d5d9a259944871a122a1eec86808bac9194a965d83"),
    _Artifact("vae/config.json", 724, "7a3afcf422b9a9d63e0b6ca7e0d3b5193220a61f5b203bb8417900bc090705e8"),
    _Artifact("vae/diffusion_pytorch_model.safetensors", 507591892, "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793"),
)
TOTAL_BYTES = sum(item.size for item in _FILES)


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return store.settled(Path(raw).expanduser().resolve()
                         / "moviemaker-video" / "Wan-AI--Wan2.1-VACE-1.3B-diffusers" / REVISION, _FILES)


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
            raise store.ModelStoreError(f"Wan VACE 1.3B のファイルが揃っていません: {artifact.path}")
    store._cancelled(cancel)
    require_pinned_reader(root, _FILES)
    return root


def require_complete(root):
    """Cheap per-job preflight. Full SHA-256 checking remains opt-in during selection."""
    store.require_sizes(root, _FILES, "Wan VACE 1.3B Diffusers")
