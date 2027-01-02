"""Pinned LTX-Video Diffusers download core (not LTX-2.5)."""
from dataclasses import dataclass
from pathlib import Path

from . import video_model_store as store
from .local_video import require_pinned_reader

REPOSITORY = "Lightricks/LTX-Video-0.9.5"
REVISION = "e58e28c39631af4d1468ee57a853764e11c1d37e"


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str


_FILES = (
    _Artifact("model_index.json", 412,
              "14d1974241a29026f6dea7bb7e1f89e35b58abc25a994ce3a903f33fa75e75d8"),
    _Artifact("scheduler/scheduler_config.json", 455,
              "195c1b88aa62b95e9c96827ac04e0857334d1bb027abdf06d2ad7684d1c90cf3"),
    _Artifact("text_encoder/config.json", 786,
              "0f6c83e8eeab10c1510bcb1c991287000b6448e1cc56362b322ed72fc12e38c4"),
    _Artifact("text_encoder/model-00001-of-00004.safetensors", 4989319680,
              "7a68b2c8c080696a10109612a649bc69330991ecfea65930ccfdfbdb011f2686"),
    _Artifact("text_encoder/model-00002-of-00004.safetensors", 4999830656,
              "b8ed6556d7507e38af5b428c605fb2a6f2bdb7e80bd481308b865f7a40c551ca"),
    _Artifact("text_encoder/model-00003-of-00004.safetensors", 4865612720,
              "c831635f83041f83faf0024b39c6ecb21b45d70dd38a63ea5bac6c7c6e5e558c"),
    _Artifact("text_encoder/model-00004-of-00004.safetensors", 4194506688,
              "02a5f2d69205be92ad48fe5d712d38c2ff55627969116aeffc58bd75a28da468"),
    _Artifact("text_encoder/model.safetensors.index.json", 19886,
              "a545bb25dc0f423d84be7b577311bba8bb7c6931f1eefcea65fc8b0a61a60a76"),
    _Artifact("tokenizer/added_tokens.json", 2593,
              "ea5a91a3234f66ea642c8e672d67f0f493759a9bee6910ae304ea9b9492118b5"),
    _Artifact("tokenizer/special_tokens_map.json", 2543,
              "7a1985a994c41886db38c719d2a3d2f40606663cc19d7c5d6a85d349320e06d2"),
    _Artifact("tokenizer/spiece.model", 791656,
              "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"),
    _Artifact("tokenizer/tokenizer_config.json", 20648,
              "1b34a8ab54163b0702e2de51171caaf55c20d30168fb960c791175f397c2dd43"),
    _Artifact("transformer/config.json", 500,
              "ce265f6df6494b12121082ce148b2c580f8840921614768fdc1fc921a29685a2"),
    _Artifact("transformer/diffusion_pytorch_model.safetensors", 3846852608,
              "b4ccc1b4c4e85ba6881072ed3f26c8d94fe046fe99b2df7c462ce421abfe331f"),
    _Artifact("vae/config.json", 1251,
              "fdf9d40b5a5d0ca3b1379a6d3f1753fb8627dee4927bb98e5ebadd14e4a3e4cb"),
    _Artifact("vae/diffusion_pytorch_model.safetensors", 2493855612,
              "7eb65b16cf8ddfd70ccb1c541384ae49ffd6639d754c6b713a11cb72d097233f"),
)
TOTAL_BYTES = sum(item.size for item in _FILES)


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return store.settled(Path(raw).expanduser().resolve()
                         / "moviemaker-video" / "Lightricks--LTX-Video-0.9.5" / REVISION, _FILES)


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
            raise store.ModelStoreError(f"LTX-Video のファイルが揃っていません: {artifact.path}")
    store._cancelled(cancel)
    require_pinned_reader(root, _FILES)
    return root


def require_complete(root):
    """Cheap per-job preflight. Full SHA-256 checking remains opt-in during selection."""
    store.require_sizes(root, _FILES, "LTX-Video 0.9.5")
