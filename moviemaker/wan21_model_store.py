"""Pinned Wan 2.1 T2V 1.3B Diffusers download; separate from Comfy assets."""
from dataclasses import dataclass
from pathlib import Path
import stat

from . import video_model_store as store

REPOSITORY = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
REVISION = "0fad780a534b6463e45facd96134c9f345acfa5b"


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str


_FILES = (
    _Artifact("model_index.json", 400, "b8b28e022329acf975e027579a1d2dc3de44dba28f4c909b98a880fbf5b0de7d"),
    _Artifact("scheduler/scheduler_config.json", 751, "3fed2abbd9bbc301a74db01947198057ec5049808910dccab320925bf27bea6e"),
    _Artifact("text_encoder/config.json", 854, "4087b6192155a4643f6d29fd326c4610103130674011ef4d0a53f8bce5de967d"),
    _Artifact("text_encoder/model-00001-of-00005.safetensors", 4972389712, "c0ef3a140898e228a3520c9adec60743d2e8e5b3d229651bb37f1a3921919f99"),
    _Artifact("text_encoder/model-00002-of-00005.safetensors", 4899225672, "481c7b2b39771c44df6dd8d13ee12ed072d731b4a650bd092885d4d52db229ad"),
    _Artifact("text_encoder/model-00003-of-00005.safetensors", 4966309504, "f93148bcc04052a169e1e49bfcf6125df6cf9bf243cb9c627da75266cf8e35c3"),
    _Artifact("text_encoder/model-00004-of-00005.safetensors", 4999880704, "a451792c739c05bca4606190cc2dd16731411bac03b4cf6aacc5767321f857c9"),
    _Artifact("text_encoder/model-00005-of-00005.safetensors", 2885866152, "7e76e18d224531b8197a46231cb53daf7f2f6ca707130252becf933026ac4eea"),
    _Artifact("text_encoder/model.safetensors.index.json", 22476, "8af791f24a6447aa30c95786f40adf23d3c9df97470d2f36159c8f1113f120b4"),
    _Artifact("tokenizer/special_tokens_map.json", 7079, "456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270"),
    _Artifact("tokenizer/spiece.model", 4548313, "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458"),
    _Artifact("tokenizer/tokenizer.json", 16837459, "20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef"),
    _Artifact("tokenizer/tokenizer_config.json", 61758, "1d8d2a216bf8e70ac15b7ddcea566c4dd0433c024b39a58ca5e4c66bd78defbd"),
    _Artifact("transformer/config.json", 465, "0b093fa072e9ff28763febe9b964ee582f566733a6d6709deb9dfba1bde16b81"),
    _Artifact("transformer/diffusion_pytorch_model-00001-of-00002.safetensors", 4998781576, "6d011927dbd2cc8afe53d57abab04a8fd86f615d83324770d985fb058ece3a24"),
    _Artifact("transformer/diffusion_pytorch_model-00002-of-00002.safetensors", 677289072, "b92ec2309b1f239af6f746431815a881afcc938abb26a4f08d9a2fd6c892f872"),
    _Artifact("transformer/diffusion_pytorch_model.safetensors.index.json", 73296, "dcbcf3497134a3f50557ff069dd7d2c84b5c4d8c5932472f6bdb780fb4016589"),
    _Artifact("vae/config.json", 724, "f0c1cc1d7decb5badc384f54691746a27a9aeff49f7ebca974e583389342d527"),
    _Artifact("vae/diffusion_pytorch_model.safetensors", 507591892, "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793"),
)
TOTAL_BYTES = sum(item.size for item in _FILES)


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return (Path(raw).expanduser().resolve()
            / "moviemaker-video" / "Wan-AI--Wan2.1-T2V-1.3B-Diffusers" / REVISION)


def _open(artifact, start=0):
    return store._request_stream(artifact, start=start, repository=REPOSITORY,
                                 revision=REVISION)


def download(*, confirmed_revision, cache=None, progress=None, cancel=None):
    """Called only after explicit consent; returns a path only for a verified set."""
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("公式モデルのこの版の取得を明示的に確認してください。")
    root = snapshot_root(cache)
    store._install(root, _FILES, _open, progress, cancel, resume=_open)
    return root


def verified_root(cache=None, *, cancel=None):
    """Offline; raises on incomplete sets. Call from a worker, not the UI thread."""
    root = snapshot_root(cache)
    for artifact in _FILES:
        if store._check(root, artifact, cancel).status != "verified":
            raise store.ModelStoreError(f"Wan 2.1 のファイルが揃っていません: {artifact.path}")
    return root


def require_complete(root):
    """Cheap per-job preflight. Full SHA-256 checking remains opt-in during selection."""
    for artifact in _FILES:
        try:
            info = store._location(root, artifact).lstat()
        except FileNotFoundError:
            info = None
        if (info is None or not stat.S_ISREG(info.st_mode)
                or info.st_size != artifact.size):
            raise store.ModelStoreError(f"Wan 2.1 Diffusers のファイルが不足または破損しています: {artifact.path}")
