"""Opt-in pinned Japanese-to-English assets for the local MovieMaker worker."""
from dataclasses import dataclass
from pathlib import Path
import re

from . import video_model_store as store
from .model_paths import hub_folder

REPOSITORY = 'Xenova/opus-mt-ja-en'
REVISION = '1a906cfaaf7c8f4193f67f5885c082aa6dbd9d16'


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str


# Xenova's SentencePiece blobs are byte-identical to Helsinki's; their
# vocab JSON decodes to the same 60,716 token-to-ID mappings.
_VOCAB = (
    _Artifact('source.spm', 781853, 'd0b5c3b10b5959f056ff2c86e2f2356129242ff1fc72d3a4a34d6a8c0eee4e57'),
    _Artifact('target.spm', 801883, '35d89c704e270d441fade716a3931d49c43179400682edcca7f180694982a2f6'),
    _Artifact('vocab.json', 1622775, 'a1667b43d021e09c76f385101bd473f20b5691a12cdca7dda43e4a8daff20021'),
)
# 量子化なしの重み。量子化版は語を取り違えやすく、指示と違う絵になっていたため替えた。
_FILES = (
    _Artifact('onnx/encoder_model.onnx', 201162540, '3aa28e0b0be8af4ea7d32af72ee8d54ba2cb8ac3ac46ab665e46c8d997d9f980'),
    _Artifact('onnx/decoder_model.onnx', 226810849, 'f6017fbc801d078184c2e5608cab2a99c660fbb383ac48e232421b506c4ec0f1'),
) + _VOCAB
# 以前の版が取得した量子化版。取得済みの人が、取り直すまでそのまま使えるように残す。
_LEGACY_FILES = (
    _Artifact('onnx/encoder_model_quantized.onnx', 50705822, '345262b16bcdda1468b0f3380c112b7ce79f731176b4b1d21f6edd5b2ae0d25c'),
    _Artifact('onnx/decoder_model_quantized.onnx', 57631042, 'ec639efdbb8dd9a5c458ab3aeeaee34402b21200eb9c24a95a32a16f0bb22d66'),
) + _VOCAB
TOTAL_BYTES = sum(artifact.size for artifact in _FILES)


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return (Path(raw).expanduser().resolve()
            / "moviemaker-video" / "Xenova--opus-mt-ja-en" / REVISION)


def _open(artifact, start=0):
    return store._request_stream(artifact, start=start, repository=REPOSITORY,
                                 revision=REVISION)


def download(*, confirmed_revision, cache=None, progress=None, cancel=None):
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("翻訳モデルのこの版の取得を明示的に確認してください。")
    root = snapshot_root(cache)
    store._install(root, _FILES, _open, progress, cancel, resume=_open)
    return root


def verified_root(cache=None, *, cancel=None):
    """Offline and full hash check. Call from a worker, not the UI thread."""
    root = snapshot_root(cache)
    missing = None
    for files in (_FILES, _LEGACY_FILES):
        for artifact in files:
            if store._check(root, artifact, cancel).status != "verified":
                missing = missing or artifact.path
                break
        else:
            return root
    raise store.ModelStoreError(f"翻訳モデルのファイルが不足または破損しています: {missing}")


def _required_root(cache, config, cancelled, check):
    """使うと決まっている翻訳モデルの場所。壊れていれば、取り直せる形にして、次にすることを伝えて止める。"""
    try:
        return verified_root(cache, cancel=cancelled)
    except store.ModelDownloadCancelled:
        raise
    except store.ModelStoreError as exc:
        from .model_repair import AGAIN, repair
        text = repair({"prompt": config["prompt"]}, {"MOVIEMAKER_TRANSLATOR": str(snapshot_root(cache))}, check)
        raise store.ModelStoreError(text or f"{exc}。{AGAIN}") from exc


def _use_fetched(env, cache, check):
    """版の印の無い作り方でも、アプリで取得した物がそろっていれば使わせる。無ければ、今までどおりの取得に任せる。"""
    if env.get("MOVIEMAKER_TRANSLATOR"):
        return
    raw = cache if cache is not None else hub_folder()
    if not store.files_present(snapshot_root(raw), _FILES):
        return
    def cancelled():
        check()
        return False
    try:
        env["MOVIEMAKER_TRANSLATOR"] = str(verified_root(raw, cancel=cancelled))
    except store.ModelDownloadCancelled:
        raise
    except store.ModelStoreError:
        return


def configure_worker(config, env, cache=None, *, check=lambda: None):
    """Honor an explicit translation folder; use a verified optional pack otherwise."""
    if not re.search(r"[ぁ-ヿ一-鿿]", config.get("prompt", "")):
        return
    if not config.get("model_profile"):
        if config.get("engine") in ("turbo", "drawing", "wan", "wan22", "vace", "vace_cpu") and not config.get("model_path"):
            _use_fetched(env, cache, check)
        return
    env["MOVIEMAKER_TRANSLATOR_LOCAL_ONLY"] = "1"
    if env.get("MOVIEMAKER_TRANSLATOR"):
        return
    def cancelled():
        check()
        return False
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw:
        root = snapshot_root(raw)
        if root.exists() or root.is_symlink():
            env["MOVIEMAKER_TRANSLATOR"] = str(_required_root(raw, config, cancelled, check))
            return
    # The selected video model may still live under the previous model folder.
    # Use a pack beside it only when every file verifies; otherwise keep the
    # worker's usual guidance message.
    video = config.get("model_path")
    if not video:
        return
    parents = Path(video).expanduser().resolve().parents
    if len(parents) < 3:
        return
    old = parents[2]
    if raw and old == Path(raw).expanduser().resolve():
        return
    try:
        env["MOVIEMAKER_TRANSLATOR"] = str(verified_root(old, cancel=cancelled))
    except store.ModelDownloadCancelled:
        raise
    except store.ModelStoreError:
        return
