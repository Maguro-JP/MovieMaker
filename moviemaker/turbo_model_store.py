"""SD-Turbo（AI 作画）の、版を固定したファイルの一覧と取得。

作成の処理（generate_ai.turbo_model）が読むファイルだけを並べる。作成の前に、大きさを見せて同意をもらい、
途中で止めても続きから取れるようにするため、動画モデルと同じ取得の仕組みを使う。
"""
from dataclasses import dataclass
import os
from pathlib import Path

from . import video_model_store as store

REPOSITORY = "stabilityai/sd-turbo"
REVISION = "b261bac6fd2cf515557d5d0707481eafa0485ec2"


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str


# 固定した版の配布元の一覧から写した大きさと照合の値
_FILES = (
    _Artifact("model_index.json", 616, "679fe7c2a03a419a046f4330bb2e32570d96e7a6da51b7df147d4a87bc7f775c"),
    _Artifact("scheduler/scheduler_config.json", 553, "5599066c725fc2747a201fa3165ad7c8c3de3be629ce325451752e8f94c0d1ae"),
    _Artifact("tokenizer/vocab.json", 1059962, "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
    _Artifact("tokenizer/merges.txt", 524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    _Artifact("tokenizer/tokenizer_config.json", 855, "516314ccab66918d7cb647480ac27abd3520d14e1e5825aac99f50c851c16071"),
    _Artifact("tokenizer/special_tokens_map.json", 574, "c2d0fb8b86ad86b1f46134d4a5f93fd1e688c932a78efc8d149087c33a53ad06"),
    _Artifact("text_encoder/config.json", 618, "9f6935d3d41bf8ce49b1d7ed912b29e770649d1aa3f3972215284f9397cd97d2"),
    _Artifact("unet/config.json", 1867, "ca09d494527ebe13343006e22b4468d45bf12aa34e76cf03639b6dbba1fb5c6d"),
    _Artifact("vae/config.json", 655, "699a58ef7ecf3bffa201a507a3eaa3eed7efabab457ac547bf82df798b52a9be"),
    _Artifact("text_encoder/model.fp16.safetensors", 680820392, "bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f"),
    _Artifact("unet/diffusion_pytorch_model.fp16.safetensors", 1731904736, "40ec400881e27d1376c7c95c5bd495f407b33756e80eb6365e301c33a07af6e5"),
    _Artifact("vae/diffusion_pytorch_model.fp16.safetensors", 167335342, "3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a"),
)
TOTAL_BYTES = sum(item.size for item in _FILES)


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return store.settled(Path(raw).expanduser().resolve()
                         / "moviemaker-video" / "stabilityai--sd-turbo" / REVISION, _FILES)


def _open(artifact, start=0):
    return store._request_stream(artifact, start=start, repository=REPOSITORY, revision=REVISION)


def download(*, confirmed_revision, cache=None, progress=None, cancel=None):
    """同意をもらったあとにだけ呼ぶ。全部を照合できたときだけ、場所を返す。"""
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("公式モデルのこの版の取得を明示的に確認してください。")
    root = snapshot_root(cache)
    store._install(root, _FILES, _open, progress, cancel, resume=_open)
    return snapshot_root(cache)  # 書けない保存先では、代わりの場所に入っている


def configure_worker(config, env, cache):
    """同梱の物が無く、取得済みなら、作成の処理にその場所を使わせる（もう一度取りに行かせない）。"""
    if config.get("engine") not in ("turbo", "drawing") or env.get("MOVIEMAKER_TURBO"):
        return
    root = snapshot_root(cache)
    if store.files_present(root, _FILES):
        env["MOVIEMAKER_TURBO"] = str(root)
