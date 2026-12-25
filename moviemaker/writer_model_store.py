"""脚本と相談に使う文章モデル（Qwen3 0.6B）の、版を固定したファイルの一覧と取得。

相談と短編の脚本は、別々の処理で動く。置き場がそろっていないと、同じ物を 2 回取得することになるので、
取得済みの場所をここで 1 つに決めて、両方の処理に渡す。
"""
from dataclasses import dataclass
import os
from pathlib import Path

from . import chat_worker
from . import video_model_store as store
from .model_repair import usable

REPOSITORY = chat_worker.DEFAULT_WRITER
REVISION = chat_worker.DEFAULT_REVISION


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str


# 固定した版の配布元の一覧から写した照合の値。大きさは、作業の処理が持つ一覧と同じ物を使う
_HASHES = {
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
}
_FILES = tuple(_Artifact(path, size, _HASHES[path]) for path, size in chat_worker.DEFAULT_FILES.items())
TOTAL_BYTES = sum(item.size for item in _FILES)


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return store.settled(Path(raw).expanduser().resolve()
                         / "moviemaker-video" / "Qwen--Qwen3-0.6B" / REVISION, _FILES)


def _open(artifact, start=0):
    return store._request_stream(artifact, start=start, repository=REPOSITORY, revision=REVISION)


def download(*, confirmed_revision, cache=None, progress=None, cancel=None):
    """同意をもらったあとにだけ呼ぶ。全部を照合できたときだけ、場所を返す。"""
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("公式モデルのこの版の取得を明示的に確認してください。")
    root = snapshot_root(cache)
    store._install(root, _FILES, _open, progress, cancel, resume=_open)
    return snapshot_root(cache)  # 書けない保存先では、代わりの場所に入っている


def _whole(folder):
    return all(usable(folder / item.path, item.size) for item in _FILES)


def fetched_root():
    """取得済みの場所。まだなら None。処理が前に自分で取得した物（相談と脚本で置き場が違う）も数える。"""
    from .model_paths import hub_folder
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    standard = Path(os.environ.get("HF_HUB_CACHE") or Path(home) / "hub")
    name = Path("models--" + REPOSITORY.replace("/", "--")) / "snapshots" / REVISION
    for folder in (snapshot_root(hub_folder()), hub_folder() / name, standard / name):
        if _whole(folder):
            return folder
    return None


def worker_folder():
    """作業の処理に渡す場所。自分でモデルを指定しているときと、まだ取得していないときは空。"""
    if os.environ.get("MOVIEMAKER_WRITER"):
        return ""
    return str(fetched_root() or "")
