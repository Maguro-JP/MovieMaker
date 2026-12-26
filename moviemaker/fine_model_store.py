"""「きれいな絵」（AI 作画の、質の高い絵の作り方）のモデルの、版を固定したファイルの一覧と取得。

描く部品、文を読む部品、絵に戻す部品は、配布元が分かれている。どれも配布元の公開の物をそのまま取得し、1 つの保存先に並べる。
作成の処理（fine_picture.py）が読むのは、ここに並べたファイルだけ。許諾は、どれも Apache License 2.0。
"""
from dataclasses import dataclass, replace
import os
from pathlib import Path

from . import fine_picture
from . import video_model_store as store

REPOSITORY = "ChenDY/NitroFusion2"
REVISION = "31614c6fc9ef01ebb74d5ca99b830b277d876b02"
_READER = "Qwen/Qwen3-4B-GGUF", "bc640142c66e1fdd12af0bd68f40445458f3869b"
_BASE = "Tongyi-MAI/Z-Image-Turbo", "f332072aa78be7aecdf3ee76d5c247082da564a6"

KEY = "MOVIEMAKER_FINE"  # 作成の処理に、保存先を渡す環境変数
# 主記憶 8 GB の PC。画面の表示に使う分などを引くと、Windows が答える値は 8 GB より小さい。
# 使える主記憶を 3 GB に絞っても、絞らないときと同じ絵が、同じ時間で描けた（docs/decisions.md）
MIN_MEMORY = 6_500_000_000


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str
    name: str  # 配布元での場所
    source: tuple = (REPOSITORY, REVISION)


# 固定した版の配布元の一覧から写した、大きさと照合の値
_FILES = (
    _Artifact(fine_picture.SCREEN_SHAPE, 805, "e80af1e64a71883a9d10c3159d2e493e5934508da57852f6a180ae6ae63b14bd", "vae/config.json", _BASE),
    _Artifact(fine_picture.WORDS, 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4", "tokenizer/tokenizer.json", _BASE),
    _Artifact(fine_picture.SCREEN, 167666902, "f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3",
              "vae/diffusion_pytorch_model.safetensors", _BASE),
    _Artifact(fine_picture.STEADY, 381553336, "22658dff2284c343cbd2a6f02abb8373472611c3d5d657bf30f20db992d35693", "nf2-dedistill-lora.safetensors"),
    _Artifact(fine_picture.READER, 2497280256, "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5", "Qwen3-4B-Q4_K_M.gguf", _READER),
    _Artifact(fine_picture.PAINTER, 4585244736, "992c1cd5f20d6fcfc65deaecdcb862bfb09e6fea0179b407007d3ae99b5b2893", "nf2-Q4_0.gguf"),
)
TOTAL_BYTES = sum(item.size for item in _FILES)


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return store.settled(Path(raw).expanduser().resolve()
                         / "moviemaker-video" / "ChenDY--NitroFusion2" / REVISION, _FILES)


def _open(artifact, start=0):
    repository, revision = artifact.source
    return store._request_stream(replace(artifact, path=artifact.name), start=start, repository=repository, revision=revision)


def download(*, confirmed_revision, cache=None, progress=None, cancel=None):
    """同意をもらったあとにだけ呼ぶ。全部を照合できたときだけ、場所を返す。"""
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("公式モデルのこの版の取得を明示的に確認してください。")
    root = snapshot_root(cache)
    store._install(root, _FILES, _open, progress, cancel, resume=_open)
    return snapshot_root(cache)  # 書けない保存先では、代わりの場所に入っている


def total_memory():
    """この PC の主記憶のバイト数。分からなければ None。"""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in ("total", "free", "page", "page_free", "virtual", "virtual_free", "extra")]
            status = Status(length=ctypes.sizeof(Status))
            return status.total if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        return None


def unfit_reason():
    """この PC では「きれいな絵」を出さない理由を、画面に出せる文で返す。使えるなら空。"""
    have = total_memory()
    if have is not None and have < MIN_MEMORY:
        return (f"「きれいな絵」には、メモリーが 8 GB 以上ある PC が要ります（この PC は約 {have / 2 ** 30:.0f} GB）。"
                "AI 作画は、これまでの絵のモデルで作れます。")
    return ""


def ready(cache):
    """取得済みで、この PC で使えるか。"""
    try:
        return not unfit_reason() and store.files_present(snapshot_root(cache), _FILES)
    except store.ModelStoreError:
        return False


def configure_worker(env, cache):
    """使えるときだけ、作成の処理に保存先を渡す。渡さないときは、作成の処理が、これまでの絵のモデルで描く。"""
    if not env.get(KEY) and ready(cache):
        env[KEY] = str(snapshot_root(cache))
