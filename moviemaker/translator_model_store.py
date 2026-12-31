"""Opt-in pinned Japanese-to-English assets for the local MovieMaker worker."""
from dataclasses import dataclass
from pathlib import Path
import re

from . import video_model_store as store
from .generate_ai import HUB_REVISIONS
from .model_paths import hub_folder
from .model_repair import AGAIN, known_broken, repair, usable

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
# 作成の処理が自分で取得する語彙は、別の配布元（Helsinki-NLP）の物。中身の意味は同じでも、vocab.json の書き方と大きさが違う
_SHARED_VOCAB = _VOCAB[:2] + (
    _Artifact('vocab.json', 1501341, '0483c9c2b3deade6d6fbfe149eccf9cd3c44c77b348232030ae2d81400d65b61'),
)
# 量子化なしの重みを、半分の大きさ（16 ビット）で持つ物。訳は下の _FULL_FILES と同じで、取得する量だけが半分になる。
_FILES = (
    _Artifact('onnx/encoder_model_fp16.onnx', 100674164, '7ef42195c2f1c0bcbab5e3e88ec8f990ad52c2e21ead8537491a8c92f5f7aad2'),
    _Artifact('onnx/decoder_model_fp16.onnx', 113530154, 'd4061991c0d9614a9db72412be99aaaecd6ea3920bffcca01fc919b205effae9'),
) + _VOCAB
# 前の版が取得した、32 ビットの重み。取得済みの人に取り直させないために残す。
_FULL_FILES = (
    _Artifact('onnx/encoder_model.onnx', 201162540, '3aa28e0b0be8af4ea7d32af72ee8d54ba2cb8ac3ac46ab665e46c8d997d9f980'),
    _Artifact('onnx/decoder_model.onnx', 226810849, 'f6017fbc801d078184c2e5608cab2a99c660fbb383ac48e232421b506c4ec0f1'),
) + _VOCAB
# もっと前の版が取得した量子化版。語を取り違えやすく、指示と違う絵になっていた。取得済みの人が、取り直すまでそのまま使えるように残す。
_LEGACY_FILES = (
    _Artifact('onnx/encoder_model_quantized.onnx', 50705822, '345262b16bcdda1468b0f3380c112b7ce79f731176b4b1d21f6edd5b2ae0d25c'),
    _Artifact('onnx/decoder_model_quantized.onnx', 57631042, 'ec639efdbb8dd9a5c458ab3aeeaee34402b21200eb9c24a95a32a16f0bb22d66'),
) + _VOCAB
TOTAL_BYTES = sum(artifact.size for artifact in _FILES)


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    root = Path(raw).expanduser().resolve() / "moviemaker-video" / "Xenova--opus-mt-ja-en" / REVISION
    place = store.settled(root, _FILES)
    if not store.files_present(place, _FILES) and store.files_present(full := store.settled(root, _FULL_FILES), _FULL_FILES):
        return full
    return place


def wanted(root):
    """root に取得する一式。前の版で 32 ビットの物を途中まで取得していて、続きの方が少ないときは、そちらを終わらせる。"""
    return min((_FILES, _FULL_FILES), key=lambda files: store._left(root, files))


def _open(artifact, start=0):
    return store._request_stream(artifact, start=start, repository=REPOSITORY,
                                 revision=REVISION)


def download(*, confirmed_revision, cache=None, progress=None, cancel=None, files=None):
    """files は、取得する一式（_FILES か _FULL_FILES）。画面が大きさを見せた一式を渡す。省くと、残りの少ない方にする。"""
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("翻訳モデルのこの版の取得を明示的に確認してください。")
    root = snapshot_root(cache)
    store._install(root, files or wanted(root), _open, progress, cancel, resume=_open)
    return snapshot_root(cache)  # 書けない保存先では、代わりの場所に入っている


def verified_root(cache=None, *, cancel=None):
    """Offline and full hash check. Call from a worker, not the UI thread."""
    root = snapshot_root(cache)
    missing = None
    for files in (_FILES, _FULL_FILES, _LEGACY_FILES):
        for artifact in files:
            if store._check(root, artifact, cancel).status != "verified":
                missing = missing or artifact.path
                break
        else:
            return root
    raise store.ModelStoreError(f"翻訳モデルのファイルが不足または破損しています: {missing}")


def shared_places(cache, *kinds):
    """作成の処理が自分で取得する置き場と、そこで読むファイル。重みと語彙を、別の配布元から取る。

    kinds は、どの一式を見るか。省くと、今の版と前の版の、どちらで取得した物も見る。
    """
    vocab = "Helsinki-NLP/opus-mt-ja-en"
    return [(Path(cache) / ("models--" + repository.replace("/", "--")) / "snapshots" / revision, files)
            for repository, revision, files in (
                (REPOSITORY, REVISION, [item for files in kinds or (_FILES, _FULL_FILES) for item in files if item.path.startswith("onnx/")]),
                (vocab, HUB_REVISIONS[vocab], _SHARED_VOCAB))]


def shared_broken(cache=None):
    """共有の置き場の翻訳モデルに、壊れていると分かった物があるか。"""
    return any(known_broken(root / item.path) for root, files in shared_places(hub_folder() if cache is None else cache) for item in files)


def find(cache=None, model_path=""):
    """日本語の指示で使う翻訳モデルの場所。共有の置き場の物を使うときは空、そろった物がどこにも無いときは None。

    作成の前の窓が「足りない」と数えるかと、作成の処理がどれを使うかを、両方ともここで決める。別々に決めると、
    窓は取得済みとみなし、作成は止まる、という終わらない繰り返しになる。大きさだけを見て、中身は読まない。
    model_path は、アプリで取得した動画モデルの場所。前の保存先に残る翻訳モデルを、その隣から見つける。
    量子化版は語を取り違えやすいので、量子化なしの物がどこにも無いときだけ使う。
    """
    cache = hub_folder() if cache is None else cache
    root = snapshot_root(cache)
    beside = Path(model_path).expanduser().resolve().parents if model_path else ()
    old = snapshot_root(beside[2]) if len(beside) > 2 else root

    def fetched(files):
        if store.files_present(root, files):
            return root
        if old != root and store.files_present(old, files) and not any(known_broken(old / item.path) for item in files):
            return old
        return None
    if place := fetched(_FILES) or fetched(_FULL_FILES):
        return place
    if any(all(usable(shared / item.path, item.size) for shared, files in shared_places(cache, kind) for item in files)
           for kind in (_FILES, _FULL_FILES)):
        return ""
    return fetched(_LEGACY_FILES)


def configure_worker(config, env, cache=None, *, check=lambda: None, tell=lambda text: None):
    """日本語の指示のとき、作成の処理に、翻訳モデルの場所を渡す。渡す物は、中身まで照合する。

    壊れていても、ほかにそろった物があれば、それで続ける。どこにも無ければ、次の作成の前の窓で取り直せる形にし、
    次にすることを伝えて止める。
    そのまま進めると、作成の処理が、大きさも伝えずに約 220 MB を取り直す。
    tell は、壊れたファイルをほかのアプリが閉じるのを待っていることを、画面に伝える関数。
    """
    if not re.search(r"[ぁ-ヿ一-鿿]", config.get("prompt", "")):
        return
    managed = bool(config.get("model_profile"))
    if managed:
        env["MOVIEMAKER_TRANSLATOR_LOCAL_ONLY"] = "1"
    elif config.get("engine") not in ("turbo", "own", "drawing", "wan14", "wan14i", "wan", "wan22", "vace", "vace_cpu", "ltx", "translate"):
        return
    elif config.get("model_path") and not shared_broken(cache):
        return  # 自分で選んだフォルダーで作る人。共有の物が壊れたときだけ、取り直した物を使わせる
    if env.get("MOVIEMAKER_TRANSLATOR"):
        return
    raw = cache or store.shared_hub_dir() or hub_folder()
    beside = config["model_path"] if managed and config.get("model_path") else ""
    root = find(raw, beside)
    if root is None and managed and snapshot_root(raw).exists():
        root = snapshot_root(raw)  # 取りかけ。何が足りないかを、下で伝える
    if not root:
        return

    def cancelled():
        check()
        return False
    while root:
        try:
            env["MOVIEMAKER_TRANSLATOR"] = str(verified_root(root.parents[2], cancel=cancelled))
            return
        except store.ModelDownloadCancelled:
            raise
        except store.ModelStoreError as exc:
            text = repair({"prompt": config["prompt"]}, {"MOVIEMAKER_TRANSLATOR": str(root)}, check, tell=tell)
            other = find(raw, beside)
            if other in (None, root):
                raise store.ModelStoreError(text or f"{exc}。{AGAIN}") from exc
            root = other
