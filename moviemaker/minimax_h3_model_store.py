"""MiniMax H3（資料絵と文章から動画）の、版を固定したファイルの一覧と取得。

重みは Hugging Face の 2 か所、動かす道具（stable-diffusion.cpp の Windows CUDA 版）は GitHub の Release から取る。どれも大きさと
SHA-256 を確かめ、1 つの保存先に並べる。道具の zip は消さずに残す。ウイルス対策などに中身を消されても、通信をせずに出し直せる。

重みの利用条件は MiniMax H3 の LICENSE（LICENSE_URL）。使えない地域があるので、取得の画面で要点を見せ、同意をもらってから取る。
"""
from contextlib import suppress
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
from urllib.parse import urlsplit
import zipfile
import zlib

from . import video_model_store as store

REPOSITORY = "Comfy-Org/MiniMax-H3"
REVISION = "7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e"
_READER = "leejet/MiniMax-H3-GGUF", "eee1dd2f05b755b28bd1b785925cbfeebfcba9d9"
TITLE = "MiniMax H3"
LICENSE_URL = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE"
KEY = "MOVIEMAKER_H3"  # 自分で置いた一式のフォルダーを決める環境変数
# 引数の名前は版で変わることがあるので、版を固定する
TOOL_VERSION = "master-1307-0a45f1e"
_RELEASE = f"https://github.com/leejet/stable-diffusion.cpp/releases/download/{TOOL_VERSION}/"
_RELEASE_HOSTS = {"github.com", "release-assets.githubusercontent.com", "objects.githubusercontent.com"}

MAIN = "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
FAST = "loras/pika_h3_flex_fl2va_v1_bf16.safetensors"  # 6 回の計算で仕上げるための差分
SCREEN = "vae/minimax_h3_video_vae_int8_convrot.safetensors"
SOUND = "vae/minimax_h3_audio_vae_fp32.safetensors"
READER = "text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
TOOL_ZIP = "tools/sd-master-0a45f1e-bin-win-cuda12-x64.zip"
CUDA_ZIP = "tools/cudart-sd-bin-win-cu12-x64.zip"
TOOL = "sd-cli.exe"
UNPACKED = "tools/sd-cli"  # zip の中身を出す所
UNPACKED_BYTES = 1_500_000_000  # 出したあとの大きさ（約 1.41 GB）に、余裕を足した値
_LISTING = "files.json"  # 出し終えた印。名前、大きさ、照合の値（SHA-256）の一覧


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str
    name: str = ""  # 配布元での場所。path と同じなら空
    source: tuple = (REPOSITORY, REVISION)  # 空なら GitHub の Release


# 固定した版の配布元の一覧から写した、大きさと照合の値。道具を先に取り、動かない PC で 44.6 GB を取らせない
_TOOLS = (
    _Artifact(TOOL_ZIP, 450331959, "b5af0f0f6ef5e758646ff217bada1ac2a922890c9ffab1871120efcd1a9f51c7", source=()),
    _Artifact(CUDA_ZIP, 563452046, "fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d", source=()),
)
_FILES = _TOOLS + (
    _Artifact(SOUND, 605254808, "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
    _Artifact(FAST, 1956172304, "cc5453aeecd6189468409003fe4cf1b57e52ff3a830a0a154b87decbe07358b7"),
    _Artifact(SCREEN, 2811065184, "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e"),
    _Artifact(READER, 18218065024, "11e6efe70a57ce7f4838c47bdbd1a1c4b8ce10e2b7747f1b065990b70f4b05fc",
              "qwen3vl_32b_minimax_h3-Q4_K_M.gguf", _READER),
    _Artifact(MAIN, 20970379616, "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"),
)
TOTAL_BYTES = sum(item.size for item in _FILES)


class BrokenToolZip(store.ModelStoreError):
    """道具を出し直す元の zip が、無いか壊れている。取得し直せば直る。"""


def snapshot_root(cache=None):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return store.settled(Path(raw).expanduser().resolve()
                         / "moviemaker-video" / REPOSITORY.replace("/", "--") / REVISION, _FILES)


def _from_release(url):
    """GitHub の Release と、その転送先だけを通す。"""
    try:
        place = urlsplit(url)
        port = place.port
    except ValueError:
        return False
    return (place.scheme == "https" and port in (None, 443) and place.username is None and place.password is None
            and place.hostname in _RELEASE_HOSTS)


def _open(artifact, start=0):
    if not artifact.source:
        return store._request_stream(artifact, start=start, address=_RELEASE + PurePosixPath(artifact.path).name, allowed=_from_release)
    repository, revision = artifact.source
    return store._request_stream(replace(artifact, path=artifact.name or artifact.path), start=start, repository=repository, revision=revision)


def _require_space(root):
    """道具の zip の中身を出す分まで、空きがあるか。取得の処理は、取得するファイルの分だけを数える。"""
    left = store._left(root, _FILES)
    needed = left + (0 if _unpacked(root) else UNPACKED_BYTES)
    place = root
    while not place.exists() and place != place.parent:
        place = place.parent
    if needed and place.exists() and (free := shutil.disk_usage(place).free) < needed:
        raise store.ModelStoreError(f"保存先の空き容量が足りません（必要: 約{store.format_size(needed)}、空き: 約{store.format_size(free)}）。{store.SPACE_HINT}。")


def download(*, confirmed_revision, cache=None, progress=None, cancel=None):
    """同意をもらったあとにだけ呼ぶ。道具を先に取り、この PC で起動できると確かめてから、重みを取る。"""
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("公式モデルのこの版の取得を明示的に確認してください。")
    _require_space(root := snapshot_root(cache))
    store._install(root, _TOOLS, _open, progress, cancel, resume=_open)
    # 書けない保存先では、代わりの場所に入っている。大きさが同じまま壊れた道具も、ここで直す
    tool = ready_tool(root := snapshot_root(cache), cancel, closely=True)
    if os.name == "nt":
        from .minimax_h3 import tool_fault
        if fault := tool_fault(tool):
            raise store.ModelStoreError(f"{fault}\n" + ("重み（約 44.6 GB）は取得済みです。取得し直しは要りません。" if _has_weights(root) else
                                                       "重み（約 44.6 GB）は、まだ取得していません。"))
    store._install(snapshot_root(cache), _FILES, _open, progress, cancel, resume=_open)
    ready_tool(root := snapshot_root(cache), cancel)
    return root


# --- 道具の zip の中身 --------------------------------------------------------------

def _has_weights(root):
    return store.files_present(root, [item for item in _FILES if item not in _TOOLS])


def _unpacked(root):
    """zip の中身を出し終えてあり、1 つも欠けていなければ、sd-cli.exe の場所。"""
    folder = root / UNPACKED
    try:
        listing = json.loads((folder / _LISTING).read_text(encoding="utf-8"))
        whole = (listing["version"] == TOOL_VERSION and TOOL in listing["files"]
                 and all((folder / name).stat().st_size == size for name, size in listing["files"].items()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return folder / TOOL if whole else None


def _members(main, cuda):
    """出すファイルの（zip, 中の情報, 名前）。zip の中のパスは、そのままでは使わない。"""
    inside = [(info, PurePosixPath(info.filename.replace("\\", "/"))) for info in main.infolist() if not info.is_dir()]
    home = next((path.parent for _, path in inside if path.name.lower() == TOOL), None)
    if home is None:
        raise store.ModelStoreError(f"動かす道具の zip に {TOOL} がありません。")
    found = {path.name.lower(): (main, info, path.name) for info, path in inside if path.parent == home}
    for info in cuda.infolist():
        name = PurePosixPath(info.filename.replace("\\", "/")).name
        if name.lower().endswith(".dll"):
            found.setdefault(name.lower(), (cuda, info, name))
    return [(zipped, info, TOOL if name.lower() == TOOL else name) for zipped, info, name in found.values()]


def intact(root, cancel=None):
    """zip から出した物の中身が、出したときのままか。1 GB を超えるので、取得のときと、道具が動かなかったあとにだけ読む。"""
    if not _unpacked(root):
        return False
    folder = root / UNPACKED
    try:
        listing = json.loads((folder / _LISTING).read_text(encoding="utf-8"))
        known, sums = listing.get("sha256"), {}
        if not isinstance(known, dict) or known.keys() != listing["files"].keys():
            # 前の版の一覧には値が無い。zip の目次にある CRC と比べ、合っていれば、次のために値を足す
            known = None
            with zipfile.ZipFile(root / TOOL_ZIP) as main, zipfile.ZipFile(root / CUDA_ZIP) as cuda:
                checks = {name: info.CRC for _, info, name in _members(main, cuda)}
        for name in listing["files"]:
            sha, crc = hashlib.sha256(), 0
            with (folder / name).open("rb") as source:
                while chunk := source.read(store.CHUNK_SIZE):
                    store._cancelled(cancel)
                    sha.update(chunk)
                    if known is None:
                        crc = zlib.crc32(chunk, crc)
            sums[name] = sha.hexdigest()
            if (crc != checks.get(name)) if known is None else (sums[name] != known[name]):
                return False
    except InterruptedError:  # 照合の間に押された中止
        raise
    except (OSError, zipfile.BadZipFile):  # 読めない物は、出し直して確かめる
        return False
    if known is None:
        with suppress(OSError):
            _write_listing(folder, listing["files"], sums)
    return True


def _write_listing(folder, files, sums):
    (folder / _LISTING).write_text(json.dumps(dict(version=TOOL_VERSION, files=files, sha256=sums)), encoding="utf-8")


def ready_tool(root, cancel=None, closely=False):
    """sd-cli.exe の場所。まだか、欠けていれば、照合した zip から出し直す。closely なら、中身が壊れた物も出し直す。"""
    if (tool := _unpacked(root)) and (not closely or intact(root, cancel)):
        return tool
    for artifact in _TOOLS:  # 動かす物なので、出す直前にも中身を確かめる
        if store._check(root, artifact, cancel).status != "verified":
            raise BrokenToolZip(f"{TITLE} を動かす道具のファイルが不足または破損しています: {artifact.path}。"
                                "ヘルプメニューの「モデル一覧…」で取得し直してください。"
                                + ("重み（約 44.6 GB）は取得済みなので、取得し直すのは道具だけです。" if _has_weights(root) else ""))
    folder = root / UNPACKED
    folder.mkdir(parents=True, exist_ok=True)
    (folder / _LISTING).unlink(missing_ok=True)
    files, sums = {}, {}
    try:
        with zipfile.ZipFile(root / TOOL_ZIP) as main, zipfile.ZipFile(root / CUDA_ZIP) as cuda:
            for zipped, info, name in _members(main, cuda):
                part, sha = folder / (name + ".part"), hashlib.sha256()
                with zipped.open(info) as source, part.open("wb") as out:
                    while chunk := source.read(store.CHUNK_SIZE):
                        store._cancelled(cancel)
                        out.write(chunk)
                        sha.update(chunk)
                os.replace(part, folder / name)
                files[name], sums[name] = info.file_size, sha.hexdigest()
    except zipfile.BadZipFile as exc:
        raise store.ModelStoreError(f"動かす道具の zip を開けません: {exc}") from exc
    _write_listing(folder, files, sums)
    if not (tool := _unpacked(root)):
        raise store.ModelStoreError(f"{TITLE} を動かす道具（{TOOL}）が、置いた直後に消えました。セキュリティーソフトの隔離の一覧を確かめ、"
                                    f"次のフォルダーを許可してから、もう一度お試しください。\n{folder}")
    return tool


def unpacked_files(root):
    """「片付け」で、モデルといっしょに消す、zip から出した物。"""
    folder = Path(root) / UNPACKED
    return sorted(path for path in folder.iterdir() if path.is_file()) if folder.is_dir() else []


def verified_root(cache=None, *, cancel=None):
    """通信をせずに、中身まで照合する。画面のスレッドからは呼ばない。"""
    root = snapshot_root(cache)
    for artifact in _FILES:
        if store._check(root, artifact, cancel).status != "verified":
            raise store.ModelStoreError(f"{TITLE} のファイルが揃っていません: {artifact.path}")
    return root


def require_complete(root):
    """作成のたびに、大きさだけを見る。"""
    store.require_sizes(Path(root), _FILES, TITLE)
