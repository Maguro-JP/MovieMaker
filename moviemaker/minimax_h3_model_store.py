"""MiniMax H3（資料絵と文章から動画）の、版を固定したファイルの一覧と取得。

重みは Hugging Face の 2 か所、動かす道具（stable-diffusion.cpp の Windows CUDA 版）は GitHub の Release から取る。どれも大きさと
SHA-256 を確かめ、1 つの保存先に並べる。道具の zip は消さずに残す。ウイルス対策などに中身を消されても、通信をせずに出し直せる。

重みの利用条件は MiniMax H3 の LICENSE（LICENSE_URL）。使えない地域があるので、取得の画面で要点を見せ、同意をもらってから取る。
"""
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import time
from urllib.parse import urlsplit
import zipfile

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
_LISTING = "files.json"  # 出し終えた印。名前・大きさ・SHA-256 の一覧
_LOCK = ".h3-repair.lock"  # 取得と作成から同時に展開しないための、アプリ管理の印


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
    tool = ready_tool(snapshot_root(cache), cancel)  # 書けない保存先では、代わりの場所に入っている
    if os.name == "nt":
        from .minimax_h3 import tool_fault
        if fault := tool_fault(tool):
            root = snapshot_root(cache)
            weights = tuple(item for item in _FILES if item.source)
            note = ("取得済みの重みは残しています。" if store.files_present(root, weights)
                    else "今回、重み（約 44.6 GB）は、まだ取得していません。既存ファイルは残しています。")
            raise store.ModelStoreError(f"{fault}\n{note}")
    store._install(snapshot_root(cache), _FILES, _open, progress, cancel, resume=_open)
    ready_tool(root := snapshot_root(cache), cancel)
    return root


# --- 道具の zip の中身 --------------------------------------------------------------

def _unpacked(root, cancel=None, *, verify=False):
    """サイズは空き容量の目安に、内容の照合は道具を使う直前だけに使う。

    旧版の大きさだけの一覧では、実行してよいかは判断できない。照合済み zip から出し直す。
    ここで読むのは展開した道具（約 1.4 GB）だけで、動画の重みは読まない。
    """
    folder = root / UNPACKED
    try:
        note = store._location(root, _Artifact(f"{UNPACKED}/{_LISTING}", 1, ""))
        listing = json.loads(note.read_text(encoding="utf-8"))
        files = listing["files"]
        if listing["version"] != TOOL_VERSION or TOOL not in files:
            return None
        for name, item in files.items():
            store._cancelled(cancel)
            if (not isinstance(name, str) or name in ("", ".", "..", _LISTING, _LOCK)
                    or any(part in name for part in ("/", "\\", ":"))):
                return None
            size = item["size"] if isinstance(item, dict) else item
            if type(size) is not int or size < 0:
                return None
            artifact = _Artifact(f"{UNPACKED}/{name}", size, item.get("sha256", "") if isinstance(item, dict) else "")
            info = store._location(root, artifact).lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_size != size:
                return None
            if verify:
                if (len(artifact.sha256) != 64 or not all(c in "0123456789abcdef" for c in artifact.sha256)
                        or store._check(root, artifact, cancel).status != "verified"):
                    return None
    except store.ModelDownloadCancelled:
        raise
    except (OSError, ValueError, KeyError, TypeError, AttributeError, store.ModelStoreError):
        return None
    return folder / TOOL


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


def _try_repair_lock(file):
    """ロックを使えない保存先では、同時に展開しないことを保証できないので直さず止める。"""
    try:
        # store.os はテストでも実際の OS を指す。取得時の Windows 起動確認とは別。
        if store.os.name == "nt":
            import msvcrt
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return False
        raise store.ModelStoreError("動かす道具の修復を安全に行うためのロックを取得できません。書き込める別の保存先を選んでください。") from exc
    return True


def _lock_path(root):
    # モデルを片付けてもロックの inode を替えない。待っている処理と新しい処理が別々の inode をロックしないようにする。
    return root.with_name("." + root.name + _LOCK)


@contextmanager
def _repair_lock(root, cancel):
    """同じ保存先の展開だけを直列化する。終了時は OS がロックを外す。

    別の処理が開いているかもしれないので、モデルの削除でもこの小さな印自体は消さない。
    """
    path = _lock_path(root)
    if os.path.lexists(path):
        info = path.lstat()
        if store._is_alias(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink > 1 or info.st_size:
            raise store.ModelStoreError("動かす道具の修復用の印が通常のファイルではありません。保存先を確かめてください。")
    actual = store.os
    fd = actual.open(path, actual.O_RDWR | actual.O_CREAT | getattr(actual, "O_BINARY", 0) | getattr(actual, "O_NOFOLLOW", 0), 0o600)
    with actual.fdopen(fd, "r+b") as lock:
        info = actual.fstat(fd)
        current = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1 or info.st_size or store._is_alias(current)
                or actual.name != "nt" and not actual.path.samestat(info, current)):
            raise store.ModelStoreError("動かす道具の修復用の印が通常のファイルではありません。保存先を確かめてください。")
        deadline = time.monotonic() + 120
        lock.seek(0)
        while not _try_repair_lock(lock):
            if time.monotonic() >= deadline:
                raise store.ModelStoreError("別の処理が動かす道具を準備しています。少し待ってから、もう一度お試しください。")
            store._wait(.5, cancel)
        store._cancelled(cancel)
        yield


@contextmanager
def _temporary(folder):
    with tempfile.NamedTemporaryFile(dir=folder, prefix=".h3-", suffix=".part", delete=False) as out:
        path = Path(out.name)
        try:
            yield out, path
        finally:
            out.close()
            with suppress(OSError):
                path.unlink()


def ready_tool(root, cancel=None):
    """sd-cli.exe の場所。欠けているか、内容が違っていれば、照合した zip から出し直す。"""
    store._cancelled(cancel)
    if tool := _unpacked(root, cancel, verify=True):
        return tool
    # root 内のリンクを辿って別アプリの場所を書き換えない。
    folder = store._location(root, _Artifact(f"{UNPACKED}/{_LISTING}", 1, "")).parent
    with store._FetchMark(root, _TOOLS), _repair_folder(root, folder, cancel):
        if tool := _unpacked(root, cancel, verify=True):
            return tool  # 待っている間に別の処理が直した
        for artifact in _TOOLS:  # 動かす物なので、出す直前にも中身を確かめる
            if store._check(root, artifact, cancel).status != "verified":
                raise store.ModelStoreError(f"{TITLE} を動かす道具のファイルが不足または破損しています: {artifact.path}。"
                                            "ヘルプメニューの「モデル一覧…」で取得し直してください。")
        store._cancelled(cancel)
        # 古い一覧は、全ファイルを書き終えてから原子的に替える。
        # 中止時にも、片付けに使う既知の名前は残す。内容が違えば検証には通らない。
        files = {}
        try:
            with zipfile.ZipFile(root / TOOL_ZIP) as main, zipfile.ZipFile(root / CUDA_ZIP) as cuda:
                for zipped, info, name in _members(main, cuda):
                    sha = hashlib.sha256()
                    with _temporary(folder) as (out, part):
                        with zipped.open(info) as source:
                            while chunk := source.read(store.CHUNK_SIZE):
                                store._cancelled(cancel)
                                sha.update(chunk)
                                out.write(chunk)
                        out.close()
                        store._cancelled(cancel)
                        os.replace(part, folder / name)
                    files[name] = dict(size=info.file_size, sha256=sha.hexdigest())
        except zipfile.BadZipFile as exc:
            raise store.ModelStoreError(f"動かす道具の zip を開けません: {exc}") from exc
        with _temporary(folder) as (out, part):
            out.write(json.dumps(dict(version=TOOL_VERSION, files=files)).encode("utf-8"))
            out.close()
            store._cancelled(cancel)
            os.replace(part, folder / _LISTING)
        if not (tool := _unpacked(root, cancel, verify=True)):
            raise store.ModelStoreError(f"{TITLE} を動かす道具（{TOOL}）が、置いた直後に消えたか、内容が変わりました。セキュリティーソフトの隔離の一覧を確かめ、"
                                        f"次のフォルダーを許可してから、もう一度お試しください。\n{folder}")
        return tool


@contextmanager
def _repair_folder(root, folder, cancel):
    folder.mkdir(parents=True, exist_ok=True)
    with _repair_lock(root, cancel):
        yield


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
