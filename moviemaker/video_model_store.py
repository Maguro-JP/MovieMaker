"""Pinned, opt-in video weights. Verification is not an inference capability check."""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import hashlib
import hmac
from http.client import IncompleteRead
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
from urllib.error import URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .atomic_output import commit_new_file
from .model_paths import shared_hub_dir

REPOSITORY = "Comfy-Org/Wan-2.2"
REVISION = "5df3a4a3ed0628002308022198249dbbbd045d09"
CHUNK_SIZE = 1024 * 1024
MAX_RANGE_RETRIES = 2


class ModelStoreError(RuntimeError):
    pass


class ModelDownloadCancelled(ModelStoreError):
    pass


@dataclass(frozen=True)
class ModelFile:
    path: str
    size: int
    sha256: str

    def __post_init__(self):
        parts = self.path.split("/")
        if (any(not p or p in {".", ".."} or "\\" in p or ":" in p for p in parts)
                or PurePosixPath(self.path).suffix != ".safetensors"
                or self.size < 1 or len(self.sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.sha256)):
            raise ValueError("Invalid model manifest entry.")


# Primary source: Hugging Face tree API at the pinned commit above.
FILES = (
    ModelFile("split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
              9_999_658_848, "456f901338bd9eadbded3828b819109a9b68e8a525ca5cf8d0049a69fcfeca1e"),
    ModelFile("split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
              6_735_906_897, "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
    ModelFile("split_files/vae/wan2.2_vae.safetensors",
              1_409_400_960, "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156"),
)
@dataclass(frozen=True)
class ModelManifest:
    repository: str
    revision: str
    files: tuple[ModelFile, ...]

    def __post_init__(self):
        import re
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", self.repository):
            raise ValueError("Invalid model repository")
        if not re.fullmatch(r"[a-f0-9]{40}", self.revision):
            raise ValueError("Invalid model revision")
        if not self.files or len({x.path for x in self.files}) != len(self.files):
            raise ValueError("Invalid model files")


WAN_MANIFEST = ModelManifest(REPOSITORY, REVISION, FILES)
# Comfy-Org/Wan-2.1 pinned tree LFS metadata and per-file HEAD agree on
# exact sizes/digests. Only the byte-identical UMT5 encoder is shared.
WAN21_MANIFEST = ModelManifest("Comfy-Org/Wan-2.1", "b24762bae8fbcf83443d5fd76208638752f4b0c5", (
    ModelFile("split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
              2_838_303_560, "be531024cd9018cb5b48c40cfbb6a6191645b1c792eb8bf4f8c1c6e10f924dc5"),
    ModelFile("split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
              6_735_906_897, "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
    ModelFile("split_files/vae/wan_2.1_vae.safetensors",
              253_815_318, "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"),
))
TOTAL_BYTES = sum(item.size for item in FILES)


@dataclass(frozen=True)
class FileState:
    artifact: ModelFile
    path: Path
    status: str  # "missing" | "invalid" | "verified"


def snapshot_root(cache: str | Path | None = None, *, manifest=WAN_MANIFEST) -> Path:
    """Separate the pinned files from HF's internal blobs/refs and other apps."""
    raw = cache if cache is not None else shared_hub_dir()
    if raw is None:
        raise ModelStoreError("共有モデルの保存先を指定してください。")
    return (Path(raw).expanduser().resolve()
            / "moviemaker-video" / manifest.repository.replace("/", "--") / manifest.revision)


def _location(root: Path, artifact: ModelFile) -> Path:
    path = root.joinpath(*PurePosixPath(artifact.path).parts)
    # Before touching anything, reject aliases within the managed tree.
    cur = path
    while cur != root.parents[2]:
        try:
            info = cur.lstat()
        except FileNotFoundError:
            pass
        else:
            if (stat.S_ISLNK(info.st_mode)
                    or (getattr(info, "st_file_attributes", 0) & 0x400)):
                raise ModelStoreError(f"リンク先のモデルは使用しません: {cur.name}")
        cur = cur.parent
    return path


def _cancelled(cancel):
    if cancel is not None and cancel():
        raise ModelDownloadCancelled("モデルの取得を中止しました。")


def _check(root: Path, artifact: ModelFile, cancel=None) -> FileState:
    path = _location(root, artifact)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return FileState(artifact, path, "missing")
    if not stat.S_ISREG(info.st_mode) or info.st_size != artifact.size:
        return FileState(artifact, path, "invalid")
    sha = hashlib.sha256()
    with path.open("rb") as src:
        while True:
            _cancelled(cancel)
            chunk = src.read(CHUNK_SIZE)
            if not chunk:
                break
            sha.update(chunk)
        after = os.fstat(src.fileno())
    current = path.lstat()
    stable = (after.st_mtime_ns, after.st_size, after.st_dev, after.st_ino)
    actual = (current.st_mtime_ns, current.st_size, current.st_dev, current.st_ino)
    original = (info.st_mtime_ns, info.st_size, info.st_dev, info.st_ino)
    okay = stable == actual == original and hmac.compare_digest(sha.hexdigest(), artifact.sha256)
    return FileState(artifact, path, "verified" if okay else "invalid")


def verify_video_files(cache: str | Path | None = None, *, cancel=None, manifest=WAN_MANIFEST) -> tuple[FileState, ...]:
    """Hash files entirely offline; never creates or removes any path."""
    root = snapshot_root(cache) if manifest is WAN_MANIFEST else snapshot_root(cache, manifest=manifest)
    files = FILES if manifest is WAN_MANIFEST else manifest.files
    return tuple(_check(root, item, cancel) for item in files)


def _allowed_https(url: str) -> bool:
    try:
        p = urlsplit(url)
        host, port = p.hostname or "", p.port
    except ValueError:
        return False
    return (p.scheme == "https" and port in (None, 443)
            and p.username is None and p.password is None
            and (host in {"huggingface.co", "cdn-lfs.huggingface.co",
                         "cdn-lfs-us-1.hf.co", "cdn-lfs.hf.co",
                         "cas-bridge.xethub.hf.co"}
                 or host.endswith(".cdn.hf.co")))


class _HubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _allowed_https(newurl):
            raise ModelStoreError("公式配布先ではないリダイレクトを拒否しました。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _request_stream(artifact, *, start=0, manifest=WAN_MANIFEST):
    path = quote(artifact.path, safe="/")
    url = f"https://huggingface.co/{manifest.repository}/resolve/{manifest.revision}/{path}?download=true"
    headers = {"Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"
    stream = build_opener(_HubRedirect()).open(Request(url, headers=headers), timeout=30)
    encoding = stream.headers.get("Content-Encoding", "identity").lower()
    length = stream.headers.get("Content-Length")
    expected = artifact.size - start
    complete = length is None or length == str(expected)
    ranged = stream.headers.get("Content-Range") == f"bytes {start}-{artifact.size - 1}/{artifact.size}"
    if (not _allowed_https(stream.geturl()) or encoding != "identity" or not complete
            or (start and (stream.status != 206 or not ranged))
            or (not start and stream.status != 200)):
        stream.close()
        raise ModelStoreError("配布元の応答とモデルの範囲が一致しません。")
    return stream


def _official_stream(artifact):
    return _request_stream(artifact)


def _official_resume(artifact, start):
    if not 0 < start < artifact.size:
        raise ValueError("Invalid resume offset")
    return _request_stream(artifact, start=start)


def _incoming(src):
    try:
        return src.read(CHUNK_SIZE), False
    except IncompleteRead as exc:
        return exc.partial, True
    except (TimeoutError, ConnectionError):
        return b"", True


def _stage_one(root, state, opener, progress, cancel, resume=None):
    path = state.path
    artifact = state.artifact
    _cancelled(cancel)
    path.parent.mkdir(parents=True, exist_ok=True)
    _location(root, artifact)
    fd, name = tempfile.mkstemp(prefix=".moviemaker-download-", suffix=".part", dir=path.parent)
    tmp = Path(name)
    try:
        sha = hashlib.sha256()
        count = 0
        ranges = 0
        with os.fdopen(fd, "wb") as dst:
            while True:
                _cancelled(cancel)
                with (opener(artifact) if ranges == 0 else resume(artifact, count)) as src:
                    while True:
                        _cancelled(cancel)
                        chunk, interrupted = _incoming(src)
                        if chunk:
                            count += len(chunk)
                            if count > artifact.size:
                                raise ModelStoreError(f"モデルの容量が一致しません: {path.name}")
                            dst.write(chunk)
                            sha.update(chunk)
                            if progress is not None:
                                progress(artifact, count, artifact.size)
                        if interrupted or not chunk:
                            break
                if count == artifact.size:
                    break
                if resume is None or not count or ranges >= MAX_RANGE_RETRIES:
                    raise ModelStoreError(f"モデルの取得が途中で止まりました: {path.name}")
                ranges += 1
            if count != artifact.size or not hmac.compare_digest(sha.hexdigest(), artifact.sha256):
                raise ModelStoreError(f"モデルの容量または SHA-256 が一致しません: {path.name}")
            dst.flush()
            os.fsync(dst.fileno())
        _cancelled(cancel)
        _location(root, artifact)
        # Atomic no-replace publication. If a file appeared, never replace it.
        try:
            commit_new_file(tmp, path)
        except FileExistsError:
            if _check(root, artifact, cancel).status != "verified":
                raise ModelStoreError(f"既存ファイルがあるため上書きしません: {path.name}") from None
    except URLError:
        raise ModelStoreError(f"通信に失敗しました: {path.name}") from None
    finally:
        with suppress(FileNotFoundError):
            tmp.unlink()


def _windows_volume_format(path):
    """Detect the actual existing volume, including mounted directories."""
    if os.name != "nt":
        return None
    import ctypes as c
    from ctypes import wintypes as w
    kernel = c.WinDLL("kernel32", use_last_error=True)
    volume_path = kernel.GetVolumePathNameW
    volume_path.argtypes = (w.LPCWSTR, w.LPWSTR, w.DWORD)
    volume_path.restype = w.BOOL
    volume_information = kernel.GetVolumeInformationW
    volume_information.argtypes = (w.LPCWSTR, w.LPWSTR, w.DWORD,
                                    c.POINTER(w.DWORD), c.POINTER(w.DWORD),
                                    c.POINTER(w.DWORD), w.LPWSTR, w.DWORD)
    volume_information.restype = w.BOOL
    root = c.create_unicode_buffer(32768)
    fmt = c.create_unicode_buffer(261)
    if volume_path(str(path), root, len(root)) and volume_information(
            root.value, None, 0, None, None, None, fmt, len(fmt)):
        return fmt.value.upper()
    # Some remote filesystems do not reveal their type. Only reject a known FAT.
    return None



def check_volume_support(root: Path, pending_files) -> None:
    """Reject known file-size limits without downloading or hashing weights."""
    anchors = set()
    for artifact in pending_files:
        if artifact.size < 2**32:
            continue
        anchor = _location(root, artifact).parent
        while not anchor.exists():
            anchor = anchor.parent
        anchors.add(anchor)
    for anchor in sorted(anchors):
        if _windows_volume_format(anchor) in {"FAT", "FAT12", "FAT16", "FAT32"}:
            raise ModelStoreError(
                "FAT32などの保存先は4 GB以上のファイルを保存できません。"
                "モデルの保存先（LLM_HOME）にNTFSまたはexFATを指定してください。")


def _install(root, files, opener, progress=None, cancel=None, *, resume=None):
    states = tuple(_check(root, item, cancel) for item in files)
    if any(s.status == "invalid" for s in states):
        raise ModelStoreError("容量または SHA-256 が異なる既存ファイルは上書きしません。")
    needed = sum(s.artifact.size for s in states if s.status == "missing")
    if needed:
        anchor = root
        while not anchor.exists():
            anchor = anchor.parent
        check_volume_support(root, (s.artifact for s in states if s.status == "missing"))
        if shutil.disk_usage(anchor).free < needed:
            raise ModelStoreError(f"共有モデルの保存先に空き容量がありません（必要: {needed:,} バイト）。")
    for item in states:
        if item.status == "missing":
            _stage_one(root, item, opener, progress, cancel, resume)
    verified = tuple(_check(root, item, cancel) for item in files)
    if any(item.status != "verified" for item in verified):
        raise ModelStoreError("取得後にファイルが変わったため、確認できません。")
    return verified


def _wan21_stream(artifact, *, cache, cancel):
    # An exact SHA/size/path match is necessary and the local source is hashed
    # independently by _check. _stage_one hashes the actual copied bytes again
    # before its exclusive commit, so changes during copying cannot be accepted.
    if artifact == WAN_MANIFEST.files[1]:
        try:
            shared = _check(snapshot_root(cache), artifact, cancel)
            if shared.status == "verified":
                return _location(snapshot_root(cache), artifact).open("rb")
        except ModelDownloadCancelled:
            raise
        except (OSError, ModelStoreError):
            # An unusable Wan 2.2 cache is not repaired, followed, or overwritten.
            pass
    return _request_stream(artifact, manifest=WAN21_MANIFEST)


def download_video_files(*, confirmed_revision: str, cache: str | Path | None = None,
                         progress=None, cancel=None, manifest=WAN_MANIFEST) -> tuple[FileState, ...]:
    """Explicitly download only this manifest. No automatic retry or network at import."""
    if confirmed_revision != manifest.revision:
        raise ModelStoreError("公式モデルのこの版の取得を明示的に確認してください。")
    if manifest is WAN_MANIFEST:
        return _install(snapshot_root(cache), FILES, _official_stream, progress, cancel, resume=_official_resume)
    opener = (lambda artifact: _wan21_stream(artifact, cache=cache, cancel=cancel)) if manifest is WAN21_MANIFEST else (
        lambda artifact: _request_stream(artifact, manifest=manifest))
    return _install(snapshot_root(cache, manifest=manifest), manifest.files, opener, progress, cancel,
                    resume=lambda artifact, start: _request_stream(artifact, start=start, manifest=manifest))
