"""Optional, pinned ComfyUI portable archive transfer (not extraction or inference)."""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import hashlib
import hmac
import os
from pathlib import Path
import shutil
import stat
import tempfile
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .atomic_output import commit_new_file

RELEASE = "v0.48.0"
ASSET_ID = 856653468
FILENAME = "ComfyUI_windows_portable_nvidia.7z"
ASSET_URL = f"https://github.com/Comfy-Org/ComfyUI/releases/download/{RELEASE}/{FILENAME}"
ASSET_BYTES = 2_049_102_226
ASSET_SHA256 = "66356e4e1bf2271f1198c52c6b4260ed6efbc7b606c951aac53df21ab41d3d08"
CHUNK_SIZE = 1024 * 1024


class RuntimeArchiveError(RuntimeError):
    pass


class RuntimeArchiveCancelled(RuntimeArchiveError):
    pass


@dataclass(frozen=True)
class RuntimeArchiveState:
    path: Path
    # A verified archive says nothing about installation or generation readiness.
    status: str  # "missing" | "invalid" | "verified"


def _app_base(local_app_data: str | Path | None) -> Path:
    raw = local_app_data if local_app_data is not None else os.environ.get("LOCALAPPDATA")
    if not raw:
        raise RuntimeArchiveError("このPCの LocalAppData を確認できません。")
    root = Path(raw).expanduser()
    if not root.is_absolute():
        raise RuntimeArchiveError("ランタイムの保存先には絶対パスが必要です。")
    return root.resolve()


def _location(local_app_data) -> tuple[Path, Path]:
    base = _app_base(local_app_data)
    path = base / "MovieMaker" / "runtimes" / "comfyui" / RELEASE / "downloads" / FILENAME
    _reject_links(base, path)
    return base, path


def _reject_links(base: Path, path: Path) -> None:
    current = base
    for name in path.relative_to(base).parts:
        current = current / name
        try:
            info = current.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode)
                or (getattr(info, "st_file_attributes", 0) & 0x400)):
            raise RuntimeArchiveError(f"リンクのある保存先は使用しません: {current.name}")


def _cancelled(cancel) -> None:
    if cancel is not None and cancel():
        raise RuntimeArchiveCancelled("ランタイムの取得を中止しました。")


def _file_stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _check(base, path, cancel=None) -> RuntimeArchiveState:
    _reject_links(base, path)
    try:
        before = path.lstat()
    except FileNotFoundError:
        return RuntimeArchiveState(path, "missing")
    if not stat.S_ISREG(before.st_mode) or before.st_size != ASSET_BYTES:
        return RuntimeArchiveState(path, "invalid")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            _cancelled(cancel)
            chunk = source.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
        after = os.fstat(source.fileno())
    _reject_links(base, path)
    try:
        current = path.lstat()
    except FileNotFoundError:
        return RuntimeArchiveState(path, "missing")
    stable = _file_stamp(before) == _file_stamp(after) == _file_stamp(current)
    verified = stable and hmac.compare_digest(digest.hexdigest(), ASSET_SHA256)
    return RuntimeArchiveState(path, "verified" if verified else "invalid")


def verify_runtime_archive(local_app_data: str | Path | None = None, *, cancel=None) -> RuntimeArchiveState:
    """Offline check only. Does not create directories or start ComfyUI."""
    base, path = _location(local_app_data)
    return _check(base, path, cancel)


def _allowed_https(url: str) -> bool:
    try:
        parts = urlsplit(url)
        port, hostname = parts.port, parts.hostname
    except ValueError:
        return False
    return (parts.scheme == "https" and port in (None, 443)
            and parts.username is None and parts.password is None
            and hostname in {"github.com", "release-assets.githubusercontent.com",
                             "objects.githubusercontent.com"})


class _GitHubRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _allowed_https(newurl):
            raise RuntimeArchiveError("GitHubの公式配布先以外への移動を拒否しました。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _official_stream():
    stream = build_opener(_GitHubRedirect()).open(
        Request(ASSET_URL, headers={"Accept-Encoding": "identity"}), timeout=30)
    if stream.status != 200 or not _allowed_https(stream.geturl()):
        stream.close()
        raise RuntimeArchiveError("完全なアーカイブを取得できません。")
    return stream


def _has_space(path):
    while not path.is_dir() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free >= ASSET_BYTES


def download_runtime_archive(*, confirmed_asset_id: int,
                             local_app_data: str | Path | None = None,
                             progress=None, cancel=None) -> RuntimeArchiveState:
    """Opt-in exact release transfer. Never extracts, launches, or retries."""
    if confirmed_asset_id != ASSET_ID:
        raise RuntimeArchiveError("この版のランタイムを取得することを明示的に確認してください。")
    _cancelled(cancel)
    base, target = _location(local_app_data)
    prior = _check(base, target, cancel)
    if prior.status == "verified":
        return prior
    if prior.status == "invalid":
        raise RuntimeArchiveError("既存のファイルを上書きしません。")
    if not _has_space(base):
        raise RuntimeArchiveError(f"取得用の空き容量が不足しています（必要: {ASSET_BYTES:,} バイト）。")
    target.parent.mkdir(parents=True, exist_ok=True)
    _reject_links(base, target)
    fd, name = tempfile.mkstemp(prefix=".moviemaker-runtime-", suffix=".part", dir=target.parent)
    temporary = Path(name)
    try:
        count, digest = 0, hashlib.sha256()
        with os.fdopen(fd, "wb") as output, _official_stream() as stream:
            while True:
                _cancelled(cancel)
                chunk = stream.read(CHUNK_SIZE)
                if not chunk:
                    break
                count += len(chunk)
                if count > ASSET_BYTES:
                    raise RuntimeArchiveError("アーカイブの容量が一致しません。")
                output.write(chunk)
                digest.update(chunk)
                if progress is not None:
                    progress(count, ASSET_BYTES)
            if count != ASSET_BYTES or not hmac.compare_digest(digest.hexdigest(), ASSET_SHA256):
                raise RuntimeArchiveError("アーカイブの容量または SHA-256 が一致しません。")
            output.flush()
            os.fsync(output.fileno())
        _cancelled(cancel)
        _reject_links(base, target)
        try:
            commit_new_file(temporary, target)
        except FileExistsError:
            pass
        state = _check(base, target, cancel)
        if state.status != "verified":
            raise RuntimeArchiveError("保存先を確認できません。既存のファイルを上書きしません。")
        return state
    except URLError:
        raise RuntimeArchiveError("公式ランタイムの取得に失敗しました。") from None
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()
