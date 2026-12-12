"""検証済みの公式ランタイムを、専用領域へ安全に展開する。まだ起動はしない。"""
from __future__ import annotations

from contextlib import suppress
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile

from . import managed_runtime as managed
from . import runtime_extractor as extractor
from . import standalone_runtime_archive as source

MAX_FILES = 120_000
MAX_UNPACKED_BYTES = 20 * 1024**3
ARCHIVE_BASE = "ComfyUI_windows_portable"
MARKER = "moviemaker-runtime.json"
WINDOWS_RESERVED = {
    "CON", "NUL", "PRN", "AUX",
    *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10)),
}


class InstallError(RuntimeError):
    pass


def _cancel(cancel):
    if cancel is not None and cancel():
        raise InstallError("実行環境の導入を中止しました。")


def _member(name):
    if not isinstance(name, str) or not name or "\\" in name or name.startswith("/"):
        raise InstallError("アーカイブ内の保存先が正しくありません。")
    parts = name.rstrip("/").split("/")
    if any(not part or part in (".", "..") or part[-1:] in {".", " "}
           or any(ch in '<>:"|?*' or ord(ch) < 32 for ch in part)
           or part.split(".", 1)[0].upper() in WINDOWS_RESERVED for part in parts):
        raise InstallError("アーカイブ内の名前がWindowsで利用できません。")
    if parts[-1].casefold() == MARKER:
        raise InstallError("アーカイブに予約済みの管理ファイルが含まれています。")
    return PurePosixPath(*parts)


def _inspect(entries):
    names = set()
    files = set()
    used = 0
    if not entries or len(entries) > MAX_FILES:
        raise InstallError("アーカイブ内の項目数が上限を超えました。")
    for entry in entries:
        name = _member(entry.filename)
        ident = name.as_posix().casefold()
        if ident in names or entry.is_symlink or not (entry.is_directory or entry.is_file):
            raise InstallError("リンク、重複、または通常ファイルでない項目を含むアーカイブです。")
        names.add(ident)
        if entry.is_file:
            if type(entry.uncompressed) is not int or entry.uncompressed < 0:
                raise InstallError("展開サイズを確認できません。")
            files.add(name.as_posix())
            used += entry.uncompressed
            if used > MAX_UNPACKED_BYTES:
                raise InstallError("アーカイブの展開サイズが上限を超えました。")
    for root in ("", ARCHIVE_BASE + "/"):
        if all(root + name in files for name in (managed.PYTHON, managed.MAIN)):
            return used, root.rstrip("/")
    raise InstallError("公式ランタイムのフォルダー構成を確認できません。")


def _check_tree(path):
    for root, dirs, files in os.walk(path, followlinks=False):
        for name in dirs + files:
            node = Path(root) / name
            info = node.lstat()
            if (stat.S_ISLNK(info.st_mode) or (getattr(info, "st_file_attributes", 0) & 0x400)
                    or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode))):
                raise InstallError("展開後のフォルダーにリンクまたは特殊ファイルがあります。")


def install_runtime(*, confirmed_asset_id: int, local_app_data=None, cancel=None) -> Path:
    """明示的な利用者操作の後、確認済みのキャッシュから展開する。ネットには接続しない。"""
    if type(confirmed_asset_id) is not int or confirmed_asset_id != source.ASSET_ID:
        raise InstallError("この版の実行環境を導入する操作が必要です。")
    try:
        import py7zr
        from py7zr.exceptions import ArchiveError
    except ImportError as exc:
        raise InstallError("MovieMakerの展開コンポーネントが見つかりません。") from exc

    _cancel(cancel)
    base = source._app_base(local_app_data)
    target = managed.runtime_directory(base)
    source._reject_links(base, target)
    if target.exists():
        try:
            managed._verified_runtime(target)
        except managed.RuntimeUnavailable as exc:
            raise InstallError("既存の実行環境が確認できません。上書きはしません。") from exc
        return target

    state = source.verify_runtime_archive(base, cancel=cancel)
    if state.status != "verified":
        raise InstallError("取得済みの公式アーカイブを確認できません。")
    target.parent.mkdir(parents=True, exist_ok=True)
    source._reject_links(base, target)
    lock = target.parent / f".{managed.RELEASE}.install.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise InstallError("別の実行環境導入が進行中です。") from exc
    os.close(fd)
    try:
        with tempfile.TemporaryDirectory(prefix=".runtime-stage-", dir=target.parent) as temp:
            staged = Path(temp) / "unpacked"
            staged.mkdir()
            with py7zr.SevenZipFile(state.path, "r", max_extract_size=MAX_UNPACKED_BYTES) as archive:
                used, folder = _inspect(archive.list())
                if shutil.disk_usage(staged).free < used + 256 * 1024**2:
                    raise InstallError("実行環境を展開するための空き容量が不足しています。")
                _cancel(cancel)
                needs_bcj2 = any(coder["method"] == bytes.fromhex("0303011b")
                                 for folder in archive.header.main_streams.unpackinfo.folders
                                 for coder in folder.coders)
                if not needs_bcj2:
                    archive.extractall(path=staged)
            if needs_bcj2:
                extractor.extract(state.path, staged, local_app_data=base)
            _cancel(cancel)
            _check_tree(staged)
            if source.verify_runtime_archive(base, cancel=cancel).status != "verified":
                raise InstallError("展開中に公式アーカイブが変更されました。")
            unpacked = staged / folder
            files = {rel: managed._fingerprint(unpacked / rel) for rel in (managed.PYTHON, managed.MAIN)}
            with (unpacked / MARKER).open("x", encoding="utf-8") as output:
                json.dump({"profile": managed.PROFILE, "release": managed.RELEASE,
                           "archive_sha256": managed.ARCHIVE_SHA256, "files": files}, output)
            managed._verified_runtime(unpacked)
            _cancel(cancel)
            source._reject_links(base, target)
            if target.exists():
                raise InstallError("出力先がすでに存在するため置き換えません。")
            unpacked.rename(target)
        return target
    except InstallError:
        raise
    except (OSError, ValueError, ArchiveError) as exc:
        raise InstallError("公式ランタイムを展開できませんでした。") from exc
    finally:
        with suppress(FileNotFoundError):
            lock.unlink()
