"""MovieMaker が公式の 7-Zip を管理し、BCJ2 のアーカイブを展開する。"""
from __future__ import annotations

from contextlib import suppress
import hashlib
import hmac
import os
from pathlib import Path
import stat
import subprocess
import tempfile
from urllib.request import Request, build_opener

from . import standalone_runtime_archive as source

from .atomic_output import commit_new_file

VERSION = "26.06"
URL = "https://github.com/ip7z/7zip/releases/download/26.06/7zr.exe"
SIZE = 600_064
SHA256 = "e80db2dad715a6c5adabe292d31ed54e11f4e9b99ca349827b50573b175891bc"


class ExtractorError(RuntimeError):
    pass


def _path(local_app_data):
    base = source._app_base(local_app_data)
    dest = base / "MovieMaker" / "runtimes" / "tools" / "7zr" / VERSION / "7zr.exe"
    source._reject_links(base, dest)
    return base, dest


def _verified(path):
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != SIZE:
            return False
        return hmac.compare_digest(hashlib.sha256(path.read_bytes()).hexdigest(), SHA256)
    except OSError:
        return False


def _download():
    request = Request(URL, headers={"Accept-Encoding": "identity"})
    opener = build_opener(source._GitHubRedirect())
    with opener.open(request, timeout=18) as response:
        if response.status != 200 or not source._allowed_https(response.geturl()):
            raise ExtractorError("公式の展開ツールを取得できません。")
        return response.read(SIZE + 1)


def obtain(*, confirmed_asset_id, local_app_data=None, cancel=None):
    """Optional runtime consent covers the pinned helper as well as the runtime archive."""
    if type(confirmed_asset_id) is not int or confirmed_asset_id != source.ASSET_ID:
        raise ExtractorError("実行環境の導入には利用者の確認が必要です。")
    source._cancelled(cancel)
    base, target = _path(local_app_data)
    if _verified(target):
        return target
    if target.exists():
        raise ExtractorError("既存の展開ツールを確認できません。上書きしません。")
    try:
        binary = _download()
    except OSError as exc:
        raise ExtractorError("公式の展開ツールの取得に失敗しました。") from exc
    if len(binary) != SIZE or not hmac.compare_digest(hashlib.sha256(binary).hexdigest(), SHA256):
        raise ExtractorError("展開ツールの容量かハッシュが一致しません。")
    source._cancelled(cancel)
    target.parent.mkdir(parents=True, exist_ok=True)
    source._reject_links(base, target)
    fd, tmp = tempfile.mkstemp(prefix=".7zr-", suffix=".part", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as file:
            file.write(binary)
            file.flush()
            os.fsync(file.fileno())
        source._cancelled(cancel)
        source._reject_links(base, target)
        try:
            commit_new_file(tmp, target)
        except FileExistsError:
            pass
        if not _verified(target):
            raise ExtractorError("展開ツールの保存先が変更されました。上書きしません。")
        return target
    finally:
        with suppress(FileNotFoundError):
            Path(tmp).unlink()


def extract(archive, directory, *, local_app_data=None):
    """Only run the verified app-owned copy, never 7-Zip from PATH."""
    _, helper = _path(local_app_data)
    if not _verified(helper):
        raise ExtractorError("公式の展開ツールを導入してから続けてください。")
    try:
        p = subprocess.run([str(helper), "x", "-y", "-bd", "-bb0", f"-o{directory}", str(archive)],
                           cwd=directory, capture_output=True, timeout=420,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExtractorError("公式ランタイムの展開を実行できませんでした。") from exc
    if p.returncode != 0:
        raise ExtractorError("公式ランタイムを展開できませんでした。")
