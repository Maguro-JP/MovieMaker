"""Explicit, mode-specific acquisition of app-pinned Hunyuan Dev model files."""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import stat
from time import monotonic
from uuid import uuid4
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from hunyuan15_snapshot_verify import verify_snapshot

REGISTRY = Path(__file__).with_name("hunyuan15_snapshots.json")
ORIGIN = "huggingface.co"
HOSTS = {ORIGIN, "cdn-lfs.hf.co", "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co",
         "cdn-lfs.huggingface.co", "cdn-lfs-us-1.huggingface.co",
         "cas-bridge.xethub.hf.co", "us.aws.cdn.hf.co"}
BLOCK = 1024 * 1024
COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
HEX = re.compile(r"[0-9a-f]+")


def _pinned(registry, mode):
    if mode not in ("text", "image"):
        raise ValueError("取得モードが不正です。")
    entry = json.loads(Path(registry).read_text(encoding="utf-8"))[mode]
    repo, revision, files = entry["repo"], entry["revision"], entry["files"]
    if (not re.fullmatch(r"hunyuanvideo-community/HunyuanVideo-1[.]5-Diffusers-[A-Za-z0-9_]+", repo)
            or len(revision) != 40 or not HEX.fullmatch(revision) or not files):
        raise ValueError("固定モデル一覧が不正です。")
    all_names = set()
    for name, info in files.items():
        parts = name.split("/")
        if (any(not COMPONENT.fullmatch(p) or p.endswith(".") or PureWindowsPath(p).is_reserved() for p in parts)
                or name.lower() in all_names
                or type(info["bytes"]) is not int or info["bytes"] <= 0
                or len(info["sha256"]) != 64 or not HEX.fullmatch(info["sha256"])):
            raise ValueError("固定モデル一覧のファイルが不正です。")
        all_names.add(name.lower())
    if any(part in all_names for name in all_names for part in
           ("/".join(name.split("/")[:i]) for i in range(1, len(name.split("/"))))):
        raise ValueError("固定モデル一覧でファイルとフォルダが重複しています。")
    return repo, revision, files


def _allowed(url):
    p = urlsplit(url)
    if p.scheme != "https" or p.netloc not in HOSTS or p.fragment:
        raise ValueError("許可されていないモデル取得先です。")
    if p.netloc == ORIGIN and not p.path.startswith(("/hunyuanvideo-community/", "/api/resolve-cache/models/hunyuanvideo-community/")):
        raise ValueError("許可されていないモデル取得先です。")


class _Redirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _allowed(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _kind(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
        raise ValueError("リンク先をモデルの保存先にできません。")
    return stat.S_IFMT(info.st_mode)


def _directory(path):
    path.mkdir(exist_ok=True)
    if _kind(path) != stat.S_IFDIR:
        raise ValueError("モデル保存用フォルダではありません。")
    return path


@contextmanager
def _lease(path):
    if _kind(path) not in (None, stat.S_IFREG):
        raise ValueError("モデル取得ロックが不正です。")
    with path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("同じモデルは別の処理で取得中です。") from None
        yield


def _interrupt(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("モデルの取得を中止しました。")


def _matches(p, info, cancel):
    kind = _kind(p)
    if kind is None:
        return False
    if kind != stat.S_IFREG:
        raise ValueError("モデルの保存先に別の種類のファイルがあります。")
    if p.stat().st_size != info["bytes"]:
        return False
    h = sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(BLOCK), b""):
            _interrupt(cancel)
            h.update(chunk)
    return h.hexdigest() == info["sha256"]


def _inventory(root):
    result = set()
    for p in root.iterdir():
        kind = _kind(p)
        if kind == stat.S_IFDIR:
            result.update(f"{p.name}/{name}" for name in _inventory(p))
        elif kind == stat.S_IFREG:
            result.add(p.name)
        else:
            raise ValueError("モデルの保存先に通常ファイル以外があります。")
    return result


def acquire_snapshot(cache, mode, *, confirmed=False, repair=False, cancel=None, progress=None,
                     _registry=REGISTRY, _open=None, _disk=shutil.disk_usage):
    """Keep verified completed files on cancel; never admit a partial snapshot."""
    if confirmed is not True:
        raise PermissionError("モデルの取得を明示的に開始してください。")
    _interrupt(cancel)
    repo, revision, files = _pinned(_registry, mode)
    cache = Path(cache).absolute()
    if _kind(cache) is None:
        cache.mkdir(parents=True, exist_ok=True)
    _directory(cache)
    dest = _directory(cache / mode) / revision
    url_base = f"https://{ORIGIN}/{repo}/resolve/{revision}/"
    get = _open or build_opener(_Redirects()).open
    with _lease(dest.with_name(f".{revision}.lock")):
        replace_existing = False
        if _kind(dest) is not None:
            if _kind(dest) != stat.S_IFDIR:
                raise ValueError("モデルの保存先がフォルダではありません。")
            if (_inventory(dest) == set(files)
                    and all(_matches(dest / name, info, cancel) for name, info in files.items())):
                _interrupt(cancel)
                if progress:
                    total = sum(info["bytes"] for info in files.values())
                    progress(total, total, "")
                return dest
            if repair is not True:
                raise ValueError("既存モデルが固定版と一致しません。上書きは行いません。")
            before = dest.stat()
            replace_existing = True
        stage_home = _directory(cache / ".acquire")
        stage = _directory(_directory(stage_home / mode) / revision)
        # A single scratch file is never treated as a completed staged file.
        scratch = stage.with_name(f"{revision}.part")
        if _kind(scratch) is not None:
            if _kind(scratch) != stat.S_IFREG:
                raise ValueError("モデル取得用一時ファイルが不正です。")
            scratch.unlink()
        if not _inventory(stage) <= set(files):
            raise ValueError("取得途中のフォルダに固定版の対象外ファイルがあります。")
        ready = {name for name, info in files.items() if _matches(stage / name, info, cancel)}
        total = sum(info["bytes"] for info in files.values())
        done = sum(files[name]["bytes"] for name in ready)
        missing = total - done
        if _disk(stage).free < missing:
            raise OSError(f"モデル取得の空き容量不足: 残り {missing:,} バイト必要です。")
        if progress:
            progress(done, total, "")
        for name, info in files.items():
            if name in ready:
                continue
            _interrupt(cancel)
            target = stage
            parts = name.split("/")
            for part in parts[:-1]:
                target = _directory(target / part)
            target /= parts[-1]
            request = Request(url_base + quote(name, safe="/"), headers={"Accept-Encoding": "identity"})
            h, count, last = sha256(), 0, monotonic()
            try:
                with get(request, timeout=20) as response, scratch.open("xb") as output:
                    _allowed(response.geturl())
                    size = response.headers.get("Content-Length")
                    if response.status != 200 or (size is not None and int(size) != info["bytes"]):
                        raise ValueError(f"モデルの取得応答が不正です: {name}")
                    for chunk in iter(lambda: response.read(BLOCK), b""):
                        _interrupt(cancel)
                        count += len(chunk)
                        if count > info["bytes"]:
                            raise ValueError(f"モデルのサイズが一致しません: {name}")
                        output.write(chunk)
                        h.update(chunk)
                        if progress and monotonic() - last >= 0.25:
                            progress(done + count, total, name)
                            last = monotonic()
                    if count != info["bytes"] or h.hexdigest() != info["sha256"]:
                        raise ValueError(f"モデルの内容が固定版と一致しません: {name}")
                    output.flush()
                    os.fsync(output.fileno())
                scratch.replace(target)
            finally:
                scratch.unlink(missing_ok=True)
            done += count
            if progress:
                progress(done, total, name)
        _interrupt(cancel)
        # Check the complete on-disk set again before an atomic directory rename.
        verify_snapshot(stage_home, mode, _registry=_registry, cancel=cancel)
        _interrupt(cancel)
        if replace_existing:
            if _kind(dest) != stat.S_IFDIR or not os.path.samestat(dest.stat(), before):
                raise FileExistsError("取得中に保存先が変わりました。既存モデルは変更しません。")
            # Preserve the entire old directory in a unique container on the same volume.
            backup = dest.with_name(f".repair-backup-{uuid4().hex}")
            backup.mkdir()
            original = backup / revision
            dest.rename(original)
            try:
                stage.rename(dest)
            except OSError:
                if _kind(dest) is None:
                    original.rename(dest)
                raise
        else:
            if _kind(dest) is not None:
                raise FileExistsError("取得中に保存先が作成されました。既存モデルは変更しません。")
            stage.rename(dest)
        return dest
