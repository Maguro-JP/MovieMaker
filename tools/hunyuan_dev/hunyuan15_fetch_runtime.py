"""Fetch only app-pinned runtime wheels. Do not fetch model weights here."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
from time import monotonic
from runtime_disk_preflight import preflight
import tempfile
from urllib.parse import unquote,urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request

ORIGINS = {"files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org"}
WHEEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.+!-]{1,240}\.whl\Z")
DIGEST = re.compile(r"[a-f0-9]{64}\Z")
BLOCK = 1024*1024
LIMIT = 5*1024**3


def allowed(url):
    p = urlsplit(url)
    if (p.scheme != "https" or p.netloc not in ORIGINS or p.query or p.fragment):
        raise ValueError("許可されていない取得元です。")
    return p


class Redirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        allowed(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("ランタイムの取得を中止しました。")


def _verify(path, expected, cancel):
    if path.is_symlink():
        raise ValueError("シンボリックリンクのパッケージは使用できません。")
    if not path.is_file() or path.stat().st_size > LIMIT:
        return False
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(BLOCK),b""):
            _check(cancel)
            digest.update(chunk)
    return digest.hexdigest() == expected


def acquire(wheelhouse, sources, *, sizes=None, cancel=None, progress=None,
            byte_progress=None, opener=None, disk_usage=shutil.disk_usage):
    if not isinstance(sources,dict) or not sources:
        raise ValueError("固定済みのパッケージ一覧が必要です。")
    wheelhouse = Path(wheelhouse)
    lock = {}
    for name, source in sources.items():
        if (not WHEEL.fullmatch(name) or not DIGEST.fullmatch(source["sha256"])
                or unquote(allowed(source["url"]).path.rsplit("/",1)[1]) != name):
            raise ValueError("固定パッケージ一覧が不正です。")
        lock[name] = source["sha256"]
    _check(cancel)
    verified = None
    needed, transferred = None, 0
    if sizes is not None:
        if set(sizes) != set(lock) or any(type(v) is not int or v > LIMIT for v in sizes.values()):
            raise ValueError("固定パッケージとサイズ一覧が一致しません。")
        def already(path, n):
            return (not path.is_symlink() and path.is_file() and path.stat().st_size == n
                    and _verify(path, lock[path.name], cancel))
        space = preflight(wheelhouse,sizes,already,disk_usage=disk_usage)
        if not space.enough:
            raise OSError(f"ダウンロード用の空き容量不足: 必要 {space.needed}、空き {space.available} バイト")
        verified = set(lock) - set(space.missing)
        needed = space.needed
    if byte_progress:
        byte_progress(0, needed)
    wheelhouse.mkdir(parents=True,exist_ok=True)
    get = opener or build_opener(Redirects()).open
    for i,(name, digest) in enumerate(lock.items(),1):
        _check(cancel)
        dst = wheelhouse / name
        if (name in verified if verified is not None else _verify(dst,digest,cancel)):
            if progress:
                progress(i,len(lock),name,"cached")
            continue
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=wheelhouse,prefix=".wheel-",suffix=".part",delete=False) as out:
                temp = Path(out.name)
                actual, total = sha256(), 0
                expected = sizes[name] if sizes is not None else None
                last_report = monotonic()
                req = Request(sources[name]["url"],headers={"Accept-Encoding":"identity"})
                with get(req,timeout=20) as response:
                    allowed(response.geturl())
                    length = response.headers.get("Content-Length")
                    if length is not None and not 0 < int(length) <= LIMIT:
                        raise ValueError("パッケージのサイズが不正です。")
                    if expected is not None and length is not None and int(length) != expected:
                        raise ValueError("パッケージの申告サイズが固定サイズと違います。")
                    while True:
                        _check(cancel)
                        chunk = response.read(BLOCK)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > LIMIT or (length is not None and total > int(length)) or (expected is not None and total > expected):
                            raise ValueError("パッケージが申告サイズを超えました。")
                        actual.update(chunk)
                        out.write(chunk)
                        # Never present 100% before a file clears its hash check.
                        now = monotonic()
                        if byte_progress and now - last_report >= .10 and (expected is None or total < expected):
                            byte_progress(transferred + total, needed)
                            last_report = now
                if (length is not None and total != int(length)) or (expected is not None and total != expected) or actual.hexdigest() != digest:
                    raise ValueError(f"パッケージが照合できません: {name}")
            _check(cancel)
            os.replace(temp,dst)
            transferred += total
            if byte_progress:
                byte_progress(transferred, needed)
            if progress:
                progress(i,len(lock),name,"verified")
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    return lock

