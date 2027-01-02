"""Verify exact local Hunyuan Dev snapshots; never performs network calls."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat


def _snapshot_inventory(cache, mode, *, _registry=None, cancel=None):
    if mode not in ("text","image"):
        raise ValueError("unknown mode")
    registry=Path(_registry) if _registry is not None else Path(__file__).with_name("hunyuan15_snapshots.json")
    entry=json.loads(registry.read_text(encoding="utf-8"))[mode]
    revision=entry["revision"]
    if len(revision)!=40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("invalid pinned revision")
    home=Path(cache).absolute()
    dest=home / mode / revision
    for p in (home, home/mode, dest):
        if p.is_symlink() or not p.is_dir() or getattr(p.lstat(), "st_file_attributes", 0) & 0x400:
            raise ValueError("snapshot is missing or not managed")
    seen=set()
    def interrupted():
        if cancel is not None and cancel():
            raise InterruptedError("モデルの確認を中止しました。")
    for path in dest.rglob("*"):
        interrupted()
        if path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & 0x400:
            raise ValueError("snapshot contains a symbolic link")
        kind=path.stat().st_mode
        if stat.S_ISDIR(kind):
            continue
        if not stat.S_ISREG(kind):
            raise ValueError("snapshot contains a non-file")
        seen.add(path.relative_to(dest).as_posix())
    if seen != set(entry["files"]):
        raise ValueError("snapshot file list does not match the pinned release")
    return dest, entry["files"]


def _checked_files(dest, files):
    for path,info in files.items():
        rel=PurePosixPath(path)
        if rel.is_absolute() or any(p in ("..",".") for p in rel.parts):
            raise ValueError("invalid snapshot entry")
        file=dest.joinpath(*rel.parts)
        if file.stat().st_size != info["bytes"]:
            raise ValueError(f"snapshot file does not match: {path}")
        yield path,file,info


def check_snapshot_presence(cache, mode, *, _registry=None):
    """Check presence and lengths without opening or hashing model files."""
    dest,files=_snapshot_inventory(cache, mode, _registry=_registry)
    for _ in _checked_files(dest,files):
        pass
    return dest


def verify_snapshot(cache, mode, *, _registry=None, cancel=None):
    dest,files=_snapshot_inventory(cache, mode, _registry=_registry, cancel=cancel)
    for path,file,info in _checked_files(dest,files):
        with file.open("rb") as fp:
            h = hashlib.sha256()
            for chunk in iter(lambda: fp.read(1024 * 1024), b""):
                if cancel is not None and cancel():
                    raise InterruptedError("モデルの確認を中止しました。")
                h.update(chunk)
            if h.hexdigest() != info["sha256"]:
                raise ValueError(f"snapshot file does not match: {path}")
    return dest
