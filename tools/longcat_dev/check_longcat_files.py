"""Offline file plan/verification for the experimental LongCat-Video base model.

This module does not download, contact a service, or mark a runtime ready.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


def selected(manifest, profile):
    if profile not in {"base", "with-lora"}:
        raise ValueError("unknown LongCat file profile")
    rows = [row for row in manifest["files"]
            if row["group"] == "base" or profile == "with-lora"]
    if not rows or len({row["path"] for row in rows}) != len(rows):
        raise ValueError("empty or duplicate file list")
    for row in rows:
        name = row["path"]
        path = PurePosixPath(name)
        if (str(path) != name or path.is_absolute() or len(path.parts) != 2
                or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", x) or x in {".", ".."} for x in path.parts)
                or row["group"] not in {"base", "lora"}
                or type(row["size"]) is not int or row["size"] <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])):
            raise ValueError("invalid pinned file entry")
    return rows


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(root, rows):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("model root must be a directory")
    problems = []
    checked = 0
    for row in rows:
        name = row["path"]
        path = root.joinpath(*PurePosixPath(name).parts)
        try:
            # Do not verify a redirected child directory or file as installed.
            if path.resolve() != path or path.is_symlink() or path.parent.is_symlink():
                state = "redirected"
            elif not path.is_file():
                state = "missing"
            elif path.stat().st_size != row["size"]:
                state = "size_mismatch"
            elif _digest(path) != row["sha256"]:
                state = "digest_mismatch"
            else:
                checked += 1
                continue
        except (OSError, RuntimeError):
            state = "unreadable"
        problems.append({"path": name, "state": state})
    return {"files_ok": not problems, "verified_files": checked, "problems": problems}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("base", "with-lora"), default="base")
    parser.add_argument("--verify", type=Path, metavar="MODEL_DIR")
    args = parser.parse_args(argv)
    manifest = json.loads(Path(__file__).with_name("longcat-video-files.json").read_text(encoding="utf-8"))
    rows = selected(manifest, args.profile)
    out = {"model": manifest["repo"], "revision": manifest["revision"], "profile": args.profile,
           "file_count": len(rows), "total_bytes": sum(row["size"] for row in rows),
           "gpu_tested": False, "runtime_ready": False}
    if args.verify is not None:
        try:
            out.update(verify(args.verify, rows))
        except (OSError, ValueError):
            parser.error("model directory is not available")
    print(json.dumps(out, ensure_ascii=False))
    return int(out.get("files_ok") is False)


if __name__ == "__main__":
    raise SystemExit(main())
