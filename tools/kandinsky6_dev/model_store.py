"""Offline inventory and verification for the isolated Kandinsky Lite Dev adapter."""
import argparse
import hashlib
import json
from pathlib import Path

MANIFEST_PATH = Path(__file__).with_name("manifest.json")


def inventory():
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def check_file(root, entry, *, check_cancel=None):
    """Return ready, missing or invalid; never modify the model directory."""
    if check_cancel is not None:
        check_cancel()
    path = root
    try:
        for part in entry["path"].split("/"):
            path = path / part
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                return "invalid"
        st = path.stat()
        if not path.is_file() or st.st_size != entry["bytes"]:
            return "invalid"
        algorithm = entry["algorithm"]
        if algorithm == "sha256":
            digest = hashlib.sha256()
        elif algorithm == "git-blob-sha1":
            digest = hashlib.sha1(usedforsecurity=False)
            digest.update(f"blob {st.st_size}\0".encode("ascii"))
        else:
            return "invalid"
        total = 0
        with path.open("rb") as stream:
            while True:
                if check_cancel is not None:
                    check_cancel()
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                digest.update(chunk)
        return "ready" if total == st.st_size and digest.hexdigest() == entry["digest"] else "invalid"
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "invalid"


def verify(root, manifest, *, check_cancel=None):
    return {entry["path"]: check_file(Path(root), entry, check_cancel=check_cancel)
            for entry in manifest["files"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, nargs="?", help="prepared pinned snapshot to check")
    args = parser.parse_args()
    manifest = inventory()
    if args.model_dir is None:
        print(json.dumps(manifest))
        return 0
    states = verify(args.model_dir, manifest)
    print(json.dumps(states))
    return 0 if all(state == "ready" for state in states.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
