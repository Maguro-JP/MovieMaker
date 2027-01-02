"""Opt-in Dev acquisition for pinned LongCat files; never signals GPU readiness."""
from dataclasses import dataclass
import json
from pathlib import Path

from moviemaker import video_model_store as store

from .check_longcat_files import selected

REPOSITORY = "meituan-longcat/LongCat-Video"
REVISION = "03b55529b1d1d4045f5fbe14d65c8c6e8116b278"
MANIFEST = Path(__file__).with_name("longcat-video-files.json")


@dataclass(frozen=True)
class Artifact:
    path: str
    size: int
    sha256: str


def files(profile="base"):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if (manifest["repo"], manifest["revision"]) != (REPOSITORY, REVISION):
        raise ValueError("LongCat model manifest does not match the pinned source")
    return tuple(Artifact(r["path"], r["size"], r["sha256"])
                 for r in selected(manifest, profile))


def snapshot_root(cache):
    return (Path(cache).expanduser().resolve()
            / "moviemaker-video" / "meituan-longcat--LongCat-Video" / REVISION)


def _open(artifact, start=0):
    return store._request_stream(artifact, start=start, repository=REPOSITORY,
                                 revision=REVISION)


def acquire(*, cache, confirmed_revision, profile="base", progress=None, cancel=None):
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("Confirm the pinned LongCat revision before acquisition")
    root = snapshot_root(cache)
    return store._install(root, files(profile), _open, progress, cancel, resume=_open)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, help="Shared model base directory")
    parser.add_argument("--profile", choices=("base", "with-lora"), default="base")
    parser.add_argument("--confirm-revision", help="Without this option, show the plan only")
    args = parser.parse_args(argv)
    rows = files(args.profile)
    print(f"{len(rows)} files / {sum(row.size for row in rows):,} B")
    print(f"Source: {REPOSITORY}@{REVISION}")
    print(f"Destination: {snapshot_root(args.cache)}")
    if args.confirm_revision is None:
        print("Plan only. No downloads. Runtime not verified.")
        return 0
    try:
        result = acquire(cache=args.cache, confirmed_revision=args.confirm_revision,
                         profile=args.profile)
    except (OSError, store.ModelStoreError) as e:
        parser.exit(1, f"{e}\n")
    print(f"Verified files: {len(result)}. Runtime not verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
