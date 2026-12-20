"""Consented acquisition for the pinned Kandinsky Lite Dev snapshot."""
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from moviemaker import video_model_store as store

from .model_store import inventory

REPOSITORY = "kandinskylab/Kandinsky-6.0-Lite-distill-5s-Diffusers"
REVISION = "4c487e8b4aeeb9059e5a77905aa2ddb59ec28f81"


@dataclass(frozen=True)
class Artifact:
    path: str
    size: int
    sha256: str

    def __post_init__(self):
        if (any(not part or part in {".", ".."} or not all(c.isascii() and (c.isalnum() or c in "._-") for c in part)
                for part in self.path.split("/"))
                or PurePosixPath(self.path).suffix not in {".safetensors", ".json", ".txt", ".jinja"}
                or type(self.size) is not int or self.size < 1
                or len(self.sha256) != 64 or any(c not in "0123456789abcdef" for c in self.sha256)):
            raise ValueError("Invalid Kandinsky file inventory entry.")


def files():
    manifest = inventory()
    if (manifest["model"], manifest["revision"]) != (REPOSITORY, REVISION):
        raise store.ModelStoreError("Kandinsky 6 Liteの取得一覧が固定版と一致しません。")
    return tuple(Artifact(row["path"], row["bytes"], row["sha256"]) for row in manifest["files"])


def snapshot_root(cache):
    return (Path(cache).expanduser().resolve() / "moviemaker-video"
            / "kandinskylab--Kandinsky-6.0-Lite-distill-5s-Diffusers" / REVISION)


def _open(artifact, start=0):
    return store._request_stream(artifact, start=start, repository=REPOSITORY, revision=REVISION)


def acquire(*, cache, confirmed_revision, progress=None, cancel=None):
    if confirmed_revision != REVISION:
        raise store.ModelStoreError("Kandinsky 6 Liteのこの版の取得を確認してください。")
    return store._install(snapshot_root(cache), files(), _open, progress, cancel, resume=_open)
