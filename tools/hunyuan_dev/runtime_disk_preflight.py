"""Compressed wheel staging only; not an installation or model disk estimate."""
from dataclasses import dataclass
from pathlib import Path
import shutil

@dataclass(frozen=True)
class DownloadSpace:
    needed: int
    available: int
    missing: tuple[str, ...]

    @property
    def enough(self):
        return self.available >= self.needed

def preflight(wheelhouse, sizes, verified, *, disk_usage=shutil.disk_usage):
    if not sizes or any(type(v) is not int or v <= 0 for v in sizes.values()):
        raise ValueError("必要なパッケージのサイズが確認できません。")
    wheelhouse = Path(wheelhouse)
    anchor = wheelhouse
    while not anchor.exists() and anchor.parent != anchor:
        anchor = anchor.parent
    if not anchor.is_dir():
        raise ValueError("パッケージ保存先の空き容量を確認できません。")
    missing = tuple(name for name,n in sizes.items()
                    if not verified(wheelhouse / name,n))
    return DownloadSpace(sum(sizes[name] for name in missing),disk_usage(anchor).free,missing)
