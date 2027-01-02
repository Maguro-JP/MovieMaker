"""Check additional slot space without modifying or removing the active runtime."""
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile
import shutil

VENV_MARGIN = 256 * 1024**2
MAX_EXPANDED = 32 * 1024**3

@dataclass(frozen=True)
class SlotSpace:
    expanded: int
    reserved: int
    free: int

def preflight_slot(root, wheels, *, disk_usage=shutil.disk_usage):
    """Conservative working budget: installed plus pip staging, not model space."""
    root = Path(root).absolute()
    parent = root
    while not parent.exists():
        if parent == parent.parent:
            raise OSError("専用環境の保存先が利用できません。")
        parent = parent.parent
    if not parent.is_dir():
        raise OSError("専用環境の保存先がフォルダーではありません。")
    expanded = 0
    try:
        for wheel in wheels:
            with ZipFile(wheel) as z:
                for entry in z.infolist():
                    if not entry.is_dir():
                        expanded += ((entry.file_size + 4095) // 4096) * 4096
                        if expanded > MAX_EXPANDED:
                            raise ValueError("ランタイムの展開サイズが上限を超えています。")
    except BadZipFile as exc:
        raise ValueError("ランタイムのパッケージを開けません。") from exc
    reserved = expanded * 2 + VENV_MARGIN
    free = disk_usage(parent).free
    if free < reserved:
        raise OSError(f"専用環境の展開容量不足: 必要 {reserved}、空き {free} バイト")
    return SlotSpace(expanded, reserved, free)
