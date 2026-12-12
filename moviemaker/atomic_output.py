"""既存ファイルを守り、完成時だけ保存先に反映する。"""
import os
from pathlib import Path
import tempfile


def atomic_output(path, write, suffix, *, publish=None):
    destination = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=".moviemaker-", suffix=suffix, dir=destination.parent)
    os.close(fd)
    try:
        write(tmp)
        (publish if publish is not None else os.replace)(tmp, destination)
    finally:
        Path(tmp).unlink(missing_ok=True)
