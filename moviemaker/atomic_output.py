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


def commit_new_file(source, destination):
    """Publish a complete sibling file without replacing a racing writer."""
    if os.name == "nt":
        # MoveFile works without hard links and fails if a destination exists.
        os.rename(source, destination)
    else:
        # POSIX rename may replace an existing file; the hard-link cannot.
        os.link(source, destination)


def publish_new_file(source, destination):
    """Apply the shared exclusive publication rule to MP4 output."""
    try:
        commit_new_file(source, destination)
    except FileExistsError:
        raise FileExistsError("同名の動画を上書きしません。別のファイル名を指定してください: "
                              + str(destination)) from None
