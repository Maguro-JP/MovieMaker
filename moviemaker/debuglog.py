"""不具合を利用者が自分で追えるように、起動・AI 処理・例外を 1 つのログに残す。"""
import datetime
import os
import platform
import sys
import traceback
from pathlib import Path

LIMIT = 2_000_000  # 超えたら古い方を .old に回し、ディスクを食い続けない。


def log_dir() -> Path:
    base = os.environ.get("MOVIEMAKER_LOG_DIR")
    if base:
        return Path(base)
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "MovieMaker" / "logs"
    return Path.home() / ".moviemaker" / "logs"


def log_file() -> Path:
    return log_dir() / "moviemaker.log"


def write(title: str, text: str = "") -> None:
    """書けなくてもアプリは止めない。ログのせいで本来の処理を壊さないため。"""
    try:
        path = log_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > LIMIT:
            path.replace(path.with_suffix(".old"))
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with path.open("a", encoding="utf-8") as out:
            out.write(f"[{stamp}] {title}\n")
            if text:
                out.write(text.rstrip() + "\n")
    except OSError:
        pass


def failure(title: str, exc: BaseException) -> None:
    write(title, "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))


def start(version: str) -> None:
    """起動を記録し、受け取られなかった例外もログに残す。入口と画面の両方から呼ばれるので、2 回目は何もしない。"""
    if getattr(sys.excepthook, "writes_to_moviemaker_log", False):
        return
    write("起動", f"MovieMaker {version} / Python {sys.version.split()[0]} / {platform.platform()}"
                 f" / frozen={getattr(sys, 'frozen', False)}")
    previous = sys.excepthook

    def hook(kind, value, tb):
        write("予期しないエラー", "".join(traceback.format_exception(kind, value, tb)))
        previous(kind, value, tb)

    hook.writes_to_moviemaker_log = True
    sys.excepthook = hook
