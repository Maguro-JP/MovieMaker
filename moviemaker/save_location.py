"""Shared destination defaults for the two native MP4 save controls."""
from datetime import datetime
import os
from pathlib import Path

from PySide6.QtCore import QStandardPaths

DEFAULT_VIDEO_FOLDER = "video/default-folder"
RECENT_VIDEO_FOLDER = "video/recent-folder"


def existing_folder(raw):
    try:
        p = Path(raw or "")
        return p if p.is_absolute() and p.is_dir() else None
    except (OSError, TypeError, ValueError):
        return None


def video_folder(settings):
    for key in (DEFAULT_VIDEO_FOLDER, RECENT_VIDEO_FOLDER):
        saved = existing_folder(settings.value(key, "", type=str))
        if saved:
            return saved
    movies = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.MoviesLocation)
    return existing_folder(movies) or Path.home()


def save_suggestion(settings, now=None):
    folder = video_folder(settings)
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    base = f"MovieMaker_{stamp}"
    path = folder / f"{base}.mp4"
    index = 1
    while os.path.lexists(path):
        index += 1
        path = folder / f"{base}_{index:02d}.mp4"
    return str(path)


def remember_video(settings, path):
    folder = existing_folder(Path(path).parent)
    if folder and Path(path).is_file():
        settings.setValue(RECENT_VIDEO_FOLDER, str(folder))


def selected_mp4(path):
    if not path.lower().endswith(".mp4"):
        path += ".mp4"
    if os.path.lexists(path):
        raise FileExistsError("同名の動画を上書きしません。別のファイル名を指定してください: " + path)
    return path
