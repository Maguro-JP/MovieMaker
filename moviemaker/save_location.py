"""Shared destination defaults for the two native MP4 save controls."""
from contextlib import contextmanager
from datetime import datetime
import errno
import os
from pathlib import Path

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QMessageBox

from . import debuglog
from .atomic_output import PREFIX

DEFAULT_VIDEO_FOLDER = "video/default-folder"
RECENT_VIDEO_FOLDER = "video/recent-folder"
NO_SPACE = "No space left on device"  # 空きが足りないときに ffmpeg が書く文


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


def picking_folder(settings, kind):
    """素材（kind は "material"）か BGM（"music"）を選ぶ窓が、始めに開く場所。前に選んだ場所を先に使う。

    渡さないと、アプリを動かしているフォルダーから始まり、作った動画の場所まで自分でたどることになる。"""
    saved = existing_folder(settings.value(f"video/{kind}-folder", "", type=str))
    if not saved and kind == "music":
        saved = existing_folder(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.MusicLocation))
    return str(saved or video_folder(settings))


def remember_picked(settings, kind, path):
    settings.setValue(f"video/{kind}-folder", str(Path(path).parent))


def remember_video(settings, path):
    folder = existing_folder(Path(path).parent)
    if folder and Path(path).is_file():
        settings.setValue(RECENT_VIDEO_FOLDER, str(folder))


def project_name(parent, path, suffix):
    """保存の窓で決めた名前に、無ければ拡張子を足して返す。上書きしないときは空の文字列を返す。

    保存の窓が上書きを確かめるのは、打った名前のファイルだけ。拡張子を足した名前が既にあれば、ここで確かめる。"""
    if path.lower().endswith(".json"):
        return path
    path += suffix
    if os.path.lexists(path) and QMessageBox.question(
            parent, "上書きの確認", f"{Path(path).name} は既にあります。上書きしますか？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
        return ""
    return path


def save_error_message(path, exc):
    """保存に失敗した理由を、一時ファイル名や英語の説明ではなく日本語で返す。"""
    folder = str(Path(path).parent)
    if isinstance(exc, FileNotFoundError):
        return (f"保存先のフォルダーが見つかりません: {folder}\n"
                "フォルダーが移動・削除されていないか確かめるか、別の場所を選んで保存し直してください。")
    if isinstance(exc, PermissionError):
        return (f"保存先に書き込む権限がありません: {folder}\n"
                "ドキュメントなど書き込めるフォルダーを選ぶか、ファイルを開いているほかのアプリを閉じてから保存し直してください。")
    if isinstance(exc, OSError) and getattr(exc, "errno", None) == 28:
        return (f"保存先のディスクに空きがありません: {folder}\n"
                "不要なファイルを消して空きを作るか、別のドライブを選んで保存し直してください。")
    if isinstance(exc, OSError):
        return (f"保存できませんでした: {Path(path).name}\n"
                f"理由: {exc.strerror or exc}\n別の場所を選んで保存し直してください。")
    return str(exc)


def missing_folder(path):
    """保存先 path のフォルダーが無ければ、その説明を返す。あれば空の文字列を返す。"""
    folder = Path(path).absolute().parent
    return "" if existing_folder(folder) else save_error_message(folder / Path(path).name, FileNotFoundError())


def full_folder_message(working, folder=""):
    """作業用のフォルダー working（か、保存先 folder）に空きが無いときの説明。"""
    places = f"作業用のフォルダー（{working}）" + (f"か、保存先（{folder}）" if folder else "")
    return f"{places}のドライブに空きがありません。\n不要なファイルを消して空きを作ってから、もう一度作成してください。"


@contextmanager
def saving(path=None, working=None):
    """動画を作って保存する間の失敗を、理由と次にすることの分かる日本語の ValueError に替える。

    path は保存先、working は作業用のフォルダー。どちらも、この間に書き込む物だけを渡す。
    ffmpeg の失敗は英語の文で届き、作りかけのファイルの名前も入っているので、そのまま見せない。元の文はログに残す。
    保存に関係のない失敗と、中止、同じ名前の動画があるときの断りは、そのまま通す。"""
    try:
        yield
    except (InterruptedError, FileExistsError):
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        full = (getattr(exc, "errno", None) == errno.ENOSPC or getattr(exc, "winerror", None) in (39, 112)
                or NO_SPACE in str(exc))
        message = ""
        if full and working:
            message = full_folder_message(working, Path(path).absolute().parent if path else "")
        elif full and path:
            message = save_error_message(path, OSError(errno.ENOSPC, ""))
        elif path:
            message = missing_folder(path)
            if not message and PREFIX in str(exc):
                message = (save_error_message(path, exc) if isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError)
                           else f"保存できませんでした: {Path(path).name}\n保存先（{Path(path).absolute().parent}）に"
                                "書き込めるか確かめるか、別の場所を選んで保存し直してください。")
        if not message:
            raise
        debuglog.write("動画を保存できませんでした", str(exc))
        raise ValueError(message) from exc


def selected_mp4(path):
    if not path.lower().endswith(".mp4"):
        path += ".mp4"
    if os.path.lexists(path):
        raise FileExistsError("同名の動画を上書きしません。別のファイル名を指定してください: " + path)
    return path
