"""ファイルを消す前の判定と、ごみ箱への移動。アプリが利用者のファイルを消す画面は、必ずここを通す。

消してよい物は、次の 2 つだけ。どちらでもない物は Refused で断る。
  - made_video: このアプリが作った記録のある動画と、名前の決まった控え
  - inside: このアプリの置き場（root）の中の物。置き場そのもの、外、リンクの先、ドライブの根は断る
判定は、調べたときと消す直前の 2 回通す。選んでいる間に、同じ名前の別の物に替わることがあるため。
作業用のフォルダーは、TEMP のようにほかのアプリも使う場所に作る。名前だけでは持ち主を言い切れないので、作ったときに
目印のファイルを置く（own_work）。
"""
from __future__ import annotations

import errno
import os
import stat
import time
from dataclasses import dataclass
from pathlib import Path

VIDEO = ".mp4"
REMOVING = ".moviemaker-removing"  # 消している途中のフォルダーの名前の終わり。途中で止まった物を、使える物と間違えないための印

OWNER, OWNER_TEXT = ".moviemaker-work", "MovieMaker の作業用のフォルダーです。作成が終わると要りません。\n"

BUSY = "ほかのアプリか、再生の窓で使っています。閉じてから、もう一度削除してください。"
READ_ONLY = "変更を許可されていない場所にあるため、消せません。"
NO_TRASH = "この場所では、ごみ箱を使えません。"
GONE = "ファイルが、もうありません。"
CHANGED = "調べたあとに中身が替わったため、消していません。"
REPLACED = "作ったあとに別の動画に替わっているため、消していません。"


class Refused(ValueError):
    """消してはいけない物か、消せない物。文は、そのまま画面に出せる理由。"""


class Busy(Refused):
    pass


class NoTrash(Refused):
    pass


class Gone(Refused):
    pass


def is_link(info):
    """リンクか、Windows のジャンクションか。OneDrive の、まだ手元に無いファイルの印は、リンクと数えない。"""
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0) & 0x20000000)


def same_name(path):
    """同じ場所かを比べるための書き方。Windows では、大文字と小文字、区切りの違いを無くす。"""
    return os.path.normcase(os.path.abspath(path))


def own_work(folder):
    """作ったばかりの作業用のフォルダーに、このアプリの物だという目印を置く。渡された物（場所か TemporaryDirectory）を、そのまま返す。

    置けなくても作成は続ける。目印が無いと、「片付け」で初めから印が付かないだけ。"""
    try:
        Path(folder if isinstance(folder, (str, os.PathLike)) else folder.name).joinpath(OWNER).write_text(OWNER_TEXT, encoding="utf-8")
    except (OSError, TypeError):
        pass
    return folder


def is_own_work(folder):
    """目印のある、このアプリの作業用のフォルダーか。"""
    path = Path(folder) / OWNER
    try:
        return stat.S_ISREG(os.lstat(path).st_mode) and path.read_text(encoding="utf-8") == OWNER_TEXT
    except (OSError, ValueError):
        return False


def _clean(path):
    """書き方のおかしい場所を断る。".." をたどると、置き場の外へ出られるため。"""
    text = os.fspath(path)
    if not text or "\0" in text or ".." in Path(text).parts or not os.path.isabs(text):
        raise Refused(f"場所を確かめられないため、消していません: {text!r}")
    return Path(text)


def _too_high(path):
    """ドライブの根、利用者のフォルダー、その親など、中身ごと任せてはいけない場所か。"""
    name = Path(same_name(path))
    if name == Path(name.anchor) or os.path.ismount(name):
        return True
    known = [os.environ.get(key) for key in ("USERPROFILE", "LOCALAPPDATA", "APPDATA", "ProgramData", "ProgramFiles", "SystemRoot")]
    try:
        known.append(str(Path.home()))
    except RuntimeError:
        pass
    return any(name == place or name in place.parents for place in (Path(same_name(k)) for k in known if k))


def inside(path, root):
    """root の中にあり、途中にリンクの無い path を返す。違えば Refused。path そのものがリンクでも断る。"""
    path, root = _clean(path), _clean(root)
    if _too_high(root) or _too_high(os.path.realpath(root)):
        raise Refused(f"この場所は、片付けの置き場にできません: {root}")
    here, top = Path(same_name(path)), Path(same_name(root))
    if here == top or top not in here.parents:
        raise Refused(f"このアプリの置き場の外なので、消していません: {path}")
    place = path
    for _ in range(len(here.parts) - len(top.parts)):
        try:
            info = os.lstat(place)
        except FileNotFoundError:
            raise Gone(GONE) from None
        except NotADirectoryError:
            raise Gone(GONE) from None
        except OSError:
            raise Refused(f"場所を確かめられないため、消していません: {path}") from None
        if is_link(info) or os.path.ismount(place):
            raise Refused(f"別の場所へのリンクなので、消していません: {place}")
        place = place.parent
    return path


def _plain_file(path):
    path = _clean(path)
    try:
        info = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        raise Gone(GONE) from None
    except PermissionError:
        raise Refused(READ_ONLY) from None
    except OSError as exc:
        raise Refused(f"ファイルを確かめられません（{exc.strerror}）。") from None
    if is_link(info):
        raise Refused("別の場所へのリンクなので、消していません。")
    if not stat.S_ISREG(info.st_mode):
        raise Refused("ファイルではないので、消していません。")
    return path


def made_video(path, made, size=None):
    """このアプリが作った動画か。made は、作った記録のある場所の一覧。素材として足しただけの動画は、記録に無いので断る。

    size は、記録にある大きさ。同じ名前の別の動画に替わっていれば断る。"""
    path = _plain_file(path)
    if path.suffix.lower() != VIDEO or same_name(path) not in {same_name(each) for each in made}:
        raise Refused("このアプリで作った記録が無い動画なので、消していません。")
    if size and os.lstat(path).st_size != size:
        raise Refused(REPLACED)
    return path


def beside(path, video):
    """動画と同じフォルダー（か、その「素材」）にあり、名前が動画と組の控えか。"""
    path, video = _plain_file(path), Path(video)
    here = path.parent
    if here.name == "素材":
        if not (path.name.startswith("元の脚本-") and path.name.endswith(".story.json")) or is_link(os.lstat(here)):
            raise Refused("この動画の控えではないので、消していません。")
        here = here.parent
    elif path.name not in {video.stem + end for end in (".motion.json", ".movie.json", ".story.json")}:
        raise Refused("この動画の控えではないので、消していません。")
    if same_name(here) != same_name(video.parent):
        raise Refused("この動画の控えではないので、消していません。")
    return path


def mark(path):
    """中身が替わったことを見分ける印。"""
    info = os.lstat(path)
    return info.st_dev, info.st_ino, info.st_mtime_ns, 0 if stat.S_ISDIR(info.st_mode) else info.st_size


def why_not(path):
    """消せなかった path の理由。Windows では、同じ名前への変更で、使用中かどうかが分かる（中身は変わらない）。"""
    try:
        os.lstat(path)
    except OSError:
        return Gone(GONE)
    if not os.access(Path(path).parent, os.W_OK):
        return Refused(READ_ONLY)
    try:
        os.rename(path, path)
    except OSError as exc:
        return _reason(exc)
    return None


def _reason(exc):
    if isinstance(exc, FileNotFoundError):
        return Gone(GONE)
    if getattr(exc, "winerror", None) in (32, 33) or exc.errno in (errno.EBUSY, errno.ETXTBSY):
        return Busy(BUSY)
    if isinstance(exc, PermissionError) or exc.errno in (errno.EROFS, errno.EPERM):
        return Refused(READ_ONLY)
    return Refused(f"消せませんでした（{exc.strerror or exc}）。")


def to_trash(path):
    """path をごみ箱へ移し、ごみ箱の中の場所を返す（OS が教えないときは空）。判定を通した物だけを渡す。

    ごみ箱の無い場所では何も消さず、NoTrash を出す。"""
    from PySide6.QtCore import QFile
    file = QFile(str(path))
    if file.moveToTrash():
        kept = file.fileName()
        return kept if kept and same_name(kept) != same_name(path) else ""
    raise why_not(path) or NoTrash(NO_TRASH)


@dataclass(frozen=True)
class Moved:
    """ごみ箱へ移した物。kept は、ごみ箱の中の場所（分からなければ空）。"""
    path: str
    kept: str


def put_back(moved):
    """ごみ箱から、元の場所へ戻す。同じ名前の物が新しくできていたら、上書きしない。"""
    if not moved.kept or not os.path.lexists(moved.kept):
        raise Gone("ごみ箱の中の場所が分からないため、戻せませんでした。")
    if os.path.lexists(moved.path):
        raise Refused(f"同じ名前のファイルがあるため、戻していません: {moved.path}")
    Path(moved.path).parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(moved.kept, moved.path)
    except OSError as exc:
        raise _reason(exc) from None
    _forget_trash_note(Path(moved.kept))


def _forget_trash_note(kept):
    """戻した物の、ごみ箱の中の記録を消す。残すと、中身の無い項目が、ごみ箱に出続ける。"""
    notes = []
    if kept.name.startswith("$R") and any(part.lower() == "$recycle.bin" for part in kept.parts):
        notes.append(kept.with_name("$I" + kept.name[2:]))
    elif kept.parent.name == "files" and (kept.parent.parent / "info").is_dir():
        notes.append(kept.parent.parent / "info" / (kept.name + ".trashinfo"))
    for note in notes:
        try:
            note.unlink(missing_ok=True)
        except OSError:
            pass


def _unlink(path):
    try:
        os.unlink(path)
    except PermissionError:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)  # 読み取り専用の印は、pip が入れる部品にも付いている
        os.unlink(path)


def _unhook(path, info):
    """リンクだけを外す。ジャンクションは、フォルダーとして外す。つながった先には触らない。"""
    os.rmdir(path) if os.path.isdir(path) and not stat.S_ISLNK(info.st_mode) else os.unlink(path)


def _empty(folder, check):
    with os.scandir(folder) as found:
        entries = [entry.path for entry in found]
    for path in entries:
        check()
        info = os.lstat(path)
        if is_link(info):  # つながった先には入らず、リンクだけを外す
            _unhook(path, info)
        elif stat.S_ISDIR(info.st_mode):
            _empty(path, check)
        else:
            _unlink(path)
    os.rmdir(folder)


def erase(path, root, expected=None, check=lambda: None):
    """root の中の path を、ごみ箱に入れずに消す。expected は、調べたときの印（mark）。check は、中止なら例外を出す。

    フォルダーは、先に名前を変える。途中で止まっても、半分だけ残った物を、使える部品と間違えないため。
    ほかのアプリが中のファイルを使っていると、Windows はここで断るので、何も減らない。"""
    path = inside(path, root)
    try:
        if expected is not None and mark(path) != expected:
            raise Refused(CHANGED)
        check()
        if stat.S_ISDIR(os.lstat(path).st_mode):
            going = path
            if not path.name.endswith(REMOVING):
                going = path.with_name(f"{path.name}-{time.time_ns():x}{REMOVING}")
                os.rename(path, going)
            _empty(going, check)
        else:
            _unlink(path)
    except OSError as exc:
        raise _reason(exc) from None


def unhook(path, root):
    """root の中にあるリンクの path を、つながった先に触らずに外す。リンクでない物と、途中にリンクのある物は断る。"""
    path, root = _clean(path), _clean(root)
    if same_name(path.parent) != same_name(root):
        inside(path.parent, root)
    try:
        info = os.lstat(path)
        if not is_link(info):
            raise Refused(CHANGED)
        _unhook(path, info)
    except OSError as exc:
        raise _reason(exc) from None


def size_of(path, check=lambda: None):
    """ファイルかフォルダーの、中身を合わせた大きさと、いちばん新しい変更の時刻。リンクの先は数えない。"""
    info = os.lstat(path)
    if is_link(info):
        return 0, info.st_mtime
    if not stat.S_ISDIR(info.st_mode):
        return info.st_size, info.st_mtime
    total, newest = 0, info.st_mtime
    waiting = [path]
    while waiting:
        check()
        try:
            with os.scandir(waiting.pop()) as found:
                for entry in found:
                    each = entry.stat(follow_symlinks=False)
                    newest = max(newest, each.st_mtime)
                    if is_link(each):
                        continue
                    if stat.S_ISDIR(each.st_mode):
                        waiting.append(entry.path)
                    else:
                        total += each.st_size
        except OSError:
            continue  # 読めない所は数えない。消すときに、理由を伝える
    return total, newest
