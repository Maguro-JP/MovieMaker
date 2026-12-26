"""作った動画の記録と、動画を消す・名前を変えるときに一緒に動かす物。画面（library_view）は、ここを使う。

「作成履歴」の欄は、いちばん新しい 30 本。こちらは、作った動画と書き出した動画の全部。
記録は、設定の library/items に 1 本ずつ別の名前で置く。1 つの値にまとめると、Windows のレジストリーの値の
大きさの上限に近づき、アプリを 2 つ開いたときに、互いの記録を上書きする。
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

from . import disposal
from .disposal import same_name

ITEMS, FOLDERS, LAST_STORY = "library/items", "library/folders", "story/last"
EXPORTED = "動画編集で書き出し"
FILM = re.compile(r"作品-\d+\.mp4")
SUGGESTED = re.compile(r"MovieMaker_\d{8}_\d{6}(_\d{2,})?\.mp4")  # save_location.save_suggestion が付ける名前
FRESH = 120  # 秒。動画ができた直後に書いた控えは、アプリが書いたままの物。それより後に変わった物は、人が直している


def _key(path):
    return f"{ITEMS}/{sha256(same_name(path).encode('utf-8', 'replace')).hexdigest()[:20]}"


def record(settings, entry):
    """作った動画を記録する。同じ場所の前の記録は、置き換える。"""
    entry = dict(entry)
    try:
        info = os.stat(entry["path"])
        entry.update(size_bytes=info.st_size, made=info.st_mtime)
    except OSError:
        entry.setdefault("made", time.time())
    settings.setValue(_key(entry["path"]), json.dumps(entry, ensure_ascii=False))


def restore(settings, entry):
    """消す前の記録を、そのまま戻す。"""
    settings.setValue(_key(entry["path"]), json.dumps(entry, ensure_ascii=False))


def recorded(settings, path):
    """この場所の動画の記録が、いまあるか。"""
    return settings.contains(_key(path))


def forget(settings, path):
    settings.remove(_key(path))


WORDS = ("engine", "model_path", "model_profile", "reference", "warning", "picture")


def _date(value):
    """日付として書ける時刻か。"""
    try:
        time.localtime(value)
    except (OverflowError, ValueError, OSError):
        return False
    return True


def tidy(entry):
    """記録 1 件を、画面で使える形にする。型の違う項目は、その項目だけを捨てる。1 件の傷みで、一覧の全部を見られなくしない。

    動画の場所の無い物は None。"""
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not entry["path"] or "\0" in entry["path"]:
        return None
    kept = dict(entry)
    if not isinstance(kept.get("prompt"), str):
        kept["prompt"] = ""
    for key in WORDS:
        if key in kept and not isinstance(kept[key], str):
            del kept[key]
    for key in ("made", "size_bytes", "seconds"):
        value = kept.get(key)
        if key in kept and not (type(value) in (int, float) and math.isfinite(value) and 0 <= value < 1e15 and (key != "made" or _date(value))):
            del kept[key]
    return kept


def records(settings, history=()):
    """記録の全部。前の版が残した「作成履歴」だけの動画も入れる。ファイルには触らないので速い。"""
    found = {}
    for entry in reversed(list(history)):
        if entry := tidy(entry):
            found[same_name(entry["path"])] = entry
    settings.beginGroup(ITEMS)
    texts = [settings.value(name, "", type=str) for name in settings.childKeys()]
    settings.endGroup()
    for text in texts:
        try:
            entry = json.loads(text)
        except ValueError:
            continue
        if entry := tidy(entry):
            found[same_name(entry["path"])] = entry
    return list(found.values())


def remember_folder(settings, folder):
    """短編、編集、プロジェクトのあるフォルダーを覚える。動画を素材に使っている編集を、消す前に探すため。"""
    folder = str(folder or "")
    if not folder or not os.path.isabs(folder):
        return
    before = settings.value(FOLDERS, [], type=list)
    if [same_name(each) for each in before[:1]] != [same_name(folder)]:
        settings.setValue(FOLDERS, [folder, *(each for each in before if same_name(each) != same_name(folder))][:40])


def remember_open(settings):
    """最後に開いた短編と、編集を保存したフォルダーを覚える。"""
    story = settings.value(LAST_STORY, "", type=str)
    if story:
        remember_folder(settings, Path(story).parent)
    remember_folder(settings, settings.value("video/edit-folder", "", type=str))


def folders(settings):
    """記録に残っていない動画と、編集を探すフォルダー。"""
    from .save_location import DEFAULT_VIDEO_FOLDER, RECENT_VIDEO_FOLDER
    remember_open(settings)
    names = [settings.value(key, "", type=str) for key in (DEFAULT_VIDEO_FOLDER, RECENT_VIDEO_FOLDER)]
    names += [str(each) for each in settings.value(FOLDERS, [], type=list)]
    return list({same_name(name): name for name in names if name and os.path.isabs(name)}.values())


FILES_AT_MOST = 5000


def _files(folder, end="", missed=None):
    """folder の直下で、名前が end で終わる物。多すぎるときは途中まで。

    missed には、読めないか、途中までしか調べなかったフォルダーを足す。「無い」と「調べていない」を分けるため。"""
    found, whole = [], False
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                if not entry.name.lower().endswith(end):
                    continue
                if len(found) == FILES_AT_MOST:
                    break
                found.append(Path(entry.path))
            else:
                whole = True
    except OSError:
        found = []
    if not whole and missed is not None:
        missed.append(str(folder))
    return found


def is_film(path):
    """短編の完成動画か。編集用の控えと「素材」がそろっている物だけ。"""
    path = Path(path)
    return bool(FILM.fullmatch(path.name)) and path.with_suffix(".movie.json").is_file() and (path.parent / "素材").is_dir()


def discover(places, known=(), check=lambda: None):
    """記録の無い、このアプリの動画。短編の完成動画と、アプリが勧めた名前のまま保存した動画だけを拾う。"""
    known, found = {same_name(each) for each in known}, []
    for folder in places:
        for path in _files(folder):
            check()
            if same_name(path) in known or path.suffix.lower() != ".mp4":
                continue
            film = is_film(path)
            if not film and not SUGGESTED.fullmatch(path.name):
                continue
            try:
                if disposal.is_link(os.lstat(path)):
                    continue
                info = path.stat()
            except OSError:
                continue
            entry = {"path": str(path), "prompt": "", "made": info.st_mtime, "size_bytes": info.st_size}
            if film:
                entry.update(engine="story", prompt=str((_json(path.with_suffix(".story.json")) or {}).get("brief") or ""))
            known.add(same_name(path))
            found.append(entry)
    return found


_read = {}
LARGEST = 64_000_000  # バイト。編集のファイルは、大きくても数 MB
EDIT_WORDS = re.compile(r'"(clips|shots|last_video|movie_version)"')


def _json(path):
    """編集などの JSON を読む。同じファイルは、変わるまで覚えておく。編集のファイルらしいのに読めない物は None。

    ほかのアプリの、JSON でない物は空にする。"""
    try:
        info = os.stat(path)
        stamp = info.st_mtime_ns, info.st_size
        kept = _read.get(str(path))
        if kept and kept[0] == stamp:
            return kept[1]
        ours = str(path).endswith((".movie.json", ".story.json"))
        if info.st_size > LARGEST:
            return None if ours else {}
        text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    except FileNotFoundError:
        return {}
    except OSError:
        return None
    try:
        data = json.loads(text)
        data = data if isinstance(data, dict) else {}
    except (ValueError, RecursionError):
        data = None if ours or EDIT_WORDS.search(text) else {}
    if len(_read) > 2000:
        _read.clear()
    _read[str(path)] = stamp, data
    return data


def used_files(document):
    """編集・短編・プロジェクトの 1 つのファイルが、素材に使っている場所。編集のファイルなのに読めなければ None。"""
    data, folder = _json(document), Path(document).parent
    if data is None:
        return None
    names = []
    for part, keys in ((data.get("clips"), ("path",)), (data.get("shots"), ("source",))):
        for item in part if isinstance(part, list) else ():
            if isinstance(item, dict):
                names += [item.get(key) for key in keys]
    names += [data.get("music"), data.get("reference"), data.get("last_video")]
    return {same_name(folder / name) for name in names if isinstance(name, str) and name}


def uses(paths, places, check=lambda: None, unread=None, missed=None):
    """paths の動画を使っている編集・短編・プロジェクト。{動画の場所: [ファイルの場所]}

    unread には、読めなくて、使っているかを言い切れない編集を足す。missed には、調べきれなかったフォルダーを足す。"""
    wanted = {same_name(path): str(path) for path in paths}
    found = {}
    for folder in {same_name(each): each for each in (*places, *(Path(path).parent for path in paths))}.values():
        for document in _files(folder, ".json", missed):
            check()
            names = used_files(document)
            if names is None:
                if unread is not None:
                    unread.append(str(document))
                continue
            for name in names & wanted.keys():
                found.setdefault(wanted[name], []).append(str(document))
    return found


def companions(video, keep=()):
    """動画と一緒に片付ける控え。動きの設定と、短編の完成動画の控え。人が続きを編集した物と、keep は残す。"""
    video, keep = Path(video), {same_name(each) for each in keep if each}
    found = [video.with_suffix(".motion.json")]
    if is_film(video):
        from .story import original_path
        try:
            done = video.stat().st_mtime
            for end in (".movie.json", ".story.json"):
                copy = video.with_suffix(end)
                if copy.is_file() and abs(copy.stat().st_mtime - done) <= FRESH:
                    found.append(copy)
            if found[-1].name.endswith(".story.json"):
                found.append(original_path(video))
        except OSError:
            pass
    return [path for path in found if path.is_file() and same_name(path) not in keep]


@dataclass
class Result:
    """削除の結果。entry は消した動画の記録、moved はごみ箱へ移した物、error は消せなかった理由。"""
    entry: dict
    moved: list = field(default_factory=list)
    error: Exception | None = None
    stamp: tuple = ()  # 消す前の大きさと時刻。ごみ箱から手で戻した物を、同じ動画だと確かめる


def discard(entries, made, *, keep=(), locked=(), trash=None, forever=False, check=lambda: None, tell=lambda _n: None):
    """動画と控えを、ごみ箱へ移す。forever は、ごみ箱の無い場所で、完全に消すと決めた人の続き。

    locked は、作成や書き出しに使っている途中の物。1 本消せなくても、残りは続ける。"""
    trash, locked, results = trash or disposal.to_trash, {same_name(each) for each in locked if each}, []
    for number, entry in enumerate(entries):
        check()
        tell(number)
        result = Result(entry)
        results.append(result)
        try:
            video = disposal.made_video(entry["path"], made, entry.get("size_bytes"))
            result.stamp = _stamp(video)
            if same_name(video) in locked:
                raise disposal.Busy("作成か書き出しに使っている途中なので、消していません。終わってから削除してください。")
            extra = companions(video, keep)  # 動画が無くなると、組の控えかを確かめられない
            _drop(video, trash, forever, result)
        except disposal.Refused as exc:
            result.error = exc
            continue
        except OSError as exc:  # ネットワークの切断など。残りの動画と、済んだ分の結果を失わない
            result.error = disposal._reason(exc)
            continue
        for path in extra:
            try:
                _drop(disposal.beside(path, video), trash, forever, result)
            except (disposal.Refused, OSError):
                continue  # 控えは小さく、残っても害が無い。動画の削除を失敗にしない
    return results


def _drop(path, trash, forever, result):
    if forever:
        try:
            os.unlink(path)
        except OSError as exc:
            raise disposal._reason(exc) from None
        result.moved.append(disposal.Moved(str(path), ""))
    else:
        result.moved.append(disposal.Moved(str(path), trash(path)))


def _stamp(path):
    info = os.stat(path)
    return info.st_size, info.st_mtime_ns


def _back_already(video, stamp):
    """利用者が、ごみ箱から手で戻してあるか。"""
    try:
        return bool(stamp) and not (video.kept and os.path.lexists(video.kept)) and _stamp(video.path) == stamp
    except OSError:
        return False


def bring_back(result):
    """消した 1 本を、控えと一緒に戻す。動画を戻せなければ、理由を出す。"""
    video, *extra = result.moved
    if not _back_already(video, result.stamp):
        disposal.put_back(video)
    for each in extra:
        try:
            disposal.put_back(each)
        except (disposal.Refused, OSError):
            continue


RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"{name}{n}" for name in ("COM", "LPT") for n in range(1, 10))}


def new_name(video, text):
    """名前を変えたあとの場所。使えない名前は、理由を ValueError で返す。"""
    name = text.strip()
    if name.lower().endswith(".mp4"):
        name = name[:-4].rstrip()
    if not name:
        raise ValueError("名前を入れてください。")
    if bad := sorted(set(re.findall(r'[\\/:*?"<>|\x00-\x1f]', name))):
        raise ValueError("名前に使えない文字があります: " + " ".join(each if each.isprintable() else "改行など" for each in bad))
    if name.endswith(".") or name.split(".")[0].upper() in RESERVED:
        raise ValueError("Windows で使えない名前です。別の名前にしてください。")
    if len(name.encode("utf-8")) > 200:
        raise ValueError("名前が長すぎます。短くしてください。")
    return Path(video).with_name(name + ".mp4")


def rename(video, text, made):
    """動画と、動きの設定の名前を変える。同じ名前の物を上書きしない。変えたあとの場所を返す。"""
    from .atomic_output import commit_new_file
    video = disposal.made_video(video, made)
    if is_film(video):
        raise ValueError("短編の完成動画は、短編の画面が名前で見つけるため、ここでは名前を変えられません。")
    target = new_name(video, text)
    if target == video:
        return video
    pairs = [(video, target)]
    motion = video.with_suffix(".motion.json")
    if motion.is_file():
        pairs.append((motion, target.with_suffix(".motion.json")))
    recased = same_name(video) == same_name(target)  # Windows で、大文字と小文字だけを変えた
    if not recased and any(os.path.lexists(to) for _, to in pairs):
        raise ValueError("同じ名前のファイルがあります。別の名前にしてください。")
    try:
        for source, to in pairs:
            if recased or os.name == "nt":
                os.rename(source, to)
            else:
                commit_new_file(source, to)
                os.unlink(source)
    except FileExistsError:
        raise ValueError("同じ名前のファイルがあります。別の名前にしてください。") from None
    except OSError as exc:
        if not os.path.lexists(target):
            raise ValueError(str(disposal._reason(exc)).replace("削除", "変更").replace("消せ", "名前を変えられ")) from None
    return target
