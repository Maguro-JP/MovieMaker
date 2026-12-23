"""既存ファイルを守り、完成時だけ保存先に反映する。強制終了で残った作りかけのファイルは、次の起動で片づける。"""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import threading
import time

from . import debuglog

PREFIX = ".moviemaker-"
# 作成中のファイルの記録。開いたまま持ち、アプリが強制終了されたことを、OS がファイルを放したことで見分ける。
_records = {}


def _record_folder():
    return debuglog.log_dir() / "unfinished"


def mark_unfinished(path, video=None):
    """作成中のファイル path を記録する。途中で強制終了されたら、clear_unfinished が消す。

    video は、動作設定（.motion.json）と組の動画。動画ができていれば、設定も残す。
    """
    record = None
    try:
        target = Path(path).resolve()
        content = {"file": str(target)}
        if video is not None:
            content.update(video=str(Path(video).resolve()), sha256=sha256(target.read_bytes()).hexdigest())
        folder = _record_folder()
        folder.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(suffix=".json", dir=folder)
        record = os.fdopen(fd, "w", encoding="utf-8")
        if os.name != "nt":
            import fcntl
            fcntl.flock(record, fcntl.LOCK_EX | fcntl.LOCK_NB)
        json.dump(content, record)
        record.flush()
        _records[str(path)] = record, name
    except OSError:
        # 記録できなくても、作成は続ける。強制終了のときに、作りかけのファイルが残るだけになる。
        if record is not None:
            record.close()


def unmark_unfinished(path, keep=False):
    """記録をやめる。keep は、ファイルを消せなかったとき。記録を残し、次の起動でもう一度消す。"""
    record, name = _records.pop(str(path), (None, None))
    if record is None:
        return
    try:
        record.close()
        if not keep:
            os.unlink(name)
    except OSError:
        pass


def temporary_beside(destination, suffix):
    """保存先と同じフォルダに、作りかけ用のファイルを作る。終わったら discard に渡す。"""
    fd, tmp = tempfile.mkstemp(prefix=PREFIX, suffix=suffix, dir=Path(destination).absolute().parent)
    os.close(fd)
    mark_unfinished(tmp)
    return tmp


def discard(path):
    """作りかけのファイルを消す。保存先に差し替え済みで、もう無ければ、記録だけを消す。"""
    kept = True
    try:
        Path(path).unlink(missing_ok=True)
        kept = False
    finally:
        unmark_unfinished(path, keep=kept)


def _remove_left(content):
    """記録 content のファイルを消す。自分が作った物だと確かめられなければ、何も消さない。"""
    if not isinstance(content, dict) or not isinstance(content.get("file"), str):
        return
    path, video = Path(content["file"]), content.get("video")
    if not path.is_absolute() or not path.is_file():
        return
    if isinstance(video, str):
        if Path(video).exists() or sha256(path.read_bytes()).hexdigest() != content.get("sha256"):
            return
    elif not path.name.startswith(PREFIX):
        return
    path.unlink(missing_ok=True)
    debuglog.write("作りかけのファイルを片づけました", str(path))


def clear_unfinished():
    """強制終了で残った作りかけのファイルを消し、消せずに残った数を返す。動いているアプリが作成中の物は消さない。"""
    left = 0
    try:
        records = sorted(_record_folder().glob("*.json"))
    except OSError:
        return 0
    for name in records:
        try:
            with name.open("r+", encoding="utf-8") as record:
                if os.name != "nt":
                    import fcntl
                    fcntl.flock(record, fcntl.LOCK_EX | fcntl.LOCK_NB)
                text = record.read()
                if not text and time.time() - name.stat().st_mtime < 60:
                    continue  # ほかのアプリが、記録を書き始めたところ
                if os.name != "nt":
                    name.unlink()
            if os.name == "nt":
                name.unlink()  # 記録を開いているアプリがあれば、Windows はここで断る
        except (OSError, UnicodeDecodeError):
            continue
        try:
            content = json.loads(text)
        except ValueError:
            continue
        try:
            _remove_left(content)
        except OSError:
            # アプリと一緒に終わらなかった ffmpeg が、まだ書いている。記録を戻し、あとでもう一度消す。
            left += 1
            try:
                name.write_text(text, encoding="utf-8")
            except OSError:
                pass
    return left


def clear_unfinished_later():
    """起動を待たせないよう、裏で片づける。消せない物が残れば、1 分おきに 10 回まで試す。"""
    def work():
        for _ in range(10):
            if not clear_unfinished():
                return
            time.sleep(60)
    threading.Thread(target=work, name="clear-unfinished", daemon=True).start()


def atomic_output(path, write, suffix, *, publish=None):
    destination = Path(path)
    tmp = temporary_beside(destination, suffix)
    try:
        write(tmp)
        (publish if publish is not None else os.replace)(tmp, destination)
    finally:
        discard(tmp)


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
