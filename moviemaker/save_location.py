"""Shared destination defaults for the two native MP4 save controls."""
from contextlib import contextmanager
from datetime import datetime
import errno
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
import uuid

from PySide6.QtCore import QStandardPaths
from PySide6.QtWidgets import QMessageBox

from . import __version__, debuglog
from .atomic_output import PREFIX, atomic_output, publish_new_file
from .disposal import own_work

DEFAULT_VIDEO_FOLDER = "video/default-folder"
RECENT_VIDEO_FOLDER = "video/recent-folder"
START_FOLDER = "video/start-folder"  # start_folder が決めた場所と、決めたときの版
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


def _is_full(exc):
    return (getattr(exc, "errno", None) == errno.ENOSPC or getattr(exc, "winerror", None) in (39, 112)
            or NO_SPACE in str(exc))


def _ran_out(exc):
    """失敗 exc の元をたどって、空きが足りなかったせいかを返す。

    失敗のあとは、作りかけのファイルを消して空きが戻っているので、今の空きを見ても分からない。"""
    while exc is not None:
        if _is_full(exc):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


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
        full = _is_full(exc)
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


ROOM = 16_000_000  # 保存先と作業用のフォルダーに、これだけの空きも無ければ、書けない場所と同じに扱う
WORK_ROOM = 500_000_000  # 作業用のフォルダーに欲しい空き。10 秒の動画の絵を、圧縮の効かないときでも置ける量
PAUSE = .5  # 秒。保存先を試し直すまでの間


def _writes(path):
    """path に、実際に書いて消せるか。権限、同期のソフト、フォルダーの保護、パスの長さは、書いてみないと分からない。"""
    try:
        with open(path, "xb") as out:
            out.write(bytes(65536))
    except (OSError, ValueError):
        try:
            Path(path).unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
        return False
    try:
        Path(path).unlink()
    except OSError:
        pass  # 書けることは分かった。消せないのは、ウイルス対策のソフトなどが読んでいる間だけ
    return True


def _free(folder):
    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return 0


def can_write(path):
    """path の名前で動画を置けるか。名前の長さも、作りかけのファイルか path の長い方に合わせて試す。"""
    folder, name = Path(path).absolute().parent, Path(path).name
    trial = f"{PREFIX}{uuid.uuid4().hex[:8]}"
    return _free(folder) > ROOM and _writes(folder / (trial + (name[len(trial):] if len(name) > len(trial) + 4 else ".mp4")))


def spare_folders():
    """頼まれた保存先に書けないとき、動画を代わりに置くフォルダー。書けるかは、使うときに試す。"""
    local = os.environ.get("LOCALAPPDATA")
    found = [Path(local) / "MovieMaker" / "videos" if local else Path.home() / ".moviemaker" / "videos"]
    for place in (QStandardPaths.StandardLocation.MoviesLocation, QStandardPaths.StandardLocation.DocumentsLocation):
        if folder := QStandardPaths.writableLocation(place):
            found.append(Path(folder))
    return found


def start_folder(settings=None):
    """保存の窓が、場所を渡されないときに開くフォルダーを決め、そこをカレントにする。どこにも書けなければ、変えずに None。

    ショートカットの作業フォルダーは、アプリを入れた場所になっている。そのままでは、作った物をアプリの部品の隣に
    保存させてしまう。ドキュメントは、フォルダーの保護や、つながっていない共有フォルダーで書けない PC がある。
    決めた場所は settings に残し、同じ版の間は先に使う。書けない場所を起動のたびに試すと、そのたびに Windows が
    「ブロックしました」と知らせる PC がある。
    """
    folders = spare_folders()
    documents = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
    folders = ([Path(documents) / "MovieMaker"] if documents else []) + folders[1:] + folders[:1]
    version, *before = (settings.value(START_FOLDER) if settings is not None else None) or [None]
    if version == __version__ and before and (last := existing_folder(before[0])):
        folders = [last] + [folder for folder in folders if folder != last]
    for folder in folders:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if _writes(folder / f"{PREFIX}{uuid.uuid4().hex[:8]}.mp4"):
                os.chdir(folder)
                if settings is not None:
                    settings.setValue(START_FOLDER, [__version__, str(folder)])
                return folder
        except OSError:
            continue
    return None


def start_folder_later(load_settings):
    """start_folder を、起動を待たせないように裏で動かす。つながらない共有フォルダーは、答えるまでに何十秒もかかる。

    決まるまでの間は、必ずある利用者のフォルダーを使う。load_settings は、設定を開く関数。使うスレッドの中で開く。"""
    try:
        os.chdir(Path.home())
    except (OSError, RuntimeError):
        pass

    def work():
        try:
            start_folder(load_settings())
        except Exception as exc:  # 決められなくても、保存の窓は、利用者のフォルダーから開ける
            debuglog.write("保存の窓が始めに開く場所を決められませんでした", str(exc))
    thread = threading.Thread(target=work, name="start-folder", daemon=True)
    thread.start()
    return thread


def _spare_paths(path):
    """代わりの保存先のうち、書ける物。長すぎる名前と、使えない字は直す。"""
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(path).stem)[:60].rstrip(" .") or "MovieMaker"
    for folder in spare_folders():
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        spare, index = folder / f"{stem}.mp4", 1
        # 前の動画の設定や編集のファイルだけが残っている名前も、別の動画の物と組にならないように避ける
        while any(os.path.lexists(spare.with_suffix(suffix)) for suffix in (".mp4", ".motion.json", ".movie.json", ".story.json")):
            index += 1
            spare = folder / f"{stem}_{index:02d}.mp4"
        if can_write(spare):
            yield spare


def usable_path(path):
    """作る前に決める保存先。path に書けなければ、代わりの場所。どこにも書けなければ path のまま（作った後に理由を伝える）。"""
    return Path(path) if can_write(path) else next(_spare_paths(path), Path(path))


def moved_note(asked, saved):
    """頼まれた所と違う場所に保存したことの知らせ。頼まれたとおりなら空。"""
    if not saved or Path(asked) == Path(saved) or Path(asked).resolve() == Path(saved).resolve():
        return ""
    return f"保存先（{Path(asked).absolute().parent}）に書き込めないため、次の場所に保存しました。\n{saved}"


def save_video(path, build, *, publish=publish_new_file, again=False, check=lambda: None, elsewhere=True):
    """build(作りかけのファイルの場所) で動画を作って path に保存し、保存した場所を返す。

    AI の作成は長いので、できた動画を、保存先の都合で捨てない。作業用のフォルダーで作り終えてから保存先に写し、
    書けなければ代わりの場所に置く。again は、build を安く繰り返せるとき。大きな動画を 2 か所に書かずに、保存先で直に作る。
    check は、中止を例外で伝える関数。写す間に受け付けた中止も守る。publish は、代わりの場所で確定するときにも通す。
    elsewhere を偽にすると、代わりの場所を使わない（見終わったら消すプレビュー）。
    中止と、同じ名前の動画があるときの断りは、そのまま通す。
    """
    ready_work_folder(path)
    if again and (lost := missing_folder(path)):
        raise ValueError(lost)
    target = usable_path(path) if elsewhere else Path(path)

    def spares():
        return (spare for spare in _spare_paths(path) if spare != target) if elsewhere else ()
    if again:
        try:
            atomic_output(target, build, ".mp4", publish=publish)
            return str(target)
        except (InterruptedError, FileExistsError):
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            # 保存先のせいでない失敗は、場所を替えても同じになる。フォルダーごと消えたときは、選び直してもらう
            if missing_folder(target) or not _ran_out(exc) and can_write(target):
                raise
            failed = exc
        debuglog.write("保存先に書けないため、別の場所に保存します", f"{target}: {failed}")
        for spare in spares():
            check()
            try:
                atomic_output(spare, build, ".mp4", publish=publish)
                return str(spare)
            except InterruptedError:
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                debuglog.write("別の場所にも保存できませんでした", f"{spare}: {exc}")
        raise failed
    with own_work(tempfile.TemporaryDirectory(prefix="moviemaker-save-", ignore_cleanup_errors=True)) as folder:
        made = Path(folder) / "video.mp4"
        build(str(made))

        def put(tmp):
            shutil.copyfile(made, tmp)
            check()
        for left in (2, 1, 0):
            try:
                atomic_output(target, put, ".mp4", publish=publish)
                return str(target)
            except (InterruptedError, FileExistsError):
                raise
            except OSError as exc:
                failed = exc
                if left and not _ran_out(exc) and can_write(target):
                    time.sleep(PAUSE)  # ウイルス対策のソフトなどが、できたばかりのファイルを読んでいる間だけの失敗がある
                else:
                    break
        debuglog.write("保存先に書けないため、別の場所に保存します", f"{target}: {failed}")
        for spare in spares():
            try:
                atomic_output(spare, put, ".mp4", publish=publish)
                return str(spare)
            except InterruptedError:
                raise
            except OSError as exc:
                debuglog.write("別の場所にも保存できませんでした", f"{spare}: {exc}")
        raise ValueError(save_error_message(path, failed)) from failed


def work_folder(prefix="moviemaker-", near=None):
    """作業用の一時フォルダーを、書ける場所に作って返す（tempfile.TemporaryDirectory）。near は ready_work_folder と同じ。

    tempfile を直に使うと、TEMP が満杯か書けない PC では、そこで止まる。"""
    place = ready_work_folder(near)
    try:
        return own_work(tempfile.TemporaryDirectory(prefix=prefix, ignore_cleanup_errors=True))
    except OSError as exc:
        debuglog.write("作業用のフォルダーを作れませんでした", f"{place}: {exc}")
        raise ValueError(full_folder_message(place) if _is_full(exc) else
                         f"作業用のフォルダー（{place}）に書き込めません。\n"
                         "ほかのアプリを閉じるか、PC を再起動してから、もう一度試してください。") from exc


_instead = {}  # 替えたあとの作業用の場所と、替える前の場所


def system_temp():
    """いつもの作業用の場所（TEMP）。空きが無くて、保存先などに替えている間も、替える前の場所を返す。

    「片付け」が、利用者の動画のフォルダーを、一時ファイルの置き場として調べないため。"""
    now = tempfile.gettempdir()
    return _instead.get(now, now)


def ready_work_folder(near=None):
    """作業用のフォルダー（いつもは TEMP）に書けるかを試し、だめなら別の場所に替えて、使う場所を返す。

    near は、これから保存する動画。TEMP のドライブが満杯でも、保存先のドライブには空きがあることが多い。
    tempfile の置き場ごと替えるので、作成と編集のどの一時ファイルも、同じ場所に作られる。
    """
    places = []
    try:
        places.append(tempfile.gettempdir())
    except OSError:
        pass  # TEMP も、その代わりの場所も使えない PC
    if local := os.environ.get("LOCALAPPDATA"):
        places.append(os.path.join(local, "MovieMaker", "work"))
    folder = Path(near).absolute().parent if near is not None and str(near) else None
    # 作りかけの動画の場所を渡されたときは、すぐ消える作業用のフォルダーの中なので、使わない
    if folder is not None and not (places and folder.is_relative_to(places[0])):
        places.append(str(folder))
    best, most = None, -1
    for index, place in enumerate(places):
        try:
            if index and place != str(folder):  # 保存先のフォルダーは、勝手に作らない
                os.makedirs(place, exist_ok=True)
        except OSError:
            continue
        free = _free(place)
        if free <= most or not _writes(os.path.join(place, f"{PREFIX}{uuid.uuid4().hex[:8]}.tmp")):
            continue
        best, most = place, free
        if free >= WORK_ROOM:
            break
    if best is None:
        return places[0] if places else None  # どこにも書けない。作る所で、理由を伝える
    if best != places[0]:
        debuglog.write("作業用のフォルダーを替えました", best)
        before = _instead.get(places[0], places[0])
        if before != best:
            _instead[best] = before
    tempfile.tempdir = best
    return best
