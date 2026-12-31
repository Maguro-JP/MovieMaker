"""作成や相談が、取得済みのモデルを読めずに止まったときだけ、公式の値と照らして、壊れた物を取り直せる形にする。

大きさが同じまま中身だけが壊れたファイルは、画面では「取得済み」に見えるので、作成のたびに同じ所で止まり続ける。
毎回の作成で数 GB を照合すると遅くなるので、読み込みに失敗したあとにだけ照合する。

アプリの置き場の壊れたファイルは、消さずに名前を変える。無いファイルになるので、次の作成の前の窓が、その分だけを取得する。
ほかのアプリと共有している置き場の物には触れない。壊れていることを控えに書いて「取得済み」に数えず、
使える残りはアプリの置き場につなげて（ハードリンク）、足りない分だけを取得させる。
"""
import errno
import hashlib
import json
import os
from dataclasses import replace
from importlib import import_module
from pathlib import Path

from . import video_model_store as store
from .generate_ai import _JAPANESE
from .model_paths import hub_folder

# 生成モデルの名前と、一覧を持つモジュール、作成の処理に場所を渡す環境変数
_MODELS = {"wan14": ("wan_a14b", "MOVIEMAKER_WAN14"), "wan14i": ("wan_i2v", "MOVIEMAKER_WAN14_PICTURE"), "h3": ("minimax_h3", "MOVIEMAKER_H3"), "wan": ("wan21", "MOVIEMAKER_WAN"), "wan22": ("wan22", "MOVIEMAKER_WAN22"), "ltx": ("ltx", "MOVIEMAKER_LTX"),
           "vace": ("vace", "MOVIEMAKER_VACE"), "vace_cpu": ("vace", "MOVIEMAKER_VACE"),
           "turbo": ("turbo", "MOVIEMAKER_TURBO"), "drawing": ("turbo", "MOVIEMAKER_TURBO")}
AGAIN = "もう一度同じ操作をすると、足りない分だけを取得し直して、続けられます。"
BUNDLE_BROKEN = "アプリに同梱のモデルのファイルが壊れていました。"
SELECT_AGAIN = ("このアプリのいまの置き場とは別の場所にあるモデルです。ヘルプメニューの「モデル一覧…」でこのモデルを取得し、"
                "「このモデルを使う」を押してから、もう一度お試しください。")
_BAD_DISK = (23, 1117, 1392)  # Windows が、ディスクの傷で読めないときに返す番号
_seen = set()  # 照合が済んで正しかったファイルの（場所, 大きさ, 更新時刻）。別の理由の失敗が続いても、読み直さない


def _notes():
    return hub_folder() / "moviemaker-video" / "broken.json"


def _read_notes():
    try:
        found = json.loads(_notes().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _key(path):
    """控えに書く場所の名前。同じファイルを、違う書き方（短い名前、つながれたフォルダー）で呼んでも同じになる。"""
    path = Path(path)
    return os.path.normcase(str(path.parent.resolve() / path.name))


def known_broken(path):
    """共有の置き場のファイルが、前の照合で壊れていると分かった物か。中身は読まない。

    控えと大きさか更新時刻が違えば、持ち主のアプリが取り直した物なので、壊れているとは数えない。
    """
    try:
        about = Path(path).stat()
    except OSError:
        return False
    from .bundled_models import stamp
    return _read_notes().get(_key(path)) == [about.st_size, about.st_mtime_ns, *stamp(path)]


def usable(path, size):
    """共有の置き場のファイルが、大きさまで合い、壊れていると分かっている物でないか。中身は読まない。"""
    try:
        return Path(path).stat().st_size == size and not known_broken(path)
    except OSError:
        return False


def lacking(root, files):
    """共有の置き場にある動画モデルの、取り直しの要るファイル。

    作成の処理は、設定の小さなファイルのうち使わない物を取らない。無いだけなら足りないと数えず、壊れている物だけを数える。
    """
    return [item for item in files
            if (not usable(root / item.path, item.size) if item.path.endswith(".safetensors") else known_broken(root / item.path))]


def _sound(path, item, check):
    """公式の物と同じか。無いファイルと、読めるか分からないファイルは None。"""
    try:
        about = path.stat()
        stamp = str(path), about.st_size, about.st_mtime_ns
        if about.st_size != item.size:
            return False
        if stamp in _seen:
            return True
        sha = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(store.CHUNK_SIZE):
                check()
                sha.update(chunk)
    except InterruptedError:  # 照合の間に押された中止
        raise
    except OSError as exc:
        return False if exc.errno == errno.EIO or getattr(exc, "winerror", None) in _BAD_DISK else None
    if sha.hexdigest() != item.sha256:
        return False
    _seen.add(stamp)
    return True


def _hub_snapshot(repository, revision):
    return hub_folder() / ("models--" + repository.replace("/", "--")) / "snapshots" / revision


def _places(config, env):
    """作成の処理が読んだ、公式のモデルの（置き場, そこのファイル, アプリの置き場のファイル, アプリの置き場, 別の置き場を使う設定の直し方）。

    利用者が自分で用意したフォルダーは入れない。直し方があるのは、アプリの置き場へ取得し直すだけでは使われないとき。
    """
    wanted = []
    if config.get("engine") in _MODELS:
        wanted.append(_MODELS[config["engine"]])
    if env.get("MOVIEMAKER_FINE"):
        wanted.append(("fine", "MOVIEMAKER_FINE"))
    if config.get("task") == "scenario":
        wanted.append(("writer", "MOVIEMAKER_WRITER"))
    if _JAPANESE.search(config.get("prompt") or ""):
        wanted.append(("translator", "MOVIEMAKER_TRANSLATOR"))
    from . import bundled_models
    for name, key in wanted:
        if place := bundled_models.holds(env.get(key)):
            # 同梱の物は、取得する物と中身が違うので、使える残りをアプリの置き場へつなげない
            items = [replace(item, path=item.path.partition("/")[2]) for item in bundled_models.files(place.name)]
            yield place, items, (), import_module(f"{__package__}.{name}_model_store").snapshot_root(hub_folder()), ""
            continue
        module = import_module(f"{__package__}.{name}_model_store")
        files = tuple({item.path: item for item in getattr(module, "_LEGACY_FILES", ()) + getattr(module, "_FULL_FILES", ()) + module._FILES}.values())  # 語彙は両方にある
        managed = module.snapshot_root(hub_folder())
        shared = [(_hub_snapshot(module.REPOSITORY, module.REVISION), files, files, managed, "")]
        if name == "translator":
            shared = [(root, items, files, managed, "") for root, items in module.shared_places(hub_folder())]
        if not env.get(key):
            yield from shared
            continue
        root = Path(env[key]).expanduser().resolve()
        if not (len(root.parents) > 2 and root == module.snapshot_root(root.parents[2])
                or root.parts[-3:] == shared[0][0].parts[-3:]):
            continue
        change = ""
        if root != managed:
            if (name, key) == _MODELS.get(config.get("engine")) and config.get("model_path"):
                change = SELECT_AGAIN
            elif os.environ.get(key):
                change = (f"環境変数 {key} が、この壊れたモデルの置き場を指しています。"
                          "この環境変数を消して、アプリを開き直してから、もう一度お試しください。足りない分は、そのときに取得できます。")
        yield root, files, files, managed, change


def own_note(config, env):
    """利用者が環境変数で選んだ、自分で用意したモデルを読んで止まったときに、止まった文へ足す直し方。

    公式の値が分からない物なので、照合できず、壊れているとは言い切れない。ほかの物で作れる道だけを伝える。
    """
    known = {str(root) for root, *_ in _places(config, env)}
    keys = [_MODELS[config["engine"]][1]] if config.get("engine") in _MODELS else []
    if _JAPANESE.search(config.get("prompt") or ""):
        keys.append("MOVIEMAKER_TRANSLATOR")
    return "".join(f"\n環境変数 {key} に書かれたモデル「{env[key]}」を使っています。読めない物のときは、"
                   "この環境変数を消して、アプリを開き直してから、もう一度お試しください。"
                   for key in keys if env.get(key) and env[key] == os.environ.get(key)
                   and str(Path(env[key]).expanduser().resolve()) not in known)


def _reuse(source, target):
    """共有の置き場の正しいファイルを、容量を増やさずに、アプリの置き場でも使えるようにする。できない保存先では、何もしない。"""
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(source.resolve(), target)
    except OSError:
        pass


def _wait_note(path):
    return (f"壊れたモデルのファイル（{path.name}）を、ほかのアプリ（ウイルス対策など）が使っているため、"
            "終わるのを待っています（最長 2 分）。")


def repair(config, env, check=lambda: None, *, tell=lambda text: None):
    """読み込みに失敗したモデルを照合する。壊れた物があれば取り直せる形にして、画面に出す文を返す。無ければ空。

    tell は、壊れたファイルをほかのアプリが閉じるのを待っていることを、画面に伝える関数。
    """
    from .bundled_models import holds, stamp
    kept, left, stuck, away, changes, inside = [], [], [], [], [], []
    whole, lost = [], set()  # 共有の置き場の、使える残りと、取り直しの要るアプリの置き場
    for root, files, official, managed, change in _places(config, env):
        found = [(item, root / item.path, _sound(root / item.path, item, check)) for item in files]
        broken = [(item, path) for item, path, sound in found if sound is False]
        if root != managed:
            # 別の配布元の語彙は、書き方が違うので、アプリの置き場には混ぜない
            whole += [(managed, path, managed / item.path) for item, path, sound in found if sound and item in official]
        if not broken:
            continue
        if holds(root):
            inside += [path for _, path in broken]
        if change:  # 名前を変えても、取得し直した物は使われない。残しておけば、次も同じ直し方を伝えられる
            changes.append(change)
            away += [path for _, path in broken]
        try:
            if root != managed:
                notes = _read_notes()
                for _, path in broken:
                    about = path.stat()
                    notes[_key(path)] = [about.st_size, about.st_mtime_ns, *stamp(path)]
                _notes().parent.mkdir(parents=True, exist_ok=True)
                _notes().write_text(json.dumps(notes, ensure_ascii=False), encoding="utf-8")
                lost.add(managed)
                left += [] if change or holds(root) else [path for _, path in broken]
            else:
                kept += [store.set_aside(path, check, lambda path=path: tell(_wait_note(path))) for _, path in broken]
        except InterruptedError:
            raise
        except (OSError, store.ModelStoreError):
            stuck += [] if change or holds(root) else [path for _, path in broken]
            if holds(root):
                return BUNDLE_BROKEN + "MovieMaker を入れ直してください。"
    for managed, path, target in whole:  # 翻訳モデルは、重みと語彙の置き場が別なので、壊れていない方の置き場の物も使う
        if managed in lost:
            _reuse(path, target)
    if not kept and not left and not stuck and not away:
        return BUNDLE_BROKEN + AGAIN + "MovieMaker を入れ直しても直ります。" if inside else ""
    names = [path.name.partition(store.ASIDE)[0] for path in kept] + [path.name for path in left + stuck + away]
    text = f"取得済みのモデルのファイルが壊れていました: {'、'.join(dict.fromkeys(names))}。"
    if stuck:
        return (text + f"次のファイルを別の場所へ移してから、もう一度お試しください: {'、'.join(map(str, stuck))}")
    text += "".join(dict.fromkeys(changes)) or AGAIN
    if kept:
        text += "\n" + store.aside_note(kept)
    if away:
        text += f"\n壊れたファイルの場所: {away[0]}" + (f"、ほか {len(away) - 1} 件" if len(away) > 1 else "")
    if left:
        text += f"\n壊れたファイルは、ほかのアプリも使う置き場（{left[0].parent}）の物なので、そのまま残してあります。"
    return text
