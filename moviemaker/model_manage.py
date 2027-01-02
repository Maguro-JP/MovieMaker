"""モデル一覧の、取得済みのモデルが使っている大きさと、削除。画面は model_catalog_view.py。

消すのは、そのモデルのファイルの一覧にある物と、その取りかけ（.part）だけ。置き場はほかのアプリと共有していることがあるので、
一覧に無いファイル、ほかの取得済みのモデルが使うファイル、リンクの先の実体には触らない。アプリに同梱のモデルも消さない。
消してよいかの判定は disposal.py を通す。
"""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from importlib import import_module
import json
import os
from pathlib import Path, PurePosixPath
import stat

from . import bundled_models, disposal, video_model_store as store
from .cleanup import _fetching
from .model_paths import hub_folder

# モデル一覧の model_id から、取得するファイルの一覧を持つモジュール（〜_model_store.py）
STORES = {"wan22-a14b": "wan_a14b", "wan22-i2v-a14b": "wan_i2v", "minimax-h3": "minimax_h3", "wan21-diffusers": "wan21", "wan22-diffusers": "wan22",
          "vace13-diffusers": "vace", "sd-turbo": "turbo", "fine-picture": "fine", "ltx-diffusers": "ltx", "wan22-files": "video",
          "translator": "translator", "writer": "writer"}
# 取得の状態
NONE, PARTIAL, FETCHED, LINKED = "none", "partial", "fetched", "linked"

BUSY = "このモデルは取得の途中なので、削除できません。取得が終わるか、中止してから、もう一度お試しください。"
BUNDLED = "アプリに同梱のモデルなので、削除できません。"
LINKED_STORE = "モデルの置き場が、別の場所へのリンクなので、削除できません。"


@dataclass(frozen=True)
class Held:
    """ディスクにある、そのモデルの物。リンクは、つながった先を数えないので、大きさが 0。"""
    path: Path
    size: int
    freed: int  # 消すと空く量。ほかのモデルとハードリンクで分け合うファイルは、残りの 1 つになるまで空かない
    face: tuple  # 同じ実体かを見分ける値
    mark: tuple  # 調べたあとに替わっていないかを見分ける値
    link: bool = False


@dataclass(frozen=True)
class Usage:
    model_id: str
    cache: Path
    root: Path
    state: str
    held: tuple[Held, ...] = ()
    blocked: str = ""  # 今は削除できない理由

    @property
    def size(self):
        return sum(each.size for each in self.held)

    @property
    def freed(self):
        return sum(each.freed for each in self.held)


@dataclass(frozen=True)
class Outcome:
    freed: int = 0
    left: tuple = ()  # 消せなかった（場所, 理由）
    refused: str = ""  # 何も消さずにやめた理由


def _module(model_id):
    return import_module(f"{__package__}.{STORES[model_id]}_model_store")


def _sets(module):
    """そろえば取得済みになる、ファイルの一式。文を読む部品だけが違う、2 つの一式を持つモデルがある。"""
    return tuple(files for files in (getattr(module, "_FILES", None) or module.FILES, getattr(module, "_FULL_FILES", ())) if files)


def _fetched(module, root):
    if hasattr(module, "downloaded"):  # 削除の分類は実体の量。未照合でも揃った一式を「取りかけ」と呼ばない
        return module.downloaded(root)
    if hasattr(module, "fetched"):  # この PC にある重みを使うモデルは、その分が無くても足りる
        return module.fetched(root)
    return any(store.files_present(root, files) for files in _sets(module))


def _unpacked(module, root):
    """取得した zip から、アプリが出したファイルの名前。出したときの一覧（files.json）にある物だけを数える。"""
    folder = getattr(module, "UNPACKED", "")
    if not folder:
        return []
    try:
        names = list(json.loads((root / folder / module._LISTING).read_text(encoding="utf-8"))["files"])
    except (OSError, ValueError, KeyError, TypeError):
        return []
    return [f"{folder}/{name}" for name in (*names, module._LISTING) if isinstance(name, str) and not set(name) & set("/\\:")]


def _paths(module, root):
    """そのモデルの物だと言い切れる場所。置き場の外を指す名前は使わない。"""
    # もう取得しない、前の版の一式も数える。数えないと、画面からは見えないまま、ディスクに残る
    names = [item.path for files in (*_sets(module), getattr(module, "_LEGACY_FILES", ())) for item in files]
    names += [name + ".part" for name in names]
    for name in dict.fromkeys(names + _unpacked(module, root)):
        parts = PurePosixPath(name).parts
        if parts and not any(part in ("..", "/") or set(part) & set("\\:") for part in parts):
            yield root.joinpath(*parts)


def _find(path, top):
    """path にある物。途中にリンクがあれば、その先をたどらずに、リンクを返す。無ければ None。"""
    place = top
    for part in path.relative_to(top).parts:
        place = place / part
        try:
            info = os.lstat(place)
        except (FileNotFoundError, NotADirectoryError):
            return None
        if disposal.is_link(info):
            return Held(place, 0, 0, (str(place),), disposal.mark(place), True)
    if not stat.S_ISREG(info.st_mode):
        return None
    face = (info.st_dev, info.st_ino) if info.st_ino else (str(place),)  # 番号を答えないドライブもある
    return Held(place, info.st_size, 0 if info.st_nlink > 1 else info.st_size, face, disposal.mark(place))


def _top(root):
    """モデルの置き場の根。取得したモデルは、この下の「配布元 / 版」のフォルダーに入る。"""
    return root.parents[1]


def _used_by_others(model_id, root, cache):
    """同じ保存先を使う、ほかの取得済みのモデルのファイル。"""
    used = set()
    for other in STORES:
        if other == model_id:
            continue
        module = _module(other)
        with suppress(OSError, RuntimeError):
            if disposal.same_name(place := module.snapshot_root(cache)) == disposal.same_name(root) and _fetched(module, place):
                used |= {disposal.same_name(path) for path in _paths(module, place)}
    return used


def _blocked(root):
    bundle = bundled_models.folder()
    if bundle is not None:
        here, app = (Path(disposal.same_name(os.path.realpath(place))) for place in (root, bundle))
        if here == app or app in here.parents:
            return BUNDLED
    with suppress(FileNotFoundError):
        if disposal.is_link(os.lstat(_top(root))):
            return LINKED_STORE
    return BUSY if root.is_dir() and _fetching(root) else ""


def usage(model_id, cache=None) -> Usage:
    """モデルの、取得の状態、置き場所、使っている大きさ。中身は読まない。読めない置き場では OSError か ModelStoreError。"""
    module, cache = _module(model_id), Path(cache or hub_folder())
    root = module.snapshot_root(cache)
    if not os.path.lexists(root):  # 無いモデルで、ファイルを 1 点ずつ問い合わせない（遅いドライブで長くかかる）
        return Usage(model_id, cache, root, NONE)
    kept = _used_by_others(model_id, root, cache)
    found = (_find(path, _top(root)) for path in _paths(module, root) if disposal.same_name(path) not in kept)
    held = tuple(dict.fromkeys(each for each in found if each is not None))
    state = (NONE if not held else LINKED if all(each.link for each in held) else FETCHED if _fetched(module, root) else PARTIAL)
    return Usage(model_id, cache, root, state, held, _blocked(root) if held else "")


def total(usages) -> int:
    """合わせて使っている大きさ。2 つのモデルが分け合うファイルは、1 回だけ数える。"""
    return sum({each.face: each.size for usage in usages for each in usage.held}.values())


def remove(chosen: Usage) -> Outcome:
    """usage で調べた 1 つのモデルを削除する。利用者が画面で確かめたあとにだけ呼ぶ。

    調べたあとに替わった物は消さない。消せない物があっても、残りは続け、何が残ったかを返す。"""
    try:
        if reason := _blocked(chosen.root):
            return Outcome(refused=reason)
        kept = _used_by_others(chosen.model_id, chosen.root, chosen.cache)
    except OSError as exc:
        return Outcome(refused=f"モデルの置き場を読めないため、削除していません（{exc.strerror or exc}）。")
    top, freed, left = _top(chosen.root), 0, []
    for each in chosen.held:
        if disposal.same_name(each.path) in kept:
            continue
        try:
            if each.link:
                disposal.unhook(each.path, top)
            else:
                disposal.erase(each.path, top, each.mark)
            freed += each.freed
        except disposal.Gone:
            continue
        except (disposal.Refused, OSError) as exc:
            left.append((each.path, str(exc)))
    _tidy(chosen, top)
    return Outcome(freed, tuple(left))


def _tidy(chosen, top):
    """消した物があった、空のフォルダーだけを片付ける。置き場の根は残す。"""
    with suppress(OSError):
        if not disposal.is_link(os.lstat(chosen.root)):
            store.drop_left_marks(chosen.root)
    for folder in sorted({place for each in chosen.held for place in each.path.parents if top in place.parents},
                         key=lambda place: len(place.parts), reverse=True):
        with suppress(OSError):  # 何か残っているフォルダーは、消えずにここで断られる
            os.rmdir(folder)
