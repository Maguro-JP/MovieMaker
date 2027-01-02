"""この PC に、ほかのアプリ（ComfyUI、Stable Diffusion web UI、LM Studio など）が置いたモデルのファイルを見つける。

同じ数十 GB を、もう一度取得させないため。見つけた物は読むだけで、動かさず、書き換えない。
同じ中身かは、使うとき（video_model_store.OwnFiles）に、大きさと照合の値で確かめる。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import threading
from contextlib import suppress
import time

WEIGHTS = 10 ** 9     # 動画のモデルの重みは、これより大きい
SMALLEST = 1_000_000   # これより小さい設定ファイルは、探すより取得する方が速い
KINDS = (".safetensors", ".gguf", ".bin", ".pth", ".pt", ".onnx", ".model", ".json", ".sft")
# モデルの置き場の中に、どれかがある（記号と大文字を除いた名前）
MARKS = {"checkpoints", "stablediffusion", "diffusionmodels", "unet", "loras", "lora", "vae", "textencoders", "clip"}
_SKIP = {"windows", "program files", "program files (x86)", "programdata", "users", "node_modules", "venv", "env", "site-packages", "recovery",
         "perflogs", "msocache", "system volume information", "python_embeded", "steamapps", "steamlibrary", "proc", "sys", "dev", "run", "snap"}
DEPTH = 4              # D:\\AI\\ComfyUI_windows_portable\\ComfyUI\\models まで届く深さ
PATIENCE = 6.          # 置き場を探す秒数の上限。遅いドライブで、作業を待たせない
MOST = 60_000          # 見るファイルの数の上限
_ONLINE_ONLY = 0x1000 | 0x400000  # クラウドにだけ中身がある印。読むと、ダウンロードが始まる


@dataclass(frozen=True)
class Found:
    path: Path
    size: int


_state = {"on": False, "files": (), "places": (), "at": 0.}
_lock = threading.Lock()


def enable():
    """アプリの起動で呼ぶ。呼ぶまでは何も探さない（試験が、動かす PC にあるモデルに左右されないように）。"""
    _state["on"] = True


def start():
    """アプリの起動で、画面を待たせずに探し始める。モデルの画面を開いたときに、答えが出ているように。"""
    enable()
    _state["looking"] = True
    threading.Thread(target=_look, name="own-models", daemon=True).start()


def looking():
    """起動のあとの、初めの探しが続いているか。"""
    return _state.get("looking", False)


def _look():
    from . import video_model_store as store, wan_a14b_model_store, wan_i2v_model_store
    try:
        scan()
        for model in (wan_a14b_model_store, wan_i2v_model_store):
            with suppress(OSError, store.ModelStoreError):  # 置き場に書けない PC では、取得の画面が、理由を伝える
                adopt(model)
        find_pictures()
    finally:
        _state["looking"] = False


def find_pictures():
    """見つけたファイルから、AI 作画の絵を描ける画像モデルを選ぶ。見出しを読むので、画面のスレッドからは呼ばない。"""
    from .own_picture import recognize
    _state["pictures"] = tuple(item.path for item in seen()
                               if item.size >= WEIGHTS and item.path.suffix.lower() == ".safetensors" and recognize(item.path))


def pictures() -> tuple[Path, ...]:
    """find_pictures の答え。"""
    return _state.get("pictures", ()) if _state["on"] else ()


def adopt(model, cache=None):
    """見つけた重みのうち、model が読める物を、元の場所から使うことにする。使うことにした物を、役から場所への辞書で返す。

    アプリが取得した一式がそろっていれば、ユーザーが自分で足した場所の物だけを使う。黙って重みを替えないため。"""
    paths = [item.path for item in seen() if item.size >= WEIGHTS and item.path.suffix.lower() in (".gguf", ".safetensors")]
    root = model.snapshot_root(cache)
    if model.fetched(root):
        chosen = added()
        paths = [path for path in paths if any(path.is_relative_to(place) for place in chosen)]
    return model.use_own(paths, cache) if paths else {}


def _record():
    from .model_paths import spare_hubs
    return next(iter(spare_hubs())).parent / "own-models.json"


def added() -> tuple[Path, ...]:
    """ユーザーが足した置き場。ファイルそのもののこともある。"""
    try:
        kept = json.loads(_record().read_text(encoding="utf-8"))
        return tuple(Path(item) for item in kept["places"] if isinstance(item, str))
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return _state.get("added", ())


def _keep(places):
    _state["added"] = tuple(places)  # 書けない PC でも、開いている間は覚えておく
    _state["at"] = 0.
    try:
        path = _record()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"places": [str(item) for item in places]}, ensure_ascii=False), encoding="utf-8")
    except (OSError, StopIteration):
        pass


def add(folder):
    folder = Path(folder)
    if folder not in added():
        _keep((*added(), folder))


def remove(folder):
    _keep(tuple(item for item in added() if item != Path(folder)))


def _drives():
    if os.name != "nt":
        return []
    import ctypes
    kernel = ctypes.windll.kernel32
    # ネットワークと光学のドライブは、つながらないときに長く待つので見ない
    return [Path(f"{letter}:\\") for at, letter in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            if kernel.GetLogicalDrives() >> at & 1 and kernel.GetDriveTypeW(f"{letter}:\\") == 3]


def _homes(env):
    try:
        home = Path.home()
    except RuntimeError:
        return []
    return [home, *(home / name for name in ("Documents", "Desktop", "Downloads", "OneDrive/Documents", "OneDrive/Desktop")),
            *(Path(env[name]) for name in ("APPDATA", "LOCALAPPDATA") if env.get(name))]


def _is_store(names):
    return len(MARKS & {re.sub(r"[^a-z]", "", name.lower()) for name in names}) >= 2


def _extra(folder):
    """ComfyUI の extra_model_paths.yaml に書いてある、ほかの置き場。"""
    try:
        text = (folder / "extra_model_paths.yaml").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return [Path(found.strip().strip("'\"")) for found in re.findall(r"^\s*base_path:\s*(.+?)\s*$", text, re.M)]


def _stores(starts, ends, stop=lambda: False):
    """starts の下を、浅い所から順に見て、モデルの置き場を並べる。"""
    found, seen = [], set()
    level = [Path(item) for item in starts]
    for _ in range(DEPTH + 1):
        below = []
        for folder in level:
            if time.monotonic() > ends or stop():
                return found
            key = os.path.normcase(folder)
            if key in seen:
                continue
            seen.add(key)
            try:
                with os.scandir(folder) as entries:
                    inside = [item for item in entries if item.is_dir()]
                    names = [item.name for item in inside]
                    linked = {item.name for item in inside if item.is_symlink()}  # 置き場かを見るときだけ数え、中は探さない
            except OSError:
                continue
            if _is_store(names):
                found.append(folder)
                continue
            if "custom_nodes" in names:
                found += _extra(folder)
            below += [folder / name for name in names if name not in linked and name.lower() not in _SKIP and name[:1] not in "$."]
        level = below
    return found


def places(env=None, stop=lambda: False) -> tuple[Path, ...]:
    """モデルの置き場。ユーザーが足した所、ほかのアプリの決まった所、探して見つけた所の順。"""
    env = os.environ if env is None else env
    homes = _homes(env)
    known = [Path(env[name]) for name in ("HF_HUB_CACHE",) if env.get(name)]
    known += [Path(env["HF_HOME"]) / "hub"] if env.get("HF_HOME") else []
    if homes:
        known += [homes[0] / name for name in (".cache/huggingface/hub", ".lmstudio/models", ".cache/lm-studio/models", "Downloads")]
    both = [*added(), *known, *_stores([*homes, *_drives()], time.monotonic() + PATIENCE, stop)]
    out = []
    for folder in both:
        try:
            if folder.exists() and not any(folder == old or folder.is_relative_to(old) for old in out):
                out.append(folder)
        except OSError:
            continue
    return tuple(out)


def _walk(folder):
    """folder の中を順に返す。別のドライブに置いたモデルへのリンクもたどり、同じ所は 2 度見ない。"""
    met = {os.path.realpath(folder)}
    for place, folders, names in os.walk(folder, followlinks=True):
        yield place, folders, names
        for name in folders[:]:
            path = os.path.join(place, name)
            if os.path.islink(path) or os.path.isjunction(path):
                if (real := os.path.realpath(path)) in met or Path(real) in Path(place).parents:
                    folders.remove(name)
                met.add(real)


def _files(folder, room, stop=lambda: False):
    out, seen = [], 0
    for place, folders, names in _walk(folder) if folder.is_dir() else [(folder.parent, [], [folder.name])]:
        if stop():
            break
        folders[:] = [name for name in folders if name.lower() not in ("node_modules", "venv", ".git", ".locks", "site-packages")]
        blobs = os.path.basename(place) == "blobs"  # Hugging Face の置き場は、照合の値を名前にしていて、拡張子が無い
        for name in names:
            seen += 1
            if seen > room:
                return out, seen
            if not blobs and not name.lower().endswith(KINDS):
                continue
            path = Path(place, name)
            try:
                info = path.stat()
            except OSError:
                continue
            if info.st_size >= SMALLEST and not getattr(info, "st_file_attributes", 0) & _ONLINE_ONLY:
                out.append(Found(path, info.st_size))
    return out, seen


def scan(fresh=True, stop=lambda: False) -> tuple[Found, ...]:
    """置き場にあるモデルのファイル。画面のスレッドからは呼ばない。stop が真になったら、途中でやめる。fresh でなければ、1 分以内の答えを使い回す。"""
    if not _state["on"]:
        return ()
    with _lock:
        if not fresh and _state["at"] and time.monotonic() - _state["at"] < 60:
            return _state["files"]
        kept, room = {}, MOST
        where = places(stop=stop)
        for folder in where:
            files, seen = _files(folder, room, stop)
            room -= seen
            for item in files:
                kept.setdefault(os.path.normcase(item.path), item)
            if room <= 0:
                break
        if stop():
            return _state["files"]  # 途中までの答えで、前の答えを上書きしない
        _state.update(files=tuple(kept.values()), places=where, at=time.monotonic())
        return _state["files"]


def seen() -> tuple[Found, ...]:
    """最後に探した答え。探さないので、画面のスレッドから呼べる。"""
    return _state["files"] if _state["on"] else ()


def matching(files):
    """files のどれかと同じ大きさのファイルの場所。中身は、使うときに確かめる。"""
    sizes = {item.size for item in files if item.size >= SMALLEST}
    return [item.path for item in scan(fresh=False) if item.size in sizes]


def usable(files):
    """files のうち、この PC に同じ大きさのファイルがある物。中身は、使うときに確かめる。"""
    sizes = {item.size for item in seen()}
    return tuple(item for item in files if item.size >= SMALLEST and item.size in sizes)


def summary():
    """見つかった置き場の、画面に出す文。"""
    where = _state["places"] if _state["on"] else ()
    holding = [folder for folder in where if any(item.path.is_relative_to(folder) for item in seen())]
    if not holding:
        return "この PC で、ほかのアプリのモデルは見つかっていません。"
    more = f"、ほか {len(holding) - 2} か所" if len(holding) > 2 else ""
    return f"この PC でモデルの候補を見つけました（{'、'.join(map(str, holding[:2]))}{more}）。中身は使う前に照合します。"
