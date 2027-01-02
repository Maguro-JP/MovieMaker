"""「片付け」で見せる、容量を使っている物の一覧。このアプリが作ったと名前と場所で言い切れる物だけを出す。

どの物も、消してよい置き場（root）を持つ。消すときは disposal.erase が、置き場の中かどうかを、もう一度確かめる。
初めから印を付けるのは、消しても、作った物も、取得した物も失わない物だけ。
作業用のフォルダーは、作ったときに置く目印（disposal.own_work）のある物だけに印を付ける。
"""
from __future__ import annotations

import os
import re
import time
import zlib
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path

from . import disposal, library
from .disposal import same_name

DAY = 86400
LEFTOVER = re.compile(r"\.moviemaker-[A-Za-z0-9_]{8}(\.[A-Za-z0-9]{1,5})?")
WORK = re.compile(r"moviemaker-((ai|long|preview|save|sheet|settings|smoke|setup)-)?[a-z0-9_]{8}")
OWN_WORK = re.compile(r"(moviemaker|movie-cut|movie-preview|motion)-([a-z]+-)?[a-z0-9_]{8}")  # 目印のある物と、アプリ専用の作業用フォルダーの中で使う
HALF = re.compile(OWN_WORK.pattern + "-[0-9a-f]+" + re.escape(disposal.REMOVING))  # 消している途中で止まった物
SETUP = "moviemaker-setup-"
# 目印を置かなかった版の作業用のフォルダーに入る物。1 つでもほかの物があれば、利用者が作ったフォルダーかもしれないので、出さない
WORK_FILE = re.compile(
    r"((key|next|prev)?\d{1,5}|reference|caption|sheet)\.png|[\w-]{1,40}\.(raw|gray)|(part\d+|joined)\.mkv|joined\.wav"
    r"|(video|preview|instruction)\.mp4|(progress|error|concat|clips|pieces|sound|scenario)\.txt|request\.json|prompt\.safetensors|(smoke|check)\.ini|"
    + LEFTOVER.pattern)
WORK_FOLDER = re.compile("native|keys")
TAKE = re.compile(r"(scene|clip)-[0-9a-f]{20}(-blend)?\.mp4|(voice|music)-[0-9a-f]{20}\.(wav|silent)")
PARTS = re.compile(r"(gpu|cpu)-\d+(\.\d+)+")

KINDS = (
    ("leftover", "失敗・中止した作成の残り"),
    ("work", "作業用の一時ファイル"),
    ("parts", "前の版の AI 用の部品"),
    ("logs", "古い記録"),
    ("takes", "短編の使わなくなった素材"),
    ("cuts", "動画編集で作った逆再生と、止めた絵"),
    ("partial", "取りかけのモデル"),
    ("models", "使っていない生成モデル"),
)
# 生成モデルの、画面での名前、取得済みの一覧を持つモジュール、作った記録に残る方式の名前
MODELS = (
    ("Wan 2.2 A14B（文章から動画）", "wan_a14b", "wan14"),
    ("Wan 2.2 A14B（画像から動画）", "wan_i2v", "wan14i"),
    ("MiniMax H3（文章・画像から動画）", "minimax_h3", "h3"),
    ("Wan 2.1（文章から動画）", "wan21", "wan"),
    ("Wan 2.2（資料絵から動画）", "wan22", "wan22"),
    ("Wan VACE（資料絵から動画）", "vace", "vace"),
    ("LTX-Video", "ltx", "ltx"),
    ("Wan 2.2 5B の配布ファイル", "video", ""),
    ("SD-Turbo（前の版の AI 作画）", "turbo", "sd-turbo"),
    ("NitroFusion2（AI 作画のきれいな絵）", "fine", "fine"),
)
GONE = ("sd-turbo", "wan", "wan22", "vace", "ltx")  # もう使わない生成モデル
MORE_MODELS = (("脚本と相談の AI（Qwen3）", "writer"), ("日本語の指示の翻訳", "translator"))
BETWEEN = "  ／  "  # note の、場所と説明の間
SHARED = "ほかのアプリ（AtelIer など）と共有の置き場です。"


def gigabytes(size):
    """大きさの書き方。1 GB から下は MB、1 MB から下は KB。"""
    if size >= 1e9:
        return f"{size / 1e9:.1f} GB"
    if size >= 1e6:
        return f"{size / 1e6:.0f} MB"
    return f"{max(1, round(size / 1e3))} KB" if size else "0 KB"


@dataclass(frozen=True)
class Item:
    kind: str
    title: str
    note: str
    size: int
    root: str
    paths: tuple  # (場所, 調べたときの印) の組
    safe: bool = False  # 消しても何も失わないか。初めの印に使う
    trash: bool = False  # ごみ箱へ移すか。取得や作業の残りは、空きを作るのが目的なので、すぐに消す

    @property
    def names(self):
        """消す物の名前の全部。1 つの行に、いくつもの物をまとめるときに見せる。"""
        return [os.path.relpath(path, self.root) for path, _ in self.paths]

    @property
    def place(self):
        return self.note.partition(BETWEEN)[0]

    @property
    def effect(self):
        """消すとどうなるか。"""
        return self.note.partition(BETWEEN)[2]


@dataclass(frozen=True)
class Places:
    """調べる場所。画面のスレッドで集めて、調べるスレッドに渡す（設定を、2 つのスレッドから読まないため）。"""
    folders: tuple = ()  # 動画、短編、編集のあるフォルダー
    temp: str = ""
    data: str = ""  # %LOCALAPPDATA%\\MovieMaker
    hub: str = ""
    shared: bool = False
    spares: tuple = ()
    logs: str = ""
    using: frozenset = frozenset()  # いま選んでいる生成モデルの方式
    model_paths: tuple = ()  # 利用者が登録して選んでいるモデルのフォルダー
    last_used: dict = field(default_factory=dict)  # 方式ごとの、最後に動画を作った時刻


def places(settings, records=(), using=(), model_paths=()):
    from . import debuglog
    from .gpu_setup import data_root
    from .model_paths import hub_folder, shared_hub_dir, spare_hubs
    from .save_location import system_temp
    data = data_root()
    folders = library.folders(settings)
    if data is not None and (data / "videos").is_dir():  # 代わりの保存先。使ったことが無ければ、フォルダーも無い
        folders.append(str(data / "videos"))
    used = {}
    for entry in records:
        # 「きれいな絵」は、AI 作画の中の絵の作り方なので、方式とは別の項目に残る
        for engine in filter(None, (entry.get("engine"), entry.get("picture"))):
            used[engine] = max(used.get(engine, 0), entry.get("made") or 0)
    return Places(tuple(folders), system_temp(), str(data or ""), str(hub_folder()), bool(shared_hub_dir()),
                  tuple(str(each) for each in spare_hubs()), str(debuglog.log_dir()), frozenset(using), tuple(model_paths), used)


def _entries(folder, pattern, folders=False):
    """folder の直下で、名前が pattern に合う物。リンクは入れない。"""
    for path in library._files(folder):
        if not pattern.fullmatch(path.name):
            continue
        try:
            disposal.inside(path, folder)
            if path.is_dir() == folders:
                yield path
        except (disposal.Refused, OSError):
            continue


def _marked(paths):
    found = []
    for path in paths:
        try:
            found.append((str(path), disposal.mark(path)))
        except OSError:
            continue
    return tuple(found)


def _old(newest):
    """1 日より前の物か。動いている、もう 1 つの MovieMaker が使っている途中の物を出さないため。"""
    return time.time() - newest > DAY


def leftovers(where, check):
    for folder in where.folders:
        for place in (Path(folder), Path(folder) / "素材"):
            old, total = [], 0
            for path in _entries(place, LEFTOVER):
                check()
                size, newest = disposal.size_of(path, check)
                if _old(newest):
                    old.append(path)
                    total += size
            if old:
                yield Item("leftover", f"書きかけの動画など {len(old)} 個", f"{place}  ／  途中で止まった物で、再生できません。",
                           total, str(place), _marked(old), safe=True)


def _only_work(folder, check, top=True):
    """目印の無いフォルダーの中身が、このアプリの作業用のファイルだけか。空と、読めない物は、言い切れないので違うとする。"""
    try:
        with os.scandir(folder) as found:
            entries = list(found)
        for entry in entries:
            check()
            if disposal.is_link(entry.stat(follow_symlinks=False)):
                return False
            if entry.is_dir(follow_symlinks=False):
                if not top or not WORK_FOLDER.fullmatch(entry.name) or not _only_work(entry.path, check, False):
                    return False
            elif not WORK_FILE.fullmatch(entry.name):
                return False
    except OSError:
        return False
    return bool(entries) or not top


def work(where, check):
    """目印のある物は、印を付けてまとめて出す。前の版が残した、目印の無い物は、中身を確かめ、名前を見せて、印を付けずに 1 つずつ出す。"""
    from .ai_movie import AI_ENVS
    own = str(Path(where.data) / "work") if where.data else ""
    movies = {same_name(folder) for folder in where.folders}
    # 「AI の準備」の作業用のフォルダーは、名前を置き場から決めている。中身は pip が作るので、名前だけで確かめる
    setups = {f"{SETUP}{zlib.crc32(str(Path(where.data) / name).encode('utf-8', 'surrogatepass')):08x}" for name in AI_ENVS} if where.data else ()
    for folder, pattern in dict([(where.temp, WORK), (own, OWN_WORK)]).items():
        if not folder or same_name(folder) in movies:  # TEMP が満杯で、保存先を作業用に使っている間は、動画のフォルダーを調べない
            continue
        old, total, former = [], 0, []
        for path in _entries(folder, OWN_WORK, folders=True):
            check()
            owned = disposal.is_own_work(path)
            if not owned and not (path.name in setups or pattern.fullmatch(path.name) and not path.name.startswith(SETUP)
                                  and _only_work(path, check)):
                continue
            size, newest = disposal.size_of(path, check)
            if not _old(newest):
                continue
            if owned:
                old.append(path)
                total += size
            else:
                former.append((path, size))
        if old:
            yield Item("work", f"作業用のフォルダー {len(old)} 個", f"{folder}  ／  作成が終わると要らない物の、消し残りです。",
                       total, folder, _marked(old), safe=True)
        for path, size in former:
            yield Item("work", path.name, f"{path}  ／  前の版の作業用のフォルダーのようです。要る物が無いかを確かめてから、印を付けてください。",
                       size, folder, _marked([path]))
        half = [(path, disposal.size_of(path, check)[0]) for path in _entries(folder, HALF, folders=True)]
        if half:
            yield Item("work", f"消している途中で止まったフォルダー {len(half)} 個", f"{folder}  ／  前に消した物の残りです。",
                       sum(size for _, size in half), folder, _marked(path for path, _ in half), safe=True)


def _held(path):
    """ほかの画面か、もう 1 つの MovieMaker が、書いている途中か。取得と AI の準備が付ける印を見る。"""
    from .video_model_store import _lock_partial
    try:
        with open(path, "r+b") as file:
            return not _lock_partial(file.fileno())
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _version(name):
    return tuple(int(number) for number in name.split("-")[1].split("."))


def parts(where, check):
    from . import ai_movie, bundled_ai, gpu_setup
    root = Path(where.data) if where.data else None
    if root is None or not root.is_dir() or _held(root / gpu_setup.LOCK_NAME):
        return
    using = [os.environ.get("MOVIEMAKER_AI_PYTHON"), ai_movie.managed_python()[0]]
    try:
        using.append(ai_movie.ai_python(gpu=False))
    except RuntimeError:
        pass
    using = {parent for each in using if each for parent in Path(same_name(each)).parents}
    ready = {"gpu": bool(bundled_ai.gpu_parts()), "cpu": bool(bundled_ai.find())}
    for path in _entries(root, PARTS, folders=True):
        if Path(same_name(path)) in using:
            continue
        kind = path.name.split("-")[0]
        newest = _version(path.name) > max(_version(name) for name in ai_movie.AI_ENVS if name.startswith(kind))
        safe = not newest and (path.name not in ai_movie.AI_ENVS or ready[kind])
        size, _ = disposal.size_of(path, check)
        wheel = gigabytes(gpu_setup.TORCH_SIZES[kind][0])
        yield Item("parts", f"AI 用の部品 {path.name}", f"{path}  ／  " + (
            "今の版は使いません。消しても、取得し直す物はありません。" if safe else
            f"新しい版の MovieMaker の部品です。消すと、新しい版に戻したときに、約 {wheel} の取得が要ります。" if newest else
            f"今は使っていません。消すと、次の「AI の準備」で約 {wheel} の取得が要ります。"),
            size, str(root), _marked([path]), safe=safe)
    former = root / bundled_ai.GPU_FOLDER
    if former.is_dir() and not bundled_ai.gpu_marked(former, bundled_ai.GPU_INSTALLED) and not bundled_ai.gpu_parts() \
            and Path(same_name(former)) not in using and (former / "torch").is_dir():
        size, _ = disposal.size_of(former, check)
        yield Item("parts", "GPU 用の部品（前の版の物）", f"{former}  ／  今の版では動かないため、残しても使いません。",
                   size, str(root), _marked([former]), safe=True)
    for path in _entries(root, re.compile(r".+" + re.escape(disposal.REMOVING)), folders=True):
        size, _ = disposal.size_of(path, check)
        yield Item("parts", "消している途中で止まった部品", f"{path}  ／  もう使えない物です。", size, str(root), _marked([path]), safe=True)


def logs(where, check):
    folder = Path(where.logs)
    old = [path for path in (folder / "moviemaker.old",) if path.is_file()]
    if old:
        yield Item("logs", "前の記録（ログ）", f"{old[0]}  ／  不具合を調べるための古い記録です。今の記録は残します。",
                   old[0].stat().st_size, str(folder), _marked(old), safe=True)
    from .thumbnails import cache_folder
    cache = cache_folder(folder)
    stale = [path for path in _entries(cache, re.compile(r"[0-9a-f]{24}\.(jpg|json)")) if time.time() - path.stat().st_mtime > 30 * DAY]
    if stale:
        yield Item("logs", f"一覧の小さい絵 {len(stale)} 個", f"{cache}  ／  「作った動画」を開くと、自動で作り直します。",
                   sum(path.stat().st_size for path in stale), str(cache), _marked(stale), safe=True)


def _wanted(folder):
    """短編のフォルダーで、脚本か編集が使っている素材。読めない脚本か、調べきれないフォルダーがあれば None（使っていないと言い切れない）。"""
    from .story import BLENDED, Story, key, visual_path, voice_path
    wanted, stories = set(), 0
    missed = []
    documents = [path for place in (folder, folder / "素材") for path in library._files(place, ".json", missed)]
    if missed:
        return None
    for document in documents:
        if document.name.endswith(".story.json"):
            try:
                story = Story.load(document)
            except (OSError, ValueError, TypeError, AttributeError, KeyError):
                return None
            stories += 1
            for shot in story.shots:
                visual = visual_path(story, shot, folder)
                stem = visual.stem.removesuffix(BLENDED)
                wanted |= {f"{stem}.mp4", f"{stem}{BLENDED}.mp4"}
                sound = voice_path(story, shot, folder)
                wanted |= {sound.name, sound.with_suffix(".silent").name}
            wanted.add(f"music-{key(story.mood, sum(shot.seconds for shot in story.shots))}.wav")
    return wanted if stories else None


def takes(where, check):
    for name in where.folders:
        folder, assets = Path(name), Path(name) / "素材"
        if not assets.is_dir():
            continue
        wanted = _wanted(folder)
        if wanted is None:
            continue
        spare = {}
        for path in _entries(assets, TAKE):
            check()
            size, newest = disposal.size_of(path, check)
            if path.name not in wanted and _old(newest):
                spare[str(path)] = size
        unread, missed = [], []
        used = library.uses(list(spare), where.folders, check, unread, missed)
        if unread or missed:  # 読めない編集か、外したドライブの編集が使っているかもしれない
            continue
        spare = {path: size for path, size in spare.items() if path not in used}
        if spare:
            yield Item("takes", f"「{folder.name}」の素材 {len(spare)} 個",
                       f"{assets}  ／  どの脚本と編集も使っていません。ごみ箱へ移します。前の案に戻すときは、作り直します。",
                       sum(spare.values()), str(assets), _marked(spare), trash=True)


def cuts(where, check):
    """動画編集が、逆再生と絵を止める頼みで作ったファイルのうち、どの編集も使っていない物。"""
    from . import backward, freeze
    for name, pattern in ((backward.FOLDER, backward.MADE), (freeze.FOLDER, freeze.MADE)):
        for base in filter(None, (where.data, where.temp and str(Path(where.temp) / "MovieMaker"))):
            place, spare = Path(base) / name, {}
            if not place.is_dir():
                continue
            for path in _entries(place, pattern):
                check()
                size, newest = disposal.size_of(path, check)
                if _old(newest):
                    spare[str(path)] = size
            unread, missed = [], []
            used = library.uses(list(spare), where.folders, check, unread, missed) if spare else {}
            if unread or missed:  # 読めない編集か、外したドライブの編集が使っているかもしれない
                continue
            spare = {path: size for path, size in spare.items() if path not in used}
            if spare:
                yield Item("cuts", f"{name} {len(spare)} 個",
                           f"{place}  ／  動画の保存先にある編集は使っていません。ほかの場所に保存した編集があれば、そこで使っていないかを確かめてから、印を付けてください。ごみ箱へ移します。",
                           sum(spare.values()), str(place), _marked(spare), trash=True)


def _stores(where):
    """（名前, モデルの置き場, ファイルの一覧, 方式, 共有か）。代わりの置き場に取った物は、そちらを返す。"""
    for title, module, engine in (*MODELS, *((title, module, None) for title, module in MORE_MODELS)):
        store = import_module(f"{__package__}.{module}_model_store")
        files = store.FILES if module == "video" else store._FILES
        if engine in ("wan14", "wan14i"):  # 文を読む部品だけが違う、2 つの一式のどちらかを取得している
            files = tuple(dict.fromkeys(files + store._FULL_FILES))
        try:
            root = store.snapshot_root(where.hub)
            disposal.inside(root, root.parents[2])  # 無いか、途中がリンクの置き場には触らない
        except (OSError, RuntimeError, disposal.Refused):
            continue
        shared = where.shared and not any(Path(same_name(spare)) in Path(same_name(root)).parents for spare in where.spares)
        yield title, root, files, engine, shared


def _fetching(root):
    """ほかの MovieMaker や、置き場を共有するアプリが、取得している途中のモデルか。取得済みの分も、続きに要るので消せない。

    取得の処理は、始めから終わりまで印を持つ。印を置かない前の版は、取りかけのロックで見分ける。"""
    from .video_model_store import fetching
    return fetching(root) or any(_held(path) for path in Path(root).rglob("*.part"))


def partial(where, check):
    from .video_model_store import ASIDE, partial_files
    for title, root, files, _, shared in _stores(where):
        check()
        found = [] if _fetching(root) else [(root / name, size) for name, size in partial_files(root, files)]
        for artifact in files:
            place = root / artifact.path
            name = re.compile(re.escape(place.name + ASIDE) + r"(-\d+)?")
            if place.parent.is_dir():
                found += [(path, path.stat().st_size) for path in _entries(place.parent, name)]
        if found:
            size = sum(size for _, size in found)
            yield Item("partial", title, f"{root}  ／  消すと、取得済みの約 {gigabytes(size)} も、初めから取り直します。"
                       f"{SHARED if shared else ''}", size, str(root), _marked(path for path, _ in found))


def _freed(path):
    """消すと空く量。ほかのモデルと実体が同じファイル（ハードリンク）は、残りの 1 つになるまで、消しても空かない。"""
    info = os.lstat(path)
    return 0 if info.st_nlink > 1 else info.st_size


def models(where, check):
    from .local_video import ENV_KEYS
    chosen = {same_name(path) for path in (*where.model_paths, *(os.environ.get(key) for key in (*ENV_KEYS.values(), "MOVIEMAKER_TURBO", "MOVIEMAKER_FINE"))) if path}
    for title, root, files, engine, shared in _stores(where):
        check()
        users = {engine, "turbo"} if engine == "fine" else {engine}  # 「きれいな絵」は、AI 作画の中で使う
        if engine is None or engine and users & where.using or same_name(root) in chosen or _fetching(root):
            continue
        found = []
        unpacked = ()
        if engine == "h3":  # 動かす道具の zip から出した物も、いっしょに消す
            from .minimax_h3_model_store import unpacked_files
            unpacked = unpacked_files(root)
        for path in (*(root / artifact.path for artifact in files), *unpacked):
            try:
                disposal.inside(path, root)
                if path.is_file():
                    found.append((path, path.stat().st_size, _freed(path)))
            except (disposal.Refused, OSError):
                continue
        size, freed = sum(size for _, size, _ in found), sum(freed for *_, freed in found)
        if size < 1_000_000:  # 設定のファイルだけ。取りかけの方で見せる
            continue
        used = where.last_used.get(engine)
        told = f"最後に使ったのは {time.strftime('%Y/%m/%d', time.localtime(used))} です。" if used else "使った記録はありません。"
        also = "短編の「きれいな絵」でも使います。" if engine == "fine" else "今の版では使いません。" if engine in GONE else ""
        if freed < size:
            told += f"約 {gigabytes(size - freed)} は、ほかのモデルと同じファイルなので、ここだけを消しても、その分の空きは増えません。"
        yield Item("models", title, f"{root}  ／  {"" if engine in GONE else f"また使うときは、約 {gigabytes(size)} の取得が要ります。"}{SHARED if shared else ''}{told}{also}",
                   freed, str(root), _marked(path for path, *_ in found))


SCANS = {"leftover": leftovers, "work": work, "parts": parts, "logs": logs, "takes": takes, "cuts": cuts, "partial": partial, "models": models}


def scan(where, found, check=lambda: None):
    """種類ごとに調べて、found(種類, 物の一覧) を呼ぶ。1 つの種類で調べられなくても、残りは続ける。"""
    for kind, _ in KINDS:
        items = []
        try:
            for item in SCANS[kind](where, check):
                items.append(item)
        except OSError as exc:
            from . import debuglog
            debuglog.write("片付けで調べられない場所がありました", f"{kind}: {type(exc).__name__}: {exc}")
        found(kind, items)


@dataclass
class Outcome:
    item: Item
    freed: int = 0
    moved: list = field(default_factory=list)
    error: Exception | None = None


def _locked(item):
    from .gpu_setup import LOCK_NAME
    if item.kind == "parts":
        return _held(Path(item.root) / LOCK_NAME)
    return item.kind in ("partial", "models") and (_fetching(item.root) or any(_held(path) for path, _ in item.paths if item.kind == "partial"))


def remove(items, *, trash=None, forever=False, check=lambda: None, tell=lambda _n: None):
    """選んだ物を消す。1 つ消せなくても、残りは続ける。forever は、ごみ箱を使えない場所で、完全に消すと決めた続き。"""
    trash, outcomes = trash or disposal.to_trash, []
    for number, item in enumerate(items):
        check()
        tell(number)
        outcome = Outcome(item)
        outcomes.append(outcome)
        if _locked(item):
            outcome.error = disposal.Busy("取得か AI の準備の途中なので、消していません。終わってから、もう一度調べてください。")
            continue
        for path, mark in item.paths:
            try:
                size = _freed(path) if item.kind == "models" else disposal.size_of(path)[0]
                if item.trash and not forever:
                    disposal.inside(path, item.root)
                    if disposal.mark(path) != mark:
                        raise disposal.Refused(disposal.CHANGED)
                    outcome.moved.append(disposal.Moved(path, trash(path)))
                else:
                    disposal.erase(path, item.root, mark, check)
                outcome.freed += size
            except (disposal.Gone, FileNotFoundError):
                continue
            except (disposal.Refused, OSError) as exc:
                outcome.error = outcome.error or exc
                if isinstance(exc, disposal.NoTrash):
                    break
        if item.kind == "models" and any(not os.path.lexists(path) for path, _ in item.paths):
            _prune(Path(item.root))
    return outcomes


def _prune(root):
    """モデルを消したあとの、空のフォルダーを片付ける。何か残っていれば、触らない。"""
    from .video_model_store import drop_left_marks
    if not root.is_dir():
        return
    drop_left_marks(root)
    for folder, _, _ in os.walk(root, topdown=False):
        try:
            os.rmdir(folder)
        except OSError:
            continue
