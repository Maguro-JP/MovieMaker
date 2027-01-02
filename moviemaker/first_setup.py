"""動画を作るまでに要る物を、1 回の同意でまとめて入れる。

AI の準備、動画モデル、翻訳モデルを別々の窓で聞くと、初めての人は、どれが要るのかを自分で判断することになり、
途中で止まったままになる。ここでは、この PC と頼まれた作り方から要る物を決め、大きさ・保存先・空き容量を
最初に 1 回だけ見せる。同意のあとは、聞かずに最後まで進める。

Plan は何を入れるかを決める所（画面を使わない）、FirstSetup はそれを見せて順に進める画面。
"""
from dataclasses import dataclass
from html import escape
import os
from pathlib import Path
import shutil
import time
import traceback

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QApplication, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QProgressBar, QPushButton, QScrollArea, QVBoxLayout, QWidget

from . import bundled_ai, bundled_models, getting_started, gpu_setup, model_download_view
from . import video_model_store as store
from .local_video import ENV_KEYS
from .model_paths import hub_folder
from .model_repair import lacking, usable

ENGINE_NAMES = {**{engine: f"文章から動画 / {name}" for engine, name in getting_started.MOVIE_NAMES.items()}, "turbo": "文章から動画 / AI 作画"}
# 生成モデルと、その取得の一覧。短編と動画編集だけにある作り方（standard、fine、vace_cpu）は、同じモデルを使う
MODELS = {"wan14": "wan_a14b_profile", "wan14i": "wan_i2v_profile", "h3": "h3_profile", "wan": "wan21_diffusers_profile", "wan22": "wan22_diffusers_profile", "vace": "vace_profile",
          "ltx": "ltx_profile", "turbo": "turbo_profile", "standard": "turbo_profile", "fine": "turbo_profile", "vace_cpu": "vace_profile"}
SAME_MODEL = {"standard": "turbo", "fine": "turbo", "vace_cpu": "vace"}
# 作成の処理が前に自分で取得した物も使える生成モデル（取得の一覧のモジュール, 生成モデル）
SHARED_MODELS = {"wan21_model_store": "wan", "wan22_model_store": "wan22", "vace_model_store": "vace",
                 "ltx_model_store": "ltx", "turbo_model_store": "turbo"}
TRANSLATOR = "日本語を読むための翻訳モデル"
RESUME = "続きから準備する"
FETCH_RESUME = "続きから取得する"
CHECK_SPACE = "空き容量をもう一度調べる"
START = {"作成": "まとめて準備して作る", "相談": "まとめて準備して相談する"}
START_ONLY = "まとめて準備する"
# 部品はもうあり、モデルを取得するだけのとき。準備をまた求められたように読ませない
FETCH = {"作成": "取得して作る", "相談": "取得して相談する"}
FETCH_ALONE = "モデルを取得する"
FETCH_ONLY = "AI の準備は要りません。モデルを取得するだけです。"
FOLLOWER = "続きの場面を作るモデル"
FOLLOWER_NOTE = ("5 秒を超える動画は、2 場面目からを、前の場面の終わりから続けて作ります。「続きの場面を作るモデル」は、そのための物です。"
                 "5 秒までの動画は、このモデルなしで作れます。")
GPU_START = "GPU 用の準備をして作る"  # 「AI 作画で作る」と並べるとき。どちらが準備の要る方かを、ボタンだけで見分けられるようにする


SPEED_SECONDS, SLEPT = 60, 20  # 残り時間を、直前の何秒の速さで見積もるか。時計が何秒止まったら、スリープとみなすか
STALLED = 5  # これだけの間（秒）、何も届いていなければ、残り時間を出さない。届き始めたら、そこから測り直す
STALLED_MAX = 30  # まとまって届く回線では、届く間隔の 2 倍までを止まりとみなさない。その上限（秒）
REST_LIMIT = 7 * 24 * 3600  # これより長い見積もり（秒）は出さない。ほとんど届いていない間の速さで割った数字で、当てにならない


@dataclass
class Item:
    """入れる物の 1 つ。profile が無い物は、AI の準備。"""
    name: str
    size: int      # これから取得する大きさ
    space: int     # 入れるのに要る空き容量
    folder: Path
    profile: object = None
    done: bool = False
    rough: bool = False  # space が目安か。入り終わっていることもあるので、足りなくても始めるのを止めない
    confirm_only: bool = False  # 一度通信なしの確認段としたら、再試行でも無断取得しない


def _hub_root(module):
    return hub_folder() / ("models--" + module.REPOSITORY.replace("/", "--")) / "snapshots" / module.REVISION


def _hub_has(module, files):
    """作成の処理が前に取得した物（Hugging Face の置き場）が、大きさまでそろっているか。"""
    root = _hub_root(module)
    return all(usable(root / item.path, item.size) for item in files)


def _managed(profile):
    """アプリの置き場に、使える一式（別の版の物でもよい）がそろっているか。"""
    try:
        if getattr(profile, "forms", None):
            return profile.forms.ready(profile.snapshot_root(hub_folder()))
        return any(store.files_present(one.snapshot_root(hub_folder()), one.files) for one in (profile, *profile.others))
    except store.ModelStoreError:
        return False


def _set_by_env(key, root, *wholes):
    """環境変数 key で決めた置き場を使えるか。決めていなければ None。

    アプリの置き場 root を指しているときは、そこへ取得すれば使われるので、そろっているかを見る。
    ほかの場所は、利用者が自分で用意した物なので、取得を勧めない。
    """
    value = os.environ.get(key)
    name = next((name for name, owner in bundled_models.KEYS.items() if owner == key), "")
    if not value or name and bundled_models.ignored(name):
        return None
    return Path(value).expanduser().resolve() != root or any(store.files_present(root, files) for files in wholes)


def model_ready(engine):
    """その生成モデルのファイルが、もうこの PC にあるか。"""
    if engine not in MODELS:
        return True
    engine = SAME_MODEL.get(engine, engine)
    if engine == "turbo" and bundled_models.ready(bundled_models.TURBO):
        return True
    profile = getattr(model_download_view, MODELS[engine])()
    root = profile.snapshot_root(hub_folder())
    key = ENV_KEYS.get(engine, "MOVIEMAKER_TURBO")
    chosen = _set_by_env(key, root, *(one.files for one in (profile, *profile.others)))
    if chosen is not None:
        if getattr(profile, "forms", None) and os.environ.get(key) and Path(os.environ[key]).expanduser().resolve() == root:
            return profile.forms.ready(root)
        return chosen
    if _managed(profile):
        return True
    if engine in ("wan14", "wan14i", "h3"):
        return False  # 配布元の並びのままでは読まないので、アプリの置き場の物だけを使う
    if engine == "wan":
        return getting_started.wan_download() is None
    if engine == "turbo":
        from . import turbo_model_store as turbo
        return _hub_has(turbo, turbo._FILES)
    from importlib import import_module
    module = import_module("." + next(name for name, owner in SHARED_MODELS.items() if owner == engine), __package__)
    return not lacking(_hub_root(module), module._FILES)


def translator_ready(model_path=""):
    """日本語の翻訳モデルが、もうこの PC にあるか。model_path は、作成に使う、アプリで取得した動画モデルの場所。"""
    from . import translator_model_store as model
    if bundled_models.ready(bundled_models.TRANSLATOR):
        return True
    chosen = _set_by_env("MOVIEMAKER_TRANSLATOR", model.snapshot_root(hub_folder()), model._FILES, model._FULL_FILES, model._LEGACY_FILES)
    return model.find(model_path=model_path) is not None if chosen is None else chosen


def writer_ready():
    """脚本と相談に使う文章モデルが、もうこの PC にあるか。"""
    from . import writer_model_store
    chosen = _set_by_env("MOVIEMAKER_WRITER", writer_model_store.snapshot_root(hub_folder()), writer_model_store._FILES)
    return bool(writer_model_store.fetched_root()) if chosen is None else chosen


def total(profile):
    return sum(item.size for item in profile.files)


def _model_item(name, profile):
    left = model_download_view.remaining(profile, hub_folder())
    item = Item(name, left, left, hub_folder(), profile)
    item.confirm_only = _confirmation(item)
    return item


def fetch_note(engine):
    """その生成モデル（日本語の翻訳モデルを含む）を途中まで、または全部取得してあるときの文。まだ何も無ければ空。"""
    left = whole = 0
    for ready, profile in ((model_ready(engine), getattr(model_download_view, MODELS[engine])),
                           (translator_ready(), model_download_view.translator_profile)):
        profile = profile()
        whole += total(profile)
        left += 0 if ready else model_download_view.remaining(profile, hub_folder())
    if not left:
        if engine in ("wan14", "wan14i") and not model_ready(engine):
            return "モデルのファイルはそろっていますが、確認が必要です。"
        return "モデルは取得済みです。"
    size = size_text(left)
    return f"途中まで取得済みで、残りは約 {size} です。" if left < whole else ""


def _ai_item(kind):
    # 同梱の一式に、GPU 用の PyTorch だけを足す。中身の無い GPU 用の環境は、取得し終わった物に数えず、その環境に入れ直す
    beside = kind == "gpu" and bool(bundled_ai.find()) and not getting_started.gpu_hollow()
    size, space = gpu_setup.torch_bytes(kind, beside)
    rough = False
    root = gpu_setup.data_root() or Path.home()
    if beside:
        if gpu_setup.placed(root):
            size, space, rough = 0, gpu_setup.BESIDE_SPACE, True  # 前の回か前の版で取得し終わり、動くかの確認だけが残っている
        return Item("AI を動かす部品", size, space, root, rough=rough)
    env = root / (gpu_setup.CPU_ENV_NAME if kind == "cpu" else gpu_setup.ENV_NAME)
    if getting_started.torch_build(env / "Scripts" / "python.exe") == ("cpu" if kind == "cpu" else "cuda"):
        size, space, rough = 0, gpu_setup.OTHER_SPACE, True  # 前の回の途中で、いちばん大きい部品まで入っている
    return Item("AI を動かす部品", size, space, root, rough=rough)


class Plan:
    """この PC と作り方から決めた、これから入れる物。もう入っている物は並べない。

    engine は頼まれた生成モデル。None なら、この PC で最初に選ばれる物。"" なら、生成モデルを使わない。
    最初に選ばれる物は、GPU 用の準備と、文章から作る動画モデルの取得が済んでいる PC のほかは、GPU があっても AI 作画。GPU 用の部品とモデルは数十 GB あり、
    取得や GPU の都合で止まると、最初の動画を作れない。動画モデルは、AI 作画で作れたあとに足す物にする。
    writer は、脚本か相談の文章モデルも使うか。swap は、GPU を使えないと分かったときに、別の作り方で続けてよいか。
    asked は最初に伝えた生成モデルで、settle のあとも変えない（替わったことを、あとで伝えるため）。
    """

    def __init__(self, engine="", *, japanese=True, model_path="", writer=False, swap=True, own_picture=False, follower=""):
        from . import video_preflight
        ready = getting_started.ai_state()[0]
        self.setup = getting_started.needs_setup()
        if engine in getting_started.GPU_ENGINES and getting_started.needs_gpu_setup():
            ready, self.setup = "", True  # CPU の作成は同梱の一式で動くので、GPU の要る生成モデルのときだけ準備する
        # GPU はあるのに使えないと分かっている理由（video_preflight.gpu_blocked の値）。画面で、その理由とすることを伝える
        self.blocked = "" if ready else video_preflight.known_blocked()
        # 偽なら、AI の準備でも、GPU 用の部品を入れない。脚本と相談は、いつも CPU で動く。MiniMax H3 が AI 用の Python でするのは、指示を英語に直す所だけ
        self.gpu_wanted = engine not in (None, "h3") and not (writer and not engine)
        self.kind = ready or ("cpu" if not self.gpu_wanted or self.blocked or video_preflight.nvidia_absent() else "gpu")
        self.engine = (getting_started.text_movie() if self.kind == "gpu" and getting_started.wan_first() else "turbo") if engine is None else engine
        self.asked = self.engine
        self.gpu_note = ""  # GPU はあるのに使えなかったときの、理由とすること（別の作り方に替えたことと、いっしょに伝える）
        self.japanese, self.model_path, self.writer, self.swap = japanese, model_path, writer, swap
        self.own_picture = own_picture  # AI 作画の絵を、手持ちの画像モデルで描くか。描けるなら、標準の絵のモデルは取らせない
        self.follower = follower  # 長い動画の 2 場面目からを作る生成モデル（long_movie.follower）。無ければ、そのモデルも入れる
        self.items = [_ai_item(self.kind)] if self.setup else []
        # AI 用の Python の指定が誤っているなど、ここで準備しても直らない PC では、使えないモデルを取らせない。
        # 理由は、作成の入口が伝える
        if ready or self.setup:
            self.items += self._models()

    def _models(self):
        items = []
        if self.writer and not writer_ready():
            items.append(_model_item("脚本・相談用のモデル（Qwen3 0.6B）", model_download_view.writer_profile()))
        if self.engine in MODELS and not self.model_path and not (self.own_picture and self.engine == "turbo") and not model_ready(self.engine):
            profile = getattr(model_download_view, MODELS[self.engine])()
            items.append(_model_item(f"動画を作るモデル（{profile.title.replace(' (Diffusers)', '')}）", profile))
        if self.follower and not model_ready(self.follower):
            profile = getattr(model_download_view, MODELS[self.follower])()
            items.append(_model_item(f"{FOLLOWER}（{profile.title}）", profile))
        if self.engine in MODELS and self.japanese and not translator_ready(self.model_path):
            items.append(_model_item(TRANSLATOR, model_download_view.translator_profile()))
        return items

    def add_lost(self, engine, path):
        """「このモデルを使う」で選んだ公式のモデルのファイルが消えていたら、その分を、入れる物に足す。"""
        if engine not in MODELS:
            return
        if (self.setup or not getting_started.ai_state()[0]) and (engine not in ("wan14", "wan14i") or self.engine != engine):
            return
        profile = getattr(model_download_view, MODELS[engine])()
        try:
            root = profile.snapshot_root(hub_folder())
        except store.ModelStoreError:
            return
        # 別の置き場の物は、ここで取得しても使われない
        if Path(path).resolve() == root and Path(root.anchor).exists() and not _managed(profile):
            self.items.append(_model_item(f"動画を作るモデル（{profile.title.replace(' (Diffusers)', '')}）", profile))

    def add_broken_translator(self):
        """自分で選んだフォルダーで作る人の翻訳モデル。ふだんは作成の処理に任せ、共有の物が壊れたときだけ、入れる物に足す。"""
        from .translator_model_store import shared_broken
        if not self.setup and getting_started.ai_state()[0] and shared_broken() and not translator_ready():
            self.items.append(_model_item(TRANSLATOR, model_download_view.translator_profile()))

    def learn(self):
        """始める前に、GPU が無いか使えないという答えが届いていたら、CPU 用に入れる物へ替えて、見せる物が変わったときに True を返す。"""
        from . import video_preflight
        if self.setup and not self.gpu_wanted and not self.blocked:  # 入れる物は同じ。GPU の理由とすることだけを足す
            self.blocked = video_preflight.known_blocked()
            return bool(self.blocked)
        if not self.setup or self.kind != "gpu":
            return False
        self.blocked = video_preflight.known_blocked()
        if not self.blocked and not video_preflight.nvidia_absent():
            return False
        self.settle("cpu")
        self.setup = not getting_started.bundle_in_use()  # 同梱の一式がある PC では、CPU 用を作らない
        self.items = ([_ai_item("cpu")] if self.setup else []) + self._models()
        return True

    def settle(self, kind):
        """AI の準備の結果に合わせる。CPU 用になったら、GPU の要るモデルを取りに行かない。

        逆（GPU を使えると分かったとき）には替えない。大きさを見せていない物を、黙って取らないため。"""
        self.kind = kind
        if kind == "cpu" and self.follower:  # 続きの場面を作るモデルも、GPU が無いと使えない
            self.follower = ""
            self.items = [item for item in self.items if not item.name.startswith(FOLLOWER)]
        if kind == "cpu" and self.engine in getting_started.GPU_ENGINES:
            # 資料絵の要る作り方は、文章だけの作り方に置き換えられない。モデルは取らず、作成の入口で理由を伝える
            self.engine = "turbo" if self.engine in getting_started.TEXT_MOVIES and self.swap else ""
            self.model_path, self.writer = "", False
            self.items = [item for item in self.items if item.profile is None] + self._models()

    def heavy(self):
        """翻訳モデルのほかに、入れる物があるか。翻訳モデルはどの作り方でも要るので、それだけなら、作り方を替えても変わらない。"""
        return any(item.name != TRANSLATOR for item in self.items)

    @property
    def size(self):
        return sum(item.size for item in self.items if not item.done)

    def space(self, rough=True):
        """ドライブごとの（保存先, 要る空き, いまの空き）。空きを読めないときは None。rough を外すと、目安の分を数えない。"""
        drives = {}
        for item in self.items:
            if item.done or item.rough and not rough:
                continue
            anchor = item.folder.absolute()
            while not anchor.exists() and anchor != anchor.parent:
                anchor = anchor.parent
            try:
                key, free = os.stat(anchor).st_dev, shutil.disk_usage(anchor).free
            except OSError:
                key, free = str(anchor), None
            folder, need, _ = drives.get(key, (item.folder, 0, free))
            drives[key] = (folder, need + item.space, free)
        return list(drives.values())

    def shortage(self):
        """空きの足りないドライブの、（保存先, 足りない大きさ）。"""
        return [(folder, need - free) for folder, need, free in self.space(rough=False) if free is not None and free < need]


def size_text(size):
    """窓に出す大きさ。設定の小さなファイルだけを取得するときに、0 MB と出さない。"""
    return store.partial_size_text(size).removeprefix("約")


def _confirmation(item):
    """通信しない公式A14Bの照合だけの段。サイズの揃った物を、黙って取り直さない。"""
    if item.done:
        return False
    if item.confirm_only:
        return True
    if item.size or not item.profile or not getattr(item.profile, "forms", None):
        return False
    try:
        return item.profile.forms.readiness(item.profile.snapshot_root(hub_folder())) == "check"
    except (OSError, store.ModelStoreError):
        return False


def _only_confirmation(plan):
    pending = [item for item in plan.items if not item.done]
    return bool(pending) and all(_confirmation(item) for item in pending)


def start_words(plan, work=""):
    """始めるボタンの名前。AI の準備の要らないときに、準備と書かない。"""
    if _only_confirmation(plan):
        return {"作成": "確認して作る", "相談": "確認して相談する"}.get(work, "モデルを確認する")
    return START.get(work, START_ONLY) if plan.setup else FETCH.get(work, FETCH_ALONE)


def make_setup():
    """AI の準備の手順。この PC では準備できないときは None。"""
    if not gpu_setup.available():
        return None
    return gpu_setup.GpuSetup(gpu_setup.data_root(), gpu_setup.requirements_file(), bundle=bundled_ai.find())


def minutes(size, megabits=100):
    return max(1, round(size * 8 / (megabits * 1e6) / 60))


REST = "残りの部品を入れます。大きさは、入れるときに決まります。"


def time_text(plan):
    if _only_confirmation(plan):
        return "通信量: 0 バイト。保存済みの公式ファイルを照合します。"
    if not plan.size:
        return REST
    left = minutes(plan.size)
    span = f"{left} 分" if left < 60 else f"{left // 60} 時間 {left % 60} 分"
    return (f"取得に {span}（100 Mbps の回線のとき）。"
            + ("部品を入れる時間が、ほかにかかります。" if plan.setup else ""))


def space_text(plan):
    rows = []
    for folder, need, free in plan.space():
        have = "空きを読めませんでした" if free is None else f"いまの空き {size_text(free)}"
        size = f"{size_text(need)}（{have}）" if need else f"残りの部品の分（{have}）"
        rows.append(size + (f"  {folder.anchor or folder}" if len(plan.space()) > 1 else ""))
    if plan.setup and plan.size and not (plan.kind == "gpu" and bundled_ai.find()):
        # ほかの部品は、入れる日によって版と大きさが変わる
        rows.append("ほかの部品の版によって、要る空きは少し変わります。余裕を持って空けてください。")
    if not plan.shortage() and any(free is not None and free < need for _, need, free in plan.space()):
        rows.append("残りの部品の大きさは目安です。このまま始められますが、空きが足りないと、途中で止まることがあります。")
    return "\n".join(rows)


def places_text(plan):
    return "\n".join(dict.fromkeys(str(item.folder) for item in plan.items if not item.done))


def notes(plan):
    """大きさの表に出せない物の説明。"""
    from .key_motion import SIZE as rife
    from .portrait import SR_BYTES
    lines = []
    if plan.blocked and plan.setup:
        lines.append("".join(getting_started.gpu_advice(plan.blocked)))
    if any(item.profile is None and item.size for item in plan.items):
        lines.append("AI を動かす部品は、GPU 用の PyTorch だけを取得します。ほかの部品は、アプリに同梱の物を使います。"
                     if plan.kind == "gpu" and bundled_ai.find() else
                     "AI を動かす部品のうち、いちばん大きい PyTorch の大きさです。ほかの部品の大きさは、入れるときに決まります。")
    if plan.setup and plan.engine in getting_started.TEXT_MOVIES and plan.swap:
        cpu, turbo = gpu_setup.torch_bytes("cpu")[0], _model_item("", model_download_view.turbo_profile()).size
        parts = "" if getting_started.bundle_in_use() else f"CPU 用の部品（{store.format_size(cpu)}）と "
        lines.append(f"GPU を使えないと分かったときは、動画モデルの代わりに、{parts}"
                     f"SD-Turbo（{store.format_size(turbo)}）を入れて、AI 作画で作ります。")
    if any(item.name.startswith(FOLLOWER) for item in plan.items):
        lines.append(FOLLOWER_NOTE)
    rife = 0 if bundled_models.ready(bundled_models.RIFE) else rife
    sharpen = 0 if bundled_models.ready(bundled_models.SHARPEN) else SR_BYTES
    if plan.engine == "h3":
        pass  # 動きをなめらかにする小さなモデルは使わない
    elif plan.engine in MODELS:
        later = rife + (sharpen if SAME_MODEL.get(plan.engine, plan.engine) == "turbo" else 0)
        if later:
            lines.append(f"動きをなめらかにする小さなモデル（{store.format_size(later)}）は、作成の中で取得します。")
    elif not plan.writer and rife + sharpen:
        lines.append(f"動きや絵をなめらかにする小さなモデル（合わせて {store.format_size(rife + sharpen)}）は、要るときだけ、作成の中で取得します。")
    return "\n".join(lines)


def rest_text(seconds):
    """残り時間の目安の書き方。準備の窓と、動画の作成中とで、同じにする。"""
    rest = max(1, round(seconds / 60))
    return f"{rest} 分" if rest < 60 else f"{rest // 60} 時間 {rest % 60} 分"


def _label(text="", name="", *, wrap=True):
    label = getting_started._StatusLabel(text)
    label.setObjectName(name)
    label.setWordWrap(wrap)
    return label


class PlanTable(QFrame):
    """入れる物の表。始めたあとは、同じ行に、済んだ印と進みを出す。"""

    def __init__(self, plan):
        super().__init__()
        self.plan = plan
        grid = self.grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self.rows = []
        self.total = None
        self.fill()

    def fill(self, started=False):
        while self.grid.count():
            old = self.grid.takeAt(0).widget()
            old.hide()  # 消えるまでの間、新しい行の下に透けて見えないようにする
            old.deleteLater()
        self.rows = []
        for row, item in enumerate(self.plan.items):
            mark, name = QLabel("✓" if item.done else "○"), _label(item.name)
            detail = QLabel("済み" if item.done else size_text(item.size) if item.size else "確認が必要（通信0B）" if _confirmation(item) else "残りを入れます")
            mark.setVisible(started)
            detail.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            for column, label in enumerate((mark, name, detail)):
                self.grid.addWidget(label, row, column)
            name.show()  # 出ている画面で行を作り直したときも、すぐに高さの計算へ入れる
            detail.show()
            self.rows.append((mark, name, detail))
        self.total = QLabel(size_text(self.plan.size), objectName="heading")
        self.total.setAlignment(Qt.AlignmentFlag.AlignRight)
        title = QLabel("合計", objectName="heading")
        for column, label in ((1, title), (2, self.total)):
            self.grid.addWidget(label, len(self.plan.items), column)
            label.setVisible(not started and bool(self.plan.size))


class Facts(QFrame):
    """時間の目安、保存先、要る空き容量と、足りないときの知らせ。"""

    def __init__(self, plan):
        super().__init__()
        self.plan = plan
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        self.values = []
        for row, title in enumerate(("時間の目安", "保存先", "要る空き容量")):
            head, value = QLabel(title, objectName="muted"), _label()
            head.setAlignment(Qt.AlignmentFlag.AlignTop)
            grid.addWidget(head, row, 0)
            grid.addWidget(value, row, 1)
            self.values.append(value)
        root.addLayout(grid)
        self.note = _label(name="muted")
        root.addWidget(self.note)
        self.links = QLabel()
        self.links.setWordWrap(True)
        self.links.setOpenExternalLinks(True)
        root.addWidget(self.links)
        self.warning = _label(name="heading")
        root.addWidget(self.warning)
        self.refresh()

    def refresh(self, checked=False):
        """いまの状態に合わせる。checked は、利用者が空き容量を調べ直したか。"""
        plan = self.plan
        for label, text in zip(self.values, (time_text(plan), places_text(plan), space_text(plan))):
            label.setText(text)
        self.note.setText(notes(plan))
        links = [(item.profile.title.replace(" (Diffusers)", ""), item.profile.terms_url)
                 for item in plan.items if item.profile and item.profile.terms_url]
        self.links.setText("配布元と利用条件: " + "、".join(f'<a href="{escape(url)}">{escape(title)}</a>' for title, url in links))
        self.links.setVisible(bool(links))
        short = plan.shortage()
        # 調べ直しても足りないときに文が同じだと、ボタンが効いていないように見えるので、調べた時刻を添える
        again = f"調べ直しましたが、まだ足りません（{time.strftime('%H:%M:%S')}）。\n" if checked and short else ""
        self.warning.setText(again + "\n".join(f"空き容量が {size_text(lack)} 足りません（{folder.anchor or folder}）。"
                                       for folder, lack in short)
                             + ("\n不要なファイルを消すなどして空きを作ると、始められます。" if short else ""))
        self.warning.setVisible(bool(short))
        return not short


class FirstSetup(QDialog):
    """要る物を 1 回だけ見せ、同意のあとは最後まで順に入れる画面。全部済むと、自分で閉じる。

    閉じたときの outcome は、"ok"（全部済んだ）、"later"（始めなかった）、"stopped"（途中で止まった）。
    """

    _local = _local_for = None  # 通信の代わりに使うフォルダーと、それを選んだ段
    _marks = ()  # いまの段の、直前 1 分の（時刻, 取れている量）
    _still = 0.0  # 取れている量が、最後に増えた時刻
    _gap = 0.0  # その前に増えた時刻からの間隔（秒）
    _moved = ""  # いまの段のモデルを、決めてある保存先と違う場所に置いたことの知らせ

    def __init__(self, parent, plan, *, work="", gpu=False, started=False, after="", drawing=None, draw_first=False, draw_note=""):
        """drawing は、GPU 用の準備の代わりに AI 作画で作るときの Plan。渡すと、「AI 作画で作る」の出口を出す（offer_setup）。"""
        super().__init__(parent)
        self.drawn = False  # 「AI 作画で作る」に替えたか
        self._draw_next = False  # 動いている準備を止めたら、AI 作画へ進むか
        self._draw_first = draw_first
        self.plan, self.work = plan, work
        self.outcome, self.stopped_at, self.log = "later", "", []
        self.job = None
        self._current = None
        self._closing = False
        self._error = ""
        self.resize(600, 300)
        outer = QVBoxLayout(self)
        # 画面の低い PC でも、大きさ、保存先、空き容量を全部読んでから決められるように、中身をスクロールできるようにする
        scroll = self._scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll, 1)
        page = getting_started._Page()
        scroll.setWidget(page)
        root = self._root = QVBoxLayout(page)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)
        self.heading = QLabel(objectName="heading")
        root.addWidget(self.heading)
        self._lead_words = gpu, after
        self.exit = (getting_started.DrawInstead(self._draw_instead, drawing, draw_note, setup=plan.setup)
                     if drawing is not None else None)
        self._name()
        self.lead = _label(self._lead(gpu, after))
        root.addWidget(self.lead)
        self.table = PlanTable(plan)
        root.addWidget(self.table)
        self.facts = Facts(plan)
        root.addWidget(self.facts)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(10)
        root.addWidget(self.bar)
        self.message = _label()
        self.message.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.message)
        root.addStretch(1)
        row = self._buttons = QHBoxLayout()
        self.copy_button = QPushButton(gpu_setup.COPY)
        self.copy_button.setToolTip("止まるまでの出力を、ユーザー名と PC の名前を伏せてコピーします。")
        self.copy_button.setAutoDefault(False)
        self.copy_button.clicked.connect(self._copy_record)
        self.copy_button.hide()
        row.addWidget(self.copy_button)
        self.local_button = QPushButton(store.LOCAL)
        self.local_button.setAutoDefault(False)
        self.local_button.clicked.connect(self._choose_local)
        self.local_button.hide()
        row.addWidget(self.local_button)
        row.addStretch(1)
        self.later_button = QPushButton("あとで")
        self.later_button.clicked.connect(self.reject)
        self.cancel_button = QPushButton("中止")
        self.cancel_button.clicked.connect(self.cancel)
        self.start_button = QPushButton(objectName="export")
        self.start_button.clicked.connect(self._pressed)
        for button in (self.later_button, self.cancel_button, self.start_button):
            row.addWidget(button)
        # 低い画面でも、始められない理由がいつも見えるように、スクロールの外の、ボタンのすぐ上に出す
        outer.addWidget(self.facts.warning)
        if self.exit:
            outer.addWidget(self.exit)
        outer.addLayout(row)
        for widget in (self.bar, self.message, self.cancel_button):
            widget.hide()
        self.cancel_button.setAutoDefault(False)  # 続けて Enter を押した人の準備を、中止にしない
        self.later_button.setAutoDefault(False)
        self._offer()
        # 棒の動かない部品の取り込みでも、止まって見えないように、かかった時間を進める
        self._clock = QTimer(self, interval=1000)
        self._clock.timeout.connect(self._tell_progress)
        self._gpu_watch = getting_started.watch_gpu(self, self._learned_gpu)
        self._start_when_shown = started and not plan.shortage()

    def _name(self):
        """窓の題と見出しを、入れる物に合わせる。モデルを取得するだけの人に、準備と書かない。"""
        plan = self.plan
        self.setWindowTitle(("モデルの確認" if _only_confirmation(plan) else "まとめて準備" if plan.setup else "モデルの取得") + "  |  MovieMaker")
        self.heading.setText("モデルの確認が必要です" if _only_confirmation(plan) else "モデルの取得が要ります" if not plan.setup
                             else "選んである生成モデルは、GPU 用の準備がまだです" if self.exit and self._draw_first
                             else "最初の 1 回だけ、GPU 用の準備が要ります" if getting_started.bundle_in_use()
                             else "最初の 1 回だけ、準備が要ります")

    @property
    def _resume(self):
        if getattr(self, "_checking_model", False):
            return "もう一度確認する"
        return RESUME if self.plan.setup else FETCH_RESUME

    def _lead(self, gpu, after):
        name = ENGINE_NAMES.get(self.plan.engine) if self.plan.swap else None
        after = after or {"作成": f"続けて「{name}」で動画を作ります。" if name else "続けて動画を作ります。",
                 "相談": "続けて相談を始めます。"}.get(self.work, "チャットに文を書くだけで、動画を作れます。" if name else "AI の機能を使えます。")
        if gpu and self.plan.setup:
            after += "この作り方には NVIDIA の GPU が要ります。使えない PC だと分かったときは、作らずにお知らせします。"
        if self.exit and self.plan.setup and self._draw_first:
            # いま選び直したのでない人は、なぜ準備の窓が出たのかが分からない
            return ("選んである生成モデルは、NVIDIA の GPU 用の準備が済むまで使えません。下の「AI 作画で作る」なら、準備なしで作れます。"
                    f"準備をするときは、次の物をこの PC に入れます。入れ終わると、{after}")
        first = "次の物をこの PC に入れます。" if self.plan.setup else FETCH_ONLY
        return f"{first}押すのは 1 回だけです。入れ終わると、{after}"

    def _offer(self, checked=False):
        """始める前の見せ方。空きが足りなければ、始める代わりに、調べ直すボタンにする。"""
        fits = self.facts.refresh(checked)
        words = GPU_START if self.exit and self.plan.setup and self.plan.kind == "gpu" else start_words(self.plan, self.work)
        self.start_button.setText(words if fits else CHECK_SPACE)
        self._show_exit()
        self._recommend(self._draw_first and self.plan.setup)

    def _recommend(self, drawing):
        """Enter とスペースキーで押される、いちばん勧めるボタンを決める。並び順で先の「あとで」にはしない。"""
        drawing = bool(self.exit) and not self.exit.isHidden() and drawing
        if self.exit:
            self.exit.lead_with(drawing)
            getting_started.accent(self.start_button, not drawing)
        button = self.exit.button if drawing else self.start_button
        button.setDefault(True)
        button.setFocus()

    def _show_exit(self):
        """AI の準備か、選んだ動画モデルの取得が残っている間だけ、出口を見せる。AI 作画へ替わったときは、もう要らない。"""
        if self.exit:
            waiting = any(not item.done and (item.profile is None or self.plan.engine != "turbo" and item.name != TRANSLATOR)
                          for item in self.plan.items)
            self.exit.setVisible(not self.drawn and (waiting or self._stopped))

    def _draw_instead(self):
        """「AI 作画で作る」。大きさは見せてあるので、もう一度は聞かずに、AI 作画に要る物だけを入れて続ける。"""
        if self.running():
            self._draw_next = True
            self.exit.button.setEnabled(False)
            self.cancel()
            return
        if self.drawn or self._closing or self.result():
            return
        self.drawn, self._draw_next, self._stopped, self._current = True, False, False, None
        self.plan = self.table.plan = self.facts.plan = self.exit.plan
        self._name()
        self._lead_words = False, ""
        self.exit.hide()
        if not self.plan.items:
            self.outcome = "ok"
            self.accept()
        elif self.plan.shortage():
            self.outcome = "later"
            self.lead.setText(self._lead(*self._lead_words))
            self.table.fill()
            self.message.hide()
            self.copy_button.hide()
            self.facts.show()
            self._offer()
            self._fit()
        else:
            self._begin()

    _stopped = False  # 途中で止まった知らせを出しているか

    def _learned_gpu(self):
        """GPU を使えないという答えが、画面を出したあとに届いた。始める前なら、入れる物を見せ直す。"""
        if self.outcome != "later" or self._closing or self.result() or not self.plan.learn():
            return
        self._name()
        self.lead.setText(self._lead(*self._lead_words))
        self.table.fill()
        self._offer()
        self._fit()

    def _pressed(self):
        if self.outcome == "later" and (self.start_button.text() == CHECK_SPACE or self.plan.shortage()):
            self._offer(checked=self.start_button.text() == CHECK_SPACE)  # 調べ直すだけにする。空きができても、押した言葉と違うことは始めない
            self._fit()
        else:
            # 足りないフォルダーを選んだあとでも、通信に戻れるようにする。フォルダーは忘れない。写す途中で止めた人が、
            # 選び直さずに続けられるように、そろっていればそこから写す
            self._local_for = None
            self._begin()

    def running(self):
        return self.job is not None

    def _begin_shown(self):
        """見えている間だけ始める。見えない窓が裏で進むと、止める手段が無く、ほかの窓の取得ともぶつかる。"""
        if self.isVisible():
            self._begin()

    def _begin(self):
        if self.running() or self._closing or self.result():
            return
        self.outcome, self._error, self._stopped = "stopped", "", False
        self.heading.setText("モデルを確認しています" if _only_confirmation(self.plan) else "準備しています" if self.plan.setup else "モデルを取得しています")
        self.lead.setText("ほかの作業をしていてかまいません。全部済むと、この画面は自分で閉じます。"
                          "済んだときと、途中で止まったときは、タスクバーで知らせます。")
        self.facts.hide()
        self.facts.warning.hide()
        self.later_button.hide()
        self.start_button.hide()
        self.copy_button.hide()
        self.local_button.hide()
        self.start_button.setDefault(False)
        if self.exit:
            self.exit.button.setDefault(False)
            self.exit.lead_with(False)
        self.cancel_button.setEnabled(True)
        self.message.setObjectName("")
        for widget in (self.bar, self.message, self.cancel_button):
            widget.show()
        self._clock.start()
        self._next()

    def _next(self):
        """まだの段を 1 つ始める。無ければ、画面を閉じて続きへ進む。"""
        self._show_exit()
        for item in self.plan.items:
            if not item.done and item.profile and getattr(item.profile, "forms", None) and _managed(item.profile):
                item.done = True  # 他の取得や中止直前の照合で済んだ一式は、もう読まない
        self.table.fill(started=True)
        self._current = next((item for item in self.plan.items if not item.done), None)
        if self._current is None:
            self._clock.stop()
            self.outcome = "ok"
            getting_started.call_attention(self)
            self.accept()
            return
        self.stopped_at = self._current.name
        mark = self.table.rows[self.plan.items.index(self._current)][0]
        mark.setText("▶")
        self._began, self._note, self._step, self._moved, self._check = time.monotonic(), "", "", "", ""
        self._seen, self._start_bytes, self._marks = {}, None, []
        self._cancelled = False
        self._checking_model = False
        self.bar.setRange(0, 0)
        try:
            job = self._fetch() if self._current.profile else self._prepare()
        except Exception:
            self._record("始められませんでした", traceback.format_exc())
            job = None
        if job is None:
            self._stop(self._setup_failure("error" if self._current.profile or gpu_setup.available() else "unsupported"))
            return
        self.job = job
        job.finished.connect(self._ended)
        self._tell_progress()
        self._fit()
        job.start()

    def _prepare(self):
        setup = self.setup = make_setup()
        if setup is None:
            return None
        setup.gpu_wanted = self.plan.gpu_wanted
        job = gpu_setup.SetupThread(setup, self)
        self._result = None
        job.step.connect(self._on_step)
        job.done.connect(self._on_result)
        return job

    def _on_step(self, index):
        names = gpu_setup.steps(self.setup.mode)
        rows = list(self.setup.rows)  # 通らない手順は、数に入れない
        at = f"{rows.index(index) + 1} / {len(rows)}"
        self._step = f"手順 {at}　{names[index][1]}"
        self._detail(at)
        self._tell_progress()

    def _on_result(self, result):
        self._result = result

    def _choose_local(self):
        """取得の代わりに、別の PC で取得した物のフォルダーを使う。1 つのフォルダーに全部あれば、続くモデルでも聞かない。"""
        if folder := model_download_view.choose_local_folder(self):
            self._local, self._local_for = folder, self._current
            self._begin()

    def _fetch(self):
        # 通信0の確認段では、失敗しても同意のない取り直しへ進まない。通常の取得段は従来通り。
        self._checking_model = _confirmation(self._current)
        if self._checking_model:
            self._current.confirm_only = True
        job = model_download_view.Transfer(hub_folder(), not self._checking_model, self, self._current.profile,
                                           replacing=not self._checking_model, source=None if self._checking_model else self._local,
                                           fallback=self._current is not self._local_for)
        self._result = None
        job.progress.connect(self._on_bytes)
        job.checking.connect(self._on_check)
        job.note.connect(self._on_note)
        job.aside.connect(self._on_aside)
        job.place.connect(self._on_place)
        job.picked.connect(self._on_picked)
        job.result.connect(self._on_fetched)
        return job

    def _on_fetched(self, files, error):
        profile = self._current.profile
        self._result = "ok" if files == profile.file_count else "error"
        self._error = error
        if self._result == "ok" and getattr(profile, "forms", None) and not _managed(profile):
            self._result = "error"
            self._error = profile.forms.MODEL_CHECK

    def _on_check(self, path, done, size):
        """照合の進み。何点目の何 % かを出して、止まって見えないようにする。"""
        files = [item.path for item in self._current.profile.files]
        at = f"{files.index(path) + 1} / {len(files)} 点目　" if path in files else ""
        self._check = f"ファイルが正しいかを確かめています。{at}{done * 100 // size}%"
        self._tell_progress()

    def _on_note(self, _path, text):
        self._note = text

    def _on_aside(self, text):
        self._note = text

    def _on_place(self, text):
        self._moved = text

    def _on_picked(self, profile):
        """別の版の一式を使うことになった。残りと進み具合を、そちらで数える。"""
        item = self._current
        item.profile = profile
        item.size = item.space = model_download_view.remaining(profile, hub_folder())
        self._seen, self._start_bytes = {}, None

    def _on_bytes(self, path, done, _size):
        """ファイルごとの進みを、段の全体の進みにする。"""
        self._check = ""
        self._seen[path] = done
        profile, item = self._current.profile, self._current
        if self._start_bytes is None:
            self._shown = ""
            self._start_bytes, self._began = total(profile) - item.size, time.monotonic()
            self._ready = {f.path: f.size for f in profile.files
                           if store.files_present(profile.snapshot_root(hub_folder()), (f,))}
        whole = total(profile)
        have = min(whole, sum({**self._ready, **self._seen}.values()))
        percent = have * 100 // whole
        self._have = have
        if self.bar.maximum() != 100 or self.bar.value() != percent:
            self.bar.setRange(0, 100)
            self.bar.setValue(percent)
        # 大きいモデルの 1% は数百 MB ある。棒が動かない間も、取得した量は MB の単位で進める
        text = f"{have / 1e6:,.0f} MB / {store.format_size(whole)}" if whole >= 1e9 else f"{store.format_size(have)} / {store.format_size(whole)}"
        if text != self._shown:
            self._shown = text
            self._detail(text)

    def _detail(self, text):
        self.table.rows[self.plan.items.index(self._current)][2].setText(text)

    def _speed(self, now):
        """この 1 分の、1 秒に取れた量。まだ分からないときと、何も届いていない間は 0。

        始めからの平均では、PC のスリープと、通信が止まっていた時間まで数え、そのあと、残り時間が何倍にも長く出る。
        配布元の返事を待っている間のように、何も届かない時間が STALLED 続いたら、見積もらない。前に届いた分だけで割ると、
        残り時間が何万時間にもなる。届き始めたら、止まっていた間を捨てて、そこから測り直す。
        """
        if self._marks and (now - self._marks[-1][0] > SLEPT or self._have < self._marks[-1][1]):
            self._marks = []  # スリープから戻ったか、ファイルを最初から取り直している
        # 数秒ごとにまとまって届く回線を、止まりとみなさない。みなすと、測り直しが続いて、見積もりがいつまでも出ない
        patience = min(max(STALLED, 2 * self._gap), STALLED_MAX)
        if not self._marks or self._have != self._marks[-1][1]:
            self._gap = now - self._still if self._marks else 0.0
            if self._gap >= patience:
                self._marks = self._marks[-1:]  # 止まっていたあとに、届き始めた
            self._still = now
            patience = min(max(STALLED, 2 * self._gap), STALLED_MAX)
        self._marks = [*self._marks, (now, self._have)]
        while now - self._marks[0][0] > SPEED_SECONDS:
            del self._marks[0]
        if now - self._still >= patience:
            return 0
        began, had = self._marks[0]
        return (self._have - had) / (now - began) if now - began > 10 else 0

    def _tell_progress(self):
        if self._current is None or self._cancelled:
            return
        place = f"{self.plan.items.index(self._current) + 1} / {len(self.plan.items)} 段目　{self._current.name}"
        now = time.monotonic()
        spent = now - self._began
        lines = [place, self._step] if self._step else [place]
        if self._start_bytes is not None:
            left = total(self._current.profile) - self._have
            speed = self._speed(now)
            if left <= 0:
                lines.append(self._check or "取得した物が正しいかを確かめています。")
            elif speed and left / speed < REST_LIMIT:
                lines.append("この段の残り時間の目安　" + rest_text(left / speed))
        elif self._check:  # 前に取得した分を、続きの前に照合している
            lines.append(self._check)
        # 通信が遅い間も、止まって見えないように、いつも出す
        lines.append(f"この段を始めてから　{int(spent // 60)} 分 {int(spent % 60)} 秒")
        lines += [text for text in (self._note, self._moved) if text]
        before = self.message.text().count("\n")
        self.message.setText("\n".join(lines))
        if len(lines) - 1 > before:
            self._fit()

    def _ended(self):
        """1 つの段の処理が終わった。結果を見て、次の段へ進むか、止まった所を伝える。"""
        job, self.job = self.job, None
        if job is None:
            return
        job.wait()
        job.deleteLater()
        item, result = self._current, self._result or "error"
        if item.profile is None:
            self._record(result, "\n".join(map(str, getattr(self.setup, "log", ()))))
        elif result != "ok":
            self._record("取得が止まりました", self._error or "中止")
        if result == "ok" and item.profile is None:
            kind = getting_started.ai_state()[0]
            if kind:
                fallback = getattr(self.setup, "fallback", False)
                self.plan.gpu_note = "".join(gpu_setup.fallback_text(fallback)) if fallback else ""
                self.plan.settle(kind)
            else:
                result = "error"
        if result == "ok":
            item.done = True
            if not self._cancelled:
                self._next()
                return
        if self._cancelled:
            self._stop("中止しました。済んだ分は残っています。")
        elif self._checking_model:
            self._stop((self._error or "モデルを確認できませんでした。") + "\n通信での取得は行っていません。必要な場合はモデル一覧から取得し直してください。")
        elif item.profile is None:
            mode, fallback = getattr(self.setup, "mode", "gpu"), getattr(self.setup, "fallback", False)
            self._stop(self._setup_failure(result, mode, fallback))
        else:
            # 取得の部品の文は、別の画面のボタンの名前で次の操作を案内している
            self._stop((self._error or "モデルを取得できませんでした。インターネットへの接続を確かめてください。")
                       .replace("もう一度「ダウンロード」", f"「{self._resume}」").replace("「ダウンロード」", f"「{self._resume}」"))

    def _setup_failure(self, result, mode="gpu", fallback=False):
        """AI の準備が止まった理由。文が案内している「詳しい記録」の場所も、下に添える。"""
        from . import debuglog
        try:
            text = gpu_setup.failure_text(result, mode, fallback)
        except KeyError:  # 決まった結果のどれでもないときも、止まったことを必ず伝える
            text = gpu_setup.failure_text("error")
        if not self.plan.setup:  # モデルの取得だけの窓。「AI の準備は要りません」と書いてあるので、準備が止まったとは言わない
            text = text.replace("AI の準備が、想定", "モデルの取得が、想定")
        text = text.replace("もう一度試してください", f"「{self._resume}」を押してください")  # この画面にあるボタンの名前にする
        spare = "\n" + gpu_setup.BUNDLED_KEPT if getattr(getattr(self, "setup", None), "spare", False) else ""
        return f"{text}{spare}\n詳しい記録: {debuglog.log_file()}"

    def _stop(self, reason):
        self._clock.stop()
        self.bar.hide()
        self.cancel_button.hide()
        if self.exit:
            self.exit.button.setEnabled(True)
        if self._draw_next and not self._closing:
            self._draw_instead()
            return
        self._stopped = not self.drawn
        self._show_exit()
        item = self._current
        if not item.done:
            mark, _, detail = self.table.rows[self.plan.items.index(item)]
            mark.setText("×")
            detail.setText("止まりました")
            if item.profile and not item.confirm_only:
                # 続きは残りだけを取得する。大きさと、続きの残り時間を、いま残っている分に合わせる
                item.size = item.space = model_download_view.remaining(item.profile, hub_folder())
                if item.size:
                    detail.setText(f"止まりました（残り {store.partial_size_text(item.size)}）")
        self.heading.setText(f"「{item.name}」で止まりました")
        self.lead.setText(f"「{self._resume}」を押すと、済んだ段はやり直さずに、続きから進みます。")
        self.message.setText(reason)
        self.later_button.setText("あとで")
        self.later_button.show()
        self.start_button.setText(self._resume)
        self.start_button.show()
        self.copy_button.setText(gpu_setup.COPY)
        self.local_button.setVisible(item.profile is not None and not self._cancelled and not getattr(self, "_checking_model", False))
        self.copy_button.setVisible(item.profile is None and bool(self.log) and not self._cancelled)
        self._recommend(True)  # 止まった準備を繰り返させるより、いま作れる方を勧める
        self._fit()
        self._scroll.ensureWidgetVisible(self.message)
        if not self._cancelled:
            getting_started.call_attention(self)
        if self._closing:
            super().reject()

    def _copy_record(self):
        QApplication.clipboard().setText(gpu_setup.report_text(f"{self.stopped_at}で止まりました", self.log, gpu_setup.data_root()))
        self.copy_button.setText("コピーしました")

    def _record(self, title, text):
        from . import debuglog
        self.log.append(text)
        try:
            debuglog.write(f"まとめて準備: {self.stopped_at}: {title}", text)
        except (OSError, ValueError) as error:
            # 記録を書けなくても、準備の結果は変えない。書けなかったことは、この窓の記録に残す
            self.log.append(f"記録を書けませんでした: {type(error).__name__}: {error}")

    def cancel(self):
        if not self.running() or self._cancelled:
            return
        self._cancelled = True
        self.cancel_button.setEnabled(False)
        self.message.setText("中止しています…")
        if self._current.profile is None:
            self.setup.cancel()
        else:
            self.job.cancel.set()

    def reject(self):
        """「あとで」・Esc・×。動いている間は、中止して、止まり切ってから閉じる（裏で動かしたままにしない）。"""
        if self.running():
            self._closing = True
            self.cancel()
            return
        super().reject()

    def closeEvent(self, event):
        if self.running():
            event.ignore()
            self.reject()
            return
        super().closeEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._fit()
        if self._start_when_shown:
            self._start_when_shown = False
            QTimer.singleShot(0, self._begin_shown)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_bar()

    def _fit_bar(self):
        getting_started.fit_bar(self, self._scroll, self._root)

    def _fit(self):
        """いまの文が全部入る高さにする。画面から、はみ出させない。"""
        for widget in (self, *self.findChildren(QWidget)):
            widget.ensurePolished()
        self._root.activate()
        area = getting_started.available_area(self)
        outer = self.layout()
        margins = outer.contentsMargins()
        width = self.width() - margins.left() - margins.right()
        needed = (margins.top() + self._root.totalHeightForWidth(width) + outer.spacing()
                  + self._buttons.sizeHint().height() + margins.bottom())
        if not self.facts.warning.isHidden():
            needed += self.facts.warning.heightForWidth(width) + outer.spacing()
        if self.exit and not self.exit.isHidden():
            needed += self.exit.layout().totalHeightForWidth(width) + outer.spacing()
        self.resize(self.width(), min(max(needed, 300), area.height() - getting_started.FRAME_HEIGHT))
        self._fit_bar()
        overflow = self.frameGeometry().bottom() - area.bottom()
        if self.isVisible() and overflow > 0:
            self.move(self.x(), max(area.top(), self.y() - overflow))
