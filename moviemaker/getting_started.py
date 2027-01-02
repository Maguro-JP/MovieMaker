"""初めて開いた人向けの「はじめに」画面。

AI 動画に要る準備（AI 用の環境、動画モデル、日本語の翻訳モデル）を、1 つのボタンでまとめて入れられるようにする。
基本の操作を続けて見せ、1 つずつ入れたい人のためのボタンは、下に小さく置く。
"""
import os
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import (QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from . import bundled_models

SETTING = "guide/shown"
# 文章だけから、動作まで動かして作る動画モデル（勧める順）と、画面で使う名前、チャットで作る動画の大きさ
TEXT_MOVIES = ("wan14",)
MOVIE_NAMES = {"h3": "MiniMax H3", "wan14": "Wan 2.2 A14B", "wan": "Wan 2.1"}
MOVIE_SIZES = {"h3": (864, 480), "wan14": (832, 480), "wan": (640, 360)}  # A14B は、作った大きさのまま渡す。縮めると、細部が消える
# 映像が崩れやすいので、もう使わない動画モデルと、その一覧を持つモジュール。取得してある物も使わず、消すことだけができる
RETIRED = {"ltx": "ltx_model_store", "wan": "wan21_model_store", "wan22": "wan22_model_store", "vace": "vace_model_store"}


def replaced(old, new=""):
    """前の版で選んだ生成モデル old を、new に替えたことを伝える文。黙って替えると、前と違う映像になった理由が分からない。

    起動したときは、GPU を使えるかの答えがまだ届いていないので、new を書かない。"""
    if old == "Wan 2.2":
        old += " TI2V 5B"  # 今も使う「Wan 2.2 A14B」と見分けられるようにする
    return f"前に選んであった「{old}」は、映像が崩れやすいので、使わなくなりました。" + (
        f"「{new}」で作ります。" if new else "代わりの生成モデルは、この PC に合わせて選びます。")


USAGE = (
    "1. 中央の「どんな動画を作りますか」に、「夕暮れの海岸に白い波が打ち寄せる 4秒」のように書き、「動画を作る」を押します。\n"
    "2. この PC に合う作り方は、初めから選ばれています。自分で決めるときは、「制作」欄の「チャット」タブを使います。\n"
    "   NVIDIA の GPU があれば、人や物が動く「MiniMax H3」が選ばれます（使えない国では、「生成モデル」で「文章から動画 / Wan 2.2 A14B」を選びます）。"
    "NVIDIA の GPU が無い PC では、「文章から動画 / AI 作画」が、文章だけで作れます。"
    "ヘルプメニューの「MiniMax H3 オンライン版（有料）…」で設定すると、その PC でも MiniMax H3 で作れます。\n"
    "3. できた動画は、その場で再生されます。もう一度見るときは、作成履歴から再生できます。字幕や BGM は「動画編集」で足せます。\n"
    "モデルなしでも、「指示」タブの簡易アニメと、PNG・動画の編集と書き出しは使えます。"
)


def setup_script():
    """同梱の Setup-GPU.cmd の場所。配布版は展開先、開発時はリポジトリの直下。"""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return base / "Setup-GPU.cmd"


NOT_READY = "AI の準備がまだです。"
CPU_CAN = "立ち絵の待機・AI 作画・相談が使えます。"
CPU_NOTE = CPU_CAN + "MiniMax H3 などの動画モデルは、NVIDIA の GPU がある PC で使えます。"
CPU_MODEL_NOTE = ("この PC の AI 用の環境は CPU 用です。動画モデルは NVIDIA の GPU がある PC で使えます"
                  "（「AI 作画」は、この PC でも使えます）。")
# NVIDIA の GPU はあるのに使えなかった PC で、CPU_MODEL_NOTE の代わりに出す文
GPU_UNUSED_NOTE = ("この PC の AI 用の環境は CPU 用なので、動画モデルは使えません（「AI 作画」は使えます）。"
                   "NVIDIA の GPU を使えなかった理由は、上の「AI の準備」に出ています。")
# 同梱の一式で動いている PC で、CPU_NOTE と CPU_MODEL_NOTE の代わりに出す文
BUNDLED_READY = "準備なしで使えます（CPU 用）。"
BUNDLED_NOTE = CPU_CAN + "MiniMax H3 などの動画モデルは、NVIDIA の GPU 用の準備をすると使えます（選んで作成するときにも始められます）。"
BUNDLED_MODEL_NOTE = ("動画モデルには、NVIDIA の GPU 用の「AI の準備」が要ります。選んで作成するときに始められます"
                      "（「AI 作画」は、準備なしで使えます）。")
# 残した理由は前の準備のときの GPU の物なので、GPU を替えた人には、やり直せば使えることを伝える
GPU_CHANGED = "GPU を替えたときは、「AI の準備」をやり直してください。"
SETUP_LATER = ("AI の準備がまだのため、作成していません。"
               "ヘルプメニューの「はじめに・使い方…」から、いつでも準備を始められます。")
# ヘルプメニューの無い画面（短編、動画編集）で、SETUP_LATER の代わりに出す文
SETUP_AGAIN = "AI の準備がまだのため、作成していません。もう一度作成を始めると、準備を始められます。"
SETUP_UNFINISHED = "準備が途中で止まったため、作成していません。もう一度作成すると、済んだ段はやり直さずに、続きから始められます。"
# GPU 用の準備をしなくても、同梱の一式で CPU の作成ができる PC で、上の 3 つの代わりに出す文
CPU_STAYS = "AI 作画・立ち絵の待機・相談は、このまま使えます。"
GPU_LATER = "NVIDIA の GPU 用の準備がまだのため、作成していません。" + CPU_STAYS
MODELS_LATER = "モデルを取得しなかったため、作成していません。"
MODELS_UNFINISHED = "モデルの取得が途中で止まったため、作成していません。もう一度作成すると、続きから取得できます。"
NO_GPU = "この PC には NVIDIA の GPU が見つからないため、選んだ動画モデルは使えません。"


def torch_build(python):
    """その Python に入っている PyTorch の種類を、ファイルを読むだけで見る（Python は起動しない）。

    "cuda"（CUDA 版）・"cpu"（CPU 版）・""（PyTorch が無い、または種類が分からない）を返す。
    """
    python = Path(python)
    if python == Path(sys.executable):
        import importlib.util
        spec = importlib.util.find_spec("torch")
        folders = [Path(spec.origin).parent] if spec and spec.origin else []
    else:
        env = python.parent.parent  # Scripts/python.exe・bin/python の 2 つ上が環境のフォルダー
        # Windows に普通に入れた Python は、python.exe の隣に Lib がある
        sites = [env / "Lib" / "site-packages", *sorted(env.glob("lib/python3*/site-packages")),
                 python.parent / "Lib" / "site-packages"]
        folders = [site / "torch" for site in sites]
    for folder in folders:
        try:
            text = (folder / "version.py").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        found = re.search(r"^cuda\b[^=\n]*=\s*(\S+)", text, re.M)  # torch.version.cuda と同じ値
        if found:
            return "cpu" if found.group(1) == "None" else "cuda"
    return ""


def _torch_missing(python):
    """その Python に、PyTorch が入っていないと言い切れるか。部品の置き場が見つからないなど、分からないときは False。"""
    python = Path(python)
    env = python.parent.parent
    sites = [env / "Lib" / "site-packages", *env.glob("lib/python3*/site-packages"), python.parent / "Lib" / "site-packages"]
    if roaming := os.environ.get("APPDATA"):  # 管理者でない人が pip で入れた物の置き場
        sites += Path(roaming).glob("Python/Python*/site-packages")
    try:
        config = (env / "pyvenv.cfg").read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        config = ""
    if os.environ.get("PYTHONPATH") or re.search(r"include-system-site-packages\s*=\s*true", config):
        return False  # 別の場所の部品も読む
    return any(site.is_dir() for site in sites) and not any((site / "torch").is_dir() for site in sites)


def _unfinished(python):
    """「AI の準備」の途中で止まった環境の Python か。部品が途中までしか無いので、PyTorch のフォルダーがあっても動くとは言えない。"""
    from . import ai_movie, gpu_setup
    env, root = Path(os.path.abspath(python)).parent.parent, gpu_setup.data_root()
    return bool(root) and env.parent == Path(root) and env.name in ai_movie.AI_ENVS and not (env / "ready").is_file()


def gpu_hollow():
    """GPU 用の環境に、済んだ印だけが残り、中の PyTorch が無いか。"""
    from . import ai_movie, bundled_ai
    python, kind = ai_movie.managed_python()
    return kind == "gpu" and not bundled_ai.is_bundled(python) and _torch_missing(python)


def _managed():
    """準備済みの AI 用の Python と種類（ai_movie.managed_python）。中身の無い GPU 用の環境は、無い物として、CPU 用を返す。

    印だけを信じると、動かないと分かっている作成を始めて、失敗で終わる。"""
    from . import ai_movie, bundled_ai
    if not gpu_hollow():
        return ai_movie.managed_python()
    python = ai_movie._environment_python(ai_movie.AI_ENVS[1]) or bundled_ai.find()
    return (python, "cpu") if python else (None, None)


_skipped = ""  # 使えないので外した、MOVIEMAKER_AI_PYTHON の値


def skip_useless_python():
    """MOVIEMAKER_AI_PYTHON の古い指定（無くなった Python、PyTorch の無い Python、準備が途中で止まった環境）を、この起動の間だけ使わないようにする。

    指定が残っていると、同梱の部品で作れる PC でも、作成が必ず止まり、「AI の準備」をしても直らない。
    代わりに使える部品が無いときは、今までどおり、指定が原因だと伝える。外したことは、「はじめに」に出す。
    """
    global _skipped
    from . import debuglog
    configured = os.environ.get("MOVIEMAKER_AI_PYTHON")
    if not configured or shutil.which(configured) and not Path(configured).is_file():
        return
    useless = not Path(configured).is_file() or _torch_missing(configured) or _unfinished(configured)
    if not useless or not _managed()[0]:
        return
    _skipped = configured
    del os.environ["MOVIEMAKER_AI_PYTHON"]
    debuglog.write("MOVIEMAKER_AI_PYTHON の指定を使いません", configured)


def _skipped_note():
    return f"環境変数 MOVIEMAKER_AI_PYTHON に指定した Python（{_skipped}）は、無いか、AI の部品がそろっていないので、使っていません。" if _skipped else ""


def gpu_unused_cause():
    """「AI の準備」が、NVIDIA の GPU を使えずに CPU 用へ切り替えた理由（gpu_advice に渡す値）。切り替えていなければ空。"""
    from . import bundled_ai, gpu_setup
    if os.environ.get("MOVIEMAKER_AI_PYTHON"):
        return ""
    python, kind = _managed()
    if kind != "cpu":
        return ""
    # 同梱の一式の置き場は、アプリの更新で丸ごと入れ替わるので、理由は、準備のフォルダーの直下にある
    folder = gpu_setup.data_root() if bundled_ai.is_bundled(python) else Path(python).parent.parent
    return gpu_setup.gpu_unused(folder) if folder else ""


def _cpu_note():
    """CPU 用の環境で使える物と、動画モデルを使うためにすること。"""
    from .gpu_setup import fallback_text
    cause = gpu_unused_cause()
    if not cause:
        return CPU_NOTE
    text = CPU_CAN + "".join(fallback_text(cause))
    return text + GPU_CHANGED if cause == "gpu_model" else text


def ai_state():
    """AI 用の環境で何が使えるかと、画面に出す説明の文。

    "gpu"（動画モデルまで使える）・"cpu"（CPU で動く機能だけ使える）・""（まだ使えない）を返す。
    """
    from . import ai_movie, bundled_ai
    configured = os.environ.get("MOVIEMAKER_AI_PYTHON")
    if configured and not Path(configured).is_file():
        return "", ai_movie.missing_python_text(configured)
    if not configured:
        python, kind = _managed()
        if bundled_ai.is_bundled(python) and kind == "cpu":
            return kind, BUNDLED_READY + (BUNDLED_NOTE if needs_gpu_setup() else _cpu_note()) + _skipped_note()
        if python:
            note = BUNDLED_NOTE if needs_gpu_setup() else _cpu_note()
            return kind, ("準備済みです（GPU 用）。" if kind == "gpu" else "準備済みです（CPU 用）。" + note) + _skipped_note()
        if gpu_hollow():
            return "", NOT_READY
    try:
        python = ai_movie.ai_python()
    except RuntimeError:
        return "", NOT_READY
    if not Path(python).is_file():
        return "", NOT_READY
    if Path(python) == Path(sys.executable):
        # 専用環境が無く、今の Python で動かす場合。PyTorch が入っていなければ準備は済んでいない。
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            return "", "PyTorch が入っていません。" + NOT_READY
    if torch_build(python) == "cpu":
        return "cpu", "準備済みです（CPU 版の PyTorch）。" + CPU_NOTE
    return "gpu", "準備済みです。"


def _gpu_fault():
    """GPU 用の準備は済んでいるのに、いまの GPU では動かないと分かっている理由（known_blocked の値か "absent"）。無ければ空。

    見るのは「AI の準備」で入れた PyTorch だけ。自分で用意した Python は、別の版で動くことがあるので、判断しない。"""
    from . import video_preflight
    if os.environ.get("MOVIEMAKER_AI_PYTHON") or _managed()[1] != "gpu":
        return ""
    return video_preflight.known_blocked() or ("absent" if video_preflight.nvidia_absent() else "")


def gpu_ready():
    """動画モデル（Wan・LTX）まで使える準備が済んでいるか。済んでいないときは、今の状態の文を返す。"""
    kind, detail = ai_state()
    fault = kind == "gpu" and _gpu_fault()
    return kind == "gpu" and not fault, video_model_blocked() if fault else detail


def wan_first():
    """生成モデルを選んでいない人の、初めの生成モデルを、文章から作る動画モデル（text_movie）にするか。

    GPU 用の準備だけでなく、モデルの取得まで済んでいるときだけにする。選んでいない人を、数十 GB の取得から始めさせないため。"""
    from .first_setup import model_ready
    return gpu_ready()[0] and any(model_ready(engine) for engine in TEXT_MOVIES)


def text_movie():
    """文章から作る動画モデルのうち、この PC で使う物。取得済みの物があればそれ、無ければ、いちばん勧める物。"""
    from .first_setup import model_ready
    return next((engine for engine in TEXT_MOVIES if model_ready(engine)), TEXT_MOVIES[0])


def offered(engine):
    """生成モデルの一覧に出すか。もう使わない物は、環境変数で、自分で用意したモデルを指定している人にだけ出す。"""
    from .local_video import ENV_KEYS
    return engine not in RETIRED or bool(os.environ.get(ENV_KEYS[engine]))


def h3_first():
    """生成モデルを選んでいない人の、初めの生成モデルを、いちばん質の高い MiniMax H3 にするか。

    動く PC で、モデルを取得してあるか、取得して入れる空きがあるときにする。GPU 用の準備は要らない。"""
    import shutil
    from . import minimax_h3, minimax_h3_model_store as model
    from .first_setup import model_ready
    from .model_paths import hub_folder
    if minimax_h3.blocked():
        return False
    if model_ready("h3"):
        return True
    place = hub_folder().absolute()
    while not place.exists() and place != place.parent:
        place = place.parent
    try:
        return shutil.disk_usage(place).free > model.TOTAL_BYTES
    except OSError:
        return False


def mover():
    """動作まで動かして作る動画モデルのうち、この PC で勧める物。"""
    return "h3" if h3_first() else text_movie()


def recommended_model():
    """GPU のある PC に勧める動画モデルの、モデル一覧での名前。"""
    from . import minimax_h3
    return "wan22-a14b" if minimax_h3.unusable_here() else "minimax-h3"


def first_engine():
    """生成モデルを選んでいない人の、初めの生成モデル。この PC で作れる物のうち、いちばん質の高い物。"""
    return "h3" if h3_first() else text_movie() if wan_first() else "turbo"


def can_draw():
    """AI 作画を、「AI の準備」をせずに、いま作れるか（モデルの取得は、別に要ることがある）。メモリーの足りない PC は、手持ちの画像モデルを選んであるときだけ。"""
    from . import fine_choice, own_picture
    return bool(ai_state()[0]) and bool(own_picture.chosen() or not fine_choice.unusable())


def drawing_instead(engine, model_path=""):
    """選んである生成モデル engine は、GPU 用の準備かモデルの取得が済むまで使えないが、AI 作画なら準備なしで作れる所か。

    model_path は、作成に使う、もうあるモデルの場所。"""
    from .first_setup import model_ready
    return engine in GPU_ENGINES and can_draw() and not (gpu_ready()[0] and (model_path or model_ready(engine)))


def needs_setup():
    """AI 用の環境がまだ無く、アプリの中で準備を始めれば使えるようになる所か。"""
    from . import gpu_setup
    if os.environ.get("MOVIEMAKER_AI_PYTHON"):
        # 自分で指定した Python が先に使われる。準備で作る環境は使われないので、準備を勧めても直らない
        return False
    return not ai_state()[0] and gpu_setup.available()


def bundle_in_use():
    """いま、アプリに同梱した AI 用の一式だけ（CPU 用）で動いているか（自分で指定した Python も、準備済みの物も無い）。"""
    from . import bundled_ai
    if os.environ.get("MOVIEMAKER_AI_PYTHON"):
        return False
    python, kind = _managed()
    return kind == "cpu" and bundled_ai.is_bundled(python)


def _gpu_untried():
    """アプリの準備で作った CPU 用の環境で動いていて、その準備が、GPU があるかを見ていないか。中身の無い GPU 用の環境が残っているときも含む。"""
    from . import gpu_setup
    if os.environ.get("MOVIEMAKER_AI_PYTHON"):
        return False
    python, kind = _managed()
    return kind == "cpu" and (gpu_hollow() or (Path(python).parent.parent / gpu_setup.GPU_UNTRIED).is_file())


def needs_gpu_setup():
    """いまは CPU 用（同梱の一式か、GPU を見ずに準備した環境）で動いていて、GPU 用の準備をすれば、動画モデルも使える見込みがあるか。

    GPU が無いか使えないと分かっている PC と、前の準備で使えなかった PC では、同じ取得を繰り返させない。
    """
    from . import gpu_setup, video_preflight
    return ((bundle_in_use() or _gpu_untried()) and gpu_setup.available() and not gpu_unused_cause() and not video_preflight.known_blocked()
            and not video_preflight.nvidia_absent())


# 「AI の準備」で入れる GPU 用の部品で動く生成モデル（MiniMax H3 は、別の道具で動くので入れない）
GPU_ENGINES = ("wan14", "wan14i", "wan", "wan22", "vace", "ltx")


def engine_blocked(engine):
    """生成モデル engine を、この PC では使えないと分かっているときの理由。使えるか、分からないときは空。"""
    from . import minimax_h3
    return minimax_h3.blocked() if engine == "h3" else video_model_blocked() if engine in GPU_ENGINES else ""


def gpu_advice(cause):
    """GPU を使えないと分かっている理由（video_preflight.known_blocked の値）の文と、次にすることの文。"""
    from .gpu_setup import fallback_text
    reason, action = fallback_text(cause)
    if needs_setup():  # まだ 1 回も準備していない人に、「やり直す」とは言わない
        action = action.replace("「AI の準備」をやり直して", "「AI の準備」をして")
    return reason, action


def watch_gpu(widget, learned):
    """裏で聞いている GPU の答えが届いたら、learned() を 1 回呼ぶ。答えを待つ間も、画面は止めない。"""
    from . import video_preflight
    timer = QTimer(widget, interval=100)

    def look():
        if not video_preflight.asking():
            timer.stop()
            learned()
    timer.timeout.connect(look)
    timer.start()
    return timer


def video_model_blocked():
    """動画モデルがこの PC で動かないと分かっているときの理由の文。動くか、分からないときは空。

    準備やモデルの取得（数 GB）を終えてから「使えない」と伝えないように、それらを始める前に見る。
    """
    from . import video_preflight
    if needs_gpu_setup():
        return ""  # 作成の入口が、GPU 用の準備を案内する
    kind = ai_state()[0]
    if kind == "gpu" and (fault := _gpu_fault()):
        if fault == "absent":  # ドライバーの更新の途中では、GPU があっても見つからないことがある
            return NO_GPU + "GPU があるのに出たときは、PC を再起動してください。"
        reason, action = gpu_advice(fault)
        return f"{reason}そのため、選んだ動画モデルは使えません。{action}"
    cause = video_preflight.known_blocked() if kind == "cpu" or needs_setup() else ""
    kept = not cause and kind == "cpu"
    if kept:
        cause = gpu_unused_cause()
    if cause:
        reason, action = gpu_advice(cause)
        if kept and cause == "gpu_model":
            action += GPU_CHANGED.replace("「AI の準備」", "「はじめに・使い方…」から「AI の準備」")
        return f"{reason}そのため、選んだ動画モデルは使えません。{action}"
    if kind == "cpu" and bundle_in_use() and video_preflight.nvidia_absent():
        return NO_GPU
    if kind == "cpu":
        return ("この PC の AI 用の環境は CPU 用のため、選んだ動画モデルは使えません（NVIDIA の GPU が要ります）。"
                "NVIDIA の GPU がある PC なら、「はじめに・使い方…」から「AI の準備」をやり直してください。")
    if needs_setup():
        if video_preflight.nvidia_absent():
            return NO_GPU
    return ""


class WanDownload(NamedTuple):
    needed: int       # これから取得する大きさ
    free: int | None  # 保存先の空き。読めないときは None
    folder: Path


def wan_download():
    """取得済みの保存先を使わずに Wan 2.1 を作成すると、これから取得する量。取得済みなら None。

    作成のプロセスは、共有の保存先（決まっていなければ Hugging Face の標準の場所）へ取得する。
    """
    from . import wan21_model_store as wan
    from .model_paths import hub_folder
    from .model_repair import lacking
    if os.environ.get("MOVIEMAKER_WAN"):
        return None
    folder = hub_folder()
    root = folder / ("models--" + wan.REPOSITORY.replace("/", "--")) / "snapshots" / wan.REVISION

    needed = sum(item.size for item in lacking(root, wan._FILES))
    if not needed:
        return None
    free = None
    try:
        anchor = folder.absolute()
        while not anchor.exists() and anchor != anchor.parent:
            anchor = anchor.parent
        free = shutil.disk_usage(anchor).free
    except OSError:
        pass
    return WanDownload(needed, free, folder)


def draws_first(req):
    """依頼 req は、資料絵の代わりの最初の絵を、「きれいな絵」で描いてから作るか。"""
    from . import fine_choice, own_picture
    from .ai_movie import NEEDS_PICTURE
    return req.engine in NEEDS_PICTURE and not req.reference and not (own_picture.chosen() and not fine_choice.ready())


def request_plan(req, *, chosen=True):
    """依頼 req の作成を始める前に、入れる物。chosen は、生成モデルを利用者が自分で選んだか。

    選んでいない人の依頼は、この PC で最初に選ばれる生成モデルで作る（first_setup.Plan の None）。
    """
    from . import first_setup, long_movie, minimax_cloud, own_picture
    if req.engine == "h3" and minimax_cloud.quality():
        req = replace(req, model_path="", model_profile="")  # オンライン版は、この PC のモデルを使わない
    japanese = bool(re.search(r"[ぁ-ヿ一-鿿]", req.prompt))
    engine = req.engine
    video = engine == "h3"
    follower = long_movie.follower(req)  # 長い動画の続きの場面を作るモデル。頼んだ生成モデルのまま作るときだけ要る
    if not chosen and needs_setup():
        engine = None
    if req.model_path and not req.model_profile:
        # 自分で選んだフォルダーで作る人には、AI の準備のほかは勧めない
        engine = ""
    if not engine and req.engine in GPU_ENGINES and needs_gpu_setup():
        # 自分で選んだフォルダーのモデルでも、GPU 用の準備をしないと動かない
        plan = first_setup.Plan(req.engine, japanese=False, model_path=req.model_path, follower=follower)
        plan.japanese = japanese  # GPU を使えないと分かって AI 作画に替わったときは、翻訳モデルも入れる
        plan.add_lost(req.engine, req.model_path)
        return plan
    plan = first_setup.Plan(engine, japanese=japanese, model_path=req.model_path, own_picture=req.density == own_picture.OWN, video=video,
                            follower="" if engine is None else follower, picture=draws_first(req))
    if req.model_path and not req.model_profile and japanese:
        plan.add_broken_translator()
    if req.model_path:
        plan.add_lost(req.engine, req.model_path)
    return plan


def offer_setup(parent, proceed, declined, *, work="作成", gpu=False, plan=None, after="", again="", draw=None, draw_first=False,
                draw_note="", draw_plan=None):
    """要る物を 1 つの窓で見せ、同意をもらったら最後まで入れて、続きの proceed() を呼ぶ。

    plan は入れる物（省くと、AI の準備だけ）。work は、準備のあとに続ける事の名前（文に出す）。
    gpu は、続ける事に NVIDIA の GPU が要るか。after は、準備のあとに起きる事の文（省くと work から決める）。
    again は、途中で止まったときに、もう一度押すボタンの名前（省くと、名前を出さない）。
    断ったとき・途中で止まったときは、理由の文を付けて declined(文) を呼ぶ。窓は処理を止めない（open で出す）。
    draw は、GPU 用の準備と動画モデルの取得をせずに、AI 作画で作る続き。渡すと、窓に「AI 作画で作る」の出口を出す。draw_first は、それを
    いちばん勧めるボタンにするか（利用者が GPU 用の生成モデルを、いま選び直したのでないとき）。draw_note は、替えると変わる事の文。
    draw_plan は、その続きに要る物（省くと、AI 作画のモデルと翻訳モデル）。
    """
    from . import first_setup
    dialog = first_setup.FirstSetup(parent, plan or first_setup.Plan(), work=work, gpu=gpu, after=after,
                                    drawing=(draw_plan or first_setup.Plan("turbo")) if draw else None, draw_first=draw_first, draw_note=draw_note)

    def finished(_code):
        stays = dialog.plan.setup and (bundle_in_use() or _gpu_untried())
        if dialog.outcome == "ok":
            (draw if dialog.drawn else proceed)()
        elif dialog.outcome == "later" and stays:
            declined(GPU_LATER.replace("作成し", work + "し"))
        elif dialog.outcome == "later":
            declined((SETUP_LATER if dialog.plan.setup else MODELS_LATER).replace("作成", work))
        else:
            text = (SETUP_UNFINISHED if dialog.plan.setup else MODELS_UNFINISHED).replace("作成", work)
            if again:
                text = text.replace(f"もう一度{work}すると", f"もう一度{again}を押すと")
            declined(text + ("\n" + CPU_STAYS if stays else "") + f"\n止まった段: {dialog.stopped_at}")
    dialog.finished.connect(finished)
    dialog.open()
    return dialog


# 「はじめに」の動画モデルの行で取得済みかを見る、チャットで使える動画モデル（表示名, モジュール名）
VIDEO_MODELS = (
    ("MiniMax H3", "minimax_h3_model_store"),
    ("Wan 2.2 T2V A14B", "wan_a14b_model_store"),
    ("Wan 2.2 I2V A14B", "wan_i2v_model_store"),
    ("AI 作画の「きれいな絵」", "fine_model_store"),
)


def _present(module, cache):
    """モデルのファイルがそろっているか。ファイルの有無と容量だけで決める（中身は読まない）。"""
    from . import video_model_store as store
    try:
        root = module.snapshot_root(cache)
    except store.ModelStoreError:
        return False
    if fetched := getattr(module, "fetched", None):
        return fetched(root)  # この PC にある重みで足りる分は、取得していなくてよい
    return any(store.files_present(root, files) for files in (module._FILES, getattr(module, "_FULL_FILES", module._FILES)))


def video_model_status(cache=None):
    """動画モデルの行に出す文。cache を省くと共有の保存先を見る。"""
    import importlib
    from .first_setup import SHARED_MODELS, model_ready
    shared = cache is None  # 決まった保存先を見るときは、作成の処理が前に取得した物も数え、上の表と食い違わせない
    from .model_paths import shared_hub_dir
    cache = cache if cache is not None else shared_hub_dir()
    if not cache:
        return "未取得: モデルの保存先が決まっていません。ボタンから取得すると保存先も確かめられます。"
    have = [name for name, module in VIDEO_MODELS
            if _present(importlib.import_module(f"{__package__}.{module}"), cache)
            or shared and module in SHARED_MODELS and model_ready(SHARED_MODELS[module])]
    if have:
        return "取得済み: " + "、".join(have)
    return "未取得: 動画モデルはまだありません。"


def translator_status(cache=None):
    """翻訳モデルの行に出す文。cache を省くと共有の保存先を見る。"""
    from . import first_setup, translator_model_store
    from .model_paths import shared_hub_dir
    found = cache is None and first_setup.translator_ready()  # 作成の処理が前に取得した物も数える
    cache = cache if cache is not None else shared_hub_dir()
    if found or cache and _present(translator_model_store, cache):
        return "取得済み: 日本語の指示をそのまま使えます。"
    return "未取得: 日本語で指示を書くなら要ります。"


CREDIT_BUNDLED = "同梱のモデルの配布元と利用条件は、インストール先の models フォルダーの中の licenses フォルダーにあります。"


def credits():
    """モデルを入れていない版と、ソースからの起動では、同梱の物があるように書かない。"""
    return CREDIT_BUNDLED if bundled_models.licenses() else ""


def should_show(settings):
    return not settings.value(SETTING, False, type=bool)


def call_attention(widget):
    """長い処理が終わったことを、ほかの作業をしている人に、タスクバーで知らせる。このアプリを見ている人には何もしない。"""
    if QApplication.activeWindow() is None:
        while widget.parentWidget() is not None:  # タスクバーにボタンがあるのは、いちばん上の窓だけ
            widget = widget.parentWidget()
        QApplication.alert(widget)


# タイトルバーと枠の高さの見込み。窓の中身の高さを決めるときに、画面の使える高さから引く
FRAME_HEIGHT = 40

# 空白も日本語の字（かな・漢字・全角の記号）も挟まない字の並び（場所の名前など）。ラベルは語の切れ目でしか
# 折り返さないので、窓の幅より長い語が 1 つあると、中身の全体が窓より広くなり、ほかの文とボタンまで右へはみ出す
_LONG_WORD = re.compile(r"[^\s\u3000-\u9fff\uff00-\uffef]{25,}")
_BREAK = "\u200b"  # 幅の無い、折り返してよい位置の印


def wrappable(text):
    """長い語の中に、折り返してよい位置の印を入れた文を返す（見える字は変えない）。

    場所の名前は、区切り（\\ と /）の後ろで折り返せるようにする。区切りの間がまだ長い名前は、どの字の間でも
    折り返せるようにする。短い語（環境変数の名前など）は、割らない。
    """
    def mark(found):
        parts = re.split(r"(?<=[\\/])", found.group())
        return _BREAK.join(_BREAK.join(part) if len(part) >= 25 else part for part in parts if part)
    return _LONG_WORD.sub(mark, text)


class _StatusLabel(QLabel):
    """状態の文。PC ごとに変わる長い語が入っても、窓の幅で折り返す。text() は、印を入れる前の文を返す。"""

    def __init__(self, text):
        super().__init__(objectName="muted")
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setText(text)

    def setText(self, text):
        self._plain = text
        super().setText(wrappable(text))

    def text(self):
        return self._plain


class _Page(QWidget):
    """スクロールする中身。いまの幅で文が全部入る高さを、下限にする。

    スクロールの欄に任せると、スクロールバーで幅が狭まった分の行が、高さに入らないことがある（文の最後の行が切れる）。"""

    def fit(self):
        self.setMinimumHeight(self.layout().totalHeightForWidth(self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


def fit_bar(window, scroll, layout):
    """スクロールバーを出すかを、バーが無いときの幅で決める。

    Qt に任せると、バーで幅が狭まって文の行が増えるので、一度出たバーが、窓を広げても文が短くなっても残る。"""
    layout.setContentsMargins(0, 0, 0, 0)
    window.layout().activate()
    fits = layout.totalHeightForWidth(scroll.width()) <= scroll.height()
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff if fits
                                      else Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
    if not fits:
        layout.setContentsMargins(0, 0, 8, 0)  # 右端の数字とボタンが、スクロールバーに付かないようにする
    scroll.widget().fit()


def available_area(widget):
    """その窓が出る画面の、使える範囲（タスクバーなどを除く）。出る前は、親の窓がある画面で見る。"""
    shown = widget if widget.isVisible() or not widget.parentWidget() else widget.parentWidget()
    return shown.screen().availableGeometry()


def accent(button, on):
    """ボタンを、いちばん勧める物の見た目（色の付いたボタン）にするか、ふつうの見た目に戻す。"""
    name = "export" if on else ""
    if button.objectName() != name:
        button.setObjectName(name)
        button.style().unpolish(button)
        button.style().polish(button)


DRAW = "AI 作画で作る"


class DrawInstead(QFrame):
    """GPU 用の「AI の準備」や、大きな動画モデルの取得を待たずに、AI 作画で作る出口。準備の画面の、決定のボタンのすぐ上に置く。

    準備が何度も止まる PC でも、最初の動画まで進めるようにするための物。何で作るかと、取得する物の大きさを見せてから進む。
    setup は、待たずに済む物が GPU 用の準備か（偽なら、モデルの取得）。"""

    def __init__(self, press, plan=None, note="", *, setup=True):
        super().__init__()
        from . import first_setup
        self.plan = plan or first_setup.Plan("turbo")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(12)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setOpenExternalLinks(True)
        self.button = QPushButton(DRAW)
        self.button.setAutoDefault(False)
        self.button.clicked.connect(lambda: press())
        size = first_setup.size_text(self.plan.size)
        terms = "、".join(f'<a href="{item.profile.terms_url}">{item.profile.title.replace(" (Diffusers)", "")}</a>'
                         for item in self.plan.items if item.profile and item.profile.terms_url)
        self.label.setText(("GPU 用の準備をしなくても" if setup else "選んだモデルを取得しなくても") + "、「文章から動画 / AI 作画」（GPU 不要）で作れます。" + note
                           + (f"モデル（{size}）を取得して、作ります。利用条件: {terms}" if self.plan.size else "取得する物はありません。"))
        row.addWidget(self.label, 1)
        row.addWidget(self.button)

    def lead_with(self, first):
        """いちばん勧めるボタンの見た目にするか。"""
        accent(self.button, first)


class GettingStarted(QDialog):
    def __init__(self, parent=None, *, open_models=None, open_translator=None, cache=None):
        super().__init__(parent)
        self._cache = cache
        self.to_chat = False  # 閉じたあとに、チャットの入力欄へ進むか
        self.draw = False  # 「AI の準備」をやめて、AI 作画で作ることにしたか
        self.setWindowTitle("はじめに  |  MovieMaker")
        self.resize(640, 680)
        self._open_models = open_models
        self._open_translator = open_translator
        outer = QVBoxLayout(self)
        outer.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)
        # 「閉じる」より上は、スクロールできる入れ物に入れる。状態の文が長いときや、画面の低い PC で、
        # 窓に入り切らない文が切れたままにならないようにする（入り切るときは、スクロールバーは出ない）。
        # 入れ物を先に窓へ入れてから中身を作る（中身の大きさを、初めからアプリのスタイルで測らせるため）
        scroll = self._scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        # 開いたときのフォーカスを、今までどおり最初のボタンに置く（キーボードでは PageUp・PageDown でスクロールできる）
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        outer.addWidget(scroll, 1)
        steps = _Page()
        scroll.setWidget(steps)
        root = self._steps = QVBoxLayout(steps)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(QLabel("動画を作る準備", objectName="heading"))
        self.lead = QLabel()
        self.lead.setWordWrap(True)
        root.addWidget(self.lead)
        # いちばん上は、この PC に要る物を全部入れるボタン 1 つにする。1 つずつの取得は、下に小さく残す
        self._bundle = QVBoxLayout()
        self._bundle.setSpacing(10)
        root.addLayout(self._bundle)
        self.prepare_button = QPushButton(objectName="export")
        self.prepare_button.clicked.connect(self.prepare)
        self._buttons(root, self.prepare_button)
        self._line(root)
        root.addWidget(QLabel("使い方", objectName="heading"))
        usage = QLabel(USAGE)
        usage.setWordWrap(True)
        usage.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(usage)
        self._line(root)
        root.addWidget(QLabel("1 つずつ入れるとき（ふつうは要りません）", objectName="muted"))

        self.gpu_button = QPushButton("AI の準備を始める")
        self.gpu_button.clicked.connect(self.run_setup)
        from .gpu_setup import available
        self.gpu_button.setEnabled(available())
        if os.name != "nt":
            self.gpu_button.setToolTip("Windows 版だけで使えます。")
        self.gpu_status = self._single(root, "AI の準備", ai_state()[1], self.gpu_button)

        self.model_button = QPushButton("動画モデルを選んで取得…")
        self.model_button.clicked.connect(self.open_models)
        self.model_status = self._single(root, "動画モデル", self._video_status(), self.model_button)

        self.translator_button = QPushButton("翻訳モデルを取得…")
        self.translator_button.clicked.connect(self.open_translator)
        self.translator_status = self._single(root, "日本語の翻訳モデル", translator_status(cache), self.translator_button)
        self._show_bundle()
        self._line(root)
        self.credits = _StatusLabel(credits())
        self.credits.setVisible(bool(credits()))
        root.addWidget(self.credits)
        root.addStretch(1)
        close = QPushButton("閉じる")
        close.clicked.connect(self.accept)
        self._close_row = self._buttons(outer, close)
        self._fit_height()
        self._gpu_watch = watch_gpu(self, self._learned_gpu)

    def _line(self, root):
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        root.addWidget(line)

    def _single(self, root, title, status, button):
        """1 つだけ入れる人のための行。状態の文を返す。"""
        row = QHBoxLayout()
        name, label = QLabel(title), _StatusLabel(status)
        name.setFixedWidth(120)
        name.setWordWrap(True)
        button.setAutoDefault(False)  # Enter では、上の「まとめて準備する」を押せるようにする
        row.addWidget(name)
        row.addWidget(label, 1)
        row.addWidget(button)
        root.addLayout(row)
        return label

    def _show_bundle(self):
        """この PC に足りない物の表を、いまの状態で作り直す。"""
        from . import first_setup
        while self._bundle.count():
            old = self._bundle.takeAt(0).widget()
            old.hide()
            old.deleteLater()
        self.plan = first_setup.Plan(None)
        blocked = not ai_state()[0] and not self.plan.setup  # アプリの中からは準備できない（指定の誤り、Windows 以外）
        menu = "この画面は、ヘルプメニューの「はじめに・使い方…」でいつでも開き直せます。"
        if blocked:
            self.lead.setText("AI の動画を作る準備を、この画面からは始められません。理由は、下の「AI の準備」に出ています。" + menu)
        elif self.plan.items:
            self.lead.setText(("" if self.plan.setup else first_setup.FETCH_ONLY)
                              + "ボタンを 1 回押すと、この PC で動画を作るのに要る物が全部入ります。" + menu)
            for part in (first_setup.PlanTable(self.plan), first_setup.Facts(self.plan)):
                self._bundle.addWidget(part)
                part.show()  # 出たあとに足した部品も、すぐに高さの計算へ入れる
        else:
            self.lead.setText("準備は済んでいます。文を書くだけで、動画を作れます。" + menu)
        self.can_prepare = bool(self.plan.items) and not blocked
        self.prepare_button.setText(first_setup.start_words(self.plan) if self.can_prepare else "動画を作り始める")
        self.prepare_button.setDefault(True)

    _preparing = False  # 準備の窓を開いている間

    def _learned_gpu(self):
        """GPU を使えないという答えが、画面を出したあとに届いた。表を、この PC で入れる物に替える。"""
        if self._preparing:  # 準備の窓と同じ plan を使っている。途中で替えると、窓が、進めている物を見失う
            return
        if self.plan.learn():
            self._show_bundle()
            self._fit_height()

    def prepare(self):
        """足りない物を全部入れる。この画面で大きさと保存先を見ているので、もう一度は聞かずに始める。"""
        if self.can_prepare:
            from .first_setup import FirstSetup
            self._preparing = True
            try:
                dialog = FirstSetup(self, self.plan, started=True)
                dialog.exec()
            finally:
                self._preparing = False
            if dialog.outcome != "ok":
                self._learned_gpu()  # 準備の間に届いた答えを、続きを始める前に反映する
                self._refresh_all()
                return
        self.to_chat = True
        self.accept()

    def _refresh_all(self):
        self.gpu_status.setText(ai_state()[1])
        self.refresh_models()

    def _video_status(self):
        """動画モデルの行の文。CPU 用の環境では、動画モデルを取得しても使えないことを先に知らせる。"""
        text = video_model_status(self._cache)
        if ai_state()[0] != "cpu":
            return text
        if needs_gpu_setup():
            return text + "\n" + BUNDLED_MODEL_NOTE
        return text + "\n" + (GPU_UNUSED_NOTE if gpu_unused_cause() else CPU_MODEL_NOTE)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_bar()

    def _fit_bar(self):
        fit_bar(self, self._scroll, self._steps)

    def _fit_height(self):
        """文が全部入る高さまで、窓を広げる。画面の使える高さを超える分は、スクロールして読む。"""
        for widget in (self, *self.findChildren(QWidget)):
            widget.ensurePolished()  # アプリのスタイル（文字の大きさ、ボタンの余白）を当ててから測る
        self._steps.activate()  # 替えた文の高さを、行の中の入れ物まで測り直させる。測り直さないと、前の文の高さで足りるとみなし、文が切れる
        outer = self.layout()
        margins = outer.contentsMargins()
        width = self.width() - margins.left() - margins.right()
        needed = (margins.top() + self._steps.totalHeightForWidth(width) + outer.spacing()
                  + self._close_row.sizeHint().height() + margins.bottom())
        self._fit_bar()  # 状態の文が変わると、同じ幅でも要る高さが変わる
        area = available_area(self)
        limit = area.height() - FRAME_HEIGHT
        if not self.isVisible():
            self.resize(self.width(), min(max(self.height(), needed), limit))
        elif min(needed, limit) > self.height():  # 出たあとは、広げるだけにする（人が決めた大きさを縮めない）
            self.resize(self.width(), min(needed, limit))
            overflow = self.frameGeometry().bottom() - area.bottom()
            if overflow > 0:  # 下に伸びた分が画面の外に出るときは、その分だけ上へ寄せる
                self.move(self.x(), max(area.top(), self.y() - overflow))

    def refresh_models(self):
        """取得の画面から戻ったときに、取得済み／未取得の表示を今の状態に合わせる。"""
        self.model_status.setText(self._video_status())
        self.translator_status.setText(translator_status(self._cache))
        self._show_bundle()
        self._fit_height()

    def open_models(self):
        if self._open_models:
            # GPU の無い PC では、その PC で動く物を選んだ形で開く
            self._open_models("fine-picture" if self.plan.kind == "cpu" or _gpu_fault() else recommended_model())
            self.refresh_models()

    def open_translator(self):
        if self._open_translator:
            self._open_translator()
            self.refresh_models()

    def _buttons(self, root, *buttons):
        row = QHBoxLayout()
        row.addStretch(1)
        for button in buttons:
            row.addWidget(button)
        root.addLayout(row)
        return row

    def run_setup(self):
        """AI の準備をアプリの中の画面で進める（別の黒い窓は開かない）。"""
        from .gpu_setup import GpuSetupDialog
        dialog = GpuSetupDialog(self)
        dialog.exec()
        # 終わり方にかかわらず、実際に使える環境を見直して出す（GPU 用か CPU 用かも、ここで変わる）
        self.gpu_status.setText(ai_state()[1])
        self.model_status.setText(self._video_status())
        self._show_bundle()
        self._fit_height()
        if dialog.draw is True:  # 準備をやめて、AI 作画で作る。要るモデルを取得して、文を書く欄へ進む
            from . import first_setup
            self.draw = True
            self.plan = first_setup.Plan("turbo")
            self.can_prepare = bool(self.plan.items)
            self.prepare()
