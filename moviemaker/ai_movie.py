"""Run local inference outside Qt, then encode the generated sequence."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from . import __version__, ai_parts, bundled_ai, bundled_models, fine_choice, gpu_failure, net_route, own_picture, pc_memory
from .model_paths import hub_folder, shared_hub_dir
from .pipeline import BT709_FILTER, BT709_TAGS, FFMPEG, ffmpeg_start
from .parallax import ALIVE, FLAT
from .camera import FREE, boxes, path as camera_path, wanted
from .frames import Frame
from .generate_ai import FETCHING, FINE_PROGRESS, LOGGED, MODEL_BROKEN, NETWORK_FAILED, fine_prompt, patiently, turbo_refined_size
from .pngcodec import read_png, write_png


# アプリの「AI の準備」が作る環境（%LOCALAPPDATA%\\MovieMaker の下）。GPU 用を先に探す。
# 名前は gpu_setup.ENV_NAME・CPU_ENV_NAME と同じ。
AI_ENVS = ("gpu-1.4", "cpu-1.4")
NO_AI_PYTHON = ("AI の準備がまだです。ヘルプメニューの「はじめに・使い方…」を開き、「まとめて準備する」を"
                "押してください（NVIDIA の GPU が無い PC でも準備できます）。")


def _base_gone(env):
    """環境の元になった Python が、消えたと言い切れるか。

    1.5.33 までの「AI の準備」は、PC に入っている Python から環境を作っていた。その Python を消すか更新すると、
    環境の python.exe は残っていても起動できない。消したあとも、自分で入れた部品などのフォルダーは残ることがあるので、
    フォルダーでなく、その中の Python を見る。読めないときや、分からないときは、消えたとは言わない。
    """
    try:
        lines = (env / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
        home = next((line.partition("=")[2].strip() for line in lines if line.partition("=")[0].strip() == "home"), "")
    except (OSError, ValueError):
        return False
    for name in ("python.exe",) if os.name == "nt" else ("python", "python3"):
        try:
            os.stat(Path(home) / name)
            return False
        except FileNotFoundError as error:
            # つながっていない共有フォルダーも、この例外になる。ファイル（2）かフォルダー（3）が無いときだけを、消えたと見る
            if getattr(error, "winerror", None) not in (None, 2, 3):
                return False
        except (OSError, ValueError):
            return False
    return bool(home)


def _follow_bundle(env):
    """アプリに同梱の Python から作った環境を、今の同梱の Python につなぎ直す。つなぎ直せたら True。

    アプリを入れる場所が変わると、前の場所の Python は消える。環境には、取得した数 GB の PyTorch が入っているので、
    作り直させない。元の Python が同梱の物で、部品を読める版が同じときだけにする。
    """
    bundled, config = bundled_ai.find(), env / "pyvenv.cfg"
    if not bundled:
        return False
    try:
        text = config.read_text(encoding="utf-8")
        said = {name.strip(): value.strip() for name, _, value in (line.partition("=") for line in text.splitlines())}
        home = Path(said["home"])
        if bundled_ai.FOLDER not in (home.name, home.parent.name) or said["version"].split(".")[:2] != ai_parts.PYTHON.split("."):
            return False
        # 途中で止まっても、前の設定が半分だけ残らないように、別の名前で書いてから差し替える
        fresh = config.with_suffix(".new")
        fresh.write_text(text.replace(said["home"], str(Path(bundled).parent)), encoding="utf-8")
        os.replace(fresh, config)
    except (OSError, ValueError, KeyError):
        return False
    return not _base_gone(env)


def _environment_python(name):
    """「AI の準備」が作った環境 name の Python。まだ無いか、使えないと分かっていれば None。"""
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        return None
    env = Path(local) / "MovieMaker" / name
    executable = env / "Scripts" / "python.exe"
    if not ((env / "ready").is_file() and executable.is_file()) or (_base_gone(env) and not _follow_bundle(env)):
        return None
    return str(executable)


def managed_python():
    """使える AI 用の Python と種類（"gpu"・"cpu"）。無ければ (None, None)。

    順番は、前の版の「AI の準備」が作った GPU 用の環境、同梱の一式に GPU 用の PyTorch を足した形、CPU 用の環境、一式だけ。
    GPU 用の PyTorch を足した形でも、返すのは同梱の Python。足した物を読ませるのは without_python_settings。
    """
    bundled = bundled_ai.find()
    for name in AI_ENVS:
        kind = name.split("-")[0]
        if executable := _environment_python(name):
            return executable, kind
        if kind == "gpu" and bundled and bundled_ai.gpu_parts():
            return bundled, kind
    return (bundled, "cpu") if bundled else (None, None)


def missing_python_text(configured):
    """MOVIEMAKER_AI_PYTHON の指定が原因だと分かり、直し方まで書いた文。"""
    return (f"MOVIEMAKER_AI_PYTHON に指定した Python が見つかりません（{configured}）。"
            "環境変数 MOVIEMAKER_AI_PYTHON を正しい場所に直すか、外してから、MovieMaker を開き直してください。")


def ai_python(gpu=True):
    """AI 用の Python。gpu が偽なら、GPU の要らない処理を動かす物を返す。

    GPU 用の環境は、ドライバーの更新などで、準備のあとに動かなくなることがある。GPU の要らない処理は、
    それに巻き込まれないように、PC の状態に左右されない同梱の一式を先に使う。
    """
    configured = os.environ.get("MOVIEMAKER_AI_PYTHON")
    if configured:
        # 場所でなく、PATH から見つかる名前（python3 など）の指定も、そのまま使える
        if not Path(configured).is_file() and not shutil.which(configured):
            raise RuntimeError(missing_python_text(configured))
        return configured
    # 準備済みの印がある環境は、配布版でもソースからの起動でも使う（準備が成功したのに使われない、を防ぐ）
    managed = None if gpu else bundled_ai.find() or _environment_python(AI_ENVS[1])
    managed = managed or managed_python()[0]
    if managed:
        return managed
    home = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
    python = home / ".venv-ai" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if python.is_file():
        return str(python)
    if getattr(sys, "frozen", False):
        raise RuntimeError(NO_AI_PYTHON)
    return sys.executable


def _bundle_dir():
    """配布版（PyInstaller）の展開先。開発時は None。"""
    meipass = getattr(sys, "_MEIPASS", None)
    return meipass if getattr(sys, "frozen", False) and meipass else None


def without_bundle_paths(env):
    """子プロセス用の環境から、配布版の同梱フォルダーを指す PATH を除く。"""
    bundle = _bundle_dir()
    if bundle and env.get("PATH"):
        root = os.path.normcase(os.path.abspath(bundle))
        def inside(entry):
            path = os.path.normcase(os.path.abspath(entry))
            return path == root or path.startswith(root.rstrip("\\/") + os.sep)
        env["PATH"] = os.pathsep.join(e for e in env["PATH"].split(os.pathsep) if e and not inside(e))
    return env


@contextmanager
def external_launch():
    """外部の AI 用 Python を起動する間だけ、Windows の DLL 検索先を標準に戻す。

    配布版の起動部は SetDllDirectoryW で同梱フォルダーを DLL 検索先にし、これは子プロセスに
    引き継がれる。そのままでは AI 用 Python が同梱の Qt 用ランタイム DLL を先に読み、
    PyTorch などの読み込みに失敗することがある。
    """
    bundle = _bundle_dir()
    if sys.platform != "win32" or not bundle:
        yield
        return
    import ctypes
    kernel = ctypes.windll.kernel32
    kernel.SetDllDirectoryW(None)
    try:
        yield
    finally:
        kernel.SetDllDirectoryW(bundle)


def frame_count(engine, seconds):
    if engine=="ltx":
        if not 1 <= seconds <= 10:
            raise ValueError("LTX-Video は1〜10秒で指定してください。")
        return seconds*24+1
    if engine=="wan22":
        if not 1 <= seconds <= 5:
            raise ValueError("Wan 2.2 は1〜5秒で指定してください。")
        return seconds*24+1
    if engine in ("wan", "wan14", "wan14i", "vace", "vace_cpu"):
        return min(81, seconds * 16 + 1)
    if engine == "h3":
        from .minimax_h3 import FRAMES, SECONDS
        if not 1 <= seconds <= SECONDS:
            raise ValueError(f"MiniMax H3 は1〜{SECONDS}秒で指定してください。")
        return FRAMES
    if engine == "turbo":
        return 1  # 1 枚を描き、カメラの動きで動画にする
    raise ValueError("生成方式を選んでください。")


def turbo_size_text(size, draft):
    """SD-Turbo の作画の寸法と、出力の寸法への引き伸ばしを画面に示す文。"""
    drawn, output = turbo_refined_size(size, draft), tuple(size)
    area, target = drawn[0] * drawn[1], output[0] * output[1]
    change = " に拡大" if area < target else " に縮小" if area > target else ""
    return f"作画 {drawn[0]}×{drawn[1]} → 出力 {output[0]}×{output[1]}{change}"


RIFE_FALLBACK = ("補間モデル（RIFE 4.22 Lite、約 19 MB）を取得できないため、今回はコマの間を前後の絵の重ね合わせでつなぎます。"
                 "インターネットにつながる所で作ると、補間でつなぎます。")
# 補間モデルを取得できなかったことを覚えておく時間（秒）。この間の SD-Turbo の生成は、確認をせずに重ね合わせへ進む
# （短編で、場面ごとに確認を待たせない）。時間を区切るのは、インターネットにつながったあと、
# アプリを開いたままでも補間に戻れるようにするため。
RIFE_RETRY_SECONDS = 600
RIFE_CHECKING = ("補間モデル（RIFE 4.22 Lite、約 19 MB）を確認しています（手元に無ければ取得します）。"
                 "取得できないときは、補間を使わずに続けます。")
# 作成中の文は 1 行で出る。幅 1280 px の窓で、補間に戻す手順（文の終わり）まで読める長さにする。
RIFE_FALLBACK_AGAIN = ("補間モデル（約 19 MB）を少し前に取得できなかったため、絵の重ね合わせでつなぎます。"
                       f"インターネットにつないで {RIFE_RETRY_SECONDS // 60} 分待つか、アプリを開き直すと、補間でつなぎます。")
RIFE_STOPPED = ("補間の処理が途中で止まったため、今回はコマの間を前後の絵の重ね合わせでつなぎます。"
                "原因は「ヘルプ」→「ログのディレクトリを開く」の moviemaker.log にあります。")
RIFE_STOPPED_AGAIN = ("補間の処理が少し前に止まったため、絵の重ね合わせでつなぎます。"
                      f"{RIFE_RETRY_SECONDS // 60} 分待つか、アプリを開き直すと、もう一度補間を試します。")
# 重ね合わせで作ったことの知らせ。短編は、これを受けた場面を、補間で作った場面と分けて保存し、あとで作り直す。
BLEND_NOTICES = (RIFE_FALLBACK, RIFE_FALLBACK_AGAIN, RIFE_STOPPED, RIFE_STOPPED_AGAIN)
# 動画モデルの物は、作り直すと何時間もかかるので、作り直しの対象（BLEND_NOTICES）に入れない。
RIFE_STOPPED_KEPT = "補間の処理が途中で止まったため、できているコマの間を、前後の絵の重ね合わせでつないで仕上げます。"
LIGHTING_SKIPPED = "色のちらつきの補正が途中で止まったため、補正をせずに仕上げます。"
_rife_failed_at = None
_rife_stopped = False  # 取得できなかったのではなく、処理が止まったのか（_rife_failed_at の知らせの文を分ける）


def _now():
    return time.monotonic()


def rife_recently_missing():
    """少し前の確認で補間モデルを取得できず、まだ確認し直す時期でないかどうか。"""
    return _rife_failed_at is not None and _now() - _rife_failed_at < RIFE_RETRY_SECONDS


def forget_rife_failure():
    """補間を使えなかった記憶を消す（次の生成で確認し直す）。"""
    global _rife_failed_at, _rife_stopped
    _rife_failed_at, _rife_stopped = None, False
    pc_memory.forget(RIFE_RECORD)


def _rife_broke(exc):
    """補間が、取得の失敗ではない理由で止まったことを覚える。続けて作る場面で、同じ失敗を待たせない。"""
    global _rife_failed_at, _rife_stopped
    _rife_failed_at, _rife_stopped = _now(), True
    from . import debuglog
    debuglog.write("補間を使わずに仕上げます", f"{type(exc).__name__}: {exc}")


RIFE_RECORD = "rife-failed.json"


def _rife_place():
    # 同梱の一式はアプリと一緒に替わるので、アプリの版も見る
    return [*pc_memory.environment(ai_python(gpu=False)), __version__]


def rife_keeps_stopping():
    """補間モデルはあるのに、この PC では補間の処理が止まったままか。

    モデルの確認は通るので、確認だけでは「補間を使えるようになった」とは言えない。次にどれかの動画で補間ができるか、
    AI 用の環境かアプリの版が変わるまでは、できている場面を描き直さない。
    """
    found = pc_memory.read(RIFE_RECORD)
    try:
        return bool(found) and found.get("environment") == _rife_place()
    except RuntimeError:
        return False  # AI 用の Python がまだ無い。描き直しも始まらない


def rife_ready(folder, check, stage, optional):
    """補間モデルを使えるかを確かめる。使えるなら True、補間なしで続けるなら False。

    optional が偽の方式は、取得できないと例外で止まる（worker が分かる文を出す）。真の方式は、理由を問わず続ける。
    """
    global _rife_failed_at, _rife_stopped
    if optional and rife_recently_missing():
        stage("補間", RIFE_STOPPED_AGAIN if _rife_stopped else RIFE_FALLBACK_AGAIN)
        return False
    missing = False
    def notify(title, detail):
        nonlocal missing
        if title == "rife_missing":
            missing = True
        elif not (optional and title == "RIFE"):
            # 補間なしで続けられる方式では、続け方まで書いた文を出したままにする（worker の短い文で上書きしない）。
            stage(title, detail)
    if optional:
        if not bundled_models.ready(bundled_models.RIFE):
            stage("補間", RIFE_CHECKING)
    try:
        run_on_cpu(Path(folder), check, notify, dict(engine="rife_check", folder=str(folder), optional=optional))
    except (OSError, RuntimeError, ValueError) as exc:
        if not optional or _stopping(exc, check):
            raise
        _rife_broke(exc)
        stage("補間", RIFE_STOPPED)
        return False
    _rife_failed_at, _rife_stopped = _now() if missing else None, False
    if missing:
        stage("補間", RIFE_FALLBACK)
    return not missing


def needs_interpolation(req, count, context):
    """本生成のコマを RIFE で目標の fps まで補間するかどうか。"""
    return (not context and req.engine in ("wan22", "ltx", "vace", "wan", "wan14", "wan14i", "vace_cpu")
            and req.fps * req.seconds > count - 1)


def without_python_settings(python, env, gpu=True):
    """AI 用の Python（python）に渡す環境変数から、PC の Python のための設定（PYTHONHOME、PYTHONPATH など）を除く。

    「AI の準備」は、この設定を渡さずに動く。作成のときだけ渡すと、準備は通るのに、作成が起動の所で落ちる。
    自分で用意した Python（MOVIEMAKER_AI_PYTHON と、このアプリを動かしている Python）では、部品の場所を
    PYTHONPATH で足していることがあるので、ほかの場所の Python を指す PYTHONHOME だけを除く。

    同梱の Python は、「AI の準備」が作る環境（venv）と違い、利用者のフォルダーに入れた部品を先に読む。
    版の違う部品が混ざると動かないので、読ませない。GPU 用の PyTorch を入れてあるときだけ、それを先に読ませる。
    gpu が偽なら読ませない。GPU 用の PyTorch は、GPU を隠しても、ドライバーの部品を読むときに固まったり落ちたりする。
    """
    own = python in (os.environ.get("MOVIEMAKER_AI_PYTHON"), sys.executable)
    kept = {name: value for name, value in env.items()
            if name.upper() != "PYTHONHOME" and (own or not name.upper().startswith("PYTHON"))}
    if own:
        return kept
    parts = bundled_ai.gpu_parts() if gpu and bundled_ai.is_bundled(python) else None
    return {**kept, "PYTHONNOUSERSITE": "1", **({"PYTHONPATH": parts} if parts else {})}


class GpuFailed(RuntimeError):
    """GPU を使う Python での作画が失敗した。同じ依頼を CPU で動かし直せる。"""


GPU_RETRY = "GPU で作画できなかったため、CPU で作り直しています。1 枚ずつ描くので、少し時間がかかります。"
GPU_KNOWN = ("この PC の GPU では作画できなかったため、CPU で作画します。GPU を使うほかのアプリを閉じるか、"
             "GPU のドライバーを更新するか、「AI の準備」をやり直すと、もう一度 GPU で試します。")
# 秒。起動してから、これより長く何も伝わらなければ、GPU の応答が無いと見なす。GPU の部品は読み込むだけでも固まるので、
# モデルを読む前から数える。モデルを取得している間（FETCHING）は数えない
GPU_SILENCE = 300.


def _stopping(exc, check):
    """失敗 exc が、利用者の中止によるものか。中止を check が例外で伝えるときは、その例外が出る。"""
    check()
    return isinstance(exc, InterruptedError)


def _uses_gpu(python):
    """その Python が GPU 版の PyTorch を持つか。分からないときは、持つと見なす。"""
    if bundled_ai.is_bundled(python):
        return bundled_ai.gpu_parts() is not None
    from .getting_started import torch_build
    return torch_build(python) != "cpu"


def _worker():
    return str(Path(__file__).with_name("generate_ai.py"))


def run_on_cpu(folder, check, stage, config):
    """GPU の要らない処理を動かす。同梱の一式が壊れていると分かったら、「AI の準備」が作った環境で動かし直す。"""
    config = dict(config, cpu=True)
    python = ai_python(gpu=False)
    try:
        run_process([python, "-u", _worker()], folder, check, stage, config)
    except RuntimeError:
        check()
        try:
            other = ai_python(gpu=False)
        except RuntimeError:
            other = python
        if other == python:
            raise
        run_process([other, "-u", _worker()], folder, check, stage, config)


def run_drawing(folder, check, stage, config):
    """SD-Turbo の作画を動かす。GPU の側で失敗したら、理由を問わず、同じ依頼を CPU で 1 回だけ動かし直す。

    メモリー不足、黒い絵、ドライバーの異常終了、応答なし、部品の壊れのどれも、GPU を使わなければ避けられる。
    """
    folder = Path(folder)
    python = ai_python()
    if not _uses_gpu(python):
        run_on_cpu(folder, check, stage, config)
        return
    if gpu_failure.known(python):
        stage("AI", GPU_KNOWN)
        run_on_cpu(folder, check, stage, config)
        return
    try:
        run_process([python, "-u", _worker()], folder, check, stage, dict(config, trial=True))
        gpu_failure.forget()
        return
    except GpuFailed:
        check()
    seen = gpu_failure.look()
    stage("AI", GPU_RETRY)
    for left in folder.glob("*.png"):
        try:
            left.unlink()
        except OSError:
            pass  # 画面が読んでいる途中の絵。同じ名前で描き直す
    run_on_cpu(folder, check, stage, config)
    # CPU でも失敗したのなら、GPU のせいとは限らない。できたときだけ覚える
    gpu_failure.remember(python, seen)


PICTURE_KEPT = ("絵の描き直しが途中で止まったため、そこまでに描けた絵で動画を作ります。細部は少しぼやけます。"
                "ほかのアプリを閉じて作り直すと、最後まで描けることがあります。")
MOVE_FLAT = ("奥行きのある動きを付ける処理が止まったため、絵の全体を動かして動画にします。"
             "原因は「ヘルプ」→「ログのディレクトリを開く」の moviemaker.log にあります。")

# 作り方を落として仕上げたことを伝える知らせ。インストール後の検査（full_check.py）が、見つけたら不合格にする。
PLAINER_NOTICES = (PICTURE_KEPT, MOVE_FLAT, FLAT)
PICTURE_BROKEN = ("描いた絵のファイルを読めないため、動画にできませんでした。もう一度作成してください。"
                  "原因は「ヘルプ」→「ログのディレクトリを開く」の moviemaker.log にあります。")


FIRST_PICTURE = "資料絵が選ばれていないので、文章から、最初の絵を描いています。"
NEEDS_PICTURE = ("wan14i", "h3", "wan22", "ltx", "vace", "vace_cpu")  # 絵を最初のコマにして作る生成モデル


def first_picture(req, destination, check, stage):
    """req の文章から、動画の最初のコマにする絵を 1 枚描いて、destination（PNG）に置く。

    絵の要る生成モデルでも、絵を選ばずに文章だけで始められるようにする。場面ごとに文章から描き直さず、
    この 1 枚から続けるので、途中で別の絵に替わらない。"""
    from .disposal import own_work
    from .save_location import ready_work_folder
    ready_work_folder(destination)
    with own_work(tempfile.TemporaryDirectory(prefix="moviemaker-ai-", ignore_cleanup_errors=True)) as tmp:
        config = dict(folder=tmp, prompt=wanted(req.prompt)[1], size=req.size, engine="turbo", count=1,
                      motion=req.motion, seed=req.seed, draft=False)
        stage("絵", FIRST_PICTURE)
        draw_picture(tmp, check, lambda title, detail: None if title == "preview" else stage(title, detail), config)
        drawn = newest_picture(tmp)
        if drawn is None:
            raise RuntimeError("生成した画像が不足しています。")
        shutil.copyfile(drawn, destination)


def newest_picture(folder):
    """作画のプロセスが folder に描いた絵のうち、いちばん新しい物（generate_ai.save_picture）。無ければ None。"""
    return max(Path(folder).glob("[0-9]*.png"), default=None)


def draw_picture(folder, check, stage, config):
    """1 枚の絵を folder に描く。描き直しの途中で止まっても、それまでの絵があれば続ける。"""
    folder = Path(folder)
    try:
        run_drawing(folder, check, stage, config)
    except (OSError, RuntimeError, ValueError) as exc:
        if _stopping(exc, check):
            raise
        try:
            read_png(str(newest_picture(folder) or folder / "0000.png"))
        except (OSError, ValueError):
            raise exc from None
        if _full(folder):
            raise
        from . import debuglog
        debuglog.write("描き直しの途中までの絵で仕上げます", f"{type(exc).__name__}: {exc}")
        stage("AI作画", PICTURE_KEPT)


# 秒。「きれいな絵」の計算から、これより長く何も伝わらなければ、止まったと見なす。遅い PC でも、1 層ごとに伝わる
FINE_SILENCE = 900.
# 秒。止まったあと、この間の短編の場面は、「きれいな絵」を試さずに標準の絵で作る（同じ所で場面ごとに待たせない）
FINE_REST = 600
_fine_stopped_at, _fine_why = None, ""


def fine_resting():
    """休んでいる間は、止まった理由（画面に出す文）。休んでいなければ空。"""
    return _fine_why if _fine_stopped_at is not None and _now() - _fine_stopped_at < FINE_REST else ""


def fine_try_again():
    """休みを終える。案内のとおりにメモリーを空けるかモデルを取得し直した人の、次の書き出しで、すぐに試すため。"""
    global _fine_stopped_at
    _fine_stopped_at = None


# 「きれいな絵」の見本の数値を置く場所。1 本の動画を作っている間だけある。チャットと「短編」を同時に作っても、互いの場所は見えない
_sample_at = ContextVar("_sample_at", default=None)


@contextmanager
def one_sample(place):
    """この中で描く「きれいな絵」は、見本の計算を 1 回で済ませる。数値は place に置き（約 2 GB）、終わりに消す。None なら、置かない。"""
    token = _sample_at.set(Path(place) if place else None)
    try:
        yield
    finally:
        _sample_at.reset(token)
        if place:
            try:
                patiently(lambda: Path(place).unlink(missing_ok=True))
            except OSError:
                pass  # 作業用のフォルダーごと、あとで片付く


def draw_fine(folder, check, stage, config):
    """「きれいな絵」を folder の 0000.png に描く。描けたら True。

    使えないか途中で止まったら、理由を画面とログに出して False を返す。呼ぶ側が標準の絵で続けるので、動画は必ずできる。
    """
    global _fine_stopped_at, _fine_why
    if reason := fine_choice.missing():
        stage(fine_choice.NAME, reason)
        return False
    folder, began = Path(folder), _now()
    told = dict(engine="fine", folder=str(folder), words=fine_prompt(config["prompt"]), seed=config["seed"],
                drawn=fine_choice.drawn_size(config["size"]), patience=FINE_SILENCE)
    if config.get("look"):
        same, weight = fine_choice.beside(config["look"], config["prompt"])
        told.update(look_words=fine_prompt(config["look"]), look_seed=config["look_seed"], look_weight=weight, words=told["words"] + same)
    place = _sample_at.get()
    if place:
        told["kept"] = str(place)
    pictures = 2 if config.get("look") and not (place and place.is_file()) else 1  # 置いてある見本が無ければ、見本も計算する
    stage(fine_choice.NAME, f"絵を描く準備をしています。この PC では{fine_choice.minutes(pictures)}が目安です。")

    def tell(title, detail):
        if title != FINE_PROGRESS:
            stage(title, detail)
            return
        done, text = detail
        rest = max(1, round(fine_choice.time_left(done, _now() - began, pictures) / 60))
        stage(fine_choice.NAME, f"{text}　{done * 100:.0f}%　残り 約 {rest} 分" if done < 1 else text)
    try:
        run_on_cpu(folder, check, tell, told)  # prompt と look の名前で渡すと、使わない翻訳モデルまで用意して照合する
        read_png(str(folder / "0000.png"))
    except (OSError, RuntimeError, ValueError) as exc:
        if _stopping(exc, check):
            raise
        if _full(folder):
            raise
        from . import debuglog
        debuglog.write("「きれいな絵」を描けないため、標準の絵で作ります", f"{type(exc).__name__}: {exc}")
        for left in folder.glob("0000.*"):
            try:
                left.unlink(missing_ok=True)
            except OSError:
                pass  # Windows で読まれている途中の絵。標準の絵で上書きする
        _fine_stopped_at = _now()
        _fine_why = (fine_choice.BROKEN if not fine_choice.ready() else
                     fine_choice.MEMORY if "メモリー" in str(exc) else fine_choice.STOPPED)
        stage(fine_choice.NAME, _fine_why)
        return False
    _fine_stopped_at = None
    fine_choice.remember(_now() - began, pictures)
    stage(fine_choice.NAME, fine_choice.DONE)
    return True


OWN_ON_CPU = "GPU で描けなかったため、CPU で描き直しています。"
OWN_FAILED = "\n「チャット」タブの「絵」で、別のモデルか標準の絵を選ぶと、同じ文で作れます。"


def draw_own(folder, check, stage, config):
    """選んである手持ちのモデルで、folder に絵を描く。

    描けないときに、標準の絵には替えない。モデルを自分で選んだ人に、頼んでいない絵を見せないためと、
    標準の絵のモデル（約 3 GB）がまだ無い PC で、黙って取得を始めないため。"""
    folder, path = Path(folder), own_picture.chosen()
    label = f"手持ちのモデル「{Path(path).name}」" if path else "手持ちのモデル"
    if not path or not Path(path).is_file():
        raise RuntimeError(f"{label}が見つかりません。移動したか、入れてあるドライブが外れています。" + OWN_FAILED)
    if reason := own_picture.examine(path)[1]:
        raise RuntimeError(f"{label}を使えません。{reason}" + OWN_FAILED)
    config = dict(engine="own", folder=str(folder), checkpoint=path, prompt=config["prompt"], size=config["size"], seed=config["seed"],
                  **{name: config[name] for name in ("look", "look_seed") if name in config})
    try:
        python = ai_python()
        if _uses_gpu(python) and not gpu_failure.known(python):
            try:
                run_process([python, "-u", _worker()], folder, check, stage, dict(config, trial=True))
                return
            except GpuFailed:
                # 大きいモデルが載らなかっただけで、SD-Turbo は GPU で描けることが多いので、GPU の失敗としては覚えない
                check()
                stage(own_picture.NAME, OWN_ON_CPU)
        run_on_cpu(folder, check, stage, dict(config, patience=FINE_SILENCE))
    except (OSError, RuntimeError, ValueError) as exc:
        if _stopping(exc, check) or _full(folder):
            raise
        raise RuntimeError(f"{label}で描けませんでした。{exc}" + OWN_FAILED) from exc


_going_on = ContextVar("going_on", default=(None, None))


@contextmanager
def going_on(before, after):
    """中で作る AI 作画の場面を、before に控えた場面と同じ絵で続け、after に控えを残す。before が None なら、絵を描くところから始める。

    前の場面の動画を逆向きに再生すると、雪が昇り、川が上る。同じ絵をもう一度動かせば、カメラだけが戻って、時間は先へ進む。
    控えが残るのは、絵の中に、時間の流れで動く物があるときだけ。"""
    token = _going_on.set((before, after))
    try:
        yield
    finally:
        _going_on.reset(token)


def _scene_before():
    """続ける場面の控え。無ければ None。"""
    before = _going_on.get()[0]
    return json.loads(before.read_text(encoding="utf-8")) if before else None


def _leave_for_next(folder, picture, before, config):
    """次の場面が同じ絵で続けられるように、絵と、ここまでの動きを控える。"""
    after = _going_on.get()[1]
    if after is None or not (folder / ALIVE).is_file():
        return
    drawn = before["picture"] if before else str(after.with_suffix(".png"))
    try:
        after.parent.mkdir(parents=True, exist_ok=True)
        if not before:
            shutil.copyfile(picture, drawn)
        after.write_text(json.dumps(dict(picture=drawn, seed=config["seed"], path=config["path"], whole=config["whole"] or config["path"],
                                         until=config["since"] + len(config["path"]) / config["fps"])), encoding="utf-8")
    except OSError as exc:  # 控えが無ければ、次の場面は折り返しで作れる。できたコマは捨てない
        from . import debuglog
        debuglog.write("次の場面への控えを書けません", f"{type(exc).__name__}: {exc}")
        after.unlink(missing_ok=True)


def move_picture(folder, check, stage, config, camera, count, fps):
    """folder に描いた絵を、カメラの動きで count 枚のコマにする。奥行きの処理が動かなくても、同じ絵の寄り引きで必ず仕上げる。"""
    folder = Path(folder)
    picture = folder / "picture" / "0000.png"
    drawn = newest_picture(folder)
    if drawn is None:
        raise RuntimeError("生成した画像が不足しています。")
    picture.parent.mkdir()
    try:
        patiently(lambda: drawn.replace(picture))
    except PermissionError:
        shutil.copyfile(drawn, picture)  # 読まれ続けている絵は、動かせなくても写せる
    for left in folder.glob("*.png"):
        try:
            left.unlink()
        except OSError:
            pass  # 読まれている途中の絵。動画のコマで上書きする
    from . import debuglog
    amount = min(2., config["motion"] / .55)  # 画面の「標準」が 1
    before = _scene_before()
    places = before["path"][::-1][:count] if before else camera_path(camera, count, fps, amount, 1 if config["seed"] % 2 else -1)
    moving = dict(engine="parallax", folder=str(folder), picture=str(picture), size=config["size"], prompt=config.get("prompt", ""),
                  seed=before["seed"] if before else config["seed"], fps=fps, path=[[round(value, 6) for value in place] for place in places],
                  since=before["until"] if before else 0, whole=before["whole"] if before else [])
    try:
        run_on_cpu(folder, check, stage, moving)
        if not all((folder / f"{i:04d}.png").is_file() for i in range(count)):
            raise RuntimeError("動きを付けたコマが不足しています。")
        _leave_for_next(folder, picture, before, moving)
        return
    except (OSError, RuntimeError, ValueError) as exc:
        if _stopping(exc, check):
            raise
        if _full(folder) or before:  # 続きの場面は、前の場面の動画を折り返して作れる
            raise
        debuglog.write("奥行きの処理を使わずに動かします", f"{type(exc).__name__}: {exc}")
    try:
        # FFmpeg は、壊れた絵を繰り返し読もうとして、いつまでも終わらない。読めた画素だけを書き直して渡す
        write_png(str(picture), *read_png(str(picture)))
    except (OSError, ValueError) as exc:
        debuglog.write("描いた絵を読めません", f"{type(exc).__name__}: {exc}")
        raise RuntimeError(PICTURE_BROKEN) from exc
    stage("動き", MOVE_FLAT)
    for left in folder.glob("*.png"):
        patiently(left.unlink)
    width, height = config["size"]
    first, last = (box for index, box in enumerate(boxes("in" if camera == FREE else camera, (width, height), count)) if index in (0, count - 1))
    done = f"on/{max(1, count - 1)}"
    left, top, right, bottom = (f"({a}+({b - a})*{done})" for a, b in zip(first, last))
    corners = f"x0={left}:y0={top}:x1={right}:y1={top}:x2={left}:y2={bottom}:x3={right}:y3={bottom}"
    run_process([FFMPEG, "-nostdin", "-v", "error", "-y", "-loop", "1", "-i", str(picture), "-vf",
                 f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},format=gbrp,"
                 f"perspective={corners}:sense=source:interpolation=cubic:eval=frame", "-frames:v", str(count), "-pix_fmt", "rgb24",
                 "-start_number", "0", str(folder / "%04d.png")], folder, check, stage)


def run_process(args, folder, check, stage, config=None):
    """子のプロセスを動かし、進み具合を stage に渡す。config があるのは、AI 用の Python に渡すとき。

    ffmpeg を動かすときは、args の先頭を FFMPEG にする。場所は、起動のときに決める。"""
    env = without_python_settings(args[0], without_bundle_paths(os.environ.copy()), gpu=not (config and config.get("cpu")))
    # Windows の子 Python は既定で cp932 で書くため、親が UTF-8 で読むと
    # エラー文とログの日本語が化ける。子の入出力を UTF-8 にそろえる。
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if config and config.get("cpu"):
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    if config:
        env.update(HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_XET="1",
                   TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1")
        env.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
        from .local_video import ENV_KEYS, ModelDamaged, configure, use_fetched
        try:
            configure(config,env)
        except ModelDamaged as exc:
            stage("AI", LOOKING)
            from .model_repair import repair
            text = repair(config, {ENV_KEYS[config["engine"]]: config["model_path"]}, check, tell=lambda text: stage("AI", text))
            raise ValueError(text or str(exc)) from exc
        use_fetched(config, env, hub_folder())
        bundled_models.configure_worker(config, env)
        from .translator_model_store import configure_worker
        configure_worker(config, env, check=check, tell=lambda text: stage("AI", text))
        from . import turbo_model_store
        turbo_model_store.configure_worker(config, env, hub_folder())
        from . import fine_model_store, fine_picture
        if config.get("engine") == "fine":
            fine_model_store.configure_worker(env, hub_folder())
            for name, value in fine_picture.WORKER_ENV.items():
                env.setdefault(name, value)
        else:
            env.pop(fine_model_store.KEY, None)  # 使わない作成で止まったときに、約 7.6 GB を照合しない
        if config.get("task") == "scenario":
            from . import writer_model_store
            if folder_of_writer := writer_model_store.worker_folder():
                env["MOVIEMAKER_WRITER"] = folder_of_writer
        if shared_hub_dir():
            env["HF_HUB_CACHE"] = shared_hub_dir()
    if not config:
        _run_once(args, folder, env, check, stage)
        return
    ways = net_route.Ways()
    while _run_once(args, folder, ways.environment(env), check, stage, config, ways):
        stage("AI", "つなぎ方を替えて、もう一度モデルを取得しています。")


def _run_once(args, folder, env, check, stage, config=None, ways=None):
    """子を 1 回動かす。モデルの取得でつながらず、つなぎ方を替えたときは True を返す（動かし直す）。

    子は、つながらなかったことを、代わりの作り方に進む前に知らせる（NETWORK_FAILED）。届いたらすぐに替え方を調べ、
    替えられれば子を止める。進めてから動かし直すと、作った絵を捨てることになる。
    """
    log = folder / "progress.txt"
    error = folder / "error.txt"
    patience = config.get("patience") if config else None
    trial = bool(config and config.get("trial"))  # GPU での作画。失敗したら、原因を調べる前に CPU で動かし直す
    fetching, silent, looked = False, 0., time.monotonic()
    message, broken, unreachable = "", False, set()  # unreachable は、つなぎ方を替えても届かなかった配布元。作成に要るモデルの物は空の名前
    with log.open("wb") as out, error.open("wb") as err, log.open("rb") as lines:
        try:
            with external_launch():
                how = dict(stdin=subprocess.PIPE, stdout=out, stderr=err, env=env)
                proc = (ffmpeg_start(args[1:], **how) if args[0] == FFMPEG else
                        subprocess.Popen(args, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), **how))
        except OSError as exc:
            if not config:
                raise
            from . import debuglog
            debuglog.write("AI 用の Python を起動できませんでした", f"{args[0]}: {exc}")
            if trial:
                raise GpuFailed(NO_START) from exc
            if bundled_ai.is_bundled(args[0]):
                bundled_ai.examine(args[0], None, 1, check)
            raise RuntimeError((bundled_ai.BROKEN if bundled_ai.is_bundled(args[0]) and not bundled_ai.find() else NO_START)
                               + _LOG_HINT) from exc
        with proc:
            try:
                if config:
                    proc.stdin.write(json.dumps(config).encode() + b"\n")
                proc.stdin.close()
                while True:
                    check()
                    done = proc.poll() is not None
                    now = time.monotonic()
                    silent += min(1., now - looked)  # PC が眠っていた間は数えない
                    looked = now
                    for line in lines:
                        silent = 0.
                        try:
                            title, detail = json.loads(line)
                        except (ValueError, TypeError):
                            continue
                        if title == NETWORK_FAILED:
                            cause, _, source = str(detail).partition(" ")
                            if ways and source not in unreachable and ways.other(cause, check, source):
                                return True
                            unreachable.add(source)
                        elif title == MODEL_BROKEN:
                            broken = True
                        elif title == FETCHING:
                            fetching = bool(detail)
                        elif title == LOGGED:
                            from . import debuglog
                            debuglog.write("代わりの作り方で続けます", str(detail))
                        elif title == "エラー":
                            message = detail
                        else:
                            stage(title, detail)
                    if done:
                        break
                    if trial and not fetching and silent > GPU_SILENCE:
                        from . import debuglog
                        debuglog.write("GPU での作画から応答がありません", f"{silent:.0f} 秒")
                        raise GpuFailed("GPU での作画から応答がありません。")
                    if patience and silent > patience:
                        raise RuntimeError(f"AI の処理から、{silent:.0f} 秒のあいだ応答がありません。")
                    time.sleep(.15)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
    if proc.returncode:
        full = error.read_text(encoding="utf8", errors="replace")
        # 知らせる前に例外で落ちた子は、例外の中身から原因を読む
        cause = net_route.cause_in(full, proc.returncode) if ways and not message and "" not in unreachable else None
        if cause:
            if ways.other(cause, check):
                return True
        elif ways and "" not in unreachable:
            ways.keep()  # つながったあとの、別の失敗
        if ways:
            full, message = ways.hide(full), ways.hide(message)
        from . import debuglog
        debuglog.write(f"AI 処理の失敗（終了コード {proc.returncode}）",
                       "コマンド: " + " ".join(map(str, args)) + "\n" + (message and "案内: " + message + "\n") + full[-20000:])
        if trial and "" not in unreachable and not cause and NO_SPACE not in full and not _full(folder):
            raise GpuFailed(message or crash_message(proc.returncode, full))
        if config and bundled_ai.examine(args[0], full, proc.returncode, check):
            raise RuntimeError(bundled_ai.BROKEN + _LOG_HINT)
        if config and (broken or not message and proc.returncode & 0xFFFFFFFF in _CRASHED):
            stage("AI", LOOKING)
            from .model_repair import own_note, repair
            said = repair(config, env, check, tell=lambda text: stage("AI", text))
            # モデルに壊れが無ければ、部品の側を疑う。部品の中のデータの壊れは、使う所で、部品ごとに違う失敗になる
            if not said and bundled_ai.examine(args[0], None, proc.returncode, check):
                raise RuntimeError(bundled_ai.BROKEN + _LOG_HINT)
            message = said or message and message + own_note(config, env)
        if not message and _full(folder):
            from .save_location import full_folder_message
            message = full_folder_message(folder)
        gpu = bool(config) and not config.get("cpu") and _uses_gpu(args[0])
        raise RuntimeError(message or crash_message(proc.returncode, full, gpu))
    if ways and "" not in unreachable:
        ways.keep()
    return False


_LOG_HINT = "原因の全文は「ヘルプ」→「ログのディレクトリを開く」の moviemaker.log にあります。"


# 理由を書く間もなく落ちたときの終了コード（Windows のアクセス違反など、Linux のシグナル）。壊れたファイルを読んで落ちることもある
_CRASHED = {0xC0000005, 0xC0000006, 0xC0000409, *(-signal & 0xFFFFFFFF for signal in (6, 7, 11))}
LOOKING = "AI の処理が途中で止まりました。取得済みのモデルのファイルが壊れていないかを確かめています。"
NO_START = ("AI 用の Python を起動できませんでした。ヘルプメニューの「はじめに・使い方…」から"
            "AI の準備をもう一度行ってください。")
# 環境の python.exe はあっても、元の Python が消えたか欠けたときに出る文
NO_BASE = ("No Python at", "did not find executable", "uv trampoline", "init_fs_encoding", "init_import_site")


NO_SPACE = "No space left on device"  # 空きが足りないときに ffmpeg が書く文


def _full(folder):
    """作業用のフォルダーの空きが、もう無いか。空きが無いと、子は止まった理由も書き残せない。"""
    try:
        return shutil.disk_usage(folder).free < 1_000_000
    except OSError:
        return False


def crash_message(returncode, stderr, gpu=True):
    """子が案内を出さずに落ちたとき、英語のトレースバックの代わりに日本語で状況と次の一手を返す。

    gpu は、その子が GPU を使ったかもしれないか。使っていない人に、GPU のドライバーの更新を勧めない。
    """
    code = returncode & 0xFFFFFFFF if isinstance(returncode, int) else returncode
    if (code in (0xC0000005, 0xC0000409) or returncode in (-11, -6)) and not gpu:
        return ("処理が異常終了しました。PC を再起動してから、もう一度試してください。" + _LOG_HINT)
    if code in (0xC0000005, 0xC0000409) or returncode in (-11, -6):
        return ("AI の処理が異常終了しました。GPU のドライバーを最新にしてから、もう一度試してください。" + _LOG_HINT)
    if code in (0xC0000017, 0xC000012D) or returncode == -9 or "MemoryError" in stderr or "out of memory" in stderr.lower():
        return ("メモリーが足りず、AI の処理が止まりました。秒数や画面サイズを小さくするか、"
                "ほかのアプリを閉じてから試してください。" + _LOG_HINT)
    if NO_SPACE in stderr:
        return "ディスクの空きが足りず、作成が止まりました。不要なファイルを消して空きを作ってから、もう一度試してください。" + _LOG_HINT
    if code in (0xC0000135, 0xC000007B, 0xC0000139) or any(mark in stderr for mark in NO_BASE):
        return NO_START + _LOG_HINT
    if "ModuleNotFoundError" in stderr or "ImportError" in stderr or "DLL load failed" in stderr:
        return ("AI 環境の部品が足りないか壊れています。ヘルプメニューの「はじめに・使い方…」から"
                "AI の準備をもう一度行ってください。" + _LOG_HINT)
    # 子が日本語で理由を書いていれば、その最後の行を見せる（例: ValueError の日本語の説明）。
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    if any(ord(ch) > 0x2E7F for ch in last):
        return last[-300:] + "\n" + _LOG_HINT
    return "AI の処理が途中で止まりました。" + _LOG_HINT


def _bring_back(paths, folder, size, check, stage):
    """補間に渡した絵を、出力の寸法にして folder に戻す。作りかけの補間の絵は、空きを作るためにも先に消す。"""
    for left in folder.glob("*.png"):
        left.unlink()
    width, height, _ = read_png(paths[0])
    if (width, height) == tuple(size):
        for path in map(Path, paths):
            path.rename(folder / path.name)
        return
    w, h = size
    run_process([FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(Path(paths[0]).with_name("%04d.png")),
                 "-vf", f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}", "-pix_fmt", "rgb24",
                 "-start_number", "0", str(folder / "%04d.png")], folder, check, stage)


def generate(req, destination, check, stage, preview=None, *, context=None, drawings=None, loop=False, portrait=None, acting=None, idle=None):
    if req.source:
        raise ValueError("AI 動画は元絵なしで生成します。")
    if not context and req.engine in NEEDS_PICTURE:
        if not req.reference:
            from .disposal import own_work
            from .save_location import ready_work_folder
            ready_work_folder(destination)
            with own_work(tempfile.TemporaryDirectory(prefix="moviemaker-ai-", ignore_cleanup_errors=True)) as place:
                picture = Path(place) / "first.png"
                first_picture(req, picture, check, stage)
                check()
                return generate(replace(req, reference=str(picture)), destination, check, stage, preview, context=context,
                                drawings=drawings, loop=loop, portrait=portrait, acting=acting, idle=idle)
        if not Path(req.reference).is_file():
            raise ValueError("キャラクターの資料絵を選び直してください。")
    if drawings and (req.engine != "rife" or context):
        raise ValueError("中割りの設定を確認してください。")
    count = req.seconds*req.fps if drawings or portrait else frame_count(req.engine, req.seconds)
    if req.engine == "h3":  # PyTorch を使わず、別の道具で動く
        from .minimax_h3 import make
        return make(req, destination, check, stage, preview)
    if context:
        count = req.seconds * 16
    from .disposal import own_work
    from .save_location import ready_work_folder, saving
    ready_work_folder(destination)
    # 空きが無いと、作業用のフォルダーを作る所でも止まる。英語の文のままでは、何をすればよいかが分からない
    with saving(working=tempfile.gettempdir()), own_work(tempfile.TemporaryDirectory(
            prefix="moviemaker-ai-", ignore_cleanup_errors=True)) as tmp:
        folder = Path(tmp)
        config = dict(folder=tmp, prompt=req.prompt, size=req.size, engine=req.engine,
                      count=count, motion=req.motion, seed=req.seed, draft=req.density == 1)
        camera = None
        if req.engine == "turbo":
            # カメラの言葉は絵の指示から外し、描いた絵の中でカメラを動かして表す。
            camera, config["prompt"] = wanted(req.prompt)
            look, number = (wanted(req.sample[0])[1], req.sample[1]) if req.sample else ("", 0)
            if look and (look, number) != (config["prompt"], req.seed):  # 見本と同じ絵（最初の場面）は、今までどおりに描く
                config.update(look=look, look_seed=number)
        if getattr(req,"model_path",""):
            config["model_path"] = req.model_path
        if getattr(req,"model_profile",""):
            config["model_profile"] = req.model_profile
        if portrait:
            config.update(reference=str(Path(req.reference).resolve()), portrait=portrait, acting=acting or {})
        elif drawings:
            config.update(drawings=[str(Path(f).resolve()) for f in drawings],loop=loop,idle=idle)
        elif context:
            config["context"] = context
        elif req.engine in ("wan14i", "wan22", "ltx", "vace", "vace_cpu"):
            config["anchor"] = getattr(req,"anchor",False)
            config["reference"] = str(Path(req.reference).resolve())
        stage("AI", "生成環境を起動しています。" + ("" if req.density == own_picture.OWN or req.density == fine_choice.FINE and fine_choice.ready() or bundled_models.ready(bundled_models.TURBO) and req.engine == "turbo" else "初回はモデルを取得します。"))
        blend = moving = False
        def notify(title, detail):
            if title == "preview":
                if preview:
                    preview(str(folder / f"{detail:04d}.png"))
            else:
                stage(title, detail)
        interpolate = needs_interpolation(req, count, context)
        if interpolate:
            # 補間モデルが取れないと、長い本生成のあとで失敗して生成済みのコマを失う。先に確かめる。
            check()
            rife_ready(folder, check, stage, optional=False)
        elif drawings:
            # 原画の間は補間モデルだけで作る。取得できないときは、足りない物（補間モデル、約 19 MB）が分かる文で止める。
            check()
            rife_ready(folder, check, stage, optional=False)
        if req.engine == "vace_cpu":
            for phase in ("encode", "render"):
                check()
                run_on_cpu(folder, check, notify, dict(config, phase=phase))
        elif req.engine == "turbo":
            if before := _scene_before():
                shutil.copyfile(before["picture"], folder / "0000.png")
            elif req.density == own_picture.OWN:
                draw_own(folder, check, notify, config)
            elif req.density != fine_choice.FINE or not draw_fine(folder, check, notify, config):
                draw_picture(folder, check, notify, config)
            count, moving = req.seconds * req.fps, True
        elif portrait or drawings:
            run_on_cpu(folder, check, notify, config)
            if drawings:
                pc_memory.forget(RIFE_RECORD)
        else:
            run_process([ai_python(), "-u", _worker()], folder, check, notify, config)
        check()
        if moving:
            move_picture(folder, check, notify, config, camera, count, req.fps)
        if not all((folder / f"{i:04d}.png").is_file() for i in range(count)):
            raise RuntimeError("生成した画像が不足しています。")
        input_rate = f"{count if context or drawings or portrait or moving else count-1}/{req.seconds}"
        if interpolate:
            target = req.fps * req.seconds
            source = folder/"native"
            source.mkdir()
            paths = []
            for i in range(count):
                check()
                frame = folder / f"{i:04d}.png"
                paths.append(str(frame.rename(source/frame.name)))
            stage("RIFE", f"モデル生成 {count-1} 枚＋終点 → {req.fps} fps・{target} 枚")
            try:
                run_on_cpu(folder, check, notify,
                           dict(engine="rife",folder=tmp,drawings=paths,count=target,video=True,size=req.size))
                if not all((folder/f"{i:04d}.png").is_file() for i in range(target)):
                    raise RuntimeError("補間した動画のフレームが不足しています。")
                count, input_rate = target, str(req.fps)
                pc_memory.forget(RIFE_RECORD)
            except (OSError, RuntimeError, ValueError) as exc:
                if _stopping(exc, check):
                    raise
                # 描き終えた絵を捨てない。重ね合わせなら、絵があれば必ず仕上げられる
                _rife_broke(exc)
                if not _full(folder):  # 空きが足りないだけなら、空きを作れば補間できる
                    try:
                        pc_memory.write(RIFE_RECORD, {"environment": _rife_place()})
                    except RuntimeError:
                        pass  # 同梱の一式の壊れが分かり、使える Python が無くなった。覚える環境は無いが、絵は仕上げられる
                stage("補間", RIFE_STOPPED_KEPT)
                _bring_back(paths, folder, req.size, check, stage)
                blend = True
        if getattr(req,"stabilize",False):
            try:
                run_on_cpu(folder, check, notify, dict(engine="lighting",folder=tmp,count=count))
            except (OSError, RuntimeError, ValueError) as exc:
                if _stopping(exc, check):
                    raise
                from . import debuglog
                debuglog.write("色のちらつきを補正せずに仕上げます", f"{type(exc).__name__}: {exc}")
                stage("色のちらつき補正", LIGHTING_SKIPPED)
        w, h, rgb = read_png(str(folder / "0000.png"))
        if (w, h) != req.size:
            raise RuntimeError("AI の出力サイズが一致しません。")
        stage("動画化", f"{count} 枚から {req.seconds} 秒の映像を作っています。")
        frames = req.fps * req.seconds
        # FFmpeg の framerate フィルターは前後の絵を重ね合わせて二重像を作るため、fps で枚数だけを合わせる。
        vf = f"fps={req.fps},tpad=stop_mode=clone:stop_duration=1"
        if blend:
            # 補間モデルが無いときだけ、コマの間を重ね合わせで埋める。
            vf = f"framerate=fps={req.fps}:flags=0,tpad=stop_mode=clone:stop_duration=1"
        # 無指定だと BT.601 で YUV に変換され、HD を BT.709 と見なす再生ソフトで色がずれる。先に 1 度だけ BT.709 で変換する。
        vf = BT709_FILTER + "," + vf
        # Independent, constant-quantizer frames prevent a quality jump back to frame zero.
        quality = ["-qp", "1", "-g", "1"] if portrait else ["-crf", str(req.crf)]
        run_process([FFMPEG, "-nostdin", "-v", "error", "-y",
                     "-framerate", input_rate, "-i", str(folder / "%04d.png"),
                     "-vf", vf, "-frames:v", str(frames), "-c:v", "libx264",
                     *quality, "-pix_fmt", "yuv420p", "-movflags", "+faststart", *BT709_TAGS,
                     str(destination)], folder, check, stage)
        return Frame(w, h, rgb)
