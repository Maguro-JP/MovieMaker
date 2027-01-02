"""MiniMax H3 で、文章だけから、または資料絵を最初のコマにして、動画を作る。GPU の実機では、まだ 1 本も作っていない。

動かす道具（stable-diffusion.cpp の sd-cli.exe）は別のプロセスで動く。AI 用の Python と PyTorch は、日本語を英語に直す所だけで使う。
道具に渡す手順（minimax_h3.dgl）は、配布元の公式の物の写し。値だけを引数で渡す。作業用のフォルダーをカレントにして、絵と出力を
英数字の相対パスで渡すので、利用者のフォルダーの名前に日本語があっても、そこは道具の読み方に頼らない。
"""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from . import minimax_h3_model_store as model

NAME = "MiniMax H3"
UNTRIED = "この組み込みは GPU の実機で確かめていません。"
ONLINE = "ヘルプメニューの「MiniMax H3 オンライン版（有料）…」で設定すると、この PC でも MiniMax H3 で作れます。"
REGIONS = "米国、EU、英国、韓国では、モデルも、作った動画も使えません。"
SCRIPT = Path(__file__).with_name("minimax_h3.dgl")
WINDOWS = os.name == "nt"
SECONDS = 5    # 1 回で作れる長さの上限
FRAMES = 124   # 17n+5 に限られる。24 fps で 5 秒を超える、いちばん短い数。短い依頼も同じ数で作って、頼まれた長さで切る
RATE = 24
STEPS = 6      # minimax_h3.dgl の sigmas で決まっている
MIN_VRAM = 3900             # MiB。4 GB の GPU。配布元の手順にある下限
MIN_MEMORY = 14_000_000_000  # 主記憶 16 GB の PC。Windows が答える値は、画面の表示に使う分などだけ小さい
PICTURE, ENDING, OUTPUT = "first.png", "last.png", "out.avi"
SIZES = ((864, 480), (480, 864), (640, 640))  # 描く寸法。縦横とも 32 の倍数に限られる

_SAMPLING = re.compile(r"(\d+)\s*/\s*(\d+)\s*-\s*[\d.]+\s*(?:s/it|it/s)")
_READING = re.compile(r"(\d+)\s*/\s*(\d+)\s*-\s*[\d.]+\s*[KMG]i?B/s")
_NO_ROOM = re.compile(r"out of memory|failed to allocate|allocation failed|bad_alloc|not enough memory|insufficient memory", re.IGNORECASE)
_DRIVER = re.compile(r"driver version is insufficient|driver on your system is too old|no CUDA-capable device|failed to initialize CUDA", re.IGNORECASE)
_NO_PART = (0xC0000135, 0xC0000139)  # 要る DLL が無いか、版が合わないときの、Windows の終了コード
_REFUSED = "セキュリティーソフトか Windows の制限（スマート アプリ コントロール など）が、起動を止めた可能性があります。隔離や制限の一覧を確かめ、次のファイルを許可してから、もう一度お試しください。"
_LACKING = "Microsoft Visual C++ 再頒布可能パッケージ（x64）と、NVIDIA のドライバーを最新にして、PC を再起動してから、もう一度お試しください。"


# --- 使える PC か ------------------------------------------------------------------

def blocked():
    """作れないと分かっているときの理由。作れるか、分からないときは空。オンライン版を使う設定なら、どの PC でも作れる。待たないので、画面から呼べる。"""
    from . import minimax_cloud
    if minimax_cloud.quality():
        return ""
    reason = unusable_here()
    return reason and reason + ONLINE


def unusable_here():
    """この PC の中で動かせないと分かっているときの理由。動かせるか、分からないときは空。"""
    from . import video_preflight
    from .fine_model_store import total_memory
    if not WINDOWS:
        return f"{NAME} は Windows 版だけで使えます（動かす道具が Windows 用のためです）。"
    if video_preflight.nvidia_absent():
        return (f"この PC には NVIDIA の GPU が見つからないため、{NAME} は使えません。"
                "GPU があるのに出たときは、ドライバーを入れ直すか、PC を再起動してください。")
    if (cause := video_preflight.known_blocked()) == "old_driver":
        return (f"NVIDIA の GPU のドライバーが古いため、{NAME} は使えません。"
                "NVIDIA のドライバーのページ（https://www.nvidia.com/ja-jp/drivers/）から最新にして、PC を再起動してください。")
    if cause:
        return f"この PC の NVIDIA の GPU は世代が古いため、{NAME} は使えません。"
    have = total_memory()
    if have is not None and have < MIN_MEMORY:
        return f"{NAME} には、メモリーが 16 GB 以上ある PC が要ります（この PC は約 {have / 2 ** 30:.0f} GB。32 GB 以上を勧めます）。"
    return ""


def folder_of(model_path=""):
    """使うモデルの一式の場所。"""
    from .model_paths import hub_folder
    return Path(model_path or os.environ.get(model.KEY) or model.snapshot_root(hub_folder()))


def refusal(model_path=""):
    """作成を始められない理由。始められるなら空。モデルが無いときは、利用条件を読める画面へ案内する。"""
    from . import minimax_cloud
    if minimax_cloud.quality():
        return ""
    if reason := blocked():
        return reason
    from .video_model_store import ModelStoreError
    try:
        model.require_complete(folder_of(model_path))
    except (OSError, ModelStoreError):
        return (f"{NAME} のモデルは、まだそろっていません。使える地域などの利用条件があるので、ヘルプメニューの「モデル一覧…」で"
                f"「{NAME}」を選び、条件を読んでから取得してください。")
    return ""


def _require_vram():
    """GPU のメモリーを確かめる。GPU に聞いて待つので、作成の処理の中で呼ぶ。"""
    from .video_preflight import inspect_nvidia
    cards = inspect_nvidia()
    if cards and max(card.total_mib for card in cards) < MIN_VRAM:
        best = max(cards, key=lambda card: card.total_mib)
        raise ValueError(f"{NAME} には、VRAM が 4 GB 以上の GPU が要ります（{best.name} は {best.total_mib} MiB）。")


# --- 道具を動かす ------------------------------------------------------------------

def _environment():
    """道具に渡す環境変数。Visual C++ の DLL が Windows に無い PC でも動くように、AI 用の Python に付けた物も探させる。"""
    from .ai_movie import ai_python, without_bundle_paths
    env = without_bundle_paths(os.environ.copy())
    try:
        env["PATH"] = os.pathsep.join(filter(None, (env.get("PATH"), str(Path(ai_python(gpu=False)).parent))))
    except RuntimeError:
        pass  # AI の準備がまだの PC。Windows の物だけで動くことがある
    return env


def _start(command, **how):
    from .ai_movie import external_launch
    with external_launch():
        return subprocess.Popen(command, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), stdin=subprocess.DEVNULL, env=_environment(), **how)


def tool_fault(tool, timeout=120):
    """道具が、この PC で起動するか。起動しないときの理由。起動すれば空。重みを取得する前に確かめる。"""
    from . import debuglog
    try:
        with _start([str(tool), "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
            try:
                told, _ = process.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                told = b"timeout"
        code = process.returncode
    except OSError as exc:
        debuglog.write(f"{NAME} の道具を起動できませんでした", str(exc))
        return f"{NAME} を動かす道具を起動できませんでした。{_REFUSED}\n{tool}"
    if not code:
        return ""
    debuglog.write(f"{NAME} の道具を起動できませんでした", f"終了コード {code}\n{told.decode('utf-8', 'replace')[-2000:]}")
    return (f"{NAME} を動かす道具に要る部品が、この PC にありません。{_LACKING}" if code & 0xFFFFFFFF in _NO_PART else
            f"{NAME} を動かす道具が、すぐに止まりました（終了コード {code}）。{_LACKING}")


def arguments(tool, root, prompt, seed, size, picture=True, ending=False, frames=FRAMES):
    """道具に渡す引数。picture と ending は、最初のコマにする絵（PICTURE）と、最後のコマにする絵（ENDING）があるか。字の値はそのまま、並びは JSON の書き方で渡す。"""
    root = Path(root)
    values = dict(model_path=str(root / model.MAIN), text_path=str(root / model.READER), vae_path=str(root / model.SCREEN),
                  audio_vae_path=str(root / model.SOUND), lora_paths=json.dumps([str(root / model.FAST)], ensure_ascii=False),
                  first_frame_paths=json.dumps([PICTURE] if picture else []), last_frame_paths=json.dumps([ENDING] if ending else []),
                  prompt=prompt, seed=seed, width=size[0], height=size[1], frames=frames,
                  output_path=OUTPUT)
    command = [str(tool), "-M", "dgl", "--script", SCRIPT.name]
    for name, value in values.items():
        command += ["--dgl-arg", f"{name}={value}"]
    return command


def _tell(text, stage, told):
    """道具の出した文から、いちばん新しい進みを画面に出す。同じ進みは 2 度出さない。"""
    for found in _SAMPLING.finditer(text):
        at, whole = map(int, found.groups())
        if whole == STEPS:  # ほかの数は、映像に直す所の小分けの数
            told["drawing"] = True
            told["shown"] = f"{at} / {whole} ステップ" if at < whole else "描き終えました。映像に直しています。"
    if not told.get("drawing"):  # 描く間も重みを読むことがある。ステップの数を隠さない
        for found in _READING.finditer(text):
            at, whole = map(int, found.groups())
            if whole:
                told["shown"] = f"モデルを読み込んでいます（{at * 100 // whole}%）。"
    if told.get("shown") != told.get("last"):
        told["last"] = told["shown"]
        stage(NAME, told["shown"])


def draw(command, folder, check, stage):
    """道具を動かし、終わるまで待つ。check が例外を出したら（中止）、道具を止める。（終了コード, 出した文）を返す。"""
    log = folder / "h3.log"
    told = {}
    with log.open("wb") as out, log.open("rb") as lines:
        with _start(command, cwd=folder, stdout=out, stderr=subprocess.STDOUT) as process:
            try:
                kept = b""
                while True:
                    check()
                    done = process.poll() is not None
                    kept = (kept + lines.read())[-65536:]
                    _tell(kept.decode("utf-8", "replace"), stage, told)
                    kept = kept[-200:] if len(kept) > 200 else kept  # 途中で切れた行を、次に読む分とつなげる
                    if done:
                        break
                    time.sleep(.15)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    return process.returncode, log.read_text(encoding="utf-8", errors="replace")


# --- 前と後の支度 ------------------------------------------------------------------

def drawn_size(size):
    """出力の寸法 size の動画のために、モデルに描かせる寸法。描ける寸法なら、そのまま描く。"""
    width, height = size
    if not width % 32 and not height % 32 and width * height <= 864 * 480:
        return width, height
    return max(SIZES, key=lambda each: min(each[0] * height, each[1] * width) / max(each[0] * height, each[1] * width))


def joining_frames(seconds):
    """最後のコマを決めて作るときの、コマの数。描ける数（17n+5）のうち、seconds 秒にいちばん近い物。長さは、速さを少し変えて合わせる。"""
    return min(range(22, FRAMES + 1, 17), key=lambda count: abs(count - seconds * RATE))


def write_picture(source, target, size):
    """資料絵を、向きを直し、白い紙に置いて、動画の寸法で書く。縦横の比が違う分は、両側から同じだけ切る。"""
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtGui import QImage, QPainter
    from .reference_picture import load
    image = load(source)
    width, height = size
    image = image.scaled(width, height, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
    paper = QImage(width, height, QImage.Format.Format_RGB888)
    paper.fill(Qt.GlobalColor.white)
    painter = QPainter(paper)
    painter.drawImage(0, 0, image.copy(QRect((image.width() - width) // 2, (image.height() - height) // 2, width, height)))
    painter.end()
    if not paper.save(str(target), "PNG"):
        raise OSError(f"資料絵を書けません: {target}")


def in_english(prompt, folder, check, stage):
    """日本語の指示を、ほかの生成モデルと同じ翻訳で英語にする。英語の指示は、そのまま返す。"""
    from .ai_movie import run_on_cpu
    from .generate_ai import _JAPANESE, TRANSLATED
    if not _JAPANESE.search(prompt):
        return prompt
    run_on_cpu(folder, check, stage, dict(engine="translate", folder=str(folder), prompt=prompt))
    return (folder / TRANSLATED).read_text(encoding="utf-8")


def _ffmpeg(args, folder):
    from . import debuglog
    from .pipeline import ffmpeg_run
    done = ffmpeg_run(["-nostdin", "-v", "error", "-y", *args], cwd=folder, capture_output=True)
    if done.returncode:
        error = done.stderr.decode("utf-8", "replace")
        debuglog.write(f"{NAME} の映像を mp4 にできませんでした", error[-4000:])
        raise RuntimeError(error.strip()[-300:] or "ffmpeg")
    return done.stdout.decode("utf-8", "replace")


def to_mp4(folder, destination, seconds, fps, crf, size, whole=0):
    """出力の avi を、頼まれた長さの mp4 にする。whole は、終わりまで全部を使うときの、コマの数。0 なら、長さの分だけを始めから使う。
    コマが足りなければ RuntimeError。音は、ほかの作り方とそろえて付けない。"""
    from .pipeline import BT709_FILTER, BT709_TAGS
    count = seconds * fps
    if not (folder / OUTPUT).is_file():
        raise RuntimeError("映像のファイルがありません。")
    width, height = size
    pace = f"setpts=PTS*{seconds * RATE / whole:.6f},tpad=stop_mode=clone:stop_duration=1," if whole else ""
    told = _ffmpeg(["-i", OUTPUT, "-an", "-vf", f"{pace}scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,crop={width}:{height},{BT709_FILTER},fps={fps}", "-frames:v", str(count),
                    "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", *BT709_TAGS,
                    "-progress", "pipe:1", str(Path(destination).absolute())], folder)
    frames = re.findall(r"^frame=\s*(\d+)", told, re.MULTILINE)
    if not frames or int(frames[-1]) < count:
        raise RuntimeError(f"映像のコマが足りません（{frames[-1] if frames else 0} / {count}）。")


def _pictures(folder, size, seconds):
    """最初のコマと、終わりに近いコマ。黒い映像を見分けるのと、画面に見せるのに使う。"""
    from .pngcodec import read_png
    found = []
    for number, at in enumerate((0, seconds - .5)):
        name = f"{number:04d}.png"
        _ffmpeg(["-ss", str(at), "-i", OUTPUT, "-frames:v", "1", "-vf", f"scale={size[0]}:{size[1]}", "-pix_fmt", "rgb24", name], folder)
        found.append(read_png(str(folder / name)))
    return found


def _mended(root, check, stage):
    """道具が動かなかったあとに、道具の中身を確かめる。壊れていたら手元の zip から直し、画面に出す文を返す。壊れていなければ空。"""
    from . import debuglog
    from .model_repair import repair
    from .save_location import saving

    def cancelled():
        check()
        return False
    stage("AI", f"{NAME} を動かす道具が壊れていないかを確かめています。")
    if model.intact(root, cancelled):
        return ""
    stage("AI", "壊れた道具を、取得済みの zip から直しています。")
    try:
        with saving(working=str(root)):
            model.ready_tool(root, cancelled, closely=True)
    except InterruptedError:
        raise
    except model.BrokenToolZip as exc:  # 元の zip も使えない。次の作成の前に、その分だけを取得し直せる形にする
        return repair(dict(engine="h3", prompt=""), {model.KEY: str(root)}, check, tell=lambda text: stage("AI", text)) or str(exc)
    except (OSError, ValueError, RuntimeError) as exc:
        debuglog.write(f"{NAME} の道具を直せませんでした", str(exc))
        why = (f"次のフォルダーに書き込めませんでした。ほかのアプリ（ウイルス対策など）を閉じてから、もう一度お試しください。\n{root / model.UNPACKED}"
               if isinstance(exc, OSError) else exc)
        return f"{NAME} を動かす道具のファイルが壊れていましたが、直せませんでした。重みの取得し直しは要りません。\n{why}"
    return (f"{NAME} を動かす道具のファイルが壊れていたので、取得済みの zip から直しました。重みの取得し直しは要りません。"
            "もう一度同じ操作をしてください。")


def _why(code, log, root, check, stage):
    """道具が止まった理由と、次にすることの文。"""
    from . import debuglog
    from .ai_movie import _LOG_HINT, LOOKING
    debuglog.write(f"{NAME} の失敗（終了コード {code}）", log[-20000:])
    if _NO_ROOM.search(log):
        return (f"メモリーが足りず、{NAME} で作れませんでした。GPU やメモリーを使うほかのアプリを閉じてから、もう一度お試しください。"
                "GPU は VRAM 8 GB 以上、PC のメモリーは 32 GB 以上を勧めます。" + _LOG_HINT)
    if _DRIVER.search(log):
        return f"NVIDIA の GPU を使えませんでした。GPU のドライバーを最新にして PC を再起動してから、もう一度お試しください。{_LOG_HINT}"
    if said := _mended(root, check, stage):
        return said
    if code & 0xFFFFFFFF in _NO_PART:
        return f"{NAME} を動かす道具に要る部品が、この PC にありません。{_LACKING}"
    from .model_repair import repair
    stage("AI", LOOKING)
    said = repair(dict(engine="h3", prompt=""), {model.KEY: str(root)}, check, tell=lambda text: stage("AI", text))
    return said or f"{NAME} の処理が途中で止まりました（終了コード {code}）。{UNTRIED}{_LOG_HINT}"


def make(req, destination, check, stage, preview=None, ending=""):
    """依頼 req の動画を destination（mp4）に作り、最初のコマを返す。ending は、最後のコマにする絵。"""
    from . import minimax_cloud
    if minimax_cloud.quality():
        return minimax_cloud.make_movie(req, destination, check, stage, preview, ending)
    from .disposal import own_work
    from .frames import Frame
    from .generate_ai import BLACK
    from .save_location import ready_work_folder, saving
    if reason := refusal(req.model_path):
        raise ValueError(reason)
    root = folder_of(req.model_path)
    _require_vram()
    ready_work_folder(destination)

    def cancelled():
        check()
        return False
    stage(NAME, "動かす道具を確かめています。")
    with saving(working=str(root)):  # 道具は、モデルの保存先に出し直す。空きが無いときは、そこを伝える
        tool = model.ready_tool(root, cancelled)
    with saving(working=tempfile.gettempdir()), own_work(tempfile.TemporaryDirectory(
            prefix="moviemaker-ai-", ignore_cleanup_errors=True)) as tmp:
        folder = Path(tmp)
        drawn = drawn_size(req.size)
        if req.reference:
            write_picture(req.reference, folder / PICTURE, drawn)
        if ending:
            write_picture(ending, folder / ENDING, drawn)
        frames = joining_frames(req.seconds) if ending else FRAMES
        prompt = in_english(req.prompt, folder, check, stage)
        (folder / SCRIPT.name).write_bytes(SCRIPT.read_bytes())
        stage(NAME, "モデルを読み込んでいます。重みが約 45 GB あるので、数分かかることがあります。")
        try:
            code, log = draw(arguments(tool, root, prompt, req.seed, drawn, bool(req.reference), bool(ending), frames), folder, check, stage)
        except OSError as exc:
            from . import debuglog
            debuglog.write(f"{NAME} の道具を起動できませんでした", str(exc))
            raise RuntimeError(_mended(root, check, stage) or f"{NAME} を動かす道具を起動できませんでした。{_REFUSED}\n{tool}") from exc
        check()
        try:
            # 映像を書き終えたあとの後始末で落ちることがある。終了コードではなく、映像がそろっているかで決める
            if code and not (folder / OUTPUT).is_file():
                raise RuntimeError("映像のファイルがありません。")
            stage("動画化", f"{req.seconds} 秒の映像を作っています。")
            to_mp4(folder, destination, req.seconds, req.fps, req.crf, req.size, frames if ending else 0)
            pictures = _pictures(folder, req.size, min(req.seconds, frames / RATE))
        except RuntimeError as exc:
            from .pipeline import FfmpegRefused
            check()
            if isinstance(exc, FfmpegRefused):
                raise
            from .ai_movie import _full
            if _full(folder):
                from .save_location import full_folder_message
                raise RuntimeError(full_folder_message(folder)) from exc
            raise RuntimeError(_why(code, f"{exc}\n{log}", root, check, stage)) from exc
        if all(max(rgb) < 16 for _, _, rgb in pictures):
            raise RuntimeError(BLACK)
        if preview:
            preview(str(folder / "0000.png"))
        return Frame(*pictures[0])
