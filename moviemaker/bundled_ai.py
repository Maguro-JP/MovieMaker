"""アプリに同梱した、AI 用の Python の一式（インストール先の ai-python フォルダー）を見つける。

「AI の準備」は、利用者の PC で取得と組み立てをするので、回線・セキュリティーソフト・PC の設定のどれか 1 つで止まる。
CPU で動く作成に要る物は、組み立て終えた形でインストーラーに入れ、その段を通らなくてよいようにする。

一式は tools/build_ai_python.py が作り、作ったときの印（MANIFEST）を中に置く。ここでは、起動を遅くしないように
Python を動かさず、印と、主なファイルの有無・大きさだけを見る。中身の壊れは、作成が部品の読み込みで失敗したときに、
一式を動かし、全部のファイルの中身を、作ったときの控え（DIGESTS）と比べて確かめる（examine）。壊れていると分かった一式は使わず、「AI の準備」で環境を作る道に戻す。

GPU で動かすときは、「AI の準備」が別のフォルダー（GPU_FOLDER）に入れた GPU 用の PyTorch を、一式の物より先に読ませる。
Python と、ほかの部品は、一式の物をそのまま使う。
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from . import ai_parts

FOLDER = "ai-python"
MANIFEST = "bundle.json"
DIGESTS = "bundle-files.json"  # 全部のファイルの、中身の印（SHA-256）
INSTALLED = "installed.ini"  # インストーラーが、入れた時刻を書くファイル。入れ直したことを見分けるための物
GPU_FOLDER = "gpu-parts"  # GPU 用の PyTorch を入れる、利用者のフォルダーの中の置き場
# 置き場の中の印。入れ終わったことと、動くと確かめたこと。中には、何を入れたか（gpu_mark）を書く
GPU_INSTALLED, GPU_READY = "installed", "ready"
BROKEN_MARK = "bundled-ai-broken.txt"
RECHECK = 10  # 秒。画面は、続けて何度も状態を聞く。その間は、ファイルを見直さない
PROBE_LIMIT = 300
BROKEN = ("アプリに同梱の AI の部品が、壊れているか、セキュリティーソフトに止められています。"
          "もう一度作成すると、「AI の準備」を始められます。MovieMaker を入れ直しても直ります。")
# 部品を読み込めなかったときの出力の印。ここに当たる失敗のときだけ、一式を動かして確かめる。
# 壊れたファイルの失敗の文は、壊れ方と部品で違うので、文だけでなく、部品を読み込んでいる途中で止まったこと
# （トレースバックの <module> の行と importlib の行）でも見分ける
_SUSPICIOUS = re.compile(r"ModuleNotFoundError|ImportError|No module named|cannot import name|DLL load failed|"
                         r"Error loading \".*\.dll\"|WinError (126|127|193|225|226|577|1260|4551)\b|SyntaxError|null bytes|"
                         r"bad marshal data|init_fs_encoding|init_import_site|<frozen importlib\._bootstrap|"
                         r"[\\/][Ll]ib[\\/][^\"\n]*\", line \d+, in <module>")
# 出力を残さずに終わるときの終了コード（DLL が無い、DLL の中身が違う、イメージが壊れている、読み込みの途中の異常終了）
_CODES = {0xC0000135, 0xC0000139, 0xC000007B, 0xC0000005, 0xC0000409, 0xC000012F}
# 一式ではなく、PC のそのときの都合による失敗（gpu_setup.CAUSES のキー）
_probing = threading.Lock()  # 確認は部品を全部読み込むので、メモリーの少ない PC のために、同時には 1 つだけ動かす

_seen = {}  # フォルダーごとの、(見た時刻, 使えない理由)


def folder():
    """一式の置き場。ソースからの起動には無いので None。"""
    return Path(sys.executable).parent / FOLDER if getattr(sys, "frozen", False) else None


def python_in(place):
    """一式の中の、起動する Python。"""
    return Path(place) / ("python.exe" if os.name == "nt" else "bin/python3.12")


def requirements_mark(path):
    """requirements-ai.txt のうち、入れる部品を決める行だけの印。説明の書き直しや改行の形では変わらない。"""
    lines = (line.split("#", 1)[0].strip() for line in Path(path).read_text(encoding="utf-8").splitlines())
    return hashlib.sha256("\n".join(line for line in lines if line).encode()).hexdigest()


def _requirements():
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return base / "requirements-ai.txt"


def problem(place, requirements=None):
    """一式を使えない理由。使えれば空。

    部品の版がアプリと合わない一式は、別の版の残りなので使わない（欠けた一式と同じに、準備の道へ戻す）。
    """
    try:
        about = json.loads((Path(place) / MANIFEST).read_text(encoding="utf-8"))
        if about["requirements"] != requirements_mark(requirements or _requirements()):
            return "部品の版が、アプリと合いません"
        for name, size in about["files"].items():
            if os.stat(os.path.join(place, name)).st_size != size:
                return f"大きさが違います: {name}"
    except FileNotFoundError as error:
        return f"ありません: {Path(error.filename or MANIFEST).name}"
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return f"{type(error).__name__}: {error}"
    return "" if python_in(place).is_file() else "Python がありません"


def _mark_file():
    local = os.environ.get("LOCALAPPDATA")
    return Path(local) / "MovieMaker" / BROKEN_MARK if local else None


def _identity(place):
    """この一式の印。入れ直すと変わるので、直したあとの一式を、壊れた物として扱い続けない。"""
    found = [str(place)]
    for name in (MANIFEST, INSTALLED):
        try:
            found.append(hashlib.sha256((Path(place) / name).read_bytes()).hexdigest())
        except OSError:
            found.append("")
    return "\n".join(found)


def marked_broken(place):
    mark = _mark_file()
    try:
        return mark is not None and mark.read_text(encoding="utf-8") == _identity(place)
    except (OSError, ValueError):
        return False


def find():
    """使える一式の Python の場所。無いか、欠けているか、壊れていると分かっているときは None。"""
    place = folder()
    if place is None:
        return None
    checked = _seen.get(place)
    if checked is None or time.monotonic() - checked[0] > RECHECK:
        reason = problem(place)
        if reason and (checked is None or checked[1] != reason):
            from . import debuglog
            debuglog.write("同梱の AI の部品を使えません", reason)
        _seen[place] = checked = (time.monotonic(), reason)
    return None if checked[1] or marked_broken(place) else str(python_in(place))


def forget():
    """覚えた答えを捨て、次に聞かれたときに見直す。"""
    _seen.clear()


def is_bundled(python):
    place = folder()
    return place is not None and bool(python) and Path(python) == python_in(place)


def gpu_mark():
    """GPU 用の PyTorch の印。アプリの更新で版が変わったら、前の物を使わずに、入れ直させる。"""
    return " ".join([*ai_parts.TORCH, "python" + ai_parts.PYTHON])


def gpu_marked(place, name):
    """GPU 用の PyTorch の置き場に、今の版の印（GPU_INSTALLED か GPU_READY）があるか。"""
    try:
        return (Path(place) / name).read_text(encoding="utf-8").strip() == gpu_mark()
    except (OSError, ValueError):
        return False


def gpu_parts():
    """動くと確かめてある、GPU 用の PyTorch の置き場。無いか、入れている途中なら None。"""
    local = os.environ.get("LOCALAPPDATA")
    place = Path(local) / "MovieMaker" / GPU_FOLDER if local else None
    if place is None or not gpu_marked(place, GPU_READY) or not (place / "torch" / "__init__.py").is_file():
        return None
    return str(place)


def mark(broken):
    """動かして確かめた結果を残す。書けない PC では、次に失敗したときに、もう一度確かめることになる。"""
    place, path = folder(), _mark_file()
    if place is None or path is None:
        return
    try:
        if broken:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_identity(place), encoding="utf-8")
        else:
            path.unlink(missing_ok=True)
    except OSError as error:
        from . import debuglog
        debuglog.write("同梱の AI の部品の状態を残せませんでした", f"{type(error).__name__}: {error}")


def damage(place, check=lambda: None):
    """作ったときと中身が違うファイルと、その理由。無ければ空。一式を全部読むので、失敗したあとと、準備のときだけに使う。

    数えるのは、ファイルが無いことと、読めた中身が違うことだけ。読めなかっただけのファイル（セキュリティーソフトの検査中、
    メモリー不足、ディスクの一時的な失敗）は数えない。使える一式を捨てると、数 GB の取得と組み立てに戻してしまう。
    check は、読む間に何度も呼ぶ関数（中止されたら例外を出す）。
    """
    place = Path(place)
    try:
        listed = json.loads((place / DIGESTS).read_text(encoding="utf-8")).items()
    except OSError:
        return ""  # 控えの欠けは、problem が見つける
    except (ValueError, AttributeError) as error:
        return f"{DIGESTS}: {type(error).__name__}"
    for name, digest in listed:
        found = hashlib.sha256()
        try:
            with (place / name).open("rb") as file:
                while True:
                    check()
                    if not (part := file.read(1 << 20)):
                        break
                    found.update(part)
        except (FileNotFoundError, NotADirectoryError):
            return f"{name}: ファイルがありません"
        except OSError:
            continue
        if found.hexdigest() != digest:
            return f"{name}: 中身が違います"
    return ""


def unusable(lines, code, check=lambda: None):
    """一式を動かした結果（出力と終了コード）と中身から、この一式を使うのをやめる理由。使い続けてよければ空。

    止まり方の文と終了コードは、メモリー不足でも部品ごとに違うので、動かなかっただけでは壊れと決めない。
    """
    from .gpu_setup import CAUSES, find_cause
    if changed := damage(folder(), check):
        return changed
    return CAUSES["blocked"][0] if code and find_cause(lines, code) == "blocked" else ""


def examine(python, output, code, check=lambda: None):
    """同梱の Python での処理が失敗したあとに呼ぶ。一式が壊れていると確かめられたら、印を付けて True を返す。

    処理の側の誤りや、モデルのファイルの壊れでも、似た失敗になる。出力だけでは決めず、一式だけを動かして確かめる。
    動いても、その確認が読まない部品が壊れていることがあるので、中身も比べる。
    output は処理の出力。Python を起動できなかったときと、ほかに原因が見つからなかったときは None（必ず確かめる）。check は、待つ間に何度も呼ぶ関数（中止されたら例外を出す）。
    """
    if not is_bundled(python) or not (output is None or _SUSPICIOUS.search(output) or (code or 0) & 0xFFFFFFFF in _CODES):
        return False
    while not _probing.acquire(timeout=.1):
        check()
    try:
        return find() is None or _probe(python, check)  # 待つ間に、ほかの確認が壊れを見つけていれば、動かし直さない
    finally:
        _probing.release()


def _probe(python, check):
    from . import debuglog, gpu_setup
    runner, lines, codes = gpu_setup.ProcessRunner(), [], []
    runner.limit = PROBE_LIMIT
    probe = threading.Thread(target=lambda: codes.append(runner([str(python), "-c", gpu_setup.CPU_CHECK], lines.append)),
                             daemon=True)
    probe.start()
    try:
        while probe.is_alive():
            check()
            probe.join(.1)
    except BaseException:
        try:
            runner.cancel()
        except (OSError, subprocess.SubprocessError):
            pass  # 中止を優先する。残った確認は、待つ長さ（PROBE_LIMIT）を過ぎると終わる
        raise
    ended = codes[0] if codes else -1
    debuglog.write(f"同梱の AI の部品を確かめました（終了コード {ended}）", "\n".join(map(str, lines))[-4000:])
    reason = unusable(lines, ended, check)
    debuglog.write("同梱の AI の部品の中身を比べました", reason or "作ったときと同じです")
    if not reason:
        return False
    mark(True)
    return True
