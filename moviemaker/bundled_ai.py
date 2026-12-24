"""アプリに同梱した、AI 用の Python の一式（インストール先の ai-python フォルダー）を見つける。

「AI の準備」は、利用者の PC で取得と組み立てをするので、回線・セキュリティーソフト・PC の設定のどれか 1 つで止まる。
CPU で動く作成に要る物は、組み立て終えた形でインストーラーに入れ、その段を通らなくてよいようにする。

一式は tools/build_ai_python.py が作り、作ったときの印（MANIFEST）を中に置く。ここでは、起動を遅くしないように
Python を動かさず、印と、主なファイルの有無・大きさだけを見る。中身の壊れは、作成が部品の読み込みで失敗したときに、
一式を動かし、全部のファイルの中身を、作ったときの控え（DIGESTS）と比べて確かめる（examine）。壊れていると分かった一式は使わず、「AI の準備」で環境を作る道に戻す。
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

FOLDER = "ai-python"
MANIFEST = "bundle.json"
DIGESTS = "bundle-files.json"  # 全部のファイルの、中身の印（SHA-256）
INSTALLED = "installed.ini"  # インストーラーが、入れた時刻を書くファイル。入れ直したことを見分けるための物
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
_NOT_OURS = ("memory", "disk", "drive", "busy", "stuck", "longpath")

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

    読むのを断られただけのファイルは、数えない（セキュリティーソフトの検査中など、待てば読めることがある）。
    check は、読む間に何度も呼ぶ関数（中止されたら例外を出す）。
    """
    place = Path(place)
    try:
        listed = json.loads((place / DIGESTS).read_text(encoding="utf-8")).items()
    except (FileNotFoundError, PermissionError):
        return ""  # 控えの欠けは、problem が見つける
    except (OSError, ValueError, AttributeError) as error:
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
        except PermissionError:
            continue
        except OSError as error:
            return f"{name}: {type(error).__name__}"
        if found.hexdigest() != digest:
            return f"{name}: 中身が違います"
    return ""


def is_damage(lines, code):
    """一式を動かした結果が、一式の側の壊れか。PC のそのときの都合（メモリー不足など）なら False。"""
    from .gpu_setup import find_cause
    return code != 0 and find_cause(lines, code) not in _NOT_OURS


def examine(python, output, code, check=lambda: None):
    """同梱の Python での処理が失敗したあとに呼ぶ。一式が壊れていると確かめられたら、印を付けて True を返す。

    処理の側の誤りや、モデルのファイルの壊れでも、似た失敗になる。出力だけでは決めず、一式だけを動かして確かめる。
    動いても、その確認が読まない部品が壊れていることがあるので、中身も比べる。
    output は処理の出力。Python を起動できなかったときと、ほかに原因が見つからなかったときは None（必ず確かめる）。check は、待つ間に何度も呼ぶ関数（中止されたら例外を出す）。
    """
    if not is_bundled(python) or not (output is None or _SUSPICIOUS.search(output) or (code or 0) & 0xFFFFFFFF in _CODES):
        return False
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
    if ended == 0:
        changed = damage(folder(), check)
        debuglog.write("同梱の AI の部品の中身を比べました", changed or "作ったときと同じです")
        if not changed:
            return False
    elif not is_damage(lines, ended):
        return False
    mark(True)
    return True
