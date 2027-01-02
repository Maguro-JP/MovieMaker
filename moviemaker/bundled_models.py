"""アプリに同梱した、どの作り方でも使う小さいモデル 3 つ（インストール先の models フォルダー）を見つけ、作成の処理に渡す。

翻訳・補間・超解像のモデルの取得は、回線・プロキシ・配布元の遮断のどれか 1 つで止まり、そこで動画を仕上げられなくなる。
絵と動画を作るモデルは、1 つでも Release の 1 ファイルの上限（2 GiB）を超えるので、入れずに取得する。
組み立て終えた物をインストーラーに入れ、取得の段そのものを無くす。一式は tools/build_models.py が作る。

どれを使うかの順番:
1. 環境変数で決めた物（ファイルがそろっているときだけ。ほかのソフトや昔の設定が残した、中身の無い場所では止まらない）
2. 同梱の物
3. 取得した物（同梱の物が無いか、壊れているとき。ソースからの起動もこれ）
"""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from .model_repair import known_broken, usable

# 配布するインストーラーに、モデルを入れるか。リリースと検査のワークフローは、ここだけを見て決める（tools/build_models.py setting）。
# 入れるのは、Release に一式を置いてから。替えるときにすることは docs/model-bundle.md にある
BUNDLE_MODELS = False
TAG = "models-1"  # 一式を置く Release のタグ。中身を替えたら番号を上げる
FOLDER = "models"
TRANSLATOR, RIFE, SHARPEN = "opus-mt-ja-en", "rife422lite.onnx", "realesr-general-x4v3.pth"
INSTALLED = "installed.ini"  # インストーラーが、入れた時刻を書くファイル。入れ直したことを見分けるための物
# 作成の処理に場所を渡す環境変数
KEYS = {TRANSLATOR: "MOVIEMAKER_TRANSLATOR", RIFE: "MOVIEMAKER_RIFE", SHARPEN: "MOVIEMAKER_SHARPEN"}


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str


# tools/build_models.py が作る物の、大きさと照合の値
_FILES = (
    _Artifact("opus-mt-ja-en/onnx/decoder_model.onnx", 226709515, "ccbd309819b4d17b756f981bc743528506a30ee29af1749ea738c7876d61ef28"),
    _Artifact("opus-mt-ja-en/onnx/encoder_model.onnx", 201124489, "fdabe9140b333ef95d73abb898ebf693211b2c84260523bddba63ff2992f314e"),
    _Artifact("opus-mt-ja-en/source.spm", 781853, "d0b5c3b10b5959f056ff2c86e2f2356129242ff1fc72d3a4a34d6a8c0eee4e57"),
    _Artifact("opus-mt-ja-en/target.spm", 801883, "35d89c704e270d441fade716a3931d49c43179400682edcca7f180694982a2f6"),
    _Artifact("opus-mt-ja-en/vocab.json", 1501341, "0483c9c2b3deade6d6fbfe149eccf9cd3c44c77b348232030ae2d81400d65b61"),
    _Artifact("realesr-general-x4v3.pth", 4885111, "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"),
    _Artifact("rife422lite.onnx", 19527068, "f2a99315329f1fe05ceb66aaac579cd60e8087190fb1db228b584fdcc7641dcb"),
)


def folder():
    """一式の置き場。ソースからの起動には無いので None。"""
    return Path(sys.executable).parent / FOLDER if getattr(sys, "frozen", False) else None


def files(name):
    return [item for item in _FILES if item.path.split("/")[0] == name]


def find(name):
    """同梱のモデルの場所。無いか、欠けているか、壊れていると分かっているときは None。中身は読まない。"""
    place, wanted = folder(), files(name)
    if place is None or not wanted or not all(usable(place / item.path, item.size) for item in wanted):
        return None
    return place / name


def stamp(path):
    """path が同梱のモデルのファイルなら、入れた時刻の文。壊れていると分かった物を、入れ直したあとはまた使えるようにする。"""
    place = folder()
    if place is None or not Path(path).is_relative_to(place):
        return []
    try:
        return [(place / INSTALLED).read_text(encoding="utf-8", errors="replace")]
    except OSError:
        return [""]


def licenses():
    """同梱のモデルの、許諾の表示があるフォルダー。モデルを入れていない版と、ソースからの起動では None。"""
    place = folder()
    return place / "licenses" if place and (place / "licenses").is_dir() else None


def ignored(name, env=os.environ):
    """環境変数で決めた場所を、無いことにするか。配布したアプリでだけ見る（ソースから動かす人には、指定の誤りをそのまま伝える）。"""
    value = env.get(KEYS[name])
    return bool(value) and folder() is not None and not _whole(name, value)


def holds(path):
    """path が、同梱のモデルの置き場（フォルダーの物）なら、その場所。違えば None。"""
    place = folder()
    return place / TRANSLATOR if place and path and Path(path) == place / TRANSLATOR else None


def _object(path):
    """設定のファイルを、終わりまで読めるか。"""
    return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)


def _messages(path):
    """ONNX と SentencePiece のファイル（どちらも、番号・長さ・中身の並び）が、最後の項目の終わりまであるか。中身は読まない。"""
    size = path.stat().st_size
    with path.open("rb") as source:
        def number():
            value = shift = 0
            while byte := source.read(1):
                value |= (byte[0] & 127) << shift
                shift += 7
                if byte[0] < 128:
                    return value
                if shift > 63:
                    break
            raise ValueError("途中で終わっています")
        while source.tell() < size:
            kind = number() & 7
            if kind == 0:
                number()
            elif kind in (1, 2, 5):
                source.seek(number() if kind == 2 else {1: 8, 5: 4}[kind], os.SEEK_CUR)
            else:
                return False
        return 0 < size == source.tell()


def _sound(name):
    """1 つのファイルでできた小さいモデルを、中身まで確かめて返す。壊れていれば None（ほかの道で続けられる物なので、作成は止めない）。"""
    place = find(name)
    try:
        return place if place and hashlib.sha256(place.read_bytes()).hexdigest() == files(name)[0].sha256 else None
    except OSError:
        return None


def _whole(name, value):
    """環境変数で決めた場所に、作成の処理が読むファイルが全部、終わりまであるか。

    半分だけの物を使わせると、正しい同梱の物があっても、作成が毎回同じ所で止まる。数 GB の中身は読まず、大きさと形だけを見る。
    中身まで決まっている小さい 2 つは、作成の処理が照合して断るので、ここでも照合する。
    """
    place = Path(value).expanduser()
    try:
        if name == RIFE:
            from .key_motion import BUILT, CHECKSUM
            return hashlib.sha256(place.read_bytes()).hexdigest() in (CHECKSUM, BUILT)
        if name == SHARPEN:
            from .portrait import SR_MODELS
            return hashlib.sha256(place.read_bytes()).hexdigest() == SR_MODELS["general"][2]
        from .generate_ai import _TRANSLATOR_WEIGHTS, translator_weights
        words = place / "vocab.json"
        messages = [place / path for path in ("source.spm", "target.spm", *(translator_weights(place) or _TRANSLATOR_WEIGHTS))]
        return _object(words) and all(map(_messages, messages)) and not any(map(known_broken, (words, *messages)))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):  # 読めないか、決まった形をしていない
        return False


def ready(name):
    """取得をせずに、そのモデルを同梱の物で使えるか。"""
    return find(name) is not None


def configure_worker(config, env):
    """作成の処理に、同梱のモデルの場所を渡す。要る物が全部手元にあるときは、通信もさせない。"""
    engine = config.get("engine")
    wanted = [name for name, needed in (
        (TRANSLATOR, engine != "fine" and re.search(r"[ぁ-ヿ一-鿿]", config.get("prompt") or "")),  # 「きれいな絵」は、日本語をそのまま読む
        (RIFE, engine in ("rife", "rife_check")), (SHARPEN, engine == "own")) if needed]
    here = True
    for name in wanted:
        key = KEYS[name]
        if ignored(name, env):
            del env[key]
        if env.get(key):
            here = here and _whole(name, env[key])
            continue
        place = _sound(name) if name in (RIFE, SHARPEN) else find(name)
        if place:
            env[key] = str(place)
        else:
            here = False
    if here and RIFE in wanted:
        env["HF_HUB_OFFLINE"] = "1"
