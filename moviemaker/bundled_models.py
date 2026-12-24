"""アプリに同梱した、最初の動画に要る 4 つのモデル（インストール先の models フォルダー）を見つけ、作成の処理に渡す。

モデルの取得は、回線・プロキシ・配布元の遮断のどれか 1 つで止まり、そこで最初の動画が作れなくなる。
組み立て終えた物をインストーラーに入れ、取得の段そのものを無くす。一式は tools/build_models.py が作る。

どれを使うかの順番:
1. 環境変数で決めた物（ファイルがそろっているときだけ。ほかのソフトや昔の設定が残した、中身の無い場所では止まらない）
2. 同梱の物
3. 取得した物（同梱の物が無いか、壊れているとき。ソースからの起動もこれ）
"""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import sys

from .model_repair import usable

TAG = "models-1"  # 一式を置く Release のタグ。中身を替えたら番号を上げる
FOLDER = "models"
TURBO, TRANSLATOR, RIFE, SHARPEN = "sd-turbo", "opus-mt-ja-en", "rife422lite.onnx", "realesr-general-x4v3.pth"
INSTALLED = "installed.ini"  # インストーラーが、入れた時刻を書くファイル。入れ直したことを見分けるための物
# 作成の処理に場所を渡す環境変数
KEYS = {TURBO: "MOVIEMAKER_TURBO", TRANSLATOR: "MOVIEMAKER_TRANSLATOR", RIFE: "MOVIEMAKER_RIFE", SHARPEN: "MOVIEMAKER_SHARPEN"}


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
    _Artifact("sd-turbo/model_index.json", 616, "679fe7c2a03a419a046f4330bb2e32570d96e7a6da51b7df147d4a87bc7f775c"),
    _Artifact("sd-turbo/scheduler/scheduler_config.json", 553, "5599066c725fc2747a201fa3165ad7c8c3de3be629ce325451752e8f94c0d1ae"),
    _Artifact("sd-turbo/text_encoder/config.json", 618, "9f6935d3d41bf8ce49b1d7ed912b29e770649d1aa3f3972215284f9397cd97d2"),
    _Artifact("sd-turbo/text_encoder/model.light.safetensors", 341802772, "7a44a4bfb9a50721e8303d5a571468848f6afe1fdba1040c7e0eabbe7dbf47cb"),
    _Artifact("sd-turbo/tokenizer/merges.txt", 524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    _Artifact("sd-turbo/tokenizer/special_tokens_map.json", 574, "c2d0fb8b86ad86b1f46134d4a5f93fd1e688c932a78efc8d149087c33a53ad06"),
    _Artifact("sd-turbo/tokenizer/tokenizer_config.json", 855, "516314ccab66918d7cb647480ac27abd3520d14e1e5825aac99f50c851c16071"),
    _Artifact("sd-turbo/tokenizer/vocab.json", 1059962, "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
    _Artifact("sd-turbo/unet/config.json", 1867, "ca09d494527ebe13343006e22b4468d45bf12aa34e76cf03639b6dbba1fb5c6d"),
    _Artifact("sd-turbo/unet/diffusion_pytorch_model.light.safetensors", 867745264, "95f1e1ce31d0e862ed61feebd62ab1a438dfd3d7499d1e8667db6687954e7f67"),
    _Artifact("sd-turbo/vae/config.json", 655, "699a58ef7ecf3bffa201a507a3eaa3eed7efabab457ac547bf82df798b52a9be"),
    _Artifact("sd-turbo/vae/diffusion_pytorch_model.fp16.safetensors", 167335342, "3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a"),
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


def ignored(name, env=os.environ):
    """環境変数で決めた場所を、無いことにするか。配布したアプリでだけ見る（ソースから動かす人には、指定の誤りをそのまま伝える）。"""
    value = env.get(KEYS[name])
    return bool(value) and folder() is not None and not _whole(name, value)


def holds(path):
    """path が、同梱のモデルの置き場（フォルダーの物）なら、その場所。違えば None。"""
    place = folder()
    return next((place / name for name in (TURBO, TRANSLATOR) if Path(path) == place / name), None) if place and path else None


def _sound(name):
    """1 つのファイルでできた小さいモデルを、中身まで確かめて返す。壊れていれば None（ほかの道で続けられる物なので、作成は止めない）。"""
    place = find(name)
    try:
        return place if place and hashlib.sha256(place.read_bytes()).hexdigest() == files(name)[0].sha256 else None
    except OSError:
        return None


def _whole(name, value):
    """環境変数で決めた場所に、使えるだけの物がそろっているか。"""
    place = Path(value).expanduser()
    try:
        if name == TURBO:
            return (place / "model_index.json").is_file() and all(
                (place / part / "config.json").is_file() and any((place / part).glob("*.safetensors"))
                for part in ("text_encoder", "unet", "vae"))
        if name == TRANSLATOR:
            from .generate_ai import _TRANSLATOR_LEGACY_WEIGHTS, _TRANSLATOR_VOCAB, _TRANSLATOR_WEIGHTS, _has
            return _has(place, _TRANSLATOR_VOCAB) and (_has(place, _TRANSLATOR_WEIGHTS) or _has(place, _TRANSLATOR_LEGACY_WEIGHTS))
        return place.is_file()
    except (OSError, ValueError):
        return False


def ready(name):
    """取得をせずに、そのモデルを同梱の物で使えるか。"""
    return find(name) is not None


def configure_worker(config, env):
    """作成の処理に、同梱のモデルの場所を渡す。要る物が全部手元にあるときは、通信もさせない。"""
    engine = config.get("engine")
    drawing = engine in ("turbo", "drawing")
    wanted = [name for name, needed in (
        (TURBO, drawing), (TRANSLATOR, re.search(r"[ぁ-ヿ一-鿿]", config.get("prompt") or "")),
        (RIFE, engine in ("rife", "rife_check")), (SHARPEN, drawing)) if needed]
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
    if wanted and here and (drawing or RIFE in wanted):
        env["HF_HUB_OFFLINE"] = "1"
