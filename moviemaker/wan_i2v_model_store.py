"""Wan 2.2 I2V A14B（1 枚の絵から動画）の、版を固定したファイルの一覧。

文を読む部品、映像に戻す部品、語彙は、文章から作る方（wan_a14b_model_store）と同じファイル。どちらかを取得してあれば、取り直さずに
使い回す。動きを描く重みと、4 回の計算で仕上げるための差分だけが違う。取得の処理は、文章から作る方の物をそのまま使う。
許諾は、どれも Apache License 2.0。
"""
from functools import partial
import sys

from . import wan_a14b, wan_a14b_model_store as _base

REPOSITORY = "QuantStack/Wan2.2-I2V-A14B-GGUF"
REVISION = "6c6717459277b9cd1f72579d78a0fd62a79e57dc"
TITLE = "Wan 2.2 A14B（画像から動画）"
INPUTS = 36
_ME = sys.modules[__name__]
_FAST_FOLDER = "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1"
_BASE = "Wan-AI/Wan2.2-I2V-A14B-Diffusers", "596658fd9ca6b7b71d5057529bbf319ecbc61d74"
# 固定した版の配布元の一覧から写した、大きさと照合の値
_OWN = (
    _base._Artifact(wan_a14b.SHAPE, 495, "6809423c4a92f886feded9f85f55c667d73a2332d5e011fab4172f3448dd5666", source=_BASE),
    _base._Artifact(wan_a14b.HIGH_FAST, 1226977424, "d176c808d6fc461999b68e321efcb7501b20b8c3797523ed0df14f7d1deff11e",
                    f"{_FAST_FOLDER}/high_noise_model.safetensors", _base._FAST),
    _base._Artifact(wan_a14b.LOW_FAST, 1226977424, "024f21de095bc8fad9809ded3e9e49a2e170dcf27075da8145ba7d60d8aab7f9",
                    f"{_FAST_FOLDER}/low_noise_model.safetensors", _base._FAST),
    _base._Artifact(wan_a14b.HIGH, 9651728896, "836250abfaa3411694e2c9cf3a0cc18265329d5156d81aa116d5366b0f8f02e7",
                    "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", (REPOSITORY, REVISION)),
    _base._Artifact(wan_a14b.LOW, 9651728896, "e2f98d834af009d035c6b0918268f2eba0aa8a63025ce942277e2384d40b0866",
                    "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", (REPOSITORY, REVISION)),
)


def _replaced(files):
    """文章から作る方の一覧の、描く重みの分だけを、絵から作る物に替える。"""
    mine = {item.path: item for item in _OWN}
    return tuple(mine.get(item.path, item) for item in files)


_FILES, _FULL_FILES = _replaced(_base._FILES), _replaced(_base._FULL_FILES)
TOTAL_BYTES = sum(item.size for item in _FILES)

own = _base.own
MODEL_CHECK = _base.MODEL_CHECK
snapshot_root, recognize, _sets, files_for, use_own, forget_own, held, download_sets, wanted, download, fetched, verified_root, require_complete, readiness, ready, require_ready, select_root, downloaded = (
    partial(action, me=_ME) for action in (
        _base.snapshot_root, _base.recognize, _base._sets, _base.files_for, _base.use_own, _base.forget_own, _base.held, _base.download_sets, _base.wanted,
        _base.download, _base.fetched, _base.verified_root, _base.require_complete, _base.readiness, _base.ready, _base.require_ready, _base.select_root, _base.downloaded))
