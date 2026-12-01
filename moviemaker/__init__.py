"""MovieMaker: 指示 → サムネイル／元絵 → キーフレーム → 補完 → 動画。"""

from .pipeline import Result, Stage, make_animation

__all__ = ["make_animation", "Result", "Stage"]
__version__ = "0.1.0"
