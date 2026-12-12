"""MovieMaker: 指示 → サムネイル／元絵 → キーフレーム → 補完 → 動画。"""

from .pipeline import Result, Stage, make_animation, make_from_keyframes

__all__ = ["make_animation", "make_from_keyframes", "Result", "Stage"]
__version__ = "1.3.11"
