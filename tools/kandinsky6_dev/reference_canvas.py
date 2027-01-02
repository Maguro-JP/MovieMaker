"""Fit an RGB reference on a Kandinsky 6 canvas without resampling it."""
from PIL import Image


def prepare_reference(source: Image.Image, *, canvas_size: tuple[int, int]) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Return the conditioning canvas and the source box, in model pixels."""
    width, height = canvas_size
    if any(type(side) is not int or side <= 0 or side % 16 for side in (width, height)):
        raise ValueError("Kandinskyのキャンバスは縦横とも16の倍数を指定してください。")
    if source.mode != "RGB":
        raise ValueError("RGB画像が必要です。透過画像は背景を決めてから読み込んでください。")
    if source.width < 1 or source.height < 1:
        raise ValueError("参照画像が空です。")
    if source.width > width or source.height > height:
        raise ValueError("元絵がキャンバスより大きいため縮小しません。大きなキャンバスを選んでください。")
    left, top = (width - source.width) // 2, (height - source.height) // 2
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(source, (left, top))
    return canvas, (left, top, left + source.width, top + source.height)
