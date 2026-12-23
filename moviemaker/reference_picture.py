"""資料絵を、AI の処理（ワーカー）と同じ向きで読む。"""
import math
import struct

from PySide6.QtGui import QImage, QImageIOHandler, QImageReader, QTransform

# EXIF の向き（2〜8）ごとの、見た目どおりに直す変換。
_TURNS = {2: (-1, 0, 0, 1), 3: (-1, 0, 0, -1), 4: (1, 0, 0, -1), 5: (0, 1, 1, 0),
          6: (0, 1, -1, 0), 7: (0, -1, -1, 0), 8: (0, -1, 1, 0)}
_EXIF_LIMIT = 1 << 20  # 向きは EXIF の先頭の近くにある。壊れた長さを信じて、大きく読まない


def _exif(handle):
    """PNG か WebP のファイルから、EXIF の中身を返す。無ければ空。"""
    head = handle.read(12)
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        handle.seek(8)
        order, name, extra, even = ">I4s", b"eXIf", 4, 1  # データのあとに、4 バイトの検査の値がある
    elif head[:4] == b"RIFF" and head[8:] == b"WEBP":
        order, name, extra, even = "<4sI", b"EXIF", 0, 2  # データは、偶数のバイトにそろえてある
    else:
        return b""
    while len(chunk := handle.read(8)) == 8:
        first, second = struct.unpack(order, chunk)
        kind, length = (second, first) if even == 1 else (first, second)
        if kind == name:
            return handle.read(min(length, _EXIF_LIMIT)).removeprefix(b"Exif\0\0")
        handle.seek(length + length % even + extra, 1)
    return b""


def exif_orientation(path):
    """PNG と WebP の EXIF に書かれた向き（1〜8）。書かれていないか、壊れていれば 1（そのまま）。"""
    try:
        with open(path, "rb") as handle:
            data = _exif(handle)
        order = {b"II*\0": "<", b"MM\0*": ">"}[data[:4]]
        start = struct.unpack_from(order + "I", data, 4)[0]
        for index in range(struct.unpack_from(order + "H", data, start)[0]):
            tag, kind, count, value = struct.unpack_from(order + "HHIH", data, start + 2 + index * 12)
            if tag == 0x0112:
                return value if kind == 3 and count == 1 and value in _TURNS else 1
    except (OSError, KeyError, struct.error):
        pass
    return 1


def _too_large(reader):
    """Qt が読む上限を超える大きさなら、読める大きさを添えた断りの文を返す。超えなければ空の文字列。"""
    size, limit = reader.size(), QImageReader.allocationLimit() * 1024 * 1024
    if not size.isValid() or not limit:
        return ""
    picture = reader.imageFormat()
    # 白黒の絵も、上限と比べるときは 1 画素を 32 ビットとして数えられる。
    depth = 32 if picture == QImage.Format.Format_Invalid else max(32, QImage.toPixelFormat(picture).bitsPerPixel())
    width, height = size.width(), size.height()
    if width * height * depth / 8 <= limit:
        return ""
    scale = math.sqrt(limit * 8 / depth / (width * height))
    fit = [max(1, int(side * scale / 10) * 10) for side in (width, height)]
    return (f"資料絵（{width}×{height}）が大きすぎて読めません。"
            f"縦横比を保って {fit[0]}×{fit[1]} 以下に縮小した絵を、選び直してください。")


def load(path, unreadable="資料絵を読めません。"):
    """資料絵を、EXIF の向きを直した QImage で返す。読めなければ、理由の文を付けた ValueError にする。

    Qt は JPEG の向きだけを読み、PNG と WebP の向きを読まない。ワーカーは、どの形式の向きも読む。
    そろえないと、受付が決めた動画の寸法と、ワーカーが読む絵の縦横が入れ替わる。"""
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    turned = reader.transformation() != QImageIOHandler.Transformation.TransformationNone
    problem = _too_large(reader)
    image = reader.read()
    if image.isNull():
        raise ValueError(problem or unreadable)
    turn = None if turned else _TURNS.get(exif_orientation(path))
    return image.transformed(QTransform(*turn, 0, 0)) if turn else image
