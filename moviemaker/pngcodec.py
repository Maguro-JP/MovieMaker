"""PNG の読み書き（標準ライブラリのみ）。

MovieMaker の絵は RGB バイト列で扱う。ここではその入れ物として
PNG を読み書きする。対応は 8bit・非インターレースのみで、範囲外は
黙って化けさせず ValueError にする。
"""
from __future__ import annotations

import struct
import zlib

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def write_png(path: str, width: int, height: int, rgb: bytes) -> None:
    """RGB バイト列（width*height*3）を PNG で書く。"""
    if len(rgb) != width * height * 3:
        raise ValueError("画素数が大きさと合いません")
    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)  # フィルタなし
        raw += rgb[y * stride:(y + 1) * stride]

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    png = bytearray(_SIGNATURE)
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 6))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as fh:
        fh.write(png)


def read_png(path: str) -> tuple[int, int, bytes]:
    """PNG を読み、(幅, 高さ, RGB バイト列) を返す。α は白で合成する。

    壊れた PNG（切り詰め・破損）は、内部の例外（struct.error や
    zlib.error など）を漏らさず、理由を添えた ValueError に包む。
    """
    with open(path, "rb") as fh:
        data = fh.read()
    return read_png_bytes(data)


def read_png_bytes(data: bytes) -> tuple[int, int, bytes]:
    """バイト列から PNG を読む。read_png と同じ検証で、(幅, 高さ,
    RGB バイト列) を返す。壊れた PNG は理由を添えた ValueError。"""
    try:
        return _read_png_data(data)
    except ValueError:
        raise
    except (struct.error, zlib.error, IndexError, OverflowError) as exc:
        # zlib などの英語の説明ではなく、ありそうな原因と直し方を伝える。
        raise ValueError(
            "PNG が壊れていて読めません（途中で切れているか、中身が傷んでいます）。"
            "画像編集アプリで開き直し、PNG として保存し直してください。") from exc


def _read_png_data(data: bytes) -> tuple[int, int, bytes]:
    if not data.startswith(_SIGNATURE):
        # JPEG などを渡した間違いが多いので、形式を言い当てて直し方を添える。
        kind = ("JPEG" if data.startswith(b"\xff\xd8") else
                "GIF" if data.startswith(b"GIF8") else
                "WebP" if data[:4] == b"RIFF" and data[8:12] == b"WEBP" else
                "BMP" if data.startswith(b"BM") else None)
        found = f"{kind} の画像です" if kind else "画像として読めない形式です"
        raise ValueError(
            f"PNG ではありません（{found}）。"
            "画像編集アプリで PNG として書き出してから、もう一度指定してください。")
    pos = len(_SIGNATURE)
    idat = bytearray()
    palette: bytes | None = None
    width = height = bit_depth = color_type = interlace = -1
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        kind = data[pos + 4:pos + 8]
        body = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", body)
        elif kind == b"PLTE":
            palette = body
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
    if width < 0:
        raise ValueError("IHDR がありません")
    if width <= 0 or height <= 0:
        raise ValueError(f"大きさが不正です: {width}x{height}")
    if bit_depth != 8:
        raise ValueError("8bit の PNG だけに対応しています")
    if interlace != 0:
        raise ValueError("インターレース PNG には対応していません")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        raise ValueError(f"未対応のカラータイプです: {color_type}")
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    if len(raw) < height * (stride + 1):
        raise ValueError("画素データが足りません（途中で切れています）")
    out = bytearray(height * stride)
    prev = bytearray(stride)
    src = 0
    for y in range(height):
        filt = raw[src]
        src += 1
        line = bytearray(raw[src:src + stride])
        src += stride
        if filt == 1:  # Sub
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 0xFF
        elif filt == 2:  # Up
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif filt == 3:  # Average
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filt == 4:  # Paeth
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[i] = (line[i] + pred) & 0xFF
        elif filt != 0:
            raise ValueError(f"未対応のフィルタです: {filt}")
        out[y * stride:(y + 1) * stride] = line
        prev = line
    rgb = bytearray(width * height * 3)
    if color_type == 2:
        rgb[:] = out
    elif color_type == 0:
        for i, g in enumerate(out):
            rgb[i * 3:i * 3 + 3] = bytes((g, g, g))
    elif color_type == 3:
        if palette is None:
            raise ValueError("パレットがありません")
        for i, idx in enumerate(out):
            if (idx + 1) * 3 > len(palette):
                raise ValueError(f"パレットの範囲外の色が使われています: {idx}")
            rgb[i * 3:i * 3 + 3] = palette[idx * 3:idx * 3 + 3]
    else:  # 4: 灰+α / 6: RGB+α は白へ合成
        step = channels
        for i in range(width * height):
            px = out[i * step:(i + 1) * step]
            alpha = px[-1] / 255.0
            if color_type == 4:
                px = (px[0], px[0], px[0])
            for ch in range(3):
                rgb[i * 3 + ch] = int(px[ch] * alpha + 255 * (1 - alpha))
    return width, height, bytes(rgb)
