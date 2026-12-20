import os
import struct
import tempfile
import unittest
import zlib

from moviemaker.frames import Frame, solid
from moviemaker.pngcodec import read_png, write_png


def _chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def _png_bytes(width: int, height: int, color_type: int, raw: bytes,
               palette: bytes | None = None) -> bytes:
    png = bytearray(b"\x89PNG\r\n\x1a\n")
    png += _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0))
    if palette is not None:
        png += _chunk(b"PLTE", palette)
    png += _chunk(b"IDAT", zlib.compress(raw))
    png += _chunk(b"IEND", b"")
    return bytes(png)


class PngCodecTest(unittest.TestCase):
    def test_roundtrip(self):
        frame = solid(17, 9, (0, 0, 0))
        for y in range(9):
            for x in range(17):
                frame.set_pixel(x, y, (x * 15 % 256, y * 28 % 256, (x + y) * 7 % 256))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.png")
            write_png(path, frame.width, frame.height, bytes(frame.data))
            w, h, rgb = read_png(path)
        self.assertEqual((w, h), (17, 9))
        self.assertEqual(rgb, bytes(frame.data))

    def test_rejects_non_png(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.png")
            with open(path, "wb") as fh:
                fh.write(b"not a png")
            with self.assertRaises(ValueError):
                read_png(path)


class BrokenPngTest(unittest.TestCase):
    """壊れた PNG は ValueError で返る（内部の例外を漏らさない）。

    pngcodec の冒頭の約束「範囲外は黙って化けさせず ValueError にする」に
    合わせ、切り詰め・破損・範囲外の色はすべて ValueError で統一する。
    """

    def _write(self, td: str, data: bytes) -> str:
        path = os.path.join(td, "broken.png")
        with open(path, "wb") as fh:
            fh.write(data)
        return path

    def test_truncated_idat_is_value_error(self):
        frame = solid(17, 9, (10, 20, 30))
        with tempfile.TemporaryDirectory() as td:
            good = os.path.join(td, "good.png")
            write_png(good, frame.width, frame.height, bytes(frame.data))
            with open(good, "rb") as fh:
                data = fh.read()
            path = self._write(td, data[:len(data) // 2])   # IDAT の途中で切る
            with self.assertRaises(ValueError) as cm:
                read_png(path)
        # 利用者に見せる文は日本語で、zlib の英語の説明を混ぜない。
        self.assertIn("保存し直して", str(cm.exception))
        self.assertNotIn("decompressing", str(cm.exception))

    def test_jpeg_named_and_conversion_suggested(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, b"\xff\xd8\xff\xe0" + b"\x00" * 32)
            with self.assertRaises(ValueError) as cm:
                read_png(path)
        self.assertIn("JPEG", str(cm.exception))
        self.assertIn("PNG として書き出して", str(cm.exception))

    def test_unknown_bytes_say_unreadable(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, b"hello world, not an image")
            with self.assertRaises(ValueError) as cm:
                read_png(path)
        self.assertIn("読めない形式", str(cm.exception))

    def test_truncated_chunk_header_is_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, b"\x89PNG\r\n\x1a\n\x00\x00")   # チャンク頭で切れている
            with self.assertRaises(ValueError):
                read_png(path)

    def test_zero_width_is_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, _png_bytes(0, 4, 2, b""))
            with self.assertRaises(ValueError):
                read_png(path)

    def test_zero_height_is_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, _png_bytes(4, 0, 2, b""))
            with self.assertRaises(ValueError):
                read_png(path)

    def test_palette_index_out_of_range_is_value_error(self):
        # パレットは 1 色だけなのに、画素は 5 番を指している
        raw = b"\x00\x05" * 1 + b"\x00\x05"   # 2 行 ×（フィルタ + 1 画素）
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, _png_bytes(1, 2, 3, raw, palette=bytes((255, 0, 0))))
            with self.assertRaises(ValueError):
                read_png(path)

    def test_valid_palette_png_still_reads(self):
        raw = b"\x00\x01\x00" + b"\x00\x00\x01"   # 2x2、パレット 0/1 の市松
        with tempfile.TemporaryDirectory() as td:
            path = self._write(td, _png_bytes(2, 2, 3, raw,
                                              palette=bytes((255, 0, 0, 0, 0, 255))))
            w, h, rgb = read_png(path)
            self.assertEqual((w, h), (2, 2))
            self.assertEqual(rgb, bytes((0, 0, 255, 255, 0, 0,
                                         255, 0, 0, 0, 0, 255)))


if __name__ == "__main__":
    unittest.main()
