"""アプリのアイコン（moviemaker/icon/moviemaker.ico）を描く。

使い方: QT_QPA_PLATFORM=offscreen python3 tools/make_icon.py

カチンコ（動画の撮影の道具）に再生の印を重ねた絵。小さい大きさは縮めるだけだと縞がつぶれるので、
縞の数と余白を変えて、大きさごとに描く。
"""
from io import BytesIO
from pathlib import Path
import sys

from PIL import Image
from PySide6.QtCore import QBuffer, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF

OUT = Path(__file__).resolve().parent.parent / "moviemaker" / "icon" / "moviemaker.ico"
SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
WHITE, BLACK = QColor("#fff8f0"), QColor("#14161c")


def bar(painter, rect, stripes, slant):
    """白と黒の斜めの縞の棒。"""
    painter.save()
    shape = QPainterPath()
    shape.addRoundedRect(rect, 7, 7)
    painter.fillPath(shape, WHITE)
    painter.setClipPath(shape)
    step = rect.width() / stripes
    for i in range(-1, stripes + 1):
        x = rect.left() + i * step + step * .3
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(BLACK)
        painter.drawPolygon(QPolygonF([QPointF(x, rect.bottom()), QPointF(x + step / 2, rect.bottom()),
                                       QPointF(x + step / 2 + slant, rect.top()), QPointF(x + slant, rect.top())]))
    painter.restore()


def draw(size):
    small = size <= 32
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(0)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(size / 256, size / 256)
    # 地。暗いタスクバーでも形が分かるよう、縁を少し明るくする
    ground = QLinearGradient(0, 0, 0, 256)
    ground.setColorAt(0, QColor("#343a48"))
    ground.setColorAt(1, QColor("#12141a"))
    p.setBrush(ground)
    p.setPen(Qt.PenStyle.NoPen if small else QPen(QColor("#4a5162"), 4))
    p.drawRoundedRect(QRectF(0, 0, 256, 256) if small else QRectF(4, 4, 248, 248), 52, 52)

    left, width = (20, 216) if small else (40, 176)
    top, hinge = (112, 104) if small else (116, 110)
    thick, stripes = (44, 3) if small else (32, 5)
    # 下の板
    body = QLinearGradient(0, top, 0, 226)
    body.setColorAt(0, QColor("#ff9a2e"))
    body.setColorAt(1, QColor("#e5321b"))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(body)
    p.drawRoundedRect(QRectF(left, top, width, (236 if small else 216) - top), 16, 16)
    # 開いた棒。左の端を軸に上げる
    p.save()
    p.translate(left, hinge)
    p.rotate(-14)
    bar(p, QRectF(0, -thick, width, thick), stripes, thick * .8)
    p.restore()
    # 再生の印
    middle, reach = (top + (236 if small else 216)) / 2, 44 if small else 33
    p.setBrush(WHITE)
    p.setPen(QPen(WHITE, 10, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.drawPolygon(QPolygonF([QPointF(128 - reach * .75, middle - reach), QPointF(128 - reach * .75, middle + reach),
                             QPointF(128 + reach, middle)]))
    p.end()
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, "PNG")
    return Image.open(BytesIO(bytes(buffer.data()))).convert("RGBA")


def main():
    _app = QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    pictures = [draw(size) for size in SIZES]
    OUT.parent.mkdir(exist_ok=True)
    pictures[-1].save(OUT, sizes=[(s, s) for s in SIZES], append_images=pictures[:-1])
    print(f"{OUT}: {OUT.stat().st_size} バイト")


if __name__ == "__main__":
    main()
