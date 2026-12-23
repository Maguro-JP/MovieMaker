"""Responsive preview surface. Decorations are only painted on the empty canvas."""
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QLinearGradient, QFont
from PySide6.QtWidgets import QLabel


def roomy(canvas):
    """ロゴと名前を、入口のボタンの上に重ならずに置ける広さか。ボタンの置き方も、同じ値で決める。"""
    return canvas.height()>=350 and canvas.width()>=295


class Canvas(QLabel):
    def paintEvent(self, event):
        super().paintEvent(event)
        if self.text() or not self.pixmap().isNull():
            return
        w,h = self.width(), self.height()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setClipRect(4,4,w-8,h-8)
        light = self.palette().window().color().lightness()>150
        gradient = QLinearGradient(0,0,w,h)
        gradient.setColorAt(0,QColor("#9274ff"))
        gradient.setColorAt(.55,QColor("#5960ef"))
        gradient.setColorAt(1,QColor("#26d9c3"))
        p.setPen(QPen(gradient,1.2))
        for i in range(32):
            p.setOpacity(.13+i*.009)
            curve = QPainterPath()
            curve.moveTo(0,h*(.12+i*.013))
            curve.cubicTo(.25*w,h*(.22+i*.023),.64*w,h*(1.32-i*.016),w,h*(.61+i*.01))
            p.drawPath(curve)
        p.setOpacity(1)
        if roomy(self):
            p.translate(w/2,h/2-130)
            p.setPen(Qt.NoPen)
            p.setBrush(gradient.stops()[0][1])
            p.rotate(-12)
            p.drawRoundedRect(QRectF(-23,-20,40,38),10,10)
            p.rotate(12)
            p.setBrush(QColor("#52e3ce"))
            p.drawRoundedRect(QRectF(-16,-16,40,38),10,10)
            path=QPainterPath()
            path.moveTo(-1,-6)
            path.lineTo(12,3)
            path.lineTo(-1,12)
            path.closeSubpath()
            p.fillPath(path,QColor("#111724"))
            p.setPen(QColor("#161827" if light else "#f5f6ff"))
            font=QFont(self.font())
            font.setPixelSize(27)
            font.setWeight(QFont.Weight.Bold)
            p.setFont(font)
            p.drawText(QRectF(-140,27,280,44),Qt.AlignCenter,"MovieMaker")
        p.end()
