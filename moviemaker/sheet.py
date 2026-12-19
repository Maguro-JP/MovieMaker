"""Extract regular animation cells and register standing figures on light backgrounds."""
from pathlib import Path
from PySide6.QtGui import QImageReader, QImage, QPainter
from PySide6.QtCore import Qt


def foot_anchor(cell):
    """Median horizontal extent of the bottom rows, ignoring near-white pixels."""
    from statistics import median
    points = []
    for y in range(cell.height()-1,cell.height()*3//4,-1):
        xs = [x for x in range(cell.width()) if cell.pixelColor(x,y).alpha()>128
              and cell.pixelColor(x,y).lightness()<160]
        if len(xs)>=4:
            points.append(((xs[0]+xs[-1])//2,y))
        if len(points)==max(4,cell.height()//40):
            break
    if not points:
        raise ValueError("足元を検出できません。位置合わせをオフにしてください。")
    return int(median(x for x,y in points)),points[0][1]


def split_sheet(source, columns, rows, folder, align):
    reader = QImageReader(str(source))
    reader.setAutoTransform(True)
    sheet = reader.read()
    if sheet.isNull() or min(columns,rows)<1 or not 2<=columns*rows<=48:
        raise ValueError("原画シートと分割数（2〜48枚）を確認してください。")
    w,h = sheet.width()//columns,sheet.height()//rows
    if min(w,h)<32:
        raise ValueError("分割後の原画が小さすぎます。")
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    paths = []
    for i in range(columns*rows):
        cell = sheet.copy(i%columns*sheet.width()//columns,i//columns*sheet.height()//rows,w,h)
        if align:
            x,y = foot_anchor(cell)
            if not i:
                anchor = x,y
            dx,dy = anchor[0]-x,anchor[1]-y
            if abs(dx)>w*.15 or abs(dy)>h*.1:
                raise ValueError("足元の差が大きすぎます。位置合わせをオフにしてください。")
            canvas = QImage(w,h,QImage.Format_RGB32)
            canvas.fill(Qt.white)
            painter = QPainter(canvas)
            painter.drawImage(dx,dy,cell)
            painter.end()
            cell = canvas
        path = folder/f"key{i+1:02d}.png"
        if not cell.save(str(path)):
            raise OSError("原画を保存できませんでした。")
        paths.append(str(path))
    return paths
