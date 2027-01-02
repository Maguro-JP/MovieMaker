"""窓を、画面の使える範囲に収める。

窓を作る所で keep_inside を呼ぶ。出るときに中身を替える窓は、替えたあとに fit を呼ぶ。
クラスの属性 KEEP_ROWS は、いつも見せておく、下の行の数（省くと 1）。

低い画面や、表示の倍率を上げた PC では、決めた大きさのままだと、下の決定のボタンが画面の外に出て押せない。
"""
from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtWidgets import QApplication, QDialog, QScrollArea, QStyle, QVBoxLayout, QWidget

from .background import sweep_on_screen

# 縦の棒の見た目（desktop.STYLE）にそろえる
_BAR = """
QScrollBar:horizontal { height:9px; background:transparent; }
QScrollBar::handle:horizontal { background:#535a71; min-width:24px; border-radius:4px; }
QScrollBar::add-line:horizontal,QScrollBar::sub-line:horizontal {width:0;}
QScrollBar::add-page:horizontal,QScrollBar::sub-page:horizontal {background:transparent;}
"""


class _Page(QWidget):
    """スクロールする中身。いまの幅で、折り返した文が全部入る高さを下限にする。

    スクロールの欄は、折り返しで増える行を数えないので、任せると、文の下の行が切れる。"""

    def fit(self):
        rows = self.layout()
        self.setMinimumHeight(max(rows.totalMinimumSize().height(), rows.totalHeightForWidth(self.width())))  # 折り返す文が無ければ -1

    def event(self, event):
        done = super().event(event)
        if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest) and self.layout():
            self.fit()
        return done


class Body(QScrollArea):
    """入り切らない窓の、決定のボタンの行より上を入れる欄。"""

    def __init__(self):
        super().__init__()
        self.setFrameShape(QScrollArea.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # 欄に移れば、そこまで自動で送られる
        self.setStyleSheet(_BAR)
        self.page = _Page()
        self.page.setObjectName("fitted-page")
        self.page.setStyleSheet("#fitted-page { background: transparent; }")
        self.viewport().setAutoFillBackground(False)
        self.rows = QVBoxLayout(self.page)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.setWidget(self.page)


def room(window):
    """窓の中身に使える大きさ。"""
    from .getting_started import FRAME_HEIGHT, available_area
    area = available_area(window)
    return QSize(area.width(), area.height() - FRAME_HEIGHT)


def _least(window):
    """中の部品が全部入る、いちばん小さい大きさ。"""
    layout = window.layout()
    layout.invalidate()
    layout.activate()
    least = layout.totalMinimumSize()
    if layout.hasHeightForWidth():  # 折り返す文は、幅で高さが変わる
        least.setHeight(max(least.height(), layout.totalMinimumHeightForWidth(max(window.width(), least.width()))))
    return least


def _scroll(window, keep):
    """下の keep 行（決定のボタン）を残し、上をスクロールする欄に入れる。"""
    layout = window.layout()
    body = Body()
    body.rows.setSpacing(layout.spacing())
    first, order, each = window.focusWidget(), [], window.nextInFocusChain()
    while each is not None and each is not window:
        order.append(each)
        each = each.nextInFocusChain()
    while layout.count() > keep:
        stretch, item = layout.stretch(0), layout.itemAt(0)
        if (widget := item.widget()) is not None:
            place = item.alignment()
            # takeAt で外すと、前の入れ物が残り、文を替えても、Qt が新しい入れ物に知らせない（初めの高さのままになる）
            layout.removeWidget(widget)
            body.rows.addWidget(widget, stretch, place)
            continue
        layout.takeAt(0)
        if item.layout() is not None:
            item.layout().setParent(None)
            body.rows.addLayout(item.layout(), stretch)
        else:
            body.rows.addItem(item)
    layout.insertWidget(0, body, 1)
    body.show()  # 窓が出る途中なので、待つと、中の欄がまだ見えない物として扱われる
    # 入れ替えると、Tab で移る順が、残した下の行からに変わる。元の順に戻す
    stops = [each for each in order if window.isAncestorOf(each) and each.focusPolicy() & Qt.FocusPolicy.TabFocus]
    for before, after in zip(stops, stops[1:]):
        QWidget.setTabOrder(before, after)
    first = first or next((each for each in stops if each.isVisibleTo(window) and each.isEnabledTo(window)), None)
    if first is not None:
        first.setFocus()


def fit(window):
    """窓を画面に収める。縮めても中身が入らなければ、決定のボタンを見せたまま、上をスクロールできるようにする。"""
    if window.isMaximized() or window.isFullScreen():
        return
    most = room(window)
    layout, keep = window.layout(), getattr(window, "KEEP_ROWS", 1)
    if isinstance(window, QDialog) and isinstance(layout, QVBoxLayout) and layout.count() > keep:
        window.ensurePolished()
        size = window.size()
        window.resize(size.boundedTo(most))
        least = _least(window)
        if (least.height() > most.height() or least.width() > most.width()) and not isinstance(layout.itemAt(0).widget(), Body):
            _scroll(window, keep)
            _least(window)
            # 縦に送る棒の分だけ広げる。広げないと、右の端が隠れて、横にも送ることになる
            bar = QApplication.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
            window.resize(QSize(max(size.width(), least.width()) + bar, size.height()).boundedTo(most))
    least = window.minimumSize()
    if least != least.boundedTo(most):
        window.setMinimumSize(least.boundedTo(most))
    if window.size() != window.size().boundedTo(most):
        window.resize(window.size().boundedTo(most))
    from .getting_started import available_area
    area, frame = available_area(window), window.frameGeometry()
    if window.testAttribute(Qt.WidgetAttribute.WA_Moved) and not area.contains(frame):  # 前に開いた画面の、外の位置のまま
        window.move(max(area.left(), min(window.x(), area.right() - frame.width() + 1)),
                    max(area.top(), min(window.y(), area.bottom() - frame.height() + 1)))


def reveal(window, widget):
    """文を替えた widget を、次の並べ直しを待たずに置き直す。スクロールする形の窓では、見える所まで送る。"""
    window.layout().activate()
    body = window.findChild(Body)
    if body is not None and body.isAncestorOf(widget):
        body.page.fit()
        body.rows.activate()
        body.ensureWidgetVisible(widget, 0, 0)


class _Fitter(QObject):
    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Show and not event.spontaneous():
            fit(watched)
        return False


def keep_inside(window):
    """window が出る直前に、毎回 fit を呼ぶ。中身は、このあとで入れてよい。窓を作る所で必ず呼ぶ（test_small_screen.py が確かめる）。"""
    sweep_on_screen()  # 見張る物は QWidget ではないので、裏のスレッドに片付けさせない
    window.fitter = _Fitter()  # 窓と同じだけ残す
    window.installEventFilter(window.fitter)
