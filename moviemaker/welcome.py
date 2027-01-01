"""何も始めていないときのプレビュー面と、最初の画面の「どんな動画を作りますか」。"""
from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPainterPath, QPen, QLinearGradient, QFont, QShortcut, QTextCursor
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget


class Canvas(QLabel):
    plays = False  # 絵を押すと再生できるときに真。再生の印を、絵の真ん中に重ねる

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.pixmap().isNull():
            if self.plays:
                self._paint_play_mark()
            return
        if self.text():
            return
        self._paint_waves()

    def _paint_play_mark(self):
        shown = self.pixmap().deviceIndependentSize()
        p = QPainter(self)
        _play_mark(p, QRectF(self.rect()).center(), min(44.0, max(18.0, min(shown.width(), shown.height()) * .11)))
        p.end()

    def _paint_waves(self):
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
        p.end()


def _play_mark(p, center, radius):
    """丸の中に三角の、再生の印。絵の色に埋もれないよう、暗い丸に明るい縁と三角で描く。"""
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor(255, 255, 255, 230), max(2.0, radius / 14)))
    p.setBrush(QColor(12, 14, 24, 170))
    p.drawEllipse(center, radius, radius)
    tip = QPainterPath()
    tip.moveTo(center.x() - radius * .28, center.y() - radius * .42)
    tip.lineTo(center.x() + radius * .46, center.y())
    tip.lineTo(center.x() - radius * .28, center.y() + radius * .42)
    tip.closeSubpath()
    p.fillPath(tip, QColor(255, 255, 255, 240))


class Mark(QWidget):
    """ロゴと名前。"""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(96)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        light = self.palette().window().color().lightness()>150
        p.translate(self.width()/2,26)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#9274ff"))
        p.rotate(-12)
        p.drawRoundedRect(QRectF(-23,-20,40,38),10,10)
        p.rotate(12)
        p.setBrush(QColor("#52e3ce"))
        p.drawRoundedRect(QRectF(-16,-16,40,38),10,10)
        path = QPainterPath()
        path.moveTo(-1,-6)
        path.lineTo(12,3)
        path.lineTo(-1,12)
        path.closeSubpath()
        p.fillPath(path,QColor("#111724"))
        p.setPen(QColor("#161827" if light else "#f5f6ff"))
        font = QFont(self.font())
        font.setPixelSize(22)
        font.setWeight(QFont.Weight.Bold)
        p.setFont(font)
        p.drawText(QRectF(-140,29,280,36),Qt.AlignCenter,"MovieMaker")
        p.end()


# 押すと入力欄に入る例文。どの PC でも初めに使う「AI 作画」で動くのは、カメラと、降る雪などだけなので、動物の動作を頼む文は入れない。
# どの生成モデルでも文章だけで作れ、動画の直しとして読まれない文にする。
EXAMPLES = (
    "夕暮れの海岸に白い波が打ち寄せる 4秒",
    "雪が降る森にたたずむ小さなキツネ 4秒",
    "朝の港を船が出る。嵐の海を進む。虹の出た島に着く 15秒",  # 長い動画も作れることと、その書き方を見せる
)
FIRST_NOTE = "はじめての方も、文を書いて押すだけです。準備が要るときは、その場で案内します。"
NOTE = "長さは「30秒」（180 秒まで）、縦の動画は「縦長で」のように書きます。\n続けて書いた出来事は、書いた順の場面になります。"  # 行の終わりで 1 字だけ折り返さないように、文で分ける
EMPTY_NOTE = "作りたい動画を、上の欄に書いてください。下の例文を押しても入ります。"
EMPTY_ONLY = "作りたい動画を、上の欄に書いてください。"  # 例文が入らない大きさのとき
AGAIN_NOTE = "まだ動画はできていません。文は残してあり、もう一度押せます。理由は「チャット」にあります。"


class Start(QWidget):
    """最初の画面。文を入れる欄と、「動画を作る」ボタン。ほかの入口は、その下に小さく並べる。"""
    submitted = Signal()
    change_model = Signal()

    def __init__(self, entries):
        super().__init__(objectName="startActions")
        column = QVBoxLayout(self)
        column.setContentsMargins(0,0,0,0)
        column.setSpacing(8)
        self.mark = Mark()
        column.addWidget(self.mark)
        self.title = QLabel("どんな動画を作りますか",objectName="startTitle")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        column.addWidget(self.title)
        # 見た目は、ほかの指示の欄と同じにする（テーマの色も同じに変わる）
        self.input = QPlainTextEdit(objectName="instruction")
        self.input.setAccessibleName(self.title.text())
        self.input.setPlaceholderText("例　"+EXAMPLES[0])
        self.input.setTabChangesFocus(True)  # Tab で「動画を作る」へ進む
        column.addWidget(self.input)
        self.make = QPushButton("動画を作る",objectName="export")
        self.make.setToolTip("Ctrl + Enter でも作れます。できた動画は、その場で再生します。")
        self.make.clicked.connect(self.submitted)
        column.addWidget(self.make)
        # この面の中にいるときだけ効かせる。チャットの同じキーと重なると、どちらも動かなくなる
        QShortcut(QKeySequence("Ctrl+Return"),self,activated=self.submitted.emit,
                  context=Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.note = QLabel(NOTE,objectName="muted")
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.note.setWordWrap(True)
        self._area = None
        column.addWidget(self.note)
        # どの作り方で作るかを、押す前に見せる。選ぶ欄は「チャット」タブにあり、ここからは見えない
        self.row = QWidget()
        line = QHBoxLayout(self.row)
        line.setContentsMargins(0,0,0,0)
        self.using = QLabel("",objectName="muted")
        line.addWidget(self.using,1)
        self.change = QPushButton("作り方を変える",objectName="entry")
        self.change.setAutoDefault(False)
        self.change.setToolTip("「チャット」タブの「生成モデル」を開きます。")
        self.change.clicked.connect(self.change_model)
        line.addWidget(self.change)
        column.addWidget(self.row)
        self.examples = []
        self.heading = QLabel("例文（押すと、上の欄に入ります）",objectName="muted")
        column.addWidget(self.heading)
        for text in EXAMPLES:
            button = QPushButton(text,objectName="example")
            button.clicked.connect(lambda _=False,t=text:self.fill(t))
            column.addWidget(button)
            self.examples.append(button)
        self.entries = entries
        self.others = QWidget(objectName="startEntries")
        self._grid = QGridLayout(self.others)
        self._grid.setContentsMargins(0,6,0,0)
        self._grid.setSpacing(6)
        for button in entries:
            button.setObjectName("entry")
        self._columns = 0
        self._arrange(len(entries))
        column.addWidget(self.others)

    def set_model(self, name):
        """作るときに使う作り方（生成モデル）の名前を出す。"""
        self.using.setText(f"作り方: {name}")

    def say(self, text):
        """案内の文を入れ替える。行が増えて入らなくなったら、無くても作れる物から隠す。"""
        self.note.setText(text)
        if self._area is not None:
            self.fit(self._area)

    def fill(self, text):
        """例文を入れる。書きかけの文は、Ctrl+Z で戻せる。"""
        cursor = self.input.textCursor()
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.insertText(text)
        self.input.setTextCursor(cursor)
        self.input.setFocus()

    def _arrange(self, columns):
        if columns == self._columns:
            return
        self._columns = columns
        for i,button in enumerate(self.entries):
            self._grid.addWidget(button,i//columns,i%columns)

    def _entry_columns(self, width):
        """名前を切らずに横に並べられる数。2 つも入らなければ 0。"""
        hints = [button.sizeHint().width() for button in self.entries]
        for columns in range(len(hints),1,-1):
            need = sum(max(hints[i::columns]) for i in range(columns))+self._grid.spacing()*(columns-1)
            if need <= width:
                return columns
        return 0

    def fit(self, area):
        """area に入る分だけを見せる。欄と「動画を作る」を残し、無くても作れる物から順に隠す。"""
        self._area = area
        if self.note.text() == EMPTY_ONLY:
            self.note.setText(EMPTY_NOTE)
        width = min(max(140,area.width()-12),620)
        self.setFixedWidth(width)
        self.input.setFixedHeight(76 if area.height()>=330 else 48)
        columns = self._entry_columns(width)
        if columns:
            self._arrange(columns)
        fits = lambda *widgets:all(w.sizeHint().width()<=width for w in widgets)
        self.note.ensurePolished()
        self.note.setFixedHeight(self.note.heightForWidth(width))
        groups = [((self.mark,),True),((self.others,),bool(columns)),
                  ((self.heading,*self.examples),fits(self.heading,*self.examples)),
                  ((self.row,),fits(self.row)),
                  ((self.note,),True),((self.title,),fits(self.title))]
        if self.note.text() in (EMPTY_NOTE,AGAIN_NOTE):
            # 押した結果の文は、隠すとボタンが壊れて見えるので、題より後まで残す
            groups[4:] = [groups[5],groups[4]]
        for widgets,wanted in groups:
            for widget in widgets:
                widget.setVisible(wanted)
        for widgets,_ in groups:
            self.layout().invalidate()
            if self.layout().sizeHint().height()+8 <= area.height():
                break
            for widget in widgets:
                widget.hide()
        if self.note.text() == EMPTY_NOTE and self.examples[0].isHidden():
            self.note.setText(EMPTY_ONLY)  # 見えていない例文を案内しない
            self.note.setFixedHeight(self.note.heightForWidth(width))
