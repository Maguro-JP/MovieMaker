"""「作った動画」の窓の「片付け」。容量を使っている物を種類ごとに見せ、選んだ物だけを消す。"""
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QPainter, QPalette, QPen, QTextOption
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QPushButton, QStyle,
                               QStyledItemDelegate, QStyleOptionViewItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from . import cleanup, disposal
from .background import Task
from .cleanup import gigabytes

ROLE = Qt.ItemDataRole.UserRole
NAME = ROLE + 1
SHOWN = 8  # 確認の窓に書く名前の数


class Reading(QPlainTextEdit):
    """選んだ物の説明。高さは 3 行のまま、長い文はスクロールして最後まで読める（Tab で移って、矢印キーでも送れる）。

    QLabel では、空白の無い長い名前の幅まで窓が広がり、4 行目からは切れて読めない。"""

    def __init__(self, name):
        super().__init__(objectName="reading")
        self.setReadOnly(True)
        self.setAccessibleName(name)
        self.setTabChangesFocus(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setUndoRedoEnabled(False)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().setDocumentMargin(1)
        self._fit()

    def _fit(self):
        self.setFixedHeight(self.fontMetrics().lineSpacing() * 3 + 7)  # 7 は、枠と余白と、日本語の行がほかの字より高い分

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange:  # 配色のスタイルが、あとから文字の大きさを決める
            self._fit()

    def text(self):
        return self.toPlainText()

    def setText(self, text):
        if text != self.toPlainText():  # 同じ文を入れ直すと、読んでいた所が先頭に戻る
            self.setPlainText(text)


class Boxes(QStyledItemDelegate):
    """印の欄を、どの配色でも四角に見せる。暗い配色では、標準の枠が背景に溶けて、印だけが浮く。"""

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        if index.data(Qt.ItemDataRole.CheckStateRole) is None:
            return
        view = QStyleOptionViewItem(option)
        self.initStyleOption(view, index)
        box = option.widget.style().subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, view, option.widget)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(option.palette.color(QPalette.ColorRole.Text), 1))
        painter.drawRoundedRect(box.adjusted(0, 0, -1, -1).toRectF().translated(.5, .5), 3, 3)
        painter.restore()


class CleanupPage(QWidget):
    changed = Signal()  # 何かを消した

    def __init__(self, places, blocked, ask, parent=None):
        """places は調べる場所を返す関数、blocked は今は消せない理由を返す関数、ask は消してよいかを聞く関数。"""
        super().__init__(parent)
        self._places, self._blocked, self._ask = places, blocked, ask
        self.task, self._looked, self._note = None, False, ""
        self.tidied = False  # 「作った動画」での最後の削除より後に、ここで何かを消したか
        rows = QVBoxLayout(self)
        rows.setContentsMargins(8, 8, 8, 0)
        self.intro = QLabel("このアプリが使っている容量です。印を付けた物だけを消します。作った動画は、ここには出ません。")
        self.intro.setWordWrap(True)
        rows.addWidget(self.intro)
        self.tree = QTreeWidget(objectName="cleanup")
        self.tree.setAccessibleName("片付ける物")
        self.tree.setHeaderLabels(["名前", "大きさ", "消すとどうなるか"])
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setMinimumHeight(110)
        self.tree.setItemDelegateForColumn(0, Boxes(self.tree))
        head = self.tree.header()
        head.setStretchLastSection(True)
        head.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        self.tree.setColumnWidth(0, 300)
        self.tree.setColumnWidth(1, 84)
        self.tree.itemChanged.connect(self._count)
        self.tree.currentItemChanged.connect(self._describe)
        rows.addWidget(self.tree, 1)
        self.detail = Reading("選んだ物の説明")
        self.detail.hide()
        rows.addWidget(self.detail)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        rows.addWidget(self.status)
        buttons = QHBoxLayout()
        self.again = QPushButton("調べ直す")
        self.again.clicked.connect(self.look)
        self.stop = QPushButton("中止")
        self.stop.setToolTip("いま消している物の途中で止めます。消した物は戻りません。")
        self.stop.clicked.connect(lambda: self.task and self.task.requestInterruption())
        self.stop.hide()
        self.remove = QPushButton("印を付けた物を消す", objectName="export")
        self.remove.clicked.connect(self.start_removing)
        buttons.addWidget(self.again)
        buttons.addStretch(1)
        buttons.addWidget(self.stop)
        buttons.addWidget(self.remove)
        rows.addLayout(buttons)
        self._count()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._looked:
            self.look()
        self._count()

    def look(self, note=""):
        """種類ごとに調べ、分かった物から並べる。"""
        if self.task is not None:
            return
        self._looked, self._note = True, note if isinstance(note, str) else ""
        self.tree.clear()
        self.detail.hide()
        where = self._places()
        self._start(lambda task: cleanup.scan(where, lambda kind, items: task.told.emit((kind, items)), task.check) or True,
                    self._add, self._looked_all)
        self.status.setText("容量を調べています…")
        self._count()

    def _start(self, work, told, done):
        task = self.task = Task(work, self)
        task.told.connect(told)
        task.done.connect(done)
        task.finished.connect(task.deleteLater)
        task.start()

    def _add(self, found):
        kind, items = found
        if not items:
            return
        group = QTreeWidgetItem(self.tree, [dict(cleanup.KINDS)[kind], gigabytes(sum(item.size for item in items)), ""])
        font = group.font(0)
        font.setBold(True)
        group.setFont(0, font)
        group.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        group.setFlags(group.flags() | Qt.ItemFlag.ItemIsAutoTristate | Qt.ItemFlag.ItemIsUserCheckable)
        for item in items:
            row = QTreeWidgetItem(group, [item.title, gigabytes(item.size), item.effect])
            row.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.setFlags(row.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            row.setData(0, ROLE, item)
            row.setToolTip(0, item.place)
            row.setToolTip(2, item.effect)
            row.setCheckState(0, Qt.CheckState.Checked if item.safe else Qt.CheckState.Unchecked)
            if len(item.paths) > 1:  # まとめた行を開くと、消す物の名前が全部見える
                for name in item.names:
                    each = QTreeWidgetItem(row, [name, "", ""])
                    each.setToolTip(0, name)
                    each.setData(0, NAME, name)
                row.setExpanded(kind == "work" and len(item.paths) <= 5)
        group.setExpanded(True)

    def _looked_all(self, result):
        task, self.task = self.task, None
        if task is None:
            return
        items = self.items()
        total = f"見つかった物は、合わせて {gigabytes(sum(item.size for item in items))} です。" if items else "片付ける物はありません。"
        if items and any(item.safe for item in items):
            total += "消しても何も失わない物に、印を付けてあります。"
        if result is None:
            total = "調べている途中で止まりました。「調べ直す」を押してください。"
        self.status.setText(f"{self._note}{total}")
        self._count()

    def _rows(self):
        for i in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(i)
            yield from (group.child(j) for j in range(group.childCount()))

    def items(self, checked=False):
        return [row.data(0, ROLE) for row in self._rows() if not checked or row.checkState(0) == Qt.CheckState.Checked]

    def _describe(self, row, _before=None):
        name = row.data(0, NAME) if row is not None else None
        item = row.parent().data(0, ROLE) if name else row.data(0, ROLE) if row is not None else None
        if name:
            self.detail.setText(f"{name}\n{item.place}\n{item.effect}")
        elif item:
            more = "\n消す物の名前: " + "、".join(item.names[:50]) + ("…" if item.names[50:] else "") if len(item.paths) > 1 else ""
            self.detail.setText(f"{item.place}\n{item.effect}{more}")
        self.detail.setVisible(item is not None)

    def _count(self, *_):
        chosen = self.items(checked=True)
        reason = self._blocked()
        self.again.setEnabled(self.task is None)
        self.remove.setEnabled(bool(chosen) and self.task is None and not reason)
        self.remove.setText(f"印を付けた物を消す（{gigabytes(sum(item.size for item in chosen))}）" if chosen else "印を付けた物を消す")
        self.remove.setToolTip(reason)

    def start_removing(self):
        """消す物と、戻せるかどうかを 1 回だけ伝える。取得や作業の残りは、ごみ箱に入れても空きが増えないので、すぐに消す。"""
        chosen = self.items(checked=True)
        if not chosen or self.task is not None:
            return
        if reason := self._blocked():
            self.status.setText(reason)
            return
        gone, kept = [i for i in chosen if not i.trash], [i for i in chosen if i.trash]
        if gone:
            lines = []
            for item in gone[:SHOWN]:
                lines.append(f"・{item.title}（{gigabytes(item.size)}）")
                if item.kind == "work" and len(item.paths) > 1:
                    more = f" ほか {len(item.names) - SHOWN} 個" if len(item.names) > SHOWN else ""
                    lines.append("　　" + "、".join(item.names[:SHOWN]) + more)
            if len(gone) > SHOWN:
                lines.append(f"・ほか {len(gone) - SHOWN} 件")
            if any(len(item.paths) > 1 for item in gone) or len(gone) > SHOWN:
                lines.append("\n全部の名前は、一覧の行を開くと見られます。")
            costly = "\n\nモデルと部品は、また使うときに、もう一度取得します。" if any(
                item.kind in ("models", "partial") or item.kind == "parts" and not item.safe for item in gone) else ""
            more = f"\n\n短編の素材 {len(kept)} 件は、ごみ箱へ移します。" if kept else ""
            if not self._ask("選んだ物を消しますか", "次の物を、ごみ箱に入れずに消します。元には戻せません。\n\n"
                             + "\n".join(lines) + costly + more, "消す"):
                return
        self._run(chosen, False)

    def say(self, text):
        """知らせを出す。調べている途中なら、調べ終わったあとの文にも残す。"""
        self._note = f"{text}\n"
        self.status.setText(text)

    def _run(self, items, forever):
        self.tidied = True
        self.stop.show()
        self.status.setText(f"消しています…  1 / {len(items)}")
        self._start(lambda task: cleanup.remove(items, forever=forever, check=task.check, tell=task.told.emit),
                    lambda number: self.status.setText(f"消しています…  {number + 1} / {len(items)}  {items[number].title}"),
                    self._removed)
        self._count()

    def _removed(self, outcomes):
        task, self.task = self.task, None
        self.stop.hide()
        if task is None:
            return
        self.changed.emit()
        if outcomes is None:
            self.look("途中で止めました。消した物は戻りません。" if task.error is None else "途中で止まりました。残りは消していません。")
            return
        stuck = [each.item for each in outcomes if isinstance(each.error, disposal.NoTrash)]
        if stuck and self._ask("ごみ箱を使えません", f"短編の素材 {len(stuck)} 件は、ごみ箱を使えない場所にあります。\n"
                               "消すと、完全に消えて、元には戻せません。", "完全に消す"):
            self._run(stuck, True)
            return
        freed = sum(each.freed for each in outcomes if not each.moved)
        moved = sum(each.freed for each in outcomes if each.moved)
        text = f"{gigabytes(freed)} の空きを作りました。" if freed else ""
        if moved:
            text += f"{gigabytes(moved)} をごみ箱へ移しました。空きが増えるのは、ごみ箱を空にしたあとです。"
        failed = [each for each in outcomes if each.error is not None]
        if failed:
            text += f"{len(failed)} 件は消せませんでした。{failed[0].item.title}: {failed[0].error}\n"
        self.look(text)

    def finish(self):
        """窓を閉じる前に、裏の処理を終わらせる。"""
        task, self.task = self.task, None
        if task is not None:
            task.requestInterruption()
            task.wait()
