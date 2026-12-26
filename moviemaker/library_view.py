"""「作った動画」の窓。作った動画と書き出した動画の全部を、小さい絵の格子で見せ、再生・編集・名前の変更・削除をする。

「作成履歴」の欄は、この一覧の新しい方の 30 本。窓を開くときは、記録だけを読んで並べ、ファイルの有無、大きさ、絵は、
別のスレッドで調べながら足す（外したドライブや遅い置き場があっても、画面を待たせないため）。
"""
import os
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QAbstractListModel, QModelIndex, QProcess, QRect, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QKeySequence, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QListView, QMenu, QMessageBox, QPushButton, QStackedWidget, QStyle, QStyledItemDelegate, QTabWidget,
                               QVBoxLayout, QWidget)

from . import disposal, library
from .background import Task
from .cleanup import gigabytes
from .cleanup_view import CleanupPage, Reading
from .disposal import same_name
from .fields import Choice
from .library import EXPORTED
from .save_location import existing_folder
from .thumbnails import HEIGHT, WIDTH, Thumbnails
from .window_fit import keep_inside

PATH = Qt.ItemDataRole.UserRole
GAP = 8
CELL = QSize(WIDTH + 2 * GAP + 4, HEIGHT + 78)
PICTURES = 300  # 覚えておく絵の数。1 枚が約 100 KB
VIEW_STYLE = """
QListView#movies, QTreeWidget#cleanup { background:%s; border:1px solid %s; border-radius:7px; outline:none; }
QLineEdit { border:1px solid %s; border-radius:8px; padding:7px 9px; }
QTreeWidget#cleanup::item { padding:4px 2px; }
QTreeWidget#cleanup::item:selected { background:%s; color:%s; }
QHeaderView::section { background:transparent; border:0; padding:4px; }
QPlainTextEdit#reading { background:transparent; border:1px solid transparent; border-radius:4px; padding:0; color:%s; }
QPlainTextEdit#reading:focus { border-color:%s; }
QFrame#undoBar { border:1px solid %s; border-radius:7px; }
"""


def length_text(seconds):
    if not seconds:
        return ""
    if seconds < 60:
        return f"{seconds:.0f} 秒" if seconds >= 9.95 else f"{seconds:.1f}".removesuffix(".0") + " 秒"
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def date_text(made, now=None):
    """今年の物は年を省く。"""
    if not made:
        return "日付なし"
    try:
        then, today = time.localtime(made), time.localtime(now)
    except (OverflowError, ValueError, OSError):  # Windows は、1970 年より前の時刻を断る
        return "日付なし"
    return time.strftime("%m/%d %H:%M" if then.tm_year == today.tm_year else "%Y/%m/%d", then)


def state_of(path, away):
    """（"ok"・"gone"・"away", 大きさ, 時刻）。away には、つながらないフォルダーを覚え、同じ所を何度も待たない。"""
    folder = os.path.dirname(path)
    if folder in away:
        return "away", None, None
    try:
        info = os.stat(path)
        return "ok", info.st_size, info.st_mtime
    except OSError:
        if not os.path.isdir(folder):
            away.add(folder)
            return "away", None, None
        return "gone", None, None


def breakable(text):
    """空白の無い長い名前を、欄の幅で折り返せるようにする。折り返せないと、その名前の幅まで窓が広がる。"""
    return re.sub(r"[!-~]{24}", "\\g<0>\u200b", text)


@dataclass(eq=False)
class Deleted:
    """1 回の削除。「元に戻す」1 回で戻す分。"""
    trashed: list  # ごみ箱へ移した物（library.Result）
    lost: list  # ファイルが無く、一覧から外しただけの記録
    history: list = field(default_factory=list)  # 作成履歴から外した記録
    tried: int = 0  # 戻せなかった回数


def named(paths):
    """知らせに書く、動画の名前と本数。「a.mp4」、「a.mp4」「b.mp4」の 2 本、「a.mp4」「b.mp4」「c.mp4」など 5 本。"""
    names = "".join(f"「{Path(path).name}」" for path in paths[:3])
    return names if len(paths) == 1 else f"{names}{'など' if paths[3:] else 'の'} {len(paths)} 本"


class Movies(QAbstractListModel):
    """並べている動画。絵は、見える物から頼む。"""

    def __init__(self, thumbnails, parent):
        super().__init__(parent)
        self.rows, self.pictures, self.asked = [], OrderedDict(), {}
        self.thumbnails = thumbnails
        thumbnails.ready.connect(self._pictured)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or index.row() >= len(self.rows):
            return None
        entry = self.rows[index.row()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.AccessibleTextRole):
            return self.title(entry)
        if role == PATH:
            return entry["path"]
        if role == Qt.ItemDataRole.ToolTipRole:
            return "\n".join(filter(None, (Path(entry["path"]).name, self.prompt(entry)[:300])))
        return None

    @staticmethod
    def prompt(entry):
        return "" if entry["prompt"] == EXPORTED else " ".join(entry["prompt"].split())

    @classmethod
    def title(cls, entry):
        return cls.prompt(entry) or Path(entry["path"]).name

    def show(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def picture(self, entry):
        path = entry["path"]
        if path in self.pictures:
            self.pictures.move_to_end(path)
            return self.pictures[path]
        if entry.get("_state") == "ok":
            self.asked[path] = True
        return None

    def ask(self):
        """いま描いて、絵の無かった物を頼む。前に頼んだ物も頼み直し、通り過ぎた物より先に、上から順に作る。"""
        wanted = list(self.asked)
        self.asked.clear()
        for path in reversed(wanted):
            self.thumbnails.ask(path)

    def forget(self, path):
        self.pictures.pop(path, None)
        self.asked.pop(path, None)

    def _pictured(self, path, image, seconds):
        ratio = QApplication.instance().devicePixelRatio()
        picture = QPixmap()
        if not image.isNull():
            picture = QPixmap.fromImage(image.scaled(QSize(WIDTH, HEIGHT) * ratio, Qt.AspectRatioMode.KeepAspectRatio,
                                                     Qt.TransformationMode.SmoothTransformation))
            picture.setDevicePixelRatio(ratio)
        self.pictures[path] = picture
        while len(self.pictures) > PICTURES:
            self.pictures.popitem(last=False)
        for row, entry in enumerate(self.rows):
            if entry["path"] == path:
                entry["_seconds"] = seconds or entry.get("_seconds")
                self.dataChanged.emit(self.index(row), self.index(row))
                break


class Card(QStyledItemDelegate):
    """絵、題（指示の文）、日付・大きさ、作り方。"""

    def __init__(self, view, maker):
        super().__init__(view)
        self.view, self.maker = view, maker

    def sizeHint(self, option, index):
        return CELL

    def paint(self, painter, option, index):
        entry, palette = index.model().rows[index.row()], self.view.palette()
        accent = QApplication.palette().color(QPalette.ColorRole.Link)
        text = palette.color(QPalette.ColorRole.Text)
        faint = QColor(text)
        faint.setAlphaF(.72)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        card = option.rect.adjusted(2, 2, -2, -2)
        chosen = bool(option.state & QStyle.StateFlag.State_Selected)
        if chosen or option.state & QStyle.StateFlag.State_MouseOver:
            back = QColor(accent)
            back.setAlphaF(.24 if chosen else .09)
            painter.setPen(QPen(accent, 2) if chosen else Qt.PenStyle.NoPen)
            painter.setBrush(back)
            painter.drawRoundedRect(card.adjusted(1, 1, -1, -1), 7, 7)
        if option.state & QStyle.StateFlag.State_HasFocus and not chosen:
            painter.setPen(QPen(text, 1, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(card.adjusted(1, 1, -1, -1), 7, 7)
        frame = QRect(card.left() + (card.width() - WIDTH) // 2, card.top() + GAP - 2, WIDTH, HEIGHT)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#05070c"))
        painter.drawRoundedRect(frame, 5, 5)
        picture, state = index.model().picture(entry), entry.get("_state")
        small = painter.font()
        small.setPixelSize(12)
        if picture is not None and not picture.isNull() and state == "ok":
            size = picture.deviceIndependentSize().toSize()
            painter.drawPixmap(frame.center().x() - size.width() // 2, frame.center().y() - size.height() // 2 + 1, picture)
        else:
            painter.setFont(small)
            painter.setPen(QColor("#c9d2e6"))
            painter.drawText(frame, Qt.AlignmentFlag.AlignCenter, {
                "gone": "ファイルがありません", "away": "保存先が見つかりません"}.get(
                    state, "絵を作れません" if picture is not None else "読み込んでいます…"))
        length = length_text(entry.get("_seconds") or entry.get("seconds"))
        if length and state == "ok":
            painter.setFont(small)
            width = painter.fontMetrics().horizontalAdvance(length) + 10
            badge = QRect(frame.right() - width - 4, frame.bottom() - 23, width, 19)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 190))
            painter.drawRoundedRect(badge, 4, 4)
            painter.setPen(QColor("#ffffff"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, length)
        big = painter.font()
        big.setPixelSize(13)
        line = QRect(frame.left() + 1, frame.bottom() + 5, frame.width() - 2, 20)
        size = gigabytes(entry["_bytes"]) if entry.get("_bytes") else ""
        for font, color, words in ((big, text, index.model().title(entry)),
                                   (small, faint, "  ·  ".join(filter(None, (date_text(entry.get("made")), size)))),
                                   (small, faint, self.maker(entry))):
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(line, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             painter.fontMetrics().elidedText(words, Qt.TextElideMode.ElideRight, line.width()))
            line.translate(0, 20)
        painter.restore()


class MovieList(QListView):
    play = Signal()

    def __init__(self):
        super().__init__(objectName="movies")
        self.setAccessibleName("作った動画の一覧")
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setMinimumHeight(CELL.height() // 2)
        self.verticalScrollBar().setSingleStep(CELL.height() // 3)

    def paintEvent(self, event):
        super().paintEvent(event)
        self.model().ask()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.play.emit()
        else:
            super().keyPressEvent(event)


class LibraryView(QDialog):
    def __init__(self, editor):
        super().__init__(editor)
        self.editor, self.settings = editor, editor._settings
        self.setWindowTitle("作った動画  |  MovieMaker")
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(980, 620)
        keep_inside(self)
        self.entries, self.task, self._lookers, self._undo, self._playing, self._history, self._unread = [], None, [], [], None, [], []
        self._doing = ""  # 裏で動かしている処理の名前
        self._back = None  # 元に戻している間の、戻した動画の場所。続けて押した分も、1 つの知らせにまとめる
        self._notes = ""  # 元に戻している間の、名前のほかに伝えること
        self._queued = 0  # 元に戻している間に、続けて押された回数
        self._came = set()  # 戻したばかりで、見える所に出す動画
        self._reused = set()  # 「指示を再利用」で欄に戻した文
        self._finished, self._ending = False, None  # 閉じたあとか、動いている処理の結果を受け取る関数
        self._style()
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)
        self.tabs.addTab(self._movies_page(), "作った動画")
        self.cleanup = CleanupPage(self._cleanup_places, self._working, self.ask, self)
        self.cleanup.changed.connect(self._cleaned)
        self.tabs.addTab(self.cleanup, "片付け")
        self._choose()

    def _style(self):
        """配色に合わせる。配色を替えたときにも呼ばれる（Editor._change_theme）。"""
        palette = self.editor.palette()
        text, back = palette.color(QPalette.ColorRole.WindowText), palette.color(QPalette.ColorRole.Window)
        light = back.lightness() > 150
        field, line = (back.lighter(104), back.darker(125)) if light else (back.darker(135), back.lighter(190))
        chosen = back.darker(112) if light else back.lighter(210)
        self.setStyleSheet(VIEW_STYLE % (field.name(), line.name(), line.name(), chosen.name(), text.name(), text.name(), line.name(), line.name()))

    def _movies_page(self):
        page = QWidget()
        rows = QVBoxLayout(page)
        rows.setContentsMargins(8, 8, 8, 0)
        rows.setSpacing(6)
        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("指示の文か、ファイルの名前で絞り込む")
        self.search.setAccessibleName("絞り込みの文")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.refresh)
        self.order = Choice()
        self.order.setAccessibleName("並び順")
        self.order.addItems(["新しい順", "大きい順"])
        self.order.setCurrentIndex(self.settings.value("library/order", 0, type=int))
        self.order.currentIndexChanged.connect(lambda index: (self.settings.setValue("library/order", index), self.refresh()))
        self.every = QPushButton("全部選ぶ")
        self.every.setAutoDefault(False)
        top.addWidget(self.search, 1)
        top.addWidget(self.order)
        top.addWidget(self.every)
        rows.addLayout(top)
        self.thumbnails = Thumbnails(self)
        self.model = Movies(self.thumbnails, self)
        self.view = MovieList()
        self.view.setModel(self.model)
        self.view.setItemDelegate(Card(self.view, self.maker))
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._menu)
        self.view.doubleClicked.connect(lambda _index: self.play())
        self.view.play.connect(self.play)
        self.view.selectionModel().selectionChanged.connect(self._choose)
        self.every.clicked.connect(self._select_all)
        self.empty = QLabel(objectName="muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.view)
        self.pages.addWidget(self.empty)
        rows.addWidget(self.pages, 1)
        self.detail = Reading("選んだ動画の説明")  # 高さが変わらないので、選んでも、格子が上下に動かない
        rows.addWidget(self.detail)
        self.bar = QFrame(objectName="undoBar")
        line = QHBoxLayout(self.bar)
        line.setContentsMargins(10, 4, 4, 4)
        self.said = QLabel()
        self.said.setWordWrap(True)
        self.said.setTextFormat(Qt.TextFormat.PlainText)
        self.undo_button = QPushButton("元に戻す")
        self.undo_button.setAutoDefault(False)
        self.trash_button = QPushButton("ごみ箱を開く")
        self.trash_button.setAutoDefault(False)
        line.addWidget(self.said, 1)
        line.addWidget(self.undo_button)
        line.addWidget(self.trash_button)
        self.bar.hide()
        rows.addWidget(self.bar)
        self.actions_of = {}
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        for name, shortcut, call, tip in (
            ("再生", None, self.play, "選んだ動画を再生します（ダブルクリックか Enter でも再生します）。"),
            ("動画編集で開く", None, self.edit, "選んだ動画を、並べた順に動画編集へ入れます。"),
            ("指示を再利用", None, self.reuse, "作ったときの指示を入力欄に戻します。もう一度作るか、書き換えて別の案を作れます。"),
            ("保存先を開く", None, self.open_folder, "動画のあるフォルダーを開きます。"),
            ("名前を変える", "F2", self.rename, "ファイルの名前を変えます（F2）。"),
            ("削除", "Delete", self.delete, "ごみ箱へ移します（Delete）。あとで元に戻せます。"),
        ):
            action = QAction(name, self)
            if shortcut:
                action.setShortcut(QKeySequence(shortcut))
                action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)  # 絞り込みの欄で文字を消すキーと重ねない
            action.setToolTip(tip)
            action.triggered.connect(lambda _=False, call=call: call())
            self.view.addAction(action)
            button = QPushButton(name, objectName={"再生": "export", "削除": "delete"}.get(name, ""))
            button.setAutoDefault(False)
            button.setToolTip(tip)
            button.clicked.connect(action.trigger)
            action.changed.connect(lambda action=action, button=button: (button.setEnabled(action.isEnabled()),
                                                                         button.setToolTip(action.toolTip())))
            if name == "削除":
                buttons.addStretch(1)
            buttons.addWidget(button)
            self.actions_of[name] = action
        rows.addLayout(buttons)
        self.undo_action = QAction("元に戻す", self, shortcut=QKeySequence.StandardKey.Undo)
        self.undo_action.setEnabled(False)
        self.undo_action.setAutoRepeat(False)  # キーを押し続けただけで、前の削除まで全部を戻さない
        self.undo_action.triggered.connect(self.undo)
        self.addAction(self.undo_action)  # 窓のどこにいても効く。文字の欄では、欄が先に受け取り、文字を戻す
        self.undo_button.clicked.connect(self.undo_action.trigger)
        self.trash_button.clicked.connect(self.open_trash)
        return page

    # --- 一覧 ---

    def maker(self, entry):
        """何で作ったか。"""
        if entry["prompt"] == EXPORTED:
            return EXPORTED
        if entry.get("engine") == "story":
            return "短編"
        if entry.get("engine") == "timeline":
            return "絵のコマから書き出し"
        if not entry.get("engine"):
            return "簡易アニメ" if entry["prompt"] else "作り方の記録なし"
        from .desktop import _model_label
        return _model_label(entry["engine"], entry.get("model_path"), entry.get("model_profile"), entry.get("picture"))

    def open(self, tab=0):
        """開くたびに、記録を読み直す。前に開いた位置と大きさは残す。"""
        self._finished = False
        self.thumbnails.resume()
        self.tabs.setCurrentIndex(tab)
        self.load()
        self.show()
        self.raise_()
        self.activateWindow()
        if tab == 0:
            self.view.setFocus()

    def load(self):
        """記録だけで並べ、ファイルの有無と大きさ、記録の無い動画は、裏で調べて足す。"""
        before = {same_name(entry["path"]): entry for entry in self.entries}
        self.entries = library.records(self.settings, self.editor._history_records)
        for entry in self.entries:
            old = before.get(same_name(entry["path"]), {})
            entry.setdefault("made", old.get("made"))
            entry.update(_state=old.get("_state"), _bytes=old.get("_bytes") or entry.get("size_bytes"), _seconds=old.get("_seconds"))
        self.refresh()
        self._look()

    def _look(self):
        if self._finished:
            return
        for old in self._lookers:
            old.requestInterruption()
        places, paths = library.folders(self.settings), [entry["path"] for entry in self.entries]

        def look(task):
            away, states = set(), {}
            for path in paths:
                task.check()
                states[path] = state_of(path, away)
            return states, library.discover(places, paths, task.check)
        looker = Task(look, self)
        self._lookers.append(looker)
        looker.done.connect(self._found)
        looker.finished.connect(lambda: (self._lookers.remove(looker), looker.deleteLater()) if looker in self._lookers else None)
        looker.start()

    def _found(self, answer):
        if answer is None:  # 途中で、新しい調べ方に替わった
            return
        states, more = answer
        for entry in self.entries:
            state, size, made = states.get(entry["path"], (None, None, None))
            entry["_state"] = state or entry.get("_state")
            entry["_bytes"] = size or entry.get("_bytes")
            entry["made"] = entry.get("made") or made
        known = {same_name(entry["path"]) for entry in self.entries}
        for entry in more:
            if same_name(entry["path"]) not in known:
                self.entries.append({**entry, "_state": "ok", "_bytes": entry["size_bytes"]})
        rows = [entry["path"] for entry in self.model.rows]
        kept = {entry["path"] for entry in self.selected()} <= self._came  # 待つ間に選び直していたら、そちらを選んだままにする
        self.refresh()
        if self._came and kept and rows != [entry["path"] for entry in self.model.rows]:  # 見つけた動画が前に入り、戻した動画がずれた
            self._reveal(self._came)
        self._came = set()

    def refresh(self, *_):
        """絞り込みと並び順を当てはめる。選んでいた動画は、選んだままにする。"""
        words = self.search.text().casefold().split()
        def fits(entry):
            text = f"{Path(entry['path']).name} {Movies.prompt(entry)} {self.maker(entry)}".casefold()
            return all(word in text for word in words)
        keys = (lambda e: e.get("made") or 0, lambda e: e.get("_bytes") or 0)
        rows = sorted(filter(fits, self.entries), key=keys[self.order.currentIndex()], reverse=True)
        chosen = {entry["path"] for entry in self.selected()}
        current = self.view.currentIndex().data(PATH)
        place = self.view.verticalScrollBar().value()
        if [e["path"] for e in rows] == [e["path"] for e in self.model.rows]:
            self.model.rows = rows
            self.view.viewport().update()
        else:
            self.model.show(rows)
            self._select(chosen, current)
            self.view.doItemsLayout()
            self.view.verticalScrollBar().setValue(place)
        self.empty.setText(f"「{self.search.text().strip()}」に合う動画はありません。\n絞り込みの文を短くしてください。" if self.entries else
                           "まだ動画がありません。\n最初の画面に作りたい動画を書いて「動画を作る」を押すと、ここに並びます。")
        self.pages.setCurrentIndex(0 if rows else 1)
        self._choose()

    def _select(self, paths, current=None):
        from PySide6.QtCore import QItemSelection, QItemSelectionModel
        rows, chosen = [], QItemSelection()
        for row, entry in enumerate(self.model.rows):
            if entry["path"] == current:
                self.view.selectionModel().setCurrentIndex(self.model.index(row), QItemSelectionModel.SelectionFlag.NoUpdate)
            if entry["path"] in paths:
                rows.append(row)
                chosen.select(self.model.index(row), self.model.index(row))
        self.view.selectionModel().select(chosen, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        return rows

    def _select_all(self):
        if len(self.selected()) == len(self.model.rows):
            self.view.clearSelection()
        else:
            self.view.selectAll()
        self.view.setFocus()

    def selected(self):
        """選んだ動画を、並んでいる順に返す。"""
        rows = sorted(index.row() for index in self.view.selectionModel().selectedIndexes())
        return [self.model.rows[row] for row in rows if row < len(self.model.rows)]

    def _choose(self, *_):
        """選んだ物に合わせて、文と、押せるボタンを替える。押せない理由は、ボタンに置いたときの説明に出す。"""
        chosen = self.selected()
        one = chosen[0] if len(chosen) == 1 else None
        there = [entry for entry in chosen if entry.get("_state") in (None, "ok")]
        busy = self.task is not None
        total = sum(entry.get("_bytes") or 0 for entry in chosen or self.model.rows)
        if one:
            path = Path(one["path"])
            state = {"gone": "\nファイルが、もうありません。「削除」を押すと、一覧から外れます。",
                     "away": "\n保存先のフォルダーが見つかりません。外したドライブなら、つなぐと使えます。"}.get(one.get("_state"), "")
            words = "  ·  ".join(filter(None, (path.name, self.maker(one), length_text(one.get("_seconds") or one.get("seconds")), str(path.parent))))
            self.detail.setText(f"{words}{state}\n{Movies.prompt(one)}".strip())
        elif chosen:
            self.detail.setText(f"{len(chosen)} 本を選んでいます  ·  {gigabytes(total)}")
        else:
            count = len(self.model.rows)
            self.detail.setText(f"{count} 本  ·  {gigabytes(total)}\nCtrl か Shift を押しながら選ぶと、まとめて選べます。" if count else "")
        self.every.setText("選択を外す" if chosen and len(chosen) == len(self.model.rows) else "全部選ぶ")
        self.every.setEnabled(bool(self.model.rows))
        self._allow("再生", one and there and self._playing is None)
        self._allow("動画編集で開く", there and not busy, "" if there else "ファイルが見つかりません。")
        reusable = bool(one) and bool(Movies.prompt(one)) and one.get("engine") != "story"
        self._allow("指示を再利用", reusable and not self.editor._instruction_job,
                    "" if reusable or not one else "この動画には、作ったときの指示の記録がありません。" if one.get("engine") != "story" else
                    "短編は、「短編をつくる」で脚本を開くと、続きを作れます。")
        self._allow("保存先を開く", one)
        film = bool(one) and one.get("engine") == "story"
        self._allow("名前を変える", one and there and not film and not busy,
                    "短編の完成動画は、短編の画面が名前で見つけるため、名前を変えられません。" if film else "")
        self._allow("削除", chosen and not busy, self._doing if busy else "")
        self._allow_undo()

    def _allow_undo(self):
        """元に戻している間も、まだ戻せる分があれば、続けて押せるようにする。"""
        self.undo_action.setEnabled(bool(self._undo) and (self.task is None or self._back is not None))

    def _allow(self, name, on, why=""):
        action = self.actions_of[name]
        if not hasattr(action, "tip"):
            action.tip = action.toolTip()
        action.setToolTip(why if why and not on else action.tip)
        action.setEnabled(bool(on))

    def _menu(self, point):
        if not self.view.indexAt(point).isValid():
            return
        menu = QMenu(self)
        for name, action in self.actions_of.items():
            if name == "削除":
                menu.addSeparator()
            menu.addAction(action)
        menu.exec(self.view.viewport().mapToGlobal(point))
        menu.deleteLater()

    # --- 操作 ---

    def play(self):
        chosen = self.selected()
        if len(chosen) != 1 or self._playing is not None:
            return
        path = chosen[0]["path"]
        if not Path(path).is_file():
            self._look()
            self.tell("ファイルが見つかりません。移動か削除をしていないか、ドライブがつながっているかを確かめてください。")
            return
        from .playback import Playback
        dialog = self._playing = Playback(path, self, temporary=False, in_history=True, following="動画編集で開く")
        dialog.finished.connect(lambda code: self._played(code, chosen[0]))
        dialog.open()
        dialog.player.play()
        self._choose()

    def _played(self, code, entry):
        from .playback import Playback
        dialog, self._playing = self._playing, None
        if dialog is not None:
            dialog.player.setSource(QUrl())  # 閉じたあとも開いたままだと、Windows で消せない
            dialog.deleteLater()
        self._choose()
        if code == Playback.NEXT:
            self.edit([entry])

    def edit(self, entries=None):
        paths = [entry["path"] for entry in entries or self.selected() if Path(entry["path"]).is_file()]
        if paths:
            self.editor.open_studio(paths=paths)
            library.remember_open(self.settings)
            self.load()

    def reuse(self):
        chosen = self.selected()
        if len(chosen) != 1:
            return
        editor, entry = self.editor, chosen[0]
        tab = entry.get("engine") in (None, "", "simple", "turbo", "wan14", "wan")
        field = editor.instructions.prompt if tab else editor.chat.input
        draft, plain = field.toPlainText().strip(), lambda text: " ".join(text.split())
        # このアプリが戻しただけの文と、作った記録のある指示は、書きかけではない。欄の文は、作り終えたあとも残る
        kept = {plain(entry["prompt"]), *self._reused, *(plain(each["prompt"]) for each in self.entries)}
        if draft and plain(draft) not in kept and not self.ask(
                "書きかけの文があります", f"入力欄に、書きかけの文があります。作ったときの指示に置き換えますか。\n\n「{draft[:120]}{'…' if draft[120:] else ''}」",
                "置き換える"):
            self.tell("入力欄の文を残しました。指示は戻していません。")
            return
        self._reused.add(plain(entry["prompt"]))
        self.close()
        said = editor.reuse_request(entry)
        editor.statusBar().showMessage(said)

    def open_folder(self):
        chosen = self.selected()
        if len(chosen) != 1:
            return
        path = Path(chosen[0]["path"])
        if os.name == "nt" and path.is_file() and QProcess.startDetached("explorer.exe", [f"/select,{path}"])[0]:
            return  # 動画を選んだ状態で開く
        folder = existing_folder(path.parent)
        if folder is None or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.tell("保存先のフォルダーを開けませんでした。ドライブがつながっているかを確かめてください。")

    def _made(self):
        """作った記録のある動画の場所。ここに無い物は消せない。"""
        return [entry["path"] for entry in self.entries]

    def rename(self):
        chosen = self.selected()
        if len(chosen) != 1 or self.task is not None:
            return
        entry, path = chosen[0], chosen[0]["path"]
        if same_name(path) in {same_name(each) for each in self._locked()}:
            self.tell("作成か書き出しに使っている途中です。終わってから、名前を変えてください。")
            return
        text, note = Path(path).stem, ""
        while True:
            text, ok = QInputDialog.getText(self, "名前を変える", note + "新しい名前", text=text)
            if not ok:
                return
            try:
                library.new_name(path, text)
                break
            except ValueError as exc:
                note = f"{exc}\n"
        places, made = library.folders(self.settings), self._made()

        def change(_task):
            try:
                return str(library.rename(path, text, made))
            except (ValueError, OSError) as exc:
                return exc

        def looked(used):
            if used is None:
                self.tell("名前の変更をやめました。")
            elif used and not self.ask("ほかの編集が使っています", self._used_text(used) + "\n名前を変えると、その編集で動画を選び直すことになります。",
                                       "名前を変える"):
                self.tell("名前の変更をやめました。")
            else:
                self._run(change, lambda target: self._renamed(entry, target), "名前を変えています…")
        self._run(lambda task: library.uses([path], places, task.check), looked, "使っている編集が無いかを確かめています…")

    def _renamed(self, entry, target):
        if not isinstance(target, str):
            self.tell(str(target or "名前を変えられませんでした。"))
            return
        path = entry["path"]
        self.model.forget(path)
        library.forget(self.settings, path)
        kept = {key: value for key, value in entry.items() if not key.startswith("_")}
        library.record(self.settings, {**kept, "path": target})
        history = [{**each, "path": target} if same_name(each["path"]) == same_name(path) else each for each in self.editor._history_records]
        self.editor.library_changed(history, {path: target})
        self.load()
        self._select({target}, target)
        self.tell(f"名前を「{Path(target).name}」に変えました。")

    def _locked(self):
        """作成・書き出し・再生に使っている途中のファイル。"""
        found = []
        job = self.editor._instruction_job
        request = getattr(job, "request", None)
        if job is not None and request is not None:
            found += [getattr(request, name, None) for name in ("destination", "source", "reference")]
        job = self.editor.job
        if job is not None:
            found += [getattr(job, "destination", None)]
        for dialog in (self._playing, self.editor._preview_dialog):
            if dialog is not None:
                found.append(str(dialog.source))
        return [str(each) for each in found if isinstance(each, (str, Path)) and str(each)]

    def _working(self):
        """片付けを待ってもらう理由。作業用のファイルとモデルを、使っている途中で消さないため。"""
        if self.editor._instruction_job is not None:
            return "動画の作成が終わってから、片付けられます。"
        if self.editor.job is not None:
            return "動画の書き出しが終わってから、片付けられます。"
        return ""

    @staticmethod
    def _used_text(used):
        lines = []
        for path, documents in list(used.items())[:6]:
            names = "、".join(f"「{Path(each).name}」" for each in documents[:3]) + (f" ほか {len(documents) - 3} 件" if len(documents) > 3 else "")
            lines.append(f"・{Path(path).name}  →  {names}")
        if len(used) > 6:
            lines.append(f"・ほか {len(used) - 6} 本")
        return "次の動画を、保存した編集か短編が使っています。\n\n" + "\n".join(lines) + "\n"

    def delete(self):
        """ごみ箱へ移す。戻せるので確かめない。聞くのは、ほかの編集が使っているときと、ごみ箱を使えないときだけ。"""
        chosen = [dict(entry) for entry in self.selected()]
        if not chosen or self.task is not None:
            return
        places, self._history = library.folders(self.settings), []

        def look(task):
            away = set()
            states, unread = {entry["path"]: state_of(entry["path"], away) for entry in chosen}, []
            used = library.uses([path for path, state in states.items() if state[0] == "ok"], places, task.check, unread)
            return states, used, unread
        self._run(look, lambda answer: self._looked(chosen, answer), "使っている編集が無いかを確かめています…")

    def _looked(self, chosen, answer):
        if answer is None:
            self.tell("削除をやめました。何も消していません。")
            return
        states, used, unread = answer
        sizes, states = {path: state[1] for path, state in states.items()}, {path: state[0] for path, state in states.items()}
        if used and not self.ask("ほかの編集が使っています", self._used_text(used) + "\n削除すると、その編集で動画を選び直すことになります。",
                                 "ごみ箱へ移す"):
            self.tell("削除をやめました。何も消していません。")
            return
        there = [entry for entry in chosen if states[entry["path"]] == "ok"]
        other = [entry for entry in there if entry.get("size_bytes") and entry["size_bytes"] != sizes[entry["path"]]]
        if other:
            names = "\n".join(f"・{Path(each['path']).name}" for each in other[:8]) + (f"\n・ほか {len(other) - 8} 本" if len(other) > 8 else "")
            if not self.ask("作ったときと違う動画です", "次の動画は、記録した大きさと違います。同じ名前の別の動画に替わったか、"
                            f"ほかのアプリで直した物です。\n\n{names}\n", "ごみ箱へ移す"):
                self.tell("削除をやめました。何も消していません。")
                return
            for entry in other:
                entry["size_bytes"] = sizes[entry["path"]]  # いま見て、消すと決めた物。このあとで替わった物は、消さない
        self._unread = unread
        lost = [entry for entry in chosen if states[entry["path"]] != "ok"]
        self._discard(there, lost, away=sum(states[entry["path"]] == "away" for entry in lost))

    def _discard(self, entries, lost=(), away=0, forever=False, before=()):
        """before は、ごみ箱を使えないと分かる前に、ごみ箱へ移し終えた物。"""
        made, locked, keep = self._made(), self._locked(), [self.settings.value(library.LAST_STORY, "", type=str)]
        self._run(lambda task: library.discard(entries, made, keep=keep, locked=locked, forever=forever, tell=task.told.emit),
                  lambda results: self._discarded(results, lost, away, forever, before), "ごみ箱へ移しています…",
                  lambda number: self.said.setText(f"{'消' if forever else 'ごみ箱へ移'}しています…  {number + 1} / {len(entries)}"))

    def _discarded(self, results, lost, away, forever, before):
        if results is None:  # 1 本ごとの失敗は結果に入る。ここに来るのは、思わぬ理由で止まったときだけ
            self._look()
            self.tell("削除の途中で止まりました。一覧を調べ直しています。消えた動画は、ごみ箱にあります。", trash=True)
            return
        gone = [each for each in results if each.moved]
        away_now = [each.entry for each in results if isinstance(each.error, disposal.Gone)]
        self._drop([each.entry for each in gone] + list(lost) + away_now)
        stuck = [each for each in results if isinstance(each.error, disposal.NoTrash)]
        if stuck:
            names = "\n".join(f"・{Path(each.entry['path']).name}" for each in stuck[:8]) + (
                f"\n・ほか {len(stuck) - 8} 本" if len(stuck) > 8 else "")
            if self.ask("ごみ箱を使えません", "次の動画は、ごみ箱を使えない場所（ネットワークや USB メモリーなど）にあります。\n"
                        f"削除すると、完全に消えて、元には戻せません。\n\n{names}", "完全に消す"):
                self._discard([each.entry for each in stuck], lost, away, forever=True, before=(*before, *gone))
                return
        failed = [each for each in results if each.error is not None and not isinstance(each.error, (disposal.Gone, disposal.NoTrash))]
        trashed = [*before, *(() if forever else gone)]
        said = []
        if trashed:
            said.append(f"{len(trashed)} 本をごみ箱へ移しました。")
        if forever and gone:
            said.append(f"{len(gone)} 本を完全に消しました。")
        if listed := len(lost) + len(away_now):
            said.append(f"ファイルの見つからない {listed} 本を、一覧から外しました。"
                        + ("保存先のドライブにあるファイルは、消していません。" if away else ""))
        if stuck:
            said.append(f"{len(stuck)} 本は、消していません。")
        if failed:
            said.append(f"{len(failed)} 本は消せませんでした。{Path(failed[0].entry['path']).name}: {failed[0].error}")
        if trashed and self._unread:
            said.append(f"「{Path(self._unread[0]).name}」を読めないため、その編集が使っているかは確かめていません。")
        if trashed or listed:
            self._undo.append(Deleted(trashed, [*lost, *away_now], self._history))
            self.cleanup.tidied = False
        self.tell("".join(said), latest=bool(trashed or listed), trash=bool(trashed) and not all(each.moved[0].kept for each in trashed))

    def _drop(self, entries):
        """一覧と記録から外す。"""
        names = {same_name(entry["path"]) for entry in entries}
        if not names:
            return
        for entry in entries:
            library.forget(self.settings, entry["path"])
            self.model.forget(entry["path"])
        row = min((i for i, each in enumerate(self.model.rows) if same_name(each["path"]) in names), default=0)
        self.entries = [each for each in self.entries if same_name(each["path"]) not in names]
        self._history += [each for each in self.editor._history_records if same_name(each["path"]) in names]
        self.editor.library_changed([each for each in self.editor._history_records if same_name(each["path"]) not in names],
                                    {entry["path"]: "" for entry in entries})
        self.refresh()
        if self.model.rows:  # 続けてキーで操作できるように、消した所の隣へ移る
            self.view.setCurrentIndex(self.model.index(min(row, len(self.model.rows) - 1)))
            self.view.clearSelection()

    def undo(self):
        """いちばん新しい削除を戻す。続けて押すと、その前の削除を戻す。戻している途中で押した分も、数えておいて順に戻す。"""
        if not self._undo:
            return
        if self._back is not None:
            self._queued = min(self._queued + 1, len(self._undo) - 1)
            return
        if self.task is not None:
            return
        if self.tabs.currentIndex() == 1 and self.cleanup.tidied:  # 片付けた物を戻すつもりで押した。関係の無い動画を戻さない
            self.cleanup.say("「片付け」で消した物は、ここでは元に戻せません。ごみ箱へ移した素材は、ごみ箱から戻せます。"
                             "前に削除した動画は、「作った動画」を開くと戻せます。")
            return
        self.tabs.setCurrentIndex(0)  # 「片付け」で押したときも、戻った動画と結果が見えるように
        self._back, self._notes = [], ""
        self._undo_last()

    def _undo_last(self):
        last = self._undo[-1]

        def back(_task):
            answers = []
            for each in last.trashed:
                try:
                    library.bring_back(each)
                    answers.append(None)
                except (disposal.Refused, OSError) as exc:
                    answers.append(exc)
            return answers
        self._run(back, lambda answers: self._restored(last, answers or [disposal.Refused("途中で止まりました。")] * len(last.trashed)),
                  "元に戻しています…")

    def _restored(self, last, answers):
        trashed, kept = last.trashed, []
        lost = []
        for entry in last.lost:  # ファイルは戻らないので、同じ場所に今ある、別の動画の記録を上書きしない
            (kept if self._taken(entry) else lost).append(entry)
        back = [each.entry for each, error in zip(trashed, answers) if error is None]
        failed = [(each, error) for each, error in zip(trashed, answers) if error is not None]
        for entry in [*back, *lost]:
            library.restore(self.settings, {key: value for key, value in entry.items() if not key.startswith("_")})
        names = {same_name(entry["path"]) for entry in [*back, *lost]}
        from .desktop import merge_history
        self.editor.library_changed(merge_history(self.editor._history_records,
                                                  [each for each in last.history if same_name(each["path"]) in names]), {})
        self._undo.remove(last)
        if failed:
            self._keep_trying(last, failed)
        self._back += [entry["path"] for entry in [*back, *lost]]
        self.load()
        came = self._back
        hidden = set(came) - {entry["path"] for entry in self.model.rows}
        if hidden:
            self.search.clear()
        self._came = set(came)
        self._reveal(self._came)
        QTimer.singleShot(0, self, lambda: self._reveal(set(came)))  # 知らせの行が出て、一覧の高さが変わったあとに、もう一度合わせる
        if hidden:
            self._notes += "見えるように、絞り込みを外しました。"
        if kept:
            self._notes += f"{named([entry['path'] for entry in kept])}は、同じ場所に別の動画があるため、一覧に戻していません。"
        text = (f"{named(came)}を元に戻しました。" if came else "") + self._notes
        if failed:
            lost_place = [each for each, _ in failed if not each.moved[0].kept]
            text += f"{len(failed)} 本は戻せませんでした。" + (
                "「ごみ箱を開く」を押し、動画を右クリックして「元に戻す」を選んでください。そのあとで、もう一度ここの「元に戻す」を押すと、一覧にも戻ります。"
                if lost_place else str(failed[0][1]))
            if self._queued:
                text += "続けて押した分は、まだ戻していません。"
        if self._queued and not failed and self._undo and not self._finished:
            self._queued -= 1
            self._undo_last()
            return
        self._back, self._queued = None, 0
        self.tell(text, latest=bool(failed) and self._undo[-1:] == [last], trash=bool(failed))

    def _taken(self, entry):
        """entry の場所に、いまは別の動画があるか。記録の無い動画は、大きさで見分ける（外したドライブをつなぎ直しただけのことがある）。"""
        if library.recorded(self.settings, entry["path"]):
            return True
        try:
            return bool(entry.get("size_bytes")) and Path(entry["path"]).stat().st_size != entry["size_bytes"]
        except OSError:
            return False

    def _reveal(self, paths):
        """戻した動画を選び、いちばん上の 1 本が見える所まで、一覧を動かす。"""
        rows = self._select(paths)
        if rows:
            self.view.scrollTo(self.model.index(rows[-1]))
            self.view.scrollTo(self.model.index(rows[0]))

    def _keep_trying(self, last, failed):
        """戻せなかった分を残し、もう一度押せるようにする。続けて失敗したら後ろに回し、その前の削除を戻せるようにする。

        ごみ箱を空にして無くなった物は、2 回目で諦める。残すと、戻せない「元に戻す」が出続ける。"""
        last.lost, last.tried = [], last.tried + 1
        again = last.tried % 2 == 0
        last.trashed = [each for each, error in failed if not (again and each.moved[0].kept and isinstance(error, disposal.Gone))]
        if last.trashed:
            self._undo.insert(0 if again else len(self._undo), last)

    def open_trash(self):
        done = QProcess.startDetached("explorer.exe", ["shell:RecycleBinFolder"])[0] if os.name == "nt" else \
            QDesktopServices.openUrl(QUrl("trash:///"))
        if not done:
            self.tell("ごみ箱を開けませんでした。デスクトップの「ごみ箱」をダブルクリックしてください。")

    # --- 知らせと、裏の処理 ---

    def _run(self, work, done, text, told=None):
        if self._finished:
            return
        self.undo_button.hide()
        self.trash_button.hide()
        self._doing = text.rstrip("…") + "。"
        task = self.task = Task(work, self)

        def finished(answer):
            if self._ending is not finished:  # アプリを閉じるときに、先に受け取った
                return
            self.task = self._ending = None
            self.bar.hide()
            done(answer)
            self._choose()
        self._ending = finished
        task.done.connect(finished)
        if told:
            task.told.connect(told)
        task.finished.connect(task.deleteLater)
        self.said.setText(text)
        self.bar.show()
        self._choose()
        task.start()

    def tell(self, text, latest=False, trash=False):
        """知らせを出す。戻せる削除が残っている間は、ほかの知らせでも「元に戻す」を出す。latest は、この知らせが、その削除の物か。"""
        self.said.setText(breakable(text))
        self._allow_undo()
        self.undo_button.setText("元に戻す" if latest else "前の削除を元に戻す")
        self.undo_button.setToolTip(self._undo_tip())
        self.undo_button.setVisible(bool(self._undo))
        self.trash_button.setVisible(trash)
        self.bar.setVisible(bool(text))

    def _undo_tip(self):
        if not self._undo:
            return ""
        entries = [*(each.entry for each in self._undo[-1].trashed), *self._undo[-1].lost]
        return f"「{Path(entries[0]['path']).name}」{f'など {len(entries)} 本' if entries[1:] else ''}を、元に戻します（Ctrl + Z）。"

    def ask(self, title, text, yes):
        """戻せないことか、ほかに響くことだけを聞く。初めに選ばれているのは、やめる方。"""
        if self._finished:  # アプリを閉じている途中は、聞かずにやめる
            return False
        box = QMessageBox(QMessageBox.Icon.Warning, title, breakable(text), QMessageBox.StandardButton.NoButton, self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        agree = box.addButton(yes, QMessageBox.ButtonRole.DestructiveRole)
        stop = box.addButton("やめる", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(stop)
        box.setEscapeButton(stop)
        box.exec()
        chosen = box.clickedButton() is agree
        box.deleteLater()
        return chosen

    def _cleanup_places(self):
        from . import cleanup
        editor = self.editor
        picked = [editor.video_mode.currentData(), self.settings.value("video/nativeSelected", ""), editor._lent]
        using = {editor.video_backend()[0], editor._default_model, *(editor._engine_of(each) for each in picked)}
        return cleanup.places(self.settings, self.entries, using=filter(None, using),
                              model_paths=[editor.video_folders[each][1] for each in picked if each in editor.video_folders])

    def _cleaned(self):
        self.editor.forget_lost_models()
        self.editor._setup_changed()  # モデルと部品の有無で決まる案内を、書き直す
        self._look()

    def finish(self):
        """アプリを閉じる前に、裏の処理を終わらせる。消している途中の 1 つは、終わるまで待ち、結果を記録に残す。"""
        self._finished = True
        self.close()
        self.cleanup.finish()
        self.thumbnails.stop()
        for task in filter(None, (self.task, *self._lookers)):
            task.requestInterruption()
            task.wait()
        if self._ending is not None:
            self._ending(self.task.answer)
        self.task, self._lookers = None, []

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            return  # 絞り込みの欄で Enter を押しても、窓を閉じたり、何かを消したりしない
        super().keyPressEvent(event)
