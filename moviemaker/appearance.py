"""編集画面の配色と操作項目の並び。"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QPushButton, QVBoxLayout)

from .window_fit import keep_inside

# 背景、入力欄、ボタン、境界、文字、補助文字、アクセント、アクセント上の文字
THEMES = {
    "標準": None,
    "ナイト": ("191a1e", "101114", "292b30", "505158", "fafafa", "bbbdc5", "ff8945", "231408"),
    "ペーパー": ("faf9f5", "ffffff", "efece6", "beb9b1", "222225", "565452", "b83218", "ffffff"),
    "ソウルレッド": ("210e14", "13080b", "45141f", "904054", "fff4f6", "edbdca", "ff6273", "260609"),
    "ネオン": ("140d30", "08051d", "291954", "6849ac", "f6f1ff", "c7bdfc", "42ecff", "100928"),
    "スチームパンク": ("302114", "1d120b", "51331a", "976937", "fff1d6", "e7c593", "ffca62", "281501"),
    "フォレスト": ("10281e", "071b13", "204831", "427758", "f0ffeb", "b8d9c0", "b8ef77", "112410"),
    "レトロ": ("f5ead0", "fffaf0", "e9daba", "b59d74", "28251d", "59503c", "126c66", "ffffff"),
}


# 標準の配色のアクセント（desktop.py の STYLE の「書き出し」ボタンと同じ色）
STANDARD_ACCENT = "#60e1c9"


def apply_link_color(app, theme):
    """文中のリンク（配布元の利用条件など）を配色のアクセントで描く。

    Qt の既定のリンク色は濃い青で、暗い背景の上ではほとんど読めない。
    リンクの色はスタイルシートでは変わらないため、アプリのパレットで合わせる。
    """
    colors = THEMES.get(theme)
    color = QColor("#" + colors[6] if colors else STANDARD_ACCENT)
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Link, color)
    palette.setColor(QPalette.ColorRole.LinkVisited, color)
    app.setPalette(palette)


def stylesheet(base, theme):
    colors = THEMES.get(theme)
    if not colors:
        return base
    bg, field, button, line, text, muted, accent, ink = ["#" + c for c in colors]
    return base + f"""
    QWidget {{ background:{bg}; color:{text}; }}
    QMenuBar, QToolBar, QMenu, QDockWidget::title, QStatusBar, QTabBar::tab,
    QPushButton, QToolButton, QComboBox, QSpinBox, QDoubleSpinBox {{
        background:{button}; color:{text}; border-color:{line};
    }}
    QTabWidget::pane {{ border-color:{line}; }}
    QMainWindow::separator {{ background:{line}; }}
    QLabel#preview, QTextBrowser#messages, QPlainTextEdit#composer, QListWidget, QPlainTextEdit#instruction, QLineEdit {{
        background:{field}; color:{text}; border-color:{line};
        selection-background-color:{accent}; selection-color:{ink};
    }}
    QLabel#muted, QLabel#meta, QPushButton:disabled, QPushButton#export:disabled,
    QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
        color:{muted}; background:{bg}; border-color:{line};
    }}
    QLabel#eyebrow {{ color:{accent}; }}
    QTabBar::tab:selected, QListWidget::item:selected, QMenu::item:selected,
    QMenuBar::item:selected, QPushButton#export, QPushButton:hover:enabled,
    QToolButton:hover, QMainWindow::separator:hover {{
        background:{accent}; color:{ink}; border-color:{accent};
    }}
    QPushButton#export:hover:enabled {{ background:{field}; color:{accent}; border-color:{accent}; }}
    QPlainTextEdit#instruction:focus, QPushButton:focus, QComboBox:focus,
    QSpinBox:focus, QDoubleSpinBox:focus {{ border-color:{accent}; }}
    """


class ActionOrder:
    """同じ QAction を使う他のメニューやショートカットは変更しない。"""

    def __init__(self, widget, settings, key):
        self.widget = widget
        self.settings = settings
        self.key = key
        self.actions = {a.text() or "区切り線": a for a in widget.actions()}
        order = settings.value(key + "/order", [], type=list)
        self.order = list(dict.fromkeys([k for k in order if k in self.actions] + list(self.actions)))
        self.hidden = set(settings.value(key + "/hidden", [], type=list))
        self.apply()

    def apply(self):
        for action in self.actions.values():
            self.widget.removeAction(action)
        for name in self.order:
            if name not in self.hidden:
                self.widget.addAction(self.actions[name])

    def edit(self, parent):
        dialog = QDialog(parent)
        keep_inside(dialog)
        dialog.setWindowTitle("表示と並び順")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("表示する項目にチェックを入れ、ドラッグで並べ替えます。"))
        items = QListWidget()
        items.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        layout.addWidget(items)

        def fill(order, hidden):
            items.clear()
            for name in order:
                item = QListWidgetItem(name, items)
                item.setCheckState(Qt.CheckState.Unchecked if name in hidden else Qt.CheckState.Checked)
            items.setCurrentRow(0)

        fill(self.order, self.hidden)
        row = QHBoxLayout()
        for title, delta in (("上へ", -1), ("下へ", 1)):
            button = QPushButton(title)
            button.clicked.connect(lambda checked=False, step=delta: items.model().moveRow(
                items.rootIndex(), items.currentRow(), items.rootIndex(),
                items.currentRow() + (2 if step > 0 else -1)))
            row.addWidget(button)
        reset = QPushButton("標準に戻す")
        reset.clicked.connect(lambda: fill(self.actions, set()))
        row.addWidget(reset)
        layout.addLayout(row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec():
            rows = [items.item(i) for i in range(items.count())]
            self.order = [item.text() for item in rows]
            self.hidden = {item.text() for item in rows if item.checkState() == Qt.CheckState.Unchecked}
            self.settings.setValue(self.key + "/order", self.order)
            self.settings.setValue(self.key + "/hidden", sorted(self.hidden))
            self.apply()
