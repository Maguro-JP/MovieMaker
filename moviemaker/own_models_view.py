"""「持っているモデルを使う」の画面。要るファイルの一覧と、この PC のどこにあるかを見せ、自分でダウンロードした物を足してもらう。"""
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QListWidget, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout)

from . import own_models, video_model_store as store
from .model_download_view import maximum_download, renewed
from .window_fit import keep_inside

HAVE, FOUND, LACK = "取得済み", "候補あり（未照合）", "ありません"
OWN = "使用する手元の重み"


class Scan(QThread):
    refusal = ""

    def __init__(self, parent, model, cache):
        super().__init__(parent)
        self.model, self.cache = model, cache

    def run(self):
        own_models.scan(stop=self.isInterruptionRequested)
        try:
            if not self.isInterruptionRequested() and self.model and self.cache:
                own_models.adopt(self.model, self.cache)
        except (OSError, store.ModelStoreError) as exc:
            self.refusal = str(exc)


class OwnModelsView(QDialog):
    def __init__(self, parent, profile, cache):
        super().__init__(parent)
        self.setWindowTitle("持っているモデルを使う  |  MovieMaker")
        self.resize(780, 560)
        keep_inside(self)
        self.profile, self.cache, self.job = profile, cache, None
        self.setAcceptDrops(True)
        root = QVBoxLayout(self)
        root.addWidget(QLabel(profile.title, objectName="heading"))
        hint = QLabel("ComfyUI、Stable Diffusion web UI、LM Studio などの置き場は、自動で探します。見つかった物は、元の場所に残したまま使います。\n"
                      "ほかの場所に置いた物は、下のボタンで選ぶか、この窓にドラッグしてください。名前は違っていてもかまいません。")
        hint.setWordWrap(True)
        root.addWidget(hint)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(("要るファイル", "大きさ", "状態"))
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.cellDoubleClicked.connect(self.open_page)
        root.addWidget(self.table, 1)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(self.summary)
        self.added_label = QLabel("足した場所")
        root.addWidget(self.added_label)
        self.places = QListWidget()
        self.places.setMaximumHeight(76)
        self.places.currentRowChanged.connect(self.refresh_buttons)
        root.addWidget(self.places)
        row = QHBoxLayout()

        def button(text, tip, act, name=""):
            made = QPushButton(text, objectName=name)
            made.setToolTip(tip)
            made.clicked.connect(act)
            row.addWidget(made)
            return made
        self.pick_files = button("ファイルを選ぶ…", "自分でダウンロードしたモデルのファイルを選びます。いくつでも選べます。", self.choose_files, "export")
        self.pick_folder = button("ディレクトリを選ぶ…", "モデルを置いているディレクトリを選びます。中のファイルも探します。", self.choose_folder)
        self.page = button("配布元を開く", "選んだ行のファイルを、ブラウザでダウンロードできるページを開きます。", self.open_page)
        self.take_out = button("足した場所を外す", "選んだ場所を、探す先から外します。ファイルは消しません。", self.remove)
        row.addStretch()
        self.close_button = button("閉じる", "前の画面に戻ります。足りない分は「ダウンロード」で取得できます。", self.accept)
        root.addLayout(row)
        self.show_state()
        self.search()

    def search(self):
        """探し直す。大きいドライブでは数秒かかるので、画面の外で行う。"""
        if self.job is not None:
            return
        own_models.enable()
        self.summary.setText("この PC の中を探しています…")
        self.job = Scan(self, self.profile.forms, self.cache)
        self.job.finished.connect(self.searched)
        self.job.start()
        self.refresh_buttons()

    def searched(self):
        refusal = self.job.refusal
        self.job.deleteLater()
        self.job = None
        if self.cache:
            self.profile = renewed(self.profile, self.cache)
        self.show_state()
        if refusal:
            self.summary.setText(refusal)

    def state_of(self, item, found):
        root = self.profile.snapshot_root(self.cache) if self.cache else None
        if root is not None and store.files_present(root, (item,)):
            return HAVE
        return FOUND if item in found else LACK

    def show_state(self):
        files = sorted(self.profile.files, key=lambda item: -item.size)
        found = own_models.usable(files)
        mine = self.profile.forms.own(self.profile.snapshot_root(self.cache)) if self.profile.forms and self.cache else {}
        self.table.setRowCount(len(files) + len(mine))
        left = uncertain = 0
        for row, item in enumerate(files):
            state = self.state_of(item, found)
            left += item.size if state == LACK else 0
            uncertain += item.size if state == FOUND else 0
            name = getattr(item, "name", "") or item.path
            for column, text in enumerate((name.rsplit("/", 1)[-1], store.partial_size_text(item.size), state)):
                cell = QTableWidgetItem(text)
                cell.setToolTip(name)
                cell.setData(Qt.ItemDataRole.UserRole, item)
                self.table.setItem(row, column, cell)
        for row, path in enumerate(mine.values(), len(files)):  # 大きさも名前も違うが、同じモデルとして読める物
            for column, text in enumerate((Path(path).name, store.partial_size_text(Path(path).stat().st_size), OWN)):
                cell = QTableWidgetItem(text)
                cell.setToolTip(str(path))
                self.table.setItem(row, column, cell)
        if files and self.table.currentRow() < 0:
            self.table.setCurrentCell(0, 0)
        if uncertain:
            rest = (f"候補は同じ大きさですが、まだ照合していません。候補がすべて一致した場合の不足分は {store.partial_size_text(left)} です。"
                    f"通信量は最大{store.partial_size_text(maximum_download(self.profile))}です。"
                    "「閉じる」のあとの「ダウンロード」で中身を照合し、一致したファイルは通信せずに使います。")
        elif left:
            rest = f"足りない分は、{store.partial_size_text(left)} です。「閉じる」のあとの「ダウンロード」で、その分を取得します。"
        else:
            rest = "保存先に公式ファイルがそろっています（大きさの確認）。「取得済みを確認」で中身を照合できます。"
        self.summary.setText(own_models.summary() + "\n" + rest)
        self.places.clear()
        self.places.addItems([str(path) for path in own_models.added()])
        for widget in (self.added_label, self.places, self.take_out):
            widget.setVisible(self.places.count() > 0)
        self.refresh_buttons()

    def refresh_buttons(self, *_):
        idle = self.job is None
        for widget in (self.pick_files, self.pick_folder):
            widget.setEnabled(idle)
        self.take_out.setEnabled(idle and self.places.currentRow() >= 0)

    def add(self, paths):
        for path in paths:
            own_models.add(path)
        if paths:
            self.search()

    def choose_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "持っているモデルのファイルを選ぶ", "",
                                                "モデル (*.safetensors *.gguf *.bin *.pth *.pt *.onnx *.model *.json);;すべてのファイル (*)")
        self.add(paths)

    def choose_folder(self):
        if folder := QFileDialog.getExistingDirectory(self, "モデルを置いているディレクトリを選ぶ"):
            self.add([folder])

    def remove(self):
        if item := self.places.currentItem():
            own_models.remove(item.text())
            if self.profile.forms:
                self.profile.forms.forget_own(self.cache)
            self.search()

    def open_page(self, *_):
        cell = self.table.item(max(0, self.table.currentRow()), 0)
        item = cell and cell.data(Qt.ItemDataRole.UserRole)
        source = getattr(item, "source", None)
        if source:
            url = f"https://huggingface.co/{source[0]}/blob/{source[1]}/{getattr(item, 'name', '') or item.path}"
        else:
            url = self.profile.terms_url or f"https://huggingface.co/{store.REPOSITORY}/tree/{self.profile.revision}"
        QDesktopServices.openUrl(QUrl(url))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and self.job is None:
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile() and Path(url.toLocalFile()).exists()])
        event.acceptProposedAction()

    def done(self, result):
        if self.job is not None:
            self.job.finished.disconnect(self.searched)
            self.job.requestInterruption()
            self.job.wait()  # 動いているスレッドを、窓と一緒に消さない
            self.job = None
        super().done(result)
