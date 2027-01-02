"""MiniMax H3 のオンライン版を使うための設定の窓と、作る前に料金を見せて確かめる窓。"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QButtonGroup, QCheckBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QRadioButton, QVBoxLayout

from . import kept_key
from . import minimax_cloud as cloud
from .getting_started import accent
from .window_fit import keep_inside

MENU = "MiniMax H3 オンライン版（有料）…"
LEFT = "料金を見て、作るのをやめました。料金はかかっていません。"
ABOUT = ("GPU の無い PC でも、MiniMax H3 の動画を作れます。作るのは MiniMax のサーバーなので、AI の準備も、モデルの取得も要りません。\n"
         "使うには、MiniMax に登録し、お金を入れて、「API Keys」で API キー（アプリから使うための合い言葉）を作ります。料金は、MiniMax から直接請求されます。")
ONLINE = "オンライン版（有料）で作るので、GPU は要りません。作る前に、料金を見せて確かめます。"
SENT = "作るたびに、指示の文と、選んだ資料絵を MiniMax（海外の会社）に送ることと、作った分の料金がかかることを確認しました"


def _dollars(amount):
    return f"${amount:.2f}" if round(amount, 2) == round(amount, 3) else f"${amount:.3f}"


class CloudDialog(QDialog):
    """API キーと質を決める。「この設定で使う」を押すまで、何も変えず、何も送らない。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        keep_inside(self)
        self.setWindowTitle("MiniMax H3 オンライン版")
        self.setMinimumWidth(560)
        form = QVBoxLayout(self)
        form.setSpacing(12)
        about = QLabel(ABOUT)
        about.setWordWrap(True)
        form.addWidget(about)
        link = QLabel(f'<a href="{cloud.SITE}">MiniMax の画面を開く</a>　｜　'
                      f'<a href="{cloud.SITE}/docs/guides/quickstart-preparation">API キーの作り方（英語）</a>　｜　'
                      f'<a href="{cloud.SITE}/docs/pricing/overview">料金の表を開く</a>')
        link.setOpenExternalLinks(True)
        form.addWidget(link)
        title = QLabel("API キー")
        self.key = QLineEdit(kept_key.read(cloud.KEY))
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("作ったキーを貼り付けます")
        self.key.setAccessibleName("API キー")
        title.setBuddy(self.key)
        form.addWidget(title)
        form.addWidget(self.key)
        form.addWidget(QLabel("動画の質"))
        self.choices = QButtonGroup(self)
        chosen = cloud.quality() or next(iter(cloud.QUALITIES))
        for name, (model, _, _) in cloud.QUALITIES.items():
            button = QRadioButton(f"{name}（{model.replace('-', ' ')}）　5 秒で約 {_dollars(cloud.price(name, [5]))}")
            button.setProperty("quality", name)
            button.setChecked(name == chosen)
            self.choices.addButton(button)
            form.addWidget(button)
        when = QLabel(f"料金は {cloud.PRICED} に確かめた目安です。作る前に、毎回、その動画の料金を見せて確かめます。")
        when.setWordWrap(True)
        form.addWidget(when)
        self.consent = QCheckBox("送る物と、料金がかかることを確認しました")
        self.consent.setToolTip(SENT)
        sent = QLabel("作るたびに、指示の文と、選んだ資料絵を MiniMax（海外の会社）に送ります。人に見せられない文や絵は、使わないでください。")
        sent.setWordWrap(True)
        form.addWidget(sent)
        self.consent.setChecked(bool(cloud.quality()))
        form.addWidget(self.consent)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.hide()
        form.addWidget(self.note)
        row = QHBoxLayout()
        self.stop_button = QPushButton("使うのをやめて、キーを消す")
        self.stop_button.setVisible(bool(kept_key.read(cloud.KEY)))
        self.stop_button.clicked.connect(self.stop)
        close = QPushButton("閉じる")
        close.clicked.connect(self.reject)
        self.use_button = QPushButton("この設定で使う")
        self.use_button.clicked.connect(self.use)
        for button in (self.stop_button, close, self.use_button):
            button.setAutoDefault(False)
        self.use_button.setDefault(True)
        accent(self.use_button, True)
        row.addWidget(self.stop_button)
        row.addStretch(1)
        row.addWidget(close)
        row.addWidget(self.use_button)
        form.addLayout(row)
        self.key.textChanged.connect(self._ready)
        self.consent.toggled.connect(self._ready)
        self._ready()
        self.resize(600, form.totalHeightForWidth(600))  # 折り返す文の高さまで入れる。最初の大きさのままだと、上の説明が切れる

    def _ready(self, *_):
        ready = bool(self.key.text().strip()) and self.consent.isChecked()
        self.use_button.setEnabled(ready)
        self.use_button.setToolTip("" if ready else "API キーを貼り付けて、確認の印を付けると押せます。")

    def use(self):
        try:
            lasting = kept_key.keep(cloud.KEY, self.key.text())
        except ValueError as exc:
            self.note.setText(str(exc))
            self.note.show()
            self.key.setFocus()
            return
        cloud.choose(self.choices.checkedButton().property("quality"))
        self.told = (f"{cloud.NAME}を使う設定にしました。「生成モデル」で MiniMax H3 を選ぶと、オンライン版で作ります。"
                     + ("" if lasting else "この PC ではキーを安全に残せないので、次に開いたときは、もう一度入れてください。"))
        self.accept()

    def stop(self):
        kept_key.keep(cloud.KEY, "")
        cloud.choose("")
        self.told = "オンライン版を使うのをやめて、この PC から API キーを消しました。MiniMax の側のキーは、MiniMax の画面で消せます。"
        self.accept()


def ask(parent, lengths):
    """長さの並び lengths の場面を作る料金を見せ、「作る」が押されたら、その分の Budget を返す。やめたら None。"""
    name = cloud.quality()
    lengths = list(lengths)
    budget = cloud.Budget(name, lengths)
    cost = _dollars(cloud.price(name, lengths))
    seconds = sum(map(cloud.charged_seconds, lengths))
    box = QMessageBox(QMessageBox.Icon.Question, "料金の確認",
                      f"この動画を作ると、最大で約 {cost} かかります。", parent=parent)
    box.setInformativeText(f"{cloud.NAME}（{name}）で、{seconds} 秒分を作ります。" +
                           (f"1 場面は {cloud.SHORTEST} 秒分からの料金です。" if min(lengths, default=0) < cloud.SHORTEST else "") +
                           "指示の文と資料絵を MiniMax に送ります。料金は MiniMax から請求されます。頼んだあとに中止しても、料金は戻りません。")
    go = box.addButton(f"約 {cost} で作る", QMessageBox.ButtonRole.AcceptRole)
    stop = box.addButton("やめる", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(stop)
    box.setEscapeButton(stop)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.exec()
    return budget if box.clickedButton() is go else None


def budget_for(parent, engine, lengths):
    """engine で作る前に呼ぶ。（進めてよいか, 作成の処理に渡す Budget）を返す。料金のかからない作り方なら、聞かずに進める。"""
    if engine != "h3" or not cloud.quality() or not lengths:
        return True, None
    budget = ask(parent, lengths)
    return budget is not None, budget
