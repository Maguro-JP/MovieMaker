"""編集を妨げず、モデルの配布元と対応状況を確認できる画面。"""
import atexit
from contextlib import suppress

from PySide6.QtCore import QEvent, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QListWidget, QMessageBox, QPushButton, QVBoxLayout

from .background import Task
from .fields import Choice
from .model_catalog import ENTRIES, TAGS
from . import model_manage, video_model_store as store
from .model_paths import hub_folder, shared_hub_dir
from .model_download_view import ModelDownloadView, wan_profile, fine_profile, ltx_profile, turbo_profile, wan22_diffusers_profile, vace_profile, wan21_diffusers_profile, wan_a14b_profile, wan_i2v_profile, h3_profile, translator_profile
from .video_preflight import describe, inspect_nvidia
from .window_fit import keep_inside


PROFILES = {"wan22-a14b": wan_a14b_profile, "wan22-i2v-a14b": wan_i2v_profile, "minimax-h3": h3_profile, "wan21-diffusers": wan21_diffusers_profile, "wan22-files": wan_profile, "ltx-diffusers": ltx_profile,
            "wan22-diffusers": wan22_diffusers_profile, "vace13-diffusers": vace_profile,
            "sd-turbo": turbo_profile, "fine-picture": fine_profile}
DOWNLOADABLE = set(PROFILES)
NOT_YET = "  ·  アプリ内で取得できます"
ALL = "すべて"


def fetched_mark(entry) -> str:
    """一覧の行に出す、取得の状態。大きさだけを見る（中身は読まない）。

    取得し終えても「取得できます」のままだと、取得が無かったことになったように見え、同じ物をもう一度取得させる。
    """
    if entry.model_id not in PROFILES:
        return ""
    try:
        profile = PROFILES[entry.model_id]()  # 取得済みの部品を探すので、読めない置き場では失敗することがある
        root = profile.snapshot_root(hub_folder())
        if not root.is_dir():  # まだ無いモデルで、ファイルを 1 点ずつ問い合わせない（遅いドライブで長くかかる）
            return NOT_YET
        if store.files_present(root, profile.files):
            return "  ·  取得済み"
        if store.partial_files(root, profile.files) or any(store.files_present(root, (item,)) for item in profile.files):
            return "  ·  途中まで取得済み"
    except (OSError, RuntimeError):
        pass  # 読めない置き場は、取得の画面が伝える
    return NOT_YET


class FetchedCheck(QThread):
    """一覧の全部の、取得の状態を調べる。保存先がネットワークのドライブだと数秒かかるので、画面の外で行う。"""
    found = Signal(object, str)
    measured = Signal(object, object)  # モデルと、使っている大きさ（model_manage.Usage）
    looked = Signal()  # 全部のモデルを調べ終えた
    _running = set()  # 窓が先に閉じても、動いている間は残す（Qt は、動いているスレッドを消すと落ちる）

    def start(self):
        # 終わった物は、次に始めるときに、画面の側で外す。終わりの知らせの中で外すと、まだ動いているスレッドを消すことがある
        self._running.difference_update([job for job in self._running if job.isFinished()])
        self._running.add(self)
        super().start()

    def run(self):
        for entry in ENTRIES:
            if self.isInterruptionRequested():
                return
            self.found.emit(entry, fetched_mark(entry))
            if entry.model_id in model_manage.STORES:
                with suppress(OSError, RuntimeError):  # 読めない置き場は、取得の画面が伝える
                    self.measured.emit(entry, model_manage.usage(entry.model_id, hub_folder()))
        self.looked.emit()


@atexit.register
def _finish_checks():
    """アプリが終わるときに、動いている確認を止めて待つ。残したまま終わると、異常終了になる。"""
    for job in FetchedCheck._running:
        job.requestInterruption()
    for job in FetchedCheck._running:
        job.wait()


def about(size) -> str:
    """ディスクの大きさ。取得する大きさ（約 2.6 GB）と、書き方をそろえる。"""
    return store.partial_size_text(size).replace("約", "約 ")


def compared(entry, usage=None) -> str:
    """行に出す、見比べる項目。選んで開かなくても、使える PC と大きさが分かるようにする。

    取得してあるモデルは、取得する大きさの代わりに、いま使っている大きさを出す。2 つ並べると、どちらの数字か分からなくなる。"""
    size = entry.size and "約 " + store.format_size(entry.size)
    if usage is not None and usage.size:
        size = "使っている大きさ " + about(usage.size)
    return "  ·  ".join(part for part in (entry.needs, size) if part)


def described(entry) -> str:
    """選んだモデルの説明。同じ項目を同じ順に並べ、モデルを替えながら見比べられるようにする。"""
    size = entry.size and f"約 {store.format_size(entry.size)}（取得済みの物があれば減ります）"
    rows = (("向いている使い方", entry.suits), ("要る PC", entry.needs), ("取得する大きさ", size),
            ("利用条件", entry.terms), ("確かめた所", entry.model_id and entry.availability), ("タグ", "、".join(entry.tags)))
    return "\n".join([f"{name}: {text}" for name, text in rows if text] + [entry.summary])


class DeviceCheck(QThread):
    scanned = Signal(str)

    def run(self):
        self.scanned.emit(describe(inspect_nvidia()))


class ModelCatalogView(QDialog):
    def __init__(self, parent, select=None):
        super().__init__(parent)
        self.setWindowTitle("モデル一覧  |  MovieMaker")
        self.asked = select
        self.resize(760, 680)  # 1 件が 3 行なので、4 件ほどを一度に見比べられる高さにする
        keep_inside(self)
        root = QVBoxLayout(self)
        hint = QLabel("編集と書き出しはモデルなしで始められます。動画生成で使うモデルは画像用とは別です。")
        hint.setWordWrap(True)
        root.addWidget(hint)
        # 押して選ぶ札を並べると、低い画面で一覧の高さが足りなくなるので、1 行で済む選ぶ欄にする
        sift = QHBoxLayout()
        label = QLabel("タグで絞り込む(&T)")
        self.tag = Choice()
        self.tag.addItems([ALL, *TAGS])
        self.tag.setMaxVisibleItems(self.tag.count())
        self.tag.setAccessibleName("タグで絞り込む")
        label.setBuddy(self.tag)
        sift.addWidget(label)
        sift.addWidget(self.tag)
        sift.addStretch()
        root.addLayout(sift)
        self.usages = {}  # ディスクで使っている大きさ。取得していないモデルは、空の物が入る
        self.removing = None
        self.states = {}  # 取得の状態。絞り込みを替えたときに、調べ直さずに使う
        self.nothing = QLabel()
        self.nothing.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.nothing.setWordWrap(True)
        self.nothing.hide()
        self.entries = QListWidget()
        self.entries.installEventFilter(self)
        self.entries.setMinimumHeight(150)
        for entry in ENTRIES:
            self.entries.addItem("")
            self.mark(entry, NOT_YET if entry.model_id in DOWNLOADABLE else "")
        self.checking = None
        root.addWidget(self.entries, 1)
        root.addWidget(self.nothing, 1)
        self.details = QLabel()
        self.details.setWordWrap(True)
        root.addWidget(self.details)
        keep = QHBoxLayout()
        self.used = QLabel("使っている大きさを調べています…")
        self.used.setWordWrap(True)
        keep.addWidget(self.used, 1)
        self.remove = QPushButton()
        self.remove.setAutoDefault(False)  # Enter のキーで、削除が始まらないようにする
        self.remove.clicked.connect(self.start_removing)
        keep.addWidget(self.remove)
        root.addLayout(keep)
        self.result = QLabel()
        self.result.setTextFormat(Qt.TextFormat.PlainText)
        self.result.setWordWrap(True)
        self.result.hide()
        root.addWidget(self.result)
        directory = QLabel("生成モデルの既定保存先: " + (shared_hub_dir() or "Hugging Face の標準キャッシュ"))
        directory.setTextFormat(Qt.TextFormat.PlainText)
        directory.setWordWrap(True)
        directory.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(directory)
        self.gpu_status = QLabel("GPUの確認は任意です。モデルは自動で取得しません。")
        self.gpu_status.setTextFormat(Qt.TextFormat.PlainText)
        self.gpu_status.setWordWrap(True)
        root.addWidget(self.gpu_status)
        self.gpu_check = QPushButton("このPCのGPUを確認")
        self.gpu_check.clicked.connect(self.inspect_device)
        self.worker = None
        self.source = QPushButton("公式配布元を開く")
        self.source.clicked.connect(self.open_source)
        buttons = QHBoxLayout()
        buttons.addWidget(self.gpu_check)
        buttons.addStretch()
        self.download = QPushButton("モデルを取得…")
        self.download.clicked.connect(self.open_download)
        self.own = QPushButton("持っているモデルを使う…")
        self.own.setToolTip("ほかのアプリで使っているモデルや、自分でダウンロードしたファイルを、取得し直さずに使います。")
        self.own.clicked.connect(self.open_own)
        buttons.addWidget(self.own)
        buttons.addWidget(self.download)
        buttons.addWidget(self.source)
        done = QPushButton("閉じる")
        done.clicked.connect(self.accept)
        buttons.addWidget(done)
        root.addLayout(buttons)
        self.translator = QPushButton("日本語指示の翻訳モデルを取得…")
        self.translator.setToolTip("管理対象の動画モデルで日本語の指示を使うための追加モデルです。")
        self.translator.clicked.connect(self.open_translator)
        root.addWidget(self.translator)
        self.entries.currentRowChanged.connect(self.select)
        rows = [i for i, e in enumerate(ENTRIES) if select and e.model_id == select]
        if not rows:
            # 指定が無いときは、アプリ内で取得できる最初のモデルを選んでおく（取得のボタンがすぐ押せる）
            rows = [i for i, e in enumerate(ENTRIES) if e.model_id in DOWNLOADABLE]
        self.entries.setCurrentRow(rows[0] if rows else 0)
        self.tag.currentIndexChanged.connect(self.sift)
        self.look()
        self.entries.setFocus()  # 開いてすぐの上下のキーは、絞り込みでなく一覧に効かせる

    def mark(self, entry, text):
        item = self.entries.item(ENTRIES.index(entry))
        # 1 行に並べると、いちばん見たい取得の状態が、窓の外に切れる
        facts = f"{compared(entry, self.usages.get(entry))}{text}"
        tags = "".join(f"［{tag}］" for tag in entry.tags)
        item.setText("\n        ".join(part for part in (f"{entry.purpose}  ·  {entry.label}", tags, facts) if part))
        self.states[entry] = text
        item.setHidden(not self.offered(entry))
        if not self.nothing.isHidden():
            self.sift()  # 「ありません」と出したあとで、取得済みと分かることがある

    def weigh(self, entry, usage):
        """調べた大きさを、行とボタンに出す。"""
        self.usages[entry] = usage
        self.mark(entry, self.states[entry])
        self.offer_removal()

    def count(self):
        """全部を調べ終えたら、合計を出す。"""
        size = model_manage.total(self.usages.values())
        self.used.setText(f"一覧のモデルが使っている大きさ: 合計 {about(size)}" if size else "一覧のモデルは、まだ取得していません。")
        item = self.entries.currentItem()
        if item is not None and item.isHidden():  # 新しくは勧めないモデルは、削除すると行が消える
            self.sift()
        self.entries.scrollToItem(self.entries.currentItem())  # 知らせの行が増えた分、選んだ行が隠れることがある

    def offer_removal(self):
        """選んだモデルで削除できる物に、ボタンの言葉を合わせる。"""
        row = self.entries.currentRow()
        usage = self.usages.get(ENTRIES[row]) if 0 <= row < len(ENTRIES) else None
        here = usage is not None and bool(usage.held)
        self.remove.setText({model_manage.PARTIAL: "取りかけを削除…", model_manage.LINKED: "リンクを外す…"}.get(here and usage.state, "このモデルを削除…"))
        self.remove.setEnabled(here and self.removing is None)
        self.remove.setToolTip(f"置き場所: {usage.root}" if here else "取得してあるモデルを選ぶと、削除できます。")

    def say(self, text):
        self.result.setText(text)
        self.result.setVisible(bool(text))

    def working(self):
        """削除を待ってもらう理由。モデルを、使っている途中で消さないため。"""
        editor = self.parent()
        if getattr(editor, "_instruction_job", None) is not None:
            return "動画の作成が終わってから、削除できます。"
        if getattr(editor, "job", None) is not None:
            return "動画の書き出しが終わってから、削除できます。"
        return ""

    def ask(self, title, text, yes):
        """戻せないことを聞く。初めに選ばれているのは、やめる方。"""
        from .library_view import breakable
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

    def start_removing(self):
        """選んだモデルの、名前、空く大きさ、置き場所を見せて、確かめてから削除する。"""
        entry = ENTRIES[self.entries.currentRow()]
        usage = self.usages.get(entry)
        if usage is None or not usage.held or self.removing is not None:
            return
        if reason := self.working() or usage.blocked:
            self.say(reason)
            self.look()  # 取得が終わっていれば、次に押したときに削除できる
            return
        linked = usage.state == model_manage.LINKED
        what = {model_manage.PARTIAL: "取りかけ", model_manage.LINKED: "リンク"}.get(usage.state, "モデル")
        lines = [f"「{entry.label}」の{what}を、" + ("外します。" if linked else "ごみ箱に入れずに削除します。元には戻せません。"), "",
                 f"空く大きさ: {about(usage.freed)}", f"置き場所: {usage.root}", ""]
        if usage.freed < usage.size:
            lines.append(f"{about(usage.size - usage.freed)} は、ほかのモデルと同じファイルなので、ここだけを削除しても、空きは増えません。")
        if any(each.link for each in usage.held):
            lines.append("リンクは、つながった先のファイルを残して、リンクだけを外します。")
        lines += ["もう一度使うときは、取得し直します。", "同じ置き場を使うほかのアプリでも、このモデルは使えなくなります。"]
        if not self.ask(f"{what}を{'外' if linked else '削除'}しますか", "\n".join(lines), "外す" if linked else "削除する"):
            return
        self.say(f"「{entry.label}」を削除しています…")
        self.removing = Task(lambda task: model_manage.remove(usage), self)  # 大きいファイルは、遅いドライブで数秒かかる
        self.removing.finished.connect(lambda: self.removed(entry, usage))
        self.hold(True)
        self.removing.start()

    def hold(self, held):
        """削除の間は、同じモデルを取得させない。"""
        entry = ENTRIES[self.entries.currentRow()] if self.entries.currentRow() >= 0 else None
        for button in (self.download, self.own):
            button.setEnabled(not held and entry is not None and entry.model_id in DOWNLOADABLE)
        self.entries.setEnabled(not held)
        self.tag.setEnabled(not held)
        self.offer_removal()

    def removed(self, entry, usage):
        """結果を 1 行で伝えて、一覧を調べ直す。"""
        task, self.removing = self.removing, None
        outcome = task.answer
        task.deleteLater()
        if outcome is None:
            self.say(f"「{entry.label}」の削除が、途中で止まりました（{task.error}）。")
        elif outcome.refused:
            self.say(outcome.refused)
        else:
            freed = f"{about(outcome.freed)} の空きができました。" if outcome.freed else ""
            if outcome.left:
                path, reason = outcome.left[0]
                self.say(f"「{entry.label}」の {len(outcome.left)} 個のファイルが残りました。{freed}{path.name}: {reason}")
            elif usage.state == model_manage.LINKED:
                self.say(f"「{entry.label}」のリンクを外しました。つながった先のファイルは残っています。")
            else:
                self.say(f"「{entry.label}」の取りかけを削除しました。{freed}" if usage.state == model_manage.PARTIAL else f"「{entry.label}」を削除しました。{freed}")
        if forget := getattr(self.parent(), "forget_lost_models", None):
            forget()  # 消えたモデルを、チャットの生成モデルの選択肢に残さない
        self.hold(False)
        self.entries.setFocus()
        self.look()

    def offered(self, entry) -> bool:
        """一覧に出すモデルか。"""
        if self.tag.currentIndex() > 0 and self.tag.currentText() not in entry.tags:
            return False
        # 新しくは勧めない物は、取得してある（途中を含む）か、名指しで開いたときにだけ見せる
        return not entry.retired or self.states[entry] != NOT_YET or entry.model_id == self.asked

    def sift(self):
        """選んだタグのモデルだけを残す。隠れたモデルを選んだままにすると、見えていない物を取得させる。"""
        rows = [row for row, entry in enumerate(ENTRIES) if self.offered(entry)]
        for row in range(len(ENTRIES)):
            self.entries.item(row).setHidden(row not in rows)
        self.entries.setVisible(bool(rows))
        self.nothing.setVisible(not rows)
        if not rows:
            self.nothing.setText(f"「{self.tag.currentText()}」のモデルは、今の一覧にありません。\n絞り込みを「{ALL}」に戻すと、ほかのモデルが出ます。")
            self.entries.setCurrentRow(-1)
        elif self.entries.currentRow() not in rows:
            # 開いたときと同じく、取得のボタンがすぐ押せる物を先に選ぶ
            self.entries.setCurrentRow(next((row for row in rows if ENTRIES[row].model_id in DOWNLOADABLE), rows[0]))
        self.entries.scrollToItem(self.entries.currentItem())

    def look(self):
        """取得の状態を調べ直す。答えが出るまでは、前の表示のままにする。"""
        if self.checking is not None:
            self.checking.requestInterruption()
        self.checking = FetchedCheck()
        self.checking.found.connect(self.mark)
        self.checking.measured.connect(self.weigh)
        self.checking.looked.connect(self.count)
        self.checking.start()

    def inspect_device(self):
        if self.worker is not None:
            return
        self.gpu_check.setEnabled(False)
        self.gpu_status.setText("GPUを確認しています…")
        self.worker = DeviceCheck(self)
        self.worker.scanned.connect(self.gpu_status.setText)
        self.worker.finished.connect(self.device_done)
        self.worker.start()

    def device_done(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        self.gpu_check.setEnabled(True)

    def done(self, result):
        if self.worker is not None and self.worker.isRunning():
            # コマンドの3秒制限まで待つ。Qtの子スレッドを稼働中に破棄しない。
            self.worker.wait()
        if self.removing is not None:
            self.removing.wait()  # 削除の途中で、窓と一緒にスレッドを消さない
        super().done(result)

    def eventFilter(self, watched, event):
        """Home と End は、隠れた行にも移ってしまう。見えている端の行に移す（隠れたモデルの取得のボタンを、押せるようにしない）。"""
        if watched is self.entries and event.type() == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Home, Qt.Key.Key_End):
            shown = [at for at in range(self.entries.count()) if not self.entries.isRowHidden(at)]
            if shown:
                self.entries.setCurrentRow(shown[0] if event.key() == Qt.Key.Key_Home else shown[-1])
            return True
        return super().eventFilter(watched, event)

    def select(self, row):
        self.offer_removal()
        if not 0 <= row < len(ENTRIES):
            self.details.clear()
            self.source.setEnabled(False)
            self.download.setEnabled(False)
            self.own.setEnabled(False)
            return
        entry = ENTRIES[row]
        self.details.setText(described(entry))
        self.source.setEnabled(entry.source is not None)
        self.download.setEnabled(entry.model_id in DOWNLOADABLE)
        self.own.setEnabled(entry.model_id in DOWNLOADABLE)

    def open_own(self):
        """持っているファイルを探し、足りない分を取得する画面へ続ける。"""
        from .model_paths import shared_hub_dir
        from .own_models_view import OwnModelsView
        OwnModelsView(self, PROFILES[ENTRIES[self.entries.currentRow()].model_id](), shared_hub_dir()).exec()
        self.open_download()

    def open_translator(self):
        ModelDownloadView(self, profile=translator_profile()).exec()

    def open_download(self):
        row = self.entries.currentRow()
        if not 0 <= row < len(ENTRIES):
            return
        entry = ENTRIES[row]
        if entry.model_id == "wan22-files":
            ModelDownloadView(self).exec()
        elif entry.model_id == "sd-turbo":
            ModelDownloadView(self, profile=turbo_profile()).exec()  # 作成の処理が置き場から見つけるので、選ばせない
        elif entry.model_id == "fine-picture":
            ModelDownloadView(self, profile=fine_profile()).exec()
        elif entry.model_id == "ltx-diffusers":
            dialog = ModelDownloadView(self, profile=ltx_profile())
            self.parent()._select_from_verified_dialog(dialog, "ltx", "ltx-0.9.5")
        elif entry.model_id == "wan22-a14b":
            dialog = ModelDownloadView(self, profile=wan_a14b_profile())
            self.parent()._select_from_verified_dialog(dialog, "wan14", "wan22-a14b")
        elif entry.model_id == "wan22-i2v-a14b":
            dialog = ModelDownloadView(self, profile=wan_i2v_profile())
            self.parent()._select_from_verified_dialog(dialog, "wan14i", "wan22-i2v-a14b")
        elif entry.model_id == "minimax-h3":
            dialog = ModelDownloadView(self, profile=h3_profile())
            self.parent()._select_from_verified_dialog(dialog, "h3", "minimax-h3")
        elif entry.model_id == "wan21-diffusers":
            dialog = ModelDownloadView(self, profile=wan21_diffusers_profile())
            self.parent()._select_from_verified_dialog(dialog, "wan", "wan21-diffusers")
        elif entry.model_id == "wan22-diffusers":
            dialog = ModelDownloadView(self, profile=wan22_diffusers_profile())
            self.parent()._select_from_verified_dialog(dialog, "wan22", "wan22-diffusers")

        elif entry.model_id == "vace13-diffusers":
            dialog = ModelDownloadView(self, profile=vace_profile())
            self.parent()._select_from_verified_dialog(dialog, "vace", "vace13-diffusers")
        self.look()

    def open_source(self):
        row = self.entries.currentRow()
        if 0 <= row < len(ENTRIES):
            entry = ENTRIES[row]
            if entry.source:
                QDesktopServices.openUrl(QUrl(entry.source))
