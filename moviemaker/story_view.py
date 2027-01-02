"""依頼文から脚本、絵コンテ、音声、編集可能な短編まで。"""
from dataclasses import replace
from html import escape
from itertools import count
from pathlib import Path
import re
from time import monotonic

from PySide6.QtCore import Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView,
    QInputDialog, QLabel, QLineEdit, QMenu, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .fields import Choice, Whole
from . import chat_worker
from . import fine_choice
from .cutting import JOINS, SIZES, Movie
from .first_setup import rest_text
from .getting_started import DRAW, accent, call_attention
from .gpu_setup import awake_while
from .media_check import source_codec
from .pipeline import ffmpeg_run
from .playback import Playback
from .window_fit import fit, keep_inside
from .reference_picture import load as load_reference
from .save_location import moved_note, work_folder
from .video_model_store import format_size
from . import cloud_view, getting_started, minimax_cloud
from .story import (CANVASES, DRAWING, ENGINES, GONE_ENGINES, FX, LIGHT, MOODS, PICTURED, SAMPLE, Made, Shot, Story, check_plan_length, content, direction,
                    duration,
                    finished_movie, is_blended, joined_revision, key, made_before, picture_digest, picture_file, produce, scene_limit, settled_looks, shared_design, silent_scenes, usable, visual_path,
                    voice_path, write_plan)

# 1 カットだけを作る道具。短編の手順とは別の入口なので、1 つのメニューにまとめる
ONE_CUT = (
    ("資料絵から原画生成（有料・OpenAI に送信）", "model_drawings"),
    ("原画・待機（用意した原画をつないで動かす）", "correct"),
    None,
    ("表情・待機（立ち絵の顔と上半身を動かす）", "portrait"),
    ("全身の待機モーション（動画モデル・GPU）", "wan_idle"),
    ("絵コンテを1場面に置換", "single_take"),
    None,
    ("動画モデル（有料・Google に送信）", "omni_take"),
)
# AI の準備を聞く窓を出したときの文。チャットには、答えたあとの結果を続けて出す
SETUP_ASKED = "AI の準備がまだです。出ている窓で、準備を始めるかを選んでください。"
MODELS_ASKED = "モデルの取得が要ります。出ている窓で、大きさを見て、始めるかを選んでください。"
CLOSE_NOTE = "作成中です。閉じるには、先に「中止」を押してください。"
# GPU の無い PC で、GPU の要る生成モデルを選んだときに、代わりに選べる物
OTHER_ENGINE = f"「生成モデル」を「{ENGINES['fine']}」に替えると、この PC で作れます。"
MAKE_MOVIE = "続けて動画を作ります（保存先がまだのときは、先に聞きます）。"
IDLE_AGAIN = "動かしたい内容をもう一度送ると、作り直せます。"
STALE = "書き出したあとの変更は、まだ動画に入っていません。「全場面を書き出す」で、変えた内容の動画を作れます。"

UNDO_TIP = ("押すたびに、映像の作り直し、場面の削除、脚本の作り直し、AI の修正を、新しい順に 1 つ戻します。\n"
            "映像を戻すときは、ほかの場面は変わりません。")
NO_PICTURE = "資料絵を選ぶと使えます。"
MAKE_SCENE = "この場面を生成"
REMAKE_SCENE = "この場面を作り直す"
LAST_STORY = "story/last"  # 最後に保存したか開いた脚本を覚える、設定の名前
RESUME = "resume:"  # 状況の欄の、前の脚本の続きを開くリンク


class ProductionJob(QThread):
    message = Signal(str)
    image = Signal(int, bytes)

    def __init__(self, task, parent):
        super().__init__(parent)
        self.task = task
        self.result = self.error = None
        self.stopped = False  # 失敗ではなく、利用者が止めたか

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError("作成を中止しました。")

    def board(self, index, path):
        self.check()
        frame = ffmpeg_run(["-v", "error", "-nostdin", "-ss", "0.8", "-i", path,
                            "-vf", "scale=192:108:force_original_aspect_ratio=decrease",
                            "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                           capture_output=True, timeout=30)
        if frame.stdout:
            self.image.emit(index, frame.stdout)

    @awake_while
    def run(self):
        try:
            self.result = self.task(self)
        except Exception as exc:
            self.error, self.stopped = str(exc) or type(exc).__name__, isinstance(exc, InterruptedError)


class Status(QLabel):
    """状況の欄。ふつうの文は、記号を含んでいてもそのまま出し、保存先を開けるリンクは show_linked で渡した文だけに付ける。"""
    replaced = Signal()  # 文を入れ替えた

    def __init__(self, text):
        super().__init__()
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        self.actions = {}  # 画面の中の操作をするリンクと、その関数。ほかのリンクは、フォルダーなどとして開く
        self.linkActivated.connect(lambda link: self.actions[link]() if link in self.actions
                                   else QDesktopServices.openUrl(QUrl(link)))
        self.linked = self.linked_plain = ""  # 最後に show_linked で出した文と、その書式の無い文
        self.setText(text)

    def setText(self, text):
        # 今の文を残し直すときに、リンクの記号をそのまま見せない
        rich = bool(text) and text == self.linked
        self.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
        super().setText(text)
        self.replaced.emit()

    def show_linked(self, text, plain):
        self.linked, self.linked_plain = text, plain
        self.setText(text)

    def plain(self):
        """チャットの返事に使う、書式の無い文。"""
        return self.linked_plain if self.textFormat() == Qt.TextFormat.RichText else self.text()


class StoryView(QDialog):
    KEEP_ROWS = 2  # 書き出すボタンの行と、状況の行

    def __init__(self, parent):
        super().__init__(parent)
        self.only_idle = False  # 立ち絵の待機のために開いたか（表示する前に決める）。短編の欄は出さない
        self.placed = False  # 大きさを、画面に合わせて決めたか
        self.last_idle = None  # 最後に作ったか、別案のもとにする待機の動画
        self.made_idle = None  # この窓で最後に作った待機の動画と、その資料絵
        self.again = ""  # 次の処理を止めたときと失敗したときに添える、やり直し方の文
        self.quiet = False  # 次の処理がうまく終わったときに、タスクバーで知らせないか
        self.engine_picked = False  # 「生成モデル」を、利用者が自分で選んだか
        self.draw_again = self.draw_remake = None  # 「AI 作画で作る」を押したときの続きと、作り直す場面の印
        self.draw_text = ""  # 「AI 作画で作る」を案内している、状況の欄の文
        self.draw_reason = ""  # そのうち、今の生成モデルで作れない理由
        self.exit = None  # 次の処理が GPU の理由で失敗したときの出口（生成モデル、続き、作り直す場面の印）
        self.eyes = None  # 最後に指定した両目の位置と、その資料絵の印
        self.setWindowTitle("短編をつくる  |  MovieMaker")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1160, 790)
        self.job = self.path = self.output = None
        self.saved = self.made = None
        self.shared = ("", LIGHT)  # 依頼文から「人物・衣装」「背景・画風」の欄に入れた文
        self.typed = self.before_typed = None  # 依頼文の長さの語句から入れた秒数と、入れる前の秒数
        self.sources = []
        self.kept = []  # 場面ごとの、AI 作画に替える前に作った映像（Shot.made）
        self.loading = False
        self.done_text = ""  # 状況の欄に出した、書き出しが終わったときの文
        self.scene_text = ""  # 作成中の場面の番号（「場面 2 / 5」）
        self.pending = {}  # 書き出しで、これから映像を作る場面の番号と秒数
        self.scene_now = 0  # 作成中の場面の番号
        self.scene_began = 0.  # その場面を始めた時刻
        self.scene_pace = (0., 0)  # この書き出しで映像を作るのにかかった時間と、できた映像の秒数
        self.close_asked = False  # 作成中に、閉じようとしたか
        self.new_id = count()
        self.fresh = ()  # 今の処理で映像ができる場面の番号
        self.forget()
        self.wish = None  # 今の場面のもとになった、依頼文と長さ
        self.length_notice = ""  # 状況の欄に出した「場面 N が長すぎます」の文
        root = QVBoxLayout(self)
        self.form = QWidget()
        root.addWidget(self.form, 1)
        main = QVBoxLayout(self.form)
        main.setContentsMargins(6, 4, 6, 4)

        def row():
            layout = QHBoxLayout()
            main.addLayout(layout)
            return layout

        def btn(layout, text, fn, primary=False):
            button = QPushButton(text, objectName="export" if primary else "")
            button.setAutoDefault(False)
            button.clicked.connect(lambda: fn())
            layout.addWidget(button)
            return button

        def combo(items):
            widget = Choice()
            widget.addItems(list(items))
            return widget

        def spin(lo, hi, value):
            widget = Whole()
            widget.setRange(lo, hi)
            widget.setValue(value)
            return widget

        top = row()
        top.addWidget(QLabel("01   制作依頼", objectName="heading"))
        top.addStretch()
        btn(top, "チャット", self.open_chat)
        one_cut = QPushButton("1 カットだけ作る")
        one_cut.setAutoDefault(False)
        one_cut.setToolTip("短編にせず、動画や原画を 1 つだけ作ります。できた物は、場面にも使えます。")
        menu = QMenu(one_cut)
        for tool in ONE_CUT:
            if tool:
                menu.addAction(tool[0], lambda name=tool[1]: self.start_tool(name))
            else:
                menu.addSeparator()
        one_cut.setMenu(menu)
        top.addWidget(one_cut)
        btn(top, "見本を開く", self.example)
        btn(top, "脚本を開く", self.open_file)
        btn(top, "保存", self.save)
        btn(top, "別名で保存", lambda: self.save(True))
        brief = row()
        self.brief = QPlainTextEdit(objectName="instruction")
        self.brief.setPlaceholderText("例：" + SAMPLE)
        self.brief.setAccessibleName("制作依頼")
        self.brief.setTabChangesFocus(True)  # Tab で次の欄へ進む
        self.brief.setFixedHeight(76)
        self.brief.textChanged.connect(self.sync_duration)
        brief.addWidget(self.brief, 1)
        self.duration = spin(3, 180, 30)
        self.duration.setSuffix(" 秒")
        self.duration.setAccessibleName("動画の長さ")
        brief.addWidget(self.duration)
        self.plan_button = btn(brief, "AI で脚本を作成", self.plan, True)
        self.plan_button.setToolTip("依頼文から場面の一覧を作ります。映像は、場面を確かめてから「全場面を書き出す」で作ります。")
        btn(brief, "依頼から一括制作", lambda: self.plan(True)).setToolTip("脚本の作成から動画の書き出しまでを、続けて行います。")
        design = row()
        design.addWidget(QLabel("人物・衣装"))
        self.cast = QLineEdit()
        self.cast.setPlaceholderText("全場面で統一する特徴や衣装")
        design.addWidget(self.cast, 1)
        design.addWidget(QLabel("背景・画風"))
        self.style = QLineEdit(LIGHT)
        design.addWidget(self.style, 1)
        self.canvas = combo(CANVASES)
        self.canvas.setAccessibleName("画面の比率")
        design.addWidget(self.canvas)
        self.canvas.currentIndexChanged.connect(self.invalidate)
        refs = row()
        self.reference = ""
        self.anchor = False
        self.thumb = QLabel()
        self.thumb.setFixedSize(48, 48)
        self.thumb.hide()
        refs.addWidget(self.thumb)
        btn(refs, "資料絵を選ぶ", self.choose_reference)
        self.clear_reference = btn(refs, "解除", lambda: self.set_reference(""))
        self.clear_reference.setEnabled(False)
        self.clear_reference.setToolTip(NO_PICTURE)
        self.join = combo(JOINS)
        self.ref_info = QLabel()
        self.ref_info.setTextFormat(Qt.TextFormat.PlainText)
        refs.addWidget(self.ref_info, 1)
        actions = row()
        actions.addWidget(QLabel("02   絵コンテ", objectName="heading"))
        self.summary = QLabel(objectName="eyebrow")
        actions.addWidget(self.summary)
        actions.addStretch()
        self.add_button = btn(actions, "＋ 場面", self.add)
        self.up = btn(actions, "↑", lambda: self.move_row(-1))
        self.up.setToolTip("選んだ場面を 1 つ前へ動かします。")
        self.down = btn(actions, "↓", lambda: self.move_row(1))
        self.down.setToolTip("選んだ場面を 1 つ後ろへ動かします。")
        self.moves = {button: button.toolTip() for button in (self.up, self.down)}
        self.row_buttons = [btn(actions, "削除", self.delete)]
        self.undo_button = btn(actions, "元に戻す", self.undo)
        self.row_buttons += [btn(actions, "映像を差し替え", self.pick),
                             btn(actions, "AI に修正依頼", self.revise)]
        self.make_scene = btn(actions, MAKE_SCENE, lambda: self.start_render(True))
        self.play_scene = btn(actions, "この場面を再生", lambda: self.play_shot(self.table.currentRow(), 0))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["映像", "映像の指示", "字幕・ナレーション", "秒", "効果音"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(False)
        self.table.verticalHeader().setDefaultSectionSize(71)
        self.table.setColumnWidth(0, 132)
        self.table.setColumnWidth(3, 74)
        self.table.setColumnWidth(4, 125)
        for col in (1, 2):
            self.table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        # 選んだ行の文字は、もう一度押すだけで直せるようにする。ダブルクリックに気づかなくても編集を始められる
        self.table.setEditTriggers(self.table.editTriggers() | QAbstractItemView.EditTrigger.SelectedClicked)
        self.table.cellDoubleClicked.connect(self.play_shot)
        self.table.currentCellChanged.connect(self.refresh_steps)
        main.addWidget(self.table, 1)
        self.empty = QLabel("上の欄に作りたい内容を書いて「AI で脚本を作成」を押すと、ここに場面が並びます。\n"
                            "「見本を開く」で場面の例を見られます。「＋ 場面」で 1 つずつ足すこともできます。", objectName="muted")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.empty.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        space = QVBoxLayout(self.table.viewport())
        space.setContentsMargins(9, 0, 9, 0)
        space.addWidget(self.empty)
        # 画面を最小にしても、案内の上と下が切れない高さを残す。文字の高さは PC ごとに違うので、測って決める
        self.empty.ensurePolished()
        self.table.setMinimumHeight(self.table.horizontalHeader().sizeHint().height() + 2*self.table.frameWidth()
                                    + self.empty.heightForWidth(900))
        self.hint = QLabel("映像の指示と台詞は、選んだ場面の文字を押すと直せます。映像欄をダブルクリックすると再生します。", objectName="muted")
        self.hint.setWordWrap(True)
        main.addWidget(self.hint)
        sound = row()
        sound.addWidget(QLabel("03   仕上げ", objectName="heading"))
        self.engine = combo(ENGINES.values())
        for index, engine in enumerate(ENGINES):
            self.engine.setItemData(index, engine)
        self.engine.setAccessibleName("生成モデル")
        self.engine.setToolTip("場面の映像を作る生成モデルです。")
        self.engine.activated.connect(self.pick_engine)
        if getting_started.h3_first():
            self.engine.setCurrentText(ENGINES["h3"])
        if reason := fine_choice.fine_model_store.unfit_reason():
            self.engine.setItemData(self.engine.findText(ENGINES["fine"]), reason, Qt.ItemDataRole.ToolTipRole)
        sound.addWidget(QLabel("生成モデル"))
        sound.addWidget(self.engine)
        self.mood = combo(MOODS)
        sound.addWidget(QLabel("音楽"))
        sound.addWidget(self.mood)
        self.voice = QCheckBox("読み上げ")
        self.subtitles = QCheckBox("字幕")
        for option in (self.voice, self.subtitles):
            option.setChecked(True)
            sound.addWidget(option)
        sound.addWidget(QLabel("場面のつなぎ"))
        sound.addWidget(self.join)
        import secrets
        self.seed = spin(0, 2147483647, secrets.randbelow(2147483647) + 1)  # 新しい短編は、毎回違う数字で始める
        self.seed.setToolTip("絵の出方を決める数字です。変えると、同じ指示でも別の絵になります。")
        sound.addWidget(QLabel("シード"))
        sound.addWidget(self.seed)
        sound.addStretch()
        # 画面が低くて上の欄をスクロールするときも、書き出すボタンは見せておく
        self.finish = QWidget()
        root.addWidget(self.finish)
        export = QHBoxLayout(self.finish)
        export.setContentsMargins(6, 0, 6, 4)
        self.engine_info = QLabel(objectName="muted")
        self.engine_info.setWordWrap(True)
        export.addWidget(self.engine_info, 1)
        export.addStretch()
        self.play = btn(export, "完成版を再生", self.play_finished)
        self.edit = btn(export, "動画編集で開く", self.edit_movie)
        self.play.setEnabled(False)
        self.edit.setEnabled(False)
        self.export_button = btn(export, "全場面を書き出す", self.start_render)
        footer = QHBoxLayout()
        root.addLayout(footer)
        self.status = Status(f"AI 脚本の初回は約 {format_size(chat_worker.DEFAULT_BYTES)} を取得します。手動で場面を追加することもできます。")
        self.status.actions[RESUME] = self.resume_last
        self.offer = None  # 状況の欄に出した、前の脚本の続きを勧める文
        if last := self.last_story():
            told = f"前に作っていた「{last.name.removesuffix('.story.json')}」があります。"
            self.offer = f'{escape(told)}<a href="{RESUME}" style="color:#62e4c4">続きを開く</a>'
            self.status.show_linked(self.offer, told)
        footer.addWidget(self.status, 1)
        self.pick_button = btn(footer, "資料絵を選ぶ", self.pick_picture)  # 立ち絵の待機だけの窓で使う
        self.pick_button.hide()
        self.draw_button = btn(footer, DRAW, self.draw_instead)
        self.draw_button.hide()
        self.status.replaced.connect(self.withdraw_drawing)
        self.bar = QProgressBar()
        self.bar.setAccessibleName("作成の進み具合")
        self.bar.setTextVisible(False)
        self.bar.setFixedWidth(200)
        self.bar.hide()
        footer.addWidget(self.bar)
        self.stop = btn(footer, "中止", self.cancel)
        self.stop.hide()
        self.table.itemChanged.connect(self.changed)
        for field in (self.style, self.cast):
            field.textChanged.connect(self.invalidate)
        self.seed.valueChanged.connect(self.invalidate)
        self.engine.currentIndexChanged.connect(lambda _index: self.withdraw_drawing(True))
        self.engine.currentIndexChanged.connect(self.invalidate)
        self.engine.currentIndexChanged.connect(self.reference_info)
        self.engine.currentIndexChanged.connect(self.limit_lengths)
        self.engine.currentIndexChanged.connect(self.warn_long_scenes)
        self.reference_info()
        self.engine.currentIndexChanged.connect(self.drawing_info)
        self.canvas.currentIndexChanged.connect(self.drawing_info)
        self.drawing_info()
        # 書き出したあとの変更に、その場で気づけるようにする
        self.brief.textChanged.connect(self.refresh_steps)
        for box in (self.mood, self.join):
            box.currentIndexChanged.connect(self.refresh_steps)
        for option in (self.voice, self.subtitles):
            option.toggled.connect(self.refresh_steps)
        self.saved = self.snapshot()
        self.refresh_steps()
        self.brief.setFocus()  # 開いたら、すぐに依頼を書き始められるようにする

    def showEvent(self, event):
        if not self.placed and not event.spontaneous():
            self.placed = True
            if self.only_idle:
                self.show_idle()
            # 画面より大きいと、次に押すボタン、進み具合、「中止」が画面の外に出る
            fit(self)
        super().showEvent(event)

    def show_idle(self):
        """立ち絵の待機だけの窓にする。使わない短編の欄を隠し、チャットは別の窓にせず、ここに置く。"""
        self.setWindowTitle("立ち絵の待機  |  MovieMaker")
        self.form.hide()
        self.finish.hide()
        self.pick_button.show()
        if not self.job:
            self.status.setText("")
        self.open_chat()
        self.layout().activate()  # 隠した欄の幅が、窓のいちばん小さい幅に残らないようにする
        self.resize(560, 600)

    def show_story(self):
        """場面を使い始めたので、短編の画面に戻す。チャットは、ここからは「チャット」で開く窓になる。"""
        if not self.only_idle:
            return
        self.only_idle = False
        if not self.placed:  # まだ出していない。出すときに、短編の画面の大きさになる
            return
        self.pick_button.hide()
        self.setWindowTitle("短編をつくる  |  MovieMaker")
        from .chat import window
        self.chat_window = window(self, self.chat_panel)
        self.form.show()
        self.finish.show()
        from .getting_started import FRAME_HEIGHT, available_area
        area = available_area(self)
        self.setGeometry(max(area.left(), area.center().x() - 580), area.top() + FRAME_HEIGHT,
                         min(1160, area.width()), min(790, area.height() - FRAME_HEIGHT))
        fit(self)

    def leave_idle(self):
        """立ち絵の待機だけの窓で、することが無くなったら閉じる。空の窓を残さず、頼んだ画面に戻す。"""
        if self.only_idle and not self.job:
            self.done(0)

    def done(self, result):
        if self.made_idle and not self.last_idle:
            # 作ったあとに別の絵を選んで、作らずに閉じた。作った動画まで無かったことにしない
            self.last_idle, self.reference = self.made_idle
        super().done(result)

    def pick_picture(self):
        """立ち絵の待機だけの窓で資料絵を選び直し、そのまま目の位置を決める窓へ進む。"""
        if self.choose_reference():
            self.status.setText("")
            self.portrait()

    def picture_button(self):
        """資料絵を選び直すボタンの名前。この窓をまだ出していないときは、頼んだ画面のボタンを案内する。"""
        front = getattr(self.parent(), "art_button", None)
        return front.text() if front is not None and not self.isVisible() else "資料絵を選ぶ"

    def picture_error(self, text):
        self.status.setText(text+("\n「資料絵を選ぶ」で別の絵を選ぶと、続きを作れます。" if self.only_idle else ""))

    def start_tool(self, name):
        getattr(self, name)()

    def refresh_steps(self, *_):
        """押しても何も起きないボタンを無効にし、次に押すボタンを 1 つだけ緑にする。"""
        if self.loading:
            return
        rows, i = len(self.sources), self.table.currentRow()
        chosen = 0 <= i < rows
        none = "場面がまだありません。「AI で脚本を作成」か「＋ 場面」で作れます。" if not rows else "場面を選ぶと使えます。"
        for button in self.row_buttons:
            button.setEnabled(chosen)
            button.setToolTip("" if chosen else none)
        for button, tip in self.moves.items():
            button.setToolTip(none if not chosen else tip if rows > 1 else "場面が 2 つ以上あると、順番を替えられます。")
        self.add_button.setEnabled(rows < 30)
        self.add_button.setToolTip("" if rows < 30 else "場面は 30 までです。")
        self.up.setEnabled(chosen and i > 0)
        self.down.setEnabled(chosen and i < rows-1)
        source = chosen and bool(self.sources[i][0])
        picture = self.location(i) if chosen else None
        made = chosen and picture.is_file()
        if made and not source and self.ids:  # 脚本を入れ替える途中は、表の場面に印が無い
            self.takes.setdefault(self.ids[i], [self.take_of(i)])  # 指示を直して作ったあとも、今の映像に戻れるようにする
        self.play_scene.setEnabled(made)
        self.play_scene.setToolTip("" if made else none if not chosen else f"映像がまだありません。「{MAKE_SCENE}」で作れます。")
        self.make_scene.setEnabled(chosen and not source)
        self.make_scene.setText(REMAKE_SCENE if made and not source else MAKE_SCENE)
        self.make_scene.setToolTip(none if not chosen else "差し替えた映像を使う場面です。「映像の指示」を書き直すと、AI で作れます。" if source else
                                   (f"同じシードのまま、「{fine_choice.NAME}」で作り直します。" if self.engine.currentText() == ENGINES["fine"] else
                                    "同じシードのまま、今の作り方で、なめらかに動く映像に作り直します。")
                                   if made and is_blended(picture) else
                                   "同じ指示のまま、別の映像を作ります。前の映像には「元に戻す」で戻せます。" if made else
                                   "選んだ場面の映像だけを作ります。")
        self.undo_button.setEnabled(bool(self.steps))
        self.undo_button.setToolTip(UNDO_TIP if self.steps else "まだ、元に戻す操作がありません。\n" + UNDO_TIP)
        self.export_button.setEnabled(rows > 0)
        self.export_button.setToolTip("" if rows else none)
        for button in (self.play, self.edit):
            button.setToolTip("" if self.output else "「全場面を書き出す」で動画を作ると使えます。")
        self.empty.setVisible(not rows)
        current = self.finished_is_current()
        following = self.plan_button if not rows else self.play if current else self.export_button
        self.refresh_drawing()
        if self.draw_text:
            following = self.draw_button
        for button in (self.plan_button, self.play, self.export_button, self.draw_button):
            accent(button, button is following)
        if self.done_text and self.status.text() == (STALE if current else self.done_text):
            if current:
                self.status.setText(self.done_text)
            else:
                self.status.setText(STALE)

    def tell_chat(self, text):
        """制作チャットに返事を足す（チャットを開いていないときは、親の画面と共通の会話に足す）。"""
        session = getattr(getattr(self, "chat_panel", None), "session", None) or getattr(self.parent(), "conversation", None)
        if session is not None:
            session.post(text)

    def selected_engine(self):
        """生成モデルの ID。旧脚本の値は、一覧の現行モデルとは別に保持する。"""
        return self.engine.currentData()

    def select_story_engine(self, engine):
        """読み込んだ旧モデルは表示専用の項目。現在のモデルを明示的に選んだ後は選び直せない。"""
        blocked = self.engine.blockSignals(True)
        try:
            # 旧項目を消すときにも、途中で別モデルの変更シグナルを出さない。
            while self.engine.count() > len(ENGINES):
                self.engine.removeItem(len(ENGINES))
            index = self.engine.findData(engine)
            if index < 0:
                if engine not in GONE_ENGINES:
                    raise ValueError("生成方式を確認してください。")
                self.engine.addItem(f"{engine}（旧モデル・新規作成不可）", engine)
                index = self.engine.count() - 1
            self.engine.setCurrentIndex(index)
            if engine in GONE_ENGINES:
                self.engine.model().item(index).setEnabled(False)
        finally:
            self.engine.blockSignals(blocked)
        self.reference_info()
        self.drawing_info()

    def needs_gpu(self):
        """選んでいる生成モデルが、NVIDIA の GPU を使うか。"""
        engine = self.selected_engine()
        return engine == "h3" or engine in getting_started.GPU_ENGINES

    def pick_engine(self, _index=0):
        self.engine_picked = True

    def drawing_note(self, remake=None):
        """AI 作画に替えると変わる事と、変わらない事の文。"""
        note = "資料絵は使わず、「映像の指示」の文だけで作ります。" if self.reference and self.selected_engine() in PICTURED else ""
        made = sum(self.location(i).is_file() for i in range(len(self.sources))
                   if not self.sources[i][0] and self.ids[i] != remake) if self.path else 0
        return note + (f"できている {made} 場面の映像は、そのまま使います。" if made else "")

    def offer_drawing(self, reason, again, remake=None):
        """GPU の要る生成モデルで作れない理由 reason に、AI 作画で続ける出口を添える。

        again は、押したあとに続ける操作。remake は、別の映像に作り直そうとしていた場面の印。"""
        self.draw_text = ""
        text = self.drawing_text(reason, remake)
        self.status.setText(text)
        self.draw_reason, self.draw_again, self.draw_remake, self.draw_text = reason, again, remake, text
        self.draw_button.show()
        self.refresh_steps()

    def drawing_text(self, reason, remake):
        return (f"{reason}\n「{DRAW}」を押すと、「生成モデル」を GPU の要らない「{ENGINES[DRAWING]}」に替えて、続けて作ります。"
                + self.drawing_note(remake))

    def refresh_drawing(self):
        """出口を出したあとに画風などを変えると、そのまま使える場面の数が変わる。押す前の文を、押した結果に合わせる。"""
        if self.draw_text and self.status.text() == self.draw_text:
            text = self.drawing_text(self.draw_reason, self.draw_remake)
            if text != self.draw_text:
                self.draw_text = text  # 先に替えないと、別の知らせに替わったと見て、出口を下げてしまう
                self.status.setText(text)

    def withdraw_drawing(self, clear=False):
        """別の知らせに替わったら、「AI 作画で作る」を下げる。clear は、案内していた文も消すか。"""
        if self.draw_text and (clear or self.status.text() != self.draw_text):
            text, self.draw_text, self.draw_again = self.draw_text, "", None
            self.draw_button.hide()
            if self.status.text() == text:
                self.status.setText("")
            self.refresh_steps()

    def draw_instead(self):
        """「AI 作画で作る」。止まった操作を、そのまま続ける。"""
        again, remake = self.draw_again, self.draw_remake
        if again and not self.job:
            self.use_drawing(remake)
            again()

    def use_drawing(self, remake=None):
        """「生成モデル」を AI 作画に替える。GPU 用の生成モデルでできた場面は、その映像のまま使う。"""
        boards = {i: self.table.cellWidget(i, 0).pixmap() for i in self.keep_made(remake)}
        self.engine.setCurrentText(ENGINES[DRAWING])
        for i, board in boards.items():  # 生成モデルを替えると、どの場面の絵も「未生成」になる
            label = self.table.cellWidget(i, 0)
            label.setText("作成済み") if board.isNull() else label.setPixmap(board)
        if remake in self.ids:
            self.sync(self.ids.index(remake), False)  # 途中で止まっても、「元に戻す」で前の映像に戻れるようにする
            self.turn(True)
            self.refresh_steps()

    def keep_made(self, remake=None):
        """できている映像の場面に、その映像と今の生成モデルを覚えさせ、そのまま使う場面の番号を返す。

        映像の場所は生成モデルごとに違うので、生成モデルだけを替えると、できた場面が「未生成」に戻る。
        「元に戻す」で戻る映像と、削除した場面の映像も、同じように残す。
        差し替えた素材にはしない。画風などを変えたときに、前の映像のまま残り、作り直せなくなるため。"""
        if not self.path:
            return []
        now, here = self.snapshot(), self.path.parent

        def keep(shot, story=now, folder=here):
            path = visual_path(story, shot, folder)
            if shot.source or story.engine == DRAWING or not path.is_file():
                return shot
            if usable(story, shot, folder) and shot.made.engine in GONE_ENGINES:
                return shot
            picture = shot.made.picture if usable(story, shot, folder) else picture_digest(story, story.engine, folder)
            return replace(shot, made=Made(story.engine, str(path.absolute()), picture))
        for i, shot in enumerate(now.shots):
            if not shot.source and self.location(i).is_file():
                self.takes.setdefault(self.ids[i], [self.take_of(i)])
        for scene, takes in self.takes.items():
            for at, take in enumerate(takes):
                kept = keep(take)
                if kept not in takes:
                    takes[at] = kept
                    if (scene, take) in self.drafts:
                        self.drafts.remove((scene, take))
                        self.drafts.add((scene, kept))
        for _, state in self.steps:
            if state and state["path"]:
                story, folder = state["story"], state["path"].parent
                state["story"] = replace(story, shots=tuple(keep(shot, story, folder) for shot in story.shots))
        rows = [i for i, shot in enumerate(now.shots) if not shot.source and self.location(i).is_file() and self.ids[i] != remake]
        if now.engine != DRAWING:
            # 今の生成モデルで未生成の場面に、もっと前の映像を黙って戻さない
            self.kept = [keep(shot).made if i in rows else None for i, shot in enumerate(now.shots)]
        return rows

    def refuse(self, reason, again):
        """長さか資料絵の都合で断る。準備も取得もまだの生成モデルのために直させず、AI 作画で作る出口も付ける。"""
        from .getting_started import drawing_instead
        if self.selected_engine() in GONE_ENGINES:
            self.status.setText(reason)
        elif drawing_instead(self.selected_engine()):
            self.offer_drawing(reason, again)
        else:
            self.status.setText(reason)

    def setup_offered(self, proceed, engine="", *, writer=False, japanese=None, gpu="", after="", from_chat=False,
                      draw=None, remake=None):
        """要る物がまだなら、全部の大きさを 1 つの窓で見せて True を返す。入れ終わったら proceed() で続ける。

        資料絵や保存先を選んだあとに断ると手間が無駄になるので、ほかのことを聞く前に呼ぶ。
        engine は、このあと使う生成モデル（使わないなら空）。writer は、脚本の文章モデルも使うか。
        japanese は、日本語の翻訳が要るか（省くと、書いてある文から決める）。after は、準備のあとに起きる事の文。
        gpu は、NVIDIA の GPU が要る作り方のときに渡す、GPU の無い PC で代わりに使える作り方の文。
        その PC では作れないと分かっているときは、準備を聞かずにこの文を出して True を返す。
        from_chat は、チャットで頼まれたか。準備を始めなかった結果を、チャットにも出す。
        draw は、AI 作画に替えたあとの続き（省くと proceed）。remake は、作り直す場面の印。
        """
        if engine in GONE_ENGINES:
            self.status.setText(f"旧生成モデル {engine} は現在の短編で新しく作れません。生成モデルを選び直してください。")
            return True
        from .first_setup import Plan
        reason = (getting_started.engine_blocked(engine) if engine else getting_started.video_model_blocked()) if gpu else ""
        drawable = bool(gpu) and engine in ENGINES and getting_started.can_draw()
        other = "" if gpu == OTHER_ENGINE else gpu  # 出口と同じことを、2 回書かない

        def exit_with(text):
            self.offer_drawing(text + other, draw or proceed, remake)
        if reason:
            exit_with(reason) if drawable else self.status.setText(reason + gpu)
            return True
        if japanese is None:
            words = (self.brief.toPlainText(), self.cast.text(), self.style.text(), *(shot.action for shot in self.snapshot().shots))
            japanese = any(re.search(r"[ぁ-ヿ一-鿿]", text) for text in words)
        plan = Plan(engine, japanese=japanese, writer=writer, swap=False, picture=engine in PICTURED and not self.reference)
        if not plan.items:
            if self.status.text() in (SETUP_ASKED, MODELS_ASKED):
                self.status.setText("")  # 準備は済んだ
            return False
        def declined(text):
            # 短編の画面にはヘルプメニューが無いので、ここから準備を始める方法を伝える
            if text == getting_started.SETUP_LATER:
                text = getting_started.SETUP_AGAIN
            elif text == getting_started.MODELS_LATER and not drawable:
                text += gpu
            exit_with(text) if drawable else self.status.setText(text)
            if from_chat or self.only_idle:
                self.tell_chat(text)
            self.leave_idle()
        self.status.setText(SETUP_ASKED if plan.setup else MODELS_ASKED)
        exits = {}
        if drawable and plan.heavy():
            def drawn():
                self.use_drawing(remake)
                (draw or proceed)()
            exits = dict(draw=drawn, draw_first=not self.engine_picked, draw_plan=Plan(DRAWING, japanese=japanese, writer=writer, swap=False),
                         draw_note=f"「生成モデル」は「{ENGINES[DRAWING]}」になります。{self.drawing_note(remake)}")
        self._setup_offer = getting_started.offer_setup(self, proceed, declined, gpu=bool(gpu), plan=plan,
                                                        after=after or "続けて、頼んだ作業へ進みます。", **exits)
        return True

    def limit_lengths(self, *_):
        """長さの欄の上限を生成方式に合わせる。入力済みの長い秒数は黙って縮めず、書き出すときに断る。"""
        engine = self.selected_engine()
        limit = scene_limit(engine)
        tip = (f"{ENGINES[engine]} の場面は {limit} 秒までです。それより長い場面は動きが遅くなるため、作れません。"
               "長くしたいときは、場面を分けてください。") if limit < 10 else ""
        kept = self.finished_lengths(limit)
        for i, (source, _) in enumerate(self.sources):
            box = self.table.cellWidget(i, 3)
            box.setMaximum(10 if source else max(limit, box.value(), kept[i]))
            box.setToolTip("" if source else tip)

    def finished_lengths(self, limit):
        """行ごとに、映像が素材に残っている秒数のうち、生成方式の上限より長い物を返す（無ければ 0）。

        作成済みの長い場面は作り直さずに書き出せる。長さの欄を下げたあとも、その秒数までは戻せるようにする。
        """
        if limit >= 10 or not self.path:
            return [0] * len(self.sources)
        story = self.snapshot()
        return [next((seconds for seconds in range(10, limit, -1)
                      if visual_path(story, replace(shot, seconds=seconds), self.path.parent).exists()), 0)
                for shot in story.shots]

    def warn_long_scenes(self, *_):
        """生成方式を替えて作れなくなった場面を、書き出す前に、その場で知らせる。"""
        if self.loading:
            return
        shown = self.length_notice and self.status.text() == self.length_notice
        try:
            self.snapshot().check_lengths(folder=self.path.parent if self.path else None)
            self.length_notice = ""
        except ValueError as exc:
            self.length_notice = str(exc)
        # 直したあとに、前の知らせを残さない。ほかの知らせは消さない。
        if self.length_notice or shown:
            self.status.setText(self.length_notice)

    def refresh_length_notice(self):
        """長さの知らせが出ている間は、長さや場面を直した結果に合わせる（直れば消し、残りがあれば残りを知らせる）。"""
        if self.length_notice and self.status.text() == self.length_notice:
            self.warn_long_scenes()

    def reference_info(self, *_):
        active = self.selected_engine() in PICTURED
        name = Path(self.reference).name[:16]
        if self.selected_engine() in GONE_ENGINES:
            self.ref_info.setText((name + " ｜ " if name else "") + "旧脚本の資料絵を保持しています。")
            return
        self.ref_info.setText(
            (name or "") + (" ｜ どの場面も、この絵から動き始めます（NVIDIA の GPU が必要）" if name else "選ばなくても作れます。各場面の最初の絵を、「きれいな絵」が描きます")
            if active else name + " ｜ 選んでいる生成モデルでは使いません" if name else "選ばなくても作れます。選ぶと、その絵を動かす生成モデル（NVIDIA の GPU が必要）に替わります"
        )

    def drawing_info(self, *_):
        """AI 作画の、描く寸法と、かかる時間の目安を見せる。"""
        engine = self.selected_engine()
        if engine == "fine":
            size = SIZES[CANVASES[self.canvas.currentText()][1]]
            self.engine_info.setText(f"{ENGINES[engine]}：" + (fine_choice.missing() or f"{fine_choice.size_text(size)}します。絵を描く時間は、1 場面に{fine_choice.minutes()}が目安です。1 場面だけを作り直すときは、見本も計算するので{fine_choice.minutes(2)}です。")
                                     + fine_choice.CAMERA_ONLY)
        if engine in GONE_ENGINES:
            self.engine_info.setText(f"旧生成モデル {engine}：作成済み映像は利用できます。新規作成には生成モデルを選び直してください。")
        self.engine_info.setVisible(engine == "fine" or engine in GONE_ENGINES)

    def open_chat(self):
        from .chat import popup,story_command
        popup(self,lambda raw:story_command(self,raw),
              lambda:"待機の別案  ｜  例：風だけ弱く、視線は右へ" if getattr(self,"last_idle",None)
              else "立ち絵の待機  ｜  例：微笑んで右を見る" if self.only_idle
              else "絵コンテ  ｜  例：2場面目の台詞を「行こう」に",
              place=self.place_chat if self.only_idle else None,screen="story")

    def place_chat(self, panel):
        self.layout().insertWidget(0, panel, 1)
        return panel

    def set_reference(self, path):
        self.last_idle = None
        self.reference = path
        self.thumb.clear()
        self.thumb.setToolTip(path)
        self.thumb.setVisible(bool(path))
        self.clear_reference.setEnabled(bool(path))
        self.clear_reference.setToolTip("" if path else NO_PICTURE)
        if path:
            self.thumb.setPixmap(QPixmap(path).scaled(48, 48, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            if not self.loading and self.selected_engine() not in (*PICTURED, *GONE_ENGINES):
                self.engine.setCurrentText(ENGINES["h3" if getting_started.h3_first() else "wan14i"])
        self.reference_info()
        self.invalidate()

    def portrait(self, previous=None, *, plan_only=False, from_chat=False):
        from .motion_plan import MotionPlan, new_seed
        from hashlib import sha256
        from PySide6.QtCore import QPointF
        from .save_location import selected_mp4
        from PySide6.QtGui import QPainter, QPen
        # 目の位置だけを決める呼び方では何も作らない。準備は、作成を始める側が確かめる
        if not plan_only and self.setup_offered(lambda: self.portrait(previous), from_chat=from_chat):
            return
        if not self.reference:
            self.choose_reference()
        if not self.reference:
            if not self.status.text():  # 選んだ絵を読めなかった理由が出ているときは、読めるように残す
                self.leave_idle()
            return
        reference = self.reference
        try:
            digest = sha256(Path(reference).read_bytes()).hexdigest()
        except OSError:
            self.picture_error("資料絵を開けません。")
            return
        try:
            src = QPixmap.fromImage(load_reference(reference, "資料絵を読み込めません。"))
        except ValueError as error:
            self.picture_error(str(error))
            return
        dialog = QDialog(self)
        keep_inside(dialog)
        dialog.setWindowTitle("表情・待機  ｜  THA3")
        form = QVBoxLayout(dialog)
        form.addWidget(QLabel("背景透過または無地の立ち絵を使用。画面左の目、右の目の順に中心をクリック。\n"
                              "もう一度クリックすると指定し直せます。黄色の枠はモデルの処理範囲です。"))
        original = src.scaled(560,350,Qt.KeepAspectRatio,Qt.SmoothTransformation)
        points = []

        framing = QLabel("両目を指定すると、映像に入る範囲を枠で表示します。")

        class Guide(QLabel):
            def mousePressEvent(self, event):
                if len(points) == 2:
                    points.clear()
                points.append(event.position())
                self.redraw()

            def redraw(self):
                marked = original.copy()
                painter = QPainter(marked)
                painter.setPen(QPen(Qt.cyan, 1))
                for point in points:
                    painter.drawEllipse(point, 5, 5)
                valid = False
                if len(points)==2:
                    left, right = points
                    spacing = right.x()-left.x()
                    center = (left+right)/2
                    step = spacing/40
                    top = center.y()-137*step
                    bottom = center.y()+375*step
                    valid = (spacing*src.width()/original.width()>=8 and
                             abs(left.y()-right.y())<.35*spacing and bottom<=original.height())
                    if spacing > 0:
                        painter.setPen(QPen(Qt.yellow if valid else Qt.red,1))
                        painter.drawRect(round(center.x()-256*step),round(top),
                                         round(512*step),round(512*step))
                    framing.setText("黄色の枠内で顔と上半身を生成します。"
                                    if valid else "左右の目の位置と、胸から下まで入る構図を確認してください。")
                else:
                    framing.setText("続いて画面右側の瞳の中心をクリックしてください。")
                painter.end()
                self.setPixmap(marked)
                ok.setEnabled(valid)

        guide = Guide()
        guide.setFixedSize(original.size())
        guide.setPixmap(original)
        form.addWidget(guide, 0, Qt.AlignCenter)
        form.addWidget(framing)
        from .portrait import suggested_motion
        preset, smiling = suggested_motion(self.brief.toPlainText())
        form.addWidget(QLabel("依頼文の左右・正面・微笑み・まばたきを候補に反映します。\n"
                              "実際に生成する動作は下の選択のみです。"))
        gaze = Choice()
        gaze.addItems(["左を見る", "正面のまま", "右を見る"])
        gaze.setCurrentIndex(1-preset)
        motion = Choice()
        motion.addItems(["目を閉じて微笑む", "まばたき"])
        motion.setCurrentIndex(0 if smiling else 1)
        seconds = Whole()
        seconds.setRange(3, 6)
        seconds.setValue(4)
        seconds.setSuffix(" 秒")
        controls = QHBoxLayout()
        for widget in (gaze, motion, seconds):
            controls.addWidget(widget)
        form.addLayout(controls)
        hd = QCheckBox("アニメ超解像  1024 × 1024（追加約 2.4 MB・処理時間増）")
        options = QHBoxLayout()
        full = QCheckBox("元の構図を保つ（長辺768）")
        nod = QCheckBox("うなずく")
        nod.setChecked(any(w in self.brief.toPlainText() for w in ("うなず","頷","会釈")))
        strength = Whole()
        strength.setRange(25,140)
        strength.setValue(100)
        strength.setPrefix("動き ")
        strength.setSuffix(" %")
        breeze = Whole()
        breeze.setRange(0,100)
        breeze.setPrefix("風 ")
        breeze.setSuffix(" %")
        breeze.setToolTip("元の構図を保つ場合、画面両側の髪や衣装も別に推論します。0でオフ。")
        breeze.setEnabled(False)
        full.toggled.connect(breeze.setEnabled)
        for widget in (full,nod,strength,breeze):
            options.addWidget(widget)
        form.addLayout(options)
        full.toggled.connect(lambda active: hd.setChecked(False) if active else None)
        full.toggled.connect(hd.setDisabled)
        form.addWidget(hd)
        restore = QPushButton("動作設定を開く（.motion.json）")
        form.addWidget(restore)

        opened = []  # 開いた動作設定のシード。同じ動画を作り直せるように、新しい数字に替えない

        def load_settings():
            path,_ = QFileDialog.getOpenFileName(dialog,"動作設定",filter="動作設定 (*.motion.json)")
            if not path:
                return
            try:
                plan = MotionPlan.load(path,digest)
            except (ValueError,OSError) as exc:
                QMessageBox.warning(dialog,"読み込めません",str(exc))
                return

            apply_settings(plan)
            opened[:] = [plan.seed]

        def apply_settings(plan):
            points[:] = [QPointF(x*original.width()/src.width(),y*original.height()/src.height())
                         for x,y in (plan.eyes[:2],plan.eyes[2:])]
            guide.redraw()
            gaze.setCurrentIndex(1-plan.direction)
            motion.setCurrentIndex(0 if plan.smile else 1)
            seconds.setValue(plan.seconds)
            full.setChecked(plan.full)
            hd.setChecked(plan.hd)
            nod.setChecked(plan.nod)
            strength.setValue(plan.strength)
            breeze.setValue(plan.breeze)
        restore.clicked.connect(load_settings)
        ok = QPushButton("候補を作成  ｜  THA3 約31 MB・通常 512 × 512・24 fps")
        full.toggled.connect(lambda active: ok.setText("候補を作成  ｜  THA3・24 fps・元の構図" if active
                                                     else "候補を作成  ｜  THA3・24 fps・正方形"))
        if any(word in self.brief.toPlainText() for word in ("風に","そよ風","髪を揺","尻尾を揺")):
            full.setChecked(True)
            breeze.setValue(75)
        if plan_only:
            full.setChecked(True)
        ok.setEnabled(False)
        ok.clicked.connect(dialog.accept)
        form.addWidget(ok)
        # 低い画面では、絵を小さくして、下の「候補を作成」まで画面に入れる
        from .getting_started import FRAME_HEIGHT, available_area
        for widget in dialog.findChildren(QWidget):
            widget.ensurePolished()
        over = dialog.sizeHint().height() + FRAME_HEIGHT - available_area(self).height()
        if over > 0:
            original = original.scaled(original.width(),max(160,original.height()-over),Qt.KeepAspectRatio,Qt.SmoothTransformation)
            guide.setFixedSize(original.size())
            guide.setPixmap(original)
        if not previous and self.brief.toPlainText().strip():
            from .chat_commands import acting
            from .chat import normalized
            try:
                plan = acting(MotionPlan(digest,(0,0,0,0),preset,smiling,4,full.isChecked(),
                                         nod.isChecked(),100,False,breeze.value()),normalized(self.brief.toPlainText()))
            except ValueError:
                pass
            else:
                gaze.setCurrentIndex(1-plan.direction)
                motion.setCurrentIndex(0 if plan.smile else 1)
                seconds.setValue(plan.seconds)
                full.setChecked(plan.full)
                nod.setChecked(plan.nod)
                strength.setValue(plan.strength)
                breeze.setValue(plan.breeze)
        if previous:
            try:
                apply_settings(MotionPlan.load(previous.with_suffix(".motion.json"),digest))
            except (ValueError,OSError) as exc:
                self.status.setText(str(exc))
                return
        elif self.eyes and self.eyes[0] == digest:
            # 止めたあとや失敗したあとに、同じ絵の目をもう一度押させない
            points[:] = [QPointF(point.x()*original.width()/src.width(), point.y()*original.height()/src.height())
                         for point in self.eyes[1]]
            guide.redraw()
        if not dialog.exec():
            if not self.last_idle and not self.eyes:
                self.leave_idle()
            return
        self.eyes = digest, [QPointF(point.x()*src.width()/original.width(), point.y()*src.height()/original.height())
                             for point in points]
        eyes = []
        for point in points:
            eyes.extend([round(point.x()*src.width()/original.width()),
                         round(point.y()*src.height()/original.height())])
        direction = 1-gaze.currentIndex()
        smile = motion.currentIndex() == 0
        length = seconds.value()
        upscale = hd.isChecked()
        action = gaze.currentText()+"・"+motion.currentText()

        plan = MotionPlan(digest,tuple(eyes),direction,smile,length,full.isChecked(),
                          nod.isChecked(),strength.value(),upscale,
                          breeze.value() if full.isChecked() else 0,
                          opened[0] if opened else new_seed())
        if plan_only:
            return plan
        suggested = "待機.mp4"
        if previous:
            variant = previous.with_name(previous.stem+"-別案.mp4")
            number = 2
            while variant.exists() or variant.with_suffix(".motion.json").exists():
                variant = previous.with_name(f"{previous.stem}-別案{number}.mp4")
                number += 1
            suggested = str(variant)
        path, _ = QFileDialog.getSaveFileName(self,"候補を保存",suggested,"MP4 (*.mp4)",
                                              options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            if self.only_idle:
                self.status.setText("保存先を選ばなかったので、作成していません。"+IDLE_AGAIN)
            return
        try:
            output = selected_mp4(path)
        except FileExistsError as exc:
            self.status.setText(str(exc))
            return
        if plan.nod:
            action += "・うなずく"
        if plan.breeze:
            action += f"・風 {plan.breeze}%"
        self.again = IDLE_AGAIN if self.only_idle else ""
        self.run(lambda job: plan.render(reference,output,job.check,job.message.emit),
                 lambda path: self.review_idle(path,action,length,src,asked=output))

    @staticmethod
    def saved_at(path, asked):
        """候補の保存先の文。asked は頼まれた場所。別の場所に保存したときは、その理由も伝える。"""
        return asked and moved_note(asked, path) or f"候補の保存先  {path}"

    def review_idle(self,path,action,length,reference,asked=None):
        """asked は、頼まれた保存先。"""
        self.status.setText(self.saved_at(path,asked))
        preview = Playback(str(path),self,temporary=False,reference=reference)
        result = preview.review(can_add=len(self.sources)<30)
        preview.deleteLater()
        self.last_idle = Path(path)
        self.made_idle = self.last_idle, self.reference
        if hasattr(self.parent(),"conversation"):
            self.parent().conversation.post("待機候補  "+Path(path).name+"  "+action+(
                "\n"+note if (note := asked and moved_note(asked,path)) else f"\n保存先: {path}" if self.only_idle else ""))
        if result == 0:
            self.leave_idle()
        elif result == 3:
            self.open_chat()
        elif result == 2:
            self.portrait(previous=Path(path))
        elif result == 1 and len(self.sources)<30:
            shots = self.snapshot().shots
            self.set_output(None)
            self.set_rows(shots+(Shot(action,seconds=length,source=str(path)),),len(shots))
            if self.only_idle:
                self.show_story()

    def review_take(self,path,action,length,reference=None,asked=None):
        if reference is None:
            self.play_video(path)
        else:
            Playback(str(path),self,temporary=False,reference=reference).exec()
        self.status.setText(self.saved_at(path,asked))
        shots = self.snapshot().shots
        if len(shots) < 30 and QMessageBox.question(
                self, "試写", "最後に新しい場面として追加しますか？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self.set_output(None)
            self.set_rows(shots+(Shot(action,seconds=length,source=str(path)),),len(shots))

    def omni_take(self):
        import os
        from PySide6.QtCore import QBuffer, QIODevice
        from .omni import render
        from .save_location import selected_mp4
        if not self.reference:
            self.choose_reference()
        if not self.reference:
            return
        try:
            image = QPixmap.fromImage(load_reference(self.reference, "資料絵を読み込めません。"))
        except ValueError as error:
            self.status.setText(str(error))
            return
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        if not image.save(buf,"PNG"):
            self.status.setText("資料絵を読み込めません。")
            return
        png = bytes(buf.data())
        dialog = QDialog(self)
        keep_inside(dialog)
        dialog.setWindowTitle("資料絵を動画モデルに送る  ｜  Gemini Omni Flash")
        form = QVBoxLayout(dialog)
        preview = QLabel()
        preview.setPixmap(image.scaled(440,230,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        form.addWidget(preview,0,Qt.AlignCenter)
        prompt = QPlainTextEdit()
        prompt.setTabChangesFocus(True)
        prompt.setPlainText(self.brief.toPlainText().strip() or
            "この絵をキャラクター資料として、全身の待機アニメを描いてください。"
            "顔・衣装・手指の形を保ち、足の位置とカメラは固定。"
            "自然に呼吸し、一度まばたき。風に髪と袖が遅れてなびき、最後は元の姿勢に戻る。字幕なし。")
        form.addWidget(prompt)
        controls = QHBoxLayout()
        aspect = Choice()
        aspect.addItems(["9:16","16:9"])
        aspect.setCurrentIndex(int(image.width()>image.height()))
        duration = Whole()
        duration.setRange(3,10)
        duration.setSuffix(" 秒")
        duration.setValue(5)
        controls.addWidget(aspect)
        controls.addWidget(duration)
        form.addLayout(controls)
        notice = QLabel("表示中の画像と全文を Google に送信します。API 利用料が発生します。\n"
                        "応答待ちの間は停止できず、停止後も課金される場合があります。")
        form.addWidget(notice)
        send = QPushButton("保存先を選んで有料生成を依頼")
        if not os.environ.get("GEMINI_API_KEY","").strip():
            send.setText("GEMINI_API_KEY を設定して再起動してください")
            send.setEnabled(False)
        send.clicked.connect(dialog.accept)
        form.addWidget(send)
        dialog.resize(530,540)
        if not dialog.exec():
            return
        path,_ = QFileDialog.getSaveFileName(self,"候補を保存","全身.mp4","MP4 (*.mp4)",
                                              options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        try:
            output = selected_mp4(path)
        except FileExistsError as exc:
            self.status.setText(str(exc))
            return
        action = prompt.toPlainText()
        length, ratio = duration.value(), aspect.currentText()
        self.run(lambda job: render(png,action,length,ratio,output,job.check,job.message.emit),
                 lambda path: self.review_take(path,action,length,asked=output))

    def model_drawings(self):
        from .story import generate_drawings
        import os
        if self.setup_offered(self.model_drawings, japanese=False):
            return
        if not self.reference or not Path(self.reference).is_file():
            self.choose_reference()
        if not self.reference or not Path(self.reference).is_file():
            self.status.setText("キャラクターの資料絵を選ぶと、原画を作れます。")
            return
        story = self.snapshot()
        i = self.table.currentRow()
        dialog = QDialog(self)
        keep_inside(dialog)
        dialog.setWindowTitle("資料絵と指示から原画を生成")
        form = QVBoxLayout(dialog)
        reference = QLabel()
        reference.setAlignment(Qt.AlignCenter)
        reference.setPixmap(QPixmap(self.reference).scaled(250,200,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        form.addWidget(reference)
        form.addWidget(QLabel("モデルに渡す指示  ｜  動作・表情・画角・衣装"))
        prompt = QPlainTextEdit()
        prompt.setTabChangesFocus(True)
        action = story.shots[i].action if i >= 0 else story.brief
        if action == "新しい場面":
            action = story.brief
        prompt.setPlainText("。".join(v for v in (action.strip(),story.cast,story.style) if v))
        prompt.setFixedHeight(105)
        form.addWidget(prompt)
        model = Choice()
        model.addItems(["OpenAI  GPT Image 1.5・4枚（外部送信・有料）",
                        "OpenAI  GPT Image 1.5・全身6枚／白背景（外部送信・有料）"])
        form.addWidget(model)
        notice = QLabel()
        notice.setWordWrap(True)
        form.addWidget(notice)
        ok = QPushButton()
        form.addWidget(ok)
        def update(*_):
            key_missing = not os.getenv("OPENAI_API_KEY","").strip()
            notice.setText("表示中の資料絵と指示を OpenAI に送ります。API 利用料が発生します。中止後も課金される場合があります。"
                           + (" OPENAI_API_KEY を設定して再起動してください。" if key_missing else ""))
            ok.setText("保存先を選んで OpenAI に送信")
            ok.setEnabled(not key_missing and bool(prompt.toPlainText().strip()))
        model.currentIndexChanged.connect(update)
        prompt.textChanged.connect(update)
        update()
        ok.clicked.connect(dialog.accept)
        dialog.resize(570,510)
        if not dialog.exec():
            return
        folder = QFileDialog.getExistingDirectory(self, "原画の保存先")
        if not folder:
            return
        provider = ("openai","openai_full")[model.currentIndex()]
        text = prompt.toPlainText().strip()
        seconds = story.shots[i].seconds if i >= 0 else min(self.duration.value(),10)
        def finish(paths):
            self.status.setText(f"原画の候補を保存しました  {Path(paths[0]).parent}")
            if provider == "openai_full":
                self.sheet_keys(Path(paths[0]).parent/"sheet.png",i,seconds,text)
            else:
                self.review_drawings(paths, i, seconds, text)
        self.run(lambda job: generate_drawings(story.reference,text,provider,story.canvas,story.seed,
                                               folder,job.check,job.message.emit),finish)

    def sheet_keys(self, path, index, seconds, prompt=None):
        from .sheet import split_sheet
        dialog = QDialog(self)
        keep_inside(dialog)
        dialog.setWindowTitle("原画シートを分割")
        form = QVBoxLayout(dialog)
        preview = QLabel()
        preview.setPixmap(QPixmap(str(path)).scaled(530,300,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        form.addWidget(preview,0,Qt.AlignCenter)
        row = QHBoxLayout()
        controls = []
        for label, value in (("列",3),("行",2)):
            control = Whole()
            control.setRange(1,48)
            control.setValue(value)
            control.setSuffix(label)
            controls.append(control)
            row.addWidget(control)
        form.addLayout(row)
        align = QCheckBox("白背景の立ち絵で足元をそろえる（端が切れる場合があります）")
        form.addWidget(align)
        ok = QPushButton("左上から横順に分割して確認")
        ok.clicked.connect(dialog.accept)
        form.addWidget(ok)
        if not dialog.exec():
            return
        try:
            temp = work_folder("moviemaker-sheet-")
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        try:
            paths = split_sheet(path,controls[0].value(),controls[1].value(),
                                Path(temp.name)/"keys",align.isChecked())
        except (ValueError,OSError) as exc:
            self.status.setText(str(exc))
            temp.cleanup()
            return
        self.review_drawings(paths,index,seconds,prompt=prompt,sheet=temp)

    def correct(self):
        i = self.table.currentRow()
        if i < 0 and self.sources:
            self.status.setText("原画を使いたい場面を選んでください。")
            return
        if self.setup_offered(self.correct):
            return
        paths, _ = QFileDialog.getOpenFileNames(self, "原画シート1枚、または原画2〜48枚（ファイル名順）",
                                               filter="画像 (*.png *.jpg *.jpeg *.webp)")
        if not paths:
            return
        import re
        paths.sort(key=lambda path: [int(part) if part.isdigit() else part.casefold()
                                    for part in re.split(r"(\d+)",Path(path).name)])
        seconds = self.snapshot().shots[i].seconds if i>=0 else 4
        if len(paths)==1:
            return self.sheet_keys(paths[0],i,seconds)
        if not 2 <= len(paths) <= min(48, seconds*24):
            self.status.setText(f"この区間には2〜{min(48,seconds*24)}枚の原画を選んでください。")
            return
        self.review_drawings(paths,i,seconds)

    def review_drawings(self,paths,i,seconds,prompt=None,sheet=None):
        from .story import correct_motion
        from .save_location import selected_mp4
        dialog = QDialog(self)
        keep_inside(dialog)
        dialog.setWindowTitle("生成した原画を確認" if prompt else "原画で修正")
        form = QVBoxLayout(dialog)
        form.addWidget(QLabel(f"{seconds} 秒・24 fps  ｜  原画の順に中割りします。文章による動作生成は行いません。"))
        table = QTableWidget(1,len(paths))
        table.verticalHeader().hide()
        table.setFixedHeight(155)
        table.setRowHeight(0,118)
        for j,path in enumerate(paths):
            pix = QPixmap(path)
            if pix.isNull():
                self.status.setText(f"原画を読み込めません。{Path(path).name}")
                return
            table.setColumnWidth(j,125)
            label = QLabel()
            label.setPixmap(pix.scaled(120,110,Qt.KeepAspectRatio,Qt.SmoothTransformation))
            label.setAlignment(Qt.AlignCenter)
            label.setToolTip(path)
            table.setCellWidget(0,j,label)
            item = QTableWidgetItem(Path(path).name)
            if sheet:
                item.setCheckState(Qt.Checked)
                item.setFlags(Qt.ItemIsEnabled|Qt.ItemIsUserCheckable)
                table.setItem(0,j,item)
                table.removeCellWidget(0,j)
                item.setData(Qt.DecorationRole,pix.scaled(82,90,Qt.KeepAspectRatio,Qt.SmoothTransformation))
                item.setText("")
                table.setIconSize(pix.size().scaled(82,90,Qt.KeepAspectRatio))
            table.setHorizontalHeaderItem(j,QTableWidgetItem(Path(path).name))
        form.addWidget(table)
        if prompt:
            form.addWidget(QLabel("顔・衣装・動作が違うときは閉じてください。既存の場面は変更されません。"))
        if sheet:
            form.addWidget(QLabel("使う原画だけにチェックを入れてください。"))
        loop = QCheckBox("最初の表情に戻る（往復）")
        form.addWidget(loop)
        idle = QCheckBox("CPU待機ループ  ｜  通常・途中・目を閉じた姿勢の3枚を使用")
        form.addWidget(idle)
        options = QWidget()
        row = QHBoxLayout(options)
        side = Choice()
        side.addItems(["右側を遅らせる","左側を遅らせる"])
        lag = Whole()
        lag.setRange(0,min(12,seconds*6))
        lag.setValue(9)
        lag.setSuffix(" コマ")
        feet = QCheckBox("足元を固定")
        feet.setChecked(True)
        for widget in (side,lag,feet):
            row.addWidget(widget)
        form.addWidget(options)
        options.hide()
        idle.toggled.connect(options.setVisible)
        idle.toggled.connect(loop.setDisabled)
        ok = QPushButton("候補を作成  ｜  RIFE・初回約19 MB")
        ok.clicked.connect(dialog.accept)
        form.addWidget(ok)
        dialog.resize(605,280)
        if not dialog.exec():
            return
        if sheet:
            paths = [path for j,path in enumerate(paths) if table.item(0,j).checkState()==Qt.Checked]
            if not 2 <= len(paths) <= min(48,seconds*24):
                self.status.setText(f"原画を2〜{min(48,seconds*24)}枚選んでください。")
                return
        timing = None
        if idle.isChecked():
            if len(paths)!=3:
                self.status.setText("CPU待機ループは原画を3枚選んでください。")
                return
            timing = dict(side=("right","left")[side.currentIndex()],lag=lag.value(),lock=feet.isChecked())
        path, _ = QFileDialog.getSaveFileName(self,"候補を保存","原画修正.mp4","MP4 (*.mp4)",
                                               options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        try:
            output = selected_mp4(path)
        except FileExistsError as exc:
            self.status.setText(str(exc))
            return
        back, canvas = loop.isChecked(), self.canvas.currentText()
        first_key = QPixmap(paths[0])
        def finish(path):
            if timing:
                self.review_take(path,prompt or "待機モーション",seconds,first_key,asked=output)
                return
            if i < 0:
                self.review_take(path,prompt or "原画から生成",seconds,first_key,asked=output)
                return
            self.play_video(path)
            if QMessageBox.question(self,"候補を確認","この場面に採用しますか？ 元の映像ファイルも残ります。",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
                self.set_output(None)
                if prompt:
                    self.table.blockSignals(True)
                    self.table.item(i,1).setText(prompt)
                    self.table.blockSignals(False)
                self.sources[i] = (str(path),0)
                self.refresh_boards(moved_note(output,path) or "絵コンテを読み込みました。")
            else:
                self.status.setText(f"編集は変更していません。{self.saved_at(path,output)}")
        def render_keys(job):
            try:
                if timing:
                    return correct_motion(paths,seconds,canvas,output,True,job.check,job.message.emit,idle=timing)
                return correct_motion(paths,seconds,canvas,output,back,job.check,job.message.emit)
            finally:
                if sheet:
                    sheet.cleanup()
        self.run(render_keys,finish)

    def choose_reference(self):
        """資料絵を選ぶ。使える絵を選んだら True を返す。"""
        path, _ = QFileDialog.getOpenFileName(self, "キャラクターの資料絵", filter="画像 (*.png *.jpg *.jpeg *.webp)")
        if path:
            try:
                load_reference(path, "資料絵を読み込めません。")
            except ValueError as error:
                self.picture_error(str(error))
                return False
            self.set_reference(path)
        return bool(path)

    def wan_idle(self):
        from .wan_idle import IDLE
        from .story import wan_idle_take
        from .save_location import selected_mp4
        engine = "h3" if getting_started.h3_first() else "wan14i"
        if self.setup_offered(self.wan_idle, engine, japanese=True, gpu="「1 カットだけ作る」の「表情・待機」は、この PC でも使えます。"):
            return
        if not self.reference:
            self.choose_reference()
        if not self.reference:
            return
        ref = self.reference
        try:
            pix = QPixmap.fromImage(load_reference(ref, "資料絵を読み込めません。"))
        except ValueError as error:
            self.status.setText(str(error))
            return
        dialog = QDialog(self)
        keep_inside(dialog)
        dialog.setWindowTitle(f"全身の待機モーション  ｜  {ENGINES[engine]}")
        form = QVBoxLayout(dialog)
        preview = QLabel()
        preview.setPixmap(pix.scaled(360,220,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        form.addWidget(preview,0,Qt.AlignCenter)
        form.addWidget(QLabel("資料絵を開始フレームとして使います。動作は自由に編集できます。"))
        prompt = QPlainTextEdit()
        prompt.setTabChangesFocus(True)
        prompt.setPlainText(self.brief.toPlainText().strip() or IDLE)
        form.addWidget(prompt)
        default = QPushButton("待機の例文を使う（呼吸・視線・まばたき・風）")
        default.clicked.connect(lambda:prompt.setPlainText(IDLE))
        form.addWidget(default)
        row = QHBoxLayout()
        sizes = [(512,768),(768,512),(640,640),(832,480),(480,832)]
        size = Choice()
        size.addItems([f"{w} × {h}" for w,h in sizes])
        size.setCurrentIndex(min(range(len(sizes)),key=lambda i:abs(
            sizes[i][0]/sizes[i][1]-pix.width()/pix.height())))
        length = Whole()
        length.setRange(1,5)
        length.setValue(4)
        length.setSuffix(" 秒")
        for control in (size,length,QLabel(f"シード {self.seed.value()}")):
            row.addWidget(control)
        form.addLayout(row)
        form.addWidget(QLabel(("MiniMax のオンライン版で作ります。作る前に、料金を見せて確かめます。\n" if engine == "h3" and minimax_cloud.quality() else
                               "この PC の中で作ります。NVIDIA の GPU が要ります。\n") +
                              "出力は24 fps、無音です。"))
        ok = QPushButton("保存先を選んで生成")
        ok.clicked.connect(dialog.accept)
        form.addWidget(ok)
        if not dialog.exec():
            return
        path,_ = QFileDialog.getSaveFileName(self,"候補を保存","待機.mp4","MP4 (*.mp4)",
                                               options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        try:
            output = selected_mp4(path)
        except FileExistsError as exc:
            self.status.setText(str(exc))
            return
        action,seconds = prompt.toPlainText(),length.value()
        seed,dimensions = self.seed.value(),sizes[size.currentIndex()]
        agreed, budget = cloud_view.budget_for(self, engine, [seconds])
        if not agreed:
            self.status.setText(cloud_view.LEFT)
            return
        def work(job):
            with minimax_cloud.paying(budget):
                return wan_idle_take(ref,action,seconds,seed,dimensions,output,job.check,job.message.emit,engine)
        self.run(work,
                 lambda path:self.review_take(path,action,seconds,pix,asked=output))

    def single_take(self):
        """依頼文から 1 場面だけの脚本を作って書き出す。資料絵が無ければ、最初の絵も、ほかの場面と同じに描く。"""
        text = self.brief.toPlainText().strip()
        if not text:
            self.status.setText("上の欄に、作りたい内容を書いてください。")
            self.brief.setFocus()
            return
        try:
            self.check_picture(self.selected_engine())
        except ValueError as exc:
            self.refuse(str(exc), self.single_take)
            return
        if self.setup_offered(self.single_take, self.selected_engine(),
                              gpu=OTHER_ENGINE if self.needs_gpu() else "", after=MAKE_MOVIE):
            return
        if self.sources and QMessageBox.question(self, "1カット制作", "絵コンテを1場面に置き換えますか？") != QMessageBox.StandardButton.Yes:
            return
        path = self.choose_path()
        if not path:
            return
        self.remember_replaced()
        self.path, self.wish = path, self.request()
        self.set_output(None)
        self.set_rows((Shot(text, seconds=min(5, self.duration.value())),))
        self.start_render()

    def begin(self, brief, scenes):
        """ほかの画面で書いた文 brief を、制作依頼に入れて始める。1 回分の短い秒数が書いてあれば、scenes 個の場面が入る長さに延ばす。"""
        self.brief.setPlainText(brief)
        if self.duration.value() < scenes * 4:
            self.duration.setValue(scenes * 5)
        self.brief.setFocus()

    def sync_duration(self):
        found = duration(self.brief.toPlainText(), None)
        if found is not None:
            if self.typed is None:
                self.before_typed = self.duration.value()
            self.typed = found
            self.duration.setValue(found)
        elif self.typed is not None:
            # 「5分後」のように、打っている途中だけ長さに見えた語句で変えた秒数は、元に戻す。欄で直した秒数は変えない
            if self.duration.value() == self.typed:
                self.duration.setValue(self.before_typed)
            self.typed = None

    def request(self):
        """依頼文と、動画の長さの欄。長さは依頼文からも入るので、入れる前の秒数と一緒に扱う。"""
        return self.brief.toPlainText(), self.duration.value(), self.typed, self.before_typed

    def snapshot(self):
        shots = []
        for i, (source, take) in enumerate(self.sources):
            shots.append(Shot(self.table.item(i, 1).text(), self.table.item(i, 2).text(),
                              self.table.cellWidget(i, 3).value(), self.table.cellWidget(i, 4).currentText(),
                              take, source, None if source else self.kept[i]))
        return Story(self.brief.toPlainText(), tuple(shots), self.style.text(), self.cast.text(),
                     self.mood.currentText(), self.selected_engine(), self.seed.value(),
                     self.voice.isChecked(), self.subtitles.isChecked(), self.reference, self.join.currentText(), self.canvas.currentText(), anchor=self.anchor, looks=self.looks)

    def invalidate(self, *_):
        for i, (source, _) in enumerate(self.sources):
            if not source:
                self.table.cellWidget(i, 0).setText("未生成")
        self.refresh_steps()

    def changed(self, item):
        if item.column() == 1:
            i = item.row()
            if self.sources[i][0]:
                self.sources[i] = ("", 0)
                self.status.setText("映像指示の変更に伴い、この場面を AI 生成に切り替えました。元のファイルは残ります。")
            # 指示を変えた場面は作り直す。作成済みの映像の秒数には戻せなくなる。
            self.limit_lengths()
            self.table.cellWidget(i, 0).setText("未生成")
        self.refresh_steps()

    def update_summary(self):
        total = sum(self.table.cellWidget(i, 3).value() for i in range(len(self.sources)))
        self.summary.setText(f"{len(self.sources)} 場面  /  {total} 秒")

    def set_rows(self, shots, current=0, refresh=True):
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.sources, self.kept = [], [shot.made for shot in shots]
        self.ids = self.ids[:len(shots)] + [next(self.new_id) for _ in shots[len(self.ids):]]
        for i, shot in enumerate(shots):
            self.table.insertRow(i)
            self.sources.append((shot.source, shot.take))
            label = QLabel("素材" if shot.source else "未生成", objectName="preview")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self.table.setCellWidget(i, 0, label)
            for j, text in enumerate((shot.action, shot.words), 1):
                self.table.setItem(i, j, QTableWidgetItem(text))
            sec = Whole()
            sec.setRange(1, 10)
            sec.setValue(shot.seconds)
            sec.valueChanged.connect(self.update_summary)
            sec.valueChanged.connect(lambda _v, index=i: self.duration_changed(index))
            self.table.setCellWidget(i, 3, sec)
            fx = Choice()
            fx.addItems(FX)
            fx.setCurrentText(shot.fx)
            fx.currentIndexChanged.connect(self.refresh_steps)
            self.table.setCellWidget(i, 4, fx)
        self.table.blockSignals(False)
        if shots:
            self.table.setCurrentCell(min(current, len(shots)-1), 1)
        self.limit_lengths()
        self.refresh_length_notice()
        self.update_summary()
        self.refresh_steps()
        if refresh:
            self.refresh_boards()

    def duration_changed(self, i):
        if not self.sources[i][0]:
            self.table.cellWidget(i, 0).setText("未生成")
        # 上限以下に直した欄は、上限より長い秒数をもう入れられないようにする。
        self.limit_lengths()
        self.refresh_length_notice()
        self.refresh_steps()

    def add(self):
        shots = self.snapshot().shots
        if len(shots) < 30:
            self.set_rows(shots + (Shot("新しい場面"),), len(shots))

    def delete(self):
        shots = list(self.snapshot().shots)
        i = self.table.currentRow()
        if i >= 0:
            self.remember("場面の削除", i)
            shots.pop(i)
            self.ids.pop(i)
            self.set_rows(shots, i, refresh=False)
            # 残った場面が長すぎる知らせは、消した知らせより大事なので上書きしない
            if not self.length_notice or self.status.text() != self.length_notice:
                self.status.setText(f"場面 {i+1} を削除しました。「元に戻す」で戻せます。")
            self.refresh_boards(self.status.text())

    def forget(self):
        """「元に戻す」の記録を空にする。

        steps は、戻せる操作を古い順に並べた物。at は、今がその何番目のあとか（at から先は「やり直す」で進む分）。
        1 つの操作は（場面の印, 状態）の組。映像ができたときは状態が None で、戻すときはその場面の映像だけを替える。
        削除、AI の修正、脚本の作り直しは、反対側の状態を持ち、押すたびに今の状態と入れ替える。
        場面の番号は入れ替えと削除で変わるので、ids の印で場面を見分ける。
        takes は、場面の印ごとに、映像を決める内容を古い順に、重なりなく並べた物。今がその何番目かは、
        その場面の印を持つ操作を、at まで数えて決める（position）。だから 1 回で変わる映像は、必ず 1 場面になる。
        drafts は、takes のうち、直しただけで映像を作っていない内容。
        """
        self.steps, self.at = [], 0
        self.ids, self.takes, self.drafts = [], {}, set()
        self.looks = ()

    def turn(self, back):
        """「元に戻す」と「やり直す」の、どちらのボタンにするか。端まで進んだら、反対向きに替える。"""
        back = self.at > 0 and (back or self.at == len(self.steps)) or not self.steps
        self.undo_button.setText("元に戻す" if back else "やり直す")
        self.undo_button.setEnabled(bool(self.steps))

    def take_of(self, i, shot=None):
        """場面の内容のうち、映像を決める物だけ。素材の場所は、別のフォルダーに保存しても変わらない形にする。"""
        shot = shot or self.snapshot().shots[i]
        source = shot.source and str((self.path.parent if self.path else Path.cwd())/shot.source)
        return replace(shot, words="", fx="なし", source=source)

    def position(self, scene):
        return sum(step[0] == scene for step in self.steps[:self.at])

    def sync(self, i, ahead=True):
        """takes の今の位置を、画面の内容に合わせる。映像のある内容は、書き換えずに残す。

        ahead は、残す内容を、これから進む分に入れるか。偽なら、戻る分に入れる。"""
        scene, now = self.ids[i], self.take_of(i)
        if scene not in self.takes:
            self.takes[scene] = [now]
            self.drafts.add((scene, now))
        takes, at = self.takes[scene], self.position(scene)
        if now in takes:
            takes.insert(at, takes.pop(takes.index(now)))
            return
        if (scene, takes[at]) in self.drafts:
            self.drafts.discard((scene, takes[at]))
            takes[at] = now
        else:
            takes.insert(at + (not ahead), now)
            self.steps.insert(self.at, (scene, None))
            self.at += not ahead
        self.drafts.add((scene, now))

    def branch(self):
        """戻したあとで新しい操作をする前に、これから進む分のうち、映像ができている物だけを残す。

        取り消した案を残すと、「元に戻す」が、最初の映像ではなく、映像の無い案へ戻ってしまう。
        """
        later, self.steps[self.at:] = self.steps[self.at:], []
        for scene in dict.fromkeys(scene for scene, _ in later if scene in self.ids):
            takes, at = self.takes[scene], self.position(scene)+1
            made = [take for take in takes[at:] if (scene, take) not in self.drafts]
            self.drafts -= {(scene, take) for take in takes[at:]}
            takes[at:] = made
            self.steps += [(scene, None)]*len(made)

    def settle(self, scene):
        """これから進む分にあるこの場面の映像を、今の映像より前に移す。続けて作る映像の 1 つ前が、今の映像になる。"""
        if scene in self.takes:
            takes, later = self.takes[scene], (scene, None)
            takes.append(takes.pop(self.position(scene)))
            after = [step for step in self.steps[self.at:] if step != later]
            moved = len(self.steps) - self.at - len(after)
            self.steps[self.at:] = [later]*moved + after
            self.at += moved

    def record(self, i):
        """場面の映像ができたことを覚える。作り直しでも、指示を直した生成でも、書き出しでも同じように扱う。"""
        scene, now = self.ids[i], self.take_of(i)
        here = self.takes.setdefault(scene, [now])[self.position(scene)]
        if here == now and (scene, now) not in self.drafts:
            return
        self.branch()
        if (scene, here) not in self.drafts:
            self.settle(scene)
        self.sync(i)
        self.drafts.discard((scene, now))
        self.settle(scene)
        self.turn(True)

    def state(self, name, whole):
        return dict(name=name, whole=whole, story=self.snapshot(), ids=list(self.ids), row=self.table.currentRow(),
                    path=self.path, output=self.output, made=self.made, shared=self.shared, request=self.request())

    def remember(self, name, row=None, revised=None):
        """場面の一覧を入れ替える前に、今の状態を覚える。

        row は、削除か修正をする場面。無ければ、保存先と完成版と共通の設定も入れ替わる操作になる。
        revised は、修正したあとの場面。
        """
        self.branch()
        if revised:
            self.sync(row)
        for scene in self.ids if row is None else (self.ids[row],):
            self.settle(scene)
        self.steps.insert(self.at, (self.ids[row] if revised else None, self.state(name, row is None)))
        self.at += 1
        if revised:
            take = self.take_of(row, revised)
            self.takes[self.ids[row]].append(take)
            self.drafts.add((self.ids[row], take))
        self.turn(True)

    def remember_replaced(self):
        """脚本を丸ごと入れ替える前の状態を覚える。

        場面を全部消してあるときは、消す前の場面を引き継ぐ。空の一覧に戻しても、使い道が無いため。
        """
        deleted = self.steps[self.at-1][1] if self.at and not self.sources else None
        if deleted and deleted["whole"]:
            deleted = None
        if not (self.sources or deleted or self.path or self.output):
            self.forget()
            self.turn(True)
            return
        self.remember("脚本の作り直し")
        state = self.steps[self.at-1][1]
        if deleted:
            state.update(story=replace(state["story"], shots=self.kept_shots(deleted)), row=deleted["row"], ids=deleted["ids"])
            self.at -= 1
            del self.steps[self.at-1]
        self.ids = []
        # 依頼の欄には、もう次の依頼文が入っている。戻す場面には、そのもとになった依頼文を合わせる
        if self.wish and self.wish[0].strip() != state["request"][0].strip():
            state["request"] = self.wish

    def kept_shots(self, state):
        """覚えたあとに別のフォルダーへ保存していても、素材を見失わない形にした場面。"""
        shots, folder = state["story"].shots, state["path"] and state["path"].parent
        if not folder or not self.path or folder == self.path.parent:
            return shots
        return tuple(replace(shot, source=str(folder/shot.source)) if shot.source else shot for shot in shots)

    def undo(self):
        """操作を 1 つ戻すか、1 つやり直す。画面が変わらない操作は飛ばす。"""
        if not self.steps:
            return
        back, before = self.undo_button.text() == "元に戻す", self.snapshot()
        while True:
            scene, state = self.steps[self.at - back]
            if scene in self.ids:
                self.sync(self.ids.index(scene), False)  # 替える前に、直しただけの指示も覚える
                scene, state = self.steps[self.at - back]  # 覚えた分が、戻す操作になる
            self.at -= back
            note = self.swap(back) if state else self.change_take(scene, back)
            self.at += not back
            if self.snapshot() != before or self.at == (0 if back else len(self.steps)):
                break
        self.turn(back)
        if not state:
            following = self.steps[self.at-1][1] if back and self.at else None
            note += ("「やり直す」で、新しい映像に進めます。" if back and not self.at else
                     f"もう一度押すと、{following['name']}を元に戻します。" if following else
                     "もう一度押すと、さらに前の映像に戻せます。" if back else "")
        self.status.setText(note)
        self.refresh_boards(note)

    def change_take(self, scene, back):
        """1 つの場面だけを、隣の映像に替える。台詞と効果音と、ほかの場面は、今のまま残す。"""
        i = self.ids.index(scene)
        then = self.takes[scene][self.position(scene) + (not back)]
        shots = list(self.snapshot().shots)
        now = shots[i]
        shots[i] = replace(then, words=now.words, fx=now.fx)
        self.set_rows(shots, i, refresh=False)
        if not self.location(i).is_file():
            # 共通の設定か保存先を変えたあとは、その設定で作った映像が無い
            return (f"場面 {i+1} を{'戻しました' if back else '進めました'}が、今の設定で作った映像がありません。"
                    f"「{MAKE_SCENE}」で作れます。")
        return (f"場面 {i+1} を{'前の映像に戻しました' if back else '新しい映像に進めました'}。"
                + ("映像の指示と長さも、その映像の物です。" if (now.action, now.seconds) != (then.action, then.seconds) else ""))

    def swap(self, back):
        """覚えた状態に替え、替える前の状態を代わりに覚える。"""
        scene, state = self.steps[self.at]
        self.steps[self.at] = scene, self.state(state["name"], state["whole"])
        story, shots, what = state["story"], state["story"].shots, "場面の一覧"
        if state["whole"]:
            if state["request"][0] != self.brief.toPlainText():
                self.brief.setPlainText(state["request"][0])
                self.duration.setValue(state["request"][1])
                self.typed, self.before_typed = state["request"][2:]
                what = "場面の一覧と依頼文"
            self.wish = self.request()
            self.path, self.shared = state["path"], state["shared"]
            self.cast.setText(story.cast)
            self.style.setText(story.style)
            self.looks = story.looks
            self.anchor = story.anchor
            if story.engine in GONE_ENGINES or self.selected_engine() in GONE_ENGINES:
                # 旧映像の名前・資料絵の指紋に関わる設定も同じ状態へ戻す。
                loading, self.loading = self.loading, True
                try:
                    self.set_reference(story.reference)
                    self.select_story_engine(story.engine)
                    self.seed.setValue(story.seed)
                    self.canvas.setCurrentText(story.canvas)
                    self.join.setCurrentText(story.join)
                finally:
                    self.loading = loading
            self.mood.setCurrentText(story.mood)
            self.voice.setChecked(story.voice)
            self.subtitles.setChecked(story.subtitles)
        else:
            # 映像を作った場面は、そのあとの直しと映像を残す。替えるのは、削除か修正をした場面だけにする
            kept = {k: shot for k, shot in zip(self.ids, self.snapshot().shots) if k in self.takes and k != scene}
            shots = tuple(kept.get(k, shot) for k, shot in zip(state["ids"], self.kept_shots(state)))
        self.ids = list(state["ids"])
        self.set_rows(shots, max(state["row"], 0), refresh=False)
        if state["whole"]:
            self.output, self.made = state["output"], state["made"]
            self.play.setEnabled(bool(self.output))
            self.edit.setEnabled(bool(self.output))
            self.refresh_steps()
        return f"{what}を元に戻しました。" if back else f"{what}をやり直しました。"

    def move_row(self, delta):
        shots = list(self.snapshot().shots)
        i = self.table.currentRow()
        if i >= 0 and 0 <= i+delta < len(shots):
            shots.insert(i+delta, shots.pop(i))
            self.ids.insert(i+delta, self.ids.pop(i))
            self.set_rows(shots, i+delta)

    def pick(self):
        i = self.table.currentRow()
        if i >= 0:
            path, _ = QFileDialog.getOpenFileName(self, "映像を選ぶ", filter="動画 (*.mp4 *.mov *.mkv *.webm)")
            if path:
                try:
                    source_codec(path)
                except (ValueError, RuntimeError) as exc:
                    self.status.setText(str(exc))
                    return
                self.sources[i] = (path, 0)
                self.limit_lengths()
                self.refresh_boards()

    def location(self, i):
        story = self.snapshot()
        shot = story.shots[i]
        folder = self.path.parent if self.path else Path.cwd()
        return folder/shot.source if shot.source else visual_path(story, shot, folder)

    def play_shot(self, row, column):
        if column == 0:
            self.play_video(self.location(row))

    def movie_content(self, story):
        """動画に出る内容。別のフォルダーに保存しても変わらないよう、素材と資料絵の場所は絶対パスにして比べる。"""
        return content(story, self.path and self.path.parent)

    def finished_is_current(self):
        """完成版があり、書き出したあとに内容を変えていないか。"""
        return bool(self.output) and self.movie_content(self.snapshot()) == self.made

    def finished_is_wanted(self):
        """書き出したあとに内容を変えていたら、変える前の動画だと伝えて、開くかどうかを聞く。"""
        if self.finished_is_current():
            return True
        b = QMessageBox.StandardButton
        return QMessageBox.question(
            self, "変える前の動画です",
            "書き出したあとに、脚本や設定を変えています。\nこの動画に、変えた内容は入っていません。\n\n"
            "変えた内容の動画は「全場面を書き出す」で作れます。変える前の動画を開きますか？",
            b.Yes | b.No, b.No) == b.Yes

    def play_finished(self):
        if self.finished_is_wanted():
            self.play_video(self.output)

    def play_video(self, path):
        if path and path.is_file():
            Playback(str(path), self, temporary=False).exec()
        else:
            self.status.setText("この場面はまだ生成されていません。「この場面を生成」で作れます。")

    def edit_movie(self):
        if not self.finished_is_wanted():
            return
        from .studio import Studio
        dialog = Studio(self.parent()._settings, self)
        try:
            movie, moved = Movie.load_moved(self.output.with_suffix(".movie.json"))
            dialog.movie = dialog.saved = movie
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.status.setText(str(exc))
            dialog.deleteLater()
            return
        dialog.refresh(0)
        dialog.tell_moved(moved)
        dialog.exec()
        dialog.deleteLater()

    def may_replace(self):
        if self.only_idle and not self.sources or self.saved == self.snapshot():
            return True
        b = QMessageBox.StandardButton
        answer = QMessageBox.question(self, "脚本の変更", "現在の脚本を保存しますか？",
                                      b.Save | b.Discard | b.Cancel, b.Cancel)
        return answer == b.Discard or (answer == b.Save and self.save())

    def example(self):
        self.open_file(Path(__file__).resolve().parents[1]/"examples"/"rain"/"雨宿り.story.json")

    def open_file(self, path=None):
        if not path:
            last = self.last_story()
            path, _ = QFileDialog.getOpenFileName(self, "脚本を開く", str(last.parent) if last else "", "脚本 (*.story.json)")
        if not path or not self.may_replace():
            return
        try:
            story = Story.load(path)
            output = finished_movie(path, story)
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
            self.status.setText(str(exc))
            return
        if self.done_text and self.status.text() in (self.done_text, STALE):
            self.status.setText("")  # 前の脚本の知らせを、開いた脚本の物に見せない
        self.done_text = ""
        self.withdraw_drawing(True)
        self.engine_picked = False
        self.forget()
        self.turn(True)
        self.path, self.looks = Path(path), story.looks
        self.anchor = story.anchor
        self.brief.setPlainText(story.brief)
        self.shared = shared_design(story.brief)
        self.cast.setText(story.cast)
        self.style.setText(story.style)
        self.mood.setCurrentText(story.mood)
        # 生成方式を戻す間は、前の脚本の場面が表に残っている。その場面の長さを知らせない。
        self.loading = True
        try:
            self.set_reference(str((self.path.parent / story.reference).resolve()) if story.reference else "")
            self.select_story_engine(story.engine)
        finally:
            self.loading = False
        self.join.setCurrentText(story.join)
        self.canvas.setCurrentText(story.canvas)
        self.seed.setValue(story.seed)
        self.voice.setChecked(story.voice)
        self.subtitles.setChecked(story.subtitles)
        self.set_rows(story.shots, refresh=False)
        if story.engine not in GONE_ENGINES:
            self.looks = settled_looks(self.snapshot(), self.path.parent)  # 1 つ目の場面を書き直しても、できている場面を見失わない
        self.saved, self.wish = self.snapshot(), self.request()
        self.remember_last()
        if output is None and self.path.name == "雨宿り.story.json":
            output = self.path.parent / "作品-01.mp4"
            if not (output.is_file() and output.with_suffix(".movie.json").is_file()):
                output = None
        self.set_output(output)
        ready = [i for i in range(len(self.sources)) if self.location(i).is_file()]
        for i in ready:
            if not self.sources[i][0]:
                self.record(i)
        made = len(ready)
        note = "絵コンテを読み込みました。"
        if story.engine in GONE_ENGINES:
            note += f" 旧生成モデル {story.engine} を保持しています。新規作成には生成モデルを選び直してください。"
        elif 0 < made < len(self.sources):
            note += f"{len(self.sources)} 場面のうち {made} 場面の映像ができています。「全場面を書き出す」で、続きから作れます。"
        if self.status.text() == self.offer:
            self.status.setText("")  # もう開いたので、続きを勧める文を残さない
        if story.engine in GONE_ENGINES:
            self.status.setText(note)  # 絵コンテが無くても、明示選択が必要なことを知らせる
        self.refresh_boards(note)

    def last_story(self):
        """最後に保存したか開いた脚本。消したか、読めない場所にあるときは None。"""
        settings = getattr(self.parent(), "_settings", None)
        name = settings.value(LAST_STORY, "", type=str) if settings is not None else ""
        try:
            return Path(name) if name and Path(name).is_file() else None
        except (OSError, ValueError):
            return None

    def remember_last(self):
        settings = getattr(self.parent(), "_settings", None)
        if settings is not None and self.path.name != "雨宿り.story.json":  # 見本は、続きを作る物ではない
            settings.setValue(LAST_STORY, str(self.path.resolve()))

    def resume_last(self):
        if last := self.last_story():
            self.open_file(last)
        else:
            self.status.setText("脚本が見つかりません。「脚本を開く」で選んでください。")

    def choose_path(self):
        name, _ = QFileDialog.getSaveFileName(self, "脚本と素材の保存場所", "短編.story.json", "脚本 (*.story.json)")
        if not name:
            return None
        path = Path(name if name.endswith(".story.json") else name+".story.json")
        if name != str(path) and path.exists() and QMessageBox.question(
                self, "脚本の保存", f"{path.name} を上書きしますか？") != QMessageBox.StandardButton.Yes:
            return None
        return path

    def save(self, copy=False):
        story = self.snapshot()
        path = self.path
        if not path or copy or path.name == "雨宿り.story.json":
            path = self.choose_path()
            if not path:
                return False
            if self.path and self.path.parent != path.parent:
                story = replace(story, shots=tuple(replace(s, source=str(self.path.parent/s.source))
                                                    if s.source else s for s in story.shots))
        try:
            story.save(path)
        except (OSError, ValueError) as exc:
            self.status.setText(str(exc))
            return False
        elsewhere = self.path and self.path.parent != path.parent
        self.path = path
        self.sources = [(s.source, s.take) for s in story.shots]
        for i in range(len(self.sources)) if elsewhere else ():
            if not self.location(i).is_file():  # 生成した場面の映像は、保存先のフォルダーで作り直す
                self.table.cellWidget(i, 0).setText("素材" if self.sources[i][0] else "未生成")
        self.saved, self.wish = story, self.request()
        self.remember_last()
        self.status.setText(f"保存しました  {path}")
        return True

    def check_picture(self, engine, folder=""):
        """資料絵が要る作り方で資料絵が無ければ、大きな取得に同意してもらう前に断る。

        この PC で動かない作り方なら、絵を選んでも作れないので、何も言わずに、その理由を伝える側に任せる。"""
        if not getting_started.engine_blocked(engine):
            picture_file(engine, self.reference, folder)

    def plan(self, auto=False):
        """依頼文から脚本を作る。auto は続けて書き出すか。"""
        brief = self.brief.toPlainText().strip()
        seconds = self.duration.value()
        engine = self.selected_engine()
        if not brief:
            self.status.setText("上の欄に、作りたい内容を書いてください。")
            self.brief.setFocus()
            return
        try:
            # 作れない長さは、置き換えの確認や保存先を聞く前に断る。
            check_plan_length(seconds, engine)
            if auto:
                self.check_picture(engine)
        except ValueError as exc:
            self.refuse(str(exc), lambda: self.plan(auto))
            return
        # 脚本だけなら GPU は要らない。続けて書き出すときは、脚本ができるまで待たせてから聞かないように、
        # 映像まで作れるかと、映像のモデルの大きさも、ここでまとめて伝える
        if self.setup_offered(lambda: self.plan(auto), engine if auto else "", writer=True,
                              gpu=OTHER_ENGINE if auto and self.needs_gpu() else "",
                              after=MAKE_MOVIE if auto else "続けて脚本を作ります。"):
            return
        if self.sources and QMessageBox.question(
                self, "脚本を作り直す", "現在の場面を新しい案に置き換えますか？\n\n"
                "手で直した内容は、新しい案ができたあとに「元に戻す」で戻せます。書き出し済みの動画は残ります。") != QMessageBox.StandardButton.Yes:
            return
        destination = self.choose_path() if auto else None
        if auto and not destination:
            return
        def finish(shots):
            self.remember_replaced()
            self.path, self.wish = destination, self.request()
            options = direction(brief)
            if "mood" in options:
                self.mood.setCurrentText(options["mood"])
            if "voice" in options:
                self.voice.setChecked(options["voice"])
            if "subtitles" in options:
                self.subtitles.setChecked(options["subtitles"])
            # 依頼文の登場人物と舞台を、全場面に共通の欄に入れる。利用者が書いた欄は変えない。
            # 入れ替えるのは、初期値のままの欄と、前の依頼文から入れた文のままの欄だけ。
            design = shared_design(brief)
            for field, initial, before, text in zip((self.cast, self.style), ("", LIGHT), self.shared, design):
                if field.text().strip() in ("", initial, before):
                    field.setText(text)
            self.shared = design
            self.set_output(None)
            self.looks = ()
            self.set_rows(shots, refresh=False)
            self.status.setText("脚本案を作成しました。各場面の指示や台詞を確認してください。AI の案が足りない所は、依頼文で補っています。")
            if auto:
                self.start_render()
                if not self.job:
                    call_attention(self)  # 続けて書き出せなかった。待っている人が、理由を読んで直せるように
            else:
                self.refresh_boards(self.status.text())
        self.again = f"「{'依頼から一括制作' if auto else 'AI で脚本を作成'}」で、もう一度始められます。"
        self.quiet = auto  # 一括制作では、続く書き出しが終わってから知らせる
        self.run(lambda job: write_plan(brief, seconds, job.check, job.message.emit, engine=engine), finish)

    def revise(self):
        i = self.table.currentRow()
        if i < 0:
            return
        if self.setup_offered(self.revise, writer=True, after="続けて、直したい内容を聞きます。"):
            return
        story = self.snapshot()
        shot = story.shots[i]
        note, ok = QInputDialog.getText(self, "この場面の修正", "変更したい内容を入力してください")
        if not ok or not note.strip():
            return
        brief = f"この一場面のみを修正。元の映像：{shot.action}。修正内容：{note}。台詞：{shot.words}"
        def finish(shots):
            proposal = shots[0]
            # AI の答えを使えずに作った案は、AI が考えた案として見せない。
            fallback = ("AI の案を使えなかったため、元の映像の指示に修正内容を足した案です。\n\n"
                        if proposal.action == joined_revision(shot.action, note) else "")
            def compare(name, before, after):
                if before == after:
                    return f"{name}\n変わりません：{before or 'なし'}\n\n"
                return f"{name}\n元：{before or 'なし'}\n案：{after or 'なし'}\n\n"
            text = (f"場面 {i+1} の修正案です。\n\n" + compare("映像の指示", shot.action, proposal.action)
                    + compare("台詞", shot.words, proposal.words)
                    + f"{fallback}この案を採用しますか？「いいえ」を選ぶと、元のままにします。")
            if QMessageBox.question(self, "修正案", text) == QMessageBox.StandardButton.Yes:
                changes = list(story.shots)
                changes[i] = replace(shot, action=proposal.action, words=proposal.words,
                                     source="", made=None, take=(shot.take+1)%10000)
                while self.take_of(i, changes[i]) in self.takes.get(self.ids[i], ()):
                    changes[i] = replace(changes[i], take=(changes[i].take+1)%10000)  # 前に作った映像を出し直さない
                self.remember("AI の修正", i, changes[i])
                self.set_rows(changes, i, refresh=False)
                self.status.setText("修正案を反映しました。「この場面を生成」で確認できます。")
                self.refresh_boards(self.status.text())
            else:
                self.status.setText("修正案を使わず、元のままにしました。")
        self.again = "場面は元のままです。「AI に修正依頼」で、もう一度頼めます。"
        self.run(lambda job: write_plan(brief, shot.seconds, job.check, job.message.emit, count=1), finish)

    def set_output(self, path, story=None):
        self.output = path
        self.made = self.movie_content(story or self.snapshot()) if path else None  # 動画を作ったときの内容
        self.play.setEnabled(bool(path))
        self.edit.setEnabled(bool(path))
        self.refresh_steps()

    def render_needs_visuals(self, row):
        """書き出しで、生成モデルに映像を作らせる場面があるか。"""
        story = self.snapshot()
        folder = self.path.parent if self.path else None
        shots = story.shots if row is None else story.shots[row:row+1]
        return any(not shot.source and not (folder and visual_path(story, shot, folder).exists()) for shot in shots)

    def render_needs_ai(self, row):
        """書き出しに AI を使うか。映像も音もそろっている脚本は、AI の準備が無くても書き出せる。"""
        if self.render_needs_visuals(row):
            return True
        story = self.snapshot()
        folder = self.path.parent if self.path else None
        shots = story.shots if row is None else story.shots[row:row+1]
        if row is not None:
            return False
        if not folder or not all(voice_path(story, shot, folder).is_file() for shot in shots):
            return True
        score = f"music-{key(story.mood, sum(shot.seconds for shot in shots))}.wav"
        return story.mood != "なし" and not (folder/"素材"/score).exists()

    def another_take(self, story, row):
        """作成済みの場面なら、同じ指示で別の映像になるテイクに替えた脚本を返す。作る物がまだ無い場面なら None。

        同じテイクのままでは、作成済みの映像をそのまま使う。前に戻したテイクも、映像があれば飛ばす。"""
        shot = story.shots[row]
        if shot.source or not self.path or not visual_path(story, shot, self.path.parent).exists():
            return None
        # 前の生成モデルで作った場面も、今の生成モデルで作り直す。同じ生成モデルなら、同じ映像にならないテイクから探す
        same = usable(story, shot, self.path.parent) and shot.made.engine == story.engine
        shot, take = replace(shot, made=None), (shot.take+same) % 10000
        while visual_path(story, replace(shot, take=take), self.path.parent).exists():
            take = (take+1) % 10000
        return replace(story, shots=story.shots[:row] + (replace(shot, take=take),) + story.shots[row+1:])

    def charged_lengths(self, story, folder, row, remade):
        """書き出しで新しく作る場面の、秒数の並び。row は選んでいる場面だけを作るときの番号、remade は作り直しか。"""
        return [shot.seconds for i, shot in enumerate(story.shots) if (row is None or i == row) and not shot.source and
                (remade or not folder or not visual_path(story, shot, folder).is_file())]

    def start_render(self, single=False):
        """書き出す。single は選んでいる場面だけか。作成済みの場面を選んでいるときは、その場面を作り直す。"""
        row = self.table.currentRow() if single else None
        scene = self.ids[row] if single and 0 <= row < len(self.ids) else None

        def again():
            if scene in self.ids:  # 待つ間に別の場面を選んでいても、頼まれた場面を作る
                self.table.setCurrentCell(self.ids.index(scene), 1)
            if not single or scene in self.ids:
                self.start_render(single)
        named = False
        if row == -1 or not self.sources:
            self.status.setText("先に場面を追加してください。")
            return
        try:
            # 作れない場面は、準備や大きな取得に同意してもらう前に断る。
            story = self.snapshot()
            story.validate()
            folder = self.path.parent if self.path else ""
            remade = self.another_take(story, row) if single else None
            story = remade or story
            named = True
            story.check_engine(row, folder or None)
            story.check_lengths(row, folder or None)
            if any(not shot.source and not (folder and usable(story, shot, folder) and shot.made.engine in GONE_ENGINES)
                   for shot in (story.shots if row is None else story.shots[row:row+1])):
                self.check_picture(story.engine, folder)
        except ValueError as exc:
            self.select_named_scene(str(exc))
            self.refuse(str(exc), again) if named else self.status.setText(str(exc))
            return
        remake = scene if remade else None
        visuals = bool(remade) or self.render_needs_visuals(row)
        gpu = OTHER_ENGINE if visuals and self.needs_gpu() else ""
        engine = self.selected_engine() if visuals else ""
        if (remade or self.render_needs_ai(row)) and self.setup_offered(lambda: self.start_render(single), engine, gpu=gpu,
                                                                        after=MAKE_MOVIE, draw=again, remake=remake):
            return
        agreed, budget = cloud_view.budget_for(self, engine, self.charged_lengths(story, folder, row, bool(remade)))
        if not agreed:
            self.status.setText(cloud_view.LEFT)
            return
        if story.engine not in GONE_ENGINES:
            self.looks = settled_looks(story, folder)
        if not self.save():
            return
        story, folder = self.snapshot(), self.path.parent
        blended = ({i for i, shot in enumerate(story.shots, 1) if story.engine not in GONE_ENGINES
                    and not (usable(story, shot, folder) and shot.made.engine in GONE_ENGINES)
                    and is_blended(visual_path(story, shot, folder))}
                   if row is None else set())
        same = None  # 重ね合わせの映像を今の作り方で作り直すための、今と同じテイクの脚本
        if remade:
            same = story if is_blended(self.location(row)) else None
            story = self.another_take(story, row) or story
        def work(job):
            with minimax_cloud.paying(budget):
                if same:
                    path = produce(same, folder, job.check, job.message.emit, row, job.board)
                    if not is_blended(path):
                        return path
                return produce(story, folder, job.check, job.message.emit, row, job.board)
        def finish(path):
            if same and path.name == self.location(row).name:
                self.status.setText(f"場面 {row+1} を、同じシードのまま、{f'「{fine_choice.NAME}」の映像' if story.engine == 'fine' else 'なめらかに動く映像'}にしました。「この場面を再生」で見られます。"
                                    f"別の映像にしたいときは、もう一度「{REMAKE_SCENE}」を押してください。"
                                    + ("動画に入れるには「全場面を書き出す」を押してください。" if self.output else ""))
                return
            if remade:
                # 表のテイクは、できてから替える。止めたときと失敗したときに、前の映像を見失わせない
                self.sync(row)
                self.drafts.discard((self.ids[row], self.take_of(row)))
                self.sources[row], self.kept[row] = ("", story.shots[row].take), None
                self.record(row)
                if self.save():
                    self.status.setText(f"場面 {row+1} を作り直しました。「この場面を再生」で見られます。前の映像には「元に戻す」で戻せます。"
                                        + ("動画に入れるには「全場面を書き出す」を押してください。" if self.output else ""))
                return
            if single:
                earlier = self.at and self.steps[self.at-1] == (self.ids[row], None)
                if earlier:  # 画風などを変えたあとは、前の映像が今の設定に合わない
                    shot = self.takes[self.ids[row]][self.position(self.ids[row])-1]
                    earlier = (Path(shot.source) if shot.source else visual_path(self.snapshot(), shot, folder)).is_file()
                self.status.setText(f"場面 {row+1} を作りました。「この場面を再生」で見られます。"
                                    + ("前の映像には「元に戻す」で戻せます。" if earlier else ""))
                return
            self.set_output(path, story)
            silent = "、".join(map(str, silent_scenes(story, folder)))
            note = f"場面 {silent} の台詞は読み上げられないため、無音です。" if silent else ""
            if before := "、".join(map(str, made_before(story, folder))):
                note += f"場面 {before} は、前の版で作った映像です。人や場所をほかの場面とそろえるには、その場面を選んで「{REMAKE_SCENE}」を押してください。"
            link = escape(QUrl.fromLocalFile(str(path.parent)).toString(QUrl.ComponentFormattingOption.FullyEncoded))
            moved = moved_note(folder/path.name, path).partition("\n")[0]  # 場所は、この文の終わりに出る
            told = f"書き出しました。{moved}{note}「完成版を再生」で、顔・衣装・動作をご確認ください。  "
            self.done_text = f'{escape(told)}<a href="{link}" style="color:#62e4c4">保存先を開く</a>  {escape(str(path))}'
            self.status.show_linked(self.done_text, f"{told}{path}")
        self.again = (f"前の映像は、そのまま使えます。「{REMAKE_SCENE}」で、もう一度作れます。" if remade
                      else f"「{MAKE_SCENE}」で、もう一度作れます。" if single
                      else "「全場面を書き出す」で、続きから作れます。できた場面は作り直しません。")
        pending = {} if single else {i: shot.seconds for i, shot in enumerate(story.shots, 1)
                                     if not shot.source and (i in blended or not visual_path(story, shot, folder).exists())}
        self.fresh = () if remade else (row,) if single else tuple(i-1 for i in pending)
        self.exit = story.engine, again, remake
        self.run(work, finish, scenes=0 if single else len(story.shots), pending=pending)

    def refresh_boards(self, note="絵コンテを読み込みました。"):
        """作成済みの場面の絵を並べる。note は、読み込みが終わったあとに状況の欄に残す文。"""
        paths = [(i, self.location(i)) for i in range(len(self.sources))]
        paths = [(i, path) for i, path in paths if path.is_file()]
        if paths and not self.job:
            def load(job):
                for i, path in paths:
                    job.board(i, str(path))
            self.quiet = True  # 絵を並べるだけの短い処理
            self.run(load, lambda _: self.status.setText(note))

    def image(self, i, data):
        pix = QPixmap()
        if pix.loadFromData(data):
            self.table.cellWidget(i, 0).setPixmap(pix.scaled(126, 72, Qt.AspectRatioMode.KeepAspectRatio,
                                                           Qt.TransformationMode.SmoothTransformation))

    def cancel(self):
        if self.job:
            self.job.requestInterruption()
            self.stop.setEnabled(False)
            self.status.setText("中止しています。今の処理が区切れるまでお待ちください。")

    def start_scene(self, number):
        """次の場面に進んだ。映像を作った場面だけを、1 場面にかかる時間の目安に数える。"""
        now = monotonic()
        if done := self.pending.pop(self.scene_now, 0):
            spent, seconds = self.scene_pace
            self.scene_pace = spent + now - self.scene_began, seconds + done
        self.scene_now, self.scene_began = number, now

    def time_left(self):
        """全部の場面の映像がそろうまでの、時間の目安。モデルと PC で大きく違うので、この書き出しで測った速さだけを使う。"""
        spent, seconds = self.scene_pace
        if not seconds:
            return "　1 場面できると、時間の目安が出ます。" if len(self.pending) > 1 else ""
        if not self.pending or spent <= 10:
            return ""
        now = self.pending.get(self.scene_now, 0)
        later = sum(self.pending.values()) - now
        current = max(0, spent/seconds*now - (monotonic()-self.scene_began)) if now else 0
        return "　映像がそろうまでの目安　" + rest_text(spent/seconds*later + current)

    def progress_message(self, text):
        """作成中の知らせを出す。細かい進み具合の間も、何場面目かが分かるようにする。"""
        if self.job and self.job.isInterruptionRequested():
            return
        if found := re.fullmatch(r"場面 (\d+) / \d+", text):
            self.scene_text = text
            self.start_scene(int(found[1]))
            text += self.time_left()
            if self.bar.maximum():
                self.bar.setValue(int(found[1])-1)
        elif text.startswith("映像と音声を同期中"):
            self.scene_text = ""  # 全部の場面がそろい、1 本にまとめ始めた
            if self.bar.maximum():
                self.bar.setValue(self.bar.maximum()-1)
        elif self.scene_text:
            text = f"{self.scene_text}  {text}{self.time_left()}"
        self.status.setText(f"{text}\n{CLOSE_NOTE}" if self.close_asked else text)

    def run(self, fn, done, scenes=0, pending=None):
        """fn を別のスレッドで動かし、終わったら done(結果) を呼ぶ。scenes は、進み具合の棒に使う場面の数。
        pending は、これから映像を作る場面の番号と秒数（時間の目安に使う）。

        やり直し方を添えたい処理は、呼ぶ前に again を決める。うまく終わったことを、ほかの作業をしている人に
        知らせなくてよい処理は、呼ぶ前に quiet を立てる（失敗は、いつも知らせる）。"""
        if self.job:
            return
        self.scene_text, self.close_asked = "", False
        self.pending, self.scene_now, self.scene_pace = dict(pending or {}), 0, (0., 0)
        # 場面のあとに 1 本にまとめる処理が残るので、その分を足す。場面の数が無い処理は、動いている印だけを出す
        self.bar.setRange(0, scenes+1 if scenes else 0)
        self.bar.setValue(0)
        self.bar.show()
        self.status.setText("準備しています…")
        self.form.setEnabled(False)
        self.finish.setEnabled(False)
        self.pick_button.setEnabled(False)
        self.stop.setEnabled(True)
        self.stop.show()
        self.job = ProductionJob(fn, self)
        self.job.message.connect(self.progress_message)
        self.job.image.connect(self.image)
        self.on_ready = done
        self.job.finished.connect(self.finished_job)
        self.job.start()

    def finished_job(self):
        job, self.job = self.job, None
        again, self.again = self.again, ""
        quiet, self.quiet = self.quiet, False
        fresh, self.fresh = self.fresh, ()
        way, self.exit = self.exit, None
        self.form.setEnabled(True)
        self.finish.setEnabled(True)
        self.pick_button.setEnabled(True)
        self.stop.hide()
        self.bar.hide()
        job.deleteLater()
        for i in fresh:  # 途中で止まっても、できた映像は覚える
            if not self.sources[i][0] and self.location(i).is_file():
                self.record(i)
        if not job.stopped and (job.error or not quiet):
            call_attention(self)  # on_ready は確認の窓を出して待つことがあるので、その前に知らせる
        if job.error:
            where = f"{self.scene_text} で止まりました。" if self.scene_text and not job.stopped else ""
            text = "\n".join(filter(None, (where+job.error, again)))
            if way and where and self.gpu_failed(way[0], job.error):
                self.offer_drawing(text, *way[1:])
            else:
                self.status.setText(text)
            if not job.stopped:
                self.select_named_scene(where+job.error)
            if self.only_idle:
                self.tell_chat(where+job.error)  # やり直し方は、この窓で送るときだけの物なので、共通の会話には書かない
        else:
            self.on_ready(job.result)
        self.refresh_steps()

    @staticmethod
    def gpu_failed(engine, error):
        """場面の作成の失敗が GPU の理由で、AI 作画なら続けられるか。"""
        from .desktop import gpu_to_blame
        from .getting_started import GPU_ENGINES, can_draw
        return (engine == "h3" or engine in GPU_ENGINES and gpu_to_blame(error)) and can_draw()

    def select_named_scene(self, text):
        """「場面 N」で始まる失敗の文なら、その場面をすぐ直せるように選ぶ。

        選んだ場面に効くボタンが、別の場面に効かないようにするため。"""
        found = re.match(r"場面 (\d+)", text)
        if found and 1 <= int(found[1]) <= len(self.sources):
            self.table.setCurrentCell(int(found[1])-1, 1)

    def reject(self):
        if self.job:
            # 閉じると作成が途中で切れる。黙って無視すると固まって見えるので、閉じ方を残す
            if not self.job.isInterruptionRequested():
                if not self.close_asked:
                    self.status.setText(f"{self.status.text()}\n{CLOSE_NOTE}")
                self.close_asked = True
            return
        if self.may_replace():
            super().reject()
