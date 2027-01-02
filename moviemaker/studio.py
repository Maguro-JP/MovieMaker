"""素材を切ってつなぎ、字幕と音を入れる動画編集画面。"""
from dataclasses import replace
import os
from pathlib import Path
import re

from PySide6.QtGui import QColor
from PySide6.QtCore import QEvent, QEventLoop, Qt, QThread, QUrl, Signal, QSize
from PySide6.QtGui import QDesktopServices, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QAbstractItemView, QMessageBox, QPlainTextEdit,
    QAbstractSpinBox, QPushButton, QScrollArea, QSplitter, QSizePolicy,
    QTabWidget, QVBoxLayout, QWidget,
)

from .cutting import JOINS, COLORS, EFFECTS, LETTERS, POSITIONS, SIZES, TURNS, GLIDES, Movie, probe_all, render, continue_movie, same_motion
from .edit_length import seconds_of
from .fields import Choice, ChosenWheel, Decimal, Whole
from .getting_started import call_attention
from .gpu_setup import awake_while
from .movie_player import SLOW_NOTE, MediaStatus, MoviePlayer, PlaybackState
from .playback import Playback, SeekBar, takes_space
from .window_fit import fit, keep_inside, room
from . import backward, cloud_view, freeze, getting_started, loudness, minimax_cloud, scene_tone, silence
from .save_location import (existing_folder, moved_note, picking_folder, project_name, remember_picked, remember_video,
                            save_error_message, save_suggestion, selected_mp4, work_folder)


# 立ち絵の待機で、前の動画があり資料絵が無いときに、編集画面の「制作チャット」に「生成: 」の文が届いたときの案内。
PORTRAIT_PICTURE_NOTICE = ("立ち絵の待機で新しい動画を作るときは、編集画面を閉じて、資料絵を選んでから、"
                           "チャットに「生成: 」に続けて指示を送ってください。")
# 資料絵を選ぶ窓を取り消したときの返事。入口のチャットと同じ言葉にする。
NO_ARTWORK_NOTICE = "資料絵を選んでから送信してください。"
# 「続き」「間」を作る窓のモデル（画面の名前, 生成モデル）
MOTION_MODELS = (("MiniMax H3", "h3"), ("Wan 2.2 A14B", "wan14i"))
MOTION_NOTE = "生成区間は無音です。要るモデルがまだ無いときは、大きさを見せてから取得します。NVIDIA の GPU が要ります。"

# 作成中に閉じようとした人への案内。短編の画面（story_view.py）と同じ文にする
CLOSE_NOTE = "作成中です。閉じるには、先に「中止」を押してください。"


def clock(ms):
    minutes, rest = divmod(round(ms), 60000)
    return f"{minutes:02d}:{rest / 1000:05.2f}"


class Button(QPushButton):
    """マウスで押されたことも知らせるボタン。clicked は、キーで押したときとの区別が付かない。"""
    mouse_clicked = Signal()

    def mouseReleaseEvent(self, event):
        inside = event.button() == Qt.MouseButton.LeftButton and self.isDown()  # 押したまま外へ出て離したときは、押したことにならない
        super().mouseReleaseEvent(event)
        if inside:
            self.mouse_clicked.emit()


def button(layout, title, callback, primary=False):
    control = Button(title, objectName="export" if primary else "")
    control.setAutoDefault(False)
    control.clicked.connect(callback)
    layout.addWidget(control)
    return control


def choices(values):
    box = Choice()
    box.addItems(list(values))
    return box


def number(low, high, suffix="", decimals=0):
    box = Decimal() if decimals else Whole()
    if decimals:
        box.setDecimals(decimals)
        box.setSingleStep(.05)
    box.setRange(low, high)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)
    return box


class Encode(QThread):
    stage = Signal(str)

    def __init__(self, movie, path, preview, parent):
        super().__init__(parent)
        self.movie, self.path, self.preview = movie, path, preview
        self.error = self.moved = ""

    @awake_while
    def run(self):
        try:
            saved = render(self.movie, self.path, self.stage.emit, self.isInterruptionRequested, self.preview)
            if saved:
                self.moved, self.path = moved_note(self.path, saved), saved
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class SoundJob(Encode):
    """素材を読んで、編集を直す（options は、直した動画と返事と、あれば選んでおく番号を返す関数）。長い素材では数秒かかるので、画面を止めないように裏で読む。"""
    result = None

    def run(self):
        try:
            self.result = self.options(self.movie, self.isInterruptionRequested, self.stage.emit)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class MotionJob(Encode):
    warning = ""
    budget = None  # 有料のオンライン版で作るときの、利用者が同意した料金

    @awake_while
    def run(self):
        try:
            row, bridge, prompt, seconds, engine, auto = self.options
            source = self.movie
            if self.loop:
                source = replace(source, clips=source.clips + source.clips[:1])
            with minimax_cloud.paying(self.budget):
                self.result = continue_movie(source, row, self.path, bridge, prompt, seconds,
                                             engine, self.stage.emit, self.isInterruptionRequested, auto)
            if self.result is not None:
                self.moved = moved_note(self.path, self.result.path)
                from .media_check import clipping_warning
                self.warning = clipping_warning(self.result.path)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class SameMotionJob(Encode):
    """前後のクリップに重なる動きがあるかだけを、画面を止めずに確かめる。結果は same に入れる。"""
    result, same = None, False

    def __init__(self, movie, row, parent):
        super().__init__(movie, "", False, parent)
        self.options = (row, True)

    def run(self):
        try:
            self.same = same_motion(self.movie, self.options[0], self.stage.emit, self.isInterruptionRequested)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class Studio(QDialog):
    def __init__(self, settings, parent):
        super().__init__(parent)
        self.settings = settings
        self.movie = self.saved = Movie()
        self.undo_stack, self.redo_stack = [], []
        self.scene_seconds = ()  # 場面をつないで作った動画なら、場面ごとの秒数。チャットの「2番目の場面」を探すのに使う
        self.job = self.temp = self.clipboard = None
        self.stage_text, self.close_asked = "", False  # 作成中の進み具合と、その間に閉じようとしたか
        self._from_lane = False  # 「＋ 字幕」を押して、字幕の欄へ移ったところか
        self.exported = None  # 最後に書き出した編集と、その動画の場所
        self.edit_file = ""  # 利用者が名前を付けて保存したか、開いた編集のファイル
        self.typing = None  # 続けて変えている欄と区間。続きの変更を、「元に戻す」の 1 回分にまとめる
        self.composed = ""  # 日本語入力で、いま決めた文字。貼り付けと区別する
        self.syncing = False
        self.names = []  # 窓が狭いときに、短い名前に替える物
        self.narrow = False
        self.setWindowTitle("動画編集  |  MovieMaker")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        # 画面より大きいと、下の書き出すボタンが画面の外に出る
        self.resize(QSize(1130, 770).boundedTo(room(self)))
        self.setAcceptDrops(True)
        root = QVBoxLayout(self)
        self.workspace = QWidget()
        root.addWidget(self.workspace, 1)
        main = QVBoxLayout(self.workspace)
        main.setContentsMargins(4, 4, 4, 0)
        top = QHBoxLayout()
        main.addLayout(top)
        self.heading = QLabel("動画編集", objectName="heading")
        top.addWidget(self.heading)
        button(top, "＋ 素材を追加", self.choose, True)
        button(top, "チャット", lambda:self.open_chat())
        self.open_edit = button(top, "保存した編集を開く", self.load)
        self.open_edit.setToolTip("「編集の途中を保存」で保存したファイルを開き、続きから編集します。")
        self.save_edit = button(top, "編集の途中を保存", self.save)
        self.save_edit.setToolTip(
            "あとで続きから編集するためのファイルを保存します。動画はできません。\n"
            "動画にするには、右下の「動画（MP4）を書き出す」を押します。")
        top.addStretch()
        self.undo = button(top, "元に戻す", lambda: self.history(self.undo_stack, self.redo_stack))
        self.redo = button(top, "やり直す", lambda: self.history(self.redo_stack, self.undo_stack))
        self.size_box = choices(SIZES)
        self.rate = choices([])
        for fps in (24, 25, 30, 60):
            self.rate.addItem(f"{fps} fps", float(fps))
        self.size_box.setToolTip("書き出す動画の大きさ")
        self.rate.setToolTip("書き出す動画の、1 秒あたりのコマ数")
        for box in (self.size_box, self.rate):  # 素材に合わせて項目が増えても、文字が切れないようにする
            box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        top.addWidget(self.size_box)
        top.addWidget(self.rate)
        split = QSplitter()
        main.addWidget(split, 1)
        viewer = QWidget()
        left = QVBoxLayout(viewer)
        left.setContentsMargins(0, 0, 10, 0)
        split.addWidget(viewer)
        self.source = QLabel("素材プレビュー", objectName="muted")
        self.source.setTextFormat(Qt.TextFormat.PlainText)
        self.source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        labels = QHBoxLayout()
        left.addLayout(labels)
        self.compare_label = QLabel("並べて比べる")
        labels.addWidget(self.compare_label)
        self.compare_box = choices([])
        self.compare_box.setAccessibleName("左側に比較する区間")
        self.compare_box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        labels.addWidget(self.compare_box,1)
        labels.addWidget(self.source,1)
        self.compare_box.currentIndexChanged.connect(self.compare)
        # 下の案内の行は、ほかの操作の文に替わる。字幕や音が付いていないと迷わせないよう、替わらない所に置く。
        left.addWidget(QLabel("元の映像です。字幕・効果・BGM は「完成プレビュー」で確認できます。", objectName="muted"))
        self.thumbs = {}
        self.picture = QPixmap()
        self.image = QLabel(objectName="preview")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.image.setMinimumSize(260, 120)  # 案内の行と区間の種類の行を足した分を譲り、窓の最小の高さを前と同じに保つ
        panes = QHBoxLayout()
        left.addLayout(panes, 1)
        self.other_clip = None
        self.other_image = QLabel(objectName="preview")
        self.other_image.setAlignment(Qt.AlignCenter)
        self.other_image.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
        panes.addWidget(self.other_image,1)
        panes.addWidget(self.image,1)
        self.other = MoviePlayer(self)
        self.other.pictureChanged.connect(lambda picture: self.compare_picture(QPixmap.fromImage(picture)))
        self.other.mediaStatusChanged.connect(lambda status: self.sync_compare(self.slider.value()) if status == MediaStatus.LoadedMedia else None)
        self.player = MoviePlayer(self)
        self.player.pictureChanged.connect(self.video_frame)
        self.player.soundLost.connect(lambda reason: self.status.setText(reason))
        self.player.loadingSlowly.connect(lambda text: self.status.setText(text))
        self.player.positionChanged.connect(self.position)
        self.player.errorOccurred.connect(lambda code, text: self.status.setText(text))
        self.player.playbackStateChanged.connect(lambda state: self.name_play())
        self.player.mediaStatusChanged.connect(self.loaded)
        self.slider = SeekBar()
        self.slider.setAccessibleName("素材の再生位置")
        self.slider.setToolTip("線の上を押すと、その位置へ移ります。← → キーでは 1 コマずつ動きます。")
        self.slider.valueChanged.connect(self.seek)
        seekbar = QHBoxLayout()
        left.addLayout(seekbar)
        seekbar.addWidget(self.slider, 1)
        self.time = QLabel()
        seekbar.addWidget(self.time)
        controls = QHBoxLayout()
        left.addLayout(controls)
        self.play = button(controls, "この区間を再生", self.toggle)
        self.play.setToolTip("選んでいる区間の、元の映像だけを再生します。区間か再生位置を選んでいるときは、"
                             "スペースキーでも再生と一時停止ができます。")
        self.preview = button(controls, "完成プレビュー", lambda: self.export(True))
        self.preview.setToolTip("全部の区間をつなぎ、字幕・効果・BGM を付けて再生します。")
        controls.addStretch()
        self.trim_in = button(controls, "ここより前を削る", lambda: self.trim(True))
        self.trim_out = button(controls, "ここより後を削る", lambda: self.trim(False))
        self.divide = button(controls, "ここで2つに分ける", self.divide_here, True)
        self.tabs = QTabWidget()
        self.fields = {}

        def page(name):
            """見出しをいつも見せるため、設定を下へ並べ続けずに、タブに分ける。"""
            nonlocal form
            body = QWidget()
            form = QFormLayout(body)
            form.setSpacing(9)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(body)
            self.tabs.addTab(scroll, name)

        form = None
        def field(name, label, widget):
            self.fields[name] = widget
            widget.setAccessibleName(label)
            form.addRow(label, widget)
            if isinstance(widget, QComboBox):
                signal = widget.currentTextChanged
            elif isinstance(widget, QCheckBox):
                signal = widget.toggled
            elif isinstance(widget, QPlainTextEdit):
                signal = widget.textChanged
            else:
                signal = widget.valueChanged
            signal.connect(self.edit)
            if isinstance(widget, ChosenWheel):
                widget.installEventFilter(self)
        page("区間")
        field("start", "開始", number(0, 86400, " 秒", 3))
        field("end", "終了", number(0, 86400, " 秒", 3))
        field("speed", "速度", number(.5, 2, " 倍", 2))
        field("volume", "音量", number(0, 200, " %"))
        field("hush", "音の補正", QCheckBox("音のノイズを軽減"))
        self.fields["hush"].setToolTip("録音に入った「ザー」「サー」という音を小さくします。")
        tighten = QPushButton("音の無い所を切り取る")
        tighten.setToolTip("話していない 0.6 秒より長い間を、全部のクリップから切り取ります。「元に戻す」で戻せます。")
        tighten.clicked.connect(self.cut_silence)
        tighten.setAutoDefault(False)  # 数の欄での Enter で押されないようにする
        form.addRow("", tighten)
        level = QPushButton("音量をそろえる")
        level.setToolTip("クリップごとに違う音の大きさを測り、音量を直してそろえます。「元に戻す」で戻せます。")
        level.clicked.connect(self.even_volume)
        level.setAutoDefault(False)
        form.addRow("", level)
        hold = QPushButton("再生位置で絵を止める")
        hold.setToolTip(f"いまの再生位置の絵を、{freeze.SECONDS} 秒止めて見せます。止める長さは、足された場面の「終了」で直せます。「元に戻す」で戻せます。")
        hold.clicked.connect(lambda: self.hold_picture())
        hold.setAutoDefault(False)
        form.addRow("", hold)
        turns = QHBoxLayout()
        for name, there_and_back, tip in (("逆再生にする", False, "選んでいる場面を、終わりから始めへ向けて再生します。"),
                                          ("往復させる", True, "選んでいる場面のあとに逆再生を続けて、行って戻る動きにします。長さは 2 倍になります。")):
            back = QPushButton(name)
            back.setToolTip(tip+"逆再生の所には、元の動画の音は入りません。「元に戻す」で戻せます。")
            back.clicked.connect(lambda _=False, both=there_and_back: self.play_backward(backward.Turn(there_and_back=both)))
            back.setAutoDefault(False)
            turns.addWidget(back)
        form.addRow("", turns)
        page("字幕")
        caption = QPlainTextEdit(objectName="instruction")
        caption.setTabChangesFocus(True)  # Tab で次の欄へ進む。字幕に、タブの文字は要らない
        caption.setPlaceholderText("この区間に表示するテキスト")
        caption.setFixedHeight(76)
        # 高さは決まっているので、余った高さを取らせない。取らせると、下の欄との間が大きく空く。
        caption.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        field("caption", "本文", caption)
        field("position", "位置", choices(POSITIONS))
        field("color", "文字色", choices(COLORS))
        field("font", "サイズ", number(16, 96))
        field("letters", "見せ方", choices(LETTERS))
        self.fields["letters"].setToolTip("黒い縁取りにすると、下地が無くなり、映像がよく見えます。")
        page("BGM")
        music = QHBoxLayout()
        button(music, "音楽を選ぶ…", self.music)
        self.no_music = button(music, "外す", lambda: self.commit(replace(self.movie, music="")))
        form.addRow(music)
        self.track = QLabel()
        self.track.setWordWrap(True)
        self.track.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow(self.track)
        self.level = number(0, 100, " %")
        self.level.installEventFilter(self)
        form.addRow("BGM 音量", self.level)
        page("効果・つなぎ")
        field("effect", "エフェクト", choices(EFFECTS))
        field("turn", "向き", choices(TURNS))
        field("zoom", "拡大", number(100, 300, " %"))
        field("glide", "カメラの動き", choices(GLIDES))
        self.fields["glide"].setToolTip("映像や写真を、終わりまで少しずつ大きく（小さく）します。")
        self.fields["zoom"].setToolTip("真ん中を大きく映します。端は切れます。")
        self.fill_box = QCheckBox("いっぱいに映す")
        self.fill_box.setToolTip("縦横の比が違う映像を、余白を付けずに画面いっぱいに映します。はみ出す所は切れます。\n全部のクリップに効きます。")
        form.addRow("画面（全体）", self.fill_box)
        self.bars_box = QCheckBox("上下に黒い帯")
        self.bars_box.setToolTip("映画のように、画面の上と下に黒い帯を付けます。映像の上と下は、帯に隠れます。\n全部のクリップに効きます。")
        form.addRow("", self.bars_box)
        field("brightness", "明るさ", number(-100, 100, " %"))
        field("contrast", "コントラスト", number(0, 200, " %"))
        field("saturation", "彩度", number(0, 200, " %"))
        field("denoise", "映像補正", QCheckBox("ノイズを軽減"))
        field("steady", "", QCheckBox("手ぶれを補正"))
        self.fields["steady"].setAccessibleName("手ぶれを補正")
        self.fields["steady"].setToolTip("手で持って撮った映像の揺れを小さくします。端が少し切れ、書き出しに時間がかかります。")
        field("fade", "フェード", QCheckBox("映像の始めと終わり"))
        field("join", "前の動画とのつなぎ", choices(JOINS))
        field("overlap_ms", "重ねる長さ", number(50, 2000, " ms"))
        self.fields["overlap_ms"].setToolTip("クロスフェード用。前後の短い方の1/3が上限。動作合わせは最大1秒を自動検出。")
        self.apply_joins_button = QPushButton("つなぎ方を全区間に適用")
        self.apply_joins_button.setAutoDefault(False)
        self.apply_joins_button.clicked.connect(self.apply_joins)
        form.addRow(self.apply_joins_button)
        self.apply_all_button = QPushButton("効果・速度・音量を全区間に適用")
        self.apply_all_button.setAutoDefault(False)
        self.apply_all_button.clicked.connect(self.apply_all)
        form.addRow(self.apply_all_button)
        tone = QPushButton("場面の明るさをそろえる")
        tone.setToolTip("場面ごとに違う明るさと色の濃さを測り、まん中の明るさに寄せます。明るさ・コントラスト・彩度の値が変わります。「元に戻す」で戻せます。")
        tone.clicked.connect(self.even_tone)
        tone.setAutoDefault(False)
        form.addRow(tone)
        page("AI で生成")
        about = QLabel("選んでいる区間の映像の続きや、次の区間との間を、AI で作って足します。"
                       "「次との間」は、右に区間があるときに使えます。", objectName="muted")
        about.setWordWrap(True)
        form.addRow(about)
        self.generate_between = QPushButton("次との間を生成")
        self.generate_next = QPushButton("続きを生成")
        self.generate_loop = QPushButton("末尾から先頭へ戻る動画を生成")
        for control, options in ((self.generate_between, (True,)), (self.generate_next, (False,)),
                                 (self.generate_loop, (True, True))):
            control.setAutoDefault(False)
            control.clicked.connect(lambda _checked=False, options=options: self.motion(*options))
            form.addRow(control)
        self.tabs.currentChanged.connect(self.leave_field)
        split.addWidget(self.tabs)
        split.setSizes([790, 310])
        split.setChildrenCollapsible(False)
        self.size_box.currentTextChanged.connect(self.output_settings)
        self.fill_box.toggled.connect(self.output_settings)
        self.bars_box.toggled.connect(self.output_settings)
        self.rate.currentTextChanged.connect(self.output_settings)
        self.level.valueChanged.connect(lambda _value: self.output_settings(
            typing="level" if self.level.stepping else ""))
        tools = QHBoxLayout()
        main.addLayout(tools)
        self.summary = QLabel(objectName="eyebrow")
        tools.addWidget(self.summary, 1)
        self.before = button(tools, "← 左へ", lambda: self.move_clip(-1))
        self.after = button(tools, "右へ →", lambda: self.move_clip(1))
        self.cut = button(tools, "区間を切り取り", lambda: self.remove(True))
        self.cut.setToolTip("選んでいる区間を丸ごと外します。「貼り付け」で別の場所に入れられます。")
        self.copy = button(tools, "コピー", self.copy_clip)
        self.paste = button(tools, "貼り付け", self.paste_clip)
        self.duplicate = button(tools, "複製", self.duplicate_clip)
        self.delete = button(tools, "削除", lambda: self.remove(False))
        self.timeline = QTableWidget(5,0)
        self.timeline.setVerticalHeaderLabels(["元動画","生成動画","つなぎ・続き","字幕","音声・BGM"])
        self.timeline.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.timeline.setSelectionBehavior(QAbstractItemView.SelectColumns)
        self.timeline.setSelectionMode(QAbstractItemView.SingleSelection)
        self.timeline.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.timeline.setIconSize(QSize(48,30))
        self.timeline.verticalHeader().setDefaultSectionSize(32)
        self.timeline.horizontalHeader().setDefaultSectionSize(214)
        self.timeline.setTabKeyNavigation(False)  # 区間の移動は矢印キー。Tab は、次のボタンへ進むのに使う
        self.timeline.currentCellChanged.connect(self.select)
        self.timeline.cellClicked.connect(self.open_lane)
        for part in (self.fields["caption"], self.fields["caption"].viewport(), self.timeline):
            part.installEventFilter(self)
        main.addWidget(self.timeline)
        footer = QHBoxLayout()
        root.addLayout(footer)
        self.status = QLabel("動画や画像を追加して編集し、最後に「動画（MP4）を書き出す」を押すと、動画ができます。", objectName="muted")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.stop = button(footer, "中止", lambda: self.job.requestInterruption())
        self.stop.hide()
        self.play_result = button(footer, "書き出した動画を再生", self.play_exported)
        self.open_result = button(footer, "フォルダーを開く", self.open_exported)
        self.play_result.hide()
        self.open_result.hide()
        self.export_button = button(footer, "動画（MP4）を書き出す", lambda: self.export(False), True)
        self.export_button.setToolTip("字幕・効果・BGM を付けて、再生や投稿に使える MP4 の動画を作ります。")
        for key, action in (("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo),
                            ("Ctrl+X", self.cut), ("Ctrl+C", self.copy), ("Ctrl+V", self.paste),
                            ("Ctrl+D", self.duplicate), ("Delete", self.delete)):
            QShortcut(QKeySequence(key), self, activated=action.click)
        QShortcut(QKeySequence("Ctrl+B"), self, activated=self.divide_by_key)
        # マウスで押したあとは、続けて矢印キーで区間を選べるようにする。キーで押したときは、続けて押せるように動かさない。
        for control in (self.undo, self.redo, self.trim_in, self.trim_out, self.divide, self.before, self.after,
                        self.cut, self.copy, self.paste, self.duplicate, self.delete):
            control.mouse_clicked.connect(self.timeline.setFocus)
        self.names = [
            (self.open_edit, "保存した編集を開く", "編集を開く"),
            (self.save_edit, "編集の途中を保存", "途中を保存"),
            (self.trim_in, "ここより前を削る", "前を削る"),
            (self.trim_out, "ここより後を削る", "後を削る"),
            (self.divide, "ここで2つに分ける", "2つに分ける"),
        ]
        # 最小の幅を部品に決めさせると、長い名前の分より狭くできない。短い名前で要る幅を、fit_names で決める。
        root.setSizeConstraint(QVBoxLayout.SizeConstraint.SetNoConstraint)
        self.refresh(0)

    def name_play(self):
        playing = self.player.playbackState() == PlaybackState.PlayingState
        self.play.setText("一時停止" if playing else "区間を再生" if self.narrow else "この区間を再生")

    def show_names(self, narrow):
        """名前を長い方か短い方にそろえ、その名前で部品が全部入る窓の大きさを返す。"""
        self.narrow = narrow
        self.heading.setHidden(narrow)  # 窓の題名と同じ文なので、狭いときは場所を譲る
        for control, full, short in self.names:
            control.setText(short if narrow else full)
            control.setAccessibleName(full)
        self.name_play()
        bar = self.tabs.tabBar()
        for i, (full, short) in enumerate((("区間", "区間"), ("字幕", "字幕"), ("BGM", "BGM"),
                                          ("効果・つなぎ", "効果"), ("AI で生成", "生成"))):
            self.tabs.setTabText(i, short if narrow else full)
            self.tabs.setTabToolTip(i, full if narrow else "")
        # 名前が全部見える幅を割らせない。割ると、入り切らないタブが矢印の先に隠れる。
        # 欄の幅は文字の幅で決まる。足りないと、欄の右の端が横へ送った先に隠れる。
        for page in (self.tabs.widget(i) for i in range(self.tabs.count())):
            page.widget().layout().activate()
            page.setMinimumWidth(page.widget().minimumSizeHint().width() + 2 * page.frameWidth()
                                 + page.verticalScrollBar().sizeHint().width())
        self.tabs.setMinimumWidth(max(295, bar.sizeHint().width(), self.tabs.minimumSizeHint().width()))
        # 名前を替えた知らせは後で届く。いまの名前で測るために、内側から順に計算し直させる。
        # 左右の欄の仕切りは、測った大きさを覚えている。忘れさせないと、2 回目からは長い名前の幅のまま残る。
        split = self.tabs.parentWidget()
        left = split.widget(0)
        for inner in (left.layout(), self.workspace.layout(), self.layout()):
            inner.invalidate()
            inner.activate()
            if inner is left.layout():
                left.updateGeometry()
                split.refresh()
                split.updateGeometry()
        # 低い画面では、作業の欄がスクロールする欄に入り、窓の最小の幅に効かなくなる。中身の幅も見る
        margins = self.layout().contentsMargins()
        inside = self.workspace.layout().minimumSize().width() + margins.left() + margins.right()
        return self.layout().minimumSize().expandedTo(QSize(inside, 0))

    def fit_names(self):
        """長い名前が入らない幅では短い名前にして、前から使えた狭い幅でも、部品を全部使えるようにする。"""
        self.setMinimumSize(self.show_names(True).boundedTo(room(self)))
        self.wide = self.show_names(False).width()
        self.narrow_if_needed()

    def narrow_if_needed(self):
        narrow = self.width() < self.wide
        if narrow != self.narrow:
            self.show_names(narrow)

    def showEvent(self, event):
        super().showEvent(event)
        self.fit_names()  # 配色と文字の大きさは、表示するときに決まる
        if not event.spontaneous():
            fit(self)
            self.fit_names()

    def leave_field(self, _index):
        """タブを替えると、前に選んだ欄へ入力の位置が戻る。選び直すまでは、ホイールで値を変えさせない。"""
        if isinstance(self.focusWidget(), ChosenWheel):
            self.tabs.tabBar().setFocus()

    def place_chat(self, panel):
        """制作チャットを、設定の並びのタブにする。別の窓にすると、編集画面に重なって、動画も操作も隠れる。"""
        page = QScrollArea()
        page.setWidgetResizable(True)
        page.setWidget(panel)
        self.tabs.addTab(page, "チャット")
        if self.isVisible():
            self.fit_names()
        return page

    def open_chat(self, command="", note=""):
        """Open the chat and run the command that opened this screen. The note is added after its reply."""
        from .chat import popup,studio_context,studio_command
        popup(self,lambda raw:studio_command(self,raw),lambda:studio_context(self),place=self.place_chat,screen="studio")
        self.tabs.setCurrentWidget(self.chat_window)
        self.chat_panel.input.setFocus()
        if command:
            try:
                result = studio_command(self,command)
            except (ValueError,OSError,RuntimeError) as exc:
                result = str(exc)
            self.chat_panel.session.post("\n".join(filter(None,(result,note))))

    def generate_from_chat(self, raw):
        """制作チャットに届いた「生成: 」の文で、新しい動画の作成を始める。

        作成は入口のチャットの役目なので、編集画面を閉じてから文を渡す。閉じると失われる編集があるときと、
        入口が作成に進めないとき・その文を断るときは、閉じずに、次にすることを返す（保存の確認の窓を、頼まれていないのに
        出さないため。作成が始まらないのに、編集画面と、元に戻す操作の履歴だけが無くなるのを避けるため）。"""
        from .chat_commands import without_generate_mark, STUDIO_GENERATE_NOTICE, UNSAVED_EDIT_NOTICE
        owner = self.parent()
        engine = owner.video_backend()[0] if hasattr(owner, "video_backend") else ""
        content = without_generate_mark(raw, engine)  # 印だけの文は、何を書けばよいかの案内になる
        # 立ち絵の待機は、前の動画があって資料絵が無いと、入口が「生成: 」の文も編集画面に回す。
        # 閉じて送り直しても同じ所に戻るので、先に資料絵を選ぶように伝える。
        returns_here = engine == "portrait" and getattr(owner, "last_video", "") and not getattr(owner, "artwork", "")
        notice = PORTRAIT_PICTURE_NOTICE if returns_here else STUDIO_GENERATE_NOTICE
        if self.movie != self.saved:
            return UNSAVED_EDIT_NOTICE + notice
        if not getattr(owner, "can_generate_from_studio", lambda: False)():
            return notice
        self._require_entry_start(owner, engine, content, notice)
        if self.movie != self.saved:  # 資料絵を選んでいる間に、編集画面で編集した
            return UNSAVED_EDIT_NOTICE + notice
        self.reject()
        return owner.chat_command(raw)

    def _require_entry_start(self, owner, engine, content, notice):
        """入口のチャットが content で作成を始めることを、編集画面を閉じる前に確かめる。始めないときは、その理由で断る。

        入口と同じ順に、入口と同じ読み方で確かめ、同じ言葉で断る。資料絵が無いときは、選んでもらう前に文を確かめる。
        入口が始めると確かめられない生成モデルでは、閉じずに notice を返す。"""
        from .chat_video import output_fps, request, require_picture, require_startable, video_prompt
        from .long_movie import longest
        if engine in ("wan14", "wan", "turbo") or engine == "h3" and not owner.artwork:
            prompt = video_prompt(content, longest(engine))[1]
            output_fps(content, owner._video_fps())
            require_picture(prompt, engine, marked=True)
            return
        if engine not in ("wan14i", "h3", "wan22", "vace", "ltx"):
            raise ValueError(notice)
        if not owner.artwork:
            require_startable(content, engine, owner._video_fps())
            # 窓の持ち主は制作チャットにする。入口の窓を持ち主にすると、選んでいる間も制作チャットから次の文を送れる。
            chat = getattr(self, "chat_window", None)
            front = chat if chat is not None and chat.isVisible() else self
            path, _ = QFileDialog.getOpenFileName(front, "資料絵を選ぶ", filter="画像 (*.png *.webp *.jpg *.jpeg)")
            if not path:
                raise ValueError(NO_ARTWORK_NOTICE)
            owner.artwork = path
            owner.art_button.setText("資料絵  " + Path(path).name)
        require_picture(request(owner.artwork, content, "", engine=engine, fps=owner._video_fps()).prompt, engine)

    def current(self):
        i = self.timeline.currentColumn()
        return self.movie.clips[i] if 0 <= i < len(self.movie.clips) else None

    def commit(self, movie, row=None, *, inline=False, typing=""):
        """編集を movie に替え、元に戻せるようにする。typing は、続きとまとめてよい変更をした欄の名前。

        同じ欄の続きは、前の変更とまとめる。1 文字ずつ積むと、長い字幕を打っただけで、前に切った所まで戻れなくなる。
        まとめるのは、途中へ戻る人のいない変更だけ。1 つの値として決めた物は、typing を空にして 1 回ずつ積む。"""
        if movie == self.movie or self.syncing:
            return
        old = self.timeline.currentColumn()
        going = (typing, old) if typing else None
        if not (going and going == self.typing and self.undo_stack):
            self.undo_stack.append((self.movie, old))
            self.undo_stack = self.undo_stack[-100:]
        elif movie == self.undo_stack[-1][0]:  # 始めの値に戻った。押しても何も変わらない 1 回分を残さない
            self.undo_stack.pop()
            going = None
        self.typing = going
        self.redo_stack.clear()
        self.movie = movie
        if inline:
            self.update_labels()
        else:
            self.refresh(old if row is None else row)

    def history(self, source, destination):
        if source:
            self.typing = None
            destination.append((self.movie, self.timeline.currentColumn()))
            self.movie, row = source.pop()
            self.refresh(row)

    def refresh(self, row):
        focused = self.focusWidget()
        self.syncing = True
        self.timeline.clearContents()
        self.timeline.setColumnCount(len(self.movie.clips))
        self.compare_box.blockSignals(True)
        self.compare_box.clear()
        self.compare_box.addItem("比較なし")
        for i,c in enumerate(self.movie.clips):
            self.compare_box.addItem(f"左  {i+1:02d}  {c.origin}  {Path(c.path).name}")
            for r in range(5):
                item = QTableWidgetItem()
                item.setToolTip(c.path + "\n" + c.direction)
                self.timeline.setItem(r,i,item)
            if c.path in self.thumbs:
                self.timeline.item(self.lane(c),i).setIcon(self.thumbs[c.path])
        self.compare_box.blockSignals(False)
        for control in (self.compare_label, self.compare_box):  # 比べる相手が無い間は、埋める欄に見えないようにする
            control.setVisible(len(self.movie.clips) > 1)
        used = {self.lane(c) for c in self.movie.clips}
        for lane in (1, 2):
            self.timeline.setRowHidden(lane, lane not in used)
        self.timeline.setFixedHeight(56 + 32 * (3 + len(used & {1, 2})))
        if self.movie.clips:
            pos = max(0,min(row,len(self.movie.clips)-1))
            self.timeline.setCurrentCell(self.lane(self.movie.clips[pos]),pos)
        if self.size_box.findText(self.movie.size)<0:
            self.size_box.addItem(self.movie.size)
        # 29.97 fps などの端数は、短く見せて、正しい値は項目に持たせる
        if self.rate.findData(float(self.movie.fps))<0:
            self.rate.addItem(f"{self.movie.fps:.5g} fps", float(self.movie.fps))
        self.size_box.setCurrentText(self.movie.size)
        self.fill_box.setChecked(self.movie.fill)
        self.bars_box.setChecked(self.movie.bars)
        self.rate.setCurrentIndex(self.rate.findData(float(self.movie.fps)))
        self.level.setValue(self.movie.level)
        self.track.setText(Path(self.movie.music).name or "未選択")
        self.track.setToolTip(self.movie.music)
        self.syncing = False
        self.select()
        self.update_labels()
        self.fit_names()  # 行の数と、大きさの選択欄の幅が変わる
        # 使っていたボタンや欄が無効になると、入力の位置は、並びで次にある関係のない物へ移る。
        if focused is not None and self.focusWidget() is not focused:
            self.timeline.setFocus()

    @staticmethod
    def lane(clip):
        return {"元動画":0,"生成":1}.get(clip.origin,2)

    def update_labels(self):
        duration = seconds_of(self.movie)
        estimate = "最大 " if any(c.join == "動作を合わせる" for c in self.movie.clips[1:]) else ""
        self.summary.setText(f"タイムライン   {len(self.movie.clips)} 本   /   {estimate}{clock(duration * 1000)}")
        self.slider.setSingleStep(round(1000 / self.movie.fps))  # 矢印キーで 1 コマ
        self.undo.setEnabled(bool(self.undo_stack))
        self.redo.setEnabled(bool(self.redo_stack))
        self.no_music.setEnabled(bool(self.movie.music))
        for i, c in enumerate(self.movie.clips):
            self.timeline.setHorizontalHeaderItem(i,QTableWidgetItem(f"{i+1:02d}    {c.duration:.2f} 秒    {c.join if i else ''}"))
            lane = self.lane(c)
            item = self.timeline.item(lane,i)
            item.setText(f"{c.origin}   {Path(c.path).stem[:12]}")
            item.setBackground(QColor(("#214768","#334576","#513776")[lane]))
            self.timeline.item(3,i).setText(c.caption.replace("\n"," ")[:26] or "＋ 字幕")
            self.timeline.item(4,i).setText((f"音声 {c.volume}% " if c.audio else "")+("♫ BGM" if self.movie.music else "＋ BGM"))
        self.setWindowTitle("動画編集" + (" *" if self.movie != self.saved else "") + "  |  MovieMaker")

    def select(self, *_):
        if self.syncing:
            return
        self.syncing = True
        self.typing = None
        c = self.current()
        row = self.timeline.currentColumn()
        self.compare_box.blockSignals(True)
        self.compare_box.setCurrentIndex(row if c and row>0 and c.origin!="元動画" else 0)
        self.compare_box.blockSignals(False)
        self.compare(self.compare_box.currentIndex())
        self.player.stop()
        self.player.setSource(QUrl())
        if self.status.text() == SLOW_NOTE:
            self.status.setText("")
        for control in (self.slider, self.cut, self.copy, self.duplicate, self.delete, self.preview, self.export_button,
                        self.apply_joins_button, self.apply_all_button, self.generate_next, self.generate_loop,
                        *self.fields.values()):
            control.setEnabled(bool(c))
        self.play.setEnabled(bool(c and not c.still))
        self.before.setEnabled(row > 0)
        self.after.setEnabled(0 <= row < len(self.movie.clips)-1)
        self.generate_between.setEnabled(0 <= row < len(self.movie.clips)-1)
        self.paste.setEnabled(self.clipboard is not None)
        self.picture = QPixmap()
        self.image.setText("動画・画像をドロップ\nまたは「＋ 素材を追加」から開始")
        self.source.setText("素材プレビュー")
        self.slider.setRange(0, 0)
        self.time.setText("00:00.00")
        if c:
            self.source.setText(f"選択中  {row+1:02d}  {c.origin}  {Path(c.path).name}")
            self.slider.setRange(c.start, c.end)
            self.slider.setValue(c.start)
            self.time.setText(clock(c.start))
            if c.still:
                self.show_picture(QPixmap(c.path))
            else:
                self.image.setText("素材を読み込んでいます…")
                self.player.setSource(QUrl.fromLocalFile(c.path))
                self.player.pause()
            self.limits(c)
            for key, widget in self.fields.items():
                value = getattr(c, key)
                if isinstance(widget, QComboBox):
                    widget.setCurrentText(value)
                elif isinstance(widget, QCheckBox):
                    widget.setChecked(value)
                elif isinstance(widget, QPlainTextEdit):
                    widget.setPlainText(value)
                else:
                    widget.setValue(value / 1000 if key in ("start", "end") else value)
            self.fields["volume"].setEnabled(c.audio)
        self.update_cuts()
        if hasattr(self,"chat_panel"):
            self.chat_panel.refresh()
        self.syncing = False

    def limits(self, c):
        self.fields["start"].setMaximum((c.end - 50) / 1000)
        self.fields["end"].setRange((c.start + 50) / 1000, c.length / 1000)
        self.slider.setRange(c.start, c.end)
        self.update_cuts()

    def open_lane(self, lane, column):
        """「＋ 字幕」「＋ BGM」を押した人に、その欄を開く。タブの名前を探させない。

        もう付いている行と、チャットを開いている間は、区間を選ぶだけにする。直す区間を選ぶたびに、開いている欄が隠れるため。"""
        if lane not in (3, 4) or column >= len(self.movie.clips):
            return
        empty = not (self.movie.clips[column].caption if lane == 3 else self.movie.music)
        if not empty or self.tabs.currentWidget() is getattr(self, "chat_window", None):
            return
        self.tabs.setCurrentIndex(1 if lane == 3 else 2)
        if lane == 3:
            self.fields["caption"].setFocus()
            self._from_lane = True
        else:
            self.timeline.setFocus()

    def eventFilter(self, watched, event):
        """「＋ 字幕」を押したあと、文字を打つ前の Delete・矢印・Ctrl+V などは、区間の操作として受ける。

        字幕の欄が取ると、区間を選んだだけの人の Delete が効かず、別のアプリで写した文が字幕に入る。"""
        kind = event.type()
        if isinstance(watched, QTableWidget):  # タイムライン
            if kind == QEvent.Type.KeyPress and self.space(event):  # 表は、選び直すだけのキーとして取ってしまう
                return True
            return super().eventFilter(watched, event)
        if kind == QEvent.Type.FocusOut:
            self.typing = None
        if isinstance(watched, ChosenWheel):
            return super().eventFilter(watched, event)
        if kind == QEvent.Type.InputMethod:
            self.composed = event.commitString()
        if kind in (QEvent.Type.FocusOut, QEvent.Type.MouseButtonPress) or \
                kind == QEvent.Type.InputMethod and (event.preeditString() or event.commitString()):
            self._from_lane = False
        elif self._from_lane and kind in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress) \
                and not self.fields["caption"].toPlainText():
            if kind == QEvent.Type.KeyPress:
                if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Home, Qt.Key.Key_End):
                    self.timeline.setFocus()
                    QApplication.sendEvent(self.timeline, event)
                    return True
                if event.key() not in (Qt.Key.Key_Control, Qt.Key.Key_Shift, Qt.Key.Key_Alt, Qt.Key.Key_Meta):
                    self._from_lane = False  # 打ち始めた人が全部消しても、続く Delete で区間を消さない
            elif event.key() == Qt.Key.Key_Delete or any(event.matches(x) for x in (
                    QKeySequence.StandardKey.Copy, QKeySequence.StandardKey.Cut, QKeySequence.StandardKey.Undo,
                    QKeySequence.StandardKey.Redo)) or (self.clipboard and event.matches(QKeySequence.StandardKey.Paste)):
                self.timeline.setFocus()
                event.ignore()  # 欄に取らせず、画面のショートカットへ渡す
                return True
        return super().eventFilter(watched, event)

    def update_cuts(self):
        """押しても何も変わらない位置では、区間を切るボタンを無効にし、先にすることを説明に出す。"""
        c, at = self.current(), self.slider.value()
        before, after = bool(c and at >= c.start + 50), bool(c and at <= c.end - 50)
        for control, usable, effect in (
                (self.trim_in, bool(c) and after and at > c.start, "いまの再生位置より前を、この区間から外します。"),
                (self.trim_out, bool(c) and before and at < c.end, "いまの再生位置より後を、この区間から外します。"),
                (self.divide, before and after, "いまの再生位置で、区間を 2 つに分けます（Ctrl+B）。")):
            control.setEnabled(usable)
            control.setToolTip(effect if usable else effect + "\n先に、上のつまみで再生位置を動かしてください。" if c
                               else effect + "\n先に、動画や画像を追加してください。")

    def show_picture(self, pixmap):
        self.picture = pixmap
        c = self.current()
        if c and c.path not in self.thumbs:
            icon = QIcon(pixmap.scaled(160, 108, Qt.AspectRatioMode.KeepAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation))
            self.thumbs[c.path] = icon
            for i, clip in enumerate(self.movie.clips):
                if clip.path == c.path:
                    self.timeline.item(self.lane(clip),i).setIcon(icon)
        self.fit_picture()

    def fit_picture(self):
        if hasattr(self, "other_picture"):
            self.compare_picture(self.other_picture)
        if not self.picture.isNull():
            self.image.setPixmap(self.picture.scaled(self.image.size() - QSize(6, 6),
                                                       Qt.AspectRatioMode.KeepAspectRatio,
                                                       Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.names:
            self.narrow_if_needed()
        self.fit_picture()

    def video_frame(self, picture):
        c = self.current()
        if c and not c.still:
            self.show_picture(QPixmap.fromImage(picture))

    def loaded(self, status):
        c = self.current()
        if status == MediaStatus.LoadedMedia and self.status.text() == SLOW_NOTE:
            self.status.setText("")
        if c and status == MediaStatus.LoadedMedia:
            self.player.setPosition(self.slider.value())

    def position(self, value):
        c = self.current()
        if self.syncing or not c or c.still or self.slider.isSliderDown() or not self.player.isPlaying():
            return
        if value >= c.end:
            self.player.pause()
            value = c.end
        self.slider.blockSignals(True)
        self.slider.setValue(value)
        self.slider.blockSignals(False)
        self.time.setText(clock(self.slider.value()))
        self.update_cuts()
        self.sync_compare(value)

    def seek(self, value):
        if self.syncing:
            return
        self.time.setText(clock(value))
        self.update_cuts()
        self.sync_compare(value)
        if self.current() and not self.current().still:
            self.player.pause()
            self.player.setPosition(value)

    def toggle(self):
        if self.player.isPlaying():
            self.player.pause()
        else:
            c = self.current()
            self.player.setPosition(c.start if self.slider.value() >= c.end - 20 else self.slider.value())
            self.player.play()

    def edit(self, *_):
        if self.syncing or not self.current():
            return
        changes = {}
        for key, widget in self.fields.items():
            if isinstance(widget, QComboBox):
                value = widget.currentText()
            elif isinstance(widget, QCheckBox):
                value = widget.isChecked()
            elif isinstance(widget, QPlainTextEdit):
                value = widget.toPlainText()
            else:
                value = widget.value()
            changes[key] = round(value * 1000) if key in ("start", "end") else value
        before = self.current()
        c = replace(before, **changes)
        changed = [key for key, value in changes.items() if value != getattr(before, key)]
        if "fade" in changed:
            c = replace(c, fade_side="")  # 欄は「映像の始めと終わり」なので、チャットで片側だけにした設定を残さない
        typing = ""
        if changed == ["caption"]:
            typing = self.typed(before.caption, c.caption)
        elif len(changed) == 1 and getattr(self.fields[changed[0]], "stepping", False):
            typing = changed[0]
        self.splice(1, (c,), inline=True, typing=typing)
        self.limits(c)

    def typed(self, before, after):
        """字幕の変更のうち、続きとまとめてよい物の名前を返す。まとめない物は空。

        打ち続けた文字と、そのあと 1 文字ずつ消した分は、別の 1 回にする。まとめると、誤って消した字幕に戻れない。
        貼り付け、選んで消す、選んで打ち替えるは、いつも新しい 1 回にする。"""
        composed, self.composed = self.composed, ""
        head = len(os.path.commonprefix((before, after)))
        tail = len(os.path.commonprefix((before[head:][::-1], after[head:][::-1])))
        removed, added = len(before) - head - tail, len(after) - head - tail
        erasing = bool(self.typing) and self.typing[0] == "erase"
        if (removed, added) == (1, 0):
            return "erase"
        if not added or added != 1 and added != len(composed):
            return ""
        if removed:
            self.typing = None
        elif erasing:  # 打ち間違いを消して打ち直した続き。打ち直すたびに 1 回増やさない
            self.typing = ("caption", self.typing[1])
        return "caption"

    def output_settings(self, *_, typing=""):
        if not self.syncing:
            self.commit(replace(self.movie, size=self.size_box.currentText(), fill=self.fill_box.isChecked(), bars=self.bars_box.isChecked(), level=self.level.value(),
                                fps=self.rate.currentData()), inline=True, typing=typing)

    def splice(self, count, new, offset=0, inline=False, typing=""):
        i = max(0, self.timeline.currentColumn())
        clips = self.movie.clips
        self.commit(replace(self.movie, clips=clips[:i] + new + clips[i+count:]), i+offset, inline=inline,
                    typing=typing)

    def trim(self, start):
        point = self.slider.value()
        c = self.current()
        if start and point <= c.end - 50:
            self.splice(1, (replace(c, start=point),))
        elif not start and point >= c.start + 50:
            self.splice(1, (replace(c, end=point),))

    def divide_here(self):
        try:
            self.splice(1, self.current().split(self.slider.value()), 1)
        except ValueError as exc:
            self.status.setText(str(exc))

    def divide_by_key(self):
        """キーボードからは無効のボタンと説明が目に入らないので、分けられない理由を下の行に出す。"""
        if self.current() and not self.job:
            self.divide_here()

    def apply_joins(self):
        c = self.current()
        if c:
            self.commit(replace(self.movie, clips=tuple(
                replace(other, join=c.join, overlap_ms=c.overlap_ms) for other in self.movie.clips)))

    def apply_all(self):
        c = self.current()
        if c:
            self.commit(replace(self.movie, clips=tuple(
                replace(other, effect=c.effect, turn=c.turn, zoom=c.zoom, glide=c.glide, hush=c.hush, steady=c.steady, brightness=c.brightness, contrast=c.contrast,
                        saturation=c.saturation, denoise=c.denoise, fade=c.fade, fade_side=c.fade_side, speed=c.speed, volume=c.volume)
                for other in self.movie.clips)))

    def move_clip(self, delta):
        clips = list(self.movie.clips)
        i = self.timeline.currentColumn()
        clips.insert(i+delta, clips.pop(i))
        self.commit(replace(self.movie, clips=tuple(clips)), i+delta)

    def copy_clip(self):
        self.clipboard = self.current()
        self.paste.setEnabled(True)

    def remove(self, cut):
        if cut:
            self.copy_clip()
        self.splice(1, ())

    def duplicate_clip(self):
        c = self.current()
        self.splice(1, (c, c), 1)

    def paste_clip(self):
        if self.current():
            self.splice(1, (self.current(), self.clipboard), 1)
        else:
            self.splice(0, (self.clipboard,))

    def choose(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "素材を追加", picking_folder(self.settings, "material"),
                                                "素材 (*.mp4 *.mov *.mkv *.webm *.avi *.m4v *.png *.jpg *.jpeg *.webp)")
        if paths:
            remember_picked(self.settings, "material", paths[0])
        self.add_paths(paths)

    def add_paths(self, paths, *, initial=False):
        try:
            clips, failed = probe_all(paths)
            movie = self.movie
            if clips and not movie.clips and movie==Movie() and not clips[0].still:
                movie = replace(movie,size=clips[0].source_size or movie.size,
                                fps=clips[0].source_fps or movie.fps)
            self.commit(replace(movie, clips=movie.clips + clips), len(movie.clips))
            if initial:  # 開いた直後の状態を保存済みの基準にし、未保存の確認を出さない
                self.saved = self.movie
                self.undo_stack.clear()
                self.update_labels()
        except (ValueError, OSError, RuntimeError) as exc:
            QMessageBox.warning(self, "素材を追加できません", str(exc))
            return
        if failed:
            # 同じ理由の物をまとめ、場所を省く。1 件ずつ並べると、低い画面で「OK」が外に出る
            reasons = {}
            for path, reason in failed[:8]:
                name = Path(path).name
                name = name if len(name) <= 40 else f"{name[:24]}…{name[-12:]}"
                reasons.setdefault(reason.replace(str(path), "").strip(" :：\n"), []).append(f"「{name}」")
            lines = ["\n".join([*names, reason]) for reason, names in reasons.items()]
            if len(failed) > 8:
                lines.append(f"ほか {len(failed) - 8} 件")
            if clips:
                lines.insert(0, f"{len(clips)} 件を追加しました。次の {len(failed)} 件は追加していません。")
            QMessageBox.warning(self, "追加できない素材があります" if clips else "素材を追加できません", "\n\n".join(lines))

    def dragEnterEvent(self, event):
        if not self.job and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if not self.job:
            self.add_paths([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])

    def music(self):
        path, _ = QFileDialog.getOpenFileName(self, "BGM を選ぶ", picking_folder(self.settings, "music"),
                                              "音声 (*.wav *.mp3 *.m4a *.aac *.flac *.ogg)")
        if path:
            remember_picked(self.settings, "music", path)
            self.commit(replace(self.movie, music=path))

    def save(self):
        start = str(Path(picking_folder(self.settings, "edit")) / "動画編集.movie.json")
        path, _ = QFileDialog.getSaveFileName(self, "編集の途中を保存", start, "動画編集 (*.json)")
        if not path:
            return False
        path = project_name(self, path, ".movie.json")
        if not path:
            return False
        try:
            self.movie.save(path)
        except OSError as exc:
            QMessageBox.warning(self, "保存できません", save_error_message(path, exc))
            return False
        self.saved = self.movie
        self.edit_file = path
        remember_picked(self.settings, "edit", path)
        self.update_labels()
        self.status.setText("編集の途中を保存しました。動画にするには「動画（MP4）を書き出す」を押します。"
                            "元の素材は、移動せずに保管してください。")
        return True

    def kept_beside_video(self):
        """閉じるときに、聞かずに動画の隣へ残せる編集か。

        自分で名前を付けた編集がある人には、今までどおり聞く。別の名前に残すと、開いた編集が古いままになるため。"""
        return bool(self.exported and self.exported[0] == self.movie != self.saved and not self.edit_file)

    def keep_beside_video(self):
        """書き出した動画の隣に、続きから編集できるファイルを残す。残せなければ False を返し、保存するかを聞く。"""
        video = Path(self.exported[1])
        if not video.is_file():
            return False
        path, index = video.with_name(video.stem + ".movie.json"), 1
        while path.exists():
            index += 1
            path = video.with_name(f"{video.stem}_{index:02d}.movie.json")
        try:
            self.movie.save(path)
        except OSError:
            return False
        self.saved = self.movie
        remember_picked(self.settings, "edit", path)
        editor = self.editor()
        if editor is not None:
            editor.statusBar().showMessage(f"書き出した動画と同じフォルダーに、編集の続き「{path.name}」を残しました。"
                                           "動画編集の「保存した編集を開く」で再開できます。")
        return True

    def editor(self):
        """作成履歴を持つ、入口の画面。短編の画面から開いたときは、その上にある。"""
        owner = self.parent()
        while owner is not None and not hasattr(owner, "keep_exported"):
            owner = owner.parent()
        return owner

    def may_replace(self):
        if self.movie == self.saved:
            return True
        buttons = QMessageBox.StandardButton
        done = self.exported and self.exported[0] == self.movie
        answer = QMessageBox.question(self, "未保存の編集",
                                      "動画は書き出し済みです。あとで編集を続けるために、編集の途中も保存しますか？" if done
                                      else "編集の途中を保存しますか？",
                                      buttons.Save | buttons.Discard | buttons.Cancel, buttons.Cancel)
        return answer == buttons.Discard or (answer == buttons.Save and self.save())

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, "保存した編集を開く", picking_folder(self.settings, "edit"),
                                              "動画編集 (*.json)")
        if path:
            try:
                movie, moved = Movie.load_moved(path)
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
                QMessageBox.warning(self, "読み込めません", str(exc))
                return
            if self.may_replace():
                self.movie = self.saved = movie
                self.edit_file = path
                remember_picked(self.settings, "edit", path)
                self.undo_stack.clear()
                self.redo_stack.clear()
                # 書き出した動画は、前の編集の物。残すと、いま開いた編集の動画に見える。
                self.exported = None
                self.play_result.hide()
                self.open_result.hide()
                self.refresh(0)
                self.tell_moved(moved, f"「{Path(path).name}」を開きました。")

    def tell_moved(self, names, otherwise=""):
        """元の場所に無く、編集と同じフォルダーのファイルに替えた素材を、状況の欄で伝える。無ければ otherwise を出す。"""
        shown = "、".join(f"「{name}」" for name in names[:5]) + (f" ほか {len(names) - 5} 件" if len(names) > 5 else "")
        if names:
            otherwise = (f"元の場所に無い {shown} は、編集と同じフォルダーにある同じ名前のファイルに替えて開きました。"
                         "中身が違うときは、元の場所に素材を戻してから開き直してください。")
        if otherwise:
            self.status.setText(otherwise)

    def export(self, preview):
        if self.job or not self.movie.clips:
            return
        self.player.pause()
        if preview:
            try:
                self.temp = work_folder("movie-preview-")
            except ValueError as exc:
                self.status.setText(str(exc))
                return
            path = str(Path(self.temp.name) / "preview.mp4")
        else:
            path, _ = QFileDialog.getSaveFileName(self, "動画を書き出す", save_suggestion(self.settings), "MP4 (*.mp4)",
                                                  options=QFileDialog.Option.DontConfirmOverwrite)
            if not path:
                return
            try:
                path = selected_mp4(path)
            except FileExistsError as exc:
                self.status.setText(str(exc))
                return
        self.start_job(Encode(self.movie, path, preview, self))

    def compare(self, index):
        self.other.stop()
        self.other.setSource(QUrl())
        self.other_image.clear()
        self.other_picture = QPixmap()
        self.other_clip = None
        self.other_image.setVisible(index > 0)
        if not 0 < index <= len(self.movie.clips):
            return
        clip = self.other_clip = self.movie.clips[index-1]
        if clip.still:
            self.compare_picture(QPixmap(clip.path))
        else:
            self.other.setSource(QUrl.fromLocalFile(clip.path))
            self.other.pause()
            self.sync_compare(self.slider.value())

    def compare_picture(self, picture):
        if not picture.isNull():
            self.other_picture = picture
            self.other_image.setPixmap(picture.scaled(self.other_image.size()-QSize(6,6),
                Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def sync_compare(self, pos):
        active = self.current()
        other = self.other_clip
        if active and other and not other.still:
            fraction = max(0,min(1,(pos-active.start)/max(1,active.end-active.start)))
            self.other.setPosition(min(other.end-1, other.start+round((other.end-other.start)*fraction)))

    def motion(self, bridge, loop=False, prompt="", seconds=1):
        row = len(self.movie.clips)-1 if loop else self.timeline.currentColumn()
        if self.job or not self.current() or (bridge and not loop and row+1 >= len(self.movie.clips)):
            self.status.setText("前の動画を選択してください。間を生成するには次の素材も必要です。")
            return
        dialog = QDialog(self)
        keep_inside(dialog)
        dialog.setWindowTitle("末尾から先頭へ戻る動画を生成" if loop else "間の動画を生成" if bridge else "続きを生成")
        form = QFormLayout(dialog)
        text = QPlainTextEdit()
        text.setTabChangesFocus(True)
        text.setPlaceholderText("例：ゆっくり振り向き、目を閉じて微笑む")
        form.addRow("動きの指示", text)
        length = number(1,4," 秒")
        machine = choices([name for name, _ in MOTION_MODELS])
        machine.setCurrentIndex(0 if getting_started.h3_first() else 1)
        form.addRow("追加する長さ", length)
        form.addRow("モデル",machine)
        auto = QCheckBox("重複する動作が見つかれば生成せず、合わせる")
        if bridge and not loop:
            auto.setChecked(True)
            form.addRow(auto)
        note = QLabel(MOTION_NOTE)
        note.setWordWrap(True)
        machine.currentIndexChanged.connect(lambda: note.setText(MOTION_NOTE))
        form.addRow(note)
        ok = QPushButton("保存先を選んで生成")
        form.addRow(ok)
        ok.setEnabled(False)
        text.textChanged.connect(lambda: ok.setEnabled(bool(text.toPlainText().strip())))
        text.setPlainText(prompt)
        length.setValue(seconds)
        checked = []  # 重複を確かめた結果。窓を開いている間は動画が変わらないので、1 回だけ確かめる
        def joined():
            """重複する動作に合わせることを選んでいて、重複があれば True を返す。確認の途中で窓を閉じたときも True を返す。"""
            if loop or not bridge or not auto.isChecked():
                return False
            if not checked:
                fields = (text, length, machine, auto, ok)
                for field in fields:
                    field.setEnabled(False)
                job = self.find_same_motion(dialog, row, note)
                for field in fields:
                    field.setEnabled(True)
                ok.setFocus()
                if not dialog.isVisible():
                    return True
                note.setText(MOTION_NOTE)
                checked.append(job)
            if checked[0].same:
                dialog.accept()
            return checked[0].same
        ok.clicked.connect(lambda: self.check_motion(dialog, MOTION_MODELS[machine.currentIndex()][1], note, joined, text.toPlainText()))
        if not dialog.exec():
            return
        if checked and checked[0].same and auto.isChecked():
            self.insert_motion(checked[0])
            if hasattr(self,"chat_panel"):
                self.chat_panel.session.post(self.status.text())
            return
        agreed, budget = cloud_view.budget_for(self, MOTION_MODELS[machine.currentIndex()][1], [length.value()])
        if not agreed:
            self.status.setText(cloud_view.LEFT)
            return
        path, _ = QFileDialog.getSaveFileName(self, "新しい動画を保存", "つなぎ.mp4" if bridge else "続き.mp4", "MP4 (*.mp4)",
                                                options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return
        try:
            path = selected_mp4(path)
        except FileExistsError as exc:
            self.status.setText(str(exc))
            return
        self.player.pause()
        job = MotionJob(self.movie, path, False, self)
        job.loop = loop
        job.budget = budget
        job.options = (row, bridge, text.toPlainText().strip(), length.value(),
                       MOTION_MODELS[machine.currentIndex()][1], auto.isChecked())
        self.start_job(job)

    def find_same_motion(self, dialog, row, note):
        """row 番目と次のクリップに重なる動きがあるかを確かめ、終わった仕事を返す。dialog を閉じると中止する。"""
        job = SameMotionJob(self.movie, row, self)
        wait = QEventLoop()
        job.stage.connect(note.setText)
        job.finished.connect(wait.quit)
        dialog.finished.connect(job.requestInterruption)
        job.start()
        wait.exec()
        job.wait()
        job.deleteLater()
        return job

    def check_motion(self, dialog, engine, note, joined, prompt=""):
        """選んだモデルを使えるなら、入力の窓を閉じて保存先へ進む。使えないときは、理由か準備の窓を出す。

        joined は、生成せずに前後の動作を合わせられたかを返す関数。合わせるだけなら AI も GPU も要らないので、
        モデルを使えないときは、断る前にこれを確かめる。確かめられなかったとき（素材を読めないなど）は、
        生成が要るときと同じに進む。

        断ったり、別のモデルに替えたりするときに指示を打ち直さなくて済むよう、使えると分かるまで窓を閉じない。
        """
        from .first_setup import Plan
        reason = getting_started.engine_blocked(engine)
        japanese = bool(re.search(r"[ぁ-ヿ一-鿿]", prompt))
        plan = Plan(engine if not reason else "", japanese=japanese, swap=False)
        needs = not reason and bool(plan.items)
        if (reason or needs) and joined():
            return
        if reason:
            note.setText(reason)
        elif needs:
            def declined(text):
                note.setText(getting_started.SETUP_AGAIN if text == getting_started.SETUP_LATER else text)
            # 準備が CPU 用で終わることもあるので、済んだあとにもう一度見る
            self._setup_offer = getting_started.offer_setup(
                dialog, lambda: self.check_motion(dialog, engine, note, joined, prompt), declined, gpu=True, plan=plan,
                after="続けて保存先を聞き、動画を作ります。", again="「保存先を選んで生成」")
        else:
            dialog.accept()

    def start_job(self, job):
        self.workspace.setEnabled(False)
        self.preview.setEnabled(False)
        self.export_button.setEnabled(False)
        self.stop.show()
        self.play_result.hide()
        self.open_result.hide()
        self.job = job
        self.stage_text, self.close_asked = "", False
        job.stage.connect(self.show_stage)
        job.finished.connect(self.finished_export)
        job.start()

    def show_stage(self, text):
        """進み具合を出す。閉じようとした人には、次の進み具合に替わっても、閉じ方を残す。"""
        self.stage_text = text
        note = CLOSE_NOTE if self.close_asked and self.job and not self.job.isInterruptionRequested() else ""
        self.status.setText("\n".join(filter(None, (text, note))))

    def cut_silence(self):
        """音の無い所を、全部のクリップから切り取る。"""
        self.measure_sound(silence.tighten)

    def even_volume(self):
        """クリップごとに違う音の大きさをそろえる。"""
        self.measure_sound(loudness.even)

    def even_tone(self):
        """場面ごとに違う明るさと色の濃さをそろえる。場面をつないで作った 1 本の動画は、場面ごとに分けてから測る。"""
        from .chat_orders import cut_at_scenes
        apart = cut_at_scenes(self.movie, getattr(self, "scene_seconds", ()))
        self.measure_sound(lambda _now, *run: scene_tone.even(apart, *run))

    def hold_picture(self, hold=freeze.Hold(here=True), movie=None):
        """絵を止める。movie は、チャットの頼みで、場面ごとに分けた動画を渡すとき。"""
        row, point = max(0, self.timeline.currentColumn()), self.slider.value()
        self.measure_sound(lambda now, *run: freeze.add(movie or now, row, point, hold, *run))

    def play_backward(self, turn, movie=None):
        """場面を逆再生か往復にする。movie は、チャットの頼みで、場面ごとに分けた動画を渡すとき。"""
        row = max(0, self.timeline.currentColumn())
        self.measure_sound(lambda now, *run: backward.apply(movie or now, row, turn, *run))

    def measure_sound(self, work):
        if self.movie.clips and not self.job:
            job = SoundJob(self.movie, "", False, self)
            job.options = work
            self.start_job(job)

    def insert_motion(self, job):
        row, bridge = job.options[:2]
        clips = list(job.movie.clips)
        if job.result is None:
            clips[row+1] = replace(clips[row+1], join="動作を合わせる")
            self.status.setText("重複動作を検出しました。生成を省略し、書き出し時に動作を合わせます。")
        else:
            if bridge and not getattr(job, "loop", False):
                clips[row+1] = replace(clips[row+1],join="カット")
            clips.insert(row+1,job.result)
            told = getattr(job, "warning", "") or "新しい動画を挿入しました。左が元の区間、右が生成した区間です。"
            self.status.setText("\n".join(filter(None, (getattr(job, "moved", ""), told))))
        self.commit(replace(self.movie,clips=tuple(clips)),row+1)

    def finished_export(self):
        job, self.job = self.job, None
        job.deleteLater()
        self.workspace.setEnabled(True)
        self.preview.setEnabled(True)
        self.export_button.setEnabled(True)
        self.stop.hide()
        go_on = False
        call_attention(self)
        if job.error:
            self.status.setText(job.error)
        elif isinstance(job, MotionJob):
            self.insert_motion(job)
        elif isinstance(job, SoundJob):
            movie, told, *row = job.result
            self.commit(movie, *row or [0 if len(movie.clips) != len(self.movie.clips) else self.timeline.currentColumn()])
            self.status.setText(told)
        elif job.preview:
            self.status.setText("完成プレビューを作成しました。")
            dialog = Playback(job.path, self, following=self.export_button.text())
            dialog.player.play()  # 「完成プレビュー」を押した人に、もう一度「再生」を押させない
            go_on = dialog.exec() == Playback.NEXT
            dialog.deleteLater()
        else:
            remember_video(self.settings, job.path)
            self.exported = job.movie, job.path
            editor = self.editor()
            if editor is not None:
                editor.keep_exported(job.path)
            self.play_result.show()
            self.open_result.show()
            self.status.setText((getattr(job, "moved", "") or "書き出しました  " + job.path) + (
                "\n閉じると、続きから編集するためのファイルも、同じフォルダーに残ります。" if self.kept_beside_video() else ""))
        if hasattr(self,"chat_panel"):
            self.chat_panel.session.post(self.status.text())
        if self.temp:
            self.temp.cleanup()
            self.temp = None
        if go_on:
            self.export(False)

    def play_exported(self):
        path = self.exported[1]
        if not Path(path).is_file():
            self.status.setText("書き出した動画が見つかりません。移動か削除をしていないか確かめてください  " + path)
            return
        self.player.pause()
        dialog = Playback(path, self, temporary=False)
        dialog.player.play()
        dialog.exec()
        dialog.deleteLater()

    def open_exported(self):
        folder = existing_folder(Path(self.exported[1]).parent)
        if folder is None or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.status.setText("保存先のフォルダーを開けませんでした。")

    def keyPressEvent(self, event):
        # チャットの入力欄での Esc は、チャットから離れるだけにする。閉じると、書きかけの文が消える
        panel = getattr(self, "chat_panel", None)
        if event.key() == Qt.Key.Key_Escape and panel and panel.isAncestorOf(self.focusWidget() or self):
            self.tabs.setCurrentIndex(0)
            self.tabs.setFocus()
            return
        if not (panel and panel.isAncestorOf(self.focusWidget() or self)) and self.space(event):
            return
        super().keyPressEvent(event)

    def space(self, event):
        """スペースキーで、選んでいる区間を再生・一時停止する。文字の欄とボタンでは、その部品に任せて False を返す。"""
        if event.key() != Qt.Key.Key_Space or event.modifiers() or takes_space(self.focusWidget()):
            return False
        if not event.isAutoRepeat():
            self.play.click()
        return True

    def reject(self):
        if self.job:
            # 閉じると作成が途中で切れる。黙って無視すると固まって見えるので、閉じ方を伝える
            if not self.close_asked:
                self.close_asked = True
                self.show_stage(self.stage_text)
            return
        field = self.focusWidget()
        if isinstance(field, QAbstractSpinBox):
            field.interpretText()  # 打ちかけの数字を先に決める。決めずに閉じると、知らせずに失う
        if self.kept_beside_video() and self.keep_beside_video() or self.may_replace():
            self.other.stop()
            self.player.stop()
            self.player.setSource(QUrl())
            super().reject()
