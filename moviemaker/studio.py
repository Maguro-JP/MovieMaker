"""素材を切ってつなぎ、字幕と音を入れる動画編集画面。"""
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile

from PySide6.QtGui import QGuiApplication, QColor
from PySide6.QtCore import Qt, QThread, QUrl, Signal, QSize
from PySide6.QtGui import QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QTableWidget, QTableWidgetItem, QAbstractItemView, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSlider, QSpinBox, QSplitter, QSizePolicy,
    QVBoxLayout, QWidget,
)

from .cutting import JOINS, COLORS, EFFECTS, POSITIONS, SIZES, Movie, probe, render, continue_movie
from .playback import Playback
from .save_location import remember_video, save_suggestion, selected_mp4


# 立ち絵の待機で、前の動画があり資料絵が無いときに、編集画面の「制作チャット」に「生成: 」の文が届いたときの案内。
PORTRAIT_PICTURE_NOTICE = ("立ち絵の待機で新しい動画を作るときは、編集画面を閉じて、資料絵を選んでから、"
                           "チャットに「生成: 」に続けて指示を送ってください。")
# 資料絵を選ぶ窓を取り消したときの返事。入口のチャットと同じ言葉にする。
NO_ARTWORK_NOTICE = "資料絵を選んでから送信してください。"


def clock(ms):
    minutes, rest = divmod(round(ms), 60000)
    return f"{minutes:02d}:{rest / 1000:05.2f}"


def button(layout, title, callback, primary=False):
    control = QPushButton(title, objectName="export" if primary else "")
    control.setAutoDefault(False)
    control.clicked.connect(callback)
    layout.addWidget(control)
    return control


def choices(values):
    box = QComboBox()
    box.addItems(list(values))
    return box


def number(low, high, suffix="", decimals=0):
    box = QDoubleSpinBox() if decimals else QSpinBox()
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
        self.error = ""

    def run(self):
        try:
            render(self.movie, self.path, self.stage.emit, self.isInterruptionRequested, self.preview)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class MotionJob(Encode):
    warning = ""

    def run(self):
        try:
            row, bridge, prompt, seconds, engine, auto = self.options
            source = self.movie
            if self.loop:
                source = replace(source, clips=source.clips + source.clips[:1])
            self.result = continue_movie(source, row, self.path, bridge, prompt, seconds,
                                         engine, self.stage.emit, self.isInterruptionRequested, auto)
            if self.result is not None:
                from .media_check import clipping_warning
                self.warning = clipping_warning(self.result.path)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class Studio(QDialog):
    def __init__(self, settings, parent):
        super().__init__(parent)
        self.settings = settings
        self.movie = self.saved = Movie()
        self.undo_stack, self.redo_stack = [], []
        self.job = self.temp = self.clipboard = None
        self.syncing = False
        self.setWindowTitle("動画編集  |  MovieMaker")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1130, 770)
        self.setAcceptDrops(True)
        root = QVBoxLayout(self)
        self.workspace = QWidget()
        root.addWidget(self.workspace, 1)
        main = QVBoxLayout(self.workspace)
        main.setContentsMargins(4, 4, 4, 0)
        top = QHBoxLayout()
        main.addLayout(top)
        top.addWidget(QLabel("動画編集", objectName="heading"))
        button(top, "＋ 素材を追加", self.choose, True)
        button(top, "チャット", lambda:self.open_chat())
        button(top, "開く", self.load)
        button(top, "編集を保存", self.save)
        top.addStretch()
        self.undo = button(top, "元に戻す", lambda: self.history(self.undo_stack, self.redo_stack))
        self.redo = button(top, "やり直す", lambda: self.history(self.redo_stack, self.undo_stack))
        self.size_box = choices(SIZES)
        self.rate = choices(["24 fps", "25 fps", "30 fps", "60 fps"])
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
        self.compare_box = QComboBox()
        self.compare_box.setAccessibleName("左側に比較する区間")
        self.compare_box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        labels.addWidget(self.compare_box,1)
        labels.addWidget(self.source,1)
        self.compare_box.currentIndexChanged.connect(self.compare)
        self.thumbs = {}
        self.picture = QPixmap()
        self.image = QLabel(objectName="preview")
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.image.setMinimumSize(260, 150)
        panes = QHBoxLayout()
        left.addLayout(panes, 1)
        self.other_clip = None
        self.other_image = QLabel(objectName="preview")
        self.other_image.setAlignment(Qt.AlignCenter)
        self.other_image.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
        panes.addWidget(self.other_image,1)
        panes.addWidget(self.image,1)
        self.other = QMediaPlayer(self)
        self.other_sink = QVideoSink(self)
        self.other.setVideoSink(self.other_sink)
        self.other_sink.videoFrameChanged.connect(lambda frame: self.compare_picture(QPixmap.fromImage(frame.toImage())) if frame.isValid() else None)
        self.other.mediaStatusChanged.connect(lambda status: self.sync_compare(self.slider.value()) if status == QMediaPlayer.MediaStatus.LoadedMedia else None)
        self.video = QVideoSink(self)
        self.video.videoFrameChanged.connect(self.video_frame)
        self.player = QMediaPlayer(self)
        if QGuiApplication.platformName() not in ("offscreen", "minimal"):
            self.audio = QAudioOutput(self)
            self.player.setAudioOutput(self.audio)
        self.player.setVideoSink(self.video)
        self.player.positionChanged.connect(self.position)
        self.player.errorOccurred.connect(lambda code, text: self.status.setText(text))
        self.player.playbackStateChanged.connect(lambda state: self.play.setText(
            "一時停止" if state == QMediaPlayer.PlaybackState.PlayingState else "再生"))
        self.player.mediaStatusChanged.connect(self.loaded)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("素材の再生位置")
        self.slider.valueChanged.connect(self.seek)
        left.addWidget(self.slider)
        controls = QHBoxLayout()
        left.addLayout(controls)
        self.play = button(controls, "再生", self.toggle)
        self.time = QLabel()
        controls.addWidget(self.time)
        controls.addStretch()
        self.trim_in = button(controls, "ここから", lambda: self.trim(True))
        self.trim_out = button(controls, "ここまで", lambda: self.trim(False))
        self.divide = button(controls, "分割", self.divide_here, True)
        form_body = QWidget()
        form = QFormLayout(form_body)
        form.setSpacing(9)
        self.fields = {}
        form.addRow(QLabel("クリップ", objectName="heading"))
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
        generate = QHBoxLayout()
        button(generate, "次との間を生成", lambda: self.motion(True))
        button(generate, "続きを生成", lambda: self.motion(False), True)
        form.addRow(generate)
        loop_button = QPushButton("末尾から先頭へ戻る動画を生成")
        loop_button.setAutoDefault(False)
        loop_button.clicked.connect(lambda: self.motion(True, loop=True))
        form.addRow(loop_button)
        field("start", "開始", number(0, 86400, " 秒", 3))
        field("end", "終了", number(0, 86400, " 秒", 3))
        field("speed", "速度", number(.5, 2, " 倍", 2))
        field("volume", "音量", number(0, 200, " %"))
        field("effect", "エフェクト", choices(EFFECTS))
        field("brightness", "明るさ", number(-100, 100, " %"))
        field("contrast", "コントラスト", number(0, 200, " %"))
        field("saturation", "彩度", number(0, 200, " %"))
        field("denoise", "映像補正", QCheckBox("ノイズを軽減"))
        field("fade", "フェード", QCheckBox("映像の始めと終わり"))
        field("join", "前の動画とのつなぎ", choices(JOINS))
        field("overlap_ms", "重ねる長さ", number(50, 2000, " ms"))
        self.fields["overlap_ms"].setToolTip("クロスフェード用。前後の短い方の1/3が上限。動作合わせは最大1秒を自動検出。")
        button_row = QPushButton("つなぎ方を全区間に適用")
        button_row.setAutoDefault(False)
        button_row.clicked.connect(self.apply_joins)
        form.addRow(button_row)
        apply = QPushButton("効果・速度・音量を全区間に適用")
        apply.setAutoDefault(False)
        apply.clicked.connect(self.apply_all)
        form.addRow(apply)
        form.addRow(QLabel("字幕", objectName="heading"))
        caption = QPlainTextEdit(objectName="instruction")
        caption.setPlaceholderText("この区間に表示するテキスト")
        caption.setFixedHeight(76)
        field("caption", "本文", caption)
        field("position", "位置", choices(POSITIONS))
        field("color", "文字色", choices(COLORS))
        field("font", "サイズ", number(16, 96))
        form.addRow(QLabel("BGM", objectName="heading"))
        music = QHBoxLayout()
        button(music, "音楽を選ぶ…", self.music)
        button(music, "外す", lambda: self.commit(replace(self.movie, music="")))
        form.addRow(music)
        self.track = QLabel()
        self.track.setWordWrap(True)
        self.track.setTextFormat(Qt.TextFormat.PlainText)
        form.addRow(self.track)
        self.level = number(0, 100, " %")
        form.addRow("BGM 音量", self.level)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(295)
        scroll.setWidget(form_body)
        split.addWidget(scroll)
        split.setSizes([790, 310])
        split.setChildrenCollapsible(False)
        self.size_box.currentTextChanged.connect(self.output_settings)
        self.rate.currentTextChanged.connect(self.output_settings)
        self.level.valueChanged.connect(self.output_settings)
        tools = QHBoxLayout()
        main.addLayout(tools)
        self.summary = QLabel(objectName="eyebrow")
        tools.addWidget(self.summary, 1)
        self.before = button(tools, "← 左へ", lambda: self.move_clip(-1))
        self.after = button(tools, "右へ →", lambda: self.move_clip(1))
        self.cut = button(tools, "切り取り", lambda: self.remove(True))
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
        self.timeline.setFixedHeight(216)
        self.timeline.setIconSize(QSize(48,30))
        self.timeline.verticalHeader().setDefaultSectionSize(32)
        self.timeline.horizontalHeader().setDefaultSectionSize(214)
        self.timeline.currentCellChanged.connect(self.select)
        main.addWidget(self.timeline)
        footer = QHBoxLayout()
        root.addLayout(footer)
        self.status = QLabel("素材プレビューは元映像です。字幕・効果・音は「完成プレビュー」で確認できます。", objectName="muted")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.stop = button(footer, "中止", lambda: self.job.requestInterruption())
        self.stop.hide()
        self.preview = button(footer, "完成プレビュー", lambda: self.export(True))
        self.export_button = button(footer, "MP4を書き出す", lambda: self.export(False), True)
        for key, action in (("Ctrl+Z", self.undo), ("Ctrl+Y", self.redo),
                            ("Ctrl+X", self.cut), ("Ctrl+C", self.copy), ("Ctrl+V", self.paste),
                            ("Ctrl+D", self.duplicate), ("Delete", self.delete), ("Ctrl+B", self.divide)):
            QShortcut(QKeySequence(key), self, activated=action.click)
        self.refresh(0)

    def open_chat(self, command="", note=""):
        """Open the chat and run the command that opened this screen. The note is added after its reply."""
        from .chat import popup,studio_context,studio_command
        popup(self,lambda raw:studio_command(self,raw),lambda:studio_context(self))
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

        入口と同じ順（資料絵、秒数と fps、絵の内容）に、入口と同じ読み方で確かめ、同じ言葉で断る。
        入口が始めると確かめられない生成モデルでは、閉じずに notice を返す。"""
        from .chat_video import output_fps, request, require_picture, video_prompt
        if engine == "wan":
            prompt = video_prompt(content, 5)[1]
            output_fps(content, owner._video_fps())
            require_picture(prompt, engine, marked=True)
            return
        if engine not in ("wan22", "vace", "ltx"):
            raise ValueError(notice)
        if not owner.artwork:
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

    def commit(self, movie, row=None, *, inline=False):
        if movie == self.movie or self.syncing:
            return
        old = self.timeline.currentColumn()
        self.undo_stack.append((self.movie, old))
        self.undo_stack = self.undo_stack[-100:]
        self.redo_stack.clear()
        self.movie = movie
        if inline:
            self.update_labels()
        else:
            self.refresh(old if row is None else row)

    def history(self, source, destination):
        if source:
            destination.append((self.movie, self.timeline.currentColumn()))
            self.movie, row = source.pop()
            self.refresh(row)

    def refresh(self, row):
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
        if self.movie.clips:
            pos = max(0,min(row,len(self.movie.clips)-1))
            self.timeline.setCurrentCell(self.lane(self.movie.clips[pos]),pos)
        if self.size_box.findText(self.movie.size)<0:
            self.size_box.addItem(self.movie.size)
        if self.rate.findText(f"{self.movie.fps} fps")<0:
            self.rate.addItem(f"{self.movie.fps} fps")
        self.size_box.setCurrentText(self.movie.size)
        self.rate.setCurrentText(f"{self.movie.fps} fps")
        self.level.setValue(self.movie.level)
        self.track.setText(Path(self.movie.music).name or "未選択")
        self.track.setToolTip(self.movie.music)
        self.syncing = False
        self.select()
        self.update_labels()

    @staticmethod
    def lane(clip):
        return {"元動画":0,"生成":1}.get(clip.origin,2)

    def update_labels(self):
        duration = sum(c.duration for c in self.movie.clips)
        duration -= sum(min(a.duration/3, b.duration/3, b.overlap_ms/1000)
                        for a, b in zip(self.movie.clips, self.movie.clips[1:]) if b.join == "クロスフェード")
        estimate = "最大 " if any(c.join == "動作を合わせる" for c in self.movie.clips[1:]) else ""
        self.summary.setText(f"タイムライン   {len(self.movie.clips)} 本   /   {estimate}{clock(duration * 1000)}")
        self.undo.setEnabled(bool(self.undo_stack))
        self.redo.setEnabled(bool(self.redo_stack))
        for i, c in enumerate(self.movie.clips):
            self.timeline.setHorizontalHeaderItem(i,QTableWidgetItem(f"{i+1:02d}    {c.duration:.2f} 秒    {c.join if i else ''}"))
            lane = self.lane(c)
            item = self.timeline.item(lane,i)
            item.setText(f"{c.origin}   {Path(c.path).stem[:12]}")
            item.setBackground(QColor(("#214768","#334576","#513776")[lane]))
            self.timeline.item(3,i).setText(c.caption.replace("\n"," ")[:26])
            self.timeline.item(4,i).setText((f"音声 {c.volume}% " if c.audio else "")+("♫ BGM" if self.movie.music else ""))
        self.setWindowTitle("動画編集" + (" *" if self.movie != self.saved else "") + "  |  MovieMaker")

    def select(self, *_):
        if self.syncing:
            return
        self.syncing = True
        c = self.current()
        row = self.timeline.currentColumn()
        self.compare_box.blockSignals(True)
        self.compare_box.setCurrentIndex(row if c and row>0 and c.origin!="元動画" else 0)
        self.compare_box.blockSignals(False)
        self.compare(self.compare_box.currentIndex())
        self.player.stop()
        self.player.setSource(QUrl())
        for control in (self.trim_in, self.trim_out, self.divide, self.slider, self.cut, self.copy,
                        self.duplicate, self.delete, self.preview, self.export_button, *self.fields.values()):
            control.setEnabled(bool(c))
        self.play.setEnabled(bool(c and not c.still))
        self.before.setEnabled(row > 0)
        self.after.setEnabled(0 <= row < len(self.movie.clips)-1)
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
        if hasattr(self,"chat_panel"):
            self.chat_panel.refresh()
        self.syncing = False

    def limits(self, c):
        self.fields["start"].setMaximum((c.end - 50) / 1000)
        self.fields["end"].setRange((c.start + 50) / 1000, c.length / 1000)
        self.slider.setRange(c.start, c.end)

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
        self.fit_picture()

    def video_frame(self, frame):
        c = self.current()
        if c and not c.still and frame.isValid():
            self.show_picture(QPixmap.fromImage(frame.toImage()))

    def loaded(self, status):
        c = self.current()
        if c and status == QMediaPlayer.MediaStatus.LoadedMedia:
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
        self.sync_compare(value)

    def seek(self, value):
        if self.syncing:
            return
        self.time.setText(clock(value))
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
        c = replace(self.current(), **changes)
        self.splice(1, (c,), inline=True)
        self.limits(c)

    def output_settings(self, *_):
        if not self.syncing:
            self.commit(replace(self.movie, size=self.size_box.currentText(), level=self.level.value(),
                                fps=float(self.rate.currentText().split()[0])), inline=True)

    def splice(self, count, new, offset=0, inline=False):
        i = max(0, self.timeline.currentColumn())
        clips = self.movie.clips
        self.commit(replace(self.movie, clips=clips[:i] + new + clips[i+count:]), i+offset, inline=inline)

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

    def apply_joins(self):
        c = self.current()
        if c:
            self.commit(replace(self.movie, clips=tuple(
                replace(other, join=c.join, overlap_ms=c.overlap_ms) for other in self.movie.clips)))

    def apply_all(self):
        c = self.current()
        if c:
            self.commit(replace(self.movie, clips=tuple(
                replace(other, effect=c.effect, brightness=c.brightness, contrast=c.contrast,
                        saturation=c.saturation, denoise=c.denoise, fade=c.fade, speed=c.speed, volume=c.volume)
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
        paths, _ = QFileDialog.getOpenFileNames(self, "素材を追加", filter="素材 (*.mp4 *.mov *.mkv *.webm *.avi *.m4v *.png *.jpg *.jpeg *.webp)")
        self.add_paths(paths)

    def add_paths(self, paths, *, initial=False):
        try:
            clips = tuple(probe(path) for path in paths)
            movie = self.movie
            if clips and not movie.clips and movie==Movie() and not clips[0].still:
                movie = replace(movie,size=clips[0].source_size or movie.size,
                                fps=clips[0].source_fps or movie.fps)
            self.commit(replace(movie, clips=movie.clips + clips), len(movie.clips))
            if initial:  # 開いた直後の状態を保存済みの基準にし、未保存の確認を出さない
                self.saved = self.movie
                self.undo_stack.clear()
                self.update_labels()
        except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            QMessageBox.warning(self, "素材を追加できません", str(exc))

    def dragEnterEvent(self, event):
        if not self.job and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if not self.job:
            self.add_paths([url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()])

    def music(self):
        path, _ = QFileDialog.getOpenFileName(self, "BGM を選ぶ", filter="音声 (*.wav *.mp3 *.m4a *.aac *.flac *.ogg)")
        if path:
            self.commit(replace(self.movie, music=path))

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "編集を保存", "動画編集.movie.json", "動画編集 (*.json)")
        if not path:
            return False
        try:
            self.movie.save(path if path.lower().endswith(".json") else path + ".movie.json")
        except OSError as exc:
            QMessageBox.warning(self, "保存できません", str(exc))
            return False
        self.saved = self.movie
        self.update_labels()
        self.status.setText("編集を保存しました。元の素材は移動せずに保管してください。")
        return True

    def may_replace(self):
        if self.movie == self.saved:
            return True
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(self, "未保存の編集", "編集を保存しますか？",
                                      buttons.Save | buttons.Discard | buttons.Cancel, buttons.Cancel)
        return answer == buttons.Discard or (answer == buttons.Save and self.save())

    def load(self):
        path, _ = QFileDialog.getOpenFileName(self, "編集を開く", filter="動画編集 (*.json)")
        if path:
            try:
                movie = Movie.load(path)
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
                QMessageBox.warning(self, "読み込めません", str(exc))
                return
            if self.may_replace():
                self.movie = self.saved = movie
                self.undo_stack.clear()
                self.redo_stack.clear()
                self.refresh(0)

    def export(self, preview):
        if self.job or not self.movie.clips:
            return
        self.player.pause()
        if preview:
            self.temp = tempfile.TemporaryDirectory(prefix="movie-preview-", ignore_cleanup_errors=True)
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
        dialog.setWindowTitle("末尾から先頭へ戻る動画を生成" if loop else "間の動画を生成" if bridge else "続きを生成")
        form = QFormLayout(dialog)
        text = QPlainTextEdit()
        text.setPlaceholderText("例：ゆっくり振り向き、目を閉じて微笑む")
        form.addRow("動きの指示", text)
        length = number(1,4," 秒")
        machine = choices(["Wan VACE / CUDA","Wan VACE / CPU 試作"])
        form.addRow("追加する長さ", length)
        form.addRow("モデル",machine)
        auto = QCheckBox("重複する動作が見つかれば生成せず、合わせる")
        if bridge and not loop:
            auto.setChecked(True)
            form.addRow(auto)
        form.addRow(QLabel("生成区間は無音です。初回は約19 GBのモデルを取得します。"))
        ok = QPushButton("保存先を選んで生成")
        form.addRow(ok)
        ok.setEnabled(False)
        text.textChanged.connect(lambda: ok.setEnabled(bool(text.toPlainText().strip())))
        text.setPlainText(prompt)
        length.setValue(seconds)
        ok.clicked.connect(dialog.accept)
        if not dialog.exec():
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
        job.options = (row, bridge, text.toPlainText().strip(), length.value(),
                       "vace_cpu" if machine.currentIndex() else "vace", auto.isChecked())
        self.start_job(job)

    def start_job(self, job):
        self.workspace.setEnabled(False)
        self.preview.setEnabled(False)
        self.export_button.setEnabled(False)
        self.stop.show()
        self.job = job
        job.stage.connect(self.status.setText)
        job.finished.connect(self.finished_export)
        job.start()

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
            self.status.setText("新しい動画を挿入しました。左が元の区間、右が生成した区間です。")
        self.commit(replace(self.movie,clips=tuple(clips)),row+1)
        if getattr(job, "warning", ""):
            self.status.setText(job.warning)

    def finished_export(self):
        job, self.job = self.job, None
        job.deleteLater()
        self.workspace.setEnabled(True)
        self.preview.setEnabled(True)
        self.export_button.setEnabled(True)
        self.stop.hide()
        if job.error:
            self.status.setText(job.error)
        elif isinstance(job, MotionJob):
            self.insert_motion(job)
        elif job.preview:
            self.status.setText("完成プレビューを作成しました。")
            dialog = Playback(job.path, self)
            dialog.exec()
            dialog.deleteLater()
        else:
            remember_video(self.settings, job.path)
            self.status.setText("書き出しました  " + job.path)
        if hasattr(self,"chat_panel"):
            self.chat_panel.session.post(self.status.text())
        if self.temp:
            self.temp.cleanup()
            self.temp = None

    def reject(self):
        if not self.job and self.may_replace():
            self.other.stop()
            self.player.stop()
            self.player.setSource(QUrl())
            super().reject()
