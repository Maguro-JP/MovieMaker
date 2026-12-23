"""依頼文から脚本、絵コンテ、音声、編集可能な短編まで。"""
from dataclasses import replace
from pathlib import Path
import subprocess

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView,
    QInputDialog, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from . import chat_worker
from .ai_movie import turbo_size_text
from .cutting import JOINS, SIZES, Movie
from .media_check import source_codec
from .pipeline import find_ffmpeg
from .playback import Playback
from .video_model_store import format_size
from .story import (CANVASES, ENGINES, FX, LIGHT, MOODS, SAMPLE, Shot, Story, check_plan_length, content, direction,
                    duration,
                    finished_movie, joined_revision, produce, scene_limit, shared_design, silent_scenes, visual_path,
                    write_plan)


class ProductionJob(QThread):
    message = Signal(str)
    image = Signal(int, bytes)

    def __init__(self, task, parent):
        super().__init__(parent)
        self.task = task
        self.result = self.error = None

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError("制作を中止しました。完成した場面は再利用できます。")

    def board(self, index, path):
        self.check()
        frame = subprocess.run([find_ffmpeg(), "-v", "error", "-nostdin", "-ss", "0.8", "-i", path,
                                "-vf", "scale=192:108:force_original_aspect_ratio=decrease",
                                "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                               capture_output=True, timeout=30)
        if frame.stdout:
            self.image.emit(index, frame.stdout)

    def run(self):
        try:
            self.result = self.task(self)
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__


class StoryView(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("短編をつくる  |  MovieMaker")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        self.resize(1160, 790)
        self.job = self.path = self.output = None
        self.saved = None
        self.shared = ("", LIGHT)  # 依頼文から「人物・衣装」「背景・画風」の欄に入れた文
        self.typed = self.before_typed = None  # 依頼文の長さの語句から入れた秒数と、入れる前の秒数
        self.sources = []
        self.loading = False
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
            widget = QComboBox()
            widget.addItems(list(items))
            return widget

        def spin(lo, hi, value):
            widget = QSpinBox()
            widget.setRange(lo, hi)
            widget.setValue(value)
            return widget

        top = row()
        top.addWidget(QLabel("01   制作依頼", objectName="heading"))
        top.addStretch()
        btn(top, "資料絵から原画生成", self.model_drawings, True)
        btn(top, "チャット", self.open_chat)
        btn(top, "表情・待機", self.portrait)
        btn(top, "原画・待機", self.correct)
        btn(top, "見本を開く", self.example)
        btn(top, "脚本を開く", self.open_file)
        btn(top, "保存", self.save)
        btn(top, "別名で保存", lambda: self.save(True))
        brief = row()
        self.brief = QPlainTextEdit(objectName="instruction")
        self.brief.setPlaceholderText(SAMPLE)
        self.brief.setAccessibleName("制作依頼")
        self.brief.setFixedHeight(76)
        self.brief.textChanged.connect(self.sync_duration)
        brief.addWidget(self.brief, 1)
        self.duration = spin(3, 180, 30)
        self.duration.setSuffix(" 秒")
        brief.addWidget(self.duration)
        btn(brief, "AI で脚本を作成", self.plan, True)
        btn(brief, "依頼から一括制作", lambda: self.plan(True))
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
        design.addWidget(QLabel("シード"))
        self.seed = spin(0, 2147483647, 41)
        design.addWidget(self.seed)
        refs = row()
        self.reference = ""
        self.thumb = QLabel()
        self.thumb.setFixedSize(48, 48)
        refs.addWidget(self.thumb)
        btn(refs, "資料絵を選ぶ", self.choose_reference)
        btn(refs, "解除", lambda: self.set_reference(""))
        self.anchor = QCheckBox("待機姿勢を指定")
        self.anchor.setToolTip("資料絵を始点と終点にも指定します。構図を変える場合はオフにしてください。")
        self.anchor.toggled.connect(self.invalidate)
        refs.addWidget(self.anchor)
        self.join = combo(JOINS)
        refs.addWidget(QLabel("場面のつなぎ"))
        refs.addWidget(self.join)
        self.ref_info = QLabel()
        self.ref_info.setTextFormat(Qt.TextFormat.PlainText)
        refs.addWidget(self.ref_info, 1)
        from PySide6.QtWidgets import QMenu
        wan = QPushButton("Wan 1カット")
        menu = QMenu(wan)
        menu.addAction("全身の待機モーション（Wan 2.2・GPU）",self.wan_idle)
        menu.addAction("絵コンテを1場面に置換（Wan VACE）",self.single_take)
        wan.setMenu(menu)
        refs.addWidget(wan)
        btn(refs, "動画モデル（有料）", self.omni_take)
        actions = row()
        actions.addWidget(QLabel("02   絵コンテ", objectName="heading"))
        self.summary = QLabel(objectName="eyebrow")
        actions.addWidget(self.summary)
        actions.addStretch()
        btn(actions, "＋ 場面", self.add)
        btn(actions, "↑", lambda: self.move_row(-1))
        btn(actions, "↓", lambda: self.move_row(1))
        btn(actions, "削除", self.delete)
        btn(actions, "映像を差し替え", self.pick)
        btn(actions, "AI に修正依頼", self.revise)
        btn(actions, "この場面を生成", lambda: self.start_render(True))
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
        self.table.cellDoubleClicked.connect(self.play_shot)
        main.addWidget(self.table, 1)
        self.hint = QLabel("映像の指示と台詞はダブルクリックで編集できます。映像欄をダブルクリックすると再生します。", objectName="muted")
        self.hint.setWordWrap(True)
        main.addWidget(self.hint)
        sound = row()
        sound.addWidget(QLabel("03   仕上げ", objectName="heading"))
        self.engine = combo(ENGINES.values())
        sound.addWidget(self.engine)
        self.mood = combo(MOODS)
        sound.addWidget(QLabel("音楽"))
        sound.addWidget(self.mood)
        self.voice = QCheckBox("読み上げ")
        self.subtitles = QCheckBox("字幕")
        for option in (self.voice, self.subtitles):
            option.setChecked(True)
            sound.addWidget(option)
        sound.addStretch()
        self.play = btn(sound, "完成版を再生", self.play_finished)
        self.edit = btn(sound, "動画編集で開く", self.edit_movie)
        self.play.setEnabled(False)
        self.edit.setEnabled(False)
        btn(sound, "全場面を書き出す", self.start_render, True)
        self.engine_info = QLabel(objectName="muted")
        self.engine_info.setWordWrap(True)
        main.addWidget(self.engine_info)
        footer = QHBoxLayout()
        root.addLayout(footer)
        self.status = QLabel(f"AI 脚本の初回は約 {format_size(chat_worker.DEFAULT_BYTES)} を取得します。手動で場面を追加することもできます。")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        footer.addWidget(self.status, 1)
        self.stop = btn(footer, "中止", self.cancel)
        self.stop.hide()
        self.table.itemChanged.connect(self.changed)
        for field in (self.style, self.cast):
            field.textChanged.connect(self.invalidate)
        self.seed.valueChanged.connect(self.invalidate)
        self.engine.currentIndexChanged.connect(self.invalidate)
        self.engine.currentIndexChanged.connect(self.reference_info)
        self.engine.currentIndexChanged.connect(self.limit_lengths)
        self.engine.currentIndexChanged.connect(self.warn_long_scenes)
        self.reference_info()
        self.engine.currentIndexChanged.connect(self.drawing_info)
        self.canvas.currentIndexChanged.connect(self.drawing_info)
        self.drawing_info()
        self.saved = self.snapshot()

    def limit_lengths(self, *_):
        """長さの欄の上限を生成方式に合わせる。入力済みの長い秒数は黙って縮めず、書き出すときに断る。"""
        engine = list(ENGINES)[self.engine.currentIndex()]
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
        active = self.engine.currentText() in (ENGINES["vace"], ENGINES["vace_cpu"])
        self.anchor.setEnabled(active)
        name = Path(self.reference).name[:16]
        self.ref_info.setText(
            (name or "資料絵を選んでください") + (" ｜ CPU 低解像度・処理に時間がかかります" if self.engine.currentText() == ENGINES["vace_cpu"] else " ｜ 全生成場面で外見を参照・CUDA 必須")
            if active else (name + " ｜ この方式では参照しません" if name else "資料絵を選ぶと Wan VACE に切り替わります")
        )

    def drawing_info(self, *_):
        """SD-Turbo は小さく描いて引き伸ばすため、実際の作画の寸法を見せる。"""
        engine = list(ENGINES)[self.engine.currentIndex()]
        turbo = engine in ("turbo", "standard")
        if turbo:
            draft = engine == "turbo"
            size = SIZES[CANVASES[self.canvas.currentText()][1]]
            self.engine_info.setText(f"{ENGINES[engine]}：{turbo_size_text(size, draft)}します。"
                                     + ("構図と流れの確認用で、細部はぼやけます。" if draft else "GPU がある PC では、細部をもう一度描き足します。"))
        self.engine_info.setVisible(turbo)

    def open_chat(self):
        from .chat import popup,story_command
        popup(self,lambda raw:story_command(self,raw),
              lambda:"待機の別案  ｜  例：風だけ弱く、視線は右へ" if getattr(self,"last_idle",None)
              else "絵コンテ  ｜  例：2場面目の台詞を「行こう」に")

    def set_reference(self, path):
        self.last_idle = None
        self.reference = path
        self.thumb.clear()
        self.thumb.setToolTip(path)
        if path:
            self.thumb.setPixmap(QPixmap(path).scaled(48, 48, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            if self.engine.currentText() != ENGINES["vace_cpu"]:
                self.engine.setCurrentText(ENGINES["vace"])
        elif self.engine.currentText() in (ENGINES["vace"], ENGINES["vace_cpu"]):
            self.engine.setCurrentText(ENGINES["wan"])
        self.reference_info()
        self.invalidate()

    def portrait(self, previous=None, *, plan_only=False):
        from .motion_plan import MotionPlan
        from hashlib import sha256
        from PySide6.QtCore import QPointF
        from .save_location import selected_mp4
        from PySide6.QtGui import QImageReader, QPainter, QPen
        if not self.reference:
            self.choose_reference()
        if not self.reference:
            return
        reference = self.reference
        try:
            digest = sha256(Path(reference).read_bytes()).hexdigest()
        except OSError:
            self.status.setText("資料絵を開けません。")
            return
        reader = QImageReader(reference)
        reader.setAutoTransform(True)
        src = QPixmap.fromImage(reader.read())
        if src.isNull():
            self.status.setText("資料絵を読み込めません。")
            return
        dialog = QDialog(self)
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
        gaze = QComboBox()
        gaze.addItems(["左を見る", "正面のまま", "右を見る"])
        gaze.setCurrentIndex(1-preset)
        motion = QComboBox()
        motion.addItems(["目を閉じて微笑む", "まばたき"])
        motion.setCurrentIndex(0 if smiling else 1)
        seconds = QSpinBox()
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
        strength = QSpinBox()
        strength.setRange(25,140)
        strength.setValue(100)
        strength.setPrefix("動き ")
        strength.setSuffix(" %")
        breeze = QSpinBox()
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
        if not dialog.exec():
            return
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
                          breeze.value() if full.isChecked() else 0)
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
        self.run(lambda job: plan.render(reference,output,job.check,job.message.emit),
                 lambda path: self.review_idle(path,action,length,src))

    def review_idle(self,path,action,length,reference):
        self.status.setText(f"候補の保存先  {path}")
        preview = Playback(str(path),self,temporary=False,reference=reference)
        result = preview.review(can_add=len(self.sources)<30)
        preview.deleteLater()
        self.last_idle = Path(path)
        if hasattr(self.parent(),"conversation"):
            self.parent().conversation.post("待機候補  "+Path(path).name+"  "+action)
        if result == 3:
            self.open_chat()
        elif result == 2:
            self.portrait(previous=Path(path))
        elif result == 1 and len(self.sources)<30:
            shots = self.snapshot().shots
            self.set_output(None)
            self.set_rows(shots+(Shot(action,seconds=length,source=str(path)),),len(shots))

    def review_take(self,path,action,length,reference=None):
        if reference is None:
            self.play_video(path)
        else:
            Playback(str(path),self,temporary=False,reference=reference).exec()
        self.status.setText(f"候補の保存先  {path}")
        shots = self.snapshot().shots
        if len(shots) < 30 and QMessageBox.question(
                self, "試写", "最後に新しい場面として追加しますか？",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes:
            self.set_output(None)
            self.set_rows(shots+(Shot(action,seconds=length,source=str(path)),),len(shots))

    def omni_take(self):
        import os
        from PySide6.QtCore import QBuffer, QIODevice
        from PySide6.QtGui import QImageReader
        from .omni import render
        from .save_location import selected_mp4
        if not self.reference:
            self.choose_reference()
        if not self.reference:
            return
        reader = QImageReader(self.reference)
        reader.setAutoTransform(True)
        image = QPixmap.fromImage(reader.read())
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        if image.isNull() or not image.save(buf,"PNG"):
            self.status.setText("資料絵を読み込めません。")
            return
        png = bytes(buf.data())
        dialog = QDialog(self)
        dialog.setWindowTitle("資料絵を動画モデルに送る  ｜  Gemini Omni Flash")
        form = QVBoxLayout(dialog)
        preview = QLabel()
        preview.setPixmap(image.scaled(440,230,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        form.addWidget(preview,0,Qt.AlignCenter)
        prompt = QPlainTextEdit()
        prompt.setPlainText(self.brief.toPlainText().strip() or
            "この絵をキャラクター資料として、全身の待機アニメを描いてください。"
            "顔・衣装・手指の形を保ち、足の位置とカメラは固定。"
            "自然に呼吸し、一度まばたき。風に髪と袖が遅れてなびき、最後は元の姿勢に戻る。字幕なし。")
        form.addWidget(prompt)
        controls = QHBoxLayout()
        aspect = QComboBox()
        aspect.addItems(["9:16","16:9"])
        aspect.setCurrentIndex(int(image.width()>image.height()))
        duration = QSpinBox()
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
                 lambda path: self.review_take(path,action,length))

    def model_drawings(self):
        from .story import generate_drawings
        import os
        if not self.reference or not Path(self.reference).is_file():
            self.status.setText("「資料絵を選ぶ」でキャラクターの画像を指定してください。")
            return
        story = self.snapshot()
        i = self.table.currentRow()
        dialog = QDialog(self)
        dialog.setWindowTitle("資料絵と指示から原画を生成")
        form = QVBoxLayout(dialog)
        reference = QLabel()
        reference.setAlignment(Qt.AlignCenter)
        reference.setPixmap(QPixmap(self.reference).scaled(250,200,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        form.addWidget(reference)
        form.addWidget(QLabel("モデルに渡す指示  ｜  動作・表情・画角・衣装"))
        prompt = QPlainTextEdit()
        action = story.shots[i].action if i >= 0 else story.brief
        if action == "新しい場面":
            action = story.brief
        prompt.setPlainText("。".join(v for v in (action.strip(),story.cast,story.style) if v))
        prompt.setFixedHeight(105)
        form.addWidget(prompt)
        model = QComboBox()
        model.addItems(["ローカル  SD-Turbo img2img（下書き）","OpenAI  GPT Image 1.5・4枚（外部送信・有料）",
                        "OpenAI  GPT Image 1.5・全身6枚／白背景（外部送信・有料）"])
        form.addWidget(model)
        notice = QLabel()
        notice.setWordWrap(True)
        form.addWidget(notice)
        ok = QPushButton()
        form.addWidget(ok)
        def update(*_):
            remote = model.currentIndex() in (1,2)
            key_missing = remote and not os.getenv("OPENAI_API_KEY","").strip()
            notice.setText(("表示中の資料絵と指示を OpenAI に送ります。API 利用料が発生します。中止後も課金される場合があります。"
                            + (" OPENAI_API_KEY を設定して再起動してください。" if key_missing else ""))
                           if remote else "端末内で4枚を作成します。画像は外部に送信しません。顔や衣装が変化することがあります。")
            ok.setText("保存先を選んで OpenAI に送信" if remote else "保存先を選んで端末で生成")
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
        provider = ("local","openai","openai_full")[model.currentIndex()]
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
        import tempfile
        from .sheet import split_sheet
        dialog = QDialog(self)
        dialog.setWindowTitle("原画シートを分割")
        form = QVBoxLayout(dialog)
        preview = QLabel()
        preview.setPixmap(QPixmap(str(path)).scaled(530,300,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        form.addWidget(preview,0,Qt.AlignCenter)
        row = QHBoxLayout()
        controls = []
        for label, value in (("列",3),("行",2)):
            control = QSpinBox()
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
        temp = tempfile.TemporaryDirectory(prefix="moviemaker-sheet-")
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
        side = QComboBox()
        side.addItems(["右側を遅らせる","左側を遅らせる"])
        lag = QSpinBox()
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
                self.review_take(path,prompt or "待機モーション",seconds,first_key)
                return
            if i < 0:
                self.review_take(path,prompt or "原画から生成",seconds,first_key)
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
                self.refresh_boards()
            else:
                self.status.setText(f"編集は変更していません。候補の保存先  {path}")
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
        path, _ = QFileDialog.getOpenFileName(self, "キャラクターの資料絵", filter="画像 (*.png *.jpg *.jpeg *.webp)")
        if path:
            if QPixmap(path).isNull():
                self.status.setText("資料絵を読み込めません。")
                return
            self.set_reference(path)

    def wan_idle(self):
        from .wan_idle import IDLE
        from .story import wan_idle_take
        from .save_location import selected_mp4
        from PySide6.QtGui import QImageReader
        if not self.reference:
            self.choose_reference()
        if not self.reference:
            return
        ref = self.reference
        reader = QImageReader(ref)
        reader.setAutoTransform(True)
        pix = QPixmap.fromImage(reader.read())
        if pix.isNull():
            self.status.setText("資料絵を読み込めません。")
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("全身の待機モーション  ｜  Wan 2.2 TI2V 5B")
        form = QVBoxLayout(dialog)
        preview = QLabel()
        preview.setPixmap(pix.scaled(360,220,Qt.KeepAspectRatio,Qt.SmoothTransformation))
        form.addWidget(preview,0,Qt.AlignCenter)
        form.addWidget(QLabel("資料絵を開始フレームとして使います。動作は自由に編集できます。"))
        prompt = QPlainTextEdit()
        prompt.setPlainText(self.brief.toPlainText().strip() or IDLE)
        form.addWidget(prompt)
        default = QPushButton("待機の例文を使う（呼吸・視線・まばたき・風）")
        default.clicked.connect(lambda:prompt.setPlainText(IDLE))
        form.addWidget(default)
        row = QHBoxLayout()
        # 終わりの 2 つは、チャットの Wan 2.2 と同じ寸法。選べるようにするだけで、既定は前の 5 つから選ぶ。
        sizes = [(512,768),(768,512),(640,640),(704,1280),(1280,704),(832,480),(480,832)]
        size = QComboBox()
        size.addItems([f"{w} × {h}" for w,h in sizes])
        size.setCurrentIndex(min(range(5),key=lambda i:abs(
            sizes[i][0]/sizes[i][1]-pix.width()/pix.height())))
        length = QSpinBox()
        length.setRange(1,5)
        length.setValue(4)
        length.setSuffix(" 秒")
        for control in (size,length,QLabel(f"シード {self.seed.value()}")):
            row.addWidget(control)
        form.addLayout(row)
        form.addWidget(QLabel("端末内で推論。BF16対応 NVIDIA GPU と CUDA 版 PyTorch が必要です。\n"
                              "初回はモデル取得に最大約35 GB。出力は24 fps、無音です。"))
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
        self.run(lambda job:wan_idle_take(ref,action,seconds,seed,dimensions,output,
                                          job.check,job.message.emit),
                 lambda path:self.review_take(path,action,seconds,pix))

    def single_take(self):
        text = self.brief.toPlainText().strip()
        if not text or not self.reference or self.engine.currentText() not in (ENGINES["vace"], ENGINES["vace_cpu"]):
            self.status.setText("資料絵と Wan VACE を選び、依頼欄に動作を入力してください。")
            return
        if self.sources and QMessageBox.question(self, "1カット制作", "絵コンテを1場面に置き換えますか？") != QMessageBox.StandardButton.Yes:
            return
        path = self.choose_path()
        if not path:
            return
        self.path = path
        self.set_output(None)
        self.set_rows((Shot(text, seconds=min(5, self.duration.value())),))
        self.start_render()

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

    def snapshot(self):
        shots = []
        for i, (source, take) in enumerate(self.sources):
            shots.append(Shot(self.table.item(i, 1).text(), self.table.item(i, 2).text(),
                              self.table.cellWidget(i, 3).value(), self.table.cellWidget(i, 4).currentText(),
                              take, source))
        return Story(self.brief.toPlainText(), tuple(shots), self.style.text(), self.cast.text(),
                     self.mood.currentText(), list(ENGINES)[self.engine.currentIndex()], self.seed.value(),
                     self.voice.isChecked(), self.subtitles.isChecked(), self.reference, self.join.currentText(), self.canvas.currentText(), self.anchor.isChecked())

    def invalidate(self, *_):
        for i, (source, _) in enumerate(self.sources):
            if not source:
                self.table.cellWidget(i, 0).setText("未生成")

    def changed(self, item):
        if item.column() == 1:
            i = item.row()
            if self.sources[i][0]:
                self.sources[i] = ("", 0)
                self.status.setText("映像指示の変更に伴い、この場面を AI 生成に切り替えました。元のファイルは残ります。")
            # 指示を変えた場面は作り直す。作成済みの映像の秒数には戻せなくなる。
            self.limit_lengths()
            self.table.cellWidget(i, 0).setText("未生成")

    def update_summary(self):
        total = sum(self.table.cellWidget(i, 3).value() for i in range(len(self.sources)))
        self.summary.setText(f"{len(self.sources)} 場面  /  {total} 秒")

    def set_rows(self, shots, current=0, refresh=True):
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.sources = []
        for i, shot in enumerate(shots):
            self.table.insertRow(i)
            self.sources.append((shot.source, shot.take))
            label = QLabel("素材" if shot.source else "未生成", objectName="preview")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            self.table.setCellWidget(i, 0, label)
            for j, text in enumerate((shot.action, shot.words), 1):
                self.table.setItem(i, j, QTableWidgetItem(text))
            sec = QSpinBox()
            sec.setRange(1, 10)
            sec.setValue(shot.seconds)
            sec.valueChanged.connect(self.update_summary)
            sec.valueChanged.connect(lambda _v, index=i: self.duration_changed(index))
            self.table.setCellWidget(i, 3, sec)
            fx = QComboBox()
            fx.addItems(FX)
            fx.setCurrentText(shot.fx)
            self.table.setCellWidget(i, 4, fx)
        self.table.blockSignals(False)
        if shots:
            self.table.setCurrentCell(min(current, len(shots)-1), 1)
        self.limit_lengths()
        self.refresh_length_notice()
        self.update_summary()
        if refresh:
            self.refresh_boards()

    def duration_changed(self, i):
        if not self.sources[i][0]:
            self.table.cellWidget(i, 0).setText("未生成")
        # 上限以下に直した欄は、上限より長い秒数をもう入れられないようにする。
        self.limit_lengths()
        self.refresh_length_notice()

    def add(self):
        shots = self.snapshot().shots
        if len(shots) < 30:
            self.set_rows(shots + (Shot("新しい場面"),), len(shots))

    def delete(self):
        shots = list(self.snapshot().shots)
        i = self.table.currentRow()
        if i >= 0:
            shots.pop(i)
            self.set_rows(shots, i)

    def move_row(self, delta):
        shots = list(self.snapshot().shots)
        i = self.table.currentRow()
        if i >= 0 and 0 <= i+delta < len(shots):
            shots.insert(i+delta, shots.pop(i))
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
        def full(name):
            return str((self.path.parent / name).resolve()) if name and self.path else name
        return replace(content(story), reference=full(story.reference),
                       shots=tuple(replace(shot, source=full(shot.source)) for shot in content(story).shots))

    def finished_is_wanted(self):
        """書き出したあとに内容を変えていたら、変える前の動画だと伝えて、開くかどうかを聞く。"""
        if self.movie_content(self.snapshot()) == self.made:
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
            self.status.setText("この場面はまだ生成されていません。")

    def edit_movie(self):
        if not self.finished_is_wanted():
            return
        from .studio import Studio
        dialog = Studio(self.parent()._settings, self)
        try:
            dialog.movie = dialog.saved = Movie.load(self.output.with_suffix(".movie.json"))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            self.status.setText(str(exc))
            dialog.deleteLater()
            return
        dialog.refresh(0)
        dialog.exec()
        dialog.deleteLater()

    def may_replace(self):
        if self.saved == self.snapshot():
            return True
        b = QMessageBox.StandardButton
        answer = QMessageBox.question(self, "脚本の変更", "現在の脚本を保存しますか？",
                                      b.Save | b.Discard | b.Cancel, b.Cancel)
        return answer == b.Discard or (answer == b.Save and self.save())

    def example(self):
        self.open_file(Path(__file__).resolve().parents[1]/"examples"/"rain"/"雨宿り.story.json")

    def open_file(self, path=None):
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "脚本を開く", filter="脚本 (*.story.json)")
        if not path or not self.may_replace():
            return
        try:
            story = Story.load(path)
            output = finished_movie(path, story)
        except (OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
            self.status.setText(str(exc))
            return
        self.path = Path(path)
        self.brief.setPlainText(story.brief)
        self.shared = shared_design(story.brief)
        self.cast.setText(story.cast)
        self.style.setText(story.style)
        self.mood.setCurrentText(story.mood)
        # 生成方式を戻す間は、前の脚本の場面が表に残っている。その場面の長さを知らせない。
        self.loading = True
        try:
            self.set_reference(str((self.path.parent / story.reference).resolve()) if story.reference else "")
            self.engine.setCurrentText(ENGINES[story.engine])
        finally:
            self.loading = False
        self.anchor.setChecked(story.anchor)
        self.join.setCurrentText(story.join)
        self.canvas.setCurrentText(story.canvas)
        self.seed.setValue(story.seed)
        self.voice.setChecked(story.voice)
        self.subtitles.setChecked(story.subtitles)
        self.set_rows(story.shots)
        self.saved = self.snapshot()
        if output is None and self.path.name == "雨宿り.story.json":
            output = self.path.parent / "作品-01.mp4"
            if not (output.is_file() and output.with_suffix(".movie.json").is_file()):
                output = None
        self.set_output(output)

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
        self.path = path
        self.sources = [(s.source, s.take) for s in story.shots]
        self.saved = story
        self.status.setText(f"保存しました  {path}")
        return True

    def plan(self, auto=False):
        brief = self.brief.toPlainText().strip()
        seconds = self.duration.value()
        engine = list(ENGINES)[self.engine.currentIndex()]
        if not brief:
            self.status.setText("制作依頼を入力してください。")
            return
        try:
            # 作れない長さは、置き換えの確認や保存先を聞く前に断る。
            check_plan_length(seconds, engine)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        if self.sources and QMessageBox.question(self, "脚本を作り直す", "現在の場面を新しい案に置き換えますか？") != QMessageBox.StandardButton.Yes:
            return
        destination = self.choose_path() if auto else None
        if auto and not destination:
            return
        def finish(shots):
            self.path = destination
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
            self.set_rows(shots, refresh=not auto)
            self.hint.setText("AI 脚本の不足部分には依頼文を使います。台詞や共通の外見は必要に応じて調整してください。")
            self.status.setText("脚本案を作成しました。各場面の指示や台詞を確認してください。")
            if auto:
                self.start_render()
        self.run(lambda job: write_plan(brief, seconds, job.check, job.message.emit, engine=engine), finish)

    def revise(self):
        i = self.table.currentRow()
        if i < 0:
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
            text = f"{proposal.action}\n\n{proposal.words}\n\n{fallback}この案を採用しますか？"
            if QMessageBox.question(self, "修正案", text) == QMessageBox.StandardButton.Yes:
                changes = list(story.shots)
                changes[i] = replace(shot, action=proposal.action, words=proposal.words,
                                     source="", take=(shot.take+1)%10000)
                self.set_rows(changes, i)
                self.status.setText("修正案を反映しました。「この場面を生成」で確認できます。")
        self.run(lambda job: write_plan(brief, shot.seconds, job.check, job.message.emit, count=1), finish)

    def set_output(self, path, story=None):
        self.output = path
        self.made = self.movie_content(story or self.snapshot()) if path else None  # 動画を作ったときの内容
        self.play.setEnabled(bool(path))
        self.edit.setEnabled(bool(path))

    def start_render(self, single=False):
        row = self.table.currentRow() if single else None
        if row == -1 or not self.sources:
            self.status.setText("先に場面を追加してください。")
            return
        if not self.save():
            return
        story, folder = self.snapshot(), self.path.parent
        def finish(path):
            if not single:
                self.set_output(path, story)
            silent = "、".join(map(str, silent_scenes(story, folder))) if not single else ""
            note = f"場面 {silent} の台詞は読み上げられないため、無音です。" if silent else ""
            self.status.setText(f"書き出しました。{note}顔・衣装・動作をご確認ください。  {path}")
        self.run(lambda job: produce(story, folder, job.check, job.message.emit, row, job.board), finish)

    def refresh_boards(self):
        paths = [(i, self.location(i)) for i in range(len(self.sources))]
        paths = [(i, path) for i, path in paths if path.is_file()]
        if paths:
            def load(job):
                for i, path in paths:
                    job.board(i, str(path))
            self.run(load, lambda _: self.status.setText("絵コンテを読み込みました。"))

    def image(self, i, data):
        pix = QPixmap()
        if pix.loadFromData(data):
            self.table.cellWidget(i, 0).setPixmap(pix.scaled(126, 72, Qt.AspectRatioMode.KeepAspectRatio,
                                                           Qt.TransformationMode.SmoothTransformation))

    def cancel(self):
        if self.job:
            self.job.requestInterruption()
            self.stop.setEnabled(False)

    def run(self, fn, done):
        if self.job:
            return
        self.status.setText("準備しています…")
        self.form.setEnabled(False)
        self.stop.setEnabled(True)
        self.stop.show()
        self.job = ProductionJob(fn, self)
        self.job.message.connect(self.status.setText)
        self.job.image.connect(self.image)
        self.on_ready = done
        self.job.finished.connect(self.finished_job)
        self.job.start()

    def finished_job(self):
        job, self.job = self.job, None
        self.form.setEnabled(True)
        self.stop.hide()
        job.deleteLater()
        if job.error:
            self.status.setText(job.error)
        else:
            self.on_ready(job.result)

    def reject(self):
        if not self.job and self.may_replace():
            super().reject()
