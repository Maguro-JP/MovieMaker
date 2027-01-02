"""指示欄から簡易アニメ、AI 作画、動画生成を実行する。"""
from dataclasses import asdict, dataclass, replace, is_dataclass
import os
from pathlib import Path
import subprocess
import threading
from types import SimpleNamespace

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)
from .fields import Choice, Whole, hide_choice
from . import fine_choice, long_movie, minimax_cloud, own_picture
from .ai_movie import frame_count, generate, needs_interpolation
from .atomic_output import publish_new_file
from .gpu_setup import awake_while
from .media_check import require_decodable_video
from .pipeline import ffmpeg_run, make_animation
from .presets import resolve_preset, resolve_subject_profile, subject_profile_names
from .save_location import moved_note, save_video, selected_mp4

# 動画モデルが 1 回で作れる長さ。16 fps・81 コマ（5 秒分）までで、それより長い動画は、場面に分けて作る（long_movie）。
# 短編の場面の上限（story.SCENE_LIMITS）と同じ値にする。
WAN_SECONDS = 5


@dataclass(frozen=True)
class Request:
    prompt: str
    source: str | None
    seconds: int
    fps: int
    destination: str
    size: tuple[int, int] = (320, 180)
    crf: int = 18
    engine: str = "simple"
    seed: int = 41
    motion: float = .55
    density: int = fine_choice.FINE
    reference: str = ""
    anchor: bool = False
    plan: object = None
    model_path: str = ""
    model_profile: str = ""
    stabilize: bool = False
    subject: str | None = None
    parts: tuple = ()     # 場面の（指示, 秒数）。空なら、指示の文から分ける。場面の内容を 1 つでも書き直した動画だけが持つ
    redo: int = 0         # made_from の動画の、何番目の場面を作り直すか。0 なら、全部を作る
    made_from: str = ""
    sample: tuple = ()    # 場面の絵の、人と場所と画風の見本にする絵の（文, シード）。空なら、見本を使わない


# 題材の表示名。プロファイルの名前そのものは presets.py が正で、
# ここは画面に出す言葉だけを持つ。
SUBJECT_LABELS = {"person": "人物"}


def size_for_subject(size, subject):
    """題材プロファイルの生成長辺に合わせ、画角を保って偶数寸法にする。

    題材未指定なら寸法はそのまま。簡易アニメ経路では steps /
    guidance / negative の効き先が無いため、題材が効くのは
    gen_long_side による生成サイズだけ（CLI・サーバ経路では
    プロファイル全体が効く）。AI 作画・AI 動画経路はモデル側の
    寸法制約があるため、この画面では題材欄自体を出さない。
    """
    if not subject:
        return tuple(size)
    long_side = resolve_subject_profile(subject)["gen_long_side"]
    width, height = size
    scale = long_side / max(width, height)
    scaled = (round(width * scale), round(height * scale))
    return scaled[0] - scaled[0] % 2, scaled[1] - scaled[1] % 2


def subject_tooltip(subject="person"):
    """題材の欄の説明。大きさは題材の決まりから作り、決まりを変えたときに文だけが古くならないようにする。"""
    long_side = resolve_subject_profile(subject)["gen_long_side"]
    width, height = size_for_subject((1280, 720), subject)
    return (f"{SUBJECT_LABELS.get(subject, subject)}を選ぶと、「画面」の大きさにかかわらず、動画の長い辺が {long_side} になります。\n"
            f"（1280 × 720 も 320 × 180 も、{width} × {height} になります）\n"
            "絵の内容は変わりません。元絵があるときは、元絵の大きさで作るので選べません。")


def first_picture(path):
    """動画の最初の絵。読めないときは空の絵を返す（動画はもうできているので、失敗にしない）。"""
    try:
        done = ffmpeg_run(["-nostdin", "-loglevel", "error", "-i", str(path), "-frames:v", "1",
                           "-f", "image2pipe", "-c:v", "png", "pipe:1"], capture_output=True, timeout=30)
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return QImage()
    return QImage.fromData(done.stdout, "PNG")


class Stopped(Exception):
    pass


class InstructionJob(QThread):
    stage = Signal(str, str)
    outcome = Signal(str, str, bool)
    poster = Signal(QImage)
    draft = Signal(QImage)

    def __init__(self, request, parent):
        super().__init__(parent)
        self.request = request
        self.cancelled = threading.Event()
        self._publish_lock = threading.Lock()
        self._publishing = False
        self.budget = None  # 有料のオンライン版で作るときの、利用者が同意した料金
        self.moved = ""  # 頼まれた所に書けず、別の場所に保存したときの知らせ

    def stop(self):
        with self._publish_lock:
            if self._publishing:
                return False
            self.cancelled.set()
        return True

    def _rename(self, source, destination):
        publish_new_file(source, destination)

    def _commit(self, source, destination):
        # 停止と保存確定のどちらを先に受け付けたか、短いロックで一度だけ決める。
        # 実際のディスク書き込み中にUIの停止操作を待たせない。
        with self._publish_lock:
            self._check()
            self._publishing = True
        self.stage.emit("保存確定", "ここからは中止できません。")
        self._rename(source, destination)

    def _check(self):
        if self.cancelled.is_set():
            raise Stopped()

    def _stage(self, stage):
        self._check()
        # 書き出しは、指定先に確定してから通知する。一時ファイル名を表示しない。
        if stage.name != "書き出し":
            self.stage.emit(stage.name, stage.detail)

    @awake_while
    def run(self):
        req = self.request
        try:
            frames = []
            def build(tmp):
                self._check()
                if req.engine != "simple":
                    many = len(long_movie.parts_of(req)) > 1
                    with minimax_cloud.paying(self.budget):
                        poster = (long_movie.make if many else generate)(req, tmp, self._check, self.stage.emit,
                                                                         lambda path: self.draft.emit(QImage(path)))
                else:
                    self.stage.emit("準備", "元絵と指示を確認しています。")
                    result = make_animation(req.prompt, tmp, source_path=req.source,
                                            seconds=req.seconds, fps=req.fps,
                                            width=req.size[0], height=req.size[1], on_stage=self._stage,
                                            procedural_motion=True, crf=req.crf,
                                            preserve_source_size=True)
                    poster = result.thumbnail
                self._check()
                self.stage.emit("確認", "書き出した動画をデコードしています。")
                require_decodable_video(tmp)
                frames.append(poster)
            if req.plan is not None:
                saved = (replace(req.plan,seed=req.seed) if is_dataclass(req.plan) else req.plan).render(req.reference,req.destination,self._check,
                                        lambda msg:self.stage.emit("待機",msg),publish=self._commit)
            else:
                saved = save_video(req.destination, build, publish=self._commit)
        except Stopped:
            self.outcome.emit("", "", True)
        except Exception as exc:
            self.outcome.emit("", str(exc) or type(exc).__name__, False)
        else:
            long_movie.forget(req)
            self.moved = moved_note(req.destination, saved)
            if self.moved:
                self.request = req = replace(req, destination=str(saved))
            if frames:
                poster = frames[0]
                image = QImage(bytes(poster.data), poster.width, poster.height,
                               poster.width * 3, QImage.Format.Format_RGB888).copy()
                self.poster.emit(image)
            elif req.plan is not None:
                # 待機は途中の絵を持たないので、できた動画から取る。取らないと、前に作った動画の絵が残る。
                self.poster.emit(first_picture(req.destination))
            self.stage.emit("書き出し", Path(req.destination).name)
            self.outcome.emit(req.destination, "", False)


class Instructions(QWidget):
    idle_requested = Signal(str,str)
    requested = Signal(object)
    stop_requested = Signal()
    save_error = Signal(str)

    def __init__(self, output_suggestion=None):
        super().__init__()
        self.output_suggestion = output_suggestion or (lambda: "MovieMaker.mp4")
        self.reference = None
        self._opened = None  # 開いたプロジェクトから戻す前と後の、欄の中身
        self._subject_index = None  # 元絵がある間だけ、選んでいた題材の位置を覚える
        self._paired = None  # 短い欄を 2 つずつ横に並べているか（_arrange が決める）
        self._notes = {}  # 欄の下の文。部品ごとに（広いパネルの文, 細いパネルの短い文）を持つ
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self._scroll = scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        contents = QWidget()
        body = QVBoxLayout(contents)
        body.setContentsMargins(8, 9, 8, 6)
        body.setSpacing(7)
        title = QLabel("動画の指示", objectName="heading")
        body.addWidget(title)
        self.engine = Choice()
        self.engine.setToolTip("簡易アニメ、AI 作画、動画専用モデルのいずれかを選びます。")
        self.engine.setAccessibleName("動画の生成方式")
        self.engine.addItem("簡易アニメ・元絵", "simple")
        self.engine.addItem("AI 作画  /  1 枚の絵を動かす", "turbo")
        self.engine.addItem("AI 動画  /  Wan 2.1", "wan")
        self.engine.addItem("AI 動画  /  Wan 2.2 A14B", "wan14")
        self.engine.addItem("AI 動画  /  MiniMax H3", "h3")
        self._hide_retired()
        self.engine.currentIndexChanged.connect(self._hide_retired)
        body.addWidget(self.engine)
        self.samples = Choice()
        self.samples.setAccessibleName("指示の見本")
        self.samples.addItems(["見本から始める…", "夕焼けの空で赤いボールが右へ進む",
                               "夜の星空で黄色のボールが右から左へ進む",
                               "雪の上を青い四角が左から右へ進む", "海辺で緑のボールが跳ねる"])
        self.samples.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.samples.setMinimumContentsLength(8)
        self.samples.activated.connect(self._sample)
        self.prompt = QPlainTextEdit(objectName="instruction")
        self.prompt.setPlaceholderText("例：夕焼けの空で赤いボールが右へ進む")
        self.prompt.setAccessibleName("動画の指示")
        self.prompt.setMinimumHeight(70)
        self.prompt.setMaximumHeight(92)
        # Tab は次の欄への移動に使う（文字として受けると、キーボードだけでは入力欄から出られない）。
        self.prompt.setTabChangesFocus(True)
        body.addWidget(self.prompt)
        self.explanation = QLabel("色や動きなどを簡易な図形で表現します。動画AI生成ではありません。", objectName="muted")
        self.explanation.setWordWrap(True)
        self.pick_reference = QPushButton("元絵を選ぶ…")
        self.pick_reference.clicked.connect(self.choose_source)
        self.clear_reference = QPushButton("外す")
        self.clear_reference.setEnabled(False)
        self.clear_reference.clicked.connect(self.drop_source)
        ref_layout = QHBoxLayout()
        ref_layout.addWidget(self.pick_reference, 1)
        ref_layout.addWidget(self.clear_reference)
        body.addLayout(ref_layout)
        self.source_name = QLabel(objectName="muted")
        self.source_name.setTextFormat(Qt.TextFormat.PlainText)
        self.source_name.setWordWrap(True)
        self.source_name.setMinimumWidth(0)
        self.source_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.source_name.hide()
        body.addWidget(self.source_name)
        body.addWidget(self.explanation)
        body.addWidget(self.samples)
        self._grid = timing = QGridLayout()
        self.seconds = Whole()
        self.seconds.setAccessibleName("動画の長さ")
        self.seconds.setRange(1, long_movie.LONGEST)
        self.seconds.setValue(3)
        self.seconds.setSuffix(" 秒")
        self.fps = Whole()
        self.fps.setAccessibleName("動画のフレームレート")
        self.fps.setRange(8, 30)
        self.fps.setValue(24)
        self.fps.setSuffix(" fps")
        self.canvas = Choice()
        for title, size in (("横  1280 × 720", (1280, 720)), ("縦  720 × 1280", (720, 1280)),
                            ("正方形  1080 × 1080", (1080, 1080)), ("横  1920 × 1080", (1920, 1080)),
                            ("横  640 × 360", (640, 360)), ("縦  360 × 640", (360, 640)),
                            ("横  832 × 480", (832, 480)), ("縦  480 × 832", (480, 832)),
                            ("横  320 × 180", (320, 180)), ("縦  180 × 320", (180, 320)),
                            ("正方形  320 × 320", (320, 320))):
            self.canvas.addItem(title, size)
        self.quality = Choice()
        for title, preset in (("標準", "standard"), ("容量優先", "fast"), ("高画質", "high")):
            self.quality.addItem(title, resolve_preset(preset)["crf"])
        for title, box in (("画面", self.canvas), ("画質", self.quality)):
            box.setAccessibleName(title)
        self.subject = Choice()
        self.subject.setAccessibleName("題材")
        self.subject.setToolTip(subject_tooltip())
        self.subject.addItem("指定なし", None)
        for name in subject_profile_names():
            self.subject.addItem(SUBJECT_LABELS.get(name, name), name)
        self.subject_label = QLabel("題材")
        self.seed = Whole()
        self.seed.setRange(0, 2147483647)
        self.seed.setValue(41)
        self.seed.setAccessibleName("生成シード")
        self.seed.setToolTip("作るたびに、新しい数字に替わります。自分で数字を入れると、次の 1 回はその数字で作ります（同じ数字と同じ指示なら、同じ動画になります）。")
        # 使い終えたシード。次の依頼では、新しい数字に替える。替えないと、どの依頼も同じノイズから始まり、指示を変えても似た構図の動画になる
        self._seed_spent = True
        self.seed.valueChanged.connect(self._seed_given)
        self.seed.lineEdit().textEdited.connect(self._seed_given)  # 同じ数字を打ち直したときも、その数字で作る
        self.motion = Choice()
        self.motion.setAccessibleName("カメラの動きの大きさ")
        self.motion.setToolTip("描いた 1 枚の絵の中を、カメラがどれだけ大きく動くかです。向きは、指示に「カメラが右に動く」のように書きます。")
        for label, amount in (("小さく", .25), ("標準", .55), ("大きく", 1.1)):
            self.motion.addItem(label, amount)
        self.motion.setCurrentIndex(1)
        self.seed_label = QLabel("シード")
        self.motion_label = QLabel("動き")
        self.density = Choice()
        self.density.setAccessibleName("絵を描くモデル")
        self.density.addItem(fine_choice.NAME, fine_choice.FINE)
        self._density_picked = False  # 「作画」を、利用者が自分で選んだか
        self.density.activated.connect(self._pick_density)
        self.density_label = QLabel("作画")
        # 「画面」の表示は選んだままなので、題材で変わったあとの大きさを、題材の行の下に出す。
        self.output_size = QLabel(objectName="muted")
        self.output_size.setWordWrap(True)
        self.estimate = QLabel(objectName="muted")
        self.estimate.setWordWrap(True)
        # 欄を、上から並ぶ順に持つ。置き場所は _arrange が決める。
        self._fields = ((QLabel("長さ"), self.seconds), (QLabel("fps"), self.fps),
                        (QLabel("画面"), self.canvas), (QLabel("画質"), self.quality),
                        (self.subject_label, self.subject), (self.seed_label, self.seed),
                        (self.motion_label, self.motion), (self.density_label, self.density))
        self.density.currentIndexChanged.connect(self._estimate)
        self.density.currentIndexChanged.connect(lambda _: self.explain_engine())
        self.seconds.valueChanged.connect(self._tell_split)
        self.seconds.valueChanged.connect(self._estimate)
        self.fps.valueChanged.connect(self._estimate)
        self.canvas.currentIndexChanged.connect(self._estimate)
        self.canvas.currentIndexChanged.connect(self._show_output_size)
        self.subject.currentIndexChanged.connect(self._show_output_size)
        self.default_samples = [self.samples.itemText(i) for i in range(self.samples.count())]
        self.engine.currentIndexChanged.connect(self._engine_changed)
        # 表示を切り替える前に、欄を画面に入れる。親の無い部品を表示にすると、単独の窓として出る。
        body.addLayout(timing)
        self._arrange(True)
        self._prefer_ai_when_ready()
        self._engine_changed()
        body.addStretch()
        scroll.setWidget(contents)
        outer.addWidget(scroll, 1)
        footer = QHBoxLayout()
        footer.setContentsMargins(8, 8, 8, 8)
        footer.setSpacing(8)
        self.run_button = QPushButton("動画を作成…", objectName="export")
        self.run_button.clicked.connect(self.choose_output)
        self.run_button.setEnabled(False)
        self.stop_button = QPushButton("停止")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_requested.emit)
        self.prompt.textChanged.connect(self.update_ready)
        self.prompt.textChanged.connect(self._estimate)  # 場面の数と時間の目安は、文で変わる
        self.seconds.valueChanged.connect(self.update_ready)
        self.engine.currentIndexChanged.connect(self.update_ready)
        self.running = False
        footer.addWidget(self.run_button, 1)
        footer.addWidget(self.stop_button)
        outer.addLayout(footer)

    def _hide_retired(self, _index=0):
        """もう使わない Wan 2.1 を、一覧から外す。前の版の指示を読むために、項目は残す。"""
        from .getting_started import offered
        at = self.engine.findData("wan")
        hide_choice(self.engine, at, not offered("wan"))

    def _movie(self):
        """選んである動画モデルの、画面での名前。動画モデルでなければ空。"""
        from .getting_started import MOVIE_NAMES
        name = MOVIE_NAMES.get(self.engine.currentData())
        return f"AI 動画  /  {name}" if name else ""

    def _tell_split(self, *_):
        self.seconds.setToolTip(f"{WAN_SECONDS} 秒より長い動画は、場面に分けて作り、1 本につなぎます。" if self.engine.currentData() != "simple" else "")

    def _estimate(self):
        engine = self.engine.currentData()
        if engine != "simple":
            parts = long_movie.split(self.prompt.toPlainText(), self.seconds.value(), engine)
            count = sum(frame_count(engine, seconds) for _, seconds in parts)
            total = self.seconds.value() * self.fps.value()
            timing = SimpleNamespace(engine=engine, seconds=self.seconds.value(), fps=self.fps.value())
            # 補間の分だけ時間がかかるので、足りないコマを補間で作るときは、行に書いて先に伝える。
            steps = ["カメラの動き"] if engine == "turbo" else ["補間"] if needs_interpolation(timing, count, None) else []
            middle = f"{steps[0]}  →  " if steps else ""
            text = short = (f"{len(parts)} 場面  →  " if len(parts) > 1 else "") + f"AI 生成 {count} 枚  →  {middle}出力 {total} フレーム"
            if engine == "turbo":
                size = self.canvas.currentData() or (1280, 720)
                fine = self.density.currentData() == fine_choice.FINE
                drawing = fine_choice.size_text(size) if fine else "手持ちのモデルに合う寸法で描きます。"
                text += "\n" + drawing + (f"\n絵を描く時間の目安は{fine_choice.minutes(long_movie.pictures(parts))}です。" if fine else "")
                steps += [change for change in ("拡大", "縮小") if drawing.endswith(change)]
            if steps:
                # 細いパネルの文は、作る枚数と出力の間に入る処理の名前だけを 1 行に並べる。大きさは、ツールチップで読める。
                short = (f"{len(parts)} 場面 → " if len(parts) > 1 else "") + f"{count} 枚 → {'・'.join(steps)} → {total} フレーム"
            if engine == "turbo" and self.density.currentData() == fine_choice.FINE:
                short += f"\n絵に{fine_choice.minutes(long_movie.pictures(parts))}"
        if engine != "simple":
            self._notes[self.estimate] = (text, short)
            self._show_notes()
            self.estimate.setToolTip(text if short != text else "")
        self.estimate.setVisible(engine != "simple")

    def _arrange(self, paired):
        """欄を置く。paired のときは、短い欄を 2 つずつ横に並べる（そうでなければ、1 行に 1 つ）。"""
        if paired == self._paired:
            return
        self._paired = paired
        # 題材（簡易アニメ）とシード（AI）は同時に出ないので、横に並べるときは「画質」の右の同じ場所に置く。
        places = ((0, 0), (0, 2), (1, 0), (2, 0), (2, 2), (2, 2), (3, 0), (3, 2)) if paired else (
            tuple((row, 0) for row in range(len(self._fields))))
        columns = 4 if paired else 2
        for (label, field), (row, column) in zip(self._fields, places):
            # 選択肢の文が長い「画面」の欄は、横に並べるときも 1 行を使う。
            for widget, at, span in ((label, column, 1), (field, column + 1, columns - 1 if field is self.canvas else 1)):
                self._grid.removeWidget(widget)
                self._grid.addWidget(widget, row, at, 1, span)
        for row, note in enumerate((self.output_size, self.estimate), places[-1][0] + 1):
            self._grid.removeWidget(note)
            self._grid.addWidget(note, row, 0, 1, columns)
        for column in (1, 3):
            # 横に並べるときは、余った幅を左右の欄に分ける。
            self._grid.setColumnStretch(column, 1 if paired else 0)

    def _fit_rows(self):
        """既定の窓の高さに全部の行が入るように、短い欄を 2 つずつ横に並べる。

        並べるのは、欄の中身が切れない幅があるときだけにする。パネルを細くしたときは 1 行に 1 つに戻し、
        中身が右にはみ出さないようにする。幅は、縦のスクロールバーが出たときの分を、いつも引いて比べる
        （バーの出入りで並びが行き来しないようにする）。
        """
        self._arrange(True)
        margins = self._grid.parentWidget().layout().contentsMargins()
        room = (self._scroll.width() - self._scroll.verticalScrollBar().sizeHint().width()
                - margins.left() - margins.right())
        if self._grid.minimumSize().width() > room:
            self._arrange(False)
        self._show_notes()

    def _show_notes(self):
        """欄の下の文を、今の並びに合う長さで出す。

        欄が 1 行に 1 つになる細いパネルでは、長い文が折り返して行が増えるので、短い文にする。
        """
        for label, (full, short) in self._notes.items():
            label.setText(full if self._paired else short)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_rows()

    def _active_subject(self):
        """作成に効く題材。AI の作り方と、元絵があるときは、題材を使わない。"""
        if self.engine.currentData() != "simple" or self.reference:
            return None
        return self.subject.currentData()

    def _output_size(self):
        """作成する動画の大きさ。画面に出す文と、作成の依頼が、同じ値を使う。"""
        size = self.canvas.currentData() or (1280, 720)
        subject = self._active_subject()
        return size_for_subject(size, subject) if subject else size

    def _show_output_size(self):
        subject = self._active_subject()
        if subject:
            width, height = self._output_size()
            short = f"作成する大きさ: {width} × {height}"
            self._notes[self.output_size] = (f"{short}（題材: {SUBJECT_LABELS.get(subject, subject)}）", short)
            self._show_notes()
            # 短い文には理由が出ないので、大きさが変わる理由を、行のツールチップでも読めるようにする。
            self.output_size.setToolTip(subject_tooltip(subject))
        self.output_size.setVisible(bool(subject))

    def restore_ai(self, entry):
        """AI の指示を欄に戻す。記録のとおりに戻せなかった値があれば、それを伝える文を返す。"""
        if self.engine.findData(entry.get("engine")) >= 1:
            return self._restore(entry)
        return ""

    def restore_simple(self, prompt):
        """簡易アニメの指示を戻す。長さと大きさは記録に無いので、欄の値のまま。元絵は、その動画の物ではないので外し、外した絵の場所を返す。"""
        dropped = self.reference
        if dropped:
            self.drop_source()
        self._restore({"engine": "simple", "prompt": prompt})
        return dropped

    def restore_request(self, request):
        """開いたプロジェクトの指示を欄に戻す。戻さないと、チャットの「再生成」が、欄と違う題材と大きさで作る。

        この画面で作れない依頼と、元絵のファイルが無い依頼では、欄を変えない（違う動画を作る組み合わせになるため）。
        書きかけの文を置き換えたら True を返す。記録のとおりに戻せなかった値は、beyond に文で残す。"""
        self.beyond = ""
        if self.engine.findData(request.engine) < 0 or (request.source and not os.path.isfile(request.source)):
            return False
        entry = asdict(request)
        before = self._state()
        if self.reference:
            self.drop_source()
        self.subject.setCurrentIndex(max(0, self.subject.findData(request.subject)))
        subject = self.subject.currentData()  # ファイルにある知らない題材は「指定なし」になる
        if subject:
            # 記録にあるのは題材で変わったあとの大きさなので、その大きさになる「画面」を探す
            entry["size"] = next((size for size in map(self.canvas.itemData, range(self.canvas.count()))
                                  if size_for_subject(size, subject) == request.size), request.size)
        self.beyond = self._restore(entry)
        if request.source:
            self._use_source(request.source)
        self._opened = before, self._state()
        return bool(before["prompt"].strip()) and before["prompt"] != request.prompt

    def _state(self):
        """欄の中身。元絵がある間は、使えない「画面」と「題材」の代わりに、元絵を外したときに戻る値を読む。"""
        hidden = not self.canvas.isEnabled()
        return {"engine": self.engine.currentIndex(), "reference": self.reference, "prompt": self.prompt.toPlainText(),
                "subject": self.subject.currentIndex() if self._subject_index is None else self._subject_index,
                "canvas": getattr(self, "_size_index", 0) if hidden else self.canvas.currentIndex(),
                "seed": self.seed.value(), "seconds": self.seconds.value(), "fps": self.fps.value(),
                "motion": self.motion.currentIndex(), "density": self.density.currentIndex(),
                "quality": self.quality.currentIndex()}

    def release_request(self):
        """別のプロジェクトに替わるとき、前のプロジェクトから戻した欄を、開く前の中身に返す。

        残すと、新しい作品を、前の作品の指示と元絵で作ってしまう。利用者が書き換えた欄だけは、書きかけなので残す。"""
        (before, after), self._opened = self._opened or (None, None), None
        if before is None:
            return
        now = self._state()
        want = {name: before[name] if now[name] == after[name] else now[name] for name in now}
        want["reference"] = now["reference"] or before["reference"]  # 外しただけなら、書きかけの元絵に戻す
        if now["reference"] == after["reference"]:
            want["reference"] = before["reference"]
        if want == now:
            return
        if self.reference:
            self.drop_source()
        self.engine.setCurrentIndex(want["engine"])
        if want["prompt"] != now["prompt"]:
            self.prompt.selectAll()
            self.prompt.insertPlainText(want["prompt"])
        for name in ("seed", "seconds", "fps"):
            getattr(self, name).setValue(want[name])
        # before へ戻すときは、開く前の数字に戻るだけ。自分で入れた数字の扱いにすると、次の依頼が、使い終えた数字で始まる
        self._seed_spent = True
        self._tell_split()
        for name in ("subject", "canvas", "motion", "density", "quality"):
            getattr(self, name).setCurrentIndex(want[name])
        if want["reference"]:
            self._use_source(want["reference"])

    def _seed_given(self, *_):
        self._seed_spent = False

    def give_seed(self, value):
        """戻した指示のシード value を、次の 1 回に使う。欄と同じ数字でも、使い終えた扱いにしない。

        欄の範囲の外の数字は入れず、そのことを伝える文を返す。近い数字にしても、似た動画にはならないため。"""
        if type(value) is not int:
            return ""
        if not self.seed.minimum() <= value <= self.seed.maximum():
            return f"シード {value} は、欄の範囲の外なので戻していません。"
        self.seed.setValue(value)
        self._seed_spent = False
        return ""

    def take_seed(self):
        """新しい依頼に使うシード。前の依頼で使った数字のままなら、新しい数字に替えてから返す。"""
        if self._seed_spent:
            import secrets
            self.seed.setValue(secrets.randbelow(2147483647) + 1)
        self._seed_spent = True
        return self.seed.value()

    def _restore(self, entry):
        from .getting_started import first_engine, offered, replaced
        told = ""
        if not offered(entry["engine"]):  # 前の版の、もう使わない動画モデルの指示
            first = first_engine()
            told = replaced(*(self.engine.itemText(self.engine.findData(engine)).split("  /  ")[-1] for engine in (entry["engine"], first)))
            entry = dict(entry, engine=first)
        self.engine.setCurrentIndex(self.engine.findData(entry["engine"]))
        self.prompt.selectAll()
        self.prompt.insertPlainText(entry["prompt"])
        # 記録の値は、欄の範囲の外のことがある（プロジェクトの fps は 120 まで読む）。長さと fps は近い値にし、黙って違う動画にならないよう、伝える。
        told += self.give_seed(entry.get("seed"))
        for widget, key, name, unit in ((self.seconds, "seconds", "長さ", "秒"), (self.fps, "fps", "フレームレート", "fps")):
            value = entry.get(key)
            if type(value) is int:
                near = max(widget.minimum(), min(value, widget.maximum()))
                widget.setValue(near)
                if near != value:
                    told += f"{name}は、{value} {unit}が欄の範囲の外なので、{near} {unit}にしました。"
        self._tell_split()
        for key, widget in (("size", self.canvas), ("motion", self.motion),
                            ("density", self.density), ("crf", self.quality)):
            value = entry.get(key)
            if key == "density":
                self._density_picked = True  # 戻した値を、初めの値で上書きしない
                if self.density.findData(value) < 0:
                    value = fine_choice.FINE  # 前の版の、小さいモデルの絵。手持ちのモデルを外したあとも
            for i in range(widget.count()):
                if widget.itemData(i) == (tuple(value) if isinstance(value, list) else value):
                    widget.setCurrentIndex(i)
                    break
        return told

    def select_canvas(self, size):
        """Select a canvas by (width, height); returns False if it is not offered."""
        for i in range(self.canvas.count()):
            if self.canvas.itemData(i) == tuple(size):
                self.canvas.setCurrentIndex(i)
                return True
        return False

    def _prefer_ai_when_ready(self):
        """作り方を選んでいない人の初めの作り方。何も取得せずに作れる物のうち、いちばん見栄えの良い物にする。

        動画モデルを選ぶ決まりは、チャットと同じ（first_engine）。"""
        try:
            from .first_setup import model_ready
            from .getting_started import can_draw, first_engine
            first = first_engine()
            engine = (first if first != "turbo" else "turbo" if can_draw() and model_ready("turbo") else "simple")
        except Exception:  # 準備の状態を読めなくても、画面は開けるようにする
            engine = "simple"
        self.default_engine = engine
        self.engine.setCurrentIndex(self.engine.findData(engine))

    def drop_default_wan(self):
        """GPU を使えないと、画面を出したあとに分かった。アプリが選んだ動画モデルのままで、まだ何も書いていなければ、選び直す。"""
        if self._movie() and self.default_engine == self.engine.currentData() and not self.prompt.toPlainText().strip():
            self._prefer_ai_when_ready()

    def _engine_changed(self):
        engine = self.engine.currentData()
        ai = engine != "simple"
        self._tell_split()
        self.pick_reference.setVisible(not ai)
        self.clear_reference.setVisible(not ai)
        self.source_name.setVisible(not ai and bool(self.reference))
        self.canvas.setEnabled(ai or not self.reference)
        if self.canvas.isEnabled() and self.canvas.currentIndex() < 0:
            self.canvas.setCurrentIndex(getattr(self, "_size_index", 0))
        if not self.canvas.isEnabled():
            self.canvas.setCurrentIndex(-1)
        for widget in (self.seed, self.seed_label):
            widget.setVisible(ai)
        for widget in (self.subject, self.subject_label):
            widget.setVisible(not ai)
        # 元絵があるときは題材が効かないので、欄も「指定なし」にする。選んでいた題材は、元絵を外したときに戻す。
        if self.reference and self._subject_index is None:
            self._subject_index = self.subject.currentIndex()
            self.subject.setCurrentIndex(self.subject.findData(None))
        elif not self.reference and self._subject_index is not None:
            self.subject.setCurrentIndex(self._subject_index)
            self._subject_index = None
        self.subject.setEnabled(not self.reference)
        self._show_output_size()
        self._estimate()
        for widget in (self.motion, self.motion_label, self.density, self.density_label):
            widget.setVisible(engine == "turbo")
        self._fit_rows()
        self.samples.clear()
        self.samples.addItems([self.default_samples[0], "夕暮れ、海岸の灯台に大きな波が打ち寄せる",
                               "星空の下、雪山の上に緑のオーロラが揺れる",
                               "A golden sunrise over misty pine forests, cinematic clouds"] if ai
                              else self.default_samples)
        self.samples.setVisible(ai or not self.reference)
        self.prompt.setPlaceholderText("例：雪山の上に緑のオーロラが揺れる" if ai else "例：夕焼けの空で赤いボールが右へ進む")
        self.explain_engine()

    def _pick_density(self, _index=0):
        self._density_picked = True

    def refresh_pictures(self, first=fine_choice.FINE, own=""):
        """「作画」に手持ちのモデルを足すか外す。first は、選んでいない人の初めの値。own は、手持ちのモデルの名前（無ければ空）。"""
        at = self.density.findData(own_picture.OWN)
        if own and at < 0:
            at = self.density.count()
            self.density.addItem("", own_picture.OWN)
        if own:
            self.density.setItemText(at, own)
        elif at >= 0:
            self.density.removeItem(at)
        if not self._density_picked:
            self.density.setCurrentIndex(max(0, self.density.findData(first)))
        self._estimate()

    def explain_engine(self):
        """選んである作り方の説明だけを書き直す。ほかの欄の値は変えない。"""
        engine = self.engine.currentData()
        if engine == "h3":
            from . import minimax_h3, minimax_h3_model_store
            from .video_model_store import format_size
            hint = (f"オンライン版（{minimax_cloud.quality()}）で作ります。GPU も、モデルの取得も要りません。作る前に、料金を見せて確かめます。"
                    if minimax_cloud.quality() else
                    "このアプリで使える中で、いちばん質の高い動画モデル。NVIDIA の GPU が必要です。VRAM は 8 GB 以上、メモリーは 32 GB 以上を勧めます。"
                    f"初回は約 {format_size(minimax_h3_model_store.TOTAL_BYTES).removeprefix('約 ')} を取得します。{minimax_h3.REGIONS}")
        elif self._movie():
            from . import wan21_model_store, wan_a14b_model_store
            from .video_model_store import format_size
            TOTAL_BYTES = (wan_a14b_model_store if engine == "wan14" else wan21_model_store).TOTAL_BYTES
            hint = f"動画専用モデル。BF16 対応の NVIDIA GPU が必要です。" + ("VRAM は 12 GB 以上を勧めます。" if engine == "wan14" else "") + f"初回は約 {format_size(TOTAL_BYTES)} を取得します。"
        elif engine == "turbo" and self.density.currentData() == own_picture.OWN:
            hint = "元絵不要。日本語を自動英訳し、手持ちのモデルで 1 枚の絵を描いて、その中をカメラが動く動画にします。人や物は動作をしません。モデルは「チャット」タブの「絵」で選び直せます。"
        elif engine == "turbo":
            hint = ("元絵不要。日本語の指示をそのまま読んで、質の高い絵を 1 枚描き、その中をカメラが動く動画にします。人や物は動作をしません。"
                    + (fine_choice.unusable() or ("" if fine_choice.ready() else f"初回は約 {fine_choice.fine_model_store.TOTAL_BYTES / 1e9:.1f} GB を取得します。")))
        elif self.reference:
            hint = "元絵にパン・ズームをかけます。指示は記録用です。"
        else:
            hint = ("下書き用です。色と動きを図形で確かめるだけで、絵としての仕上がりはありません。"
                    "本番の動画は「AI 作画」を選んでください。NVIDIA の GPU がある PC では「AI 動画  /  Wan 2.2 A14B」も使えます。")
        self.explanation.setText(hint)

    def _sample(self, index):
        if index:
            self.prompt.selectAll()
            self.prompt.insertPlainText(self.samples.itemText(index))
            self.prompt.setFocus()
            self.samples.setCurrentIndex(0)

    def set_busy(self, active):
        self.running = active
        self.stop_button.setEnabled(active)
        self.update_ready()

    def update_ready(self):
        self.run_button.setEnabled(bool(self.prompt.toPlainText().strip()) and not self.running
                                   )

    def choose_source(self):
        path, _ = QFileDialog.getOpenFileName(self, "カメラを動かす元絵", filter="PNG 画像 (*.png)")
        if path:
            self._use_source(path)

    def _use_source(self, path):
        self.reference = path
        self.samples.hide()
        if self.canvas.isEnabled():
            self._size_index = self.canvas.currentIndex()
        self.canvas.setEnabled(False)
        self.canvas.setCurrentIndex(-1)
        self.canvas.setPlaceholderText("元絵のサイズ")
        self.pick_reference.setText("元絵を変更…")
        self.source_name.setText(Path(path).name)
        self.source_name.setToolTip(path)
        self.source_name.show()
        self.pick_reference.setToolTip(path)
        self.clear_reference.setEnabled(True)
        self._engine_changed()

    def drop_source(self):
        self.reference = None
        self.pick_reference.setText("元絵を選ぶ…")
        self.canvas.setEnabled(True)
        self.samples.show()
        self.canvas.setCurrentIndex(getattr(self, "_size_index", 0))
        self.source_name.hide()
        self.pick_reference.setToolTip("")
        self.clear_reference.setEnabled(False)
        self._engine_changed()

    def choose_output(self):
        prompt = self.prompt.toPlainText().strip()
        if not prompt or self.running:
            return
        if "待機モーション" in prompt or "待機アニメ" in prompt:
            self.idle_requested.emit(prompt,self.reference if self.engine.currentData()=="simple" and self.reference else "")
            return
        path, _ = QFileDialog.getSaveFileName(self, "動画を保存", self.output_suggestion(), "MP4 (*.mp4)",
                                               options=QFileDialog.Option.DontConfirmOverwrite)
        if path:
            try:
                path = selected_mp4(path)
            except FileExistsError as exc:
                self.save_error.emit(str(exc))
                return
            engine = self.engine.currentData()
            size = self._output_size()
            subject = self._active_subject()
            self.requested.emit(Request(prompt, self.reference if engine == "simple" else None,
                                        self.seconds.value(), self.fps.value(), path,
                                        size, self.quality.currentData(),
                                        engine, self.seed.value(), self.motion.currentData(),
                                        self.density.currentData(), subject=subject))
