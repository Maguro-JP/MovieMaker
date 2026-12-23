"""初めて開いた人向けの「はじめに」画面。

AI 動画に要る準備（AI 用の環境、動画モデル、日本語の翻訳モデル）と基本の操作を、
1 つの画面に順番で並べる。各段のボタンから、その準備の画面を直接開く。
"""
import os
import re
import shutil
import sys
from pathlib import Path
from typing import NamedTuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

SETTING = "guide/shown"
RECOMMENDED_MODEL = "wan21-diffusers"

USAGE = (
    "1. 中央の「どんな動画を作りますか」に、「夕暮れの海岸に白い波が打ち寄せる 4秒」のように書き、「動画を作る」を押します。\n"
    "2. 作り方を変えるときは、「制作」欄の「チャット」タブの「生成モデル」で「文章から動画 / Wan 2.1」を選びます。\n"
    "   NVIDIA の GPU が無い PC では、「文章から動画 / AI 作画」を選ぶと、同じように文章だけで作れます。\n"
    "3. できた動画は、その場で再生されます。もう一度見るときは、作成履歴から再生できます。字幕や BGM は「動画編集」で足せます。\n"
    "モデルなしでも、「指示」タブの簡易アニメと、PNG・動画の編集と書き出しは使えます。"
)


def setup_script():
    """同梱の Setup-GPU.cmd の場所。配布版は展開先、開発時はリポジトリの直下。"""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return base / "Setup-GPU.cmd"


NOT_READY = "AI の準備がまだです。下のボタンで準備を始めてください。"
CPU_NOTE = "立ち絵の待機・AI 作画・相談が使えます。Wan や LTX などの動画モデルは、NVIDIA の GPU がある PC で使えます。"
CPU_MODEL_NOTE = ("この PC の AI 用の環境は CPU 用です。動画モデルは NVIDIA の GPU がある PC で使えます"
                  "（「AI 作画 / SD-Turbo」は、この PC でも使えます）。")
SETUP_LATER = ("AI の準備がまだのため、作成していません。"
               "ヘルプメニューの「はじめに・使い方…」から、いつでも準備を始められます。")
# ヘルプメニューの無い画面（短編、動画編集）で、SETUP_LATER の代わりに出す文
SETUP_AGAIN = "AI の準備がまだのため、作成していません。もう一度作成を始めると、準備を始められます。"
SETUP_UNFINISHED = ("AI の準備が終わらなかったため、作成していません。"
                    "もう一度作成すると、入れ終わった部品を使い回して準備の続きから始められます。")
# 作成の流れから開いた準備の画面で、成功の文の最後に足す 1 文（作成は、画面を閉じたあとに始まる）
CONTINUE_NOTE = "「閉じる」を押すと、続きから作成します。"


def torch_build(python):
    """その Python に入っている PyTorch の種類を、ファイルを読むだけで見る（Python は起動しない）。

    "cuda"（CUDA 版）・"cpu"（CPU 版）・""（PyTorch が無い、または種類が分からない）を返す。
    """
    python = Path(python)
    if python == Path(sys.executable):
        import importlib.util
        spec = importlib.util.find_spec("torch")
        folders = [Path(spec.origin).parent] if spec and spec.origin else []
    else:
        env = python.parent.parent  # Scripts/python.exe・bin/python の 2 つ上が環境のフォルダー
        # Windows に普通に入れた Python は、python.exe の隣に Lib がある
        sites = [env / "Lib" / "site-packages", *sorted(env.glob("lib/python3*/site-packages")),
                 python.parent / "Lib" / "site-packages"]
        folders = [site / "torch" for site in sites]
    for folder in folders:
        try:
            text = (folder / "version.py").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        found = re.search(r"^cuda\b[^=\n]*=\s*(\S+)", text, re.M)  # torch.version.cuda と同じ値
        if found:
            return "cpu" if found.group(1) == "None" else "cuda"
    return ""


def ai_state():
    """AI 用の環境で何が使えるかと、画面に出す説明の文。

    "gpu"（動画モデルまで使える）・"cpu"（CPU で動く機能だけ使える）・""（まだ使えない）を返す。
    """
    from . import ai_movie
    configured = os.environ.get("MOVIEMAKER_AI_PYTHON")
    if configured and not Path(configured).is_file():
        return "", ai_movie.missing_python_text(configured)
    if not configured:
        python, kind = ai_movie.managed_python()
        if python:
            return kind, "準備済みです（GPU 用）。" if kind == "gpu" else "準備済みです（CPU 用）。" + CPU_NOTE
    try:
        python = ai_movie.ai_python()
    except RuntimeError:
        return "", NOT_READY
    if not Path(python).is_file():
        return "", NOT_READY
    if Path(python) == Path(sys.executable):
        # 専用環境が無く、今の Python で動かす場合。PyTorch が入っていなければ準備は済んでいない。
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            return "", "PyTorch が入っていません。" + NOT_READY
    if torch_build(python) == "cpu":
        return "cpu", "準備済みです（CPU 版の PyTorch）。" + CPU_NOTE
    return "gpu", "準備済みです。"


def gpu_ready():
    """動画モデル（Wan・LTX）まで使える準備が済んでいるか。済んでいないときは、今の状態の文を返す。"""
    kind, detail = ai_state()
    return kind == "gpu", detail


def needs_setup():
    """AI 用の環境がまだ無く、アプリの中で準備を始めれば使えるようになる所か。"""
    from . import gpu_setup
    if os.environ.get("MOVIEMAKER_AI_PYTHON"):
        # 自分で指定した Python が先に使われる。準備で作る環境は使われないので、準備を勧めても直らない
        return False
    return not ai_state()[0] and gpu_setup.available()


# NVIDIA の GPU が無いと動かない生成モデル（短編の「VACE CPU 試作」は CPU で動くので入れない）
GPU_ENGINES = ("wan", "wan22", "vace", "ltx")


def video_model_blocked():
    """動画モデルがこの PC で動かないと分かっているときの理由の文。動くか、分からないときは空。

    準備やモデルの取得（数 GB）を終えてから「使えない」と伝えないように、それらを始める前に見る。
    """
    if ai_state()[0] == "cpu":
        return ("この PC の AI 用の環境は CPU 用のため、選んだ動画モデルは使えません（NVIDIA の GPU が要ります）。"
                "NVIDIA の GPU がある PC なら、「はじめに・使い方…」から「AI の準備」をやり直してください。")
    if needs_setup():
        from . import video_preflight
        if video_preflight.nvidia_absent():
            return "この PC には NVIDIA の GPU が見つからないため、選んだ動画モデルは使えません。"
    return ""


class WanDownload(NamedTuple):
    needed: int       # これから取得する大きさ
    free: int | None  # 保存先の空き。読めないときは None
    folder: Path


def wan_download():
    """取得済みの保存先を使わずに Wan 2.1 を作成すると、これから取得する量。取得済みなら None。

    作成のプロセスは、共有の保存先（決まっていなければ Hugging Face の標準の場所）へ取得する。
    """
    from . import wan21_model_store as wan
    from .model_paths import shared_hub_dir
    if os.environ.get("MOVIEMAKER_WAN"):
        return None
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    folder = Path(shared_hub_dir() or os.environ.get("HF_HUB_CACHE") or Path(home) / "hub")
    root = folder / ("models--" + wan.REPOSITORY.replace("/", "--")) / "snapshots" / wan.REVISION

    def missing(item):
        try:
            return (root / item.path).stat().st_size != item.size
        except OSError:
            return True
    # 重みだけを数える。設定の小さなファイルは、作成に使わない物が取得されず、残り続けることがある
    needed = sum(item.size for item in wan._FILES if item.path.endswith(".safetensors") and missing(item))
    if not needed:
        return None
    free = None
    try:
        anchor = folder.absolute()
        while not anchor.exists() and anchor != anchor.parent:
            anchor = anchor.parent
        free = shutil.disk_usage(anchor).free
    except OSError:
        pass
    return WanDownload(needed, free, folder)


def offer_wan_download(parent, download, proceed, declined):
    """Wan 2.1 の取得の量と空き容量を伝え、取得して作成するかを聞く。空きが足りなければ、聞かずに断る。"""
    from .video_model_store import format_size
    size = f"約 {format_size(download.needed)}"
    if download.free is not None and download.free < download.needed:
        declined(f"Wan 2.1 のモデルの取得に{size} が要りますが、保存先の空きは約 {format_size(download.free)} のため、"
                 f"作成していません（保存先: {download.folder}）。空きを作ってから、もう一度作成してください。")
        return None
    free = f"保存先の空きは約 {format_size(download.free)} です。" if download.free is not None else ""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("モデルの取得  |  MovieMaker")
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(f"Wan 2.1 のモデルがまだありません。{size} を取得してから作成しますか?")
    box.setInformativeText(f"{free}取得は初回だけで、回線によっては長くかかります。\n保存先: {wrappable(str(download.folder))}")
    start = box.addButton("取得して作成する", QMessageBox.ButtonRole.AcceptRole)
    box.setEscapeButton(box.addButton("やめる", QMessageBox.ButtonRole.RejectRole))
    box.setDefaultButton(start)
    box.finished.connect(lambda _code: proceed() if box.clickedButton() is start
                         else declined("Wan 2.1 のモデルを取得しなかったため、作成していません。"))
    box.open()
    return box


def offer_setup(parent, proceed, declined, *, work="作成", gpu=False):
    """AI 用の環境が無いまま AI の処理を頼まれたときに、準備を今から始めるかを聞く。

    work は、準備のあとに続ける事の名前（文に出す）。gpu は、続ける事に NVIDIA の GPU が要るか。

    準備が成功で終わり、準備の画面が閉じたら proceed() を呼ぶ。断ったとき・準備が終わらなかったときは、
    理由の文を付けて declined(文) を呼ぶ。聞く窓も準備の画面も処理を止めない（open で出す）。
    """
    from . import gpu_setup
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("AI の準備  |  MovieMaker")
    box.setText("AI の準備がまだです。今から準備を始めますか?")
    box.setInformativeText("この機能は、AI を動かす部品が要ります。準備は初回だけで、回線によって 10〜30 分かかります。"
                           "NVIDIA の GPU が無い PC でも準備できます。"
                           f"準備が終わったあと、準備の画面を閉じると、続きから{work}します。")
    start = box.addButton("準備を始める", QMessageBox.ButtonRole.AcceptRole)
    box.addButton("あとで", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(start)

    def answered(_code):
        if box.clickedButton() is not start:
            declined(SETUP_LATER.replace("作成", work))
            return
        note = CONTINUE_NOTE.replace("作成", work)
        # GPU の要る作成は、準備が CPU 用で終わると続けられない。続くと約束しない
        dialog = gpu_setup.GpuSetupDialog(
            parent, done_note=(lambda mode: note if mode == "gpu" else "") if gpu else note)
        box.setup_dialog = dialog  # 準備の画面を、閉じるまで手放さない

        def finished(_result):
            if dialog.result == "ok" and ai_state()[0]:
                proceed()
            else:
                declined(SETUP_UNFINISHED.replace("作成", work))
        dialog.finished.connect(finished)
        dialog.open()
    box.finished.connect(answered)
    box.open()
    return box


# 「はじめに」の 2 段目で取得済みかを見る、チャットで使える動画モデル（表示名, モジュール名）
VIDEO_MODELS = (
    ("Wan 2.1 T2V 1.3B", "wan21_model_store"),
    ("Wan 2.2 TI2V 5B", "wan22_model_store"),
    ("Wan VACE 1.3B", "vace_model_store"),
    ("LTX-Video 0.9.5", "ltx_model_store"),
)


def _present(module, cache):
    """モデルのファイルがそろっているか。ファイルの有無と容量だけで決める（中身は読まない）。"""
    from . import video_model_store as store
    try:
        root = module.snapshot_root(cache)
    except store.ModelStoreError:
        return False
    return store.files_present(root, module._FILES)


def video_model_status(cache=None):
    """2 段目に出す文。cache を省くと共有の保存先を見る。"""
    import importlib
    from .model_paths import shared_hub_dir
    cache = cache if cache is not None else shared_hub_dir()
    if not cache:
        return "未取得: モデルの保存先が決まっていません。下のボタンから取得すると保存先も確かめられます。"
    have = [name for name, module in VIDEO_MODELS
            if _present(importlib.import_module(f"{__package__}.{module}"), cache)]
    if have:
        return "取得済み: " + "、".join(have)
    return "未取得: 動画モデルはまだありません。下のボタンから取得してください。"


def translator_status(cache=None):
    """3 段目に出す文。cache を省くと共有の保存先を見る。"""
    from . import translator_model_store
    from .model_paths import shared_hub_dir
    cache = cache if cache is not None else shared_hub_dir()
    if cache and _present(translator_model_store, cache):
        return "取得済み: 日本語の指示をそのまま使えます。"
    return "未取得: 日本語で指示を書くなら、下のボタンから取得してください。"


def should_show(settings):
    return not settings.value(SETTING, False, type=bool)


# タイトルバーと枠の高さの見込み。窓の中身の高さを決めるときに、画面の使える高さから引く
FRAME_HEIGHT = 40

# 空白も日本語の字（かな・漢字・全角の記号）も挟まない字の並び（場所の名前など）。ラベルは語の切れ目でしか
# 折り返さないので、窓の幅より長い語が 1 つあると、中身の全体が窓より広くなり、ほかの文とボタンまで右へはみ出す
_LONG_WORD = re.compile(r"[^\s\u3000-\u9fff\uff00-\uffef]{25,}")
_BREAK = "\u200b"  # 幅の無い、折り返してよい位置の印


def wrappable(text):
    """長い語の中に、折り返してよい位置の印を入れた文を返す（見える字は変えない）。

    場所の名前は、区切り（\\ と /）の後ろで折り返せるようにする。区切りの間がまだ長い名前は、どの字の間でも
    折り返せるようにする。短い語（環境変数の名前など）は、割らない。
    """
    def mark(found):
        parts = re.split(r"(?<=[\\/])", found.group())
        return _BREAK.join(_BREAK.join(part) if len(part) >= 25 else part for part in parts if part)
    return _LONG_WORD.sub(mark, text)


class _StatusLabel(QLabel):
    """状態の文。PC ごとに変わる長い語が入っても、窓の幅で折り返す。text() は、印を入れる前の文を返す。"""

    def __init__(self, text):
        super().__init__(objectName="muted")
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setText(text)

    def setText(self, text):
        self._plain = text
        super().setText(wrappable(text))

    def text(self):
        return self._plain


class _Page(QWidget):
    """スクロールする中身。いまの幅で文が全部入る高さを、下限にする。

    スクロールの欄に任せると、スクロールバーで幅が狭まった分の行が、高さに入らないことがある（文の最後の行が切れる）。"""

    def fit(self):
        self.setMinimumHeight(self.layout().totalHeightForWidth(self.width()))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


def available_area(widget):
    """その窓が出る画面の、使える範囲（タスクバーなどを除く）。出る前は、親の窓がある画面で見る。"""
    shown = widget if widget.isVisible() or not widget.parentWidget() else widget.parentWidget()
    return shown.screen().availableGeometry()


class GettingStarted(QDialog):
    def __init__(self, parent=None, *, open_models=None, open_translator=None, cache=None):
        super().__init__(parent)
        self._cache = cache
        self.setWindowTitle("はじめに  |  MovieMaker")
        self.resize(640, 680)
        self._open_models = open_models
        self._open_translator = open_translator
        outer = QVBoxLayout(self)
        outer.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)
        # 「閉じる」より上は、スクロールできる入れ物に入れる。状態の文が長いときや、画面の低い PC で、
        # 窓に入り切らない文が切れたままにならないようにする（入り切るときは、スクロールバーは出ない）。
        # 入れ物を先に窓へ入れてから中身を作る（中身の大きさを、初めからアプリのスタイルで測らせるため）
        scroll = self._scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        # 開いたときのフォーカスを、今までどおり最初のボタンに置く（キーボードでは PageUp・PageDown でスクロールできる）
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        outer.addWidget(scroll, 1)
        steps = _Page()
        scroll.setWidget(steps)
        root = self._steps = QVBoxLayout(steps)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(QLabel("AI で動画を作るまでの準備", objectName="heading"))
        lead = QLabel("上から順に進めてください。どの段も、あとからヘルプメニューの「はじめに・使い方…」で開き直せます。")
        lead.setWordWrap(True)
        root.addWidget(lead)

        self.gpu_status = self._step(root, "1. AI の準備",
                                     "AI の機能を動かす部品を入れます（インターネット接続が要ります）。"
                                     "NVIDIA の GPU（BF16 対応）がある PC では動画モデルまで、"
                                     "無い PC では立ち絵の待機・AI 作画・相談が使えます。"
                                     "Python を先に入れる必要はありません（無ければ準備の中で入れます）。"
                                     "準備は 1 回だけで、数 GB のライブラリーを入れます。",
                                     ai_state()[1])
        self.gpu_button = QPushButton("AI の準備を始める")
        self.gpu_button.clicked.connect(self.run_setup)
        from .gpu_setup import available
        self.gpu_button.setEnabled(available())
        if os.name != "nt":
            self.gpu_button.setToolTip("Windows 版だけで使えます。")
        self._buttons(root, self.gpu_button)

        self.model_status = self._step(root, "2. 動画モデルを取得",
                   "おすすめは「Wan 2.1 T2V 1.3B」です。文章だけで動画を作れ、資料絵は要りません。"
                   "取得は同意してからだけ始まり、途中で止めても確認済みのファイルは残ります。",
                   self._video_status())
        self.model_button = QPushButton("動画モデルを選んで取得…", objectName="export")
        self.model_button.clicked.connect(self.open_models)
        self._buttons(root, self.model_button)

        self.translator_status = self._step(root, "3. 日本語の翻訳モデルを取得",
                   "日本語で書いた指示を動画モデルに渡すために使います。英語で書くなら要りません。",
                   translator_status(cache))
        self.translator_button = QPushButton("翻訳モデルを取得…")
        self.translator_button.clicked.connect(self.open_translator)
        self._buttons(root, self.translator_button)

        self._step(root, "4. 使い方", USAGE)
        root.addStretch(1)
        close = QPushButton("閉じる")
        close.clicked.connect(self.accept)
        self._close_row = self._buttons(outer, close)
        self._fit_height()

    def _step(self, root, title, body, status=None):
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        root.addWidget(line)
        root.addWidget(QLabel(title, objectName="heading"))
        text = QLabel(body)
        text.setWordWrap(True)
        text.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(text)
        if status is None:
            return None
        label = _StatusLabel(status)
        root.addWidget(label)
        return label

    def _video_status(self):
        """2 段目の文。CPU 用の環境では、動画モデルを取得しても使えないことを先に知らせる。"""
        text = video_model_status(self._cache)
        return text + "\n" + CPU_MODEL_NOTE if ai_state()[0] == "cpu" else text

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_bar()

    def _fit_bar(self):
        """スクロールバーを出すかを、バーが無いときの幅で決める。

        Qt に任せると、バーで幅が狭まって文の行が増えるので、一度出たバーが、窓を広げても文が短くなっても残る。"""
        self.layout().activate()
        fits = self._steps.totalHeightForWidth(self._scroll.width()) <= self._scroll.height()
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff if fits
                                                else Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self._scroll.widget().fit()

    def _fit_height(self):
        """文が全部入る高さまで、窓を広げる。画面の使える高さを超える分は、スクロールして読む。"""
        self.ensurePolished()  # アプリのスタイル（文字の大きさ、ボタンの余白）を当ててから測る
        outer = self.layout()
        margins = outer.contentsMargins()
        width = self.width() - margins.left() - margins.right()
        needed = (margins.top() + self._steps.totalHeightForWidth(width) + outer.spacing()
                  + self._close_row.sizeHint().height() + margins.bottom())
        self._fit_bar()  # 状態の文が変わると、同じ幅でも要る高さが変わる
        area = available_area(self)
        limit = area.height() - FRAME_HEIGHT
        if not self.isVisible():
            self.resize(self.width(), min(max(self.height(), needed), limit))
        elif min(needed, limit) > self.height():  # 出たあとは、広げるだけにする（人が決めた大きさを縮めない）
            self.resize(self.width(), min(needed, limit))
            overflow = self.frameGeometry().bottom() - area.bottom()
            if overflow > 0:  # 下に伸びた分が画面の外に出るときは、その分だけ上へ寄せる
                self.move(self.x(), max(area.top(), self.y() - overflow))

    def refresh_models(self):
        """取得の画面から戻ったときに、取得済み／未取得の表示を今の状態に合わせる。"""
        self.model_status.setText(self._video_status())
        self.translator_status.setText(translator_status(self._cache))
        self._fit_height()

    def open_models(self):
        if self._open_models:
            self._open_models(RECOMMENDED_MODEL)
            self.refresh_models()

    def open_translator(self):
        if self._open_translator:
            self._open_translator()
            self.refresh_models()

    def _buttons(self, root, *buttons):
        row = QHBoxLayout()
        row.addStretch(1)
        for button in buttons:
            row.addWidget(button)
        root.addLayout(row)
        return row

    def run_setup(self):
        """AI の準備をアプリの中の画面で進める（別の黒い窓は開かない）。"""
        from .gpu_setup import GpuSetupDialog
        GpuSetupDialog(self).exec()
        # 終わり方にかかわらず、実際に使える環境を見直して出す（GPU 用か CPU 用かも、ここで変わる）
        self.gpu_status.setText(ai_state()[1])
        self.model_status.setText(self._video_status())
        self._fit_height()
