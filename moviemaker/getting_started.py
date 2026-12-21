"""初めて開いた人向けの「はじめに」画面。

AI 動画に要る準備（GPU 環境、動画モデル、日本語の翻訳モデル）と基本の操作を、
1 つの画面に順番で並べる。各段のボタンから、その準備の画面を直接開く。
"""
import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

SETTING = "guide/shown"
RECOMMENDED_MODEL = "wan21-diffusers"

USAGE = (
    "1. 右の「制作」欄の「チャット」タブを開きます（中央の「チャットで動画を作る」でも開きます）。\n"
    "2. 使う動画モデルを選び、「夕暮れの海岸に白い波が打ち寄せる 4秒」のように日本語で書いて送ります。\n"
    "3. できた動画は作成履歴から再生できます。字幕や BGM は「動画編集」で足せます。\n"
    "モデルなしでも、「指示」タブの簡易アニメと、PNG・動画の編集と書き出しは使えます。"
)


def setup_script():
    """同梱の Setup-GPU.cmd の場所。配布版は展開先、開発時はリポジトリの直下。"""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return base / "Setup-GPU.cmd"


def gpu_ready():
    """AI 用の Python が見つかるか。見つからないときは理由の文を返す。"""
    from .ai_movie import ai_python
    try:
        python = ai_python()
    except RuntimeError as error:
        return False, str(error)
    if not Path(python).is_file():
        return False, "GPU の準備がまだです。下のボタンで準備を始めてください。"
    if Path(python) == Path(sys.executable):
        # 専用環境が無く、今の Python で動かす場合。PyTorch が入っていなければ準備は済んでいない。
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            return False, "PyTorch が入っていません。GPU の準備（requirements-ai.txt の導入）がまだです。"
    return True, "準備済みです。"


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


class GettingStarted(QDialog):
    def __init__(self, parent=None, *, open_models=None, open_translator=None, cache=None):
        super().__init__(parent)
        self._cache = cache
        self.setWindowTitle("はじめに  |  MovieMaker")
        self.resize(640, 680)
        self._open_models = open_models
        self._open_translator = open_translator
        root = QVBoxLayout(self)
        root.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)
        root.addWidget(QLabel("AI で動画を作るまでの準備", objectName="heading"))
        lead = QLabel("上から順に進めてください。どの段も、あとからヘルプメニューの「はじめに・使い方…」で開き直せます。")
        lead.setWordWrap(True)
        root.addWidget(lead)

        ready, detail = gpu_ready()
        self.gpu_status = self._step(root, "1. GPU の準備",
                                     "NVIDIA の GPU（BF16 対応）とインターネット接続が要ります。"
                                     "Python を先に入れる必要はありません（無ければ準備の中で入れます）。"
                                     "準備は 1 回だけで、数 GB のライブラリを入れます。",
                                     detail)
        self.gpu_button = QPushButton("GPU の準備を始める")
        self.gpu_button.clicked.connect(self.run_setup)
        from .gpu_setup import available
        self.gpu_button.setEnabled(available())
        if os.name != "nt":
            self.gpu_button.setToolTip("Windows 版だけで使えます。")
        self._buttons(root, self.gpu_button)

        self.model_status = self._step(root, "2. 動画モデルを取得",
                   "おすすめは「Wan 2.1 T2V 1.3B」です。文章だけで動画を作れ、資料絵は要りません。"
                   "取得は同意してからだけ始まり、途中で止めても確認済みのファイルは残ります。",
                   video_model_status(cache))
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
        self._buttons(root, close)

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
        label = QLabel(status, objectName="muted")
        label.setWordWrap(True)
        label.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(label)
        return label

    def refresh_models(self):
        """取得の画面から戻ったときに、取得済み／未取得の表示を今の状態に合わせる。"""
        self.model_status.setText(video_model_status(self._cache))
        self.translator_status.setText(translator_status(self._cache))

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

    def run_setup(self):
        """GPU の準備をアプリの中の画面で進める（別の黒い窓は開かない）。"""
        from .gpu_setup import GpuSetupDialog
        dialog = GpuSetupDialog(self)
        dialog.exec()
        if dialog.result == "ok":
            self.gpu_status.setText("準備済みです。")
        else:
            self.gpu_status.setText(gpu_ready()[1])
