"""MovieMaker の単体デスクトップ編集画面。CLI と同じ素材・工程を使う。"""
from __future__ import annotations

from dataclasses import asdict, fields, replace
from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

from PySide6.QtCore import QByteArray, QEvent, QPointF, QRectF, QSize, Qt, QThread, QTimer, QUrl, Signal, QSettings
from PySide6.QtGui import QAction, QActionGroup, QColor, QDesktopServices, QFont, QIcon, QImageReader, QKeySequence, QPalette, QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDockWidget, QFileDialog, QGridLayout,
    QHBoxLayout, QInputDialog, QLabel, QListView, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QStyle, QTabBar, QTabWidget,
    QVBoxLayout, QWidget,
)

from . import library
from .disposal import own_work, same_name
from .fields import Choice, Decimal, Whole, hide_choice
from .appearance import ActionOrder, THEMES, apply_link_color, stylesheet
from .atelier import read_package
from .atomic_output import atomic_output, clear_unfinished_later
from .background import sweep_on_screen
from .frames import Frame
from .getting_started import DRAW, GPU_ENGINES, MOVIE_NAMES, MOVIE_SIZES, RETIRED, TEXT_MOVIES, accent, offered, replaced, skip_useless_python, watch_gpu
from .gpu_setup import awake_while
from . import cloud_view, fine_choice, long_movie, minimax_cloud, minimax_h3, one_cut, own_picture, scene_redo
from .instruction import InstructionJob, Instructions, Request
from .media_check import first_frame_png
from .model_catalog_view import ModelCatalogView
from .model_paths import shared_hub_dir
from .pipeline import MAX_FPS, find_ffmpeg, make_from_keyframes
from .playback import Playback
from .pngcodec import read_png, write_png
from .project import REQUEST_PATHS, Project, Segment, load_project
from .progress_share import Share
from .provider import load_original_frames
from .reference_picture import load as load_reference
from .wan_a14b import DREW_SMALL
from .save_location import (DEFAULT_VIDEO_FOLDER, existing_folder, missing_folder, moved_note, picking_folder, project_name, remember_picked,
                            remember_video, save_error_message, save_suggestion, save_video, selected_mp4, video_folder, work_folder)

# 資料絵と文から動画を作る生成モデル
PICTURE_ENGINES = ("wan14i", "h3", "wan22", "ltx", "vace")
TEXT_ENGINES = ("wan14", "wan", "turbo")  # 文章だけで作れて、資料絵を使わない生成モデル


def from_text(engine, reference):
    """文章だけから作る依頼か。MiniMax H3 は、資料絵 reference があれば絵から、無ければ文章から作る。"""
    return engine in TEXT_ENGINES or engine == "h3" and not reference


TRANSITIONS = {"動き補完": "inbetween", "ディゾルブ": "dissolve", "カット": "cut"}

STYLE = """
QWidget { background:#161923; color:#edf0ff; font-size:13px; }
QMenuBar, QToolBar {
  background:#11131b; border:0;
  padding:4px 6px;
}
QMenuBar::item { padding:4px 10px; border-radius:5px; }
QMenu { background:#1d1e22; border:1px solid #3a3b42; padding:5px; }
QMenu::item { padding:5px 20px; border-radius:5px; }
QMenuBar::item:selected, QMenu::item:selected { background:#3a3b42; }
QToolBar { border:0; spacing:7px; }
QToolButton:hover, QPushButton:hover { background:#323b52; }
QPushButton#export { font-weight:bold; }
QPlainTextEdit#instruction:focus, QPushButton:focus, QSpinBox:focus,
QDoubleSpinBox:focus, QComboBox:focus { border-color:#bbb5ff; }
QPushButton:disabled, QPushButton#export:disabled { color:#8992a5; background:#1a202b; border-color:#252c39; }
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { color:#8992a5; background:#1a202b; border-color:#252c39; }
QLabel#eyebrow { color:#68dfcd; font-weight:bold; }
QLabel#heading { font-size:15px; font-weight:bold; }
QLabel#muted, QLabel#meta { color:#aeb9ce; }
QWidget#startActions, QWidget#startEntries, QWidget#startActions QLabel { background:transparent; }
QLabel#startTitle { font-size:20px; font-weight:bold; }
QListWidget { background:#10151e; border:1px solid #2b3548; border-radius:7px; outline:none; padding:4px; }
QListWidget::item { padding:5px; border:2px solid transparent; border-radius:5px; }
QListWidget::item:selected { background:#303653; border-color:#9c93ff; color:#fff; }
QMainWindow::separator, QSplitter::handle { background:#283246; }
QMainWindow::separator:hover, QSplitter::handle:hover { background:#8279dd; }
QStatusBar { background:#101219; color:#aab2c8; }
QToolButton { background:transparent; padding:7px 10px; border-radius:7px; }
QToolButton:hover { background:#2a2e43; }
QDockWidget::title { background:#1b1e2b; color:#bfc6db; border:0; padding:7px 12px; }
QMainWindow::separator { width:2px; height:2px; background:#0c0e16; }
QLabel#preview { background:#0d101c; border:1px solid #30334b; border-radius:16px; }
QPushButton, QComboBox, QSpinBox, QDoubleSpinBox {
  border-radius:8px; background:#272b3c; border:1px solid #363b50; padding:7px 9px;
}
QPushButton#export { color:#101629; background:#60e1c9; border:1px solid #60e1c9; }
QPushButton#export:hover { background:#90f2e2; }
QPushButton#export:pressed { background:#4ac5b1; }
QWidget#startActions QPushButton#export { padding:10px 4px; font-size:15px; }
QWidget#startActions QPushButton#example { padding:6px 10px; text-align:left; }
QWidget#startActions QPushButton#entry { padding:5px 8px; font-size:12px; }
QTabWidget::pane { border:0; }
QTabBar::tab { background:#161923; border-bottom:2px solid #272b3c; padding:8px 12px; }
QTabBar::tab:selected { background:#161923; color:#64e2cd; border-bottom:2px solid #64e2cd; }
QListWidget, QTextBrowser#messages, QPlainTextEdit#composer, QPlainTextEdit#instruction {
  background:#10121b; border:1px solid #30354a; border-radius:10px; padding:7px;
}
QPlainTextEdit#composer:focus, QPlainTextEdit#instruction:focus, QComboBox:focus { border-color:#60e1c9; }
QCheckBox::indicator:unchecked { width:14px; height:14px; border:1px solid #838da7; border-radius:4px; }
QRadioButton::indicator { width:14px; height:14px; border:1px solid #838da7; border-radius:8px; }
QRadioButton::indicator:checked { border:4px solid #838da7; width:8px; height:8px; background:#edf0ff; }
QScrollBar:vertical { width:9px; background:transparent; }
QScrollBar::handle:vertical { background:#535a71; min-height:24px; border-radius:4px; }
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
QScrollBar::add-page:vertical,QScrollBar::sub-page:vertical {background:transparent;}
"""


def _atomic_project(path: str, project: Project) -> None:
    destination = Path(path)

    def relative(source):
        try:
            return os.path.relpath(source, destination.parent)
        except ValueError:  # Windows の別ドライブ
            return source

    payload = {"frames": [relative(source) for source in project.frame_paths], "fps": project.fps,
               "segments": [{"seconds": s.seconds, "transition": s.transition}
                            for s in project.segments]}
    # 動画が無いときは項目ごと書かず、今までの版でも開ける形のままにする。
    if project.last_video:
        payload["last_video"] = relative(project.last_video)
        if project.last_request:
            payload["last_request"] = {
                key: relative(value) if key in REQUEST_PATHS and value else value
                for key, value in project.last_request.items()}
        elif project.last_illustration:
            payload["last_illustration"] = relative(project.last_illustration)
    # この版が使わない項目（後の版で保存した物）は、中身を変えずに書き戻す。後の版で開いたときに失わせないため。
    for name, value in project.extra.items():
        payload.setdefault(name, value)
    atomic_output(path, lambda tmp: Path(tmp).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    ), suffix=".json")


# 編集画面から作成を頼める方式と、寸法の 1 辺の上限。保存した指示を戻すときの検査に使う。
FOUND_PICTURES = 8  # 「絵」の欄に並べる、この PC で見つけた画像モデルの数。ほかは、ファイルを選ぶ窓から選べる
PICK_OWN = 0  # 「絵」の欄の「手持ちのモデルを選ぶ…」。作り方ではなく、ファイルを選ぶ窓を開く
STOP_MAKING = "動画作成を停止"
PICTURE = "video/picture"  # チャットで選んだ、AI 作画の絵の作り方（依頼の density の値）
REQUEST_ENGINES = ("simple", "turbo", "wan14", "wan14i", "h3", "wan", "wan22", "ltx", "vace", "portrait")
MAX_REQUEST_SIDE = 4096


# 画像の拡張子。ffmpeg は画像からも 1 枚取り出せるので、動画かどうかを拡張子でも見分ける。
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tif", ".tiff")


def _readable_picture(path):
    """資料絵として読める画像かを、大きさだけを読んで確かめる（大きなファイルの全体は読まない）。"""
    reader = QImageReader(path)
    return reader.canRead() and reader.size().isValid()


def _ffmpeg_found():
    try:
        find_ffmpeg()
    except RuntimeError:
        return False
    return True


# 前の依頼を作り直す言葉。このあとに、変える所を続けて書く
_AGAIN = ("再生成", "別案", "作り直し", "同じ依頼で生成", "同じ条件で生成", "モデルを替えて再生成")


def _request_record(request):
    """指示を JSON に書ける形にする。動画の場所は last_video が持つので含めない。"""
    record = asdict(request)
    del record["destination"], record["redo"], record["made_from"]  # 1 回の作り直しの間だけの物
    for name in ("parts", "sample"):
        if not record[name]:
            del record[name]
    return record


def _request_from_record(record, destination):
    """保存した指示を Request に戻す。使えない値があれば ValueError にする。"""
    from .motion_plan import MotionPlan
    values = {}
    for item in fields(Request):
        if item.name in record:
            values[item.name] = record[item.name]
    values["destination"] = destination
    values.setdefault("source", None)
    values.pop("redo", None)
    values.pop("made_from", None)
    try:
        values["parts"] = tuple((text, seconds) for text, seconds in values.get("parts") or ())
        values["sample"] = tuple(values.get("sample") or ())
    except (TypeError, ValueError) as exc:
        raise ValueError("場面の並びを読めません。") from exc
    if isinstance(values.get("size"), list):
        values["size"] = tuple(values["size"])
    plan = values.get("plan")
    try:
        if isinstance(plan, dict):
            values["plan"] = MotionPlan(**{**plan, "eyes": tuple(plan["eyes"])})
        request = Request(**values)
    except (KeyError, TypeError) as exc:
        raise ValueError("指示の項目が足りません。") from exc
    # 数の範囲は、画面で選べる値に合わせる。手で書き換えた大きな値のまま、作り直しを始めないため。
    size = request.size if isinstance(request.size, tuple) and len(request.size) == 2 else (0, 0)
    whole = ((request.seconds, 1, long_movie.LONGEST), (request.fps, 8, 120), (request.crf, 0, 51),
             (request.seed, 0, 2147483647), (request.density, 1, 8),
             (size[0], 1, MAX_REQUEST_SIDE), (size[1], 1, MAX_REQUEST_SIDE))
    texts = (request.prompt, request.engine, request.reference, request.model_path, request.model_profile)
    if (any(type(v) is not int or not low <= v <= high for v, low, high in whole)
            or any(not isinstance(v, str) for v in texts) or request.engine not in REQUEST_ENGINES
            or not (request.source is None or isinstance(request.source, str))
            or type(request.motion) not in (int, float) or not 0 <= request.motion <= 2
            or any(not isinstance(text, str) or type(seconds) is not int or seconds < 1 for text, seconds in request.parts)
            or request.parts and sum(seconds for _, seconds in request.parts) != request.seconds
            or request.sample and not (len(request.sample) == 2 and request.sample[0] and isinstance(request.sample[0], str)
                                       and type(request.sample[1]) is int and 0 <= request.sample[1] <= 2147483647)
            or type(request.anchor) is not bool or type(request.stabilize) is not bool
            or isinstance(request.plan, MotionPlan) != (request.engine == "portrait")):
        raise ValueError("指示の値を読めません。")
    return request





def unreadable_frame_message(path):
    """素材にできなかった画像について、理由と次の一手を日本語で返す。"""
    name = Path(path).name
    suffix = Path(path).suffix.lower()
    if not os.path.exists(path):
        return f"素材が見つかりません: {name}\n移動または削除されていないか確かめてください。"
    if suffix != ".png":
        kind = suffix.lstrip(".").upper() or "拡張子なし"
        return (f"素材に使えるのは PNG 画像だけです: {name}（{kind}）\n"
                "画像編集アプリで PNG として書き出してから、もう一度追加してください。")
    return (f"PNG として読めませんでした: {name}\n"
            "ファイルが壊れているか、拡張子だけ .png に変えた別の形式の可能性があります。"
            "画像編集アプリで開き直し、PNG として保存し直してください。")

class ExportJob(QThread):
    outcome = Signal(str, str)

    def __init__(self, project: Project, destination: str, parent):
        super().__init__(parent)
        self.project = project
        self.destination = destination
        self.moved = ""

    @awake_while
    def run(self):
        try:
            frames = self._load_frames()
            if lost := missing_folder(self.destination):
                raise ValueError(lost)
            saved = save_video(self.destination, lambda tmp: make_from_keyframes(
                frames, tmp, fps=self.project.fps, segment_seconds=self.project.segment_seconds,
                transitions=self.project.transitions,
                # 画面に配置した元絵をゲイン補正で塗り替えない。
                flicker_fix=False,
            ), elsewhere=not getattr(self, "is_preview", False))
        except FileExistsError as exc:
            # 上書きしない旨の説明は publish_new_file が日本語で用意している。
            self.outcome.emit("", str(exc))
        except OSError as exc:
            # 英語の OS エラーや一時ファイル名ではなく、保存先と次の一手を伝える。
            self.outcome.emit("", save_error_message(self.destination, exc))
        except Exception as exc:
            self.outcome.emit("", str(exc) or type(exc).__name__)
        else:
            self.moved = moved_note(self.destination, saved)
            self.outcome.emit(saved, "")

    def _load_frames(self):
        """素材を読む。追加後に移動・削除された素材は、その名前と直し方を伝える。"""
        try:
            return load_original_frames(self.project.frame_paths)
        except OSError as exc:
            missing = exc.filename if exc.filename in self.project.frame_paths else None
            if missing is None:
                raise
            raise ValueError(unreadable_frame_message(missing)) from exc


def _label(text: str, name: str = "") -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(name)
    return widget


_MANAGED_VIDEO_PROFILES = {
    "wan14": ("wan22-a14b", "video/managedWan14"),
    "wan14i": ("wan22-i2v-a14b", "video/managedWan14Picture"),
    "h3": ("minimax-h3", "video/managedMiniMaxH3"),
    "wan": ("wan21-diffusers", "video/managedWan21"),
    "ltx": ("ltx-0.9.5", "video/managedLtx095"),
    "wan22": ("wan22-diffusers", "video/managedWan22"),
    "vace": ("vace13-diffusers", "video/managedVace13"),
}


def _downloaded_video_folder(engine):
    """取得の画面でそろえた公式モデルの保存先。無い、または足りないときは空文字。

    空文字なら、ワーカーはこれまでどおり Hub の ID で読み込む。環境変数で
    モデルのフォルダーを指定しているときは、その指定を優先する。
    """
    from importlib import import_module
    from .local_video import ENV_KEYS
    from .model_paths import hub_folder
    name = {"wan14": "wan_a14b", "wan14i": "wan_i2v", "h3": "minimax_h3", "wan": "wan21", "ltx": "ltx", "wan22": "wan22", "vace": "vace"}.get(engine)
    if name is None or os.environ.get(ENV_KEYS[engine]):
        return ""
    store = import_module(f"{__package__}.{name}_model_store")
    try:
        root = store.snapshot_root(hub_folder())
        store.require_complete(root)
    except (OSError, RuntimeError):
        return ""
    return str(root)


def in_use(req):
    """もう使わない生成モデルの依頼（前の版で作った動画の作り直し）を、この PC で使う生成モデルの依頼にする。ほかは、そのまま返す。"""
    from .chat_video import closest_size, shaped_size
    from .getting_started import first_engine
    if offered(req.engine) or req.model_path and not req.model_profile:
        return req
    first = first_engine()
    engine = first if req.engine == "wan" or first == "h3" else "wan14i"
    width, height = req.size
    size = (closest_size(width, height, engine) if engine in PICTURE_ENGINES else
            shaped_size(engine, "tall" if height > width else "square" if height == width else "") or MOVIE_SIZES.get(engine, (1280, 720)))
    fps = minimax_h3.RATE if engine in ("h3", "turbo") else req.fps
    return replace(req, engine=engine, model_path="", model_profile="", size=size, fps=fps, density=fine_choice.FINE)


def _model_label(engine, model_path, model_profile, picture=""):
    """「作成中」の行と作成履歴に出すモデルの名前。

    取得済みの公式モデルの保存先は、最後のフォルダー名が版を表す英数字なので、方式の、画面で使う名前を出す。
    利用者が登録したフォルダーは、どれを使ったか見分けられるように、フォルダーの名前を出す。
    picture は、AI 作画の絵の作り方（"fine" は「きれいな絵」、ほかは own_picture.label の名前）。
    """
    from .local_video import NAMES
    names = {**NAMES, "wan": "Wan 2.1", "turbo": "・".join(filter(None, ("AI 作画", fine_choice.NAME if picture == "fine" else picture))), "simple": "簡易アニメ", "portrait": "立ち絵の待機"}
    return Path(model_path).name if model_path and not model_profile else names.get(engine, engine)


# GPU か、GPU 用の部品が理由の失敗。AI 作画なら、GPU を使わずに作れる。空き容量や保存先の理由は、作り方を替えても直らない
_GPU_CAUSE = re.compile(r"GPU|CUDA|cuDNN|NVIDIA|torch|kernel image|メモリ|AI 環境|AI の準備|AI の処理が|映像が黒い", re.I)
# 訳していない英語の失敗のうち、作り方を替えても直らないもの（空き、権限、無いファイル、通信）
_NOT_GPU = re.compile(r"space left|denied|not permitted|no such file|cannot find|read-only|connection|timed out|Errno|WinError (?!1114|126|127)", re.I)


def gpu_to_blame(error):
    """GPU 用の生成モデルの失敗が、GPU か、その部品のせいか。

    訳していない英語の文は、GPU の計算の中で起きた物がほとんどなので、ほかの理由と分かる物だけを除く。"""
    if _GPU_CAUSE.search(error):
        return True
    return not re.search("[ぁ-んァ-ヶ一-龥]", error) and not _NOT_GPU.search(error)


def merge_history(records, back):
    """作成履歴の終わりに、元に戻した動画の記録を入れ直す。"""
    names = {entry["path"] for entry in records}
    return [*records, *(entry for entry in back if entry["path"] not in names)][:30]


class CreationError(str):
    """動画の作成が失敗した理由の文。書き出しの失敗と、窓の題と、次に開く画面のボタンを分けるための印。"""


FIELDS_REPLACED = "「指示」の欄を、開いたプロジェクトの指示に替えました。書き換えずに「新規」を押すと、前の文に戻ります。"


class Editor(QMainWindow):
    _LAYOUT_KEY = "workspace/docks-v1"
    _LAYOUT_VERSION = 1
    _DENSITY_KEY = "workspace/compact-timeline"
    _GEOMETRY_KEY = "workspace/window-geometry"

    def __init__(self, settings=None):
        super().__init__()
        sweep_on_screen()
        self.paths: list[str] = []
        self.segments: list[Segment] = []
        self.project_path = ""
        self.dirty = False
        self.job = None
        self._result = ("", "")
        self._preview_temp = None
        self._preview_dialog = None
        self._preview_project = None
        self._instruction_job = None
        self._pace = None  # 作成中の段の（名前, 数え始めた番号, その時刻）。残り時間の目安に使う
        self._instruction_result = ("", "", False)
        self._settings = settings if settings is not None else QSettings("Maguro-JP", "MovieMaker")
        self._history_records = self._read_history()
        skip_useless_python()  # 生成モデルの初めの選び方が、使える部品で決まるので、画面を作る前に見る
        self._studios = 0  # 開いている動画編集の数。編集中に、もう 1 つを重ねて開かせない
        self._syncing = False
        self._picture = QPixmap()
        self._created_preview = QPixmap()
        self._created_video = ""  # _created_preview の絵が、どの動画の物か
        self._picture_pressed = False  # その絵の上でボタンを押して、まだ離していないか
        # タイムライン編集の取り消し用。編集前の状態（素材・区間・fps・選択位置）を積む。
        self._undo_stack = []
        self._redo_stack = []
        self._undo_key = None
        self._fps_before = 24
        self.resize(1160, 760)
        self.setMinimumSize(700, 470)
        self.setStyleSheet(stylesheet(STYLE, self._settings.value("appearance/theme", "標準")))
        apply_link_color(QApplication.instance(), self._settings.value("appearance/theme", "標準"))

        toolbar = self.addToolBar("プロジェクト")
        toolbar.setObjectName("movie-project-toolbar")
        toolbar.setMovable(True)
        project_menu = self.menuBar().addMenu("ファイル")
        for title, shortcut, callback in (
            ("新規", QKeySequence.StandardKey.New, self.new_project),
            ("開く", QKeySequence.StandardKey.Open, self.open_project),
            ("保存", QKeySequence.StandardKey.Save, self.save_project),
            ("名前を付けて保存", QKeySequence.StandardKey.SaveAs, self.save_project_as),
        ):
            action = QAction(title, self)
            action.setShortcut(shortcut)
            action.triggered.connect(callback)
            self.addAction(action)
            toolbar.addAction(action)
            project_menu.addAction(action)
        toolbar.addSeparator()
        self.story_action = toolbar.addAction("短編をつくる")
        self.story_action.triggered.connect(lambda: self.open_story())
        project_menu.addAction(self.story_action)
        self.idle_action = toolbar.addAction("立ち絵の待機")
        self.idle_action.triggered.connect(self.open_idle)
        project_menu.addAction(self.idle_action)
        self.studio_action = toolbar.addAction("動画編集")
        self.studio_action.triggered.connect(self.open_studio)
        project_menu.addAction(self.studio_action)
        self.library, self.library_action = None, toolbar.addAction("作った動画")
        self.library_action.setToolTip("作った動画と書き出した動画の全部を見て、再生、名前の変更、削除、容量の片付けができます。")
        self.library_action.triggered.connect(lambda: self.open_library())
        project_menu.addAction(self.library_action)
        self.import_action = toolbar.addAction("PNGを追加")
        self.import_action.triggered.connect(self.choose_images)
        self.atelier_action = toolbar.addAction("AtelIerの工程を開く")
        self.atelier_action.triggered.connect(self.choose_atelier)
        project_menu.addActions([self.import_action, self.atelier_action])
        project_menu.addSeparator()
        self.video_folder_action = project_menu.addAction("動画の既定の保存先…", self.choose_video_folder)
        edit_menu = self.menuBar().addMenu("編集")
        self.undo_action = QAction("元に戻す", self)
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_action.triggered.connect(self.undo)
        self.redo_action = QAction("やり直す", self)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.redo_action.triggered.connect(self.redo)
        for action in (self.undo_action, self.redo_action):
            action.setEnabled(False)
            self.addAction(action)
            edit_menu.addAction(action)
        window_menu = self.menuBar().addMenu("ウィンドウ")
        self.details_action = QAction("チャットの詳細設定（fps・モデルフォルダーなど）", self, checkable=True)
        self.details_action.triggered.connect(self._toggle_details)
        help_menu = self.menuBar().addMenu("ヘルプ")
        self.guide_action = help_menu.addAction("はじめに・使い方…")
        self.guide_action.triggered.connect(self.show_guide)
        self.model_location_action = help_menu.addAction("モデルの保存先")
        self.model_location_action.triggered.connect(self.show_model_location)
        self.model_catalog_action = help_menu.addAction("モデル一覧…")
        self.model_catalog_action.triggered.connect(self.show_model_catalog)
        self.cloud_action = help_menu.addAction(cloud_view.MENU)
        self.cloud_action.triggered.connect(self.show_cloud)
        self.log_action = help_menu.addAction("ログのディレクトリを開く")
        self.log_action.setToolTip("動かないときは、ここの moviemaker.log に原因の全文が残ります。")
        self.log_action.triggered.connect(self.open_log_dir)

        area = Qt.DockWidgetArea
        self.setDockOptions(QMainWindow.DockOption.AllowTabbedDocks |
                            QMainWindow.DockOption.AllowNestedDocks |
                            QMainWindow.DockOption.GroupedDragging)
        self.setTabPosition(area.AllDockWidgetAreas, QTabWidget.TabPosition.North)
        self.setCorner(Qt.Corner.BottomRightCorner, area.RightDockWidgetArea)

        assets = QWidget()
        asset_layout = QVBoxLayout(assets)
        asset_layout.setContentsMargins(16, 15, 12, 12)
        asset_layout.addWidget(_label("キーフレーム", "heading"))
        self.assets = QListWidget(objectName="assets")
        self.assets.setIconSize(QSize(54, 34))
        asset_layout.addWidget(self.assets, 1)
        asset_help = _label("PNG、またはAtelIerの工程を追加できます。", "muted")
        asset_help.setWordWrap(True)
        asset_layout.addWidget(asset_help)
        self.assets_dock = self._panel("素材", "movie-assets", assets, area.LeftDockWidgetArea)

        viewer = QWidget()
        view_layout = QVBoxLayout(viewer)
        view_layout.setContentsMargins(12, 8, 12, 4)
        title_row = QHBoxLayout()
        self.preview_title = _label("プレビュー", "heading")
        title_row.addWidget(self.preview_title)
        self.metadata = _label("", "meta")
        self.metadata.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.metadata.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        title_row.addWidget(self.metadata, 1)
        view_layout.addLayout(title_row)
        from .welcome import Canvas, Start
        self.preview = Canvas(objectName="preview")
        self.start_story = QPushButton("短編をつくる")
        self.start_story.setToolTip("あらすじから場面を分け、つないで 1 本の動画にします。")
        self.start_story.clicked.connect(lambda: self.open_story())
        self.start_studio = QPushButton("動画を編集")
        self.start_studio.setToolTip("持っている動画を取り込み、カット・字幕・BGM を足します。")
        self.start_studio.clicked.connect(lambda: self.chat_command("動画を追加") if not self._instruction_job else None)
        self.start_frames = QPushButton("PNG から動画")
        self.start_frames.setToolTip("PNG の絵を並べ、間をつないで動画にします。")
        self.start_frames.clicked.connect(self.import_action.trigger)
        self.start_prompt = QPushButton("設定を選んで作成")
        self.start_prompt.setToolTip("「指示」タブで、長さ・画面の大きさ・画質などを決めて、1 本の動画を作ります。")
        self.start_prompt.clicked.connect(self._focus_prompt)
        # ヘルプメニューの項目と同じ名前にする。違うと、案内の文を読んでも、同じ画面だと分からない。
        self.start_guide = QPushButton(self.guide_action.text())
        self.start_guide.setToolTip("AI の準備、動画モデルの取得、使い方を順に見られます。")
        self.start_guide.clicked.connect(self.show_guide)
        self.start_library = QPushButton(self.library_action.text())
        self.start_library.setToolTip(self.library_action.toolTip())
        self.start_library.clicked.connect(self.library_action.trigger)
        self.start_entries = [self.start_story, self.start_studio, self.start_frames, self.start_prompt, self.start_library, self.start_guide]
        self._motion_box = None
        self._camera_is_fine = False  # 動作の無い動画でよいと、この起動の間に答えたか
        self.start_actions = Start(self.start_entries)
        self.start_title, self.start_input = self.start_actions.title, self.start_actions.input
        self.start_chat, self.start_note = self.start_actions.make, self.start_actions.note
        self.start_examples = self.start_actions.examples
        self.start_actions.submitted.connect(self.create_from_start)
        self.start_actions.change_model.connect(self._show_model_choice)
        self.start_input.textChanged.connect(self._reset_start_note)
        self._reset_start_note()
        preview_layout = QVBoxLayout(self.preview)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_layout.addWidget(self.start_actions, alignment=Qt.AlignmentFlag.AlignCenter)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setWordWrap(True)  # 作成中の進み具合の文が長くても、切れないようにする
        self.preview.setMinimumSize(150, 112)
        self.preview.installEventFilter(self)
        self.preview.setMouseTracking(True)  # 押せる絵の上にいるときだけ、指の形にする
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        view_layout.addWidget(self.preview, 1)
        self.setCentralWidget(viewer)

        inspector = QWidget()
        right = QVBoxLayout(inspector)
        right.setContentsMargins(12, 15, 16, 6)
        right.setSpacing(5)
        right.addWidget(_label("選択区間", "heading"))
        self.segment_label = _label("区間なし", "muted")
        right.addWidget(self.segment_label)
        fields = QGridLayout()
        fields.setVerticalSpacing(5)
        fields.setRowMinimumHeight(0, 30)
        fields.setRowMinimumHeight(1, 30)
        self.seconds = Decimal(objectName="seconds")
        self.seconds.setMinimumHeight(30)
        self.seconds.setRange(0, 3600)
        self.seconds.setDecimals(3)
        self.seconds.setSingleStep(0.1)
        self.seconds.setSuffix(" 秒")
        self.transition = Choice(objectName="transition")
        self.transition.setMinimumHeight(30)
        for text, value in TRANSITIONS.items():
            self.transition.addItem(text, value)
        fields.addWidget(QLabel("長さ"), 0, 0)
        fields.addWidget(self.seconds, 0, 1)
        fields.addWidget(QLabel("つなぎ方"), 1, 0)
        fields.addWidget(self.transition, 1, 1)
        right.addLayout(fields)
        self.fps = Whole(objectName="fps")
        self.fps.setRange(1, MAX_FPS)
        self.fps.setSuffix(" fps")
        self.fps.setValue(24)
        self.play_preview = QPushButton("動画プレビュー…", objectName="playPreview")
        self.play_preview.clicked.connect(self.preview_movie)
        self.export_button = QPushButton("MP4を書き出す", objectName="export")
        self.export_button.clicked.connect(self.choose_export)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.hide()
        right.addStretch(1)
        inspector_scroll = QScrollArea()
        inspector_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        inspector_scroll.setWidgetResizable(True)
        inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inspector_scroll.setWidget(inspector)
        inspector_panel = QWidget()
        inspector_layout = QVBoxLayout(inspector_panel)
        inspector_layout.setContentsMargins(0, 0, 0, 0)
        inspector_layout.setSpacing(0)
        inspector_layout.addWidget(inspector_scroll, 1)
        action_row = QWidget()
        action_layout = QVBoxLayout(action_row)
        action_layout.setContentsMargins(12, 4, 16, 12)
        action_layout.setSpacing(5)
        fps_row = QHBoxLayout()
        fps_row.addWidget(_label("出力フレームレート", "muted"))
        fps_row.addWidget(self.fps)
        action_layout.addLayout(fps_row)
        action_layout.addWidget(self.play_preview)
        action_layout.addWidget(self.export_button)
        action_layout.addWidget(self.progress)
        inspector_layout.addWidget(action_row)
        self.instructions = Instructions(output_suggestion=lambda: save_suggestion(self._settings))
        self.instructions.save_error.connect(self.export_error)
        self.instructions.requested.connect(lambda req: self._start_new(req, self.start_tab_instruction))
        self.instructions.idle_requested.connect(self.start_idle_request)
        self.instructions.stop_requested.connect(self.stop_instruction)
        self.edit_tabs = QTabWidget()
        self.edit_tabs.addTab(self.instructions, "指示")
        self.edit_tabs.addTab(inspector_panel, "区間設定")
        from .chat import Conversation, Chat
        self.conversation = Conversation(self._settings)
        self.last_video = ""
        self.artwork = ""
        self.last_illustration = ""
        self.chat = Chat(self.conversation,self.chat_command,
                         lambda: Path(self.last_video).name if self.last_video else "新しい動画")
        self.chat.setup_ended.connect(self._consult_setup_ended)
        # 資料絵が要る生成モデルのまま、文だけを送って断られた人の、文章だけで作る入口。低い画面で入力欄を隠さないように、
        # 行を足さず、「＋ 動画を編集」の場所に、「＋ 資料絵を選ぶ」と並べて出す
        self.text_button = QPushButton("文章だけで作る")
        self.text_button.setToolTip("文章だけで作れる生成モデルに替えて、入力欄の文で、新しい動画を作ります。資料絵を選ぶと、選んであった物に戻ります。")
        self.text_button.clicked.connect(self._make_from_text)
        self.text_button.hide()
        attach = self.attach_button = QPushButton("＋ 動画を編集")
        attach.clicked.connect(lambda:self.chat_command("動画を追加") if not self._instruction_job else None)
        tools = QWidget()
        tool_layout = QVBoxLayout(tools)
        tool_layout.setContentsMargins(0,0,0,0)
        self.art_button = QPushButton("＋ 資料絵を選ぶ")
        self.art_button.clicked.connect(self.choose_art)
        self.art_button.setToolTip("動画の元にする絵を選びます。選んだら、文を「送信」で送ってください。")
        self.video_mode = Choice()
        self.video_mode.addItem("立ち絵の待機  /  THA3・CPU","portrait")
        self.video_mode.addItem("画像から動画  /  Wan 2.2 A14B・GPU","wan14i")
        self.video_mode.addItem("文章・画像から動画  /  MiniMax H3・GPU","h3")
        self.video_mode.addItem("画像から動画  /  Wan 2.2・GPU","wan22")
        self.video_mode.addItem("文章から動画  /  Wan 2.2 A14B・GPU","wan14")
        self.video_mode.addItem("文章から動画  /  Wan 2.1・GPU","wan")
        self.video_mode.addItem("文章から動画  /  AI 作画・GPU 不要","turbo")
        self.video_mode.addItem("資料絵から動画  /  Wan VACE・GPU","vace")
        self.video_mode.addItem("画像から動画  /  LTX-Video・GPU","ltx")
        self.video_folders = {}
        for entry in self._settings.value("video/nativeFolders",[],type=list):
            if isinstance(entry,str) and "|" in entry:
                engine,path = entry.split("|",1)
                self.add_native_option(engine,path)
        self._pick_default_model()
        self.video_mode.activated.connect(self._choose_model)
        self.video_mode.setMinimumContentsLength(12)
        self.video_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.video_mode.setToolTip("PC 内で直接推論します。MiniMax H3 などの動画モデルは BF16 対応 NVIDIA GPU が必要です。")
        self.video_draft = None
        tool_layout.setSpacing(7)
        self.model_heading = _label("生成モデル","eyebrow")
        tool_layout.addWidget(self.model_heading)
        tool_layout.addWidget(self.video_mode)
        # AI 作画の絵を描くモデル
        self.picture_choice = Choice()
        self.picture_choice.setAccessibleName("AI 作画の絵")
        self.picture_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.picture_choice.setMinimumContentsLength(12)
        self.picture_choice.addItem(f"絵  /  {fine_choice.NAME}",fine_choice.FINE)
        self.picture_choice.addItem("",PICK_OWN)
        self.picture_choice.activated.connect(self._choose_picture)
        self.picture_choice.hide()
        tool_layout.addWidget(self.picture_choice)
        self.model_note = _label("", "muted")
        self.model_note.setWordWrap(True)
        assets = QHBoxLayout()
        assets.addWidget(self.art_button,1)
        assets.addWidget(self.text_button,1)
        assets.addWidget(attach,1)
        tool_layout.addLayout(assets)
        tool_layout.addWidget(self.model_note)  # 低い画面で作成履歴が出ても、資料絵のボタンが切れないよう、下に置く
        self.sample_button = QPushButton("AtelIer の立ち絵で生成")
        self.sample_button.clicked.connect(self.sample_idle)
        tool_layout.addWidget(self.sample_button)
        self.output_rate = Choice()
        self.output_rate.setToolTip("チャット本文で fps を指定した場合は、その値を優先します。")
        self.output_rate.setAccessibleName("動画の出力フレームレート")
        self.output_rate.addItem("モデル標準",0)
        for rate in (24,30,48,60,120):
            self.output_rate.addItem(f"{rate} fps",rate)
        selected_rate = self._settings.value("video/outputRate",60,type=int)
        self.output_rate.setCurrentIndex(max(0,self.output_rate.findData(selected_rate)))
        from PySide6.QtWidgets import QCheckBox
        self.stabilize = QCheckBox("色のちらつき補正")
        self.stabilize.setToolTip("固定カメラ向け。意図した照明変化も弱まるため、初期設定はオフです。")
        self.stabilize.setChecked(self._settings.value("video/stabilize",False,type=bool))
        self.stabilize.toggled.connect(lambda enabled:self._settings.setValue("video/stabilize",enabled))
        self.output_rate.currentIndexChanged.connect(self._rate_changed)
        self.video_mode.currentIndexChanged.connect(self._hide_retired_models)
        self.video_mode.currentIndexChanged.connect(self._update_rate)
        self.video_mode.currentIndexChanged.connect(self._model_changed)
        self._hide_retired_models()
        self._tell_retired_choice()
        self.rate_note = _label("", "muted")
        self.rate_note.setWordWrap(True)
        self._update_rate()
        # 最初の 1 本に要らない設定は、たたんでおく。低い画面で、資料絵のボタンと返事が隠れないようにするため。
        self.details_button = QPushButton()
        self.details_button.clicked.connect(self.details_action.trigger)
        tool_layout.addWidget(self.details_button)
        details = self.chat_details = QWidget()
        detail_layout = QVBoxLayout(details)
        detail_layout.setContentsMargins(0,0,0,0)
        detail_layout.setSpacing(7)
        output = QHBoxLayout()
        output.addWidget(self.output_rate,1)
        output.addWidget(self.stabilize)
        detail_layout.addLayout(output)
        detail_layout.addWidget(self.rate_note)
        choices = QHBoxLayout()
        repeat = self.repeat_button = QPushButton("同じ依頼で生成")
        repeat.clicked.connect(self.repeat_video)
        weights = QPushButton("＋ モデルフォルダー")
        weights.setToolTip("Diffusers 形式のモデルをコピーせずに登録します")
        weights.clicked.connect(self.change_weights)
        for control in (weights,repeat):
            control.setStyleSheet("padding: 5px 3px; font-size: 12px;")
        choices.setSpacing(3)
        choices.addWidget(weights)
        choices.addWidget(repeat)
        detail_layout.addLayout(choices)
        tool_layout.addWidget(details)
        tool_layout.addStretch(1)
        scroll = self.chat_tools = QScrollArea()
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(tools)
        scroll.setMinimumHeight(78)  # 低い画面でも「生成モデル」までは見え、残りの高さを返事の欄に回す
        self.chat.layout().insertWidget(1,scroll,1)
        self.chat_stop = QPushButton(STOP_MAKING)
        self.chat_stop.clicked.connect(self.stop_instruction)
        self.chat_stop.hide()
        self.chat.layout().insertWidget(2,self.chat_stop)
        # 準備を断ったあとの続きの入口。動画があると中央のボタンが消えるので、断った返事のすぐ下に出す。
        self.setup_button = QPushButton("まとめて準備する")
        self.setup_button.clicked.connect(self._start_setup)
        self.setup_button.hide()
        self.chat.layout().insertWidget(self.chat.layout().indexOf(self.chat.log)+1,self.setup_button)
        # 1 回の動画に入りきらない場面を頼まれたときの出口。作り始めの案内のすぐ下に出し、次の作成を始めたら下げる
        self.story_button = QPushButton(one_cut.BUTTON)
        self.story_button.setToolTip("書いた文を「短編をつくる」に入れて開きます。作りかけの動画は止めます。")
        self.story_button.clicked.connect(self._make_story_instead)
        self.story_button.hide()
        self._story_text = ""
        self.chat.layout().insertWidget(self.chat.layout().indexOf(self.setup_button)+1,self.story_button)
        # つないだ動画の、1 つの場面だけが崩れたときの出口
        self.scene_button = QPushButton(scene_redo.BUTTON)
        self.scene_button.setToolTip("動画の場面を絵で並べ、選んだ場面だけを作り直します。")
        self.scene_button.clicked.connect(self.open_scene_redo)
        self.scene_button.hide()
        self._redone = {}  # （動画, 何番目の場面）を作り直した回数。前の動画に戻って作り直しても、同じ絵を作らないように
        self.chat.layout().insertWidget(self.chat.layout().indexOf(self.story_button)+1,self.scene_button)
        self._show_details(self._settings.value("chat/details",False,type=bool))
        self._model_changed()
        self._reset_start_note()  # 作り方が決まってから、その作り方で分かっておいてほしい事を足す
        self.instructions.engine.currentIndexChanged.connect(self._note_missing_setup)
        self.instructions.engine.activated.connect(self._pick_tab_engine)
        # 「指示」タブで、この PC では作れないと伝えたときの出口。理由の文のすぐ下に出す
        self.tab_draw_button = QPushButton(DRAW,objectName="export")
        self.tab_draw_button.setToolTip("書いた指示、長さ、保存先のまま、GPU の要らない「AI 作画」で作ります。")
        self.tab_draw_button.clicked.connect(self._draw_tab_request)
        self.tab_draw_button.hide()
        form = self.instructions.explanation.parentWidget().layout()
        form.insertWidget(form.indexOf(self.instructions.explanation)+1,self.tab_draw_button)
        self.instructions.engine.currentIndexChanged.connect(lambda _index:self.tab_draw_button.hide())
        for changed in (self.instructions.prompt.textChanged,self.instructions.seconds.valueChanged):  # 前の文と長さで作らせない
            changed.connect(lambda *_:self.tab_draw_button.hide())
        self._gpu_watch = watch_gpu(self, self._learned_gpu)
        self.edit_tabs.addTab(self.chat,"チャット")
        # モデルは、ほかの画面でも取得できる。「指示」タブを開くたびに、いまの残りの量で書き直す
        self.edit_tabs.currentChanged.connect(lambda index:self._explain_engine() if index==0 else None)
        self._chat_spacing = self.chat.layout().spacing()
        self.chat.installEventFilter(self)
        self.history_panel = self._history_panel()
        self.editor_dock = self._panel("制作", "movie-editor", self.edit_tabs,
                                       area.RightDockWidgetArea)
        self.history_dock = self._panel("作成履歴", "movie-history", self.history_panel, area.RightDockWidgetArea)
        self.splitDockWidget(self.editor_dock, self.history_dock, Qt.Orientation.Vertical)
        self.history_dock.hide()
        for index, label in enumerate(("指示", "区間設定","チャット")):
            action = window_menu.addAction(label)
            action.triggered.connect(lambda checked=False, i=index: self._open_editor_tab(i))
        window_menu.addAction(self.details_action)
        progress_view = QWidget()
        row = QHBoxLayout(progress_view)
        self.work_stage = QLabel("待機中", objectName="muted")
        self.work_stage.setTextFormat(Qt.TextFormat.PlainText)
        self.work_stage.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.work_stage, 1)
        # 文だけでは、全体のどの辺りかが分からない。全体の割合を、棒と数字で出す
        self.work_bar = QProgressBar()
        self.work_bar.setRange(0, 100)
        self.work_bar.setFormat("全体 %p%")
        self.work_bar.setFixedWidth(220)
        row.addWidget(self.work_bar)
        self._share = Share()
        self.work_progress = self._panel("進み", "movie-progress", progress_view, area.TopDockWidgetArea)
        self.work_progress.hide()
        # 作成の知らせが何分も変わらない段でも、止まって見えないように、かかった時間を進める。低い窓でも見える所に置く
        self.work_clock = QLabel(objectName="muted")
        self.work_clock.hide()
        self.statusBar().addPermanentWidget(self.work_clock)
        self._work_began = 0.0
        self._work_timer = QTimer(self, interval=1000)
        self._work_timer.timeout.connect(self._tell_time)
        self.statusBar().messageChanged.connect(self._fit_clock)

        bottom = QWidget()
        # The timeline must be allowed to use only the space next to the
        # inspector. A theme/font's preferred control width is not a dock minimum.
        bottom.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        timeline_layout = QVBoxLayout(bottom)
        timeline_layout.setContentsMargins(16, 4, 16, 4)
        timeline_head = QHBoxLayout()
        self.timeline_meta = _label("", "meta")
        self.timeline_meta.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        timeline_head.addWidget(self.timeline_meta, 1)
        self.prev = QPushButton("左へ")
        self.next = QPushButton("右へ")
        self.remove = QPushButton("取り除く")
        for button, label in ((self.prev, "左へ"), (self.next, "右へ"), (self.remove, "取り除く")):
            button.setAccessibleName(label)
            button.setToolTip(label)
        self.prev.clicked.connect(lambda: self.move_frame(-1))
        self.next.clicked.connect(lambda: self.move_frame(1))
        self.remove.clicked.connect(self.remove_current)
        for btn in (self.prev, self.next, self.remove):
            timeline_head.addWidget(btn)
        timeline_layout.addLayout(timeline_head)
        self.timeline = QListWidget(objectName="timeline")
        self.timeline.setViewMode(QListView.ViewMode.IconMode)
        self.timeline.setMovement(QListView.Movement.Static)
        self.timeline.setFlow(QListView.Flow.LeftToRight)
        self.timeline.setWrapping(False)
        self.timeline.setGridSize(QSize(146, 104))
        self.timeline.setIconSize(QSize(122, 67))
        self.timeline.setMinimumHeight(126)
        self.timeline.setHorizontalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        timeline_layout.addWidget(self.timeline, 1)
        self.timeline_dock = self._panel("タイムライン", "movie-timeline", bottom, area.BottomDockWidgetArea)
        self.timeline_dock.setAllowedAreas(area.BottomDockWidgetArea | area.TopDockWidgetArea)
        self._workspace_docks = (
            (self.assets_dock, area.LeftDockWidgetArea),
            (self.editor_dock, area.RightDockWidgetArea),
            (self.history_dock, area.RightDockWidgetArea),
            (self.timeline_dock, area.BottomDockWidgetArea),
            (self.work_progress, area.TopDockWidgetArea),
        )
        window_menu.addSeparator()
        self.panel_actions = {}
        placement = window_menu.addMenu("欄の位置")
        for dock, _ in self._workspace_docks:
            toggle = QAction(dock.windowTitle(), self, checkable=True)
            toggle.setChecked(not dock.isHidden())
            toggle.triggered.connect(lambda _checked, d=dock: self._toggle_panel(d))
            dock.visibilityChanged.connect(lambda _visible, d=dock, act=toggle: act.setChecked(not d.isHidden()))
            self.panel_actions[dock] = toggle
            window_menu.addAction(toggle)
            panel_placement = placement.addMenu(dock.windowTitle())
            for label, destination in (("左", area.LeftDockWidgetArea), ("右", area.RightDockWidgetArea),
                                       ("下", area.BottomDockWidgetArea), ("上", area.TopDockWidgetArea)):
                if dock.isAreaAllowed(destination):
                    panel_placement.addAction(label, lambda d=dock, dest=destination: self._move_panel(d, dest))
            panel_placement.addAction("別ウィンドウ", lambda d=dock: self._float_panel(d))
        self.history_action = self.panel_actions[self.history_dock]
        window_menu.addSeparator()
        window_menu.addAction("省スペース表示", lambda: self._open_workspace(self._compact_workspace))
        window_menu.addAction("欄の配置を初期化", self._open_workspace)
        self._appearance_menu(toolbar, project_menu)
        # 窓の大きさと位置を先に戻す。欄の幅は窓の大きさを前提に保存されているため。
        geometry = self._settings.value(self._GEOMETRY_KEY, QByteArray())
        if isinstance(geometry, QByteArray) and not geometry.isEmpty():
            self.restoreGeometry(geometry)
        state = self._settings.value(self._LAYOUT_KEY, QByteArray())
        if not isinstance(state, QByteArray) or not state or not self.restoreState(state, self._LAYOUT_VERSION):
            self._rest_panels()
            QTimer.singleShot(0, self._first_workspace)
        else:
            self._history_tabbed = self._settings.value("workspace/historyTabbed", False, type=bool)
            self._rest_panels()
            self._set_timeline_density(self._settings.value(self._DENSITY_KEY, False, type=bool))
            QTimer.singleShot(0, self._recover_floating_panels)
        self.assets.currentRowChanged.connect(self.select)
        self.timeline.currentRowChanged.connect(self.select)
        self.seconds.valueChanged.connect(self.change_segment)
        self.transition.currentIndexChanged.connect(self.change_segment)
        self.fps.valueChanged.connect(self.change_fps)
        self.refresh()
        self.start_input.setFocus()  # 開いてすぐ書き始められるようにする
        self.statusBar().showMessage("動画編集でカット・字幕・BGM を追加できます。")

    def _appearance_menu(self, toolbar, project_menu):
        menu = self.menuBar().addMenu("カスタマイズ")
        themes = menu.addMenu("テーマ")
        self.theme_group = QActionGroup(self)
        current = self._settings.value("appearance/theme", "標準")
        for name in THEMES:
            action = themes.addAction(name)
            action.setCheckable(True)
            self.theme_group.addAction(action)
            action.setChecked(name == (current if current in THEMES else "標準"))
        self.theme_group.triggered.connect(self._change_theme)
        self.toolbar_order = ActionOrder(toolbar, self._settings, "appearance/toolbar")
        self.file_order = ActionOrder(project_menu, self._settings, "appearance/file")
        menu.addAction("ツールバーの表示と順番…", lambda: self.toolbar_order.edit(self))
        menu.addAction("ファイルメニューの表示と順番…", lambda: self.file_order.edit(self))
        menu.addAction(toolbar.toggleViewAction())
        menu.addSeparator()
        menu.addAction("現在の配置を保存…", self._save_layout)
        self.layouts_menu = menu.addMenu("保存した配置を開く")
        self.delete_layout_menu = menu.addMenu("保存した配置を削除")
        self._layout_choices()
        menu.addAction("配置を標準に戻す", self._open_workspace)

    def _change_theme(self, action):
        self.setStyleSheet(stylesheet(STYLE, action.text()))
        apply_link_color(QApplication.instance(), action.text())
        self._settings.setValue("appearance/theme", action.text())
        if self.library is not None:
            self.library._style()  # 色を配色から計算しているので、開いたままでも、すぐに合わせる

    def _layout_choices(self):
        self._settings.beginGroup("layouts")
        keys = self._settings.childGroups()
        self._settings.endGroup()
        for menu, callback in ((self.layouts_menu, self._load_layout),
                               (self.delete_layout_menu, self._delete_layout)):
            menu.clear()
            menu.setEnabled(bool(keys))
            for key in keys:
                name = self._settings.value(f"layouts/{key}/name", key)
                menu.addAction(name.replace("&", "&&"), lambda k=key, fn=callback: fn(k))

    def _save_layout(self):
        name, ok = QInputDialog.getText(self, "配置の保存", "配置の名前")
        name = name.strip()
        if not ok or not name:
            return
        prefix = "layouts/" + name.encode().hex()
        if self._settings.contains(prefix + "/name") and QMessageBox.question(
                self, "配置の保存", "同じ名前の配置を上書きしますか？") != QMessageBox.StandardButton.Yes:
            return
        self._settings.setValue(prefix + "/name", name)
        self._settings.setValue(prefix + "/state", self.saveState(self._LAYOUT_VERSION))
        self._settings.setValue(prefix + "/compact", self.timeline.minimumHeight() == 96)
        self._settings.setValue(prefix + "/waiting", self._names(self._waiting))
        self._layout_choices()

    def _load_layout(self, key):
        prefix = "layouts/" + key
        state = self._settings.value(prefix + "/state")
        if not isinstance(state, QByteArray) or not self.restoreState(state, self._LAYOUT_VERSION):
            self.statusBar().showMessage("保存した配置を読み込めませんでした。")
            return
        self._waiting = self._named_docks(prefix + "/waiting")
        self._pinned = {dock for dock in self._work_docks if not dock.isHidden()}
        self._set_timeline_density(self._settings.value(prefix + "/compact", False, type=bool))
        self._recover_floating_panels()
        self._history_tabbed = False
        QTimer.singleShot(0, self._fit_panels)

    def _delete_layout(self, key):
        if QMessageBox.question(self, "配置の削除", "この配置を削除しますか？") == QMessageBox.StandardButton.Yes:
            self._settings.remove("layouts/" + key)
            self._layout_choices()

    def _panel(self, title, name, content, area):
        dock = QDockWidget(title, self)
        dock.setObjectName(name)
        dock.setWidget(content)
        self.addDockWidget(area, dock)
        dock.topLevelChanged.connect(self._recover_floating_panels)
        return dock

    # 素材・制作・タイムラインの欄は、使う物が無い間は隠しておき（_waiting）、使い始めたときに、覚えた場所に出す。
    # 空の欄が並ぶと、初めての人が、どこから始めればよいか分からないため。
    # 利用者が自分で開いた欄（_pinned）は隠さず、自分で閉じた欄（どちらにも入らない）は出さない。
    @property
    def _work_docks(self):
        return self.assets_dock, self.editor_dock, self.timeline_dock

    @staticmethod
    def _names(docks):
        return ",".join(sorted(dock.objectName() for dock in docks))

    def _named_docks(self, key):
        names = str(self._settings.value(key, "")).split(",")
        return {dock for dock in self._work_docks if dock.objectName() in names}

    def _rest_panels(self):
        """開いたときの配置から、利用者が開いた欄と別ウィンドウの欄を残し、まだ使わない欄を隠す。"""
        self._pinned = self._named_docks("workspace/pinned")
        self._waiting = self._named_docks("workspace/waiting")
        for dock in self._work_docks:
            if not dock.isHidden() and not dock.isFloating() and dock not in self._pinned:
                self._waiting.add(dock)
                dock.hide()

    def _bring(self, *docks):
        """使い始めた欄を出す。利用者が閉じた欄は、閉じたままにする。"""
        for dock in docks:
            if dock in self._waiting:
                self._waiting.discard(dock)
                dock.show()
                if dock is self.editor_dock and not self.history_dock.isHidden():
                    self._give_chat_room()  # 隠している間は、履歴が高さを全部使っている
                    QTimer.singleShot(0, self._fit_panels)

    def _pin(self, dock):
        """利用者が自分で開いた欄。次に開いたときも出しておく。"""
        self._waiting.discard(dock)
        if dock in self._work_docks:
            self._pinned.add(dock)

    def _toggle_panel(self, dock):
        # A tab in the background is not the panel the user is looking at.
        if dock.isVisible() and (dock.isFloating() or not dock.visibleRegion().isEmpty()):
            dock.hide()
        else:
            dock.show()
            dock.raise_()
            self._pin(dock)
            QTimer.singleShot(0, lambda: self._show_fitted(dock))
        self.panel_actions[dock].setChecked(not dock.isHidden())

    def _show_fitted(self, dock):
        """メニューから出した欄を窓の高さに合わせる。欄をタブで重ねたときも、いま出した欄を前に出す。"""
        self._fit_panels()
        if not dock.isHidden():
            dock.raise_()

    def _move_panel(self, dock, area):
        dock.setFloating(False)
        self.addDockWidget(area, dock)
        dock.show()
        dock.raise_()
        self._pin(dock)

    def _float_panel(self, dock):
        dock.setFloating(True)
        dock.show()
        dock.raise_()
        self._pin(dock)
        self._recover_floating_panels()

    def _recover_floating_panels(self):
        for dock, _ in getattr(self, "_workspace_docks", ()):
            if not dock.isFloating() or dock.isHidden():
                continue
            frame = dock.frameGeometry()
            screens = QApplication.screens()
            if any(screen.availableGeometry().intersected(frame).width() >= 120 and
                   screen.availableGeometry().intersected(frame).height() >= 40 for screen in screens):
                continue
            screen = self.screen() or QApplication.primaryScreen()
            if screen is not None:
                bounds = screen.availableGeometry()
                dock.move(bounds.left() + 20, bounds.top() + 28)

    def _pick_default_model(self):
        """「生成モデル」に、前に選んだ物を出す。まだ選んでいない人には、文章だけで作れる物を、この PC に合わせて選ぶ。"""
        from .getting_started import first_engine, video_model_blocked
        index, lent = self._chosen_model(), self._lent
        if self._lent and self._engine_of(self._lent) in TEXT_ENGINES and not video_model_blocked():
            self._lent = ""  # 選んであった物が、使えるようになった
        if index < 0 or self._lent:
            try:
                self._default_model = first_engine()
            except Exception:  # 準備の状態を読めなくても、画面は開けるようにする
                self._default_model = "turbo"
            index = self.video_mode.findData(self._default_model)
        self.video_mode.setCurrentIndex(index)
        if lent:
            self._model_changed()

    def _tell_retired_choice(self):
        """前の版で選んだ、もう使わない生成モデルを替えたことを、チャットで 1 度だけ伝える。"""
        picked = self._settings.value("video/nativeSelected")
        if picked in RETIRED and not offered(picked) and self._settings.value("video/retiredTold") != picked:
            self._settings.setValue("video/retiredTold", picked)
            self.conversation.post(replaced(_model_label(picked, "", "")))

    def watch_own_models(self):
        """この PC にあるモデルを探し終えたら、使えるようになった物を、選ぶ欄に出す。"""
        from . import own_models
        if own_models.looking():
            QTimer.singleShot(1000,self,self.watch_own_models)
            return
        self._refresh_pictures()
        if self._instruction_job is None and self._chosen_model() < 0:
            before = self.video_mode.currentData()
            self._pick_default_model()
            if self.video_mode.currentData() != before:
                self._model_changed()

    def _learned_gpu(self):
        """GPU を使えないという答えが、画面を出したあとに届いた。アプリが動画モデルを選んであったら、作れる物に替える。"""
        from .getting_started import video_model_blocked
        if not self._tab_picked and video_model_blocked():
            self.instructions.drop_default_wan()
        if (self._chosen_model() < 0 and self._instruction_job is None and self.video_mode.currentData() == self._default_model
                and (self._default_model in TEXT_MOVIES and video_model_blocked() or self._default_model == "h3" and minimax_h3.blocked())):
            self._pick_default_model()
            self._model_changed()

    def _hide_retired_models(self, _index=0):
        """もう使わない生成モデルを、一覧から外す。自分で用意したモデルを、環境変数で指定している人の物だけは残す。

        項目は消さない。前の動画の作り直しや、登録したモデルが、名前で探すため。"""
        for engine in RETIRED:
            at = self.video_mode.findData(engine)
            hide_choice(self.video_mode, at, not offered(engine))

    def _by_text(self, engine=None):
        """生成モデル engine（省くと、選んである物）に次の文を送ると、文章だけから作るか。"""
        return from_text(engine or self.video_backend()[0], self.artwork)

    def _engine_of(self, key):
        return self.video_folders.get(key,(key,))[0]

    def _choose_model(self, _index=0):
        """利用者が「生成モデル」を選んだ。"""
        self._lent = self._new_text = ""
        self._settings.setValue("video/nativeSelected",self.video_mode.currentData())
        self._model_picked = True
        self._model_changed()

    def _pick_tab_engine(self, _index=0):
        self._tab_picked = True

    def _use_drawing(self):
        """「生成モデル」を AI 作画に替える。GPU 用の準備をせずに作ると決めた人に、送るたびに同じことを聞かないため。

        資料絵の要る物を選んであった人には、選んであった物を設定に残し、資料絵を選ぶと戻す。"""
        if self.video_backend()[0] in (*GPU_ENGINES, "h3"):
            if not self._by_text():
                self._lend_model("turbo")
            else:
                self._lent = ""
                self.video_mode.setCurrentIndex(self.video_mode.findData("turbo"))
                self._settings.setValue("video/nativeSelected","turbo")
                self._model_changed()
        self._explain_engine()

    def _lend_model(self, engine):
        """最初の画面の文のために替えた作り方を、「生成モデル」にも出す。選んであった物は、設定に残す。

        出さないと、続けてチャットから送った文だけが、選んであった作り方で断られる。"""
        if self.video_mode.currentData() != engine:
            self._lent = self._lent or self.video_mode.currentData()
            self.video_mode.setCurrentIndex(self.video_mode.findData(engine))
            self._model_changed()

    def _return_model(self):
        """選んであった生成モデルに戻す。作っている間は、いまの作り方と表示が食い違うので、戻さない。"""
        if self._lent and self._instruction_job is None:
            key, self._lent = self._lent, ""
            self.video_mode.setCurrentIndex(self.video_mode.findData(key))
            self._model_changed()

    def _chosen_model(self):
        """利用者が選んだ生成モデルの、一覧での位置。まだ選んでいなければ -1。"""
        picked = self._settings.value("video/nativeSelected",os.getenv("MOVIEMAKER_VIDEO_MODE"))
        return self.video_mode.findData(picked) if offered(picked) else -1  # 前の版で選んだ、もう使わない物

    def _model_changed(self, _index=0):
        """選んだ生成モデルで要る物だけを見せ、入力の例を、そのまま送れる文にする。"""
        self._offer_text_only(False)
        engine = self.video_backend()[0]
        picture = engine not in TEXT_ENGINES
        waiting = bool(self._lent) and self._engine_of(self._lent) not in TEXT_ENGINES  # 資料絵を選ぶと、選んであった物に戻る
        self.art_button.setVisible(picture or waiting)
        self.sample_button.setVisible(picture)
        self._refresh_pictures()
        self.start_actions.set_model(self._model_name(engine))
        from .getting_started import can_draw
        needs = ("文章だけで作れます。資料絵を選ぶと、その絵から始めます。" if engine == "h3" else "資料絵が要ります。" if engine not in PICTURE_ENGINES or not can_draw()
                 else "資料絵を選ばなければ、文章から最初の絵を描いて始めます。")
        self.model_note.setText((needs if picture else "文章だけで作れます。") +
                                (cloud_view.ONLINE if engine == "h3" and minimax_cloud.quality() else
                                 "GPU が無い PC でも動きます。" if engine in ("portrait","turbo") else "NVIDIA の GPU が要ります。") +
                                (fine_choice.CAMERA_ONLY if engine == "turbo" else "") +
                                (minimax_h3.REGIONS if engine == "h3" and not minimax_cloud.quality() else "") +
                                (f"資料絵を選ぶと「{self._model_name(self._lent)}」に戻ります。" if waiting else ""))
        self.chat.input.setPlaceholderText(
            "例　夕暮れの海岸に白い波が打ち寄せる 4秒\nCtrl + Enter で送信" if not picture or engine == "h3" else
            "資料絵を選んでから、動きを書きます\n例　"+("微笑んで右を見る 4秒" if engine=="portrait" else "ゆっくり手を振る 4秒"))
        self._update_repeat()
        self._fit_chat_tools()

    def _refresh_pictures(self):
        """絵を描くモデルの欄を、この PC で選べる物に合わせる。"""
        from . import own_models
        own = own_picture.chosen()
        box = self.picture_choice
        for at in reversed(range(box.count())):
            if isinstance(box.itemData(at),str):
                box.removeItem(at)
        at = box.findData(own_picture.OWN)
        if own and at < 0:
            box.insertItem(box.findData(PICK_OWN),"",own_picture.OWN)
        elif not own and at >= 0:
            box.removeItem(at)
        box.setItemText(0,f"絵  /  {fine_choice.NAME}・{fine_choice.minutes()}")
        if own:
            box.setItemText(box.findData(own_picture.OWN),f"絵  /  {own_picture.label(own)}")
        for path in own_models.pictures()[:FOUND_PICTURES]:  # この PC で見つけた物。選ぶと、ファイルを選ぶ窓を開かずに使える
            if str(path) != own:
                box.insertItem(box.count()-1,f"この PC にあるモデル  /  {path.stem}",str(path))
        box.setItemText(box.findData(PICK_OWN),"別の手持ちのモデルを選ぶ…" if own else "手持ちのモデルを選ぶ…")
        picked = self._picture_density()
        box.setCurrentIndex(max(0,box.findData(picked)))
        box.setToolTip(f"手持ちのモデルで描きます。\n{own}\nほかの絵に戻すときは、この欄で選びます。" if picked == own_picture.OWN else
                       "1 枚の絵を描く時間の目安です。\n" +
                       "ComfyUI や Stable Diffusion web UI で使っている画像モデル（SDXL 系、SD 1.5 系）でも描けます。")
        box.setVisible(self.video_backend()[0]=="turbo")
        self._tell_pictures()

    def _choose_picture(self, _index=0):
        if self.picture_choice.currentData() == PICK_OWN:
            self._refresh_pictures()  # 選び終えるまでは、いまの絵のままにする。「やめる」でも元に戻す手間が無い
            self._pick_own_model()
            return
        if isinstance(found := self.picture_choice.currentData(),str):
            self._refresh_pictures()  # 使えない物だったときも、いまの絵のままにする
            self._use_own_model(found)
            return
        self._settings.setValue(PICTURE,self.picture_choice.currentData())
        self._refresh_pictures()

    def _tell_pictures(self):
        """「指示」タブの「作画」に、この PC で選べる絵を伝える。"""
        self.instructions.refresh_pictures(self._picture_density(),own_picture.label() if own_picture.chosen() else "")

    def _pick_own_model(self):
        """手持ちの画像モデルのファイルを選ぶ。モデルは写さず、置いてある場所のまま使う。"""
        path, _ = QFileDialog.getOpenFileName(self,"手持ちの画像モデルを選ぶ（SDXL 系、SD 1.5 系）",
                                              str(Path(own_picture.chosen()).parent) if own_picture.chosen() else "",own_picture.FILTER)
        if path:
            self._use_own_model(path)

    def _use_own_model(self, path):
        """手持ちの画像モデル path を、次の動画から使う。使えない物なら、理由を伝えて選び直してもらう。"""
        kind, reason = own_picture.examine(path)
        if not kind:
            box = self._own_box = QMessageBox(QMessageBox.Icon.Warning,"このモデルは使えません",f"「{Path(path).name}」\n{reason}",parent=self)
            again = box.addButton("別のファイルを選ぶ…",QMessageBox.ButtonRole.AcceptRole)
            box.addButton("やめる",QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(again)
            box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            box.finished.connect(lambda _code: self._pick_own_model() if box.clickedButton() is again else None)
            box.open()
            return
        own_picture.remember(path)
        self._settings.setValue(PICTURE,own_picture.OWN)
        self._refresh_pictures()
        from . import video_preflight
        slow = own_picture.SLOW[kind] if video_preflight.nvidia_absent() else ""
        self.conversation.post(f"次の動画から、手持ちのモデル「{Path(path).stem}」（{own_picture.KINDS[kind]}）で絵を描きます。{slow}\n"
                               "「絵」の欄で、いつでもほかの絵に戻せます。")

    def _picture_density(self):
        """チャットの依頼の、絵を描くモデル。手持ちのモデルを選んである間はそれ、ほかは「きれいな絵」。"""
        own = self._settings.value(PICTURE,fine_choice.FINE,type=int) == own_picture.OWN and own_picture.chosen()
        return own_picture.OWN if own else fine_choice.FINE

    def _show_model_choice(self):
        """最初の画面から、生成モデルを選ぶ欄へ行く。"""
        self._open_editor_tab(2)
        self.video_mode.setFocus()

    def _model_name(self, key):
        return " ".join(self.video_mode.itemText(self.video_mode.findData(key)).split())

    def _scenes_made(self):
        """いまの動画の場面の並び。場面に分けて作った動画でなければ空。"""
        request = getattr(self, "last_request", None)
        if request is None or not self.last_video or request.engine not in long_movie.ENGINES \
                or same_name(request.destination) != same_name(self.last_video) or not os.path.isfile(self.last_video):
            return []
        parts = long_movie.parts_of(request)
        return parts if len(parts) > 1 else []

    def open_scene_redo(self):
        if not self._scenes_made():
            self.conversation.post(f"動画が見つかりません: {Path(self.last_video).name}" if self.last_video else "作り直せる動画がありません。")
            self._update_repeat()
            return
        dialog = scene_redo.SceneRedo(self.last_request, self.last_video, self)
        if dialog.exec() and dialog.chosen:
            try:
                self.redo_scene(*dialog.chosen)
            except ValueError as exc:
                self.conversation.post(str(exc))
        dialog.deleteLater()

    def redo_scene(self, at, text=""):
        """いまの動画の at 番目の場面だけを作り直す。text は、書き直した内容。空なら、同じ内容で別の絵にする。"""
        if self.job is not None:
            raise ValueError("プレビュー・書き出しが終わってから生成してください。")
        from .chat_video import added_length
        if text and added_length(text, long_movie.LONGEST)[0] is not None:
            raise ValueError("場面だけの作り直しでは、長さは変えられません。秒数を書かずに送ってください。\n長さを変えるときは「再生成 20秒」のように、全部の長さを送ります。")
        request = long_movie.redo(self.last_request, self.last_video, at, text, self._redone.get((same_name(self.last_video), at), 0))
        if not self._handling_chat:  # 窓から頼んだとき。作れなかったら、もう一度送れる文を入力欄に出す
            self._sent_text = f"{at}場面目を作り直して {text}".strip()
            self._from_start = self._sent_text_only = False
        self.start_instruction(replace(request, destination=save_suggestion(self._settings)), listed=True, from_chat=True)
        return ""

    def _update_repeat(self):
        """「同じ依頼で生成」は、選んでいる生成モデルで作り直せる依頼があるときだけ押せるようにする。"""
        shown = self._instruction_job is None and bool(self._scenes_made())
        if shown == self.scene_button.isHidden():
            self.scene_button.setVisible(shown)
            self._fit_chat_tools()
        engine = self.video_backend()[0]
        previous = self._previous_request()
        usable = (previous is not None and not previous.reference if self._by_text(engine)
                  else self.video_draft is not None and engine in PICTURE_ENGINES)
        self.repeat_button.setEnabled(usable and self._instruction_job is None)
        self.repeat_button.setToolTip("前の依頼を、選んでいる生成モデルで、同じ条件のまま作り直します。" if usable else
                                      "選んでいる生成モデルで作り直せる依頼が、まだありません。")

    def _fit_chat_height(self):
        """低い窓では、見出しを隠して入力欄を 2 行にし、資料絵のボタンと返事が見える高さを空ける。"""
        low = self.chat.height() < 360
        self.chat.title.setVisible(not low)
        self.model_heading.setVisible(not low)
        self.chat.input.setFixedHeight(56 if low else 72)
        self.chat.layout().setSpacing(4 if low else self._chat_spacing)
        self._fit_chat_tools()

    def _toggle_details(self, shown):
        self._settings.setValue("chat/details",shown)
        self._show_editor_tab(2)
        self._show_details(shown)
        if shown:  # 低い画面では、開いた設定が欄の下に隠れるので、見える所まで送る
            QTimer.singleShot(0,lambda:self.chat_tools.ensureWidgetVisible(self.chat_details,0,0))

    def _show_details(self, shown):
        self.details_action.setChecked(shown)
        self.chat_details.setVisible(shown)
        self.details_button.setText("詳細設定を閉じる" if shown else "詳細設定を開く")
        self._fit_chat_tools()

    def _fit_chat_tools(self):
        """設定の欄を、中身より高くしない。余った高さは、返事の欄に回す。"""
        tools = self.chat_tools.widget()
        tools.layout().activate()
        low = self.model_heading.isHidden()  # 低い窓では、生成モデルと資料絵の 2 段だけを見せる
        # 部品の高さは PC の文字で変わるので、測って決める
        two = self.video_mode.sizeHint().height()+tools.layout().spacing()+self.art_button.sizeHint().height()
        offers = not all(button.isHidden() for button in (self.setup_button,self.story_button,self.scene_button))
        if low and offers:
            two = self.video_mode.sizeHint().height()  # 「まとめて準備する」の分を譲り、「送信」が欄の下に切れないようにする
        one = self.model_heading.sizeHint().height()+tools.layout().spacing()+self.video_mode.sizeHint().height()  # 見出しと生成モデル
        self.chat_tools.setMinimumHeight((two if offers else max(78,two)) if low else one)
        # 作っている間は、どの設定も選べない。低い窓では、停止のボタンに場所を譲る
        self.chat_tools.setVisible(not low or self.chat_stop.isHidden())
        self.chat_tools.setMaximumHeight(self.chat_tools.minimumHeight() if low and not self.details_action.isChecked()
                                         else tools.sizeHint().height()+24)
        if not low and self.chat.isVisible():
            self._cut_between_settings()

    def _cut_between_settings(self):
        """欄に入りきらない設定を、部品の途中ではなく、部品の間で切る。余った高さは、返事の欄に回る。"""
        self.chat.layout().activate()
        rows = self.chat_tools.widget().layout()
        items = [rows.itemAt(at) for at in range(rows.count())]
        bottoms = [item.geometry().bottom()+1 for item in items if not item.isEmpty()]
        room = self.chat_tools.height()
        if bottoms[-1] > room >= bottoms[0]:
            self.chat_tools.setMaximumHeight(max(self.chat_tools.minimumHeight(),max(bottom for bottom in bottoms if bottom <= room)))

    def _note_missing_setup(self, _index=0):
        """「指示」タブで AI の作り方を選んだときに、準備が要ることを、文を書く前に伝える。"""
        from . import getting_started
        form = self.instructions
        if form.engine.currentData() in TEXT_ENGINES:
            from .first_setup import fetch_note
            if note := fetch_note(form.engine.currentData()):
                # 途中まで・全部取得してある人に、初めから全部を取得すると伝えない
                form.explanation.setText(re.sub(r"初回は約 .*? を取得します。", note, form.explanation.text()))
        if form.engine.currentData() != "simple" and getting_started.needs_setup():
            form.explanation.setText("AI の準備が要ります（まだです）。" + form.explanation.text())
        elif form.engine.currentData() in getting_started.GPU_ENGINES and getting_started.needs_gpu_setup():
            form.explanation.setText("NVIDIA の GPU 用の準備が要ります（まだです）。" + form.explanation.text())

    def _explain_engine(self):
        """「指示」タブの作り方の説明を、いまの準備と取得の状態で書き直す。"""
        self._refresh_pictures()
        self.instructions.explain_engine()
        self._note_missing_setup()

    def _setup_changed(self):
        """準備の画面を閉じたあとに、使えるようになった物を画面へ反映する。"""
        from . import getting_started
        if self._instruction_job is None:
            self._pick_default_model()
        self._explain_engine()
        if not getting_started.needs_setup():
            self._show_setup_button(False)

    def _show_setup_button(self, shown):
        self.setup_button.setVisible(shown)
        self._fit_chat_tools()

    def _offer_text_only(self, shown, name="文章だけで作る"):
        """「文章だけで作る」と「＋ 動画を編集」を入れ替える。name は、押すと作る物がはっきりしているときのボタンの名前。"""
        self.text_button.setText(name)
        accent(self.text_button, name == DRAW)
        self.attach_button.setVisible(not shown)
        self.text_button.setVisible(shown)
        if shown:
            self._refused_text = self._sent_text
            # 返事が案内する 2 つのボタンを、欄の下に隠れたままにしない
            QTimer.singleShot(0,lambda:self.chat_tools.ensureWidgetVisible(self.text_button,0,0))

    def _text_makes_movie(self):
        """最後に送った文が、文章だけで動画にできる文か。押しても始まらないボタンを出さないために見る。"""
        from .chat_video import require_picture, variant_change, video_prompt
        if variant_change(self._sent_text) is not None:
            return False  # 前の依頼を作り直す言葉は、絵の内容ではない
        try:
            require_picture(video_prompt(self._sent_text, 10, fit=True)[1], "turbo")
        except ValueError:
            return False
        return bool(self._sent_text.strip())

    def _offer_drawing(self):
        """GPU の要る生成モデルで作れなかった文を、1 つのボタンで、AI 作画で作れるようにする。出せたら、伝える文を返す。"""
        from .getting_started import can_draw
        if not can_draw() or not self._text_makes_movie():
            return ""
        self._offer_text_only(True, DRAW)
        return f"「{DRAW}」のボタンを押すと、送った文を、GPU の要らない「文章から動画 / AI 作画」で作ります。「生成モデル」もそれに替わります。"

    def _explain_length(self, exc, engine, model_path):
        """長さの断り exc に、AI 作画で作る出口を付ける。まだ使えない生成モデルの上限に合わせて、文を書き直させない。"""
        from .getting_started import drawing_instead
        told = "秒で指定" in str(exc) and engine not in TEXT_ENGINES and drawing_instead(engine, model_path) and self._offer_drawing()
        return ValueError(f"{exc}\n{told}AI 作画で作れる長さは 1〜{long_movie.LONGEST} 秒です。" if told else str(exc))

    def _make_from_text(self):
        """入力欄の文（空なら断った文）を、文章だけで作れる生成モデルで、新しい動画にする。選んであった物は、設定に残す。
        「AI 作画で作る」と出ているときは、その名前のとおりに作り、次から同じ所で止まらないように、設定も替える。

        前の動画への直しや操作の言葉に読める文でも、作ると決めて押したので、読み替えない。"""
        if self._instruction_job is not None:
            return
        if self.text_button.text() == DRAW:
            self._use_drawing()
        else:
            self._lend_model(self._text_engine())
        self._new_text = self.chat.input.toPlainText().strip() or self._refused_text.strip()
        self.chat.input.setPlainText(self._new_text)
        self.chat.send()

    def _start_setup(self):
        """「まとめて準備する」。入力欄に戻した文を送る人には、そのまま続けて作れる窓を出す。"""
        from .first_setup import FirstSetup, Plan
        text = self.chat.input.toPlainText()
        if self._sent_text and self._start_holds_text():
            self.create_from_start()
            return
        if text.strip() and text == self._sent_text:
            self.chat.send()
            return
        dialog = self._setup_dialog = FirstSetup(self, Plan(None))  # 閉じるまで手放さない
        dialog.finished.connect(lambda _result:self._setup_changed())
        dialog.open()

    def add_native_option(self,engine,path):
        from .local_video import NAMES
        if engine not in NAMES or not path:
            return
        key = "native:"+path
        if self.video_mode.findData(key)<0:
            self.video_mode.addItem(NAMES[engine]+"  /  "+Path(path).name,key)
            self.video_mode.setItemData(self.video_mode.count()-1,path,Qt.ToolTipRole)
        self.video_folders[key] = (engine,path)

    def change_weights(self):
        if self._instruction_job:
            return
        path = QFileDialog.getExistingDirectory(self,"動画モデルを選択  ｜  model_index.json があるフォルダー")
        if path:
            self._select_native_video_folder(path)

    def _select_native_video_folder(self, path, expected_engine=None, profile=""):
        from .local_video import identify
        if self._instruction_job:
            return False
        path = str(path)
        try:
            if not profile:
                known = self._registered_managed_video(path)
                if known is not None:
                    recorded_engine, path = known
                    expected_engine = expected_engine or recorded_engine
            engine = identify(path)
            if expected_engine is not None and engine != expected_engine:
                raise ValueError("選択した取得済みモデルの種類が一致しません。")
        except ValueError as exc:
            self.conversation.post(str(exc))
            return False
        self.add_native_option(engine,path)
        if profile:
            for profile_id, setting in _MANAGED_VIDEO_PROFILES.values():
                managed = set(self._settings.value(setting, [], type=list))
                if profile == profile_id:
                    managed.add(path)
                else:
                    managed.discard(path)
                self._settings.setValue(setting, sorted(managed))
        key = "native:"+path
        self._lent = ""
        self.video_mode.setCurrentIndex(self.video_mode.findData(key))
        self._settings.setValue("video/nativeSelected",key)
        self._model_picked = True
        self._settings.setValue("video/nativeFolders",[e+"|"+p for e,p in self.video_folders.values()])
        selected = "モデルを選択しました。"+self.video_mode.currentText()
        self.conversation.post(selected)
        # 前の登録で出した設定の知らせは、選んだモデルが替わると合わなくなるので、閉じる。
        for earlier in self.findChildren(QMessageBox, "ltxSettingNote"):
            earlier.close()
        if engine == "ltx" and not self._model_profile(engine, path):
            # 利用者が登録した LTX-Video 0.9.7 は、フォルダーの名前で dev と distilled の設定を決める。
            # 取り違えると作成が始まるまで気づけないので、登録の時点で、どちらの設定で使うかを知らせる。
            from .ltx_video import registration_note
            note = registration_note(path)
            if note:
                # 会話の欄は数行しか見えず、この長さの文は切れる。全部を読める窓に出し、登録は止めない。
                box = QMessageBox(QMessageBox.Icon.Information, "LTX-Video 0.9.7 の設定", selected+"\n\n"+note,
                                  QMessageBox.StandardButton.Ok, self)
                box.setObjectName("ltxSettingNote")
                box.setTextFormat(Qt.TextFormat.PlainText)
                box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                box.open()
        return True

    def _select_from_verified_dialog(self, dialog, expected_engine, profile):
        # The worker returns the exact directory it checked, not a recomputed path.
        if dialog.exec() != dialog.DialogCode.Accepted or dialog.selected_folder is None:
            return False
        return self._select_native_video_folder(dialog.selected_folder, expected_engine, profile=profile)


    def repeat_video(self):
        if self._instruction_job or self.job:
            return
        self._sent_text = ""  # ボタンで頼んだので、入力欄に戻す文は無い
        self._handling_chat = True
        try:
            if self._by_text():
                self.repeat_text_video()
            else:
                self.retry_video()
        except (ValueError,OSError) as exc:
            self.conversation.post(str(exc))
        finally:
            self._handling_chat = False

    def retry_video(self):
        if self.job is not None:
            raise ValueError("プレビュー・書き出しが終わってから生成してください。")
        req = self.video_draft
        if req is None:
            raise ValueError("資料絵と依頼文を送ると、モデルを替えて同じ条件で生成できます。")
        engine,model_path = self.video_backend()
        if engine not in PICTURE_ENGINES:
            raise ValueError("資料絵を受け取れる動画モデルを選んでください。")
        from .chat_video import require_length, video_size
        require_length(engine,req.seconds)
        if not req.reference:  # 資料絵を選ばずに、文章から作った依頼
            return self.repeat_text_video()
        if not Path(req.reference).is_file():
            raise ValueError("前回の資料絵が見つかりません。")
        # 寸法の決まりは生成モデルごとに違うので、前の寸法を持ち越さず、選択中のモデルで資料絵から選び直す。
        new = replace(req,engine=engine,model_path=model_path,model_profile=self._model_profile(engine,model_path),fps=self._video_fps(),stabilize=self.stabilize.isChecked(),destination=save_suggestion(self._settings),
                      size=video_size(req.reference,engine))
        self.video_draft = new
        self.start_instruction(new)
        return ""

    def _previous_request(self):
        """最後に頼んだ依頼。停止や失敗で終わった物も入る。まだ無ければ None。"""
        return self._last_order or getattr(self,"last_request",None)

    def create_variant(self, previous, change):
        """前の依頼 previous の文に change を足して、選んでいる資料絵と生成モデルで作り直す。"""
        if self.job is not None:
            raise ValueError("プレビュー・書き出しが終わってから生成してください。")
        from .chat_video import variant
        if not self.artwork:
            raise ValueError("「＋ 資料絵を選ぶ」で絵を選んでから、送信し直してください。")
        engine,model_path = self.video_backend()
        new = replace(variant(previous,change,self.artwork,save_suggestion(self._settings),engine=engine,fps=self._video_fps()),
                      model_path=model_path,model_profile=self._model_profile(engine,model_path),stabilize=self.stabilize.isChecked())
        self.video_draft = new
        self.start_instruction(new)
        return ""

    def _reply_from_top(self):
        """いちばん新しい返事を、初めの行から見せる。作成履歴が出て欄の高さが決まったあとに、もう一度合わせる。"""
        QTimer.singleShot(0,lambda:QTimer.singleShot(0,self.chat.show_reply_start))

    def _picture_needed(self):
        """資料絵が無いまま、資料絵の要る生成モデルに送られたときの返事と、文章だけで作るボタンを出す。

        ファイルを選ぶ窓は開かない。文章だけで作りたい人には、なぜ絵を聞かれたのかが分からないため。"""
        from .chat_video import require_picture, video_prompt
        engine, model_path = self.video_backend()
        name = _model_label(engine, model_path, self._model_profile(engine, model_path))
        # 低い窓でも 1 行目から見えるように、短く書く。詳しいことは、2 つのボタンの説明に出る
        reason = f"作成していません。「{name}」は資料絵が要ります。\n"
        QTimer.singleShot(0,self.chat.show_reply_start)
        try:
            require_picture(video_prompt(self._sent_text, 10, fit=True)[1], engine)
        except ValueError:  # 文章だけでは作れない文なので、押しても始まらないボタンを出さない
            return reason + "「＋ 資料絵を選ぶ」で絵を選ぶか、何を映すかも書いてください（例: 猫が歩く 4秒）。"
        self._offer_text_only(True)
        text_model = "文章から動画 / " + MOVIE_NAMES.get(self._text_engine(), "AI 作画")
        return reason + f"「＋ 資料絵を選ぶ」か「文章だけで作る」（{text_model}）を押してください。"

    @staticmethod
    def _text_engine():
        """文章だけの依頼の、この PC での作り方。"""
        from .getting_started import first_engine
        return first_engine()

    def repeat_text_video(self):
        """前の依頼を、文章だけから作る選択中の生成モデルで、同じ条件（シードも同じ）のまま作り直す。"""
        if self.job is not None:
            raise ValueError("プレビュー・書き出しが終わってから生成してください。")
        previous = self._previous_request()
        if previous is None:
            raise ValueError("作り直す前の依頼がまだ無いため、まず作りたい動画の内容を書いて送信してください（例: 猫が歩く 4秒）。")
        if previous.reference:
            raise ValueError("資料絵を受け取れる動画モデルを選んでください。")
        engine,model_path = self.video_backend()
        # 前の動画の場面と、別の生成モデルやコマ数の場面を、1 本に混ぜない。前の動画が消えていれば、使える場面が無い
        if previous.engine != engine or previous.fps != self._video_fps() or previous.redo and not os.path.isfile(previous.made_from):
            previous = long_movie.settled(previous)
        # 簡易アニメの寸法、元絵、題材は、この生成モデルでは使わない。
        self.start_instruction(replace(previous,engine=engine,model_path=model_path,model_profile=self._model_profile(engine,model_path),
                                       density=self._picture_density() if engine=="turbo" else previous.density,
                                       size=previous.size if previous.engine==engine else MOVIE_SIZES.get(engine,(1280,720)),source=None,subject=None,
                                       fps=self._video_fps(),stabilize=engine!="turbo" and self.stabilize.isChecked(),
                                       destination=save_suggestion(self._settings)))
        return ""

    def _rate_changed(self):
        self._settings.setValue("video/outputRate",self.output_rate.currentData())
        self._update_rate()

    def _video_fps(self):
        engine = self.video_backend()[0]
        if engine == "turbo":
            return 24  # 「指示」タブの AI 作画と同じ値。補間を増やして、GPU の無い PC を待たせない
        if engine == "h3":
            return minimax_h3.RATE  # モデルの作るコマのまま。足りないコマを足す所で、崩れを増やさない
        native = 16 if engine in ("wan14","wan14i","wan","vace") else 24
        return self.output_rate.currentData() or native

    def _update_rate(self):
        engine = self.video_backend()[0]
        enabled = engine not in ("portrait","turbo","h3")
        self.output_rate.setEnabled(enabled)
        self.stabilize.setEnabled(enabled)
        native = 16 if engine in ("wan14","wan14i","wan","vace") else 24
        if enabled:
            output = self._video_fps()
            self.rate_note.setText(f"生成 {native} fps   →   出力 {output} fps" +
                                   ("   ·   RIFE 補間" if output>native else "   ·   補間なし"))
        elif engine == "turbo":
            self.rate_note.setText("AI 作画は 24 fps で出力します。出力設定は動画モデルで有効です。")
        elif engine == "h3":
            self.rate_note.setText("MiniMax H3 は 24 fps で出力します。出力設定は、ほかの動画モデルで有効です。")
        else:
            self.rate_note.setText("THA3 は 24 fps 固定。出力設定は動画モデルで有効です。")

    def _registered_managed_video(self, path):
        target = Path(path)
        canonical = None
        try:
            canonical = target.resolve()
        except (OSError, RuntimeError):
            pass
        for engine, (_, setting) in _MANAGED_VIDEO_PROFILES.items():
            for saved in self._settings.value(setting, [], type=list):
                if not saved:
                    continue
                known = Path(saved)
                if known == target:
                    return engine, saved
                try:
                    if canonical is not None and known.resolve() == canonical:
                        return engine, saved
                except (OSError, RuntimeError):
                    continue
        return None

    def _model_profile(self, engine, path):
        profile, setting = _MANAGED_VIDEO_PROFILES.get(engine, ("", None))
        if path and (self._text_only or self.video_mode.currentData() == engine):
            return profile  # 最初からある項目にパスが付くのは、取得済みの保存先を使うときだけ。
        return profile if setting and path in self._settings.value(setting, [], type=list) else ""

    def video_backend(self):
        if self._text_only:
            return self._text_only, _downloaded_video_folder(self._text_only)
        mode = self.video_mode.currentData()
        if mode in self.video_folders:
            return self.video_folders[mode]
        return mode, _downloaded_video_folder(mode)

    def start_tab_instruction(self, req):
        """「指示」タブの AI 動画にも、チャットの「生成モデル」と同じ決め方で読み込み元を付けて作成する。

        「生成モデル」で同じ種類のモデルを選んでいればその読み込み元、
        ほかの種類を選んでいれば取得済みの保存先を使う。
        どちらも無いときは空文字のままで、ワーカーは Hub の ID で読み込む。
        """
        profile = _MANAGED_VIDEO_PROFILES.get(req.engine)
        if profile is not None:
            engine, path = self.video_backend()
            if engine == req.engine:
                req = replace(req, model_path=path, model_profile=self._model_profile(engine, path))
            else:
                path = _downloaded_video_folder(req.engine)
                req = replace(req, model_path=path, model_profile=profile[0] if path else "")
        self.start_instruction(req)

    def choose_art(self):
        if self._instruction_job:
            return
        path,_ = QFileDialog.getOpenFileName(self,"資料絵を選ぶ",filter="画像 (*.png *.webp *.jpg *.jpeg)")
        if path:
            self.artwork, self._new_text = path, ""
            self._return_model()
            if not self.text_button.isHidden():
                self._offer_text_only(False)
                self.statusBar().showMessage("資料絵を選びました。「送信」を押すと、作成を始めます。")
            self.art_button.setText("資料絵  "+Path(path).name)
            self.chat.input.setFocus()

    def sample_idle(self):
        from .chat_video import sample
        if self._instruction_job:
            return
        if self.video_backend()[0] in TEXT_ENGINES:
            self.conversation.post("文章専用モデルを選択中です。画像対応モデルを選んでください。")
            return
        self.artwork = str(sample())
        self.art_button.setText("資料絵  "+sample().name)
        if not self.chat.input.toPlainText().strip():
            if self.video_mode.currentData()=="portrait":
                self.chat.input.setPlainText("左を見てまばたき、風45%、4秒")
            else:
                seconds = 10 if self.video_backend()[0]=="ltx" else 4
                self.chat.input.setPlainText(f"{seconds}秒。全身の待機モーション。固定カメラ。両足は地面につけたまま呼吸に合わせ肩が上下し、重心がわずかに移る。顔は正面のまま一度まばたきし、元の姿勢に戻る。")
        self.chat.send()

    def _draws_first(self, text, engine):
        """資料絵を選んでいない文 text を、文章から最初の絵を描いて、絵から作る生成モデル engine で作れるか。

        立ち絵の待機は、選んだ立ち絵を動かす物なので、描いて始めない。何を映すかの無い文と、絵を描けない PC では、今までどおり断る。"""
        from .chat_video import require_picture, video_prompt
        from .getting_started import can_draw
        if engine not in PICTURE_ENGINES or engine != "h3" and not can_draw():
            return False
        try:
            require_picture(video_prompt(text, 10, fit=True)[1], engine)
        except ValueError:
            return False
        return True

    def create_from_text(self, raw, backend):
        """資料絵を選ばずに、絵から作る生成モデルで作る。最初の絵は、作成の始めに、文章から描く。"""
        from .chat_video import DRAWN_FIRST, request_from_text, require_picture
        engine, model_path = backend
        req = request_from_text(raw, save_suggestion(self._settings), engine=engine, model_path=model_path,
                                fps=self._video_fps(), stabilize=self.stabilize.isChecked())
        if self._model_profile(engine, model_path):
            req = replace(req, model_profile=self._model_profile(engine, model_path))
        require_picture(req.prompt, engine)  # 秒数と fps の断りを先に出す
        self.video_draft = req
        self._late_notice = "" if engine == "h3" else DRAWN_FIRST
        self._start_new(req, listed=True)
        return ""

    def create_from_art(self, raw, backend=None):
        """選んでいる資料絵から作る。backend は（生成モデル, 読み込み元）で、省くと「生成モデル」で選んだ物を使う。"""
        from .chat_video import request
        prior = Path(self.last_video) if self.last_video and self.last_illustration==self.artwork else None
        if prior and not prior.with_suffix(".motion.json").exists():
            prior = None
        output = save_suggestion(self._settings)
        engine,model_path = backend or self.video_backend()
        req = request(self.artwork,raw,output,prior,engine=engine,model_path=model_path,
                      fps=self._video_fps(),stabilize=self.stabilize.isChecked())
        if req is not None and self._model_profile(engine,model_path):
            req = replace(req, model_profile=self._model_profile(engine,model_path))
        if engine in PICTURE_ENGINES:
            from .chat_video import require_picture
            require_picture(req.prompt, engine)  # 秒数と fps の断りを先に出す
            self.video_draft = req
        if req is None:
            from .story_view import StoryView
            from .chat_commands import describe
            dialog = StoryView(self)
            dialog.set_reference(self.artwork)
            dialog.brief.setPlainText(raw)
            try:
                plan = dialog.portrait(plan_only=True)
                if not plan:
                    self._return_text()
                    return "作成を開始していません。資料絵と両目の位置を確認してください。"
                req = Request(raw+"  "+describe(plan),None,plan.seconds,24,output,
                              engine="portrait",reference=self.artwork,plan=plan)
            finally:
                dialog.deleteLater()
        self._start_new(req, listed=True)
        return ""

    def chat_command(self, raw):
        self._handling_chat = True
        try:
            return self._chat_command(raw)
        finally:
            self._handling_chat = False

    def _chat_command(self, raw):
        from .chat import normalized
        from .chat_commands import (asks_change, asks_fix, asks_preview, asks_shrink, asks_stop, edit_reading, has_edit_word, lacks_words, takes_back, takes_back_all, without_generate_mark,
                                    LOOSE_EDIT_NOTICE, NEW_VIDEO_NOTICE)
        t = normalized(raw)
        self._refused = self._asking = False
        self._late_notice = ""
        self._offer_text_only(False)
        # 失敗して戻った文を少し直して送ったときも、同じ新しい動画の頼みとして扱う
        near = bool(self._new_text) and SequenceMatcher(None, raw.strip(), self._new_text, autojunk=False).ratio() >= 0.7
        fresh = near and self._by_text()
        if self._instruction_job is None:
            self._sent_text, self._from_start = raw, self._starting
            self._sent_text_only = bool(self._text_only)
            self._new_text = raw.strip() if fresh else ""
        if self._instruction_job:
            if asks_stop(raw):
                self.stop_instruction()
                return self.work_stage.text()
            raise ValueError("作成中です。停止する場合は「停止」と入力してください。")
        if fresh:
            try:
                return self._make_new_text(raw)
            except ValueError:
                self._offer_text_only(True)  # 理由が片付いたら、もう一度押せるようにする
                raise
        if self.job is not None and (takes_back(raw) or asks_stop(raw)):
            raise ValueError("プレビューか書き出しの途中です。途中では止められないので、終わるまでお待ちください。")
        if takes_back(raw) or takes_back_all(raw) or asks_stop(raw) or t in ("元に戻す","戻す"):
            # 取り消しの言い方を、新しい動画の指示にしない。編集の履歴は、編集画面を閉じると残らない。
            return ("いま作成している動画は無いので、何も変更していません。\n"
                    "前の動画を直すときは、直したい所を送ってください（例: 少し明るく）。"
                    if self.last_video else "いま作成している動画は無いので、止める物はありません。")
        if t in ("動画を追加","取り込み","動画を取り込む"):
            paths,_ = QFileDialog.getOpenFileNames(self,"動画を取り込む",picking_folder(self._settings,"material"),
                                                   "動画 (*.mp4 *.mov *.mkv *.webm *.avi *.m4v)")
            if paths:
                remember_picked(self._settings,"material",paths[0])
                self.artwork = ""
                self.art_button.setText("＋ 資料絵を選ぶ")
                # 保存済みのプロジェクトが前の動画を指したまま閉じないよう、動画が替わったら未保存にする。
                # 保存先の無いプロジェクトでは、取り込んだだけで閉じるときの確認を増やさない。
                same = bool(self.last_video) and os.path.normpath(paths[0]) == os.path.normpath(self.last_video)
                if self.project_path and not same:
                    self._dirty()
                if not same:
                    # 前の動画の資料絵を、取り込んだ動画の物として保存しない。
                    self.last_illustration = ""
                self.last_video = paths[0]
                self._show_editor_tab(2)  # 編集画面を閉じたあとに、どの動画を持っているかが見えるようにする
                try:
                    self.open_studio(paths=paths,chat=True)
                finally:
                    self.chat.refresh()
            else:
                self._start_kept = True
                self.statusBar().showMessage("動画の取り込みをやめました。")
            return ""
        parts = self._scenes_made()
        if wanted := scene_redo.asked(raw, len(parts)):
            if not parts:
                raise ValueError("いまの動画は、場面に分けて作った動画ではありません。場面だけの作り直しは、できません。\n全部を作り直すときは「再生成」と送ってください。"
                                 if self.last_video else "作り直せる動画が、まだありません。まず、作りたい動画の内容を送ってください。")
            at, text = wanted
            return self.redo_scene(at, scene_redo.told(parts[at - 1][0], text) if 1 <= at <= len(parts) else "")
        if scene_redo.unread(raw) and not edit_reading(raw):
            raise ValueError("場面の作り直しは、1 つずつ頼めます。「2場面目を作り直して」か、内容も変えるなら「2場面目を作り直して 猫が走る」のように送ってください。")
        mode,model_path = self.video_backend()
        same = t in ("同じ依頼で生成","同じ条件で生成","モデルを替えて再生成")
        default = bool(self._text_only or self._lent) or self._chosen_model() < 0 and self.video_mode.currentData() == self._default_model
        idle = bool(getattr(self,"last_illustration","") and self.last_video and Path(self.last_video).with_suffix(".motion.json").exists())
        # 生成モデルを自分で選んでいない人が、手元の動画への直しを送ったら、新しい動画を作り始めない。
        # 立ち絵の待機を選んでいるときと同じに読み、立ち絵の別案か編集画面へ進める。
        change_only = default and not same and bool(self.last_video or self.artwork) and asks_change(raw)
        # 自分で選んだ人の文も、手元の動画の中身を指した頼みなら、何分も掛かる作成を始めずに、編集画面へ進める。
        fix = not default and not same and bool(self.last_video) and asks_fix(raw)
        if change_only or fix:
            mode,model_path = "portrait",""
        if same and self._by_text(mode):
            return self.repeat_text_video()
        # 文章から作った動画の「再生成」は、下で、いまの動画の依頼をシードを替えて作り直す
        drawn = hasattr(self,"last_request") and not self.last_request.reference and not self.artwork
        draft = self.video_draft is not None and bool(self.video_draft.reference)
        if (draft and (same or t=="再生成" and not drawn)) or (same and mode in PICTURE_ENGINES):
            return self.retry_video()
        if mode in PICTURE_ENGINES and (self.artwork or not hasattr(self,"last_request") or self.last_request.reference):
            # 資料絵から作る生成モデルの「別案」「作り直し」。言葉そのものを、作る絵の依頼にしない。
            from .chat_video import variant_change
            change, previous = variant_change(raw), self._previous_request()
            if previous is not None and previous.engine not in PICTURE_ENGINES:
                # 間に資料絵を使わない依頼（文章から動画）を挟んでも、前の資料絵の依頼は作り直せる。
                last = getattr(self,"last_request",None)
                previous = last if last is not None and last.engine in PICTURE_ENGINES else previous
            if change is not None:
                # 文章だけの依頼は絵全体の説明で、選んだ資料絵と合うとは限らない。長く待つ作成を、推測で始めない。
                if previous is None or previous.engine not in PICTURE_ENGINES:
                    raise ValueError("選択中の生成モデルで作り直せる依頼がまだ無いため、"
                                     "まず資料絵の動きを書いて送信してください（例: ゆっくり手を振る 4秒）。")
                return self.create_variant(previous,change)
        reading = edit_reading(raw)
        edit = bool(reading)
        preview = asks_preview(raw)
        if (preview or t in ("編集","動画編集")) and not self.last_video:
            raise ValueError("先に動画を生成するか取り込んでください。")
        # 動画が無いまま「明るくして」とだけ送られたら、その文を絵にせず、動画の取り込みを案内する。
        nothing_to_edit = default and not self.last_video and reading == "exact"
        if (mode!="portrait" and not nothing_to_edit
                and (not self.last_video or t.startswith(("生成:","動画生成","動画を作","生成して")))):
            edit = False
        if not edit and self.job is not None:
            raise ValueError("プレビュー・書き出しが終わってから生成してください。")
        # 編集の言葉が入った文を新しい動画として作り始めるときは、前の動画の直し方を返事にする。
        # 編集のつもりの文が生成に回っても、利用者が気付いて言い直せる。新しい動画と決めて送った文には出さない。
        # 生成モデルを選んでいない人の文は、アプリが直しか新しい動画かを推測しているので、編集の言葉が無くても出す。
        chosen = t.startswith(("生成:","動画生成","動画を作","生成して","再生成","別案","作り直し"))
        notice = NEW_VIDEO_NOTICE if self.last_video and not edit and not chosen and (default or has_edit_word(t)) else ""
        notice = "\n".join(filter(None, (self._text_only_note, notice)))
        if not edit and mode in TEXT_ENGINES and not t.startswith(("再生成","別案","作り直し")):
            from .chat_video import output_fps, shaped
            content = without_generate_mark(raw)
            shape, told = shaped(content)  # 向きの言葉は、長さを読む前に除く。残すと、出来事の 1 つに数えられる
            try:
                seconds, prompt = long_movie.read(told, mode)
            except ValueError as exc:
                raise self._explain_length(exc, mode, model_path) from exc
            self._start_text(prompt, seconds, output_fps(content,self._video_fps()), marked=content != raw, shape=shape)
            return self._start_reply(notice)
        # 資料絵を使わない前回の作成は、選択中の動画モデルにかかわらず「再生成」で作り直せる。
        again = t.startswith(("再生成","別案","作り直し"))
        remake = (again and (not self.artwork or mode in TEXT_ENGINES)
                  and hasattr(self,"last_request") and not self.last_request.reference)
        if again and not edit and not remake and self._by_text(mode):
            raise ValueError("選択中の生成モデルで作り直せる依頼がまだ無いため、"
                             "まず作りたい動画の内容を書いて送信してください（例: 猫が歩く 4秒）。")
        if not edit and not remake and (self.artwork or mode!="portrait" or not self.last_video or t.startswith(("待機","表情"))):
            content = without_generate_mark(raw, mode)
            if not self.artwork and (content != raw or change_only) and not self._by_text(mode):
                # 「生成: 」は、この生成モデルで新しく作ると決めて送る印。編集画面の「生成: 」と同じに、ここで絵を選んでもらう。
                from .chat_video import require_startable
                require_startable(content, mode, self._video_fps())
                self.choose_art()
                if not self.artwork:
                    raise ValueError("資料絵を選んでから送信してください。")
            if not self.artwork:
                if self._draws_first(content, mode):
                    return self.create_from_text(content, (mode, model_path)) or self._start_reply(notice)
                raise ValueError(self._picture_needed())
            backend = {"backend":(mode,model_path)} if change_only else {}
            try:
                return self.create_from_art(content,**backend) or self._start_reply(notice)
            except ValueError as exc:
                raise self._explain_length(exc, mode, model_path) from exc
        if t.startswith(("再生成","別案","作り直し")):
            if not hasattr(self,"last_request"):
                raise ValueError(("この動画には、作り直せるだけの指示の記録がありません。" if self.last_video else "") + "まず「指示」から作成してください。")
            req = self.last_request
            change = raw.lstrip()[3:].lstrip(" ：:") if t.startswith("再生成") else raw.lstrip()[2 if t.startswith("別案") else 4:].lstrip(" ：:")
            if from_text(req.engine, req.reference):
                from .chat_video import added_length, shaped, shaped_size, variant_change
                asked = variant_change(raw) or change
                shape, unshaped = shaped(asked)
                if shape:  # 向きを変える作り直し。向きの言葉は絵の指示に足さず、前の大きさの場面を、新しい大きさの動画に混ぜない
                    asked = change = unshaped
                    req = replace(long_movie.settled(req), size=shaped_size(req.engine, shape) or MOVIE_SIZES.get(req.engine,(1280,720)))
                seconds,rest = added_length(asked, long_movie.LONGEST)
                if seconds is not None:
                    req,change = long_movie.of_length(req,seconds),rest
                if change and req.parts:
                    req = replace(req,parts=long_movie.changed_whole(req,change))
            prompt = (req.prompt.rstrip("。")+"。"+change if change else req.prompt)
            if req.engine=="simple":
                from .provider import apply_change, read_scene
                prompt = apply_change(req.prompt,change)
                if req.source:
                    self._return_text()
                    return ("元絵を使う簡易アニメは、指示を変えても同じ動画になるため、作成していません。"
                            "元絵や長さは「指示」タブで変えられます。")
                if read_scene(prompt)==read_scene(req.prompt):
                    self._return_text()
                    return ("このままでは前と同じ動画になるため、作成していません。\n"
                            "簡易アニメで変えられるのは、色（赤・青・緑・黄・ピンク・オレンジ・紫・黒・白）、"
                            "向き（左へ・右へ）、背景（昼・夕方・夜・雪・海）、形（ボール・四角）です。\n"
                            "例：「再生成 ボールを青にして左へ」")
            # 保存先は、最初の動画や資料絵の別案と同じに、重ならない名前で決める。前の動画は残る
            self.start_instruction(replace(req,density=self._picture_density() if req.engine=="turbo" else req.density,destination=save_suggestion(self._settings),
                prompt=prompt,seed=(req.seed+1)%2147483648,sample=()))
            return ""
        if not self.last_video:
            raise ValueError("「動画を追加」で素材を取り込むか、最初の依頼から作成してください。")
        if (idle and any(w in t for w in ("視線","左","右","風","微笑","まばたき","うなず","動き","正面","瞬き","笑顔","秒に"))
                and not any(w in t for w in ("字幕","カット","分割","反転"))
                and not ("テロップ" in t and edit_reading(raw) == "exact") and not lacks_words(raw) and not asks_shrink(raw)):
            from .story_view import StoryView
            from .chat import story_command
            dialog = StoryView(self)
            dialog.set_reference(self.last_illustration)
            dialog.only_idle = True  # 短編の欄とチャットの窓を重ねずに、1 つの窓で進める
            before = dialog.last_idle = Path(self.last_video)
            try:
                self.conversation.post(story_command(dialog,raw))
                def open_chat():
                    if dialog.only_idle:  # 場面を足して短編の画面になったときは、チャットの窓を重ねない
                        dialog.open_chat()
                    # AI の準備を聞く窓は、先に開いている。チャットの後ろに隠れると、答えられない。
                    for box in dialog.findChildren(QMessageBox):
                        if box.isVisible():
                            box.raise_()
                            box.activateWindow()
                QTimer.singleShot(0,open_chat)
                dialog.exec()
                # 別案を作ったときだけ、動画を替えて未保存にする（資料絵を選び直しただけのときは、動画が空になっている）。
                if dialog.last_idle and dialog.last_idle != before:
                    self.last_video = str(dialog.last_idle)
                    self._dirty()
                    self.statusBar().showMessage(f"待機の動画を保存しました: {self.last_video}")
                    self._record_idle(dialog)
            finally:
                dialog.deleteLater()
            return ""
        if preview:
            self._show_playback(self.last_video,temporary=False)
        else:
            # 一覧に無い語が残ったまま編集として読んだ文は、編集の返事のあとに、新しい動画の作り方を足す。
            note = {"note":LOOSE_EDIT_NOTICE} if reading == "loose" or fix and not reading else {}
            self.open_studio(paths=[self.last_video],chat=True,command="" if t in ("編集","動画編集") else raw,**note)
        return ""

    def _start_text(self, prompt, seconds, fps, *, marked, shape=""):
        """文章だけの依頼を、いまの生成モデルで始める。marked は、「生成: 」の印を外した文か。shape は、文に書かれた画面の向き。"""
        from .chat_video import NO_PICTURE_NOTICE, require_picture, shaped_size
        engine, model_path = self.video_backend()
        drawing = engine == "turbo"
        if shape and not prompt.strip(" \u3000、。"):
            raise ValueError(NO_PICTURE_NOTICE)  # 向きだけの文では、映す物が無い
        req = Request(prompt,None,seconds,fps,save_suggestion(self._settings),
                      size=shaped_size(engine, shape) or MOVIE_SIZES.get(engine,(1280,720)),engine=engine,model_path=model_path,
                      model_profile=self._model_profile(engine, model_path),
                      density=self._picture_density() if drawing else fine_choice.FINE,
                      stabilize=not drawing and self.stabilize.isChecked())
        require_picture(prompt, engine, marked=marked)  # 秒数と fps の断りを先に出す
        self._start_new(req, listed=True)

    def _start_new(self, req, start=None, **how):
        """新しい依頼 req に、シードを決めて始める。start は、始める関数（省くと start_instruction）。

        作成が始まらなかったとき（GPU を使えない、準備を断った）は、自分で入れた数字を、次の依頼に残す。"""
        busy = self._instruction_job is not None or self.job is not None
        given = not self.instructions._seed_spent
        if not busy:
            req = replace(req, seed=self._new_seed(req))
            if req.engine in PICTURE_ENGINES:
                self.video_draft = req
            self._recent_orders = [req, *getattr(self, "_recent_orders", ())][:8]
        (start or self.start_instruction)(req, **how)
        if not busy and given and self._instruction_job is None:
            self.instructions.give_seed(req.seed)
        return req

    def _new_seed(self, req):
        """新しい依頼 req に使うシード。途中で止まった長い動画と同じ依頼なら、そのときの数字を使う。

        場面の置き場はシードで決まる。数字を替えると、「同じ文をもう一度送る」で、できた場面から続けられない。"""
        if not self.instructions._seed_spent:  # 自分で入れた数字は、続きの作成より先に使う
            return self.instructions.take_seed()
        # 直前の依頼だけを見ると、止めたあとに別の動画を 1 本作っただけで、続きから作れなくなる
        for prior in getattr(self, "_recent_orders", ()):
            same = all(getattr(prior, name) == getattr(req, name) for name in ("prompt", "engine", "seconds", "reference", "size"))
            # 場面の置き場の名前は、fps や画質などでも変わる。前の依頼ではなく、今の依頼で使える場面があるかを見る
            if same and long_movie.kept(replace(req, seed=prior.seed)):
                return prior.seed
        return self.instructions.take_seed()

    def _make_new_text(self, raw):
        """「文章だけで作る」で決めた文を、中身を読み替えずに、新しい動画にする。

        使えない秒数と fps は、断らずに作れる値へ合わせて、返事で伝える。"""
        from .chat_commands import without_generate_mark
        from .chat_video import output_fps, shaped, video_prompt
        if self.job is not None:
            raise ValueError("プレビュー・書き出しが終わってから生成してください。")
        content = without_generate_mark(raw)
        shape, told = shaped(content)
        limit = long_movie.longest(self.video_backend()[0])
        seconds, prompt = long_movie.read(told, self.video_backend()[0], fit=True)
        notes = []
        try:
            video_prompt(long_movie.whole_length(told), limit)
        except ValueError:
            notes.append(f"作れる長さは 1〜{limit} 秒なので、{seconds} 秒にしました。")
        try:
            fps = output_fps(content, self._video_fps())
        except ValueError:
            fps = self._video_fps()
            notes.append(f"書かれた fps では出力できないので、{fps} fps にしました。")
        self._start_text(prompt, seconds, fps, marked=content != raw, shape=shape)
        return self._start_reply("\n".join(notes))

    def _start_reply(self, notice):
        """作成を頼んだあとの返事。断ったときは空にし、窓の答えを待つ間は、始まるときまで notice を取っておく。"""
        self._late_notice = notice if self._asking and not self._refused else ""
        return "" if self._refused or self._asking else notice

    def _setup_declined(self, text, from_chat=False):
        """AI の準備を始めなかった・終わらなかったときに、作成していない理由をチャットに残す。

        from_chat は、チャットから頼んだかどうか。「指示」タブで頼んだときは、書いた文と設定のある所に留める。"""
        self._late_notice = ""
        if from_chat and "止まった段" in text:
            self._show_editor_tab(2)
            self._return_text()
        elif from_chat:
            text += "\n準備なしで試すなら、「指示」タブの「簡易アニメ・元絵」で、図形の下書き動画を作れます。"
            self._show_editor_tab(2)
            self._return_text()
        self._show_setup_button(True)
        self.conversation.post(text)
        self.statusBar().showMessage(text.split("\n")[0])
        self._setup_changed()

    def _not_started(self, reason, engine, from_chat):
        """この PC やモデルの都合で始めなかった理由と、選び直せる生成モデルを、頼んだ所に出す。"""
        self._refused = True
        self._late_notice = ""
        if engine == "turbo" or "止まった段" in reason:
            text = reason  # 別の作り方は勧めない（AI 作画がその作り方で、止まったときは続きから進めばよい）
            if from_chat:
                if engine != "turbo" and (told := self._offer_drawing()):
                    text += "\n" + told
                self._show_editor_tab(2)
                self._return_text()
        elif from_chat:
            text = reason + "\n" + (self._offer_drawing() or "「生成モデル」で「文章から動画 / AI 作画」を選ぶと、文章だけで作れます。")
            if engine in PICTURE_ENGINES and not self._by_text(engine):
                text += "資料絵を動かすなら「立ち絵の待機」が使えます。"
            self._show_editor_tab(2)
            self._return_text()
        else:
            from .getting_started import can_draw
            drawing = engine in GPU_ENGINES and can_draw() and self._last_order is not None
            text = reason + (f"\n下の「{DRAW}」を押すと、同じ指示と保存先のまま、「AI 作画」で作れます。" if drawing else
                             "\n上の欄で「AI 作画」を選ぶと、文章だけで作れます。")
            self.instructions.explanation.setText(text)
            self._offer_tab_drawing(drawing)
        self.conversation.post(text)
        self.statusBar().showMessage(reason)
        self._update_repeat()

    def _consult_setup_ended(self, ready):
        if not ready:
            self._show_setup_button(True)
        self._setup_changed()

    def _start_holds_text(self):
        """最後に送った文が、最初の画面から送った物で、いまもその欄に残っているか。"""
        return self._from_start and self.start_input.toPlainText().strip() == self._sent_text.strip()

    def _offer_tab_drawing(self, shown):
        """「指示」タブの「AI 作画で作る」を、最後の依頼のために出す。"""
        self._tab_refused = self._last_order
        self.tab_draw_button.setVisible(shown)
        if shown:  # 低い画面でも、理由の文の下に隠れたままにしない
            QTimer.singleShot(0,lambda:self.instructions._scroll.ensureWidgetVisible(self.tab_draw_button,0,8))

    def _return_text(self):
        """作れなかった依頼の文を、入力欄に戻す（打ち直させない）。次の文を書き始めているときは、それを残す。

        最初の画面から送った文は、その欄に残っている。2 か所に入れると、片方が古い文のまま残るので、戻さない。"""
        if not self._start_holds_text() and not self.chat.input.toPlainText().strip():
            self.chat.input.setPlainText(self._sent_text)
            self.chat.input.moveCursor(QTextCursor.MoveOperation.End)
        self._start_not_made()

    def start_idle_request(self, request, reference):
        self._show_editor_tab(2)
        self.conversation.post(request,"user")
        self.open_idle(request,reference)

    def open_idle(self, request=None, reference=""):
        from .story_view import StoryView
        dialog = StoryView(self)
        dialog.only_idle = True
        if reference:
            dialog.set_reference(reference)
        if isinstance(request,str):
            dialog.brief.setPlainText(request)
        QTimer.singleShot(0,dialog.portrait)
        dialog.exec()
        if getattr(dialog,"last_idle",None):
            self.last_video = str(dialog.last_idle)
            self.last_illustration = dialog.reference
            self._dirty()
            self.chat.refresh()
            if self.video_backend()[0] == "portrait" or self._chosen_model() < 0 and self.video_mode.currentData() == self._default_model:
                # ほかの生成モデルを自分で選んでいる人には、この文が新しい動画の依頼になるので、勧めない
                self.conversation.post("動きを直すときは「もっと左を見て」のように送信してください。")
            self._show_editor_tab(2)  # 窓が閉じたあとに、保存先と直し方が見えるようにする
            self.statusBar().showMessage(f"待機の動画を保存しました: {self.last_video}")
            self._record_idle(dialog)
        else:
            self.statusBar().showMessage("待機の動画は作っていません。")
        dialog.deleteLater()

    def _record_idle(self, dialog):
        library.record(self._settings, {"path": self.last_video, "prompt": str(dialog.brief.toPlainText()).strip(), "engine": "portrait",
                                        "reference": str(dialog.reference or "")})

    def _make_story_instead(self):
        """作りかけの動画を止めて、同じ文で短編を開く。続けたままだと、短編の作成とメモリーを取り合う。"""
        self.stop_instruction()
        self.open_story(brief=self._story_text)

    def open_story(self, *, brief=""):
        """短編の画面を開く。brief は、制作依頼の欄に初めから入れる文。"""
        from .story_view import StoryView
        dialog = StoryView(self)
        if brief:
            dialog.begin(brief, one_cut.scenes(brief)[0])
        dialog.exec()
        dialog.deleteLater()
        library.remember_open(self._settings)

    def open_studio(self, _checked=False, *, paths=(), chat=False, command="", note=""):
        """動画編集を開く。chat は、入口のチャットから頼んだか。command は、開いてすぐ行う頼みの文。

        チャットから頼んだときは、頼みを進められると分かってから窓を開く。開いてから断ると、何もできない窓が残り、
        その上に、チャットと AI の準備の窓が重なるため。進められないときは、理由と次の 1 手を ValueError で返す。"""
        from .studio import Studio
        if chat and (lost := next((path for path in paths if not Path(path).is_file()), "")):
            raise ValueError(f"動画が見つからないため、動画編集を開いていません: {lost}\n"
                             "「動画を追加」と送信すると、動画を選び直せます。")
        dialog = Studio(self._settings, self)
        self._studios += 1
        try:
            if paths:
                dialog.add_paths(paths, initial=True)
                if [os.path.normpath(path) for path in paths] == [os.path.normpath(self.last_video or "")]:
                    dialog.scene_seconds = [seconds for _text, seconds in self._scenes_made()]
            if chat and paths and not dialog.current():
                raise ValueError("動画を読み込めないため、動画編集を開いていません。\n「動画を追加」と送信すると、別の動画を選べます。")
            if command:
                from .chat import NO_HISTORY, can_read, unreadable
                try:
                    unread = unreadable(dialog,command)
                except ValueError as exc:
                    raise ValueError(f"{NO_HISTORY}\n{self._instead()}" if str(exc) == NO_HISTORY else str(exc)) from None
                if unread:
                    if not can_read():
                        raise ValueError("直す所を読み取れなかったので、何も変更していません。\n"+self._instead()
                                         +"「相談」を押すと、言葉を読み取る AI を準備できます。")
                    note = "\n".join(filter(None,(note,"動画の直しでないときは、動画編集を閉じて、元の画面のチャットを使います。"+self._instead())))
            if chat:
                QTimer.singleShot(0,lambda:dialog.open_chat(command,note))
            dialog.exec()
        except ValueError:
            dialog.player.setSource(QUrl())  # 開かなかった画面が、動画のファイルを開いたままにしないように
            raise
        finally:
            self._studios -= 1
            dialog.deleteLater()
            library.remember_open(self._settings)

    def _instead(self):
        """動画の直しとして進められない文への、次の 1 手。いま実際に効く物だけを書く。"""
        again = "同じ依頼でもう 1 本作るときは「同じ依頼で生成」、" if self.repeat_button.isEnabled() else ""
        folder = "ファイルの場所は、「作成履歴」の「保存先を開く」で開けます。" if self._history_records else ""
        return again+"直すときは「少し明るく」のように送信してください。"+folder

    def can_generate_from_studio(self):
        """編集画面を閉じて「生成: 」の文を chat_command に渡したとき、作成の経路に進むかどうか。

        立ち絵の待機は、印の付いた文も編集画面に回すことがある。渡すと、閉じた編集画面が開き直すので、渡さない。"""
        return self._instruction_job is None and self.job is None and self.video_backend()[0] != "portrait"

    def create_from_start(self):
        """最初の画面の文を、チャットから送ったのと同じに作成へ渡す。

        文は、動画ができるまで欄に残す。断ったとき・止めたとき・失敗したときに、もう一度押すだけで作り直せるように。"""
        from .welcome import EMPTY_NOTE
        text = self.start_input.toPlainText().strip()
        if self._instruction_job is not None:
            self.statusBar().showMessage("作成中です。終わるまでお待ちください。")
            return
        if not text:
            self.start_actions.say(EMPTY_NOTE)
            self.statusBar().showMessage(self.start_actions.note.text())
            self.start_input.setFocus()
            return
        self._reset_start_note()
        self._show_editor_tab(2)
        if self.chat.input.toPlainText().strip() == text:
            self.chat.input.clear()  # 前に作れなかったときに戻した、同じ文
        self._starting, self._start_kept = True, False
        self._text_only, self._text_only_note = self._start_engine(text)
        self._start_sent = text
        try:
            accepted = self.chat.submit(text, keep=False)
        finally:
            self._starting, self._text_only, self._text_only_note = False, "", ""
            self._update_repeat()
        if self._instruction_job is not None:
            self.chat.input.setFocus()
        elif self._start_kept:
            self.start_input.setFocus()
        elif not accepted or self._refused or self.chat.input.toPlainText().strip() == text:
            self._start_not_made()
        elif not self._asking:
            self.start_input.clear()  # 動画の取り込みや編集など、作成のほかの用事が済んだ

    def _start_engine(self, text):
        """最初の画面の文を、選んである生成モデルの代わりに作る（作り方, 伝える文）。そのまま作れるときは空。

        この画面には生成モデルも資料絵も出ない。前に資料絵の要る物を選んだ人が、理由も分からず毎回断られないように、
        文章だけの作り方に替えて作る。選んである物は設定に残し、資料絵を選ぶと戻る。資料絵を選んであるときは、選んである作り方で作る。"""
        from . import getting_started
        from .chat import normalized
        engine = self.video_backend()[0]
        if normalized(text).startswith(_AGAIN):
            return "", ""  # 前の依頼を作り直す言葉は、前の依頼と、選んである作り方で読む
        name = self._model_name(self.video_mode.currentData())
        if engine not in (*TEXT_ENGINES, "h3") and not self.artwork:
            reason = f"選んである「{name}」は資料絵が要るので"
            instead = self._text_engine()
            back = "資料絵を選ぶと、選んであった作り方に戻ります。"
        elif engine in TEXT_MOVIES and self._chosen_model() >= 0 and getting_started.video_model_blocked():
            reason = f"選んである「{name}」は NVIDIA の GPU が要り、この PC では使えないので"
            instead, back = "turbo", "「生成モデル」で選び直せます。"
        else:
            return "", ""
        return instead, reason + "、文章だけで作れる作り方に替えて作ります。" + back

    def _start_not_made(self):
        """最初の画面の文で動画を作れなかったことを、その欄のすぐ下に出す。"""
        from .welcome import AGAIN_NOTE
        if self._sent_text.strip() and self.start_input.toPlainText().strip() == self._sent_text.strip():
            self.start_actions.say(AGAIN_NOTE)

    def _reset_start_note(self):
        from .chat_commands import asks_fix, edit_reading
        from .getting_started import should_show
        from .welcome import FIRST_NOTE, NOTE
        note, engine = FIRST_NOTE if should_show(self._settings) else NOTE, ""
        if hasattr(self,"video_mode"):  # 画面を組み立てている途中では、まだ作り方が無い
            engine, text = self.video_backend()[0], self.start_input.toPlainText()
            # 資料絵の要る物を選んであるときは、文章だけの作り方に替えて作るので、そちらの分け方を見せる
            made = engine if self._by_text(engine) or self.artwork else "wan14"
            # 前の動画の作り直しと直しの文には、新しい動画の長さを伝えない
            if not text.strip().startswith(_AGAIN) and not (self.last_video and len(text) <= 200 and (edit_reading(text) or asks_fix(text))):
                note = long_movie.foretold(text, made) or note
        self.start_actions.say(note + ("\n" + fine_choice.CAMERA_ONLY if engine == "turbo" else ""))

    def _focus_chat(self):
        """すぐに文を書き始められる欄へ移る。最初の画面が出ていれば、その欄に、出ていなければチャットの欄に。"""
        if self.start_actions.isVisible():
            self.start_input.setFocus()
        else:
            self._show_editor_tab(2)
            self.chat.input.setFocus()

    def _focus_prompt(self):
        from .getting_started import ai_state
        # 準備がまだの PC では、準備なしで動く簡易アニメのままにする（書いて保存先を決めたあとで止めないため）。
        if self.instructions.engine.currentData() == "simple" and ai_state()[0]:
            self.instructions.engine.setCurrentIndex(self.instructions.engine.findData("turbo"))
        self._show_editor_tab(0)
        self.instructions.prompt.setFocus()

    def _open_editor_tab(self, index):
        self._show_editor_tab(index)
        self._pin(self.editor_dock)

    def _show_editor_tab(self, index):
        self._bring(self.editor_dock)
        self.editor_dock.show()
        self.editor_dock.raise_()
        self.edit_tabs.setCurrentIndex(index)

    def _first_workspace(self):
        """初めて開いたときの配置。隠している欄にも、出したときの大きさを決めておく。"""
        waiting = set(self._waiting)
        self._reset_workspace()
        self._waiting = waiting
        for dock in waiting:
            dock.hide()

    def _history_beside_chat(self):
        """作成履歴が、制作の欄と同じ側に、タブではなく上下に並んでいるか。"""
        area = self.dockWidgetArea(self.history_dock)
        return (area == self.dockWidgetArea(self.editor_dock)
                and area in (Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea)
                and not self.history_dock.isFloating() and not self.editor_dock.isFloating()
                and self.history_dock not in self.tabifiedDockWidgets(self.editor_dock))

    def _chat_has_room(self, history, progress=False):
        """チャットの入力欄と「送信」が全部見え、返事を 3 行は読める高さがあるか。低い窓の並び（_fit_chat_height）で数える。

        history は、制作の欄の下に作成履歴を並べるか。progress は、作っている間に、上へ「進み」の欄を足すか。
        足さないときは、作り終えたあとの並びで数える。作成の始めと終わりに、履歴の場所を変えないため。"""
        chat, box = self.chat, self.chat.layout()
        margins = box.contentsMargins()
        tools = max(78, self.video_mode.sizeHint().height() + self.chat_tools.widget().layout().spacing() + self.art_button.sizeHint().height())
        reply = 3 * chat.log.fontMetrics().lineSpacing() + chat.log.height() - chat.log.viewport().height()
        # 作っている間は、選べない設定の欄の代わりに、停止のボタンが出る
        parts = (self.chat_stop.sizeHint().height() if progress else tools, reply, 56, chat.ask_button.sizeHint().height())
        room = sum(parts) + 4 * (len(parts) - 1) + margins.top() + margins.bottom()
        frame = self.editor_dock.minimumSizeHint().height() - self.edit_tabs.minimumSizeHint().height()
        need = room + self.edit_tabs.tabBar().sizeHint().height() + frame
        handle = self.style().pixelMetric(QStyle.PixelMetric.PM_DockWidgetSeparatorExtent, None, self)
        if history:
            need += self.history_dock.minimumSizeHint().height() + handle
        top, bottom = self.editor_dock.y(), self.statusBar().y()
        shown = (self.work_progress.isVisible() and not self.work_progress.isFloating()
                 and self.dockWidgetArea(self.work_progress) == Qt.DockWidgetArea.TopDockWidgetArea)
        if progress and not shown:
            need += self.work_progress.sizeHint().height() + handle
        elif shown and not progress:
            top -= self.work_progress.height() + handle  # 作っている間だけの欄なので、無い物として数える
        if self.history_dock in self.tabifiedDockWidgets(self.editor_dock):
            # 重ねている間だけ、欄の上にタブが付く。引いたままにすると、離せば入る高さでも、重なったままになる
            tabs = [bar.height() for bar in self.findChildren(QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly) if bar.isVisible()
                    and bar.geometry().bottom() < top and abs(bar.x() - self.editor_dock.x()) < bar.height()]
            top -= min(tabs, default=0)
        if (self.dockWidgetArea(self.editor_dock) == Qt.DockWidgetArea.LeftDockWidgetArea and self.timeline_dock.isVisible()
                and not self.timeline_dock.isFloating()):
            bottom = min(bottom, self.timeline_dock.y())  # 左の欄は、タイムラインの上までしか使えない
        return bottom - top >= need

    def _fit_history(self):
        """低い窓では、作成履歴を制作の欄とタブで重ねる。上下に並べると、チャットの入力欄と「送信」が隠れるため。

        高さが戻ったら、上下に戻す。利用者が自分で重ねた欄は、離さない。"""
        if self.history_dock.isHidden() or self.editor_dock.isHidden() or not self.isVisible():
            return
        if self._history_beside_chat():
            self._history_tabbed = False
            if not self._chat_has_room(True):
                self.tabifyDockWidget(self.editor_dock, self.history_dock)
                self.editor_dock.raise_()
                self._history_tabbed = True
        elif self._history_tabbed:
            if self.history_dock not in self.tabifiedDockWidgets(self.editor_dock):
                self._history_tabbed = False  # 利用者が別の所へ動かした
            elif self._chat_has_room(True):
                self._history_tabbed = False
                # 一度重ねた欄は splitDockWidget では上下に分かれないので、同じ側の下に置き直す
                area = self.dockWidgetArea(self.editor_dock)
                self.removeDockWidget(self.history_dock)
                self.addDockWidget(area, self.history_dock, Qt.Orientation.Vertical)
                self.history_dock.show()
                self._give_chat_room()

    def _fit_panels(self):
        """窓の高さに合わせて、チャットの上と下の欄を出し入れする。"""
        self._fit_clock()
        self._fit_history()
        if self._instruction_job is not None and not self.work_progress.isFloating() and self.isVisible():
            self.layout().activate()  # 履歴を置き直した分を、計算に入れる
            # さらに低い窓では「進み」の欄を出さない。同じ文は、窓のいちばん下の行にも出る
            top = self.dockWidgetArea(self.work_progress) == Qt.DockWidgetArea.TopDockWidgetArea
            self.work_progress.setVisible(not top or self.editor_dock.isHidden() or self.editor_dock.isFloating()
                                          or self._chat_has_room(self._history_beside_chat() and not self.history_dock.isHidden(), True))

    def _open_workspace(self, arrange=None):
        """メニューから配置を戻す。利用者が自分で出した欄なので、次に開いたときも出しておく。"""
        (arrange or self._reset_workspace)()
        for dock in self._work_docks:
            if not dock.isHidden():
                self._pin(dock)

    def _reset_workspace(self):
        """欄を標準の場所と大きさに戻し、全部出す。"""
        self._waiting, self._pinned = set(), set()
        self._history_tabbed = False
        toolbar = self.toolbar_order.widget
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)
        toolbar.show()
        self._set_timeline_density(False)
        # Removing also clears previous split/tab groups. Content is never rebuilt.
        for dock, _ in self._workspace_docks:
            dock.setFloating(False)
            self.removeDockWidget(dock)
        for dock, area in self._workspace_docks:
            self.addDockWidget(area, dock)
            if dock is self.history_dock:
                self.splitDockWidget(self.editor_dock, dock, Qt.Orientation.Vertical)
            dock.setVisible(dock is not self.history_dock and
                            (dock is not self.work_progress or self._instruction_job is not None))
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.resizeDocks([self.assets_dock, self.editor_dock], [210, 350], Qt.Orientation.Horizontal)
        self.resizeDocks([self.timeline_dock], [178], Qt.Orientation.Vertical)

    def _set_timeline_density(self, compact):
        self.prev.setText("←" if compact else "左へ")
        self.next.setText("→" if compact else "右へ")
        self.remove.setText("削除" if compact else "取り除く")
        self.timeline.setMinimumHeight(96 if compact else 126)
        self.timeline.setGridSize(QSize(126, 78) if compact else QSize(146, 104))
        self.timeline.setIconSize(QSize(102, 50) if compact else QSize(122, 67))
        self.timeline.doItemsLayout()

    def _compact_workspace(self):
        self._reset_workspace()
        self.assets_dock.hide()
        self._set_timeline_density(True)
        self.resizeDocks([self.editor_dock], [248], Qt.Orientation.Horizontal)
        self.resizeDocks([self.timeline_dock], [159], Qt.Orientation.Vertical)

    def eventFilter(self, obj, event):
        if obj is getattr(self, "chat", None) and event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._fit_chat_height()  # 大きさの知らせは、見える前に来ることがある。見えていない間は、設定の欄を切る所を決められない
        if obj is getattr(self, "preview", None) and event.type() == QEvent.Type.Resize:
            self.start_actions.fit(obj.size())
            if hasattr(self, "timeline"):
                self._render_preview(self.timeline.currentRow())
        if obj is getattr(self, "preview", None) and self._picture_plays():
            if event.type() == QEvent.Type.MouseMove:
                self.preview.setCursor(Qt.CursorShape.PointingHandCursor if self._over_picture(event.position())
                                       else Qt.CursorShape.ArrowCursor)
            elif event.type() == QEvent.Type.ToolTip and not self._over_picture(event.pos()):
                return True  # 絵の周りの余白は、押しても再生しない
            elif event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._picture_pressed = self._over_picture(event.position())
            elif event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                pressed, self._picture_pressed = self._picture_pressed, False
                if pressed and self._over_picture(event.position()):  # 外へずらして離したら、押すのをやめたと読む
                    self._play_file(self._created_video)
                return True
        return super().eventFilter(obj, event)

    def show_model_catalog(self, select=None):
        ModelCatalogView(self, select=select if isinstance(select, str) else None).exec()
        self._explain_engine()

    def open_log_dir(self):
        from . import debuglog
        folder = debuglog.log_dir()
        folder.mkdir(parents=True, exist_ok=True)
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def show_guide(self):
        from .getting_started import GettingStarted, SETTING
        from .model_download_view import ModelDownloadView, translator_profile
        self._settings.setValue(SETTING, True)
        guide = GettingStarted(self, open_models=self.show_model_catalog,
                               open_translator=lambda: ModelDownloadView(self, profile=translator_profile()).exec())
        guide.exec()
        self._setup_changed()
        if guide.draw:
            self._use_drawing()
        if guide.to_chat:
            self._focus_chat()  # 準備が済んだ人は、そのまま書き始められる

    def show_cloud(self):
        """MiniMax H3 のオンライン版の設定を開く。"""
        dialog = cloud_view.CloudDialog(self)
        if dialog.exec():
            self._pick_default_model()
            self._explain_engine()
            self.instructions.explain_engine()
            self.conversation.post(dialog.told)

    def show_model_location(self):
        shared = shared_hub_dir()
        primary = shared if shared else "Hugging Face の標準キャッシュ"
        detail = ("\n従来のキャッシュにあるモデルも再利用します。" if shared else "")
        box = QMessageBox(QMessageBox.Icon.Information, "モデルの保存先",
                          "生成AI（CLI）の既定保存先:\n" + primary + detail
                          + "\n\n編集・再生・MP4書き出しにモデルは不要です。"
                            "この画面からモデルの取得や生成は行いません。",
                          QMessageBox.StandardButton.Ok, self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.exec()

    def _name(self):
        name = Path(self.project_path).name if self.project_path else "無題"
        self.setWindowTitle(f"{name}{' *' if self.dirty else ''}  |  MovieMaker")

    def _dirty(self):
        # 保存先のまだ無いプロジェクトで、動画を作った・取り込んだだけのときは、未保存にしない。
        # 動画は作った場所に残っていて、閉じても失う物が無いため。
        # コマ・区間・fps の編集は必ず取り消しの履歴に残るので、履歴の有無で編集があったかを見分ける。
        if self.project_path or self._undo_stack or self._redo_stack:
            self.dirty = True
        self._name()

    _sent_text = ""  # チャットから最後に送った文
    _starting = False  # 最初の画面の文を、いまチャットへ渡している途中か
    _from_start = False  # 最後に送った文が、最初の画面から送った物か
    _refused_text = ""  # 「文章だけで作る」を出したときの、断った文
    _new_text = ""  # 「文章だけで作る」で、新しい動画と決めた文。できるまでは、送り直しても、前の動画への直しに読まない
    _start_sent = ""  # 最初の画面から最後に送った文
    _start_kept = False  # 用事を途中でやめたので、最初の画面の文を残すか
    _drew_fine = False  # いまの作成で、「きれいな絵」を描けたか
    _instruction_split = ""  # いまの作成の、場面の分け方。1 回で作るときは空
    _own_model = ""  # いまの作成で使う、手持ちのモデルの名前
    _text_only = ""  # 選んである生成モデルの代わりに、いまの文だけに使う作り方
    _text_only_note = ""  # それを伝える文
    _sent_text_only = False  # 最後に送った文に、選んである生成モデルの代わりの作り方を使ったか
    _model_picked = False  # 利用者が、アプリを開いてから「生成モデル」を選び直したか
    _tab_picked = False  # 同じく、「指示」タブの作り方を選び直したか
    _tab_refused = None  # 「指示」タブで、この PC では作れないと伝えた依頼
    _lent = ""  # 代わりの作り方を「生成モデル」に出している間の、利用者が選んであった物
    _history_tabbed = False  # 窓が低いので、作成履歴を制作の欄とタブで重ねてあるか
    _default_model = None  # 利用者がまだ選んでいないときに、アプリが選んだ生成モデル
    _from_chat = False  # 進行中の作成を、チャットから頼んだか
    _handling_chat = False  # チャットの文かボタンに、いま答えている途中か
    # チャットの「別案」などで作り直す、最後に頼んだ依頼。last_request は、作成できた物だけを持つ。
    _last_order = None
    # 開いたときに見つからなかった動画の場所と、見つからなかった資料絵の（場所, それが付いていた動画の場所）。
    # ファイルを元の場所に戻せば開き直せるよう、保存し直すときに書き戻す。
    _lost_video = ""
    _lost_art = ("", "")
    # 開いたプロジェクトにあった、この版が使わない項目。保存し直すときに、そのまま書き戻す。
    _later_items = {}

    def _project(self):
        request = getattr(self, "last_request", None)
        # 開いたときに動画が見つからなかった場合も、場所は指示の出力先か、開いたときの控えに残っている。
        video = self.last_video or (request.destination if request else "") or self._lost_video
        # 取り込んだ動画など、最後の指示で作った物でないときは指示を添えない。
        matched = request is not None and request.destination == video
        # 待機の画面で作った動画は指示を持たないので、別案を頼むのに要る資料絵の場所だけを添える。
        # 開いたときに資料絵が見つからなかった場合は、同じ動画のままのときだけ、控えの場所を書き戻す。
        art = self.last_illustration or (self._lost_art[0] if video == self._lost_art[1] else "")
        return Project(self.paths.copy(), self.fps.value(),
                       [Segment(x.seconds, x.transition) for x in self.segments],
                       video, _request_record(request) if matched else None,
                       last_illustration="" if matched else art, extra=self._later_items)

    def _may_replace(self):
        if self.job is not None or self._instruction_job is not None:
            self.statusBar().showMessage("作成・書き出しが終わるまでお待ちください。")
            return False
        if not self.dirty:
            return True
        answer = QMessageBox.question(self, "未保存の変更", "変更を保存しますか？",
                                      QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard |
                                      QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Save:
            return self.save_project()
        return answer == QMessageBox.StandardButton.Discard

    def new_project(self):
        if self._may_replace():
            self._created_preview = QPixmap()
            self._created_video = ""
            self.set_project(Project([]))

    def set_project(self, project: Project, path=""):
        self.paths = project.frame_paths.copy()
        self.segments = [Segment(x.seconds, x.transition) for x in project.segments]
        self.project_path, self.dirty = path, False
        self.fps.blockSignals(True)
        self.fps.setValue(project.fps)
        self.fps.blockSignals(False)
        self._fps_before = project.fps
        # 別のプロジェクトに切り替えたら、前の作品の取り消し履歴は使わない。
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._undo_key = None
        self._update_undo_actions()
        self._restore_video(project)
        self.refresh(0)

    def _restore_video(self, project):
        """最後に作った動画・指示・サムネイルを、開いたプロジェクトの物に替える。"""
        self._return_model()
        self.instructions.release_request()
        if self.statusBar().currentMessage() == FIELDS_REPLACED:
            self.statusBar().clearMessage()  # 欄を戻したので、この知らせは合わない
        self.last_video = ""
        self.last_illustration = ""
        self.__dict__.pop("last_request", None)
        self._last_order = None
        self._lost_video, self._lost_art = "", ("", "")
        self._later_items = dict(project.extra)
        self.video_draft = None
        self._created_preview = QPixmap()
        self._created_video = ""
        notes = []
        if project.ignored:
            notes.append((f"この版では使わない項目があります（保存しても残ります）: {', '.join(project.ignored)}", ""))
        if project.last_video:
            # os.path.isfile は、長すぎる場所のように OS が断る場合も「無い」と答える。
            if not os.path.isfile(project.last_video):
                self._lost_video = project.last_video
                notes.append(self._file_note("作成した動画が見つかりません", project.last_video))
            else:
                picture = project.last_video.lower().endswith(IMAGE_SUFFIXES)
                png = b"" if picture else first_frame_png(project.last_video)
                # 1 枚も取り出せないファイルは、動画として扱わない（ffmpeg が無く確かめられないときは通す）。
                if not picture and (png or not _ffmpeg_found()):
                    self.last_video = self._created_video = project.last_video
                    self._created_preview.loadFromData(png)
                else:
                    self._lost_video = project.last_video
                    notes.append(self._file_note("作成した動画を読み込めません", project.last_video))
            if project.last_request:
                try:
                    note = self._restore_request(_request_from_record(project.last_request, project.last_video))
                except ValueError:
                    note = ("動画の指示は読み取れませんでした。", "")
                else:
                    if self.instructions.beyond:
                        notes.append((self.instructions.beyond, ""))
                if note:
                    notes.append(note)
            elif project.last_illustration:
                if not os.path.isfile(project.last_illustration):
                    self._lost_art = (project.last_illustration, project.last_video)
                    notes.append(self._file_note("資料絵が見つかりません", project.last_illustration))
                elif _readable_picture(project.last_illustration):
                    self.last_illustration = project.last_illustration
                else:
                    self._lost_art = (project.last_illustration, project.last_video)
                    notes.append(self._file_note("資料絵を読み込めません", project.last_illustration))
        self.chat.refresh()
        self._update_repeat()
        if notes:
            # 状態の欄は 1 行なので、このあとの知らせが上書きする。書きかけを戻せることが分かるよう、並べて出す。
            if self.statusBar().currentMessage() == FIELDS_REPLACED:
                notes.append((FIELDS_REPLACED, ""))
            self._show_open_notes(notes)

    @staticmethod
    def _file_note(what, path):
        """知らせを（文, フォルダー）に分ける。知りたいファイル名を先に置き、長いフォルダーの名前で隠さないため。"""
        return f"{what}: {os.path.basename(path)}", os.path.dirname(path)

    def _show_open_notes(self, notes):
        """開いたときの知らせを出す。状態の欄は 1 行で、収まらない文を右端で切るため、収まる形にして出す。

        1 つのときは状態の欄に出し、フォルダーの名前を欄の幅に合わせて途中で省く。
        2 つ以上のときは 1 行に並べず、窓に 1 つずつ出して、状態の欄には件数を出す。
        """
        bar = self.statusBar()
        metrics = bar.fontMetrics()

        def fitted(text, folder, room):
            text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, room)
            frame = "（場所: {}）"
            left = room - metrics.horizontalAdvance(text + frame.format(""))
            # フォルダーの名前を出す余地がほとんど無いときは、文だけを出す。
            if not folder or left < 80:
                return text, ""
            return text, frame.format(metrics.elidedText(folder, Qt.TextElideMode.ElideMiddle, left))

        if len(notes) == 1:
            # 欄の右端にある、窓の大きさを変えるつまみの分を空ける。
            bar.showMessage("".join(fitted(*notes[0], max(bar.width() - 40, 400))))
            return
        bar.showMessage(f"プロジェクトを開きました。知らせが {len(notes)} 件あります。")
        lines = []
        for text, folder in notes:
            # 窓では、フォルダーを次の行に分ける。窓が画面より広がらないよう、どちらの行も幅を決めて省く。
            if text == FIELDS_REPLACED:
                # 終わりに戻し方が書いてあるので、省かずに、文ごとに行を分ける。
                lines.append("・" + text.replace("。", "。\n　", 1))
                continue
            lines.append("・" + metrics.elidedText(text, Qt.TextElideMode.ElideRight, 640))
            if folder:
                lines.append("　場所: " + metrics.elidedText(folder, Qt.TextElideMode.ElideMiddle, 640))
        box = QMessageBox(QMessageBox.Icon.Information, "プロジェクトを開いたときの知らせ", "\n".join(lines),
                          QMessageBox.StandardButton.Ok, self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        # QMessageBox は長い文を既定の幅で折り返し、ファイル名の途中で行が替わる。いちばん長い行が入る幅を確保する。
        from PySide6.QtWidgets import QSpacerItem
        widest = max(metrics.horizontalAdvance(line) for line in "\n".join(lines).split("\n"))
        box.layout().addItem(QSpacerItem(min(widest + 110, 860), 0), box.layout().rowCount(), 0,
                             1, box.layout().columnCount())
        # 開く処理を止めずに出す（残りの画面の更新を、窓を閉じるまで待たせない）。
        box.open()

    def _restore_request(self, request):
        # モデルの場所は、この PC で利用者が選んだフォルダーだけを使う（ファイルの記述だけでは読み込まない）。
        known = (request.engine, request.model_path) in self.video_folders.values()
        request = replace(request, model_path=request.model_path if known else "",
                          model_profile=self._model_profile(request.engine, request.model_path) if known else "")
        self.last_request = request
        if self.instructions.restore_request(request):
            self.statusBar().showMessage(FIELDS_REPLACED, 15000)
        # 資料絵のファイルが無い・画像として読めないときは選択に入れない。場所は指示に残るので、保存し直しても失わない。
        found = os.path.isfile(request.reference)
        art = request.reference if found and _readable_picture(request.reference) else ""
        self.last_illustration = self.artwork = art
        self.art_button.setText("資料絵  "+Path(self.artwork).name if self.artwork else "＋ 資料絵を選ぶ")
        self.video_draft = request if request.engine in PICTURE_ENGINES else None
        if art == request.reference:
            return None
        return self._file_note("資料絵を読み込めません" if found else "資料絵が見つかりません", request.reference)

    def _snapshot(self):
        return (self.paths.copy(), [Segment(x.seconds, x.transition) for x in self.segments],
                self._fps_before, self.timeline.currentRow())

    def _remember(self, key=None):
        """編集の直前に呼ぶ。同じ欄の続けての変更（数値の連続入力など）は 1 回分にまとめる。"""
        if key is not None and key == self._undo_key and not self._redo_stack:
            return
        self._undo_stack.append(self._snapshot())
        del self._undo_stack[:-100]
        self._redo_stack.clear()
        self._undo_key = key
        self._update_undo_actions()

    def _update_undo_actions(self):
        self.undo_action.setEnabled(bool(self._undo_stack))
        self.redo_action.setEnabled(bool(self._redo_stack))

    def _restore(self, snapshot):
        paths, segments, fps, row = snapshot
        self.paths = paths.copy()
        self.segments = [Segment(x.seconds, x.transition) for x in segments]
        self.fps.blockSignals(True)
        self.fps.setValue(fps)
        self.fps.blockSignals(False)
        self._fps_before = fps
        self._undo_key = None
        self._dirty()
        self.refresh(row)
        self._update_undo_actions()

    def undo(self):
        if not self._undo_stack or self.job is not None:
            return
        self._redo_stack.append(self._snapshot())
        self._restore(self._undo_stack.pop())
        self.statusBar().showMessage("元に戻しました。")

    def redo(self):
        if not self._redo_stack or self.job is not None:
            return
        self._undo_stack.append(self._snapshot())
        self._restore(self._redo_stack.pop())
        self.statusBar().showMessage("やり直しました。")

    def load_from(self, path: str):
        project = load_project(path, allow_incomplete=True)
        if project.fps > MAX_FPS or any(seg.seconds > 3600 for seg in project.segments):
            raise ValueError("この編集画面で設定できる fps または区間の長さを超えています。")
        self.set_project(project, path)
        library.remember_folder(self._settings, Path(path).absolute().parent)
        if self.last_video and not self.paths and self.editor_dock in self._waiting:
            self.edit_tabs.setCurrentWidget(self.chat)  # 動画の続きは、チャットで直す
        self._bring(self.editor_dock)

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "プロジェクトを開く", filter="MovieMaker プロジェクト (*.json)")
        if path and self._may_replace():
            try:
                self.load_from(path)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "プロジェクトを開けません", str(exc))

    def save_project_as(self, _checked=False):
        """今の保存先とは別のファイルに保存し、以後はそちらを保存先にする。"""
        return self.save_project(ask=True)

    def save_project(self, _checked=False, ask=False):
        if ask or not self.project_path:
            start = self.project_path or "無題.json"
            path, _ = QFileDialog.getSaveFileName(self, "プロジェクトを保存", start,
                                                 "MovieMaker プロジェクト (*.json)")
        else:
            path = self.project_path
        if not path:
            return False
        path = project_name(self, path, ".json")
        if not path:
            return False
        try:
            self.save_to(path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "保存できません", save_error_message(path, exc))
            return False
        return True

    def save_to(self, path):
        _atomic_project(path, self._project())
        library.remember_folder(self._settings, Path(path).absolute().parent)
        self.project_path, self.dirty = path, False
        self._name()
        self.statusBar().showMessage("プロジェクトを保存しました。")

    def choose_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "キーフレームを追加", filter="PNG 画像 (*.png)")
        if paths:
            self._import(paths)

    def choose_atelier(self):
        folder = QFileDialog.getExistingDirectory(self, "AtelIerが書き出した工程フォルダ")
        if not folder:
            return
        try:
            self._import(read_package(folder).paths())
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "AtelIerの工程を読み込めません", str(exc))

    def _import(self, paths):
        try:
            first_import = not self.paths
            self.add_frames(paths)
            if first_import and self.paths:
                self._show_editor_tab(1)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "素材を追加できません", str(exc))

    def add_frames(self, paths):
        validated = []
        for path in paths:
            path = os.path.abspath(path)
            reader = QImageReader(path, b"png")
            if not reader.canRead() or reader.size().isEmpty():
                raise ValueError(unreadable_frame_message(path))
            validated.append(path)
        if not validated:
            return
        self._remember()
        first = len(self.paths)
        for path in validated:
            if self.paths:
                self.segments.append(Segment())
            self.paths.append(path)
        self._dirty()
        self.refresh(first)
        self.statusBar().showMessage(f"{len(validated)} 枚の素材を追加しました。")

    def _thumb(self, path):
        reader = QImageReader(path, b"png")
        size = reader.size()
        if size.isEmpty():
            return QIcon()
        size.scale(QSize(145, 80), Qt.AspectRatioMode.KeepAspectRatio)
        reader.setScaledSize(size)
        return QIcon(QPixmap.fromImage(reader.read()))

    def refresh(self, row=None):
        if self.paths:
            self._bring(*self._work_docks)
        keep = self.timeline.currentRow() if row is None else row
        self._syncing = True
        self.assets.clear()
        self.timeline.clear()
        for i, path in enumerate(self.paths):
            icon = self._thumb(path)
            title = Path(path).name
            asset = QListWidgetItem(icon, title)
            asset.setToolTip(path)
            clip = QListWidgetItem(icon, f"{i + 1:02d}  {title}")
            clip.setToolTip(path)
            self.assets.addItem(asset)
            self.timeline.addItem(clip)
        self._syncing = False
        self.select(min(max(keep, 0), len(self.paths) - 1))
        self._name()

    def select(self, row):
        if self._syncing:
            return
        # 別の区間を選んだら、次の数値変更は新しい取り消し 1 回分として扱う。
        self._undo_key = None
        self._syncing = True
        self.assets.setCurrentRow(row)
        self.timeline.setCurrentRow(row)
        count = len(self.paths)
        self.prev.setEnabled(row > 0)
        self.next.setEnabled(0 <= row < count - 1)
        self.remove.setEnabled(row >= 0)
        section = self.segments[row] if 0 <= row < len(self.segments) else None
        self.transition.setEnabled(section is not None)
        self.seconds.setEnabled(section is not None and section.transition != "cut")
        if section is not None:
            self.segment_label.setText(f"{row + 1:02d}  →  {row + 2:02d}")
            self.seconds.setValue(section.seconds)
            self.transition.setCurrentIndex(self.transition.findData(section.transition))
        else:
            self.segment_label.setText("次のキーフレームがありません" if row >= 0 else "区間なし")
            self.seconds.setValue(0)
            self.transition.setCurrentIndex(-1)
        self._output_controls()
        self._update_timeline_meta()
        self._picture = QPixmap(self.paths[row]) if row >= 0 else self._created_preview
        if self._picture.isNull():
            self.metadata.clear()
        elif row < 0:
            self._name_picture()
        else:
            self.metadata.setText(f"{row + 1:02d} / {count:02d}   ·   {self._picture.width()} × {self._picture.height()}")
        self.metadata.setToolTip(self.metadata.text())
        self._render_preview(row)
        self._syncing = False

    def _picture_plays(self):
        """真ん中の絵が、できた動画の物か。素材の絵と、作成中の下書きでは、押しても何も再生しない。"""
        return bool(self._created_video) and self._picture is self._created_preview and not self._picture.isNull()

    def _over_picture(self, point):
        """真ん中の欄の中の point が、絵の上か（欄は絵より広く、周りに余白がある）。"""
        area = QRectF(QPointF(), self.preview.pixmap().deviceIndependentSize())
        area.moveCenter(QRectF(self.preview.rect()).center())
        return area.contains(QPointF(point))

    def _render_preview(self, row):
        empty = row < 0 and self._picture.isNull()
        making = empty and self._instruction_job is not None
        self.start_actions.setVisible(empty and not making)
        self.preview_title.setText("" if empty and not making else "プレビュー")
        if self._picture.isNull():
            self.preview.setPixmap(QPixmap())
            self.preview.setText("画像を読み込めません。" if row >= 0 else
                                 "動画を作成しています\n\n" + self.work_stage.text() if making else "")
        else:
            self.preview.setText("")
            self.preview.setPixmap(self._picture.scaled(self.preview.size() - QSize(14, 14),
                                                         Qt.AspectRatioMode.KeepAspectRatio,
                                                         Qt.TransformationMode.SmoothTransformation))
        # 大きな絵は、押せば動くと思われる。押せるときだけ、再生の印と、指の形と説明で伝える
        self.preview.plays = self._picture_plays()
        self.preview.update()
        if self.preview.plays:
            self.preview.setCursor(Qt.CursorShape.PointingHandCursor)
            self.preview.setToolTip("押すと再生します。")
        else:
            self.preview.unsetCursor()
            self.preview.setToolTip("")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render_preview(self.timeline.currentRow())
        QTimer.singleShot(0, self._fit_panels)  # 欄の並べ直しが済んだ高さで決める

    def change_segment(self, _value):
        row = self.timeline.currentRow()
        if not self._syncing and 0 <= row < len(self.segments) and self.transition.currentData():
            transition = self.transition.currentData()
            duration = self.segments[row].seconds if self.sender() is self.transition else self.seconds.value()
            if self.segments[row] == Segment(duration, transition):
                return
            self._remember(("segment", row, self.sender() is self.transition))
            self.segments[row] = Segment(duration, transition)
            self.seconds.setEnabled(transition != "cut")
            self._dirty()

    def _update_timeline_meta(self):
        count = len(self.paths)
        if count < 2:
            text = "PNGをあと1枚追加" if count else "PNGを2枚以上追加"
        else:
            text = f"{count} 枚  /  {len(self.segments)} 区間  /  {self.fps.value()} fps"
        self.timeline_meta.setText(text)

    def change_fps(self, _value):
        if not self._syncing:
            self._remember("fps")
            self._fps_before = self.fps.value()
            self._update_timeline_meta()
            self._dirty()

    def move_frame(self, delta):
        row = self.timeline.currentRow()
        dest = row + delta
        if row < 0 or not 0 <= dest < len(self.paths):
            return
        self._remember()
        # 区間設定は以前の編集画面と同じくタイムライン上の位置に属する。
        self.paths[row], self.paths[dest] = self.paths[dest], self.paths[row]
        self._dirty()
        self.refresh(dest)

    def remove_current(self):
        row = self.timeline.currentRow()
        if row < 0:
            return
        self._remember()
        self.paths.pop(row)
        if self.segments:
            self.segments.pop(min(row, len(self.segments) - 1))
        self._dirty()
        self.refresh(row)

    def _read_history(self):
        try:
            data = json.loads(self._settings.value("create/history", "[]", type=str))
        except (TypeError, ValueError):
            return []
        if not isinstance(data, list):
            return []
        return [x for x in data[:30] if isinstance(x, dict)
                and isinstance(x.get("path"), str) and isinstance(x.get("prompt"), str)]

    def _show_history(self, visible):
        opening = visible and self.history_dock.isHidden()
        self.history_dock.setVisible(visible)
        if visible:
            # 初めて出すときだけ、チャットの返事に高さを残す。出ている間に変えると、利用者の決めた大きさが、
            # 作成のたびに戻ってしまう。
            if opening:
                self._give_chat_room()
            self._fit_history()
            if not self._history_tabbed:
                self.history_dock.raise_()
            QTimer.singleShot(0, self._fit_panels)

    def _give_chat_room(self):
        """作成履歴が制作の欄のすぐ下にあるときは、履歴を低くして、チャットの返事に高さを回す。ほかの場所なら変えない。"""
        if self._history_beside_chat():
            self.resizeDocks([self.editor_dock, self.history_dock], [1000, 1], Qt.Orientation.Vertical)

    def _history_panel(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        self.history_list = QListWidget(objectName="creationHistory")
        self.history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.history_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.history_list.setMinimumHeight(58)
        layout.addWidget(self.history_list, 1)
        self.history_button = QPushButton("再生")
        self.history_button.clicked.connect(self.play_history)
        self.history_reuse = QPushButton("指示を再利用")
        self.history_reuse.setToolTip("選んだ動画を作ったときの、AI の指示と設定を「指示」タブに戻します。")
        self.history_reuse.clicked.connect(self._reuse_history)
        self.history_edit = QPushButton("動画編集で開く")
        self.history_edit.clicked.connect(self._edit_history)
        self.history_folder_button = QPushButton("保存先を開く")
        self.history_folder_button.clicked.connect(self.open_history_folder)
        self.history_list.currentRowChanged.connect(self._update_history_buttons)
        self.history_list.itemClicked.connect(self._take_from_history)
        self.history_list.itemActivated.connect(self._take_from_history)
        self.history_all = QPushButton("全部を見る・削除")
        self.history_all.setToolTip("ここに出るのは、新しい方の 30 本です。「作った動画」を開くと、全部を見て、名前の変更や削除ができます。")
        self.history_all.clicked.connect(self.library_action.trigger)
        # 縦に並べると、低い画面で、すぐ上のチャットの返事が読めない高さまで縮む。
        buttons = QGridLayout()
        buttons.setHorizontalSpacing(4)
        for place, button in enumerate((self.history_button, self.history_edit, self.history_all, self.history_folder_button, self.history_reuse)):
            button.setStyleSheet("padding:7px 4px;")
            buttons.addWidget(button, place // 3, place % 3)
        layout.addLayout(buttons)
        self._refresh_history()
        return widget

    def _refresh_history(self):
        self.history_list.clear()
        for entry in self._history_records:
            filename = Path(entry["path"]).name
            short = " ".join(entry["prompt"].split())[:56]
            model = _model_label(entry.get("engine",""), entry.get("model_path"), entry.get("model_profile"), entry.get("picture"))
            item = QListWidgetItem(f"{filename}  ·  {model}  {short}" if model else f"{filename}  ·  {short}")
            item.setToolTip(entry["prompt"] + "\n" + entry["path"])
            self.history_list.addItem(item)
        if self._history_records:
            self.history_list.setCurrentRow(0)
        self._update_history_buttons(self.history_list.currentRow())

    def _update_history_buttons(self, row):
        self.history_button.setEnabled(row >= 0)
        self.history_folder_button.setEnabled(row >= 0)
        self.history_edit.setEnabled(row >= 0)
        # 一覧を作り直している間は、記録より多い行が残っていることがある
        entry = self._history_records[row] if 0 <= row < len(self._history_records) else {}
        self.history_reuse.setVisible(from_text(entry.get("engine"), entry.get("reference")))

    def _use_model_of(self, entry):
        """「生成モデル」を、動画 entry を作った物に替える。同じ物に替えられたら True。

        登録したフォルダーのモデルで作った動画は、そのフォルダーを選ぶ。外してあれば、同じ種類の、取得した物にする。"""
        engine, path = entry["engine"], entry.get("model_path") or ""
        engine = "vace" if engine == "vace_cpu" else engine
        own = next((key for key, (kind, folder) in self.video_folders.items()
                    if path and kind == engine and same_name(folder) == same_name(path)), "")
        key = own if own and Path(path).is_dir() else engine
        index = self.video_mode.findData(key)
        if index < 0:
            return False
        if self.video_mode.currentData() != key or self._lent:
            self.video_mode.setCurrentIndex(index)
            self._choose_model()
        return bool(key == own or not path or entry.get("model_profile"))

    def _take_from_history(self, _item=None):
        """作成履歴で押した動画を、チャットの直しと「再生成」の対象にする。

        並べ直しで動いた選択では替えない。頼んだ覚えの無い動画が、対象になるため。"""
        row = self.history_list.currentRow()
        if row < 0 or self._instruction_job is not None or self.job is not None:
            return
        entry = self._history_records[row]
        path = entry["path"]
        if self.last_video and same_name(path) == same_name(self.last_video):
            return
        if not Path(path).is_file():
            self.statusBar().showMessage(f"ファイルが見つかりません: {path}")
            return
        picture = entry.get("reference") or ""
        picture = picture if os.path.isfile(picture) and _readable_picture(picture) else ""
        if self.artwork == self.last_illustration:  # 次の動画のために自分で選んだ資料絵は、替えない
            self.artwork = picture
            self.art_button.setText("資料絵  " + Path(picture).name if picture else "＋ 資料絵を選ぶ")
        self.last_illustration = picture
        self.last_video = self._created_video = path
        self._lost_video, self._lost_art = "", ("", "")
        self.__dict__.pop("last_request", None)
        self._last_order = None
        try:
            request = _request_from_record(entry, path)
        except ValueError:
            pass  # 簡易アニメ、立ち絵の待機、書き出した動画には、作り直せるだけの記録が無い
        else:
            known = (request.engine, request.model_path) in self.video_folders.values()  # 登録を外したモデルは、場所を引き継がない
            request = self.last_request = replace(request, model_path=request.model_path if known else "",
                                                  model_profile=self._model_profile(request.engine, request.model_path) if known else "")
            if request.engine in PICTURE_ENGINES:
                self.video_draft = request
        self._created_preview = QPixmap()
        self._created_preview.loadFromData(first_frame_png(path))
        if self.timeline.currentRow() < 0:
            self.select(-1)
        self._dirty()
        self.chat.refresh()
        self._update_repeat()
        self.statusBar().showMessage(f"「{Path(path).name}」を選びました。チャットの直しは、この動画に掛かります。")

    def reuse_request(self, entry):
        """「作った動画」の「指示を再利用」。指示を、作ったときと同じ作り方で送れる欄に戻し、伝える文を返す。"""
        engine = entry.get("engine") or "simple"
        name = _model_label(engine, entry.get("model_path"), entry.get("model_profile"))
        if engine == "simple" or engine in TEXT_ENGINES:
            same, more = True, ""
            if engine == "simple":
                dropped = self.instructions.restore_simple(entry["prompt"])
                more = f"選んであった元絵「{Path(dropped).name}」を外しました。使うときは、選び直してください。" if dropped else ""
                more += "長さと大きさは、確かめてください。"
            else:
                if engine in TEXT_MOVIES and (entry.get("model_path") and not entry.get("model_profile") or self.video_backend()[0] == engine):
                    same = self._use_model_of(entry)
                more = self.instructions.restore_ai(entry)
            self._show_editor_tab(0)
            self.instructions.prompt.setFocus()
            return (f"作ったときの指示を、「指示」の欄に戻しました。{more}" if same else
                    f"指示を戻しましたが、作ったときのモデル「{name}」が見つからないため、取得した {MOVIE_NAMES.get(engine)} で作ります。同じ動画にはなりません。{more}")
        same = self._use_model_of(entry)
        now = self._model_name(self.video_mode.currentData())
        said = f"作ったときの指示を、入力欄に戻しました。生成モデルは「{now}」です。" if same else (
            f"作ったときの指示を、入力欄に戻しました。作ったときの生成モデル「{name}」に切り替えられないため、"
            f"いまの「{now}」で作ります。同じ作り方にはなりません。")
        if self.video_backend()[0] not in TEXT_ENGINES:
            said += self.instructions.give_seed(entry.get("seed"))  # 作ったときの数字で、同じ動画を作り直せるように
            picture = entry.get("reference") or ""
            if picture and os.path.isfile(picture):
                self.artwork = picture
                self.art_button.setText("資料絵  " + Path(picture).name)
                said += f"資料絵も「{Path(picture).name}」に戻しました。"
            elif picture:
                said += f"作ったときの資料絵「{Path(picture).name}」が見つかりません。資料絵を選んでください。"
            elif not self.artwork and not self._by_text():
                said += "資料絵を選んでから、送信してください。"
        self._show_editor_tab(2)
        self.chat.input.selectAll()
        self.chat.input.insertPlainText(entry["prompt"])  # 前の文に、Ctrl + Z で戻せる
        self.chat.input.setFocus()
        self.conversation.post(said)
        return said

    def _reuse_history(self):
        row = self.history_list.currentRow()
        if row >= 0:
            told = self.instructions.restore_ai(self._history_records[row])
            if told:
                self.statusBar().showMessage(told)
            self._show_editor_tab(0)
            self.instructions.prompt.setFocus()

    def _edit_history(self):
        row = self.history_list.currentRow()
        if row >= 0:
            self.open_studio(paths=[self._history_records[row]["path"]])

    def open_history_folder(self):
        row = self.history_list.currentRow()
        if row < 0:
            return
        folder = existing_folder(Path(self._history_records[row]["path"]).parent)
        if folder is None or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.export_error("保存先のフォルダーを開けませんでした。")

    def play_history(self):
        row = self.history_list.currentRow()
        if row >= 0:
            self._play_file(self._history_records[row]["path"])

    def open_library(self, tab=0):
        """「作った動画」を開く。作っている間も開けて、続けて使えるように、1 つの窓を使い回し、ほかの画面を止めない。"""
        if self.library is None:
            from .library_view import LibraryView
            self.library = LibraryView(self)
        self.library.open(tab)

    def library_changed(self, records, moved):
        """「作った動画」での削除と名前の変更を、作成履歴と、中央の絵に反映する。moved は、前の場所と今の場所（消した物は空）。"""
        self._history_records = records[:30]
        self._settings.setValue("create/history", json.dumps(self._history_records, ensure_ascii=False))
        self._refresh_history()
        if self._created_video and str(self._created_video) in moved:
            self._created_video = moved[str(self._created_video)]
            if not self._created_video:
                if self._picture is self._created_preview:
                    self._picture = QPixmap()
                self._created_preview = QPixmap()
                self._render_preview(self.timeline.currentRow())
        if self.last_video and moved.get(str(self.last_video)):
            before, self.last_video = self.last_video, moved[str(self.last_video)]
            request = getattr(self, "last_request", None)
            if request is not None and same_name(request.destination) == same_name(before):
                self.last_request = replace(request, destination=self.last_video)  # 名前を変えても、場面を作り直せるように
            self._dirty()
        self._update_repeat()

    def forget_lost_models(self):
        """「片付け」で消したモデルを、生成モデルの選択肢から外す。残すと、選んでも作れない。"""
        for key, (_engine, path) in list(self.video_folders.items()):
            if "moviemaker-video" in Path(path).parts and not Path(path).is_dir() and key != self.video_mode.currentData():
                self.video_mode.removeItem(self.video_mode.findData(key))
                del self.video_folders[key]
                self._settings.setValue("video/nativeFolders", [e+"|"+p for e, p in self.video_folders.values()])
        self._refresh_pictures()

    def _play_file(self, path):
        if self._preview_dialog is not None:
            return
        if not Path(path).is_file():
            self.preview_error("ファイルが見つかりません: " + path)
            return
        self._show_playback(path, temporary=False)

    def _show_playback(self, path, *, temporary=True):
        entry = {} if temporary else next(
            (item for item in self._history_records if item["path"] == str(path)), {})
        picture = None
        reference = entry.get("reference")
        if isinstance(reference, str) and reference and Path(reference).is_file():
            try:
                picture = QPixmap.fromImage(load_reference(reference))
            except ValueError:
                pass  # 見比べる絵が無くても、動画は再生できる
        dialog = self._preview_dialog = Playback(path, self, temporary=temporary, reference=picture,
                                                  in_history=bool(entry), following="" if temporary or self._studios else "動画編集で開く")
        if isinstance(entry.get("warning"), str) and entry["warning"]:
            dialog.show_review_points(entry["warning"])
        dialog.finished.connect(lambda code: self._playback_closed(code, path))
        self._playing_listed = bool(entry)
        self._output_controls()
        self.statusBar().showMessage("動画プレビュー")
        dialog.open()
        if not temporary:
            dialog.player.play()  # 「再生」や絵を押した人に、もう一度押させない

    def start_instruction(self, req, *, listed=False, from_chat=None, download_ok=False):
        """req の作成を始める。listed は、頼んだ文がチャットに利用者の文としてもう並んでいるかどうか。

        from_chat は、チャットから頼んだかどうか。作れなかったときに、送った文を入力欄へ戻すのに使う。
        省くと、いまチャットに答えている途中かどうかで決める（準備のあとの続きだけは、呼ぶ側が渡す）。
        download_ok は、モデルの取得の量を伝えて、同意をもらったあとかどうか。"""
        if from_chat is None:
            from_chat = listed or self._handling_chat
        if self._instruction_job is not None or self.job is not None:
            self.statusBar().showMessage("進行中の作成・書き出しが終わるまでお待ちください。")
            return
        if req.redo and not offered(req.engine) and not (req.model_path and not req.model_profile):
            self._not_started("この動画は、もう使わない生成モデルで作った物なので、場面だけの作り直しはできません。「再生成」と送ると、今の生成モデルで、全体を作り直します。", "", from_chat)
            return
        old, req = req, in_use(req)
        if req is not old:
            self.conversation.post(replaced(*(_model_label(each.engine, "", "") for each in (old, req))))
        online = req.engine == "h3" and bool(minimax_cloud.quality())
        if online:
            req = replace(req, size=minimax_cloud.grown(req.size))
        self._last_order = req
        self.tab_draw_button.hide()
        if req.engine != "simple":
            from . import getting_started
            gpu = req.engine in getting_started.GPU_ENGINES
            reason = (getting_started.video_model_blocked() if gpu else
                      minimax_h3.blocked() if req.engine == "h3" else
                      fine_choice.unusable() if req.engine == "turbo" and req.density != own_picture.OWN else "")
            if reason:
                self._not_started(reason, req.engine, from_chat)
                return
            setup = getting_started.needs_setup() and not online
            chosen = not self._handling_chat or not (self._text_only or self._lent) and (
                self._chosen_model() >= 0 or req.engine != self._default_model)
            plan = None if download_ok else getting_started.request_plan(req, chosen=chosen)
            if setup or plan is not None and plan.items:
                # 足りない物がある。エラーで終わらせず、全部を 1 つの窓で見せ、同意をもらって入れてから、続きを作る
                def proceed():
                    # 準備が済んだので、断ったときの入口と「まだです」の文を片付け、生成モデルの初期値を決め直す。
                    self._pick_default_model()
                    self._show_setup_button(False)
                    self._explain_engine()
                    self.start_instruction(self._prepared_request(req, plan, from_chat), listed=listed, from_chat=from_chat,
                                           download_ok=True)
                    if from_chat and self._instruction_job is not None:
                        self.chat.input.setFocus()  # 窓を通らずに始まったときと同じに、すぐ次の文を書けるようにする

                def declined(text):
                    if setup:
                        self._setup_declined(text, from_chat)
                    else:
                        self._not_started(text, req.engine, from_chat)
                self._update_repeat()
                self._asking = True  # 答えを待つ間は、まだ作り始めていない
                drawing = (gpu or req.engine == "h3") and plan is not None and plan.heavy() and getting_started.can_draw()
                exits = dict(draw=lambda: self._draw_request(req, listed, from_chat),
                             draw_first=req.engine != "h3" and not (self._model_picked if from_chat else self._tab_picked),
                             draw_note="資料絵は使わず、書いた文だけで作ります。" if req.reference else "") if drawing else {}
                again = "「動画を作成…」" if not from_chat else "「動画を作る」" if self._start_holds_text() else "「送信」"
                # 文章から作る動画モデルは、GPU を使えないときに AI 作画で作るので、作れないとは伝えない
                self._setup_offer = getting_started.offer_setup(self, proceed, declined, plan=plan, again=again,
                                                                gpu=(setup or plan.setup) and gpu and req.engine not in TEXT_MOVIES, **exits)
                return
        # 準備や取得の窓で同意をもらった依頼には、窓を 2 つ続けて出さず、入れ終わったあとに止めもしない
        if req.engine == "turbo" and not download_ok and not self._camera_is_fine and self._can_move(req):
            self._ask_motion(req, listed, from_chat)
            return
        agreed, budget = cloud_view.budget_for(self, req.engine, long_movie.made_lengths(req))
        if not agreed:
            self._not_started(cloud_view.LEFT, req.engine, from_chat)
            return
        self._instruction_result = ("", "", False)
        self._from_chat = from_chat
        if from_chat and self._from_start and self._sent_text_only and from_text(req.engine, req.reference):
            self._lend_model(req.engine)
        if notice := getattr(self,"_late_notice",""):
            self._late_notice = ""
            self.conversation.post(notice)
        self._show_editor_tab(2)
        # チャットから送った文は、もう利用者の文として並んでいる。依頼の文は、そこから「生成: 」の印や秒数を
        # 外した物なので、同じ頼みを 2 つ並べない。チャットを通らない依頼（「指示」タブ）は、ここで並べる。
        if not listed and req.engine!="portrait":
            self.conversation.post(req.prompt,"user")
        self._own_model = own_picture.label() if req.engine == "turbo" and req.density == own_picture.OWN else ""
        model = _model_label(req.engine, req.model_path, req.model_profile, self._own_model or "fine")
        self._drew_fine = False
        note = self._action_note(req) if req.engine == "turbo" else ""
        split = self._instruction_split = long_movie.plan_note(req)
        if split and not self._own_model and req.engine == "turbo":
            split += f"\n絵を描く時間は、全部で{fine_choice.minutes(sum(map(int, long_movie.work(req))))}が目安です。"
        several = "" if split else one_cut.note(req.prompt, req.engine, req.seconds) if from_text(req.engine, req.reference) else ""
        self._story_text = req.prompt if several else ""
        self.story_button.setVisible(bool(several))
        from .chat_video import shape_text
        shape = shape_text(req.size) if isinstance(req.size, tuple) and len(req.size) == 2 else ""
        started = "  ".join(filter(None, ("作成中", model, f"{req.seconds}秒", shape, f"シード {req.seed}")))
        self.conversation.post("\n".join(filter(None, (started, note, split, several))))
        self._instruction_job = InstructionJob(req, self)
        self._instruction_job.budget = budget
        if req.engine in ("wan14","wan14i","wan","vace","wan22","ltx"):
            native = 16 if req.engine in ("wan14","wan14i","wan","vace") else 24
            mode = "（RIFEで中間フレームを生成）" if req.fps>native else ""
            self.conversation.post(f"モデル生成 {native} fps → 出力 {req.fps} fps・{req.seconds*req.fps} 枚"+mode)
            from .chat_video import shrink_notice
            notice = shrink_notice(req)
            if notice:
                self.conversation.post(notice)
        self._idle_warning = ""
        self._instruction_job.stage.connect(self._instruction_stage)
        self._instruction_job.poster.connect(self._instruction_poster)
        self._instruction_job.draft.connect(self._instruction_draft)
        self._instruction_job.outcome.connect(self._instruction_outcome)
        self._instruction_job.finished.connect(self._instruction_finished)
        self.output_rate.setEnabled(False)
        self.stabilize.setEnabled(False)
        self.video_mode.setEnabled(False)
        self.picture_choice.setEnabled(False)
        self._update_repeat()
        self.chat_stop.show()
        self._fit_chat_tools()
        self.instructions.set_busy(True)
        self._output_controls()
        self.work_stage.setText("始めています…")
        self._progress_begin(req)
        self._pace = None
        self._work_began = time.monotonic()
        self._work_timer.start()
        self._tell_time()
        self._render_preview(self.timeline.currentRow())
        self._name_picture()
        self.statusBar().showMessage(self.work_stage.text())
        self.work_progress.show()
        self._fit_panels()
        QTimer.singleShot(0, self._fit_panels)  # いま出した欄の場所が決まってから、もう一度合わせる
        self._offer_text_only(False)
        self._instruction_job.start()

    def _can_move(self, req):
        """動作を頼む指示で、動作まで動かす動画モデルを、この PC で使えそうか。"""
        note = self._action_note(req)
        return bool(note) and note != fine_choice.action_note(req.prompt, False)

    def _ask_motion(self, req, listed, from_chat):
        """何分も待ってから、頼んだ動作の無い動画を見せないように、始める前に作り方を選んでもらう。

        「カメラだけで作る」を選んだら、アプリを閉じるまで聞かない。"""
        from .getting_started import mover
        name = MOVIE_NAMES[mover()]
        box = self._motion_box = QMessageBox(
            QMessageBox.Icon.Question, "動作を頼む指示です",
            "いまの生成モデル「AI 作画」では、" + fine_choice.CAMERA_ONLY + f"\n\n「{name}」なら、動作まで動かして作ります。"
            "準備や取得が残っていれば、大きさを見せてから始めます。", parent=self)
        move = box.addButton(f"{name} で作る", QMessageBox.ButtonRole.AcceptRole)
        still = box.addButton("カメラだけで作る", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("やめる", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(move)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._asking = True

        def answered(_code):
            picked, self._motion_box = box.clickedButton(), None
            if picked is move:
                self._move_request(req, listed, from_chat)
            elif picked is still:
                self._camera_is_fine = True
                self.start_instruction(req, listed=listed, from_chat=from_chat)
            else:
                self._late_notice = ""
                if from_chat:
                    self._show_editor_tab(2)
                    self._return_text()
                self.conversation.post("作成していません。")
                self._update_repeat()
        box.finished.connect(answered)
        box.open()

    def _move_request(self, req, listed, from_chat):
        """AI 作画への依頼 req を、動作まで動かす動画モデルで作る。文と保存先は変えない。"""
        from .getting_started import mover
        engine = mover()
        path = _downloaded_video_folder(engine)
        new = replace(long_movie.settled(req), engine=engine, model_path=path, model_profile=_MANAGED_VIDEO_PROFILES[engine][0] if path else "",
                      size=MOVIE_SIZES[engine], density=fine_choice.FINE, stabilize=engine != "h3" and self.stabilize.isChecked())
        if from_chat:
            from .chat_video import output_fps
            self._lent = ""
            self.video_mode.setCurrentIndex(self.video_mode.findData(engine))
            self._settings.setValue("video/nativeSelected",engine)
            self._model_changed()
            self._explain_engine()
            new = replace(new, fps=output_fps(req.prompt, self._video_fps()))
        else:
            self.instructions.engine.setCurrentIndex(self.instructions.engine.findData(engine))
        self.start_instruction(new, listed=listed, from_chat=from_chat)

    def _action_note(self, req):
        """動作を頼む指示を、カメラだけが動く作り方で作るときの案内。"""
        from . import video_preflight
        from .getting_started import video_model_blocked
        note = fine_choice.action_note(req.prompt, False)
        return note and fine_choice.action_note(req.prompt, not video_preflight.nvidia_absent() and not video_model_blocked())

    def _draw_request(self, req, listed=False, from_chat=True, *, download_ok=None):
        """GPU の要る生成モデルへの依頼 req を、GPU 用の準備をせずに、AI 作画で作る。文、長さ、保存先は変えない。

        download_ok は、AI 作画のモデルの大きさを、もう見せてあるか。省くと、チャットの依頼なら見せてあるとみなす。"""
        self._camera_is_fine = True  # AI 作画を選んだ人に、動画モデルで作るかを聞き直さない
        new = replace(long_movie.settled(req), engine="turbo", model_path="", model_profile="", stabilize=False, reference=None, plan=None)
        if from_chat:
            from .chat_video import output_fps
            new = replace(new, size=(1280,720), fps=output_fps(req.prompt, 24), density=self._picture_density())
            self._use_drawing()
            told = "「生成モデル」も AI 作画に替えました。ほかの生成モデルは、いつでも選び直せます。"
        else:
            self.instructions.engine.setCurrentIndex(self.instructions.engine.findData("turbo"))
            told = ""
        self._show_setup_button(False)
        self.conversation.post("「文章から動画 / AI 作画」で作ります。" + told)
        self.start_instruction(new, listed=listed, from_chat=from_chat, download_ok=from_chat if download_ok is None else download_ok)
        if from_chat and self._instruction_job is not None:
            self.chat.input.setFocus()

    def _draw_tab_request(self):
        """「指示」タブの「AI 作画で作る」。要るモデルがまだなら、大きさを見せて聞いてから作る。"""
        req = self._tab_refused
        if req is not None and self._instruction_job is None:
            self._draw_request(req, from_chat=False)

    def _prepared_request(self, req, plan, from_chat=True):
        """準備のあとに作る依頼。準備の結果で作り方が替わったときは、その作り方の寸法と fps にして、替えたことを伝える。

        fps は、文に書いた値と、「指示」タブで決めた値を変えない。"""
        engine = plan.engine if plan is not None and req.engine != "h3" and plan.engine in TEXT_ENGINES else req.engine
        changed = engine != req.engine
        if changed:
            drawing = engine == "turbo"
            # 前の動画と大きさやコマ数の違う場面は、変換せずにはつなげないので、全部を作る
            req = replace(long_movie.settled(req), engine=engine, model_path="", model_profile="", size=MOVIE_SIZES.get(engine,(1280,720)),
                          stabilize=not drawing and self.stabilize.isChecked())
            if from_chat:
                from .chat_video import output_fps
                req = replace(req, fps=output_fps(req.prompt, 24 if drawing else self.output_rate.currentData() or 16),
                              density=self._picture_density() if drawing else req.density)
            if self._chosen_model() >= 0 and drawing and self.video_backend()[0] in TEXT_MOVIES:
                self._settings.setValue("video/nativeSelected","turbo")  # 選んでいた物は、この PC では使えない
                self._pick_default_model()
        if changed or plan is not None and plan.asked in TEXT_MOVIES and engine == "turbo":
            reason = ("NVIDIA の GPU を使えなかったため、" if engine == "turbo" else "NVIDIA の GPU を使えるので、")
            self.conversation.post(reason + "「文章から動画 / " + MOVIE_NAMES.get(engine, "AI 作画") + "」で作ります。"
                                   + (plan.gpu_note if plan is not None and engine == "turbo" else ""))
        if not req.model_path and engine in _MANAGED_VIDEO_PROFILES:
            path = _downloaded_video_folder(engine)
            req = replace(req, model_path=path, model_profile=_MANAGED_VIDEO_PROFILES[engine][0] if path else "")
        return req

    def _instruction_stage(self, title, detail):
        if title == "要確認":
            self._idle_warning = detail
        if title == DREW_SMALL:
            self.conversation.post(detail)
        if title == fine_choice.NAME and detail == fine_choice.DONE:
            self._drew_fine = True
        share = self._share.tell(title, detail)
        self.work_bar.setValue(share)
        self.chat_stop.setText(f"{STOP_MAKING}（全体 {share}%）")
        self.work_stage.setText(f"全体 {share}%　{title}：{detail}" + self._time_left(title, detail))
        self.statusBar().showMessage(self.work_stage.text())
        if self._picture.isNull():
            self._render_preview(self.timeline.currentRow())

    def _progress_begin(self, req=None):
        """全体の割合を、0 から数え直す。req があれば、場面ごとにかかる時間の違いを割合に入れる。"""
        self._share = Share(long_movie.work(req) if req else ())
        self.work_bar.setValue(0)
        self.chat_stop.setText(f"{STOP_MAKING}（全体 0%）")

    def _progress_end(self):
        self.chat_stop.setText(STOP_MAKING)

    def _time_left(self, title, detail):
        """「6 / 30 ステップ」や「6 / 50」のように数えられる段の、残り時間の目安。まだ当てにならない間は空。

        最初の 1 つを数え始めにする。モデルを読み込む時間を、1 つにかかる時間に混ぜないため。"""
        found = re.fullmatch(r"(\d+) / (\d+)(?: 枚| ステップ)?", str(detail))
        if not found:
            return ""
        at, count = map(int, found.groups())
        if self._pace is None or self._pace[0] != title or at <= self._pace[1]:
            self._pace = title, at, time.monotonic()
            return ""
        _, first, began = self._pace
        spent = time.monotonic() - began
        if spent <= 10:
            return ""
        from .first_setup import rest_text
        # 番号を、1 つを始めるときに出す段と、終えたときに出す段がある。短く言いすぎないように、始めたときとして数える
        return "　この段の残り時間の目安　" + rest_text(spent / (at - first) * (count - at + 1))

    def _tell_time(self):
        spent = int(time.monotonic() - self._work_began)
        self._spent = f"{spent // 60} 分 {spent % 60} 秒"
        self._fit_clock()

    def _fit_clock(self, _message=""):
        """かかった時間を、下の行の知らせに重ねない。狭ければ時間だけにし、それも入らなければ、知らせを優先して隠す。"""
        if not self._work_timer.isActive():
            return
        bar, clock = self.statusBar(), self.work_clock
        room = bar.width() - 24 - bar.fontMetrics().horizontalAdvance(bar.currentMessage())
        for text in ("作成を始めてから　" + self._spent, self._spent):
            clock.setText(text)
            if clock.sizeHint().width() + 12 <= room:
                clock.show()
                return
        clock.hide()

    def _name_picture(self):
        """真ん中の絵が、いま作っている動画の物か、前の動画の物かを、右上に書く。"""
        if self.timeline.currentRow() < 0 and not self._picture.isNull():
            self.metadata.setText("前に作成した動画（次を作成中）" if self._instruction_job is not None else "作成した動画のサムネイル")
            self.metadata.setToolTip(self.metadata.text())

    def stop_instruction(self):
        if self._instruction_job is not None:
            accepted = self._instruction_job.stop()
            self.instructions.stop_button.setEnabled(False)
            if accepted:
                self._instruction_stage("停止待ち", "処理の区切りで停止します。")
            else:
                self._instruction_stage("保存確定", "ここからは中止できません。")

    def _instruction_draft(self, image):
        if self.timeline.currentRow() < 0 and not image.isNull():
            self._picture = QPixmap.fromImage(image)
            self.metadata.setText("生成中の映像")
            self.metadata.setToolTip("生成途中の画像です。保存前に停止できます。")
            self._render_preview(-1)

    def _instruction_poster(self, poster):
        self._created_preview = QPixmap.fromImage(poster)
        if self.timeline.currentRow() < 0:
            self.select(-1)

    def _instruction_outcome(self, path, error, stopped):
        self._instruction_result = (path, error, stopped)

    def _plays_when_made(self, req):
        """できた動画を、その場で再生するか。

        「指示」タブの AI 作画は再生しない。配布物の検査（full_check）が、できた動画を続けて編集画面で開くため。
        再生しないときは、見る方法を返事に書く。"""
        return req.engine != "turbo" or self._from_chat

    def _next_step(self, req):
        """作成が終わったときの案内。その方式で実際に効く操作だけを書く。"""
        if not self._plays_when_made(req):
            # 「指示」タブから作った人なので、次の動画の作り方は書かずに、見る方法を読める長さにする
            return "「作成履歴」の「再生」で見られます。" + self._how_to_go_on(req, following=False)
        return self._how_to_go_on(req)

    def _how_to_go_on(self, req, following=True):
        if req.engine=="portrait":
            return "作り直すときは変更点を送信、仕上げは「動画編集で開く」です。"
        if req.reference and len(long_movie.parts_of(req)) > 1:
            return "「2場面目を作り直して」でその場面から作り直し、「動画編集で開く」で仕上げます。"
        if req.reference:
            return "作り直すときは指示の全文を送信、仕上げは「動画編集で開く」です。"
        new = ("次の動画は、そのまま指示を送信します。" if self._by_text()
               else "次の動画は「指示」タブです。") if following else ""
        if req.engine=="simple" and req.source:
            return "仕上げは「動画編集で開く」です。"+new
        if len(long_movie.parts_of(req)) > 1:
            # 前の場面の終わりから続けて作った動画は、1 つを替えると、その後ろも合わなくなる
            redo = "その場面から" if long_movie.goes_on(req) else "その場面だけを"
            return f"「少し明るく」で直し、「2場面目を作り直して」で{redo}作り直し、「動画編集で開く」で仕上げます。"+new
        change = self._change_example(req)
        again = f"「再生成 {change}」で作り直し、" if change else ""
        return f"「少し明るく」で直し、{again}「動画編集で開く」で仕上げます。"+new

    @staticmethod
    def _change_example(req):
        """作り直しの例にする変更。もう依頼に入っている物は、同じ動画や重なった文になるので、例にしない。"""
        from .provider import apply_change, read_scene
        for word, change in (("夜","夜にして"),("雪","雪にして"),("夕","夕方にして"),("海","海にして")):
            if word not in req.prompt and (req.engine != "simple"
                    or read_scene(apply_change(req.prompt,change)) != read_scene(req.prompt)):
                return change
        return ""

    def _instruction_finished(self):
        job, self._instruction_job = self._instruction_job, None
        self._work_timer.stop()
        self.work_clock.hide()
        self._name_picture()
        self._explain_engine()  # 作成の中で取得したモデルの分を、「指示」タブの説明に反映する
        prompt = job.request.prompt
        job.deleteLater()
        self.video_mode.setEnabled(True)
        self.picture_choice.setEnabled(True)
        self._refresh_pictures()  # 描いた時間から、目安を出し直す
        self._update_rate()
        self.chat_stop.hide()
        self._progress_end()
        self._fit_chat_tools()
        if (self._instruction_result[1] or self._instruction_result[2]) and self._from_chat:
            self._return_text()  # 失敗したときも、止めたときも、打ち直させない
        self.instructions.set_busy(False)
        self._output_controls()
        self.work_progress.hide()
        path, error, stopped = self._instruction_result
        if not stopped:
            from .getting_started import call_attention
            call_attention(self)
        if path and not (error or stopped):
            self.last_video = self._created_video = path
            self._new_text = ""
            self.last_request = long_movie.settled(job.request)
            if job.request.redo:
                key = same_name(job.request.made_from), job.request.redo
                self._redone[key] = self._redone.get(key, 0) + 1
                # 「同じ依頼で生成」で、できたばかりの動画と同じ物を、もう 1 つ作らせない
                self._last_order = self.last_request
                if job.request.engine in PICTURE_ENGINES:
                    self.video_draft = self.last_request
            self._dirty()
            self.last_illustration = job.request.reference
            self.artwork = job.request.reference
            self.art_button.setText("資料絵  "+Path(self.artwork).name if self.artwork else "＋ 資料絵を選ぶ")
            if self._idle_warning:
                self.conversation.post("試写用に保存しました  "+Path(path).name+"\n"+self._idle_warning)
            else:
                self.conversation.post("作成しました  "+Path(path).name+"\n"+self._next_step(job.request))
            moved = getattr(job, "moved", "")
            if moved and isinstance(moved, str):
                self.conversation.post(moved)
        else:
            self.conversation.post(error or "作成を停止しました。" + (long_movie.STOPPED if self._instruction_split and long_movie.kept(job.request) else ""))
        if (error or stopped) and self.timeline.currentRow() < 0:
            self.select(-1)
        if stopped:
            self._start_not_made()
        if (error or stopped) and self._from_chat and self._start_holds_text() and self.start_actions.isHidden() \
                and not self.chat.input.toPlainText().strip():
            self.chat.input.setPlainText(self._sent_text)  # 作っている間に素材を足して、最初の画面が出なくなった
        elif (error or stopped) and self._from_chat and self._start_holds_text() and self.start_actions.isVisible() \
                and not self.chat.input.toPlainText().strip():
            self.start_input.setFocus()  # 残した文のある欄から、そのまま送り直せるように
        if stopped:
            self.statusBar().showMessage("作成を停止しました。既存ファイルは変更していません。")
        elif error:
            self.statusBar().showMessage("動画を作成できませんでした。")
            self._creation_failed(job.request, error)
        elif path:
            from .getting_started import SETTING
            self._settings.setValue(SETTING, True)  # 1 本できた人に、初めての人への案内を続けない
            # できた文と、前に最初の画面から送って作れなかった文を片付ける。まだ送っていない書きかけは残す
            if self._from_chat and self.start_input.toPlainText().strip() in (self._sent_text.strip(), self._start_sent):
                self.start_input.clear()
            self._reset_start_note()
            self._render_preview(self.timeline.currentRow())
            remember_video(self._settings, path)
            entry = {"path": path, "prompt": prompt,"model_path":job.request.model_path,"reference":job.request.reference}
            if job.request.model_profile:
                entry["model_profile"] = job.request.model_profile
            if job.request.engine != "simple":
                for key in ("engine", "seconds", "fps", "size", "motion", "density", "crf", "seed"):
                    entry[key] = getattr(job.request, key)
                for key in ("anchor", "stabilize"):
                    if getattr(job.request, key):
                        entry[key] = True
                if job.request.parts:
                    entry["parts"] = [list(part) for part in job.request.parts]
                if job.request.sample:
                    entry["sample"] = list(job.request.sample)
            if self._drew_fine:
                entry["picture"] = "fine"  # 「片付け」が、モデルを最後に使った日を出すため
            elif self._own_model:
                entry["picture"] = self._own_model
            if self._idle_warning:
                entry["warning"] = self._idle_warning
            self._add_history(entry)
            self._show_history(True)
            self.statusBar().showMessage(self._idle_warning or f"作成しました: {path}")
            plays = self._plays_when_made(job.request)
            if not plays:
                self._reply_from_top()  # 再生の窓が出ないときに、見る方法の行を、欄の外に出さない
            if plays and self._preview_dialog is None:
                self._show_playback(path,temporary=False)
                self._preview_dialog.player.setLoops(-1)

        self._update_repeat()

    def _add_history(self, entry):
        library.record(self._settings, entry)
        records = [entry] + [x for x in self._history_records if x["path"] != entry["path"]]
        while len(records) > 30:
            # 書き出した動画の記録から先に落とす。作った動画の記録は、指示を再利用できる
            records.pop(max((i for i, x in enumerate(records) if i and x["prompt"] == self.EXPORTED), default=len(records)-1))
        self._history_records = records
        self._settings.setValue("create/history", json.dumps(self._history_records, ensure_ascii=False))
        self._refresh_history()
        if self.library is not None and self.library.isVisible():
            self.library.load()

    EXPORTED = library.EXPORTED

    def keep_exported(self, path):
        """動画編集で書き出した動画を、作成履歴に並べる。動画編集を閉じたあとに、見る方法が無くなるのを防ぐ。"""
        # 並べ直すと、いちばん上の書き出した動画が選ばれる。低い欄では 1 行しか見えないので、前の動画を選んだままに
        # すると、見えている動画と、「再生」「動画編集で開く」「保存先を開く」の対象が食い違う
        self._add_history({"path": str(path), "prompt": self.EXPORTED})
        self.history_list.scrollToTop()
        self.statusBar().showMessage(f"書き出しました: {path}" if self.history_dock.isHidden()
                                     else "書き出した動画は、「作成履歴」のいちばん上にあります。")

    def _output_controls(self):
        enabled = len(self.paths) >= 2 and self.job is None and self._instruction_job is None
        self.export_button.setEnabled(enabled)
        self.play_preview.setEnabled(enabled and self._preview_dialog is None)

    def preview_movie(self):
        if self.job is not None or self._instruction_job is not None or self._preview_dialog is not None or len(self.paths) < 2:
            return
        try:
            temp = work_folder("moviemaker-preview-")
        except ValueError as exc:
            self.preview_error(str(exc))
            return
        self._preview_temp = temp
        self._preview_project = self._project()
        self._start_output(self._preview_project, str(Path(temp.name) / "preview.mp4"), preview=True)

    def _playback_closed(self, code, path):
        self._clear_preview()
        if code == Playback.NEXT:
            QTimer.singleShot(0, lambda: self.open_studio(paths=[str(path)]))  # 再生の窓が閉じ切ってから開く

    def _clear_preview(self):
        dialog, self._preview_dialog = self._preview_dialog, None
        if dialog is not None:
            dialog.deleteLater()
        if self._preview_temp is not None:
            self._preview_temp.cleanup()
            self._preview_temp = None
        self._preview_project = None
        self._output_controls()
        if self.statusBar().currentMessage() == "動画プレビュー":  # 閉じたあとに、再生中のような文を残さない
            self.statusBar().showMessage("できた動画は、「作成履歴」の「再生」でもう一度見られます。" if self._playing_listed else "")

    def choose_video_folder(self):
        selected = QFileDialog.getExistingDirectory(self, "動画の既定の保存先", str(video_folder(self._settings)))
        if not selected:
            return
        folder = existing_folder(selected)
        if folder is None:
            self.export_error("保存先のフォルダーを確認できません。")
            return
        self._settings.setValue(DEFAULT_VIDEO_FOLDER, str(folder))
        self.statusBar().showMessage(f"動画の既定の保存先: {folder}")

    def choose_export(self):
        target, _ = QFileDialog.getSaveFileName(
            self, "動画を保存", save_suggestion(self._settings), "MP4 (*.mp4)",
            options=QFileDialog.Option.DontConfirmOverwrite)
        if target:
            try:
                target = selected_mp4(target)
            except FileExistsError as exc:
                self.export_error(str(exc))
                return
            self.export_to(target)

    def export_to(self, path):
        if self.job is not None or self._instruction_job is not None or len(self.paths) < 2:
            return
        self._start_output(self._project(), path, preview=False)

    def _start_output(self, project, path, *, preview):
        self._result = ("", "")
        self.job = ExportJob(project, path, self)
        self.job.is_preview = preview
        self.job.outcome.connect(self._save_outcome)
        self.job.finished.connect(self._finish_export)
        self._output_controls()
        self.progress.show()
        self.statusBar().showMessage("プレビューを作っています…" if preview else "動画を書き出しています…")
        self.job.start()

    def _save_outcome(self, path, error):
        self._result = (path, error)

    def _finish_export(self):
        job, self.job = self.job, None
        job.deleteLater()
        self.progress.hide()
        self._output_controls()
        path, error = self._result
        from .getting_started import call_attention
        call_attention(self)
        if job.is_preview:
            if error:
                self._clear_preview()
                self.statusBar().showMessage("プレビューを作れませんでした。")
                self.preview_error(error)
            elif self._project() != self._preview_project:
                self._clear_preview()
                self.statusBar().showMessage("編集中に内容が変わりました。現在の内容でもう一度プレビューできます。")
            else:
                self._show_playback(path)
        elif error:
            self.statusBar().showMessage("書き出しに失敗しました。")
            self.export_error(error)
        else:
            remember_video(self._settings, path)
            library.record(self._settings, {"path": str(path), "prompt": "", "engine": "timeline"})
            self.statusBar().showMessage(job.moved.replace("\n", " ") or f"書き出しました: {path}")
        if getattr(self, "_close_after_export", False):
            self._close_after_export = False
            self.close()

    def preview_error(self, error):
        QMessageBox.warning(self, "プレビューを作れません", error)

    def _creation_failed(self, req, error):
        """作成が失敗した理由の窓を出す。GPU の理由なら、同じ指示を AI 作画で作る出口を付ける。窓を閉じた人にも、同じボタンを残す。"""
        from .getting_started import can_draw
        if req.engine != "h3" and (req.engine not in GPU_ENGINES or not gpu_to_blame(error)) or not can_draw():
            self.export_error(CreationError(error))
            return
        from_chat = self._from_chat
        if from_chat:
            self._offer_drawing()
        else:
            self._offer_tab_drawing(True)

        def draw():
            if self._instruction_job is not None or self.job is not None:
                return
            if from_chat and self.chat.input.toPlainText() == self._sent_text:
                self.chat.input.clear()  # 失敗して戻した文。もう作り始めるので、残すと、2 回頼むことになる
            self._draw_request(req, listed=True, from_chat=from_chat, download_ok=False)
        note = "資料絵は使わず、書いた文だけで作ります。" if req.reference else ""
        self.export_error(CreationError(error), draw=draw, note=note)

    def export_error(self, error, *, draw=None, note=""):
        """失敗の窓。draw は、同じ指示を AI 作画で作る続き。渡すと「AI 作画で作る」のボタンを付け、note を添える。"""
        if not isinstance(error, CreationError):
            QMessageBox.warning(self, "書き出しできません", error)
            return
        title = "動画を作成できませんでした"
        # 文に出てくる画面は、その場で開けるようにする。モデル一覧はヘルプメニューの中にあり、文だけでは探せない。
        for words, label, opener in (("モデル一覧", "モデル一覧を開く", lambda: self.show_model_catalog()),
                                     ("はじめに・使い方", "はじめに・使い方を開く", lambda: self.show_guide())):
            if words in error:
                break
        else:
            label = ""
            if draw is None:
                QMessageBox.warning(self, title, error)
                return
        text = f"{error}\n\n「{DRAW}」を押すと、同じ指示を、GPU の要らない「文章から動画 / AI 作画」で作ります。{note}" if draw else str(error)
        box = self._failure_box = QMessageBox(QMessageBox.Icon.Warning, title, text,
                                              QMessageBox.StandardButton.Ok, self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setEscapeButton(QMessageBox.StandardButton.Ok)  # 決めないと、ボタンが 2 つの窓は Esc でも × でも閉じない
        ways = {}
        if draw:  # いちばん勧める。Enter でも押せる
            button = box.addButton(DRAW, QMessageBox.ButtonRole.ActionRole)
            accent(button, True)
            box.setDefaultButton(button)
            ways[button] = draw
        if label:
            ways[box.addButton(label, QMessageBox.ButtonRole.ActionRole)] = opener
        box.finished.connect(lambda _code: ways.get(box.clickedButton(), lambda: None)())
        box.open()

    def closeEvent(self, event):
        if self.job is not None and self._instruction_job is None:
            # 書き出し中に閉じると壊れた動画が残るため、終わるのを待ってから閉じる。
            self._close_after_export = True
            self.statusBar().showMessage("書き出しが終わったら、このウィンドウを閉じます。")
            event.ignore()
            return
        if self._may_replace():
            if self.conversation.process.processId():
                self.conversation.process.kill()
                self.conversation.process.waitForFinished(1500)
            if self._preview_dialog is not None:
                self._preview_dialog.reject()
            if self.library is not None:
                self.library.finish()
            self._settings.setValue(self._GEOMETRY_KEY, self.saveGeometry())
            self._settings.setValue(self._LAYOUT_KEY, self.saveState(self._LAYOUT_VERSION))
            self._settings.setValue(self._DENSITY_KEY, self.timeline.minimumHeight() == 96)
            self._settings.setValue("workspace/historyTabbed", self._history_tabbed)
            self._settings.setValue("workspace/waiting", self._names(self._waiting))
            self._settings.setValue("workspace/pinned", self._names(d for d in self._pinned if not d.isHidden()))
            event.accept()
        else:
            event.ignore()


def main() -> int:
    smoke = "--smoke-test" in sys.argv[1:]
    app = create_application()
    from .window_fit import keep_inside
    if smoke:
        # 検査の一時生成物・履歴を普通の利用者設定へ残さない。
        with own_work(tempfile.TemporaryDirectory(prefix="moviemaker-settings-")) as directory:
            settings = QSettings(str(Path(directory) / "smoke.ini"), QSettings.Format.IniFormat)
            window = Editor(settings=settings)
            keep_inside(window)
            window.show()
            result = _desktop_smoke(app, window)
            settings.sync()
            return result
    from . import __version__, debuglog
    from .startup import open_editor
    debuglog.start(__version__)
    clear_unfinished_later()
    from . import own_models
    own_models.start()
    if "--full-check" in sys.argv[1:-1]:
        # 配布した物で、AI の準備から動画ができるまでを通す確認。普段の設定と履歴は使わない。
        from .full_check import FullCheck
        folder = Path(sys.argv[sys.argv.index("--full-check") + 1]).resolve()
        with own_work(tempfile.TemporaryDirectory(prefix="moviemaker-settings-")) as directory:
            window = Editor(settings=QSettings(str(Path(directory) / "check.ini"), QSettings.Format.IniFormat))
            keep_inside(window)
            window.show()
            return FullCheck(app, window, folder, movie_only="--movie-only" in sys.argv,
                             bundled_python="--bundled-python" in sys.argv).run()
    draw = False
    if "--ai-setup" in sys.argv[1:]:
        # スタートメニューの「MovieMaker GPU Setup」。編集画面を開かずに、アプリの中と同じ準備だけを進める。
        # 「AI 作画で作る」を押した人にだけ、続けて編集画面を開く。
        from .gpu_setup import GpuSetupDialog
        dialog = GpuSetupDialog(done_note="「閉じる」を押してから、MovieMaker を開いてください。")
        dialog.exec()
        draw = dialog.draw is True
        if not draw:
            return 0 if dialog.result == "ok" else 1
    # GPU を使えるかの答えには数秒かかることがある。準備の画面を開くまでに分かるように、裏で聞き始める
    from .video_preflight import known_blocked
    known_blocked()
    window, note = open_editor(Editor, lambda: QSettings("Maguro-JP", "MovieMaker"))
    keep_inside(window)
    window.show()
    window.watch_own_models()
    if draw:
        window._use_drawing()
        window._focus_chat()
    if getattr(sys, "frozen", False):
        from .save_location import start_folder_later
        start_folder_later(lambda: QSettings("Maguro-JP", "MovieMaker"))
    if note:
        box = QMessageBox(QMessageBox.Icon.Information, "MovieMaker", note, parent=window)
        box.open()  # 待たせずに、画面の上に出す
    from .movie_player import end
    return end(app.exec(), window._settings)


def _desktop_smoke(app, window):
    """凍結後も簡易指示と編集の双方を実ファイルで検査する。モデル AI は対象外。"""
    from .smoke_checks import PROMPT, require_bundled_ffmpeg, verify_red_ball
    app.processEvents()
    if app.windowIcon().isNull() or window.windowIcon().isNull():
        return 33  # 同梱したアプリのアイコンを読み込めない
    bundled = None
    if getattr(sys, "frozen", False):
        try:
            bundled = require_bundled_ffmpeg(sys._MEIPASS)
            for item in ("Setup-GPU.cmd", "requirements-ai.txt", "moviemaker/ltx_video.py", "moviemaker/ltx_input.py",
                         "moviemaker/chat_worker.py", "moviemaker/generate_ai.py", "moviemaker/named_things.py", "moviemaker/unseen_people.py", "moviemaker/plain_ending.py", "moviemaker/camera_words.py", "moviemaker/parallax.py", "moviemaker/falling.py", "moviemaker/flowing.py", "moviemaker/fine_picture.py", "moviemaker/wan_a14b.py", "moviemaker/idle_review.py", "moviemaker/lighting.py",
                         "examples/idle/03-fox.png", "examples/idle/idle.motion.json"):
                if not (Path(sys._MEIPASS) / item).is_file():
                    return 31
        except (AttributeError, OSError, RuntimeError):
            return 10
        from . import bundled_ai
        place = bundled_ai.folder()
        if place.is_dir() and not (bundled_ai.problem(place) == "" and bundled_ai.is_bundled(str(bundled_ai.python_in(place)))):
            return 32  # 同梱した一式を、アプリが使えない
    if not window.isVisible() or not window.preview.isVisible():
        return 1

    def wait(check, seconds=15):
        limit = time.monotonic() + seconds
        while time.monotonic() < limit:
            app.processEvents()
            if check():
                return True
            time.sleep(0.015)
        return False

    errors = []
    window.preview_error = errors.append
    window.export_error = errors.append
    with own_work(tempfile.TemporaryDirectory(prefix="moviemaker-smoke-")) as root:
        if not window.start_input.isVisible() or not window.editor_dock.isHidden():
            return 11
        window._show_editor_tab(0)
        if (window.edit_tabs.tabText(window.edit_tabs.currentIndex()) != "指示"
                or not window.instructions.prompt.isVisible()
                or window.work_progress.isVisible() or window.work_progress.isFloating()):
            return 11
        result_path = Path(root) / "instruction.mp4"
        window.instructions.prompt.setPlainText(PROMPT)
        window.instructions.seconds.setValue(1)
        window.instructions.fps.setValue(8)
        # The smoke check decodes a small known canvas; keep it independent of the HD default.
        window.instructions.select_canvas((320, 180))
        if not window.instructions.run_button.isEnabled():
            return 12
        # 保存ダイアログだけを省略。包装された指示欄から本番の worker を起動する。
        window.instructions.requested.emit(Request(
            window.instructions.prompt.toPlainText(), None,
            window.instructions.seconds.value(), window.instructions.fps.value(), str(result_path)))
        if window._instruction_job is None or not window.work_progress.isVisible():
            return 13
        if not wait(lambda: window._instruction_job is None):
            if window._instruction_job is not None:
                window._instruction_job.wait(3000)
            return 14
        if errors or window._instruction_result != (str(result_path), "", False):
            return 15
        if (window.work_progress.isVisible() or not window.history_panel.isVisible()
                or not window._history_records or window._history_records[0]["path"] != str(result_path)):
            return 16
        try:
            verify_red_ball(result_path, ffmpeg=bundled)
        except (OSError, ValueError, RuntimeError):
            return 17

        if window._preview_dialog is None:
            return 18
        window._preview_dialog.reject()  # できた動画の再生を閉じてから、編集の側のプレビューを確かめる

        window.edit_tabs.setCurrentIndex(1)
        paths = [str(Path(root) / f"{i}.png") for i in range(2)]
        for path, color in zip(paths, (b"\x12\x65\xd0", b"\xa0\x70\x18")):
            write_png(path, 96, 64, color * (96 * 64))
        window.add_frames(paths)
        window.transition.setCurrentIndex(window.transition.findData("dissolve"))
        window.play_preview.click()
        if not wait(lambda: window.job is None):
            if window.job is not None:
                window.job.wait(3000)
            return 2
        dialog = window._preview_dialog
        if errors or dialog is None:
            return 3
        try:
            if not wait(dialog.play_button.isEnabled):
                return 4
            received = []
            dialog.video.videoSink().videoFrameChanged.connect(
                lambda frame: received.append(frame.startTime()) if frame.isValid() else None)
            dialog.play_button.click()
            return 0 if wait(lambda: len(set(received)) >= 2) else 5
        finally:
            dialog.reject()


def create_application():
    from . import qt_japanese
    app = QApplication.instance() or QApplication(sys.argv[:1])
    # 見た目の設定は 1 回だけ。setStyle は、そのとき残っている部品を全部描き直すので、試験のように何度も呼ぶと、呼ぶたびに遅くなる。
    if app.property("moviemakerReady"):
        return app
    app.setProperty("moviemakerReady", True)
    # 窓を 1 つも作らないうちに入れる。あとから入れると、もう作ったボタンの文字は変わらない。
    qt_japanese.install(app)
    app.setApplicationName("MovieMaker")
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("app-icon.png"))))
    app.setStyle("Fusion")
    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#151922"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#e6ebf4"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#e6ebf4"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#10151e"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#7165d9"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    app.setPalette(palette)
    app.setFont(QFont("Noto Sans CJK JP" if sys.platform.startswith("linux") else "Yu Gothic UI", 10))
    return app


if __name__ == "__main__":
    raise SystemExit(main())
