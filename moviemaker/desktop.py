"""MovieMaker の単体デスクトップ編集画面。CLI と同じ素材・工程を使う。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

from PySide6.QtCore import QByteArray, QEvent, QSize, Qt, QThread, QTimer, QUrl, Signal, QSettings
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QIcon, QImageReader, QKeySequence, QPalette, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDockWidget, QDoubleSpinBox, QFileDialog, QGridLayout,
    QHBoxLayout, QLabel, QListView, QListWidget, QListWidgetItem, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QTabWidget,
    QVBoxLayout, QWidget,
)

from .atelier import read_package
from .atomic_output import atomic_output, publish_new_file
from .frames import Frame
from .instruction import InstructionJob, Instructions, Request
from .model_catalog_view import ModelCatalogView
from .model_paths import shared_hub_dir
from .pipeline import MAX_FPS, make_from_keyframes
from .playback import Playback
from .pngcodec import read_png, write_png
from .project import Project, Segment, load_project
from .provider import load_original_frames
from .save_location import (DEFAULT_VIDEO_FOLDER, existing_folder, remember_video,
                            save_suggestion, selected_mp4, video_folder)

TRANSITIONS = {"動き補完": "inbetween", "ディゾルブ": "dissolve", "カット": "cut"}

STYLE = """
QWidget { background:#151922; color:#e6ebf4; font-size:13px; }
QMenuBar, QToolBar {
  background:qlineargradient(x1:0,y1:0,x2:1,y2:1,stop:0 #111214,stop:1 #1c1d22);
  padding:4px 6px;
}
QMenuBar { border-bottom:2px solid #2c2d33; }
QMenuBar::item { padding:4px 10px; border-radius:5px; }
QMenu { background:#1d1e22; border:1px solid #3a3b42; padding:5px; }
QMenu::item { padding:5px 20px; border-radius:5px; }
QMenuBar::item:selected, QMenu::item:selected { background:#3a3b42; }
QToolBar { border:0; spacing:7px; }
QToolButton { padding:5px 11px; border-radius:5px; }
QToolButton:hover, QPushButton:hover { background:#323b52; }
QPushButton, QSpinBox, QDoubleSpinBox, QComboBox {
  background:#232a38; border:1px solid #38435a; border-radius:6px; padding:6px 9px;
}
QPushButton#export { background:#a9a1ff; border-color:#bbb5ff; color:#17142c; font-weight:bold; }
QPushButton:disabled { color:#8992a5; background:#1a202b; border-color:#252c39; }
QLabel#eyebrow { color:#b5aaff; font-weight:bold; }
QLabel#heading { font-size:17px; font-weight:bold; }
QLabel#muted, QLabel#meta { color:#aeb9ce; }
QLabel#preview { background:#0e1118; border:1px solid #30384a; border-radius:8px; color:#aeb9ce; }
QListWidget { background:#10151e; border:1px solid #2b3548; border-radius:7px; outline:none; padding:4px; }
QListWidget::item { padding:5px; border:2px solid transparent; border-radius:5px; }
QListWidget::item:selected { background:#303653; border-color:#9c93ff; color:#fff; }
QDockWidget::title {
  background:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 #111214,stop:1 #20252e);
  padding:6px 7px; border-bottom:2px solid #353f52; font-weight:bold;
}
QTabWidget::pane { border:1px solid #354055; }
QTabBar::tab { background:#1c2331; padding:6px 12px; color:#b7c1d1; }
QTabBar::tab:selected { background:#303949; color:#fff; border-bottom:2px solid #a9a1ff; }
QMainWindow::separator, QSplitter::handle { background:#283246; }
QMainWindow::separator:hover, QSplitter::handle:hover { background:#8279dd; }
QStatusBar { background:#1a202b; }
"""


def _atomic_project(path: str, project: Project) -> None:
    destination = Path(path)
    frames = []
    for source in project.frame_paths:
        try:
            frames.append(os.path.relpath(source, destination.parent))
        except ValueError:  # Windows の別ドライブ
            frames.append(source)
    payload = {"frames": frames, "fps": project.fps,
               "segments": [{"seconds": s.seconds, "transition": s.transition}
                            for s in project.segments]}
    atomic_output(path, lambda tmp: Path(tmp).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    ), suffix=".json")




class ExportJob(QThread):
    outcome = Signal(str, str)

    def __init__(self, project: Project, destination: str, parent):
        super().__init__(parent)
        self.project = project
        self.destination = destination

    def run(self):
        try:
            frames = load_original_frames(self.project.frame_paths)
            atomic_output(self.destination, lambda tmp: make_from_keyframes(
                frames, tmp, fps=self.project.fps, segment_seconds=self.project.segment_seconds,
                transitions=self.project.transitions,
                # 画面に配置した元絵をゲイン補正で塗り替えない。
                flicker_fix=False,
            ), suffix=".mp4", publish=publish_new_file)
        except Exception as exc:
            self.outcome.emit("", str(exc) or type(exc).__name__)
        else:
            self.outcome.emit(self.destination, "")


def _label(text: str, name: str = "") -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(name)
    return widget


class Editor(QMainWindow):
    _LAYOUT_KEY = "workspace/docks-v1"
    _LAYOUT_VERSION = 1
    _DENSITY_KEY = "workspace/compact-timeline"

    def __init__(self, settings=None, *, experimental_i2v=False, experimental_models=False):
        super().__init__()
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
        self._instruction_result = ("", "", False)
        self._settings = settings if settings is not None else QSettings("Maguro-JP", "MovieMaker")
        self._history_records = self._read_history()
        self._syncing = False
        self._picture = QPixmap()
        self._created_preview = QPixmap()
        self.resize(1160, 760)
        self.setMinimumSize(700, 470)
        self.setStyleSheet(STYLE)

        toolbar = self.addToolBar("プロジェクト")
        toolbar.setObjectName("movie-project-toolbar")
        toolbar.setMovable(False)
        project_menu = self.menuBar().addMenu("ファイル")
        for title, shortcut, callback in (
            ("新規", QKeySequence.StandardKey.New, self.new_project),
            ("開く", QKeySequence.StandardKey.Open, self.open_project),
            ("保存", QKeySequence.StandardKey.Save, self.save_project),
        ):
            action = QAction(title, self)
            action.setShortcut(shortcut)
            action.triggered.connect(callback)
            toolbar.addAction(action)
            project_menu.addAction(action)
        toolbar.addSeparator()
        self.import_action = toolbar.addAction("PNGを追加")
        self.import_action.triggered.connect(self.choose_images)
        self.atelier_action = toolbar.addAction("AtelIerの工程を開く")
        self.atelier_action.triggered.connect(self.choose_atelier)
        project_menu.addActions([self.import_action, self.atelier_action])
        project_menu.addSeparator()
        self.video_folder_action = project_menu.addAction("動画の既定の保存先…", self.choose_video_folder)
        window_menu = self.menuBar().addMenu("ウィンドウ")
        help_menu = self.menuBar().addMenu("ヘルプ")
        self.model_location_action = help_menu.addAction("モデルの保存先")
        self.model_location_action.triggered.connect(self.show_model_location)
        self.model_catalog_action = help_menu.addAction("モデル一覧…")
        self.model_catalog_action.triggered.connect(self.show_model_catalog)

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
        title_row.addWidget(_label("キーフレームのプレビュー", "heading"))
        title_row.addStretch()
        self.metadata = _label("", "meta")
        title_row.addWidget(self.metadata)
        view_layout.addLayout(title_row)
        self.preview = _label("PNGを追加すると、ここに表示されます。", "preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(150, 112)
        self.preview.installEventFilter(self)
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
        self.seconds = QDoubleSpinBox(objectName="seconds")
        self.seconds.setMinimumHeight(30)
        self.seconds.setRange(0, 3600)
        self.seconds.setDecimals(3)
        self.seconds.setSingleStep(0.1)
        self.seconds.setSuffix(" 秒")
        self.transition = QComboBox(objectName="transition")
        self.transition.setMinimumHeight(30)
        for text, value in TRANSITIONS.items():
            self.transition.addItem(text, value)
        fields.addWidget(QLabel("長さ"), 0, 0)
        fields.addWidget(self.seconds, 0, 1)
        fields.addWidget(QLabel("つなぎ方"), 1, 0)
        fields.addWidget(self.transition, 1, 1)
        right.addLayout(fields)
        self.fps = QSpinBox(objectName="fps")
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
        self.instructions = Instructions(output_suggestion=lambda: save_suggestion(self._settings),
                                         experimental_i2v=experimental_i2v, experimental_models=experimental_models,
                                         settings=self._settings)
        self.instructions.save_error.connect(self.export_error)
        help_menu.addAction("AI動画のセットアップ…", self.instructions.choose_ai)
        self.instructions.requested.connect(self.start_instruction)
        self.instructions.stop_requested.connect(self.stop_instruction)
        self.edit_tabs = QTabWidget()
        self.edit_tabs.addTab(self.instructions, "指示")
        self.edit_tabs.addTab(inspector_panel, "区間設定")
        self.history_panel = self._history_panel()
        self.editor_dock = self._panel("指示・区間設定", "movie-editor", self.edit_tabs,
                                       area.RightDockWidgetArea)
        self.history_dock = self._panel("作成履歴", "movie-history", self.history_panel, area.RightDockWidgetArea)
        self.splitDockWidget(self.editor_dock, self.history_dock, Qt.Orientation.Vertical)
        self.history_dock.hide()
        for index, label in enumerate(("指示", "区間設定")):
            action = window_menu.addAction(label)
            action.triggered.connect(lambda checked=False, i=index: self._show_editor_tab(i))
        progress_view = QWidget()
        row = QHBoxLayout(progress_view)
        self.work_stage = QLabel("待機中", objectName="muted")
        self.work_stage.setTextFormat(Qt.TextFormat.PlainText)
        self.work_stage.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.work_stage, 1)
        self.work_progress = self._panel("進み", "movie-progress", progress_view, area.TopDockWidgetArea)
        self.work_progress.hide()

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
        self.prev.clicked.connect(lambda: self.move(-1))
        self.next.clicked.connect(lambda: self.move(1))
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
        window_menu.addAction("省スペース表示", self._compact_workspace)
        window_menu.addAction("欄の配置を初期化", self._reset_workspace)
        state = self._settings.value(self._LAYOUT_KEY, QByteArray())
        if not isinstance(state, QByteArray) or not state or not self.restoreState(state, self._LAYOUT_VERSION):
            QTimer.singleShot(0, self._reset_workspace)
        else:
            self._set_timeline_density(self._settings.value(self._DENSITY_KEY, False, type=bool))
            QTimer.singleShot(0, self._recover_floating_panels)
        self.assets.currentRowChanged.connect(self.select)
        self.timeline.currentRowChanged.connect(self.select)
        self.seconds.valueChanged.connect(self.change_segment)
        self.transition.currentIndexChanged.connect(self.change_segment)
        self.fps.valueChanged.connect(self.change_fps)
        self.refresh()
        self.statusBar().showMessage("素材を追加して編集を始めます。")

    def _panel(self, title, name, content, area):
        dock = QDockWidget(title, self)
        dock.setObjectName(name)
        dock.setWidget(content)
        self.addDockWidget(area, dock)
        dock.topLevelChanged.connect(self._recover_floating_panels)
        return dock

    def _toggle_panel(self, dock):
        # A tab in the background is not the panel the user is looking at.
        if dock.isVisible() and (dock.isFloating() or not dock.visibleRegion().isEmpty()):
            dock.hide()
        else:
            dock.show()
            dock.raise_()
        self.panel_actions[dock].setChecked(not dock.isHidden())

    def _move_panel(self, dock, area):
        dock.setFloating(False)
        self.addDockWidget(area, dock)
        dock.show()
        dock.raise_()

    def _float_panel(self, dock):
        dock.setFloating(True)
        dock.show()
        dock.raise_()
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

    def _show_editor_tab(self, index):
        self.editor_dock.show()
        self.editor_dock.raise_()
        self.edit_tabs.setCurrentIndex(index)

    def _reset_workspace(self):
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
        self.resizeDocks([self.assets_dock, self.editor_dock], [215, 270], Qt.Orientation.Horizontal)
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
        if obj is getattr(self, "preview", None) and event.type() == QEvent.Type.Resize:
            if hasattr(self, "timeline"):
                self._render_preview(self.timeline.currentRow())
        return super().eventFilter(obj, event)

    def show_model_catalog(self):
        ModelCatalogView(self).exec()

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
        self.dirty = True
        self._name()

    def _project(self):
        return Project(self.paths.copy(), self.fps.value(),
                       [Segment(x.seconds, x.transition) for x in self.segments])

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
            self.set_project(Project([]))

    def set_project(self, project: Project, path=""):
        self.paths = project.frame_paths.copy()
        self.segments = [Segment(x.seconds, x.transition) for x in project.segments]
        self.project_path, self.dirty = path, False
        self.fps.blockSignals(True)
        self.fps.setValue(project.fps)
        self.fps.blockSignals(False)
        self.refresh(0)

    def load_from(self, path: str):
        project = load_project(path, allow_incomplete=True)
        if project.fps > MAX_FPS or any(seg.seconds > 3600 for seg in project.segments):
            raise ValueError("この編集画面で設定できる fps または区間の長さを超えています。")
        self.set_project(project, path)

    def open_project(self):
        path, _ = QFileDialog.getOpenFileName(self, "プロジェクトを開く", filter="MovieMaker プロジェクト (*.json)")
        if path and self._may_replace():
            try:
                self.load_from(path)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "プロジェクトを開けません", str(exc))

    def save_project(self, _checked=False):
        if not self.project_path:
            path, _ = QFileDialog.getSaveFileName(self, "プロジェクトを保存", "無題.json",
                                                 "MovieMaker プロジェクト (*.json)")
        else:
            path = self.project_path
        if not path:
            return False
        try:
            self.save_to(path if path.lower().endswith(".json") else path + ".json")
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "保存できません", str(exc))
            return False
        return True

    def save_to(self, path):
        _atomic_project(path, self._project())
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
            self.add_frames(paths)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "素材を追加できません", str(exc))

    def add_frames(self, paths):
        validated = []
        for path in paths:
            path = os.path.abspath(path)
            reader = QImageReader(path, b"png")
            if not reader.canRead() or reader.size().isEmpty():
                raise ValueError(f"PNGを読み込めません: {Path(path).name}")
            validated.append(path)
        if not validated:
            return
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
        self.timeline_meta.setText(f"{count} 枚  /  {len(self.segments)} 区間  /  {self.fps.value()} fps")
        self._picture = QPixmap(self.paths[row]) if row >= 0 else self._created_preview
        if self._picture.isNull():
            self.metadata.clear()
        elif row < 0:
            self.metadata.setText("作成した動画のサムネイル")
        else:
            self.metadata.setText(f"{row + 1:02d} / {count:02d}   ·   {self._picture.width()} × {self._picture.height()}")
        self._render_preview(row)
        self._syncing = False

    def _render_preview(self, row):
        if self._picture.isNull():
            self.preview.setPixmap(QPixmap())
            self.preview.setText("画像を読み込めません。" if row >= 0
                                 else "PNGを追加すると、ここに表示されます。")
        else:
            self.preview.setText("")
            self.preview.setPixmap(self._picture.scaled(self.preview.size() - QSize(14, 14),
                                                         Qt.AspectRatioMode.KeepAspectRatio,
                                                         Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._render_preview(self.timeline.currentRow())

    def change_segment(self, _value):
        row = self.timeline.currentRow()
        if not self._syncing and 0 <= row < len(self.segments) and self.transition.currentData():
            transition = self.transition.currentData()
            duration = self.segments[row].seconds if self.sender() is self.transition else self.seconds.value()
            self.segments[row] = Segment(duration, transition)
            self.seconds.setEnabled(transition != "cut")
            self._dirty()

    def change_fps(self, _value):
        if not self._syncing:
            self.timeline_meta.setText(f"{len(self.paths)} 枚  /  {len(self.segments)} 区間  /  {self.fps.value()} fps")
            self._dirty()

    def move(self, delta):
        row = self.timeline.currentRow()
        dest = row + delta
        if row < 0 or not 0 <= dest < len(self.paths):
            return
        # 区間設定は以前の編集画面と同じくタイムライン上の位置に属する。
        self.paths[row], self.paths[dest] = self.paths[dest], self.paths[row]
        self._dirty()
        self.refresh(dest)

    def remove_current(self):
        row = self.timeline.currentRow()
        if row < 0:
            return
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
        self.history_dock.setVisible(visible)
        if visible:
            self.history_dock.raise_()

    def _history_panel(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(8, 8, 8, 8)
        self.history_list = QListWidget(objectName="creationHistory")
        self.history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.history_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.history_list.setMinimumHeight(58)
        layout.addWidget(self.history_list, 1)
        self.history_button = QPushButton("選んだ動画を再生")
        self.history_button.clicked.connect(self.play_history)
        self.history_folder_button = QPushButton("選んだ動画の保存先を開く")
        self.history_folder_button.clicked.connect(self.open_history_folder)
        self.history_list.currentRowChanged.connect(self._update_history_buttons)
        layout.addWidget(self.history_button)
        layout.addWidget(self.history_folder_button)
        self._refresh_history()
        return widget

    def _refresh_history(self):
        self.history_list.clear()
        for entry in self._history_records:
            filename = Path(entry["path"]).name
            short = " ".join(entry["prompt"].split())[:56]
            item = QListWidgetItem(f"{filename}  ·  {short}")
            item.setToolTip(entry["prompt"] + "\n" + entry["path"])
            self.history_list.addItem(item)
        if self._history_records:
            self.history_list.setCurrentRow(0)
        self._update_history_buttons(self.history_list.currentRow())

    def _update_history_buttons(self, row):
        self.history_button.setEnabled(row >= 0)
        self.history_folder_button.setEnabled(row >= 0)

    def open_history_folder(self):
        row = self.history_list.currentRow()
        if row < 0:
            return
        folder = existing_folder(Path(self._history_records[row]["path"]).parent)
        if folder is None or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.export_error("保存先のフォルダーを開けませんでした。")

    def play_history(self):
        row = self.history_list.currentRow()
        if row < 0 or self._preview_dialog is not None:
            return
        path = self._history_records[row]["path"]
        if not Path(path).is_file():
            self.preview_error("ファイルが見つかりません: " + path)
            return
        self._show_playback(path, temporary=False)

    def _show_playback(self, path, *, temporary=True):
        dialog = self._preview_dialog = Playback(path, self, temporary=temporary)
        dialog.finished.connect(self._clear_preview)
        self._output_controls()
        self.statusBar().showMessage("動画プレビュー")
        dialog.open()

    def start_instruction(self, req):
        if self._instruction_job is not None or self.job is not None:
            self.statusBar().showMessage("進行中の作成・書き出しが終わるまでお待ちください。")
            return
        self._instruction_result = ("", "", False)
        self._instruction_job = InstructionJob(req, self)
        self._instruction_job.stage.connect(self._instruction_stage)
        self._instruction_job.poster.connect(self._instruction_poster)
        self._instruction_job.outcome.connect(self._instruction_outcome)
        self._instruction_job.finished.connect(self._instruction_finished)
        self.instructions.set_busy(True)
        self._output_controls()
        self.work_stage.setText("動画を作成しています…")
        self.work_progress.show()
        self._instruction_job.start()

    def _instruction_stage(self, title, detail):
        self.work_stage.setText(f"{title}：{detail}")
        self.statusBar().showMessage(self.work_stage.text())

    def stop_instruction(self):
        if self._instruction_job is not None:
            accepted = self._instruction_job.stop()
            self.instructions.stop_button.setEnabled(False)
            if accepted:
                self._instruction_stage("停止待ち", "処理の区切りで停止します。")
            else:
                self._instruction_stage("保存確定", "ここからは中止できません。")

    def _instruction_poster(self, poster):
        self._created_preview = QPixmap.fromImage(poster)
        if self.timeline.currentRow() < 0:
            self.select(-1)

    def _instruction_outcome(self, path, error, stopped):
        self._instruction_result = (path, error, stopped)

    def _instruction_finished(self):
        job, self._instruction_job = self._instruction_job, None
        prompt = job.request.prompt
        job.deleteLater()
        self.instructions.set_busy(False)
        self._output_controls()
        self.work_progress.hide()
        path, error, stopped = self._instruction_result
        if stopped:
            self.statusBar().showMessage("作成を停止しました。既存ファイルは変更していません。")
        elif error:
            self.statusBar().showMessage("動画を作成できませんでした。")
            self.export_error(error)
        elif path:
            remember_video(self._settings, path)
            self._history_records = [{"path": path, "prompt": prompt}] + [
                x for x in self._history_records if x["path"] != path][:29]
            self._settings.setValue("create/history", json.dumps(self._history_records, ensure_ascii=False))
            self._refresh_history()
            self._show_history(True)
            self.statusBar().showMessage(f"作成しました: {path}")

    def _output_controls(self):
        enabled = len(self.paths) >= 2 and self.job is None and self._instruction_job is None
        self.export_button.setEnabled(enabled)
        self.play_preview.setEnabled(enabled and self._preview_dialog is None)

    def preview_movie(self):
        if self.job is not None or self._instruction_job is not None or self._preview_dialog is not None or len(self.paths) < 2:
            return
        try:
            temp = tempfile.TemporaryDirectory(prefix="moviemaker-preview-", ignore_cleanup_errors=True)
        except OSError as exc:
            self.preview_error(str(exc))
            return
        self._preview_temp = temp
        self._preview_project = self._project()
        self._start_output(self._preview_project, str(Path(temp.name) / "preview.mp4"), preview=True)

    def _clear_preview(self):
        dialog, self._preview_dialog = self._preview_dialog, None
        if dialog is not None:
            dialog.deleteLater()
        if self._preview_temp is not None:
            self._preview_temp.cleanup()
            self._preview_temp = None
        self._preview_project = None
        self._output_controls()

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
            self.statusBar().showMessage(f"書き出しました: {path}")

    def preview_error(self, error):
        QMessageBox.warning(self, "プレビューを作れません", error)

    def export_error(self, error):
        QMessageBox.warning(self, "書き出しできません", error)

    def closeEvent(self, event):
        if self._may_replace():
            if self._preview_dialog is not None:
                self._preview_dialog.reject()
            self._settings.setValue(self._LAYOUT_KEY, self.saveState(self._LAYOUT_VERSION))
            self._settings.setValue(self._DENSITY_KEY, self.timeline.minimumHeight() == 96)
            event.accept()
        else:
            event.ignore()


def main() -> int:
    smoke = "--smoke-test" in sys.argv[1:]
    app = create_application()
    if smoke:
        # 検査の一時生成物・履歴を普通の利用者設定へ残さない。
        with tempfile.TemporaryDirectory(prefix="moviemaker-settings-") as directory:
            settings = QSettings(str(Path(directory) / "smoke.ini"), QSettings.Format.IniFormat)
            window = Editor(settings=settings)
            window.show()
            result = _desktop_smoke(app, window)
            settings.sync()
            return result
    window = Editor(experimental_i2v="--experimental-i2v" in sys.argv[1:],
                    experimental_models="--experimental-models" in sys.argv[1:])
    window.show()
    return app.exec()


def _desktop_smoke(app, window):
    """凍結後も簡易指示と編集の双方を実ファイルで検査する。モデル AI は対象外。"""
    from .smoke_checks import PROMPT, require_bundled_ffmpeg, verify_red_ball
    app.processEvents()
    bundled = None
    if getattr(sys, "frozen", False):
        try:
            bundled = require_bundled_ffmpeg(sys._MEIPASS)
        except (AttributeError, OSError, RuntimeError):
            return 10
        if os.name == "nt":
            from .engine_smoke import verify_frozen_prerequisites
            try:
                verify_frozen_prerequisites()
            except (ImportError, OSError, RuntimeError):
                return 41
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
    with tempfile.TemporaryDirectory(prefix="moviemaker-smoke-") as root:
        if (window.edit_tabs.tabText(window.edit_tabs.currentIndex()) != "指示"
                or not window.instructions.prompt.isVisible()
                or window.work_progress.isVisible() or window.work_progress.isFloating()):
            return 11
        result_path = Path(root) / "instruction.mp4"
        window.instructions.prompt.setPlainText(PROMPT)
        window.instructions.seconds.setValue(1)
        window.instructions.fps.setValue(8)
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
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("MovieMaker")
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
