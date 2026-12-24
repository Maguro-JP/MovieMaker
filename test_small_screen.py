"""低い画面や高い倍率の PC でも、決定のボタンが画面の中にあることの試験。"""
import ast
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PySide6.QtCore import QPoint, QPointF, QRect, QSettings, Qt
from PySide6.QtGui import QColor, QImage, QPixmap, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QAbstractScrollArea, QAbstractSpinBox, QApplication, QComboBox, QDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout)

from moviemaker import desktop, first_setup, getting_started, window_fit
from moviemaker.desktop import Editor, create_application
from moviemaker.gpu_setup import GpuSetupDialog
from moviemaker.model_catalog_view import ModelCatalogView
from moviemaker.model_download_view import ModelDownloadView
from moviemaker.movie_player import PLAIN_NOTE
from moviemaker.playback import Playback
from moviemaker.story_view import StoryView
from moviemaker.studio import Studio

# 1366 × 768 の画面を 150% で使うときの、タスクバーを除いた広さ
AREA = QRect(0, 0, 911, 480)


class SmallScreenTest(unittest.TestCase):
    def setUp(self):
        self.app = create_application()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(patch.object(getting_started, "available_area", return_value=QRect(AREA)))
        self.settings = QSettings(str(self.root / "a.ini"), QSettings.Format.IniFormat)
        self.editor = Editor(settings=self.settings)
        window_fit.keep_inside(self.editor)  # アプリでは main が呼ぶ
        self.addCleanup(self.editor.deleteLater)
        self.picture = str(self.root / "ref.png")
        image = QImage(600, 900, QImage.Format.Format_RGB32)
        image.fill(QColor("#88aacc"))
        image.save(self.picture)

    def assert_fits(self, window, *deciding):
        """窓が使える広さに入り、どのボタンも、見えているか、送れば見える所にある。deciding は、送らなくても見えるボタン。"""
        QTest.qWait(30)
        height = AREA.height() - getting_started.FRAME_HEIGHT
        self.assertLessEqual((window.width(), window.height()), (AREA.width(), height))
        self.assertLessEqual(window.height(), height)
        self.assertLessEqual(window.minimumHeight(), height)  # 人が広げ縮めしても、はみ出した大きさに戻らない
        for button in window.findChildren(QPushButton):
            if button.window() is not window or not button.isVisible():
                continue
            holder = button.parentWidget()
            while holder is not None and not isinstance(holder, QAbstractScrollArea):
                holder = holder.parentWidget()
            if holder is None or button in deciding:
                place = QRect(button.mapTo(window, QPoint(0, 0)), button.size())
                self.assertTrue(window.rect().contains(place), (button.text(), place, window.size()))
        for button in deciding:
            self.assertTrue(button.isVisible(), button.text())
            self.assertEqual(button.visibleRegion().boundingRect(), button.rect(), button.text())

    def shown(self, call):
        """call の中で exec した窓を、出して返す。"""
        seen = []

        def run(dialog):
            dialog.show()
            seen.append(dialog)
            QTest.qWait(10)
            self.assert_fits(dialog, *[button for button in dialog.findChildren(QPushButton)
                                       if dialog.layout().itemAt(dialog.layout().count() - 1).widget() is button])
            dialog.done(0)
            return 0
        with patch.object(QDialog, "exec", run):
            call()
        self.assertEqual(len(seen), 1)

    def test_the_first_screen(self):
        self.editor.show()
        self.assert_fits(self.editor, self.editor.start_chat)

    def test_the_setup_and_the_lists(self):
        setup = GpuSetupDialog(self.editor, autostart=False)
        setup.message.setText("失敗の理由の文です。" * 12)
        setup.retry_button.show()
        setup.copy_button.show()
        setup.show()
        self.assert_fits(setup, setup.retry_button, setup.close_button, setup.cancel_button, setup.copy_button)
        setup.close()
        for window in (ModelCatalogView(self.editor), ModelDownloadView(self.editor),
                       first_setup.FirstSetup(self.editor, first_setup.Plan(None))):
            with self.subTest(type(window).__name__):
                window.show()
                self.assert_fits(window)
                window.reject()

    def test_the_playback(self):
        for name, how in (("作った動画", dict(following="動画編集で開く")), ("見比べる", dict(reference=QPixmap(self.picture)))):
            with self.subTest(name):
                view = Playback(str(self.root / "gone.mp4"), self.editor, temporary=False, **how)
                view.player.blockSignals(True)
                view.show_review_points("顔 1.00秒 手 2.00秒")
                view._sound_lost(PLAIN_NOTE)
                if "reference" in how:
                    with patch.object(view, "exec", return_value=0):
                        view.review()
                view.show()
                deciding = [view.play_button, view.dismiss] + ([view.use_take] if "reference" in how else [view.following])
                self.assert_fits(view, *deciding)
                self.assertGreater(view.video.height(), 100)
                view.reject()

    def test_the_studio(self):
        studio = Studio(self.settings, self.editor)
        self.addCleanup(studio.reject)
        studio.show()
        self.assert_fits(studio, studio.export_button)
        self.assertEqual(studio.tabs.tabText(3), "効果")  # 狭い幅では、短い名前にそろえるのも、今までどおり

    def test_the_story(self):
        view = StoryView(self.editor)
        self.addCleanup(view.deleteLater)
        self.addCleanup(lambda: QDialog.done(view, 0))  # 保存を聞かせずに閉じる
        view.show()
        self.assert_fits(view, view.export_button, view.play, view.edit)
        view.reference = self.picture
        with patch.object(view, "setup_offered", return_value=False):
            for name, call in (("表情・待機", lambda: view.portrait()), ("全身の待機", view.wan_idle), ("原画", view.model_drawings),
                               ("原画シート", lambda: view.sheet_keys(self.picture, 0, 4)),
                               ("原画の確認", lambda: view.review_drawings([self.picture] * 4, 0, 4, "p", sheet="x"))):
                with self.subTest(name):
                    view.reference = self.picture
                    self.shown(call)

    def turn_over_fields(self, window, hidden=False):
        """window の値の欄（hidden が真なら、まだ出ていない欄も）を、選ばずに、1 つずつホイールで回す。戻り値は、回した欄の数。"""
        value = lambda field: field.currentIndex() if isinstance(field, QComboBox) else field.value()
        fields = [field for kind in (QComboBox, QAbstractSpinBox) for field in window.findChildren(kind)
                  if field.window() is window and (hidden or field.isVisible()) and field.isEnabled()]
        for field in fields:
            if field.hasFocus():
                field.clearFocus()
            before, at = value(field), QPointF(field.rect().center())
            for way in (-120, 120):
                QApplication.sendEvent(field, QWheelEvent(at, field.mapToGlobal(at), QPoint(), QPoint(0, way), Qt.MouseButton.NoButton,
                                                          Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
                self.assertEqual(value(field), before, (type(window).__name__, field.objectName(), before))
        return len(fields)

    def test_scrolling_past_a_field_does_not_change_it(self):
        """下へ送る途中で、ポインターの下に来た欄の値を、黙って変えない。"""
        self.editor.show()
        self.assertGreater(self.turn_over_fields(self.editor, hidden=True), 8)
        view = StoryView(self.editor)
        self.addCleanup(view.deleteLater)
        self.addCleanup(lambda: QDialog.done(view, 0))
        view.show()
        QTest.qWait(30)
        self.assertGreater(self.turn_over_fields(view), 5)
        view.reference = self.picture
        turned = []

        def run(dialog):
            dialog.show()
            QTest.qWait(10)
            turned.append(self.turn_over_fields(dialog))
            dialog.done(0)
            return 0
        with patch.object(view, "setup_offered", return_value=False), patch.object(QDialog, "exec", run):
            for call in (view.portrait, view.wan_idle, view.model_drawings, lambda: view.sheet_keys(self.picture, 0, 4),
                         lambda: view.review_drawings([self.picture] * 4, 0, 4, "p", sheet="x")):
                view.reference = self.picture
                call()
        self.assertEqual(len(turned), 5)
        self.assertGreater(sum(turned), 8)

    def test_a_chosen_field_still_turns(self):
        view = StoryView(self.editor)
        self.addCleanup(view.deleteLater)
        self.addCleanup(lambda: QDialog.done(view, 0))
        view.show()
        view.activateWindow()
        field = next(field for field in view.findChildren(QAbstractSpinBox) if field.isVisible() and field.isEnabled())
        with patch.object(type(field), "hasFocus", return_value=True):
            before, at = field.value(), QPointF(field.rect().center())
            QApplication.sendEvent(field, QWheelEvent(at, field.mapToGlobal(at), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
                                                      Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False))
        self.assertNotEqual(field.value(), before)

    def test_every_field_comes_from_the_same_place(self):
        """新しい窓でも、ホイールで黙って変わる欄を置かせない。"""
        bare, found = {"QComboBox", "QSpinBox", "QDoubleSpinBox", "QDateEdit", "QTimeEdit", "QDateTimeEdit", "QDial"}, []
        for path in sorted(Path(window_fit.__file__).parent.glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call) and ast.unparse(node.func).rsplit(".", 1)[-1] in bare:
                    found.append(f"{path.name}:{node.lineno}")
        self.assertEqual(found, [], "fields.py の Choice、Whole、Decimal を使ってください")

    def test_the_app_opens_inside_the_screen(self):
        settings, sizes, app = QSettings(str(self.root / "b.ini"), QSettings.Format.IniFormat), [], MagicMock()

        others = self.app.topLevelWidgets()  # ほかの試験が残した画面を拾わない

        def run():
            window = next(w for w in self.app.topLevelWidgets() if isinstance(w, Editor) and w.isVisible() and w not in others)
            sizes.append((window.width(), window.height()))
            window.close()
            return 0
        app.exec.side_effect = run
        with patch.object(sys, "argv", ["MovieMaker"]), patch.object(desktop, "create_application", return_value=app), \
                patch.object(desktop, "QSettings", side_effect=lambda *_: settings), patch.object(desktop, "clear_unfinished_later"), \
                patch("moviemaker.debuglog.start"), patch("moviemaker.video_preflight.known_blocked"):
            self.assertEqual(desktop.main(), 0)
        self.assertEqual(sizes, [(911, 440)])

    def test_no_window_is_made_without_it(self):
        """新しい窓を足した人が、低い画面のことを忘れても、ここで気付く。"""
        fitted = {"GettingStarted", "FirstSetup"}  # 中身の全部がスクロールする欄にあり、開いてからも自分で高さを合わせ直す
        missing = []
        for path in sorted(Path(window_fit.__file__).parent.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and any(ast.unparse(base) == "QDialog" for base in node.bases):
                    place = node if node.name not in fitted else None
                elif isinstance(node, ast.Call) and ast.unparse(node.func) == "QDialog":
                    place = parents[node]
                    while not isinstance(place, (ast.FunctionDef, ast.Module)):
                        place = parents[place]
                else:
                    continue
                calls = [ast.unparse(part.func) for part in ast.walk(place) if isinstance(part, ast.Call)] if place else ["fit"]
                if not {"keep_inside", "fit"} & set(calls):
                    missing.append(f"{path.name}:{node.lineno}")
        self.assertEqual(missing, [], "窓を作った所で、window_fit.keep_inside を呼んでください")

    def tall(self):
        dialog = QDialog(self.editor)
        window_fit.keep_inside(dialog)
        layout = QVBoxLayout(dialog)
        fields = [QLineEdit(str(i)) for i in range(20)]
        for field in fields:
            field.setMinimumHeight(40)
            layout.addWidget(field)
        row = QHBoxLayout()
        inner = QPushButton("途中の行")
        row.addWidget(inner)
        layout.addLayout(row)
        decide = QPushButton("決める")
        layout.addWidget(decide)
        return dialog, fields, inner, decide

    def test_a_tall_window_scrolls_above_the_deciding_button(self):
        dialog, fields, inner, decide = self.tall()
        self.addCleanup(dialog.deleteLater)
        dialog.show()
        self.assert_fits(dialog, decide)
        self.assertEqual(dialog.layout().count(), 2)
        self.assertTrue(all(field.isVisible() for field in (*fields, inner)))
        self.assertIs(dialog.focusWidget(), fields[0])
        order = []
        for _ in range(len(fields) + 2):
            order.append(dialog.focusWidget())
            QTest.keyClick(dialog.focusWidget(), Qt.Key.Key_Tab)
        self.assertEqual(order, [*fields, inner, decide])
        dialog.hide()
        dialog.show()  # もう一度出しても、重ねて入れない
        self.assertEqual(dialog.layout().count(), 2)
        self.assert_fits(dialog, decide)

    def test_a_large_screen_changes_nothing(self):
        getting_started.available_area.return_value = QRect(0, 0, 1920, 1160)
        dialog, _fields, _inner, _decide = self.tall()
        self.addCleanup(dialog.deleteLater)
        dialog.resize(500, 1100)
        dialog.show()
        self.assertEqual((dialog.width(), dialog.height(), dialog.layout().count()), (500, 1100, 22))
        self.editor.show()
        self.assertEqual((self.editor.width(), self.editor.height()), (1160, 760))

    def test_a_window_left_outside_comes_back(self):
        """外したモニターの位置を覚えていても、画面の中に出す。"""
        dialog = QDialog()
        window_fit.keep_inside(dialog)
        self.addCleanup(dialog.deleteLater)
        QVBoxLayout(dialog).addWidget(QLabel("文"))
        dialog.resize(300, 200)
        dialog.move(3000, 2000)
        dialog.show()
        self.assertTrue(AREA.contains(dialog.geometry()), dialog.geometry())


if __name__ == "__main__":
    unittest.main()
