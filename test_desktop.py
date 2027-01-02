"""単体編集画面の操作・既存形式との互換・実 MP4 の確認。"""
from hashlib import md5
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from moviemaker.desktop import Editor, create_application
    from moviemaker.instruction import Request
    from PySide6.QtCore import Qt, QSettings
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog, QFileDialog, QListWidget, QMessageBox, QPushButton
except ModuleNotFoundError as exc:
    if exc.name not in ("PySide6", "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets"):
        raise
    Editor = None

from moviemaker.pipeline import find_ffmpeg
from moviemaker.pngcodec import read_png, write_png
from moviemaker.project import load_project
from moviemaker.smoke_checks import PROMPT, require_bundled_ffmpeg, verify_red_ball


def setUpModule():
    """取得済みのモデルの有無を、動かす PC に任せない（無い PC では、作成の代わりに取得の窓が出る）。"""
    for name in ("model_ready", "translator_ready", "writer_ready"):
        ready = patch(f"moviemaker.first_setup.{name}", return_value=True)
        ready.start()
        unittest.addModuleCleanup(ready.stop)
    # 最初に選ばれる生成モデルは、AI の準備の結果で変わる。ここでは、まだ無い PC に決める
    state = patch("moviemaker.getting_started.ai_state", return_value=("", "AI の準備がまだです。"))
    state.start()
    unittest.addModuleCleanup(state.stop)


@unittest.skipIf(Editor is None, "Desktop UI requires PySide6")
class TestDesktop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        settings = self.root / "editor-test.ini"
        self.enterContext(patch("moviemaker.desktop.QSettings",
                                side_effect=lambda *_: QSettings(str(settings), QSettings.Format.IniFormat)))
        self.w = Editor()
        self.addCleanup(self._close)
        self.w.show()
        self.app.processEvents()
        self.paths = [self._image(name, rgb) for name, rgb in (
            ("最初", (240, 12, 22)), ("中間", (8, 170, 32)), ("最後", (25, 30, 244)),
        )]

    def test_adopted_icon_is_used_by_the_application_and_editor(self):
        from PySide6.QtGui import QIcon
        path = Path(__file__).resolve().parent / "moviemaker/app-icon.png"
        expected = QIcon(str(path)).pixmap(64, 64).toImage()
        self.assertFalse(expected.isNull())
        for icon in (self.app.windowIcon(), self.w.windowIcon()):
            self.assertFalse(icon.isNull())
            self.assertEqual(icon.pixmap(64, 64).toImage(), expected)

    def test_chat_video_duration_is_validated_before_starting(self):
        self.w.artwork = self.paths[0]
        for engine, limit in (("wan",180),("wan22",60),("vace",60),("ltx",60)):
            self.w.video_mode.setCurrentIndex(self.w.video_mode.findData(engine))
            self.w.video_mode.activated.emit(self.w.video_mode.currentIndex())  # 画面で選んだときと同じに、選んだ物を覚えさせる
            for prompt, expected in (
                ("待機 -2秒",None), ("待機 − 2秒",None), ("待機 －２秒",None),
                ("待機 2.5秒",None), ("待機 ２．５秒",None),
                ("待機 0秒",None), (f"待機 {limit+1}秒",None),
                ("待機",4), ("待機 ２ 秒・30fps",2),
                (f"待機 {limit}秒",limit), ("待機 2秒、3秒",2),
            ):
                with self.subTest(engine=engine,prompt=prompt):
                    with patch.object(self.w,"start_instruction") as start, \
                            patch.object(self.w.conversation,"post",wraps=self.w.conversation.post) as post:
                        self.w.chat.input.setPlainText(prompt)
                        self.w.chat.send()
                    if expected is None:
                        start.assert_not_called()
                        self.assertEqual(post.call_count,2)
                        self.assertRegex(post.call_args.args[0],r"秒数は整数|1〜\d+秒")
                    else:
                        start.assert_called_once()
                        req = start.call_args.args[0]
                        self.assertEqual((req.engine,req.seconds),(engine,expected))
                        if "30fps" in prompt:
                            self.assertEqual(req.fps,30)

    def test_chat_preserves_previous_generation_request_while_exporting(self):
        w = self.w
        w.artwork = self.paths[0]
        def send(text):
            w.chat.input.setPlainText(text)
            w.chat.send()
        w.video_mode.setCurrentIndex(w.video_mode.findData("ltx"))
        with patch.object(w, "start_instruction") as start:
            send("待機、3秒")
            start.assert_called_once()
        previous = w.video_draft
        self.assertEqual((previous.engine,previous.seconds),("ltx",3))
        w.video_mode.setCurrentIndex(w.video_mode.findData("vace"))
        for prompt in ("新しい待機、4秒","同じ条件で生成"):
            with self.subTest(prompt=prompt):
                w.video_draft = previous
                with patch.object(w,"job",object()), patch.object(w,"start_instruction",wraps=w.start_instruction) as start:
                    send(prompt)
                    self.assertIs(w.video_draft,previous)
                    self.assertIn("書き出しが終わってから", w.conversation.entries[-1]["content"])
                    start.assert_not_called()
        with patch.object(w,"start_instruction") as start:
            send("同じ条件で生成")
            req = start.call_args.args[0]
            self.assertEqual((req.engine,req.prompt,req.seconds,req.reference),
                             ("vace",previous.prompt,3,previous.reference))
            send("新しい待機、4秒")
            self.assertEqual(start.call_args.args[0].seconds,4)


    def test_chat_standalone_duration_does_not_require_japanese_translation(self):
        from moviemaker.generate_ai import translate
        for engine in ("wan","wan22","vace","ltx"):
            self.w.video_mode.setCurrentIndex(self.w.video_mode.findData(engine))
            self.w.artwork = "" if engine == "wan" else self.paths[0]
            for original in ("2秒。wave slowly", "2 seconds: wave slowly", "wave slowly; 2秒"):
                with self.subTest(engine=engine, original=original):
                    with patch.object(self.w,"start_instruction") as start, patch("moviemaker.generate_ai.translator_assets",side_effect=AssertionError("translator called")):
                        self.w.chat.input.setPlainText(original)
                        self.w.chat.send()
                        start.assert_called_once()
                        req = start.call_args.args[0]
                        self.assertEqual((req.engine,req.seconds,req.prompt),(engine,2,"wave slowly"))
                        self.assertEqual(translate(req.prompt),"wave slowly")
                        self.assertEqual(self.w.conversation.entries[-1]["content"],original)
        self.w.video_mode.setCurrentIndex(self.w.video_mode.findData("wan"))
        with patch.object(self.w,"start_instruction") as start:
            self.w.chat.input.setPlainText("hold for 2 seconds, then blink")
            self.w.chat.send()
            req = start.call_args.args[0]
            self.assertEqual((req.seconds,req.prompt),(4,"hold for 2 seconds, then blink"))

    def _finish_request(self, **changes):
        """作成が終わった直後の画面を作る（生成そのものは動かさない）。"""
        from moviemaker.instruction import Request
        values = dict(prompt="夕焼けの空で赤いボールが右へ進む", source=None, seconds=1, fps=8,
                      destination=str(self.root / "orig.mp4"))
        values.update(changes)
        req = Request(**values)
        job = SimpleNamespace(request=req, deleteLater=lambda: None)
        self.w._instruction_job = job
        self.w._idle_warning = ""
        self.w._instruction_result = (req.destination, "", False)
        with patch.object(self.w, "_show_playback"), \
                patch.object(self.w, "_preview_dialog", MagicMock()):
            self.w._instruction_finished()
        return req

    def _send_chat(self, text):
        self.w.chat.input.setPlainText(text)
        with patch.object(self.w, "start_instruction") as start, \
                patch.object(QFileDialog, "getOpenFileName", return_value=("", "")), \
                patch.object(QFileDialog, "getSaveFileName",
                             return_value=(str(self.root / "alt.mp4"), "")) as save:
            self.w.chat.send()
        return start, save

    def test_simple_remake_applies_the_change(self):
        from moviemaker.provider import ProceduralProvider
        def frames(prompt):
            return [md5(x.data).hexdigest() for x in ProceduralProvider().keyframes(prompt, 3, 96, 64, None)]
        for mode in ("portrait", "wan", "ltx"):
            with self.subTest(mode=mode):
                self.w.video_mode.setCurrentIndex(self.w.video_mode.findData(mode))
                self._finish_request()
                start, _ = self._send_chat("再生成 ボールを青にして左へ")
                start.assert_called_once()
                self.assertEqual(frames(start.call_args.args[0].prompt),
                                 frames("夕焼けの空で青いボールが右から左へ進む"))

    def test_simple_remake_without_effect_is_not_saved_again(self):
        for text in ("再生成", "別案", "再生成 もっと面白く", "再生成 ボールを赤に"):
            with self.subTest(text=text):
                self._finish_request()
                start, save = self._send_chat(text)
                start.assert_not_called()
                save.assert_not_called()
                reply = self.w.conversation.entries[-1]["content"]
                for word in ("同じ動画", "色", "向き", "背景"):
                    self.assertIn(word, reply)
        self._finish_request(source=self.paths[0])
        start, save = self._send_chat("再生成 青にして左へ")
        start.assert_not_called()
        save.assert_not_called()
        self.assertIn("元絵", self.w.conversation.entries[-1]["content"])

    def test_ai_remake_keeps_the_prompt_and_changes_the_seed(self):
        self.w.video_mode.setCurrentIndex(self.w.video_mode.findData("wan"))
        self._finish_request(engine="wan", prompt="海辺の灯台")
        start, _ = self._send_chat("再生成 夕暮れに")
        start.assert_called_once()
        req = start.call_args.args[0]
        self.assertEqual((req.prompt, req.seed), ("海辺の灯台。夕暮れに", 42))

    def test_completion_message_only_offers_what_works(self):
        for mode, changes, expected, absent in (
                ("portrait", {}, ("「再生成 夜にして」", "「動画編集で開く」", "「指示」タブ"), ()),
                ("wan", dict(engine="wan"), ("「再生成 夜にして」", "「動画編集で開く」", "そのまま指示"), ()),
                ("portrait", dict(source=self.paths[0]), ("「動画編集で開く」", "「指示」タブ"), ("再生成",)),
                ("ltx", dict(engine="ltx", reference=self.paths[0]), ("指示の全文", "「動画編集で開く」"), ("再生成",)),
                ("portrait", dict(engine="portrait", reference=self.paths[0]), ("変更点を送信", "「動画編集で開く」"), ("再生成",))):
            with self.subTest(mode=mode, changes=changes):
                self.w.video_mode.setCurrentIndex(self.w.video_mode.findData(mode))
                self._finish_request(**changes)
                text = next(x["content"] for x in reversed(self.w.conversation.entries)
                            if x["content"].startswith("作成しました"))
                for word in expected:
                    self.assertIn(word, text)
                for word in absent:
                    self.assertNotIn(word, text)

    def _close(self):
        # 開いたときの知らせの窓を残すと、あとの試験が、自分の窓と取り違える。
        for box in self.w.findChildren(QMessageBox):
            box.close()
        self.w.dirty = False
        self.w.close()

    def _image(self, name, rgb, size=(96, 64)):
        p = self.root / (name + ".png")
        write_png(str(p), *size, bytes(rgb) * (size[0] * size[1]))
        return str(p)

    def _end_export(self):
        deadline = time.monotonic() + 12
        while self.w.job is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertIsNone(self.w.job)

    def test_named_layout_and_theme_survive_restart(self):
        w = self.w
        w.instructions.prompt.setPlainText("夕焼け")
        w._compact_workspace()
        with patch("moviemaker.desktop.QInputDialog.getText", return_value=("編集/小", True)):
            w._save_layout()
        w._reset_workspace()
        self.assertFalse(w.assets_dock.isHidden())
        w.layouts_menu.actions()[0].trigger()
        self.assertTrue(w.assets_dock.isHidden())
        self.assertEqual(w.timeline.minimumHeight(), 96)
        self.assertEqual(w.instructions.prompt.toPlainText(), "夕焼け")
        for action in w.theme_group.actions():
            action.trigger()
            self.app.processEvents()
            self.assertTrue(action.isChecked())
        reopened = Editor()
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.styleSheet(), w.styleSheet())
        self.assertEqual(reopened.layouts_menu.actions()[0].text(), "編集/小")
        with patch("moviemaker.desktop.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            reopened.delete_layout_menu.actions()[0].trigger()
        self.assertFalse(reopened.layouts_menu.isEnabled())

    def test_toolbar_order_is_independent_of_file_menu(self):
        w = self.w
        def customize(dialog):
            items = dialog.findChild(QListWidget)
            items.setCurrentRow(1)
            next(b for b in dialog.findChildren(QPushButton) if b.text() == "上へ").click()
            items.item(1).setCheckState(Qt.CheckState.Unchecked)
            return 1
        with patch.object(QDialog, "exec", customize):
            w.toolbar_order.edit(w)
        self.assertEqual(w.toolbar_order.widget.actions()[0].text(), "開く")
        self.assertEqual(w.file_order.widget.actions()[0].text(), "新規")
        reopened = Editor()
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.toolbar_order.widget.actions()[0].text(), "開く")
        self.assertNotIn("新規", [a.text() for a in reopened.toolbar_order.widget.actions()])

    def test_start_actions_follow_preview_and_open_the_right_tab(self):
        w = self.w
        w.resize(700, 470)
        w.editor_dock.hide()
        self.app.processEvents()
        w.start_prompt.click()
        self.app.processEvents()
        self.assertTrue(w.instructions.prompt.hasFocus())
        self.assertTrue(w.preview.rect().contains(w.start_actions.geometry()))
        with patch.object(QFileDialog, "getOpenFileNames", return_value=(self.paths, "")):
            w.start_frames.click()
        self.assertFalse(w.start_actions.isVisible())
        self.assertEqual(w.edit_tabs.currentIndex(), 1)
        self.assertTrue(w.export_button.isEnabled())
        w.dirty = False
        w.new_project()
        self.assertTrue(w.start_actions.isVisible())

    def test_long_reference_keeps_remove_button_visible(self):
        w = self.w
        w.resize(700, 470)
        w.start_prompt.click()  # 「指示」の欄は、使い始めたときに出る
        form = w.instructions
        path = str(self.root / ("scene" * 40 + ".png"))
        with patch.object(QFileDialog, "getOpenFileName", return_value=(path, "")):
            form.pick_reference.click()
        self.app.processEvents()
        self.assertEqual(form.source_name.toolTip(), path)
        self.assertEqual(form.clear_reference.visibleRegion().boundingRect(), form.clear_reference.rect())
        form.clear_reference.click()
        self.assertTrue(form.source_name.isHidden())

    def test_both_mp4_dialogs_share_explicit_and_recent_folder_without_writing(self):
        from moviemaker.save_location import DEFAULT_VIDEO_FOLDER, RECENT_VIDEO_FOLDER
        w = self.w
        actual = self.root / "前回の動画"
        picked = self.root / "動画の場所"
        actual.mkdir()
        picked.mkdir()
        settings = w._settings
        settings.setValue(RECENT_VIDEO_FOLDER, str(actual))
        w.instructions.prompt.setPlainText("ファイル名に載せない指示")
        with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as dialog:
            w.instructions.choose_output()
            w.choose_export()
        for call in dialog.call_args_list:
            initial = Path(call.args[2])
            self.assertEqual(initial.parent, actual)
            self.assertRegex(initial.name, r"^MovieMaker_\d{8}_\d{6}\.mp4$")
            self.assertNotIn(w.instructions.prompt.toPlainText(), initial.name)
        self.assertEqual(list(actual.iterdir()), [])
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(picked)):
            w.video_folder_action.trigger()
        with patch.object(QFileDialog, "getExistingDirectory", return_value=""):
            w.video_folder_action.trigger()
        self.assertEqual(settings.value(DEFAULT_VIDEO_FOLDER, type=str), str(picked))
        settings.sync()
        reopened = Editor()
        self.addCleanup(reopened.close)
        with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as dialog:
            reopened.choose_export()
        self.assertEqual(Path(dialog.call_args.args[2]).parent, picked)
        picked.rmdir()
        with patch.object(QFileDialog, "getSaveFileName", return_value=("", "")) as dialog:
            reopened.choose_export()
        self.assertEqual(Path(dialog.call_args.args[2]).parent, actual)
        self.assertEqual(settings.value(RECENT_VIDEO_FOLDER, type=str), str(actual))

    def test_extensionless_conflict_is_rejected_in_both_dialogs_before_rendering(self):
        target = self.root / "同名.mp4"
        target.write_bytes(b"already here")
        self.w.instructions.prompt.setPlainText("上書きしない")
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(target.with_suffix("")), "")), \
                patch("moviemaker.desktop.QMessageBox.warning") as warning:
            self.w.instructions.choose_output()
            self.w.choose_export()
        self.assertEqual(warning.call_count, 2)
        for call in warning.call_args_list:
            self.assertIn("上書きしません", call.args[2])
        self.assertIsNone(self.w._instruction_job)
        self.assertIsNone(self.w.job)
        self.assertEqual(target.read_bytes(), b"already here")

    def test_saving_a_project_asks_before_replacing_the_name_with_the_added_ending(self):
        # 保存の窓は、打った名前（作品）しか確かめない。拡張子を足した「作品.json」が既にあれば、上書きの前に聞く。
        kept = self.root / "作品.json"
        kept.write_text("前の作品", encoding="utf8")
        buttons = QMessageBox.StandardButton
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(kept.with_suffix("")), "")), \
                patch("moviemaker.desktop.QMessageBox.question", return_value=buttons.No) as question:
            self.assertFalse(self.w.save_project())
            self.assertEqual(kept.read_text(encoding="utf8"), "前の作品")
            self.assertEqual(self.w.project_path, "")
            question.return_value = buttons.Yes
            self.assertTrue(self.w.save_project())
            self.assertEqual(question.call_count, 2)
            self.assertTrue(self.w.save_project())  # 保存先が決まったあとの保存では聞かない
            self.assertEqual(question.call_count, 2)
        self.assertIn("frames", kept.read_text(encoding="utf8"))

    def test_real_created_video_updates_recent_folder_and_history_opens_it(self):
        from moviemaker.save_location import DEFAULT_VIDEO_FOLDER, RECENT_VIDEO_FOLDER
        folder = self.root / "実際の保存先"
        folder.mkdir()
        output = folder / "自由に編集した名前.mp4"
        w = self.w
        w.instructions.prompt.setPlainText(PROMPT)
        w.instructions.seconds.setValue(1)
        w.instructions.fps.setValue(8)
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")):
            QTest.mouseClick(w.instructions.run_button, Qt.MouseButton.LeftButton)
        deadline = time.monotonic() + 18
        while w._instruction_job is not None and time.monotonic() < deadline:
            QTest.qWait(20)
        self.assertIsNone(w._instruction_job)
        self._close_playback(w)
        self.assertEqual(output.read_bytes()[4:8], b"ftyp")
        self.assertEqual(w._settings.value(RECENT_VIDEO_FOLDER, type=str), str(folder))
        self.assertIsNone(w._settings.value(DEFAULT_VIDEO_FOLDER))
        self.assertEqual(w._history_records[0]["path"], str(output))
        with patch("moviemaker.desktop.QDesktopServices.openUrl", return_value=True) as open_url:
            w.history_folder_button.click()
            self.assertEqual(Path(open_url.call_args.args[0].toLocalFile()), folder)

    def test_model_location_menu_shows_path_without_starting_download(self):
        with patch("moviemaker.desktop.shared_hub_dir", return_value=r"E:\LLM\huggingface"), \
                patch("moviemaker.desktop.QMessageBox") as box:
            self.w.model_location_action.trigger()
            text = box.call_args.args[2]
            self.assertIn(r"E:\LLM\huggingface", text)
            self.assertIn("編集・再生・MP4書き出しにモデルは不要", text)

    def test_catalog_separates_first_run_image_and_unverified_video(self):
        from moviemaker.model_catalog_view import ModelCatalogView
        dialog = ModelCatalogView(self.w)
        self.addCleanup(dialog.close)
        # 開いた直後は、アプリ内で取得できるモデルが選ばれていて、取得のボタンがすぐ押せる
        self.assertTrue(dialog.download.isEnabled())
        dialog.entries.setCurrentRow(0)
        self.assertIn("ダウンロード不要", dialog.details.text())
        self.assertFalse(dialog.source.isEnabled())
        from moviemaker.model_catalog import ENTRIES
        # 使えない物や、このアプリで動かない物の案内は並べない
        self.assertFalse([entry.label for entry in ENTRIES if entry.label in ("Stable Diffusion 1.5", "LTX-2.5")])
        dialog.entries.setCurrentRow(next(i for i, entry in enumerate(ENTRIES)
                                          if entry.model_id == "wan22-a14b"))
        self.assertIn("GPU の実機での画質と時間は未確認", dialog.details.text())
        self.assertTrue(dialog.download.isEnabled())
        self.assertIn("参照画像は不要", dialog.details.text())
        with patch("moviemaker.model_catalog_view.QDesktopServices.openUrl") as open_url:
            self.assertFalse(open_url.called)
            dialog.source.click()
            self.assertIn("Wan2.2-T2V-A14B-GGUF", open_url.call_args.args[0].toString())

    def test_workspace_docks_are_resizable_and_restore_until_reset(self):
        area = Qt.DockWidgetArea
        self.w.resize(1160, 760)
        for dock in (self.w.assets_dock, self.w.editor_dock, self.w.timeline_dock):
            self.assertTrue(dock.isHidden())  # 何も始めていない間は、空の欄を出さない
            self.w.panel_actions[dock].trigger()
        for _ in range(4):
            self.app.processEvents()
        original_width = self.w.preview.width()
        self.assertEqual(self.w.dockWidgetArea(self.w.editor_dock), area.RightDockWidgetArea)
        self.w.resizeDocks([self.w.assets_dock], [350], Qt.Orientation.Horizontal)
        self.app.processEvents()
        self.assertLess(self.w.preview.width(), original_width)
        self.w.resize(700, 470)
        self.w._compact_workspace()
        self.w._show_editor_tab(1)
        QTest.qWait(350)
        self.assertEqual(self.w.width(), 700)
        self.assertEqual(self.w.timeline.minimumHeight(), 96)
        self.assertTrue(self.w.assets_dock.isHidden())
        self.assertGreater(self.w.preview.width(), 180)
        self.assertFalse(self.w.export_button.visibleRegion().isEmpty())
        self.assertFalse(self.w.editor_dock.geometry().intersects(self.w.timeline_dock.geometry()),
                         (self.w.editor_dock.geometry(), self.w.timeline_dock.geometry(),
                          self.w.statusBar().geometry(), self.w.rect()))
        self.assertTrue(self.w.rect().contains(self.w.timeline_dock.geometry()))
        self.assertFalse(self.w.statusBar().geometry().intersects(self.w.timeline_dock.geometry()))
        self.assertTrue(self.w.rect().contains(self.w.editor_dock.geometry()))

        self.w.addDockWidget(area.LeftDockWidgetArea, self.w.editor_dock)
        self.w.close()
        self.w._settings.sync()
        reopened = Editor()
        self.addCleanup(reopened.close)
        reopened.show()
        self.app.processEvents()
        self.assertEqual(reopened.dockWidgetArea(reopened.editor_dock), area.LeftDockWidgetArea)
        self.assertTrue(reopened.assets_dock.isHidden())
        self.assertEqual(reopened.timeline.minimumHeight(), 96)
        reopened._reset_workspace()
        self.assertEqual(reopened.timeline.minimumHeight(), 126)
        self.app.processEvents()
        self.assertEqual(reopened.dockWidgetArea(reopened.editor_dock), area.RightDockWidgetArea)
        self.assertEqual(reopened.dockWidgetArea(reopened.timeline_dock), area.BottomDockWidgetArea)
        self.assertFalse(reopened.assets_dock.isHidden())
        self.assertTrue(reopened.work_progress.isHidden())
        reopened.history_action.trigger()
        self.app.processEvents()
        self.assertTrue(reopened.history_panel.isVisible())
        self.assertEqual(reopened.dockWidgetArea(reopened.history_dock), area.RightDockWidgetArea)
        reopened.tabifyDockWidget(reopened.editor_dock, reopened.history_dock)
        reopened.editor_dock.raise_()
        self.app.processEvents()
        self.assertTrue(reopened.history_dock.visibleRegion().isEmpty())
        reopened.history_action.trigger()
        self.app.processEvents()
        self.assertFalse(reopened.history_dock.visibleRegion().isEmpty())

        reopened._float_panel(reopened.editor_dock)
        self.app.processEvents()
        self.assertTrue(reopened.editor_dock.isFloating())
        reopened._move_panel(reopened.editor_dock, area.LeftDockWidgetArea)
        self.app.processEvents()
        self.assertFalse(reopened.editor_dock.isFloating())
        self.assertEqual(reopened.dockWidgetArea(reopened.editor_dock), area.LeftDockWidgetArea)

    def test_minimum_window_keeps_segment_controls_readable(self):
        self.w.edit_tabs.setCurrentIndex(1)
        self.w.resize(self.w.minimumSize())
        self.w.add_frames(self.paths)
        self.app.processEvents()
        self.assertGreaterEqual(self.w.seconds.height(), 30)
        self.assertGreaterEqual(self.w.transition.height(), 30)
        self.assertLess(self.w.seconds.geometry().bottom(), self.w.transition.geometry().top())
        self.assertTrue(self.w.play_preview.isVisible())
        self.assertFalse(self.w.export_button.visibleRegion().isEmpty())
        self.assertFalse(self.w.fps.visibleRegion().isEmpty())
        self.assertGreaterEqual(self.w.timeline.height(), 126)

    def test_mixed_timeline_uses_same_unscaled_canvas_for_preview_and_export(self):
        try:
            ffmpeg = find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        from moviemaker.frames import fill_rect, solid
        from moviemaker.pipeline import make_from_keyframes
        dimensions = ((121, 72), (74, 125))
        colors = ((22, 32, 45), (124, 134, 145))
        sources, originals = [], []
        for i, ((width, height), color) in enumerate(zip(dimensions, colors)):
            frame = solid(width, height, color)
            x, y = width // 2 - 10, height // 2 - 10
            fill_rect(frame, x, y, x + 20, y + 20, (255, 0, 0))
            path = self.root / f"mixed-{i}.png"
            write_png(str(path), width, height, frame.data)
            sources.append(path)
            originals.append(frame)
        original_files = [source.read_bytes() for source in sources]
        self.w.edit_tabs.setCurrentIndex(1)
        self.w.add_frames([str(source) for source in sources])
        self.w.transition.setCurrentIndex(self.w.transition.findData("cut"))
        state = self.w._project()
        dest = self.root / "mixed-output.mp4"
        errors = []
        with patch.object(self.w, "preview_error", side_effect=errors.append), \
                patch.object(self.w, "export_error", side_effect=errors.append), \
                patch("moviemaker.desktop.make_from_keyframes", wraps=make_from_keyframes) as make:
            QTest.mouseClick(self.w.play_preview, Qt.MouseButton.LeftButton)
            self._end_export()
            self.assertFalse(errors)
            dialog = self.w._preview_dialog
            self.assertIsNotNone(dialog)
            self.addCleanup(lambda: dialog.reject() if self.w._preview_dialog is dialog else None)
            preview = self.root / "preview.mp4"
            preview.write_bytes((Path(self.w._preview_temp.name) / "preview.mp4").read_bytes())
            dialog.reject()
            self.w.export_to(str(dest))
            self._end_export()
            self.assertFalse(errors)
        self.assertEqual(make.call_count, 2)
        for call in make.call_args_list:
            self.assertFalse(call.kwargs["flicker_fix"])
            for original, output in zip(originals, call.args[0]):
                self.assertEqual((output.width, output.height), (122, 126))
                dx = (output.width - original.width) // 2
                dy = (output.height - original.height) // 2
                for yy in range(output.height):
                    for xx in range(output.width):
                        sx = min(max(0, xx - dx), original.width - 1)
                        sy = min(max(0, yy - dy), original.height - 1)
                        self.assertEqual(output.pixel(xx, yy), original.pixel(sx, sy))
        for i, video in enumerate((preview, dest)):
            subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(video), "-threads", "1",
                 str(self.root / f"mixed-decoded-{i}-%d.png")],
                check=True, capture_output=True, timeout=15)
            decoded = sorted(self.root.glob(f"mixed-decoded-{i}-*.png"))
            self.assertEqual(len(decoded), 2)
            for file, color in zip(decoded, colors):
                width, height, rgb = read_png(str(file))
                self.assertEqual((width, height), (122, 126))
                self.assertTrue(all(abs(a - b) < 12 for a, b in zip(rgb[:3], color)))
                red = [(n % width, n // width) for n in range(width * height)
                       if rgb[3*n] > 180 and max(rgb[3*n+1:3*n+3]) < 90]
                self.assertTrue(red)
                xs, ys = zip(*red)
                self.assertLessEqual(abs(max(xs) - min(xs) + 1 - 20), 2)
                self.assertLessEqual(abs(max(ys) - min(ys) + 1 - 20), 2)
        self.assertEqual(self.w._project(), state)
        self.assertEqual([source.read_bytes() for source in sources], original_files)

    def test_oversized_timeline_preserves_prior_export_without_shrinking(self):
        first = self._image("small", (255, 0, 0))
        second = self._image("too-wide", (0, 255, 0), (4097, 16))
        self.w.add_frames([first, second])
        dest = self.root / "existing.mp4"
        dest.write_bytes(b"untouched")
        with patch.object(self.w, "export_error") as error:
            self.w.export_to(str(dest))
            self._end_export()
            self.assertIn("縮めず書き出せる", error.call_args.args[0])
        self.assertEqual(dest.read_bytes(), b"untouched")

    def test_native_reference_camera_retains_landscape_and_portrait_pixels(self):
        try:
            ffmpeg = find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        from moviemaker.frames import fill_rect, solid
        for width, height in ((120, 72), (73, 121)):
            with self.subTest(width=width, height=height):
                reference = self.root / f"ref-{width}.png"
                original = solid(width, height, (0, 0, 0))
                x, y = width // 2 - 10, height // 2 - 10
                fill_rect(original, x, y, x + 20, y + 20, (255, 0, 0))
                write_png(str(reference), width, height, original.data)
                original_bytes = reference.read_bytes()
                dest = reference.with_suffix(".mp4")
                w = self.w
                with patch.object(QFileDialog, "getOpenFileName", return_value=(str(reference), "")):
                    QTest.mouseClick(w.instructions.pick_reference, Qt.MouseButton.LeftButton)
                w.instructions.prompt.setPlainText("元絵を使ったカメラ")
                w.instructions.seconds.setValue(1)
                w.instructions.fps.setValue(8)
                with patch.object(QFileDialog, "getSaveFileName", return_value=(str(dest), "")):
                    QTest.mouseClick(w.instructions.run_button, Qt.MouseButton.LeftButton)
                self.assertIsNotNone(w._instruction_job)
                self._wait_for(lambda: w._instruction_job is None)
                self.assertEqual(reference.read_bytes(), original_bytes)
                subprocess.run(
                    [ffmpeg, "-v", "error", "-i", str(dest), "-threads", "1",
                     str(self.root / f"decode-{width}-%d.png")],
                    check=True, capture_output=True, timeout=15)
                decoded = sorted(self.root.glob(f"decode-{width}-*.png"))
                self.assertEqual(len(decoded), 8)
                sizes = []
                for image in decoded:
                    dw, dh, rgb = read_png(str(image))
                    self.assertEqual((dw, dh), (width + width % 2, height + height % 2))
                    red = [(i % dw, i // dw) for i in range(dw * dh)
                           if rgb[3*i] > 180 and max(rgb[3*i+1:3*i+3]) < 90]
                    self.assertTrue(red)
                    xs, ys = zip(*red)
                    dimensions = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
                    self.assertLessEqual(abs(dimensions[0] - dimensions[1]), 2)
                    sizes.append(dimensions)
                self.assertGreater(sizes[0][0], sizes[-1][0])
                self.assertLessEqual(abs(sizes[-1][0] - 20), 2)
                self.assertLessEqual(abs(sizes[-1][1] - 20), 2)

    def test_native_instruction_creates_video_and_retains_history(self):
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        w = self.w
        self.assertFalse(w.instructions.prompt.isVisible())
        w.start_prompt.click()  # 「指示」の欄は、使い始めたときに出る
        w.instructions.engine.setCurrentIndex(w.instructions.engine.findData("simple"))  # AI の準備がある PC でも同じにする
        self.assertEqual(w.edit_tabs.tabText(w.edit_tabs.currentIndex()), "指示")
        self.assertTrue(w.instructions.prompt.isVisible())
        self.assertFalse(w.work_progress.isFloating())
        self.assertFalse(w.work_progress.isVisible())
        self.assertFalse(w.instructions.run_button.isEnabled())
        self.assertFalse(w.history_panel.isVisible())
        w.instructions.prompt.setPlainText(PROMPT)
        w.instructions.seconds.setValue(1)
        w.instructions.fps.setValue(8)
        w.instructions.select_canvas((320, 180))
        dest = self.root / "指示結果.mp4"
        stages = []
        launched = w.start_instruction
        def start(req):
            launched(req)
            w._instruction_job.stage.connect(lambda title, detail: stages.append(title))
        # Observe the worker through its real signal at its entry point.
        w.instructions.requested.disconnect(w.start_instruction)
        w.instructions.requested.connect(start)
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(dest), "")):
            QTest.mouseClick(w.instructions.run_button, Qt.MouseButton.LeftButton)
        self.assertIsNotNone(w._instruction_job)
        self.assertTrue(w.work_progress.isVisible())
        self._wait_for(lambda: w._instruction_job is None)
        self._close_playback(w)
        verify_red_ball(dest)
        self.assertIn("キーフレーム", stages)
        self.assertIn("補完", stages)
        self.assertEqual(stages[-1], "書き出し")
        self.assertFalse(w.work_progress.isVisible())
        self.assertTrue(w.history_panel.isVisible())
        self.assertFalse(w.preview.pixmap().isNull())
        self.assertEqual(w.metadata.text(), "作成した動画のサムネイル")
        reopened = Editor()
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.history_list.count(), 1)
        self.assertEqual(reopened._history_records[0]["path"], str(dest))
        self.assertEqual(w.paths, [])

    def test_motion_oracle_rejects_ftyp_only_and_static_container(self):
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        from moviemaker.frames import Frame
        from moviemaker.pipeline import _encode
        fake = self.root / "header.mp4"
        fake.write_bytes(b"\0\0\0\x10ftypfakefake")
        self.assertEqual(fake.read_bytes()[4:8], b"ftyp")
        with self.assertRaisesRegex(ValueError, "デコード"):
            verify_red_ball(fake)
        static = self.root / "static.mp4"
        frame = Frame(320, 180, bytes([220, 16, 10]) * (320 * 180))
        _encode([frame] * 8, 8, str(static), str(self.root))
        with self.assertRaisesRegex(ValueError, "移動"):
            verify_red_ball(static)

    def test_motion_oracle_rejects_a_real_video_in_the_wrong_direction(self):
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        from moviemaker.pipeline import make_animation
        wrong = self.root / "wrong.mp4"
        make_animation(PROMPT.replace("右から左", "左から右"), str(wrong),
                       seconds=1, fps=8, width=320, height=180)
        with self.assertRaisesRegex(ValueError, "移動"):
            verify_red_ball(wrong)

    def test_packaged_ffmpeg_cannot_be_satisfied_by_runner_ffmpeg(self):
        binaries = self.root / "imageio_ffmpeg" / "binaries"
        binaries.mkdir(parents=True)
        bundled = binaries / "ffmpeg-win.exe"
        bundled.touch()
        runner = self.root / "system-runner-ffmpeg.exe"
        runner.touch()
        self.assertEqual(require_bundled_ffmpeg(self.root, bundled), str(bundled.resolve()))
        with self.assertRaisesRegex(RuntimeError, "同梱"):
            require_bundled_ffmpeg(self.root, runner)

    def _finish_fake_job(self, req):
        """ワーカーを動かさずに、作成の開始から完了までの画面の処理を通す。"""
        with patch("moviemaker.desktop.InstructionJob", side_effect=lambda req, _: MagicMock(request=req)), \
                patch("moviemaker.getting_started.needs_setup", return_value=False), \
                patch("moviemaker.getting_started.video_model_blocked", return_value=""):
            self.w.start_instruction(req)
        self.w._instruction_result = (req.destination, "", False)
        with patch.object(self.w, "_show_playback"), \
                patch.object(self.w, "_preview_dialog", MagicMock()):
            self.w._instruction_finished()

    def test_downloaded_model_is_named_by_its_method_not_by_its_snapshot_folder(self):
        from moviemaker.instruction import Request
        snapshot = self.root / "models--Wan-AI" / "snapshots" / ("0123456789abcdef" * 3)[:40]
        own = self.root / "my-wan-folder"
        for path, profile, name in ((snapshot, "wan22-a14b", "Wan 2.2 A14B"), (own, "", "my-wan-folder")):
            with self.subTest(profile=profile):
                dest = self.root / f"{name}.mp4"
                dest.write_bytes(b"video")
                req = Request("波が打ち寄せる", None, 4, 16, str(dest), size=(640, 360), engine="wan14" if profile else "wan",
                              model_path=str(path), model_profile=profile)
                self._finish_fake_job(req)
                started = [e["content"] for e in self.w.conversation.entries
                           if e["content"].startswith("作成中")][-1]
                self.assertEqual(started, f"作成中  {name}  4秒  シード {req.seed}")
                self.assertEqual(self.w.history_list.item(0).text(),
                                 f"{dest.name}  ·  {name}  波が打ち寄せる")
                reopened = Editor()
                self.addCleanup(reopened.close)
                self.assertEqual(reopened.history_list.item(0).text(),
                                 f"{dest.name}  ·  {name}  波が打ち寄せる")

    def test_stop_instruction_keeps_previous_file(self):
        from moviemaker.instruction import Request
        from moviemaker.pipeline import Stage
        import threading
        waiting = threading.Event()
        release = threading.Event()
        dest = self.root / "keep.mp4"
        prior = b"preexisting safe output"
        dest.write_bytes(prior)

        def slow(prompt, out, **kwargs):
            waiting.set()
            release.wait(4)
            kwargs["on_stage"](Stage("サムネイル", "途中"))
            Path(out).write_bytes(b"does not replace the previous file")

        with patch("moviemaker.instruction.make_animation", side_effect=slow):
            self.w.start_instruction(Request("stop", None, 1, 8, str(dest)))
            self.assertTrue(waiting.wait(2))
            QTest.mouseClick(self.w.instructions.stop_button, Qt.MouseButton.LeftButton)
            release.set()
            self._wait_for(lambda: self.w._instruction_job is None)
        self.assertEqual(dest.read_bytes(), prior)
        self.assertEqual(self.w.history_list.count(), 0)
        self.assertIn("作成を停止しました", self.w.statusBar().currentMessage())

    def test_native_window_clicks_and_old_project_format(self):
        self.assertTrue(self.w.preview.isVisible())
        self.assertFalse(self.w.export_button.isEnabled())
        with patch.object(QFileDialog, "getOpenFileNames", return_value=(self.paths, "")):
            self.w.import_action.trigger()
        self.assertEqual(self.w.timeline.count(), 3)
        self.assertFalse(self.w.preview.pixmap().isNull())
        item = self.w.timeline.item(1)
        QTest.mouseClick(self.w.timeline.viewport(), Qt.MouseButton.LeftButton,
                         pos=self.w.timeline.visualItemRect(item).center())
        self.assertEqual(self.w.assets.currentRow(), 1)
        self.assertEqual(self.w.segment_label.text(), "02  →  03")
        QTest.mouseClick(self.w.prev, Qt.MouseButton.LeftButton)
        self.assertEqual(self.w.paths, [self.paths[1], self.paths[0], self.paths[2]])
        self.w.seconds.setValue(1.75)
        self.w.transition.setCurrentIndex(self.w.transition.findData("dissolve"))
        self.w.fps.setValue(30)
        p = str(self.root / "作品.json")
        self.w.save_to(p)
        old_reader = load_project(p)
        self.assertEqual(old_reader.fps, 30)
        self.assertEqual(old_reader.segment_seconds, [1.75, 1.0])
        self.assertEqual(old_reader.transitions, ["dissolve", "inbetween"])
        self.w.load_from(p)
        self.assertEqual(self.w.paths, old_reader.frame_paths)
        self.assertFalse(self.w.dirty)

    def test_atelier_import_app_and_mixed_invalid_batch_does_not_edit(self):
        (self.root / "manifest.json").write_text(json.dumps({
            "format": "atelier.keyframes.v1", "size": [96, 64],
            "stages": [{"name": f"工程 {i}", "file": Path(p).name} for i, p in enumerate(self.paths)],
            "final": Path(self.paths[-1]).name,
        }), encoding="utf-8")
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.root)):
            self.w.atelier_action.trigger()
        self.assertEqual(self.w.paths, self.paths)
        with self.assertRaises(ValueError):
            self.w.add_frames([self.paths[0], str(self.root / "broken.png")])
        self.assertEqual(self.w.paths, self.paths)
        self.w.select(1)
        QTest.mouseClick(self.w.remove, Qt.MouseButton.LeftButton)
        self.assertEqual(self.w.paths, [self.paths[0], self.paths[2]])
        self.assertEqual(len(self.w.segments), 1)

    def test_unfinished_one_frame_project_can_be_saved_and_resumed(self):
        self.w.add_frames(self.paths[:1])
        dest = str(self.root / "途中.json")
        self.w.save_to(dest)
        self.assertFalse(self.w.dirty)
        self.w.new_project()
        self.assertFalse(self.w.paths)
        self.w.load_from(dest)
        self.assertEqual(self.w.paths, self.paths[:1])
        self.assertFalse(self.w.export_button.isEnabled())
        with self.assertRaisesRegex(ValueError, "2 枚以上"):
            load_project(dest)

    def _create_simple_video(self, name="作成.mp4", prompt="海辺で緑のボールが跳ねる"):
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        dest = str(self.root / name)
        self.w.start_instruction(Request(prompt, None, 1, 8, dest, seed=73))
        self._wait_for(lambda: self.w._instruction_job is None)
        self.assertEqual(self.w._instruction_result, (dest, "", False))
        self._close_playback(self.w)
        return dest

    def _reopen(self, path):
        other = Editor()
        self.addCleanup(lambda: (setattr(other, "dirty", False), other.close()))
        other.show()
        other.load_from(path)
        self.app.processEvents()
        return other

    def test_created_video_and_its_request_survive_save_and_reopen(self):
        video = self._create_simple_video()
        # 保存先の無いプロジェクトでは、動画を作っただけで未保存の印を付けない（動画は作った場所に残る）。
        self.assertFalse(self.w.dirty)
        self.assertNotIn("*", self.w.windowTitle())
        dest = str(self.root / "作品.json")
        with patch.object(QFileDialog, "getSaveFileName", return_value=(dest, "")):
            self.assertTrue(self.w.save_project())
        self.assertFalse(self.w.dirty)

        other = self._reopen(dest)
        self.assertEqual(other.last_video, video)
        self.assertEqual(other.last_request, self.w.last_request)
        self.assertFalse(other._created_preview.isNull())
        self.assertFalse(other.preview.pixmap().isNull())
        self.assertFalse(other.start_actions.isVisible())
        self.assertIn("作成.mp4", other.chat.title.text())
        self.assertFalse(other.dirty)

        # 新規にしたら、前の作品の動画を次の保存へ持ち込まない。
        other.new_project()
        self.assertEqual(other.last_video, "")
        self.assertFalse(hasattr(other, "last_request"))
        self.assertTrue(other.start_actions.isVisible())

    def test_missing_video_is_reported_and_its_request_is_kept(self):
        video = self._create_simple_video()
        dest = str(self.root / "作品.json")
        self.w.save_to(dest)
        os.remove(video)
        other = self._reopen(dest)
        self.assertEqual(other.last_video, "")
        self.assertTrue(other._created_preview.isNull())
        self.assertIn("見つかりません", other.statusBar().currentMessage())
        # 知らせは、ファイル名を先に、フォルダーを後ろに書く（長い場所でファイル名が隠れないように）。
        self.assertIn(f"{Path(video).name}（場所: {Path(video).parent}）", other.statusBar().currentMessage())
        # 動画の無い間に保存し直しても、場所と指示は失わない。
        other.save_to(dest)
        saved = load_project(dest, allow_incomplete=True)
        self.assertEqual(saved.last_video, video)
        self.assertEqual(saved.last_request["prompt"], "海辺で緑のボールが跳ねる")

    def test_portrait_plan_is_restored_with_the_request(self):
        from moviemaker.motion_plan import MotionPlan
        video = self.root / "待機.mp4"
        video.touch()
        self.w.last_video = str(video)
        self.w.last_request = Request(
            "待機", None, 4, 24, str(video), engine="portrait", reference=self.paths[0],
            plan=MotionPlan("0" * 64, (1, 2, 3, 4), 1, True, 4))
        dest = str(self.root / "待機.json")
        self.w.save_to(dest)
        other = self._reopen(dest)
        self.assertEqual(other.last_request, self.w.last_request)
        self.assertEqual(other.artwork, self.paths[0])

    def test_unregistered_model_folder_is_not_restored(self):
        video = self.root / "動画.mp4"
        video.touch()
        self.w.last_video = str(video)
        self.w.last_request = Request("海", None, 4, 24, str(video), engine="wan",
                                      model_path="/somewhere/model", model_profile="wan21-diffusers")
        dest = str(self.root / "動画.json")
        self.w.save_to(dest)
        request = self._reopen(dest).last_request
        self.assertEqual((request.model_path, request.model_profile), ("", ""))

    def test_unusable_request_and_unknown_items_do_not_block_opening(self):
        video = self._real_video()  # 中身を確かめて戻すので、本物の動画を置く。
        dest = self.root / "後の版.json"
        dest.write_text(json.dumps({
            "frames": [Path(self.paths[0]).name], "fps": 24, "segments": [],
            "last_video": video.name, "last_request": {"prompt": 5}, "future": 1,
        }), encoding="utf-8")
        other = self._reopen(str(dest))
        self.assertEqual(other.paths, self.paths[:1])
        self.assertEqual(other.last_video, str(video))
        self.assertFalse(hasattr(other, "last_request"))
        # 知らせが 2 つ以上のときは、状態の欄に件数を出し、窓に 1 つずつ出す。
        self.assertIn("2 件", other.statusBar().currentMessage())
        notice = other.findChild(QMessageBox).text()
        self.assertIn("future", notice)
        self.assertIn("指示", notice)

    def test_settings_only_project_is_saved(self):
        """コマも動画も無いプロジェクトも、設定（fps）だけを保存できる。"""
        self.w.fps.setValue(30)
        self.assertTrue(self.w.dirty)
        dest = self.root / "空.json"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(dest), "")) as dialog:
            self.assertTrue(self.w.save_project())
        dialog.assert_called_once()
        self.assertEqual(json.loads(dest.read_text(encoding="utf-8")),
                         {"frames": [], "fps": 30, "segments": []})
        self.assertFalse(self.w.dirty)
        self.assertIn("保存しました", self.w.statusBar().currentMessage())

    def test_project_can_be_saved_over_after_removing_every_frame(self):
        self.w.add_frames(self.paths[:2])
        dest = self.root / "二枚.json"
        self.w.save_to(str(dest))
        for _ in range(2):
            self.w.select(0)
            QTest.mouseClick(self.w.remove, Qt.MouseButton.LeftButton)
        self.assertEqual(self.w.paths, [])
        self.assertTrue(self.w.dirty)
        with patch.object(QFileDialog, "getSaveFileName") as dialog:
            self.assertTrue(self.w.save_project())
        dialog.assert_not_called()
        self.assertEqual(json.loads(dest.read_text(encoding="utf-8"))["frames"], [])
        self.assertFalse(self.w.dirty)

    def test_closing_empty_changed_project_with_save_stores_it_and_closes(self):
        """閉じるときの確認で「保存」を選んだら、空のプロジェクトでも保存先を聞いて閉じる。"""
        self.w.fps.setValue(30)
        dest = self.root / "閉じる前.json"
        with patch.object(QMessageBox, "question",
                          return_value=QMessageBox.StandardButton.Save) as question, \
                patch.object(QFileDialog, "getSaveFileName", return_value=(str(dest), "")) as dialog:
            self.assertTrue(self.w.close())
        question.assert_called_once()
        dialog.assert_called_once()
        self.assertFalse(self.w.isVisible())
        self.assertEqual(json.loads(dest.read_text(encoding="utf-8"))["fps"], 30)

    def _idle_view(self, made=None, reference=""):
        """待機の画面の代わり。開いている間に made の動画を作ったことにする。"""
        class View:
            def __init__(self, parent=None):
                self.last_idle, self.reference, self.brief = None, reference, MagicMock()

            def set_reference(self, path):
                self.reference = path

            def portrait(self, *args, **kwargs):
                return None

            def open_chat(self):
                return None

            def findChildren(self, kind):
                return []

            def exec(self):
                if made is not None:
                    self.last_idle = Path(made)

            def deleteLater(self):
                return None

        return patch("moviemaker.story_view.StoryView", View)

    def test_idle_made_in_the_idle_view_marks_the_project_changed(self):
        with self._idle_view():  # 作らずに閉じた
            self.w.open_idle("待機", self.paths[0])
        self.assertFalse(self.w.dirty)
        # 未保存の印が付くのは、保存先のあるプロジェクト（保存先が無いときは、閉じても失う物が無い）。
        self.w.save_to(str(self.root / "待機.json"))
        made = self.root / "待機.mp4"
        made.touch()
        with self._idle_view(made, self.paths[0]):
            self.w.open_idle("待機", self.paths[0])
        self.assertEqual(self.w.last_video, str(made))
        self.assertTrue(self.w.dirty)
        self.assertIn("*", self.w.windowTitle())

    def test_idle_variant_from_the_idle_view_marks_the_saved_project_changed(self):
        first, variant = self.root / "待機.mp4", self.root / "待機-別案1.mp4"
        for video in (first, variant):
            video.touch()
        first.with_suffix(".motion.json").write_text("{}", encoding="utf-8")
        self.w.video_mode.setCurrentIndex(self.w.video_mode.findData("portrait"))
        self.w.last_video, self.w.last_illustration = str(first), self.paths[0]
        dest = str(self.root / "待機.json")
        self.w.save_to(dest)
        with patch("moviemaker.chat.story_command", return_value="作成しました。"):
            with self._idle_view(first):  # 別案を作らずに閉じた
                self.assertEqual(self.w.chat_command("右を見て"), "")
            self.assertFalse(self.w.dirty)
            with self._idle_view(variant):
                self.assertEqual(self.w.chat_command("右を見て"), "")
        self.assertEqual(self.w.last_video, str(variant))
        self.assertTrue(self.w.dirty)
        self.assertIn("*", self.w.windowTitle())
        self.w.save_to(dest)
        self.assertEqual(load_project(dest, allow_incomplete=True).last_video, str(variant))

    def test_reference_art_of_the_idle_view_survives_save_and_reopen(self):
        """待機の画面で作った動画は指示を持たないので、資料絵の場所を別に保存し、開き直しても別案を頼める。"""
        made = self._real_video("待機.mp4")
        made.with_suffix(".motion.json").write_text("{}", encoding="utf-8")
        with self._idle_view(made, self.paths[0]):
            self.w.open_idle("待機", self.paths[0])
        dest = self.root / "待機.json"
        self.w.save_to(str(dest))
        self.assertEqual(json.loads(dest.read_text(encoding="utf-8"))["last_illustration"],
                         Path(self.paths[0]).name)
        other = self._reopen(str(dest))
        self.assertEqual((other.last_video, other.last_illustration, other.artwork),
                         (str(made), self.paths[0], ""))
        other.video_mode.setCurrentIndex(other.video_mode.findData("portrait"))
        seen = []
        with patch("moviemaker.chat.story_command",
                   side_effect=lambda view, raw: seen.append((view.reference, view.last_idle)) or "生成中"), \
                self._idle_view(), patch.object(other, "open_studio") as studio:
            self.assertEqual(other.chat_command("右を見て"), "")
        self.assertEqual(seen, [(self.paths[0], made)])
        studio.assert_not_called()
        self.assertFalse(other.dirty)

        os.remove(self.paths[0])
        other = self._reopen(str(dest))
        self.assertEqual((other.last_video, other.last_illustration), (str(made), ""))
        self.assertIn("資料絵が見つかりません", other.statusBar().currentMessage())

    def test_importing_a_video_marks_the_saved_project_changed(self):
        first, second = self.root / "前の動画.mp4", self.root / "取り込み.mp4"
        for video in (first, second):
            video.touch()
        self.w.last_video = str(first)
        dest = str(self.root / "作品.json")
        self.w.save_to(dest)
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(second)], "")), \
                patch.object(self.w, "open_studio") as studio:
            self.assertEqual(self.w.chat_command("動画を追加"), "")
        studio.assert_called_once()
        self.assertEqual(self.w.last_video, str(second))
        self.assertTrue(self.w.dirty)
        self.assertIn("*", self.w.windowTitle())
        self.w.save_to(dest)
        self.assertEqual(load_project(dest, allow_incomplete=True).last_video, str(second))
        # 同じ動画を取り込み直しただけなら、保存した中身と変わらない。
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(second)], "")), \
                patch.object(self.w, "open_studio"):
            self.w.chat_command("動画を追加")
        self.assertFalse(self.w.dirty)

    def test_importing_a_video_into_a_new_project_does_not_ask_to_save(self):
        """保存先の無い空のプロジェクトでは、取り込んだだけで閉じるときの確認を出さない。"""
        video = self.root / "取り込み.mp4"
        video.touch()
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(video)], "")), \
                patch.object(self.w, "open_studio"):
            self.w.chat_command("動画を追加")
        self.assertEqual(self.w.last_video, str(video))
        self.assertFalse(self.w.dirty)

    def _project_file(self, name="手書き.json", **items):
        dest = self.root / name
        dest.write_text(json.dumps({"frames": [], "fps": 24, "segments": [], **items}), encoding="utf-8")
        return str(dest)

    def _real_video(self, name="動画.mp4"):
        """1 枚だけの本物の MP4。ffmpeg が無い環境では中身の確認ができないので、空のファイルにする。"""
        video = self.root / name
        try:
            subprocess.run([find_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=32x32:d=0.2",
                            "-frames:v", "1", "-pix_fmt", "yuv420p", str(video)], check=True)
        except RuntimeError:
            video.touch()
        return video

    def test_overlong_video_path_is_reported_in_japanese(self):
        dest = self._project_file(last_video="長い" * 2500 + ".mp4")
        with patch.object(QFileDialog, "getOpenFileName", return_value=(dest, "")), \
                patch.object(QMessageBox, "warning") as warning:
            self.w.open_project()
        warning.assert_not_called()
        self.assertEqual(self.w.project_path, dest)
        self.assertEqual(self.w.last_video, "")
        self.assertIn("作成した動画が見つかりません", self.w.statusBar().currentMessage())

    def test_file_that_is_not_a_video_is_not_taken_as_the_created_video(self):
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        text = self.root / "メモ.mp4"
        text.write_text("動画ではありません", encoding="utf-8")
        other = self._reopen(self._project_file(last_video=text.name))
        self.assertEqual(other.last_video, "")
        self.assertTrue(other._created_preview.isNull())
        self.assertIn("作成した動画を読み込めません", other.statusBar().currentMessage())
        self.assertIn(f"{text.name}（場所: {text.parent}）", other.statusBar().currentMessage())

    def test_places_of_files_that_cannot_be_read_survive_saving(self):
        # ファイルを直せば開き直せるよう、読めない動画と資料絵の場所を、保存し直しても残す。
        video, art = self.root / "壊れた.mp4", self.root / "壊れた.png"
        for path in (video, art):
            path.write_text("壊れています", encoding="utf-8")
        with patch("moviemaker.desktop.first_frame_png", return_value=b""), patch("moviemaker.desktop._ffmpeg_found", return_value=True):
            other = self._reopen(self._project_file(last_video=video.name, last_illustration=art.name))
        self.assertEqual((other.last_video, other.last_illustration), ("", ""))
        dest = self.root / "保存し直し.json"
        other.save_to(str(dest))
        saved = load_project(str(dest), allow_incomplete=True)
        self.assertEqual((saved.last_video, saved.last_illustration), (str(video), str(art)))

    def test_request_outside_the_ranges_of_the_screen_is_not_restored(self):
        video = self._real_video()
        good = {"prompt": "海", "source": None, "seconds": 4, "fps": 24, "size": [640, 360], "crf": 18,
                "engine": "wan", "seed": 41, "motion": 0.55, "density": 4, "reference": "", "anchor": False,
                "plan": None, "model_path": "", "model_profile": "", "stabilize": False}
        other = self._reopen(self._project_file("良い.json", last_video=video.name, last_request=good))
        self.assertEqual(other.last_request.seconds, 4)
        self.assertNotIn("読み取れません", other.statusBar().currentMessage())
        for index, change in enumerate((
                {"seconds": 10 ** 12}, {"seconds": 181}, {"fps": 7}, {"fps": 1000}, {"engine": "知らない方式"},
                {"motion": float("nan")}, {"motion": float("inf")}, {"motion": -1}, {"motion": 1e9},
                {"size": [10 ** 9, 360]}, {"seed": 2 ** 31}, {"crf": 52}, {"density": 0}, {"density": 10 ** 6})):
            with self.subTest(change=change):
                other = self._reopen(self._project_file(
                    f"範囲外{index}.json", last_video=video.name, last_request={**good, **change}))
                self.assertFalse(hasattr(other, "last_request"))
                self.assertEqual(other.last_video, str(video))
                self.assertIn("動画の指示は読み取れませんでした", other.statusBar().currentMessage())

    def test_missing_reference_art_is_reported_and_not_selected(self):
        video = self._real_video()
        missing = self.root / "無い.png"
        self.w.last_video = str(video)
        self.w.last_request = Request("海", None, 4, 24, str(video), engine="vace", reference=str(missing))
        dest = str(self.root / "資料絵.json")
        self.w.save_to(dest)
        other = self._reopen(dest)
        self.assertEqual(other.artwork, "")
        self.assertEqual(other.art_button.text(), "＋ 資料絵を選ぶ")
        self.assertIn("資料絵が見つかりません", other.statusBar().currentMessage())
        self.assertIn(f"{missing.name}（場所: {missing.parent}）", other.statusBar().currentMessage())
        # 資料絵の無い間に保存し直しても、指示に書いた場所は失わない。
        other.save_to(dest)
        self.assertEqual(load_project(dest, allow_incomplete=True).last_request["reference"], str(missing))

    def _close_playback(self, window):
        """できた動画はその場で再生される。閉じてファイルを放させる。Windows では、開いたままのファイルを消せない。

        読み込みの途中で閉じると、ファイルは少しあとまで開いたままなので、読み込みが済んでから閉じる。"""
        player = window._preview_dialog.player
        self._wait_for(lambda: player.mediaStatus() != player.MediaStatus.LoadingMedia)
        window._preview_dialog.reject()

    def _wait_for(self, check):
        deadline = time.monotonic() + 12
        while not check() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.01)
        self.assertTrue(check())

    def test_preview_plays_and_seeks_real_frames_without_mutating_project(self):
        self.w.edit_tabs.setCurrentIndex(1)
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        self.w.add_frames(self.paths)
        self.w.transition.setCurrentIndex(self.w.transition.findData("dissolve"))
        self.w.fps.setValue(12)
        expected = self.w._project()
        errors = []
        self.w.preview_error = errors.append
        QTest.mouseClick(self.w.play_preview, Qt.MouseButton.LeftButton)
        self._end_export()
        self.assertFalse(errors)
        dialog = self.w._preview_dialog
        self.assertIsNotNone(dialog)
        self.addCleanup(lambda: dialog.reject() if self.w._preview_dialog is dialog else None)
        temp = Path(self.w._preview_temp.name)
        self.assertEqual((temp / "preview.mp4").read_bytes()[4:8], b"ftyp")
        sink = dialog.video.videoSink()
        frames = []
        sink.videoFrameChanged.connect(
            lambda frame: frames.append(frame.startTime()) if frame.isValid() else None)
        self._wait_for(lambda: dialog.play_button.isEnabled() and dialog.seek.isEnabled())
        self.assertGreater(dialog.player.duration(), 1400)
        QTest.mouseClick(dialog.play_button, Qt.MouseButton.LeftButton)
        self._wait_for(lambda: len(set(frames)) >= 2)
        QTest.mouseClick(dialog.play_button, Qt.MouseButton.LeftButton)
        self.assertEqual(dialog.play_button.text(), "再生")
        dialog.seek.setFocus()
        QTest.keyClick(dialog.seek, Qt.Key.Key_End)
        self._wait_for(lambda: dialog.player.position() >= dialog.player.duration() - 200)
        QTest.mouseClick(dialog.dismiss, Qt.MouseButton.LeftButton)
        self.assertIsNone(self.w._preview_dialog)
        self.assertFalse(temp.exists())
        self.assertEqual(self.w._project(), expected)
        self.assertTrue(self.w.dirty)

    def test_preview_does_not_show_old_edit_after_settings_change(self):
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        self.w.add_frames(self.paths)
        self.w.preview_movie()
        temp = Path(self.w._preview_temp.name)
        self.w.fps.setValue(12)  # not the fps captured by the rendering worker
        self._end_export()
        self.assertIsNone(self.w._preview_dialog)
        self.assertFalse(temp.exists())
        self.assertIn("内容が変わりました", self.w.statusBar().currentMessage())
        self.assertTrue(self.w.play_preview.isEnabled())

    def test_real_mp4_export_and_failure_preserves_prior_file(self):
        self.w.edit_tabs.setCurrentIndex(1)
        try:
            ffmpeg = find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        self.w.add_frames(self.paths)
        self.w.fps.setValue(12)
        self.w.seconds.setValue(0.25)
        self.w.transition.setCurrentIndex(self.w.transition.findData("dissolve"))
        p = self.root / "完成.mp4"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(p), "")):
            QTest.mouseClick(self.w.export_button, Qt.MouseButton.LeftButton)
        self._end_export()
        self.assertIn("書き出しました", self.w.statusBar().currentMessage())
        self.assertEqual(p.read_bytes()[4:8], b"ftyp")
        prior = p.read_bytes()
        decode = subprocess.run([ffmpeg, "-v", "error", "-i", str(p), "-f", "rawvideo",
                                 "-pix_fmt", "rgb24", "-"], check=True, capture_output=True)
        self.assertGreaterEqual(len(decode.stdout), 3 * 96 * 64 * 3)
        unreadable = self._image("読込後に破損", (255, 255, 255), (128, 64))
        self.w.add_frames([unreadable])
        Path(unreadable).write_bytes(b"not a PNG")
        with patch.object(self.w, "export_error") as error:
            self.w.export_to(str(p))
            self._end_export()
            error.assert_called_once()
            self.assertIn("PNG", error.call_args.args[0])
        self.assertEqual(p.read_bytes(), prior)
        self.assertFalse(list(self.root.glob(".moviemaker-*")))


if __name__ == "__main__":
    unittest.main()
