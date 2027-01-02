"""既存の動画生成モデルを利用者が選択できることを確認。"""
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from moviemaker import getting_started, ltx_model_store, minimax_h3, model_catalog_view
from moviemaker.desktop import Editor
from moviemaker.getting_started import RETIRED, first_engine
from moviemaker.instruction import Request
from moviemaker.model_catalog import ENTRIES

app = QApplication.instance() or QApplication([])


class RetiredModelTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.settings = QSettings(str(self.root / "s.ini"), QSettings.Format.IniFormat)
        self.enterContext(patch("moviemaker.model_paths.hub_folder", return_value=self.root))
        self.enterContext(patch.object(model_catalog_view, "hub_folder", return_value=self.root))
        self.enterContext(patch.dict(os.environ))
        for name in ("MOVIEMAKER_LTX", "MOVIEMAKER_VIDEO_MODE"):
            os.environ.pop(name, None)

    def fetched(self):
        ltx_model_store.snapshot_root(self.root).mkdir(parents=True)

    def shown(self):
        """(一覧に見えるか, 選べるか)"""
        editor = Editor(settings=self.settings)
        self.addCleanup(editor.close)
        self.box, at = editor.video_mode, editor.video_mode.findData("ltx")
        self.assertGreaterEqual(at, 0, "前の動画の作り直しが探せるように、項目は残す")
        return not self.box.view().isRowHidden(at), self.box.model().item(at).isEnabled()

    def test_a_new_person_can_choose_it(self):
        self.assertEqual(self.shown(), (True, True))
        seen = set()
        self.box.setCurrentIndex(0)
        for _ in range(self.box.count()):
            seen.add(self.box.currentData())
            QTest.keyClick(self.box, Qt.Key.Key_Down)
        self.assertTrue({'wan', 'wan22', 'vace', 'ltx'} <= seen)
        self.assertIn("wan14i", seen)

    def test_a_person_who_has_it_keeps_it(self):
        self.fetched()
        self.assertEqual(self.shown(), (True, True))

    def test_a_person_who_chose_it_keeps_their_choice(self):
        self.settings.setValue("video/nativeSelected", "ltx")
        self.assertEqual(self.shown(), (True, True))
        self.assertEqual(self.box.currentData(), "ltx")

    def test_the_changed_choice_is_told_once(self):
        """黙って替えると、選んだはずの物と違う理由が分からない。起動のたびに伝えると、邪魔になる。"""
        with patch.dict(RETIRED, {"wan22": "wan22_model_store"}), patch.dict(os.environ, {"MOVIEMAKER_WAN22": ""}):
            for picked, told in (("wan22", 1), ("wan22", 1), ("h3", 1)):
                self.settings.setValue("video/nativeSelected", picked)
                editor = Editor(settings=self.settings)
                self.addCleanup(editor.close)
                found = [entry["content"] for entry in editor.conversation.entries if "使わなくなりました" in entry["content"]]
                self.assertEqual(len(found), told)
                self.assertIn("「Wan 2.2 TI2V 5B」は", found[0])  # 今も使う「Wan 2.2 A14B」と見分けられる名前

    def test_restored_native_models_keep_selection_without_replacement_notice(self):
        for model in ("wan", "wan22", "vace", "ltx"):
            with self.subTest(model=model):
                self.settings.setValue("video/nativeSelected", model)
                editor = Editor(settings=self.settings)
                self.addCleanup(editor.close)
                self.assertEqual(editor.video_mode.currentData(), model)
                self.assertFalse(any("使わなくなりました" in entry["content"] for entry in editor.conversation.entries))

    def test_a_folder_given_by_the_environment_keeps_it(self):
        os.environ["MOVIEMAKER_LTX"] = str(self.root)
        self.assertEqual(self.shown(), (True, True))

    def test_making_an_old_movie_again_tells_that_the_model_changed(self):
        with patch.dict(RETIRED, {"wan": "wan21_model_store"}), patch.dict(os.environ, {"MOVIEMAKER_WAN": ""}):
            editor = Editor(settings=self.settings)
            self.addCleanup(editor.close)
            for old, new, told in (("wan", "h3", "「Wan 2.1」は、映像が崩れやすいので、使わなくなりました。「MiniMax H3」で作ります。"), ("h3", "h3", "")):
                editor.conversation.entries.clear()
                with self.subTest(old), patch.object(getting_started, "first_engine", return_value=new), \
                        patch.object(getting_started, "needs_setup", return_value=False), \
                        patch.object(getting_started, "video_model_blocked", return_value="GPU がありません。"), \
                        patch.object(minimax_h3, "blocked", return_value="GPU がありません。"):
                    editor.start_instruction(Request("海", None, 4, 24, str(self.root / "a.mp4"), engine=old))
                self.assertEqual([entry["content"] for entry in editor.conversation.entries if "使わなくなりました" in entry["content"]],
                                 [f"前に選んであった{told}"] if told else [])

    def rows(self, **options):
        window = model_catalog_view.ModelCatalogView(None, **options)
        self.addCleanup(window.close)
        window.checking.wait()
        QApplication.processEvents()
        return {entry.model_id for row, entry in enumerate(ENTRIES) if not window.entries.item(row).isHidden()}

    def test_catalog_offers_legacy_native_engines(self):
        retired = {entry.model_id for entry in ENTRIES if entry.retired}
        self.assertEqual(retired, {"wan22-files", "sd-turbo"})
        self.assertFalse(self.rows() & retired)
        self.assertTrue({"wan21-diffusers", "wan22-diffusers", "vace13-diffusers", "ltx-diffusers"} <= self.rows())
        self.assertIn("ltx-diffusers", self.rows(select="ltx-diffusers"))
        part = ltx_model_store.snapshot_root(self.root) / ltx_model_store._FILES[0].path
        part.parent.mkdir(parents=True)
        part.write_bytes(b"0" * ltx_model_store._FILES[0].size if ltx_model_store._FILES[0].size < 1 << 20 else b"0")
        with patch.object(model_catalog_view.store, "partial_files", return_value=((part.name, 1),)):
            self.assertIn("ltx-diffusers", self.rows())

    def test_a_fetched_one_can_be_reacquired(self):
        self.fetched()
        window = model_catalog_view.ModelCatalogView(None, select="ltx-diffusers")
        self.addCleanup(window.close)
        window.checking.wait()
        QApplication.processEvents()
        self.assertEqual(ENTRIES[window.entries.currentRow()].model_id, "ltx-diffusers")
        self.assertTrue(window.download.isEnabled())
        self.assertTrue(window.own.isEnabled())
        self.assertNotIn("今の版では使いません", window.details.text())

    def test_catalog_buttons_open_matching_native_profiles(self):
        from PySide6.QtWidgets import QDialog
        editor = Editor(settings=self.settings)
        self.addCleanup(editor.close)
        for model_id, engine, profile in (("wan21-diffusers", "wan", "wan21-diffusers"),
                                         ("wan22-diffusers", "wan22", "wan22-diffusers"),
                                         ("vace13-diffusers", "vace", "vace13-diffusers"),
                                         ("ltx-diffusers", "ltx", "ltx-0.9.5")):
            with self.subTest(model_id=model_id):
                catalog = model_catalog_view.ModelCatalogView(editor, select=model_id)
                self.addCleanup(catalog.close)
                catalog.checking.wait()
                QApplication.processEvents()
                self.assertEqual(ENTRIES[catalog.entries.currentRow()].model_id, model_id)
                self.assertTrue(catalog.download.isEnabled())
                with patch.object(model_catalog_view, "ModelDownloadView") as opened, \
                        patch.object(editor, "_select_native_video_folder", return_value=True) as selected:
                    dialog = opened.return_value
                    dialog.exec.return_value = QDialog.DialogCode.Accepted
                    dialog.DialogCode = QDialog.DialogCode
                    dialog.selected_folder = self.root / model_id
                    catalog.download.click()
                    opened.assert_called_once()
                    self.assertEqual(opened.call_args.kwargs["profile"].revision,
                                     ENTRIES[catalog.entries.currentRow()].revision)
                    selected.assert_called_once_with(dialog.selected_folder, engine, profile=profile)
                    # 拒否/中断されたダイアログからは選択を変えない。
                    selected.reset_mock()
                    dialog.exec.return_value = QDialog.DialogCode.Rejected
                    catalog.download.click()
                    selected.assert_not_called()

    def test_native_requests_keep_engine_and_all_parameters(self):
        from moviemaker.desktop import in_use
        from moviemaker.instruction import Request
        for engine in ("wan", "wan22", "vace", "ltx"):
            with self.subTest(engine=engine), patch("moviemaker.getting_started.first_engine", return_value="h3") as recommend:
                req = Request("海", None, 4, 24, "out.mp4", engine=engine, model_path="a", model_profile="managed", size=(640, 360))
                self.assertIs(in_use(req), req)
                recommend.assert_not_called()

    def test_a_place_that_cannot_be_read_does_not_stop_the_list(self):
        """1 つのモデルの置き場が読めないだけで、残りのモデルの取得の状態が出なくなるのを防ぐ。"""
        with patch.dict(model_catalog_view.PROFILES, {"wan22-a14b": Mock(side_effect=OSError("読めません"))}):
            for entry in ENTRIES:
                self.assertIsInstance(model_catalog_view.fetched_mark(entry), str)


if __name__ == "__main__":
    unittest.main()
