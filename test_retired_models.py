"""映像が崩れやすいので使わなくなった生成モデルを、取得してある人にも選ばせず、消せるようにだけしておくことを確かめる。"""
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

    def test_a_new_person_does_not_see_it(self):
        self.assertEqual(self.shown(), (False, False))
        seen = set()
        self.box.setCurrentIndex(0)
        for _ in range(self.box.count()):
            seen.add(self.box.currentData())
            QTest.keyClick(self.box, Qt.Key.Key_Down)
        self.assertFalse(seen & set(RETIRED))
        self.assertIn("wan14i", seen)

    def test_a_person_who_has_it_does_not_see_it(self):
        self.fetched()
        self.assertEqual(self.shown(), (False, False))

    def test_a_person_who_chose_it_gets_the_model_of_this_version(self):
        self.settings.setValue("video/nativeSelected", "ltx")
        self.assertEqual(self.shown(), (False, False))
        self.assertEqual(self.box.currentData(), first_engine())

    def test_the_changed_choice_is_told_once(self):
        """黙って替えると、選んだはずの物と違う理由が分からない。起動のたびに伝えると、邪魔になる。"""
        for picked, told in (("wan22", 1), ("wan22", 1), ("h3", 1)):
            self.settings.setValue("video/nativeSelected", picked)
            editor = Editor(settings=self.settings)
            self.addCleanup(editor.close)
            found = [entry["content"] for entry in editor.conversation.entries if "使わなくなりました" in entry["content"]]
            self.assertEqual(len(found), told)
            self.assertIn("「Wan 2.2 TI2V 5B」は", found[0])  # 今も使う「Wan 2.2 A14B」と見分けられる名前

    def test_a_folder_given_by_the_environment_keeps_it(self):
        os.environ["MOVIEMAKER_LTX"] = str(self.root)
        self.assertEqual(self.shown(), (True, True))

    def test_making_an_old_movie_again_tells_that_the_model_changed(self):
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

    def test_the_catalog_hides_them_until_fetched(self):
        retired = {entry.model_id for entry in ENTRIES if entry.retired}
        self.assertEqual(retired, {"ltx-diffusers", "wan22-files", "wan21-diffusers", "wan22-diffusers", "vace13-diffusers", "sd-turbo"})
        self.assertFalse(self.rows() & retired)
        self.assertIn("ltx-diffusers", self.rows(select="ltx-diffusers"))
        part = ltx_model_store.snapshot_root(self.root) / ltx_model_store._FILES[0].path
        part.parent.mkdir(parents=True)
        part.write_bytes(b"0" * ltx_model_store._FILES[0].size if ltx_model_store._FILES[0].size < 1 << 20 else b"0")
        with patch.object(model_catalog_view.store, "partial_files", return_value=((part.name, 1),)):
            self.assertIn("ltx-diffusers", self.rows())

    def test_a_fetched_one_can_only_be_deleted(self):
        self.fetched()
        window = model_catalog_view.ModelCatalogView(None, select="ltx-diffusers")
        self.addCleanup(window.close)
        window.checking.wait()
        QApplication.processEvents()
        self.assertEqual(ENTRIES[window.entries.currentRow()].model_id, "ltx-diffusers")
        self.assertFalse(window.download.isEnabled())
        self.assertFalse(window.own.isEnabled())
        self.assertIn("今の版では使いません", window.details.text())

    def test_a_place_that_cannot_be_read_does_not_stop_the_list(self):
        """1 つのモデルの置き場が読めないだけで、残りのモデルの取得の状態が出なくなるのを防ぐ。"""
        with patch.dict(model_catalog_view.PROFILES, {"wan22-a14b": Mock(side_effect=OSError("読めません"))}):
            for entry in ENTRIES:
                self.assertIsInstance(model_catalog_view.fetched_mark(entry), str)


if __name__ == "__main__":
    unittest.main()
