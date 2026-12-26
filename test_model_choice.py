"""モデル一覧で、使う人が、自分の PC と使い方に合うモデルを選べることを確かめる。"""
import re
import unittest
import urllib.error
from datetime import date
from pathlib import Path
from unittest.mock import Mock

from PySide6.QtWidgets import QApplication

from moviemaker import model_catalog, model_catalog_view, video_model_store as store
from moviemaker.model_catalog import ENTRIES
from tools import check_models

app = QApplication.instance() or QApplication([])
PAPER = Path(__file__).parent / "docs" / "models.md"


class ModelChoiceTest(unittest.TestCase):
    def test_the_told_size_is_what_is_fetched(self):
        """手で書いた大きさが古くなると、空きの足りない PC で取得を始めてしまう。"""
        for entry in ENTRIES:
            if entry.model_id:
                profile = model_catalog_view.PROFILES[entry.model_id]()
                with self.subTest(entry.label):
                    self.assertIn(entry.size, {sum(item.size for item in one.files) for one in (profile, *profile.others)})

    def test_every_offered_model_can_be_compared(self):
        for entry in ENTRIES:
            if entry.model_id:
                with self.subTest(entry.label):
                    text = model_catalog_view.described(entry)
                    for name in ("向いている使い方: ", "取得する大きさ: ", "利用条件: ", "確かめた所: "):
                        self.assertIn(name, text)
                    if entry.availability != model_catalog.FETCHED_ONLY:
                        self.assertIn("要る PC: ", text)

    def test_the_row_shows_the_pc_the_size_and_the_state_without_cutting(self):
        window = model_catalog_view.ModelCatalogView(None)
        self.addCleanup(window.close)
        window.checking.wait()
        QApplication.processEvents()
        for row, entry in enumerate(ENTRIES):
            text = window.entries.item(row).text()
            with self.subTest(entry.label):
                if entry.model_id:
                    self.assertIn(store.format_size(entry.size), text)
                    self.assertIn(entry.needs, text)
                # 文字の幅は PC で違うので、行がいちばん長くなる文字数で見る
                self.assertLess(max(map(len, text.split("\n"))), 70)

    def test_the_paper_lists_the_same_models_and_versions(self):
        """比べた表が一覧とずれると、採った理由も、配布元の版も、信じられなくなる。"""
        paper = PAPER.read_text(encoding="utf-8")
        for entry in ENTRIES:
            if entry.model_id:
                with self.subTest(entry.label):
                    self.assertIn(entry.label, paper)
                    self.assertIn(entry.revision[:8], paper)
        date.fromisoformat(re.search(r"最後に見直した日: (\d{4}-\d{2}-\d{2})", paper).group(1))

    def test_the_monthly_look_tells_what_changed(self):
        entry = next(entry for entry in ENTRIES if entry.model_id == "wan22-a14b")
        same = {"sha": entry.revision, "tags": ["license:apache-2.0"], "gated": False}
        self.assertEqual(check_models.look(entry, lambda path: same), [])
        for change, told in (({"sha": "f" * 40}, "版が進んで"), ({"tags": ["license:other"]}, "利用条件が変わりました"), ({"gated": "auto"}, "同意の手順")):
            with self.subTest(told):
                found = check_models.look(entry, lambda path: same if "/revision/" in path else {**same, **change})
                self.assertEqual(len(found), 1)
                self.assertIn(told, found[0])

        for code, told in ((404, "取得できなくなって"), (429, "もう一度動かして")):
            with self.subTest(code):
                self.assertIn(told, check_models.look(entry, Mock(side_effect=urllib.error.HTTPError("", code, "", None, None)))[0])


if __name__ == "__main__":
    unittest.main()
