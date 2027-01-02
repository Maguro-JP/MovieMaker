"""モデル一覧で、使う人が、自分の PC と使い方に合うモデルを選べることを確かめる。"""
import re
import tempfile
import unittest
import urllib.error
from datetime import date
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from moviemaker import model_catalog, model_catalog_view, video_model_store as store
from moviemaker.model_catalog import ENTRIES
from tools import check_models

app = QApplication.instance() or QApplication([])
PAPER = Path(__file__).parent / "docs" / "models.md"


class ModelChoiceTest(unittest.TestCase):
    def setUp(self):
        """何も取得していない PC にする。取得してあるモデルの行は、大きさの書き方が変わる。"""
        empty = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(model_catalog_view, "hub_folder", return_value=empty))
        self.enterContext(patch.object(model_catalog_view, "ready_elsewhere", return_value=False))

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

    def opened(self, state=model_catalog_view.NOT_YET, **options):
        """取得の状態を決めて、一覧を開く。試験を動かす PC に、何が取得してあるかに頼らない。"""
        self.enterContext(patch.object(model_catalog_view, "fetched_mark", side_effect=lambda entry: state if entry.model_id else ""))
        window = model_catalog_view.ModelCatalogView(None, **options)
        self.addCleanup(window.close)
        window.checking.wait()
        QApplication.processEvents()
        return window

    def shown(self, window):
        return [entry for row, entry in enumerate(ENTRIES) if not window.entries.item(row).isHidden()]

    def test_every_model_has_tags_from_the_decided_words(self):
        for entry in ENTRIES:
            with self.subTest(entry.label):
                self.assertTrue(entry.tags)
                self.assertEqual(list(entry.tags), [tag for tag in model_catalog.TAGS if tag in entry.tags], "決めた語を、決めた順に並べます。")
        self.assertEqual(set(model_catalog.TAGS), {tag for entry in ENTRIES for tag in entry.tags}, "どのモデルにも無い語は、選んでも空になります。")

    def test_tags_agree_with_the_facts_beside_them(self):
        """説明と食い違うタグや、根拠の無いタグで選ぶと、動かないモデルを何十 GB も取得させる。"""
        for entry in ENTRIES:
            if not entry.model_id:
                continue
            memory = re.search(r"VRAM (\d+) GB", entry.needs)
            ram = re.search(r"メモリー (\d+) GB", entry.needs)
            here = entry.availability != model_catalog.FETCHED_ONLY
            facts = {
                "文章から": here and ("テキスト" in entry.purpose or "AI 作画" in entry.purpose) and not entry.retired,
                "資料絵から": here and "画像" in entry.purpose and not entry.retired,
                "GPU 不要": "GPU なしで動く" in entry.needs,
                "NVIDIA の GPU": "NVIDIA の GPU" in entry.needs,
                "お勧め": "お勧め" in entry.suits,
                "形が崩れにくい": "形が崩れにく" in entry.summary,
                "軽い": entry.size < 5_000_000_000 and not entry.retired,
                "時間がかかる": "分ほどかかります" in entry.summary,
                "商用可": entry.terms == "Apache License 2.0",
                "条件を確認": "条件を確かめて" in entry.terms,
                "ほかのアプリ用": not here,
                "古い": entry.retired,
                "ダウンロード不要": False,
            }
            facts.update({tag: False for tag in model_catalog.TAGS if "GB" in tag})
            if memory:
                facts[f"VRAM {memory[1]} GB〜"] = True
            if ram:
                facts[f"メモリー {ram[1]} GB〜"] = True
            with self.subTest(entry.label):
                self.assertEqual(set(facts), set(model_catalog.TAGS))
                self.assertEqual(set(entry.tags), {tag for tag, true in facts.items() if true})

    def test_the_row_and_the_details_show_the_tags(self):
        window = self.opened("  ·  途中まで取得済み")
        for row, entry in enumerate(ENTRIES):
            with self.subTest(entry.label):
                self.assertIn("".join(f"［{tag}］" for tag in entry.tags), window.entries.item(row).text())
                self.assertLess(max(map(len, window.entries.item(row).text().split("\n"))), 70)
                window.entries.setCurrentRow(row)
                self.assertIn("タグ: " + "、".join(entry.tags), window.details.text())

    def test_a_tag_leaves_only_its_models(self):
        window = self.opened("  ·  取得済み")
        self.assertEqual([window.tag.itemText(i) for i in range(window.tag.count())], [model_catalog_view.ALL, *model_catalog.TAGS])
        for tag in model_catalog.TAGS:
            with self.subTest(tag):
                window.tag.setCurrentText(tag)
                self.assertEqual(self.shown(window), [entry for entry in ENTRIES if tag in entry.tags])
                chosen = ENTRIES[window.entries.currentRow()]
                self.assertIn(tag, chosen.tags, "見えていないモデルを、取得させません。")
                self.assertIn(chosen.summary, window.details.text())
        window.tag.setCurrentIndex(0)
        self.assertEqual(self.shown(window), list(ENTRIES))

    def test_the_chosen_model_stays_when_it_has_the_tag(self):
        window = self.opened(select="wan22-i2v-a14b")
        row = window.entries.currentRow()
        window.tag.setCurrentText("資料絵から")
        self.assertEqual(window.entries.currentRow(), row)

    def test_after_choosing_a_tag_a_model_can_be_fetched_at_once(self):
        window = self.opened()
        window.tag.setCurrentText("GPU 不要")
        self.assertEqual(ENTRIES[window.entries.currentRow()].model_id, "fine-picture")
        self.assertTrue(window.download.isEnabled())

    def test_a_tag_without_models_says_so_and_can_be_undone(self):
        window = self.opened()
        window.show()
        window.tag.setCurrentText("古い")
        self.assertEqual(self.shown(window), [])
        self.assertTrue(window.nothing.isVisible())
        self.assertIn("「古い」", window.nothing.text())
        self.assertIn(model_catalog_view.ALL, window.nothing.text())
        self.assertEqual(window.details.text(), "")
        for button in (window.download, window.own, window.source):
            self.assertFalse(button.isEnabled(), button.text())
        # 取得の状態は後から分かる。取得済みと分かったモデルは、絞り込んだままでも出てくる
        old = next(entry for entry in ENTRIES if entry.retired)
        window.mark(old, "  ·  取得済み")
        self.assertEqual(self.shown(window), [old])
        self.assertFalse(window.nothing.isVisible())
        self.assertIn(old.summary, window.details.text())
        window.mark(old, model_catalog_view.NOT_YET)
        window.tag.setCurrentIndex(0)
        self.assertFalse(window.nothing.isVisible())
        self.assertTrue(window.entries.isVisible())
        self.assertIn(ENTRIES[window.entries.currentRow()], self.shown(window))
        self.assertTrue(window.details.text())

    def test_a_late_state_does_not_undo_the_choice(self):
        window = self.opened()
        window.tag.setCurrentText("GPU 不要")
        kept = self.shown(window)
        for entry in ENTRIES:
            window.mark(entry, "  ·  取得済み" if entry.model_id and not entry.retired else model_catalog_view.NOT_YET)
        self.assertEqual(self.shown(window), kept)

    def test_the_tag_can_be_chosen_with_the_keyboard(self):
        window = self.opened()
        window.show()
        self.assertIs(window.focusWidget(), window.entries, "開いてすぐの上下のキーは、一覧に効かせます。")
        QTest.keyClick(window.entries, Qt.Key.Key_Backtab)
        self.assertIs(window.focusWidget(), window.tag)
        QTest.keyClick(window.tag, Qt.Key.Key_Down)
        self.assertEqual(window.tag.currentText(), model_catalog.TAGS[0])
        self.assertTrue(all(model_catalog.TAGS[0] in entry.tags for entry in self.shown(window)))
        QTest.keyClick(window.tag, Qt.Key.Key_Tab)
        self.assertIs(window.focusWidget(), window.entries)
        self.assertEqual(window.tag.accessibleName(), "タグで絞り込む")

    def test_the_paper_explains_every_tag(self):
        paper = PAPER.read_text(encoding="utf-8")
        for tag in model_catalog.TAGS:
            self.assertIn(f"| {tag} |", paper)

    def test_the_paper_lists_the_same_models_and_versions(self):
        """比べた表が一覧とずれると、採った理由も、配布元の版も、信じられなくなる。"""
        paper = PAPER.read_text(encoding="utf-8")
        for entry in ENTRIES:
            if entry.model_id:
                with self.subTest(entry.label):
                    self.assertIn(entry.label, paper)
                    self.assertIn(entry.revision[:8], paper)
        date.fromisoformat(re.search(r"最後に見直した日: (\d{4}-\d{2}-\d{2})", paper).group(1))

    def test_home_and_end_stay_on_the_rows_that_are_shown(self):
        """隠れた行に移ると、見えていないモデルの取得のボタンが押せてしまう。"""
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        window = model_catalog_view.ModelCatalogView(None)
        self.addCleanup(window.close)
        window.checking.wait()
        QApplication.processEvents()
        for key in (Qt.Key.Key_End, Qt.Key.Key_Home):
            QTest.keyClick(window.entries, key)
            self.assertFalse(window.entries.isRowHidden(window.entries.currentRow()))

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
