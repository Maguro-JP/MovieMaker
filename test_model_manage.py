"""取得済みのモデルの、使っている大きさと削除。消すのは、そのモデルの一覧にある物だけ。"""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import (bundled_models, disposal, minimax_h3_model_store as h3, model_manage as manage, translator_model_store as translator,
                        turbo_model_store as turbo, video_model_store as store, wan21_model_store as wan21, wan_a14b_model_store as wan14,
                        writer_model_store as writer)
from moviemaker.model_catalog import ENTRIES
try:
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton
    from moviemaker import model_catalog_view as view
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    QApplication = None

BIG = 3_000_000


def item(path, size):
    return wan14._Artifact(path, size, f"{size:064x}")


def link_folder(target, link):
    """フォルダーへのリンク。Windows では、権限の要らないジャンクションにする。"""
    link.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link, target_is_directory=True)


class Case(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.hub = base / "llm" / "huggingface"
        self.outside = base / "ほかのアプリ"
        for name in ("home", "atelier"):
            (base / name).mkdir()
        self.enterContext(patch.dict(os.environ, {
            "LLM_HOME": str(base / "llm"), "ATELIER_HOME": str(base / "atelier"), "HOME": str(base / "home"), "USERPROFILE": str(base / "home"),
            "LOCALAPPDATA": str(base / "home" / "local")}))
        self.files = (item("unet/big.safetensors", BIG), item("config.json", 10))
        for each in (turbo, wan21):
            self.enterContext(patch.object(each, "_FILES", self.files))

    def write(self, path, size=10):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"0" * size)
        return path

    def fetch(self, module):
        root = module.snapshot_root(self.hub)
        for each in module._FILES:
            self.write(root / each.path, each.size)
        return root

    def remove(self, model_id):
        return manage.remove(manage.usage(model_id, self.hub))

    def names(self, root):
        return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


class ManageTest(Case):
    def test_every_model_in_the_list_can_be_managed(self):
        offered = {entry.model_id for entry in ENTRIES if entry.model_id}
        self.assertEqual(set(manage.STORES), offered)
        for model_id in offered:
            self.assertEqual(manage.usage(model_id, self.hub).state, manage.NONE)

    def test_the_manager_does_not_need_the_screen(self):
        code = ("import sys\nfrom moviemaker import model_manage\n"
                "assert not [m for m in sys.modules if m.split('.')[0] in ('PySide6', 'numpy', 'PIL', 'torch')]")
        done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent, capture_output=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_the_size_on_the_disk(self):
        root = self.fetch(turbo)
        self.write(root / "unet/big.safetensors.part", 500)
        self.write(root / "メモ.txt", 7)
        found = manage.usage("sd-turbo", self.hub)
        self.assertEqual((found.state, found.size, found.freed, found.root), (manage.FETCHED, BIG + 510, BIG + 510, root))

    def test_only_the_listed_files_and_their_parts_go(self):
        root, other = self.fetch(turbo), self.fetch(wan21)
        self.write(root / "unet/big.safetensors.part", 500)
        for name in ("メモ.txt", "unet/mine.safetensors", "unet/big.safetensors.broken", "mine.part"):
            self.write(root / name)
        done = self.remove("sd-turbo")
        self.assertEqual((done.freed, done.left, done.refused), (BIG + 510, (), ""))
        self.assertEqual(self.names(root), ["mine.part", "unet/big.safetensors.broken", "unet/mine.safetensors", "メモ.txt"])
        self.assertEqual(self.names(other), ["config.json", "unet/big.safetensors"])

    def test_empty_folders_go_but_the_store_stays(self):
        root = self.fetch(turbo)
        self.write(root / f"{store.FETCHING}ab12cd34", 0)  # 異常終了で残った印
        self.assertFalse(self.remove("sd-turbo").left)
        self.assertFalse(root.parent.exists())
        self.assertTrue((self.hub / "moviemaker-video").is_dir())

    def test_a_partial_download_is_told_apart_and_removed(self):
        root = turbo.snapshot_root(self.hub)
        self.write(root / "unet/big.safetensors.part", 2_000_000)
        found = manage.usage("sd-turbo", self.hub)
        self.assertEqual((found.state, found.size), (manage.PARTIAL, 2_000_000))
        self.assertEqual(manage.remove(found).freed, 2_000_000)
        self.assertFalse(root.exists())

    def test_a_file_that_another_fetched_model_uses_stays(self):
        """2 つのモデルが、同じ保存先の同じファイルを使うとき。"""
        root = self.fetch(turbo)
        with patch.object(wan21, "snapshot_root", turbo.snapshot_root), patch.object(wan21, "_FILES", self.files[1:]):
            found = manage.usage("sd-turbo", self.hub)
            self.assertEqual(found.freed, BIG)
            self.assertFalse(manage.remove(found).left)
            self.assertEqual(self.names(root), ["config.json"])

    def test_a_file_that_became_shared_after_the_question_stays(self):
        root = self.fetch(turbo)
        found = manage.usage("sd-turbo", self.hub)
        with patch.object(wan21, "snapshot_root", turbo.snapshot_root), patch.object(wan21, "_FILES", self.files[1:]):
            manage.remove(found)
        self.assertEqual(self.names(root), ["config.json"])

    def test_the_same_content_in_two_models_is_counted_once(self):
        """ハードリンクで分け合う物は、片方を消しても空かない。もう片方は、そのまま使える。"""
        root, other = self.fetch(turbo), wan21.snapshot_root(self.hub)
        other.mkdir(parents=True)
        (other / "unet").mkdir()
        try:
            os.link(root / "unet/big.safetensors", other / "unet/big.safetensors")
        except OSError:
            self.skipTest("この保存先では、ハードリンクを作れない")
        self.write(other / "config.json")
        one, two = manage.usage("sd-turbo", self.hub), manage.usage("wan21-diffusers", self.hub)
        self.assertEqual((one.size, one.freed), (BIG + 10, 10))
        self.assertEqual(manage.total((one, two)), BIG + 20)
        self.assertEqual(manage.remove(one).freed, 10)
        self.assertEqual(manage.usage("wan21-diffusers", self.hub).freed, BIG + 10)

    def test_a_linked_folder_is_unhooked_and_its_target_stays(self):
        for inner in ("", "unet"):  # モデルの置き場の全体がリンクのときと、中のフォルダーだけのとき
            with self.subTest(inner=inner):
                target = self.outside / (inner or "all")
                kept = [self.write(target / name, BIG) for name in ("big.safetensors", "unet/big.safetensors")]
                root = turbo.snapshot_root(self.hub)
                link = root / inner if inner else root
                link_folder(target, link)
                found = manage.usage("sd-turbo", self.hub)
                self.assertEqual((found.state, found.size), (manage.LINKED, 0))
                self.assertEqual((manage.remove(found).left, os.path.lexists(link)), ((), False))
                self.assertEqual([path.stat().st_size for path in kept], [BIG, BIG])

    def test_a_linked_file_is_unhooked_and_its_target_stays(self):
        kept = self.write(self.outside / "big.safetensors", BIG)
        link = turbo.snapshot_root(self.hub) / "unet/big.safetensors"
        link.parent.mkdir(parents=True)
        try:
            os.symlink(kept, link)
        except OSError:
            self.skipTest("この PC では、ファイルへのリンクを作れない")
        self.assertFalse(self.remove("sd-turbo").left)
        self.assertFalse(os.path.lexists(link))
        self.assertEqual(kept.stat().st_size, BIG)

    def test_a_store_that_is_itself_a_link_is_left_alone(self):
        target = self.outside / "store"
        target.mkdir(parents=True)
        link_folder(target, self.hub / "moviemaker-video")
        root = turbo.snapshot_root(self.hub)
        self.write(root / "config.json")
        done = self.remove("sd-turbo")
        self.assertTrue(done.refused)
        self.assertTrue((root / "config.json").is_file())

    def test_a_model_being_fetched_stays(self):
        root = self.fetch(turbo)
        before = manage.usage("sd-turbo", self.hub)
        with store._FetchMark(root, self.files):
            self.assertIn("取得", manage.usage("sd-turbo", self.hub).blocked)
            self.assertIn("取得", manage.remove(before).refused)  # 確認している間に、取得が始まった
        self.assertEqual(self.names(root), ["config.json", "unet/big.safetensors"])
        self.assertFalse(manage.remove(before).refused)

    def test_a_model_that_came_with_the_app_stays(self):
        root = self.fetch(turbo)
        with patch.object(bundled_models, "folder", return_value=self.hub):
            self.assertIn("同梱", self.remove("sd-turbo").refused)
        self.assertTrue((root / "config.json").is_file())

    def test_a_file_in_use_is_told_and_the_rest_goes(self):
        root = self.fetch(turbo)
        real = disposal.erase

        def erase(path, *args):
            if Path(path).name == "big.safetensors":
                raise disposal.Busy(disposal.BUSY)
            return real(path, *args)
        with patch.object(disposal, "erase", erase):
            done = self.remove("sd-turbo")
        self.assertEqual((done.freed, done.left), (10, ((root / "unet/big.safetensors", disposal.BUSY),)))
        self.assertEqual(self.names(root), ["unet/big.safetensors"])

    def test_a_list_that_points_outside_is_not_followed(self):
        kept = self.write(self.hub / "moviemaker-video" / "other" / "config.json")
        root = turbo.snapshot_root(self.hub)
        self.write(root / "config.json")
        with patch.object(turbo, "_FILES", (item("../../other/config.json", 10), item(str(kept), 10), item("config.json", 10))):
            self.assertEqual(self.remove("sd-turbo").freed, 10)
        self.assertTrue(kept.is_file())

    def test_either_set_of_the_big_model_goes(self):
        """文を読む部品だけが違う 2 つの一式の、どちらを取得していても消せる。手元のファイルの控えは残す。"""
        common = item("vae/config.json", 5)
        with patch.object(wan14, "_FILES", (common, item("text_encoder/a.safetensors", 20))), \
                patch.object(wan14, "_FULL_FILES", (common, item("text_encoder/b.safetensors", 30))):
            root = wan14.snapshot_root(self.hub)
            self.write(root / "vae/config.json", 5)
            self.write(root / "text_encoder/b.safetensors", 30)
            self.assertEqual(manage.usage("wan22-a14b", self.hub).state, manage.FETCHED)
            self.assertEqual(self.remove("wan22-a14b").freed, 35)
            self.assertFalse(root.exists())

    def test_the_unpacked_tool_goes_with_its_model(self):
        """道具の zip から出した物は、出したときの一覧にある分だけを、いっしょに消す。"""
        with patch.object(h3, "_FILES", self.files):
            root = self.fetch(h3)
            folder = root / h3.UNPACKED
            self.write(folder / h3.TOOL, 40)
            self.write(folder / "自分の物.dll", 5)
            (folder / "files.json").write_text('{"version": "x", "files": {"sd-cli.exe": 40, "../../config.json": 10}}', encoding="utf-8")
            listing = (folder / "files.json").stat().st_size
            self.assertEqual(manage.usage("minimax-h3", self.hub).size, BIG + 50 + listing)
            self.remove("minimax-h3")
        self.assertEqual(self.names(root), ["tools/sd-cli/自分の物.dll"])


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class ScreenCase(Case):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def open(self, select="sd-turbo"):
        window = view.ModelCatalogView(None, select=select)
        self.addCleanup(view._finish_checks)  # 押したあとに始まった調べ物を、置き場を片付けたあとまで残さない
        self.addCleanup(window.close)
        self.settle(window)
        return window

    def settle(self, window):
        for job in (lambda: window.removing, lambda: window.checking):
            if job() is not None:
                job().wait()
            QApplication.processEvents()

    def row(self, window, model_id="sd-turbo"):
        return window.entries.item(next(at for at, entry in enumerate(ENTRIES) if entry.model_id == model_id))


class ScreenTest(ScreenCase):
    def test_the_list_shows_what_each_model_uses_and_the_total(self):
        self.fetch(turbo)
        self.fetch(wan21)
        window = self.open()
        self.assertIn("使っている大きさ 約 3 MB", self.row(window).text())
        self.assertTrue(self.row(window).text().endswith("  ·  取得済み"))
        self.assertNotIn("使っている大きさ", self.row(window, "wan22-a14b").text())
        self.assertIn("約 6 MB", window.used.text())
        self.assertEqual((window.remove.text(), window.remove.isEnabled()), ("このモデルを削除…", True))
        self.assertFalse(window.remove.autoDefault())

    def test_a_model_that_is_not_here_has_nothing_to_remove(self):
        window = self.open()
        self.assertFalse(window.remove.isEnabled())
        window.entries.setCurrentRow(0)  # モデルなしの行
        self.assertFalse(window.remove.isEnabled())

    def test_stopping_at_the_question_removes_nothing(self):
        root = self.fetch(turbo)
        window = self.open()
        with patch.object(window, "ask", return_value=False) as ask:
            window.remove.click()
        self.assertEqual(ask.call_count, 1)
        self.settle(window)
        self.assertEqual(self.names(root), ["config.json", "unet/big.safetensors"])
        self.assertTrue(window.remove.isEnabled())

    def test_removing_clears_the_files_and_the_row(self):
        root = self.fetch(turbo)
        window = self.open()
        with patch.object(window, "ask", return_value=True) as ask:
            window.remove.click()
            self.settle(window)
        said = ask.call_args.args[1]
        for part in ("SD-Turbo", "約 3 MB", str(root), "もう一度使うときは、取得し直します", "同じ置き場を使うほかのアプリでも、このモデルは使えなくなります"):
            self.assertIn(part, said)
        self.assertFalse(root.exists())
        self.assertTrue(self.row(window).text().endswith("アプリ内で取得できます"))
        self.assertFalse(window.remove.isEnabled())
        self.assertIn("SD-Turbo", window.result.text())
        self.assertIn("約 3 MB", window.result.text())

    def test_a_partial_download_has_its_own_words(self):
        self.write(turbo.snapshot_root(self.hub) / "unet/big.safetensors.part", 2_000_000)
        window = self.open()
        self.assertEqual(window.remove.text(), "取りかけを削除…")
        with patch.object(window, "ask", return_value=True) as ask:
            window.remove.click()
            self.settle(window)
        self.assertIn("取りかけ", ask.call_args.args[1])
        self.assertEqual(window.remove.text(), "このモデルを削除…")

    def test_the_question_starts_on_the_safe_side(self):
        window, seen = self.open(), []

        def run(box):
            seen.append((box.defaultButton().text(), box.escapeButton().text(), [each.text() for each in box.buttons()]))
        with patch.object(QMessageBox, "exec", run):
            self.assertFalse(window.ask("題", "文", "削除する"))
        self.assertEqual(seen[0][:2], ("やめる", "やめる"))
        self.assertIn("削除する", seen[0][2])

    def test_a_model_being_fetched_is_explained_without_a_question(self):
        root = self.fetch(turbo)
        with store._FetchMark(root, self.files):
            window = self.open()
            with patch.object(window, "ask") as ask:
                window.remove.click()
        self.assertFalse(ask.called)
        self.assertIn("取得", window.result.text())
        self.assertTrue((root / "config.json").is_file())

    def test_a_movie_being_made_keeps_its_model(self):
        root = self.fetch(turbo)
        window = self.open()
        with patch.object(window, "parent", return_value=SimpleNamespace(_instruction_job=object(), job=None)), patch.object(window, "ask") as ask:
            window.remove.click()
        self.assertFalse(ask.called)
        self.assertIn("動画の作成が終わってから", window.result.text())
        self.assertTrue((root / "config.json").is_file())

    def test_the_chat_forgets_the_removed_model(self):
        self.fetch(turbo)
        window, forget = self.open(), Mock()
        editor = SimpleNamespace(_instruction_job=None, job=None, forget_lost_models=forget)
        with patch.object(window, "parent", return_value=editor), patch.object(window, "ask", return_value=True):
            window.remove.click()
            self.settle(window)
        forget.assert_called_once_with()

    def test_what_could_not_be_removed_is_told(self):
        self.fetch(turbo)
        window = self.open()
        with patch.object(window, "ask", return_value=True), patch.object(disposal, "erase", side_effect=disposal.Busy(disposal.BUSY)):
            window.remove.click()
            self.settle(window)
        self.assertIn("2 個のファイルが残りました", window.result.text())
        self.assertIn(disposal.BUSY, window.result.text())
        self.assertTrue(window.remove.isEnabled())

    def test_an_available_old_model_remains_selectable_after_removal(self):
        """利用者が選べる既存モデルは、削除後も再取得できる。"""
        root = self.fetch(wan21)
        window = self.open(select=None)
        row = self.row(window, "wan21-diffusers")
        self.assertFalse(row.isHidden())
        window.entries.setCurrentItem(row)
        with patch.object(window, "ask", return_value=True):
            window.remove.click()
            self.settle(window)
        self.assertFalse(root.exists())
        self.assertFalse(row.isHidden())
        self.assertIs(window.entries.currentItem(), row)
        self.assertTrue(window.download.isEnabled())
        self.assertTrue(window.own.isEnabled())
        self.assertFalse(window.remove.isEnabled())
        self.assertIn("アプリ内で取得できます", row.text())

    def test_an_unsupported_model_leaves_the_list_and_the_selection_moves(self):
        """実行経路がないモデルは削除後に隠れ、隠れた行を選んだままにしない。"""
        root = self.fetch(turbo)
        window = self.open(select=None)
        row = self.row(window, "sd-turbo")
        self.assertFalse(row.isHidden())
        window.entries.setCurrentItem(row)
        self.assertFalse(window.download.isEnabled())
        with patch.object(window, "ask", return_value=True):
            window.remove.click()
            self.settle(window)
        self.assertFalse(root.exists())
        self.assertTrue(row.isHidden())
        self.assertIsNot(window.entries.currentItem(), row)
        self.assertFalse(window.entries.currentItem().isHidden())

    def test_the_new_parts_do_not_overlap(self):
        self.fetch(turbo)
        window = self.open()
        window.say("「SD-Turbo」を削除しました。約 3 MB の空きができました。")
        window.show()
        parts = [window.used, window.result, window.remove, window.details, *(each for each in window.findChildren(QPushButton) if each is not window.remove)]
        until = time.monotonic() + 5
        while True:  # 窓の大きさと並びは、出したあとに何回かに分けて決まる。決まった形を見る
            QApplication.processEvents()
            areas = [QRect(each.mapTo(window, each.rect().topLeft()), each.size()) for each in parts]
            if all(window.rect().contains(area) for area in areas) or time.monotonic() > until:
                break
            time.sleep(.02)
        for at, area in enumerate(areas):
            self.assertTrue(window.rect().contains(area), f"{parts[at].text()} {area} が {window.rect()} に収まらない")
            self.assertFalse([parts[other].text() for other in range(at) if area.intersects(areas[other])], parts[at].text())


class HelperTest(ScreenCase):
    """翻訳と脚本のモデル。動画を作る物ではないが、置き場を使うので、同じ一覧で大きさを見て、削除できるようにする。"""
    def setUp(self):
        super().setUp()
        words = item("source.spm", 10)
        for name, weights, size in (("_FILES", "half", 2_000_000), ("_FULL_FILES", "full", 4_000_000), ("_LEGACY_FILES", "small", 1_000_000)):
            self.enterContext(patch.object(translator, name, (item(f"onnx/{weights}.onnx", size), words)))
        self.enterContext(patch.object(writer, "_FILES", self.files))

    def shared(self, module):
        """作成の処理や、ほかのアプリが、Hugging Face の並びで取得した物。"""
        root = self.hub / ("models--" + module.REPOSITORY.replace("/", "--")) / "snapshots" / module.REVISION
        for each in module._FILES:
            self.write(root / each.path, each.size)
        return root

    def test_they_are_removed_from_the_same_list(self):
        for model_id, module in (("translator", translator), ("writer", writer)):
            with self.subTest(model_id):
                root = self.fetch(module)
                window = self.open(select=model_id)
                self.assertTrue(self.row(window, model_id).text().endswith("  ·  取得済み"))
                with patch.object(window, "ask", return_value=True):
                    window.remove.click()
                    self.settle(window)
                self.assertFalse(root.exists())
                self.assertTrue(self.row(window, model_id).text().endswith("アプリ内で取得できます"))

    def test_they_are_fetched_from_the_same_button(self):
        for model_id, module in (("translator", translator), ("writer", writer)):
            with self.subTest(model_id), patch.object(view, "ModelDownloadView") as opened:
                self.open(select=model_id).download.click()
                self.assertEqual(opened.call_args.kwargs["profile"].revision, module.REVISION)
                opened.return_value.exec.assert_called_once_with()

    def test_the_weights_of_older_versions_go_too(self):
        root = self.fetch(translator)
        self.write(root / "onnx/full.onnx", 4_000_000)
        self.write(root / "onnx/small.onnx", 1_000_000)
        found = manage.usage("translator", self.hub)
        self.assertEqual((found.state, found.size), (manage.FETCHED, 7_000_010))
        self.assertFalse(manage.remove(found).left)
        self.assertFalse(root.exists())

    def test_only_the_oldest_weights_can_be_removed(self):
        """もっと前の版の物だけが残る PC でも、見えない物として残さない。"""
        root = translator.snapshot_root(self.hub)
        self.write(root / "onnx/small.onnx", 1_000_000)
        self.assertEqual(manage.usage("translator", self.hub).size, 1_000_000)
        self.assertEqual(self.remove("translator").freed, 1_000_000)

    def test_a_model_in_another_place_is_not_offered_again(self):
        """ほかのアプリが取得した物を、そのまま使えるのに「取得できます」と出すと、同じ物をもう一度取得させる。"""
        for model_id, module in (("writer", writer),):
            with self.subTest(model_id):
                root = self.shared(module)
                window = self.open(select=model_id)
                self.assertTrue(self.row(window, model_id).text().endswith(view.ELSEWHERE))
                self.assertFalse(window.remove.isEnabled())
                self.assertIn("ほかのアプリ", window.remove.toolTip())
                self.assertEqual(self.names(root), ["config.json", "unet/big.safetensors"])
                self.assertNotIn("まだ取得していません", window.used.text())


if __name__ == "__main__":
    unittest.main()
