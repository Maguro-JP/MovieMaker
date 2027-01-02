"""Native Qt interaction through real staged-file verification (tiny fixtures)."""
from dataclasses import replace
import hashlib
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import video_model_store as store
try:
    from PySide6.QtCore import QPoint, QSize, Qt
    from PySide6.QtGui import QKeySequence
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLabel
    from moviemaker import window_fit
    from moviemaker.model_catalog import ENTRIES
    from moviemaker.model_catalog_view import ModelCatalogView
    from moviemaker.model_download_view import ModelDownloadView, Transfer, wan_profile
    from test_ltx_catalog import LtxCatalogTest  # included by the existing desktop PR suite
    from test_wan22_catalog import WanCatalogTest
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    QApplication = None


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class ProfileTest(unittest.TestCase):
    def test_the_links_and_the_terms_are_in_their_own_fields(self):
        """欄を途中に足すと、並びで渡していた値が 1 つずれる。利用条件の文の所に、配布元の URL が出てしまう。"""
        from moviemaker import model_download_view as view
        profiles = {name: getattr(view, name)() for name in dir(view) if name.endswith("_profile") and name[0] != "_"}
        self.assertGreater(len(profiles), 8)
        for name, profile in profiles.items():
            with self.subTest(name):
                self.assertFalse(profile.terms.startswith("http"))
                for link in (profile.terms_url, profile.encoder_source_url):
                    self.assertTrue(link is None or link.startswith("https://"), link)
        self.assertIn("t5", view.ltx_profile().encoder_source_url)


class TestModelDownload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp) / "shared"
        self.payload = {f"split_files/vae/test-{i}.safetensors": bytes([i + 1]) * 17
                        for i in range(3)}
        self.entries = tuple(store.ModelFile(p, len(b), hashlib.sha256(b).hexdigest())
                             for p, b in self.payload.items())
        self.enterContext(patch.object(store, "FILES", self.entries))
        self.net = self.enterContext(patch.object(
            store, "_official_stream", side_effect=lambda f: io.BytesIO(self.payload[f.path])))
        self.dialog = ModelDownloadView(cache=self.root)
        self.dialog.show()
        self.addCleanup(self.dialog.close)

    def wait_transfer(self):
        self.assertIsNotNone(self.dialog.worker)
        until = time.monotonic() + 60
        while time.monotonic() < until:
            if self.dialog.worker is None:
                return
            # QTest.qWait は GIL を持ったまま待つので、取得のスレッドがほとんど進めない
            QApplication.processEvents()
            time.sleep(.01)
        self.fail("Model worker did not finish within 60 seconds")

    def test_the_check_after_the_last_byte_shows_how_far_it_is(self):
        """大きいモデルの照合は分の単位で続く。取得の 100% のまま動かないと、終わらないように見える。"""
        shown, real = [], self.dialog.show_check

        def show(*args):
            real(*args)
            shown.append((self.dialog.message.text(), self.dialog.progress.value()))
        with patch.object(self.dialog, "show_check", show):
            self.dialog.consent.setChecked(True)
            self.dialog.start(True)
            self.wait_transfer()
        self.assertEqual(shown, [(f"ファイルが正しいかを確かめています: test-{i}.safetensors\n100%", 100) for i in range(3)])
        self.assertIn("3点を照合済みです", self.dialog.message.text())

    def test_the_list_says_which_models_are_already_here(self):
        """取得し終えても「取得できます」のままだと、また取得が要るように見える。"""
        from moviemaker import model_catalog_view as catalog
        row = next(i for i, entry in enumerate(catalog.ENTRIES) if entry.model_id == "wan22-files")
        with patch.object(catalog, "hub_folder", return_value=self.root):
            window = catalog.ModelCatalogView(None)
            self.addCleanup(window.close)
            line = window.entries.item(row)

            def looked():
                window.checking.wait()
                QApplication.processEvents()
                return line.text()
            self.assertTrue(looked().endswith("アプリ内で取得できます"))
            root = store.snapshot_root(self.root)
            for count, (path, body) in enumerate(self.payload.items(), 1):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_bytes(body)
                window.look()
                self.assertTrue(looked().endswith("  ·  取得済み" if count == 3 else "途中まで取得済み"), line.text())
            window.entries.setCurrentRow(row)
            next(iter(root.rglob("*.safetensors"))).unlink()
            with patch.object(catalog, "ModelDownloadView"):
                window.open_download()  # 取得の画面を閉じたら、行を見直す
            self.assertTrue(looked().endswith("途中まで取得済み"))

    def test_opening_the_list_does_not_wait_for_a_slow_drive(self):
        from moviemaker import model_catalog_view as catalog
        gate = threading.Event()
        self.addCleanup(gate.set)
        with patch.object(catalog, "fetched_mark", side_effect=lambda entry: gate.wait(30) and ""):
            window = catalog.ModelCatalogView(None)
            self.assertTrue(window.checking.isRunning())
            window.close()
            gate.set()
            self.assertTrue(window.checking.wait(5000))

    def test_the_app_can_end_while_the_list_is_being_looked_up(self):
        """確認のスレッドを残したまま終わると、Windows では異常終了（0xC0000409）になる。"""
        code = ("import time\n"
                "from PySide6.QtWidgets import QApplication\n"
                "from moviemaker import model_catalog_view as catalog\n"
                "app = QApplication([])\n"
                "catalog.fetched_mark = lambda entry: time.sleep(.3) or ''\n"
                "window = catalog.ModelCatalogView(None)\n"
                "window.close()\n"
                "assert window.checking.isRunning()\n")
        done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent, capture_output=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_choosing_the_model_shows_how_far_the_check_is(self):
        job = Transfer(self.root, True, None, wan_profile())
        job.run()
        for selecting in (False, True):
            with self.subTest(selecting=selecting):
                profile = replace(wan_profile(), verified_selection=lambda cache, cancel: wan_profile().verify(cache, cancel=cancel))
                job, told = Transfer(self.root, False, None, profile, selecting), []
                job.checking.connect(lambda path, done, size: told.append(done))
                job.run()
                self.assertEqual(told, [17] * 3)

    def test_download_only_after_click_and_offline_verify(self):
        d = self.dialog
        self.assertFalse(d.download.isEnabled())
        d.start(True)
        self.net.assert_not_called()
        self.assertFalse(self.root.exists())
        QTest.mouseClick(d.verify, Qt.MouseButton.LeftButton)
        self.wait_transfer()
        self.assertIn("0 / 3", d.message.text())
        self.net.assert_not_called()
        self.assertFalse(self.root.exists())
        QTest.mouseClick(d.consent, Qt.MouseButton.LeftButton, pos=QPoint(8, d.consent.height() // 2))
        self.assertTrue(d.consent.isChecked())
        self.assertTrue(d.download.isEnabled())
        self.net.assert_not_called()
        QTest.mouseClick(d.download, Qt.MouseButton.LeftButton)
        self.wait_transfer()
        self.assertEqual(self.net.call_count, 3)
        self.assertIn("3点を照合済み", d.message.text())
        self.assertIn("動作確認はまだ", d.message.text())
        for p, b in self.payload.items():
            self.assertEqual((store.snapshot_root(self.root) / p).read_bytes(), b)
        self.net.reset_mock()
        QTest.mouseClick(d.verify, Qt.MouseButton.LeftButton)
        self.wait_transfer()
        self.assertIn("3点を照合済み", d.message.text())
        self.net.assert_not_called()

    def test_a_person_who_is_away_is_told_when_the_download_ends(self):
        """済んだときと失敗したときに知らせる。自分で中止した人と、窓を見ている人には知らせない。"""
        def cancelled(_file):
            self.dialog.worker.cancel.set()
            raise store.ModelDownloadCancelled()
        good = self.net.side_effect
        self.dialog.consent.setChecked(True)
        for stream, active, times in ((lambda _: io.BytesIO(b"!" * 17), None, 1), (cancelled, None, 0),
                                      (good, None, 1), (good, self.dialog, 0)):
            self.net.side_effect = stream
            with self.subTest(times=times, active=active), patch.object(QApplication, "activeWindow", return_value=active), \
                    patch.object(QApplication, "alert") as alert:
                self.dialog.start(True)
                self.wait_transfer()
                self.assertEqual([call.args[0] for call in alert.call_args_list], [self.dialog] * times)

    def test_size_is_written_once(self):
        """B-163: 同じ大きさを、説明の文と下の行に、違う言い方（約と最大）で並べない。"""
        from moviemaker import model_download_view as view
        for profile in (view.translator_profile(), view.writer_profile(), view.turbo_profile(), view.fine_profile()):
            with self.subTest(profile=profile.title):
                dialog = ModelDownloadView(cache=self.root, profile=profile)
                self.addCleanup(dialog.close)
                size = store.format_size(profile.total_bytes)
                self.assertNotIn(size, profile.description)
                self.assertIn(size, dialog.info.text())

    def test_hash_failure_does_not_mark_downloaded(self):
        self.net.side_effect = lambda _: io.BytesIO(b"!" * 17)
        self.dialog.consent.setChecked(True)
        QTest.mouseClick(self.dialog.download, Qt.MouseButton.LeftButton)
        self.wait_transfer()
        self.assertIn("SHA-256", self.dialog.message.text())
        self.assertNotIn("照合済み", self.dialog.message.text())
        self.assertEqual(list(self.root.rglob("*.safetensors")), [])
        self.assertEqual(list(self.root.rglob("*.part")), [])

    def leave_partial(self, index, size):
        path, data = list(self.payload.items())[index]
        part = store.snapshot_root(self.root) / (path + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(data[:size])
        return part

    def reopen(self):
        dialog = ModelDownloadView(cache=self.root)
        self.addCleanup(dialog.close)
        return dialog

    def test_opening_with_a_partial_tells_its_size_and_how_to_continue(self):
        self.assertEqual(self.dialog.message.text(), "取得はボタンを押したときだけ始まります。")
        self.leave_partial(0, 5)
        self.leave_partial(2, 7)
        text = self.reopen().message.text()
        self.assertIn("取りかけ", text)
        self.assertIn("2 点", text)
        self.assertIn("12 バイト", text)
        self.assertIn("「ダウンロード」で続きから取得します", text)
        self.assertIn("取得はボタンを押したときだけ始まります。", text)
        self.net.assert_not_called()

    def test_broken_files_are_all_named_until_the_model_is_fetched_again(self):
        """壊れたモデルの案内からこの画面に来た人が、合わないファイルの全部を 1 度に知り、取得し直せること。"""
        folder = store.snapshot_root(self.root)
        for damage in (lambda data: b"#" * len(data), lambda data: data[:-1], lambda data: b""):  # 同じ大きさ、短い、空
            with self.subTest(size=len(damage(b"x" * 17))):
                for path, data in self.payload.items():
                    (folder / path).parent.mkdir(parents=True, exist_ok=True)
                    (folder / path).write_bytes(damage(data))
                d = ModelDownloadView(cache=self.root)
                self.addCleanup(d.close)
                self.dialog = d
                opened = d.message.text()
                self.assertNotIn("必要はありません", opened)
                d.consent.setChecked(True)
                d.start(True)
                self.wait_transfer()
                for text in (opened, d.message.text()):
                    for path in self.payload:
                        self.assertIn(path, text)
                    self.assertIn("外へ移してから", text)
                    self.assertIn("「ダウンロード」", text)
                self.assertTrue(all((folder / path).is_file() for path in self.payload), "利用者のファイルは消しません。")
                for path in self.payload:  # 案内どおりに移す
                    (folder / path).replace(self.root / Path(path).name)
                d.start(True)
                self.wait_transfer()
                self.assertIn("3点を照合済みです", d.message.text())

    def test_opening_a_complete_model_reads_only_small_files(self):
        # 数 GB の重みを、画面を開くたびに読まない。重みの中身は「取得済みを確認」で照合する
        folder = store.snapshot_root(self.root)
        for path, data in self.payload.items():
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_bytes(b"#" * len(data))
        with patch.object(store, "SMALL_FILE", 16), patch.object(Path, "open", side_effect=AssertionError("重みを読みました")):
            text = ModelDownloadView(cache=self.root).message.text()
        self.assertIn("取得済みです", text)
        self.assertIn("「取得済みを確認」", text)
        self.assertNotIn("必要はありません", text, "中身を見ていないのに、取得し直さなくてよいと言い切りません。")

    def test_a_partly_fetched_model_shows_only_the_rest_as_the_amount_to_fetch(self):
        path, data = list(self.payload.items())[1]
        done = store.snapshot_root(self.root) / path
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_bytes(data)
        self.leave_partial(0, 5)
        from PySide6.QtWidgets import QLabel
        words = [label.text() for label in self.reopen().findChildren(QLabel)]
        left = sum(map(len, self.payload.values())) - len(data) - 5
        self.assertTrue(any(f"これから取得する量: 約{store.format_size(left)}" in text or
                            f"これから取得する量: {left:,} バイト" in text for text in words), words)
        self.assertFalse(any("最大" in text for text in words), words)

    def test_the_amount_follows_what_was_fetched_before_it_stopped(self):
        """取得が途中で止まった窓を閉じずに、続きを押す人にも、残りの量を伝える。"""
        path, data = list(self.payload.items())[0]

        def stop(**_kwargs):
            done = store.snapshot_root(self.root) / path
            done.parent.mkdir(parents=True, exist_ok=True)
            done.write_bytes(data)
            raise store.ModelStoreError("通信が切れました")
        dialog = ModelDownloadView(cache=self.root, profile=replace(wan_profile(), download=stop))
        self.addCleanup(dialog.close)
        self.assertIn("最大", dialog.info.text())
        dialog.consent.setChecked(True)
        dialog.start(True)
        while dialog.worker is not None:
            self.app.processEvents()
        self.assertIn("通信が切れました", dialog.message.text())
        self.assertIn("これから取得する量: 34 バイト", dialog.info.text())

    def test_large_partial_is_shown_in_the_same_unit_as_the_model(self):
        with patch.object(store, "partial_files", return_value=(("split_files/vae/test-0.safetensors.part", 4_194_304_000),)):
            self.assertIn("約4.2 GB", self.reopen().message.text())

    def test_cancel_says_the_same_before_and_after_the_job_stops(self):
        import threading
        entered, release = threading.Event(), threading.Event()

        def slow(item):
            entered.set()
            release.wait(5)
            return io.BytesIO(self.payload[item.path])
        self.net.side_effect = slow
        d = self.dialog
        d.consent.setChecked(True)
        d.download.click()
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(5))
        d.reject()
        # 1 バイトも取れていないので、取りかけには触れない
        self.assertEqual(d.message.text(), "中止を受け付けました。照合済みのファイルは残ります。")
        release.set()
        self.wait_transfer()
        self.assertIn("取得を中止しました。照合済みのファイルは残ります。", d.message.text())

    def test_cancel_of_a_check_does_not_talk_about_partials(self):
        import threading
        entered, release = threading.Event(), threading.Event()

        def slow(cache, **kwargs):
            entered.set()
            release.wait(5)
            raise store.ModelDownloadCancelled("中止")
        d = self.dialog
        with patch.object(store, "verify_video_files", side_effect=slow):
            d.verify.click()
            self.addCleanup(release.set)
            self.assertTrue(entered.wait(5))
            d.reject()
            self.assertEqual(d.message.text(), "中止を受け付けました。")
            release.set()
            self.wait_transfer()
        self.assertEqual(d.message.text(), "確認を中止しました。")

    def test_starting_over_is_explained_under_the_progress_of_that_file(self):
        from urllib.error import HTTPError
        self.leave_partial(0, 5)
        refused = HTTPError("https://huggingface.co/x", 416, "Range Not Satisfiable", {}, None)
        shown = []
        show = ModelDownloadView.show_progress

        def record(view, name, done, size):
            show(view, name, done, size)
            shown.append((name, view.message.text()))
        d = self.dialog
        with patch.object(store, "_official_resume", side_effect=refused), \
                patch.object(ModelDownloadView, "show_progress", record):
            d.consent.setChecked(True)
            d.download.click()
            self.wait_transfer()
        self.assertIn("3点を照合済み", d.message.text())
        note = "配布元が続きからの取得に応じないため、最初から取得します。"
        first = [text for name, text in shown if name == "split_files/vae/test-0.safetensors"]
        # 取りかけを読み終えた時点（続きを頼む前）には出さず、取り直しが始まってから出す
        self.assertNotIn(note, first[0])
        self.assertIn(note, first[-1])
        self.assertIn("17 / 17 バイト", first[-1])
        others = [text for name, text in shown if name != "split_files/vae/test-0.safetensors"]
        self.assertTrue(others)
        for text in others:
            self.assertNotIn(note, text)

    def test_long_failure_text_is_not_cut_off(self):
        # 空き不足の文は、取りかけの場所と空きの作り方まで入るので長い。窓に収まらない分は、窓を広げて見せる。
        # 文字の幅は PC ごとに違うので、どの PC でも最初の窓に収まらない長さの文で確かめる
        from PySide6.QtWidgets import QLabel
        d = self.dialog
        d.consent.setChecked(True)
        with patch.object(store, "_official_stream", side_effect=store.ModelStoreError("空きが足りません。" * 60)):
            d.download.click()
            self.wait_transfer()
        QTest.qWait(50)
        self.assertEqual(d.message.text(), "空きが足りません。" * 60)
        for label in d.findChildren(QLabel):
            if label.wordWrap():
                self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()), label.text()[:20])

    def test_a_new_text_is_placed_at_once(self):
        """次の並べ直しを待つと、忙しい PC では、その間、文が 1 行分の高さで切れて見える。"""
        d = self.dialog
        QTest.qWait(50)
        for count in (5, 15, 25, 60):  # 今の窓に収まる長さと、窓を広げる長さ
            d.say("空きが足りません。" * count)
            self.assertGreaterEqual(d.message.height(), d.message.heightForWidth(d.message.width()), count)

    def test_a_text_is_shown_whole_when_the_window_scrolls(self):
        """画面に入り切らず、上をスクロールする形になった窓でも、折り返した文の行を切らない。"""
        d = self.dialog
        for size in ((300, 170), (800, 170)):
            d.hide()
            with patch.object(window_fit, "room", return_value=QSize(*size)):
                d.show()
            body = d.findChild(window_fit.Body)
            self.assertIsNotNone(body, size)
            for count in (5, 15, 60):
                with self.subTest(size=size, count=count):
                    d.say("空きが足りません。" * count)
                    for label in d.findChildren(QLabel):
                        self.assertGreaterEqual(label.height(), label.heightForWidth(label.width()), label.text()[:20])
                    top = d.message.mapTo(body.viewport(), QPoint(0, 0)).y()
                    self.assertTrue(-d.message.height() < top < body.viewport().height(), "知らせが、見えている所に無い")

    def test_a_long_windows_place_does_not_widen_the_window(self):
        """区切りが \\ の場所は、そのままだと 1 語になり、窓の全体が横に広がる。"""
        place = Path("C:\\Users\\" + "a" * 60 + "\\AppData\\Local\\" + "b" * 60 + "\\models") / "hub" / "model" / "main"
        d = self.dialog
        d.profile = replace(d.profile, snapshot_root=lambda cache: place)
        d.show_amount()
        self.assertLessEqual(d.info.minimumSizeHint().width(), 400)
        self.assertIn(str(place), d.info.text())
        d.info.setSelection(0, len(QLabel.text(d.info)))
        QTest.keySequence(d.info, QKeySequence.StandardKey.Copy)
        self.assertIn(str(place), QApplication.clipboard().text())  # 貼り付けて使えるように、折り返しの印を入れない

    def test_catalog_does_not_offer_unintegrated_downloads(self):
        catalog = ModelCatalogView(None)
        self.addCleanup(catalog.close)
        chosen = {"wan22-a14b", "wan22-i2v-a14b", "minimax-h3", "wan21-diffusers", "wan22-diffusers", "vace13-diffusers", "ltx-diffusers"}  # 取得したら、そのまま選ぶ
        plain = {"fine-picture", "translator", "writer"}
        # このアプリに実行経路がない物は、新しく取得させない
        for row, entry in enumerate(ENTRIES):
            catalog.entries.setCurrentRow(row)
            self.assertEqual(catalog.download.isEnabled(), entry.model_id in chosen | plain, entry.label)
            if entry.model_id in plain:
                with self.subTest(entry.label), patch("moviemaker.model_catalog_view.ModelDownloadView") as opened:
                    catalog.download.click()
                    opened.assert_called_once()
                    self.assertEqual(opened.call_args.kwargs["profile"].revision, entry.revision)
                    opened.return_value.exec.assert_called_once_with()
        self.net.assert_not_called()

    def test_catalog_summaries_name_buttons_the_window_has(self):
        """説明が入口として挙げるボタンは、今の画面にある名前で書く（無い名前だと、入口を探せない）。"""
        source = (Path(__file__).parent / "moviemaker" / "desktop.py").read_text(encoding="utf-8")
        buttons = set(re.findall(r'QPushButton\("([^"]+)"', source))
        named = [(entry.label, name) for entry in ENTRIES
                 for name in re.findall(r"「([^」]+)」から利用できます", entry.summary)]
        self.assertTrue(named, "入口を挙げる説明が 1 つも無い")
        for label, name in named:
            with self.subTest(model=label):
                self.assertIn(name, buttons)

# Exercise the VACE profile in the existing Windows CI test entry point.
from test_vace_catalog import VaceCatalogTest  # noqa: E402,F401
from test_wan21_managed import Wan21CatalogTests, Wan21ManagedTests, Wan21TranslatorTests  # noqa: E402,F401
