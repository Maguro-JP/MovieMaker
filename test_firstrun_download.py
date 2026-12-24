"""初めての人がモデルを取得するときの、失敗と中止の伝え方を確かめる。

どの失敗でも、英語の OS の文ではなく、次に何をすればよいかを日本語で出す。
通信はすべて差し替え、実際には取得しない。
"""
import errno
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import video_model_store as store
try:
    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QColor, QPalette
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from moviemaker.model_download_view import ModelDownloadView, translator_profile, wan21_diffusers_profile
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    QApplication = None


class SizeTextTest(unittest.TestCase):
    def test_small_model_is_shown_in_megabytes(self):
        # 112 MB の翻訳モデルを「0.1 GB」と見せない
        self.assertEqual(store.format_size(111_543_375), "112 MB")
        self.assertEqual(store.format_size(28_900_000_000), "28.9 GB")


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class FirstRunDownloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp) / "shared"
        self.payload = {f"split_files/vae/test-{i}.safetensors": bytes([i + 1]) * 17 for i in range(2)}
        entries = tuple(store.ModelFile(p, len(b), hashlib.sha256(b).hexdigest())
                        for p, b in self.payload.items())
        self.enterContext(patch.object(store, "FILES", entries))
        self.enterContext(patch.object(store, "_sleep"))  # つなぎ直しの待ち時間を、実際には眠らない

    def open(self, profile=None):
        dialog = ModelDownloadView(cache=self.root, profile=profile)
        dialog.show()
        self.addCleanup(dialog.close)
        return dialog

    def download(self, dialog):
        dialog.consent.setChecked(True)
        dialog.download.click()
        self.wait(dialog)

    def wait(self, dialog):
        for _ in range(3000):
            if dialog.worker is None:
                return
            QTest.qWait(10)
        self.fail("取得が 30 秒で終わりませんでした")

    def assertJapaneseWithNextStep(self, text):
        self.assertNotIn("Errno", text)
        self.assertNotIn("timed out", text)
        self.assertIn("もう一度", text)

    def test_disk_full_while_writing_is_explained(self):
        real_fdopen = os.fdopen

        class Full:
            # 書き込みのときにだけ、ディスクがいっぱいになったことにする
            def __init__(self, handle):
                self.handle = handle

            def write(self, data):
                raise OSError(errno.ENOSPC, "No space left on device")

            def __getattr__(self, name):
                return getattr(self.handle, name)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.handle.close()
        with patch.object(store, "_official_stream", side_effect=lambda f: io.BytesIO(self.payload[f.path])), \
                patch.object(store.os, "fdopen", side_effect=lambda fd, mode: Full(real_fdopen(fd, mode))):
            dialog = self.open()
            self.download(dialog)
        self.assertIn("空き容量", dialog.message.text())
        self.assertJapaneseWithNextStep(dialog.message.text())

    def test_disk_full_before_download_says_what_to_do(self):
        usage = shutil.disk_usage(tempfile.gettempdir())
        with patch.object(store.shutil, "disk_usage", return_value=usage._replace(free=0)):
            dialog = self.open()
            self.download(dialog)
        self.assertIn("空き容量", dialog.message.text())
        self.assertIn("GB", dialog.message.text().replace("MB", "GB"))
        self.assertJapaneseWithNextStep(dialog.message.text())

    def test_timeout_waiting_for_answer_is_a_network_failure(self):
        # 接続後の応答待ちで切れると、urllib は URLError に包まず TimeoutError を出す
        with patch.object(store, "_official_stream", side_effect=TimeoutError("timed out")):
            dialog = self.open()
            self.download(dialog)
        self.assertIn("通信に失敗しました", dialog.message.text())
        self.assertJapaneseWithNextStep(dialog.message.text())

    def test_rate_limit_says_wait_instead_of_check_connection(self):
        # 配布元の回数制限（HTTP 429）は接続の問題ではない。「接続を確かめて」と言わず、待つよう伝える
        from urllib.error import HTTPError
        refused = HTTPError("https://example.invalid/", 429, "Too Many Requests", {}, None)
        # 待ち直し（最大 3 回）を使い切ったあとの文を見る。実際には眠らない
        self.enterContext(patch.object(store, "_sleep", lambda _seconds: None))
        with patch.object(store, "_official_stream", side_effect=refused):
            dialog = self.open()
            self.download(dialog)
        self.assertIn("429", dialog.message.text())
        self.assertIn("待って", dialog.message.text())
        self.assertNotIn("接続を確かめて", dialog.message.text())
        self.assertJapaneseWithNextStep(dialog.message.text())

    def test_cancel_tells_how_to_resume(self):
        dialog = self.open()

        class Stream(io.BytesIO):
            def read(self, size=-1):
                dialog.worker.cancel.set()
                return super().read(size)
        with patch.object(store, "_official_stream", side_effect=lambda f: Stream(self.payload[f.path])):
            self.download(dialog)
        self.assertIn("中止しました", dialog.message.text())
        self.assertIn("もう一度「ダウンロード」", dialog.message.text())
        self.assertIn("取りかけの分も残ります", dialog.message.text())
        self.assertIn("続きから", dialog.message.text())

    def test_use_before_download_points_to_download(self):
        dialog = self.open(wan21_diffusers_profile())
        dialog.select.click()
        self.wait(dialog)
        self.assertIn("揃っていません", dialog.message.text())
        self.assertIn("「ダウンロード」", dialog.message.text())

    def test_translator_shows_megabytes_and_no_video_wording_when_done(self):
        profile = translator_profile()
        dialog = self.open(profile)
        texts = " ".join(label.text() for label in dialog.findChildren(type(dialog.message)))
        self.assertNotIn("0.1 GB", texts)
        self.assertIn("MB", texts)
        self.assertNotIn("動画モデルのダウンロード", dialog.windowTitle())
        from moviemaker import translator_model_store as model
        payload = {a.path: bytes([7]) * 11 for a in model._FILES}
        files = tuple(model._Artifact(a.path, 11, hashlib.sha256(payload[a.path]).hexdigest()) for a in model._FILES)
        with patch.object(model, "_FILES", files), \
                patch.object(model, "_open", side_effect=lambda a, start=0: io.BytesIO(payload[a.path])):
            dialog.profile = translator_profile()
            self.download(dialog)
        self.assertIn(f"{len(files)}点を照合済み", dialog.message.text())
        self.assertNotIn("AI動画の動作確認", dialog.message.text())
        self.assertIn("日本語", dialog.message.text())

    def test_translator_sizes_on_screen_match_the_model_definition(self):
        # 同意の前に見せる容量は 1 か所だけに出し（B-163）、モデルの定義の合計と合う
        from moviemaker import translator_model_store as model
        for total in (model.TOTAL_BYTES, 1_234_000_000):
            with self.subTest(total=total), patch.object(model, "TOTAL_BYTES", total):
                dialog = self.open(translator_profile())
                # 保存先のパスは容量の表記ではないので、行ごと除く
                texts = "\n".join(line for label in dialog.findChildren(type(dialog.message))
                                  for line in label.text().splitlines() if not line.startswith("保存先: "))
                sizes = re.findall(r"[\d.,]+ [MG]B", texts)
                self.assertEqual(sizes, [store.format_size(total)], texts)

    def test_links_are_readable_on_dark_background(self):
        from moviemaker.desktop import Editor
        settings = QSettings(str(self.root.parent / "s.ini"), QSettings.Format.IniFormat)
        editor = Editor(settings=settings)
        self.addCleanup(editor.close)
        link = self.app.palette().color(QPalette.ColorRole.Link)
        background = QColor("#161923")
        # 暗い背景の上で読めるよう、明るさの差を十分に取る
        self.assertGreater(link.lightness() - background.lightness(), 100)


if __name__ == "__main__":
    unittest.main()
