"""初回の流れ: 取得済み／未取得の表示と、配布元の混雑（429/503）での待ち直し。

本物のモデルは取得しない。ファイルの一覧の容量を小さく差し替え、その容量の空のファイルで
「そろっている」状態を作る。本物の容量（数 GB）で作ると、Windows では疎なファイルにならず
CI のディスクを使い切るため。
"""
import io
import os
import sys
import tempfile
import unittest
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import getting_started  # noqa: E402
from moviemaker import translator_model_store as translator  # noqa: E402
from moviemaker import video_model_store as store  # noqa: E402
from moviemaker import wan_a14b_model_store as wan14  # noqa: E402
from moviemaker.model_download_view import ModelDownloadView, translator_profile  # noqa: E402


def small_files(test):
    """各モデルのファイル一覧の容量と照合の値を、試験の間だけ、fill の置く数バイトの物に差し替える。"""
    import dataclasses
    import hashlib
    for module in (wan14, translator):
        shrunk = tuple(dataclasses.replace(a, size=min(a.size, 7), sha256=hashlib.sha256(bytes(min(a.size, 7))).hexdigest())
                       for a in module._FILES)
        patcher = patch.object(module, "_FILES", shrunk)
        patcher.start()
        test.addCleanup(patcher.stop)


def fill(module, cache, size_delta=0):
    """モデルのファイルを、一覧の容量どおりに置く（中身は 0 バイトの並び）。"""
    root = module.snapshot_root(cache)
    for artifact in module._FILES:
        path = root.joinpath(*artifact.path.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            handle.truncate(artifact.size + size_delta)


class GuideStatusTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.cache = str(Path(self.dir.name) / "huggingface")
        small_files(self)

    def test_missing_models_are_shown_as_not_downloaded(self):
        view = getting_started.GettingStarted(cache=self.cache)
        self.assertTrue(view.model_status.text().startswith("未取得"))
        self.assertTrue(view.translator_status.text().startswith("未取得"))

    def test_present_models_are_shown_as_downloaded_without_hashing(self):
        fill(wan14, self.cache)
        fill(translator, self.cache)
        with patch.object(store, "_check", side_effect=AssertionError("ハッシュを読まないこと")):
            view = getting_started.GettingStarted(cache=self.cache)
        self.assertTrue(view.model_status.text().startswith("取得済み"))
        self.assertIn("Wan 2.2 T2V A14B", view.model_status.text())
        self.assertTrue(view.translator_status.text().startswith("取得済み"))

    def test_wrong_size_counts_as_not_downloaded(self):
        fill(wan14, self.cache, size_delta=-1)
        self.assertTrue(getting_started.video_model_status(self.cache).startswith("未取得"))

    def test_status_refreshes_after_download_dialog(self):
        view = getting_started.GettingStarted(
            cache=self.cache, open_translator=lambda: fill(translator, self.cache))
        self.assertTrue(view.translator_status.text().startswith("未取得"))
        view.translator_button.click()
        self.assertTrue(view.translator_status.text().startswith("取得済み"))


class DownloadViewStatusTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.cache = str(Path(self.dir.name) / "huggingface")
        small_files(self)

    def test_reopened_completed_model_says_already_downloaded(self):
        fill(translator, self.cache)
        view = ModelDownloadView(cache=self.cache, profile=translator_profile())
        self.assertIn("取得済み", view.message.text())

    def test_missing_model_keeps_the_usual_message(self):
        view = ModelDownloadView(cache=self.cache, profile=translator_profile())
        self.assertEqual(view.message.text(), "取得はボタンを押したときだけ始まります。")


def busy(code=429, retry_after=None):
    headers = Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return HTTPError("https://huggingface.co/x", code, "busy", headers, io.BytesIO(b""))


class BusyRetryTest(unittest.TestCase):
    data = b"weights"
    item = store.ModelFile("split_files/vae/t.safetensors", len(data),
                           __import__("hashlib").sha256(data).hexdigest())

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.cache = Path(self.dir.name) / "hub"
        self.slept = []
        self.addCleanup(patch.stopall)
        patch.object(store, "FILES", (self.item,)).start()
        patch.object(store, "_sleep", side_effect=self.slept.append).start()

    def download(self, **options):
        return store.download_video_files(confirmed_revision=store.REVISION, cache=self.cache, **options)

    def test_retry_after_is_honored_then_succeeds(self):
        answers = [busy(429, "3"), busy(503), io.BytesIO(self.data)]

        def opener(_artifact):
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        with patch.object(store, "_official_stream", side_effect=opener):
            self.assertEqual(self.download()[0].status, "verified")
        # 3 秒（Retry-After）と既定の 10 秒を待った
        self.assertAlmostEqual(sum(self.slept), 3 + store.BUSY_WAIT_DEFAULT)

    def test_wait_is_capped(self):
        self.assertEqual(store._retry_after(busy(429, "3600").headers), store.BUSY_WAIT_MAX)
        self.assertEqual(store._retry_after(busy(429, "あとで").headers), store.BUSY_WAIT_DEFAULT)

    def test_gives_up_after_three_retries_with_japanese_message(self):
        calls = []

        def opener(_artifact):
            calls.append(1)
            raise busy(503, "1")
        with patch.object(store, "_official_stream", side_effect=opener):
            with self.assertRaises(store.ModelStoreError) as caught:
                self.download()
        self.assertEqual(len(calls), 1 + store.MAX_BUSY_RETRIES)
        self.assertIn("配布元が混み合っている", str(caught.exception))
        self.assertIn("HTTP 503", str(caught.exception))

    def test_cancel_during_wait_stops(self):
        def opener(_artifact):
            raise busy(429, "60")

        def cancel():
            return len(self.slept) >= 2
        with patch.object(store, "_official_stream", side_effect=opener):
            with self.assertRaises(store.ModelDownloadCancelled):
                self.download(cancel=cancel)
        # 60 秒を待ち切らずに止まった
        self.assertLess(sum(self.slept), 60)


if __name__ == "__main__":
    unittest.main()
