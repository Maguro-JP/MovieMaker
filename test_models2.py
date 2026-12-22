"""取得の取り直し、モデルフォルダーの登録、取得の画面の文と高さ（1.5.23 の直し）。"""
import hashlib
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import video_model_store as m


class BrokenPartialRefetchTest(unittest.TestCase):
    """壊れた取りかけは、押し直しを求めず、その場で 1 回だけ最初から取り直す。"""
    fixture = b"0123456789abcdefghij"
    item = m.ModelFile("split_files/vae/partial.safetensors", len(fixture),
                       hashlib.sha256(fixture).hexdigest())

    def setUp(self):
        self.dir = self.enterContext(TemporaryDirectory())
        self.cache = Path(self.dir) / "hub"
        self.target = m.snapshot_root(self.cache) / self.item.path
        self.part = self.target.with_name(self.target.name + ".part")
        self.enterContext(patch.object(m, "FILES", (self.item,)))
        self.start = self.enterContext(patch.object(
            m, "_official_stream", side_effect=lambda _: io.BytesIO(self.fixture)))
        self.resume = self.enterContext(patch.object(
            m, "_official_resume", side_effect=lambda _, at: io.BytesIO(self.fixture[at:])))
        self.events = []

    def download(self):
        def progress(item, done, total):
            self.events.append(("progress", done))
        progress.note = lambda item, text: self.events.append(("note", text))
        return m.download_video_files(confirmed_revision=m.REVISION, cache=self.cache,
                                      progress=progress)[0].status

    def leave(self, data):
        self.part.parent.mkdir(parents=True, exist_ok=True)
        self.part.write_bytes(data)

    def assertInstalled(self):
        self.assertEqual(self.target.read_bytes(), self.fixture)
        self.assertFalse(self.part.exists())

    def test_broken_partial_is_refetched_in_the_same_run(self):
        self.leave(b"XXXXXXXX")
        self.assertEqual(self.download(), "verified")
        self.resume.assert_called_once_with(self.item, 8)
        self.start.assert_called_once_with(self.item)
        self.assertInstalled()

    def test_complete_but_wrong_partial_is_refetched_in_the_same_run(self):
        self.leave(b"X" * len(self.fixture))
        self.assertEqual(self.download(), "verified")
        self.resume.assert_not_called()
        self.start.assert_called_once_with(self.item)
        self.assertInstalled()

    def test_refetch_is_announced_before_the_progress_goes_back(self):
        self.leave(b"XXXXXXXX")
        self.download()
        notes = [text for kind, text in self.events if kind == "note"]
        self.assertEqual(notes, [m.REFETCH_NOTE])
        self.assertIn("取りかけ", m.REFETCH_NOTE)
        self.assertIn("最初から取り直しています", m.REFETCH_NOTE)
        # 知らせのすぐあとに 0 バイトの進み具合を送り、画面の文をその場で入れ替えさせる
        at = self.events.index(("note", m.REFETCH_NOTE))
        self.assertEqual(self.events[at + 1], ("progress", 0))
        self.assertEqual(self.events[-1], ("progress", len(self.fixture)))

    def test_refetch_is_tried_only_once(self):
        self.leave(b"XXXXXXXX")
        self.start.side_effect = lambda _: io.BytesIO(b"Y" * len(self.fixture))
        with self.assertRaisesRegex(m.ModelStoreError, "モデルの容量または SHA-256 が一致しません"):
            self.download()
        self.start.assert_called_once_with(self.item)
        self.assertFalse(self.target.exists())
        self.assertFalse(self.part.exists())

    def test_refetch_cut_midway_keeps_only_the_new_bytes(self):
        self.leave(b"XXXXXXXX")
        self.start.side_effect = lambda _: io.BytesIO(self.fixture[:5])
        self.resume.side_effect = [io.BytesIO(self.fixture[8:]), TimeoutError("timed out")]
        with self.assertRaises(m.ModelStoreError):
            self.download()
        self.assertEqual(self.part.read_bytes(), self.fixture[:5])
        self.start.assert_called_once_with(self.item)


if __name__ == "__main__":
    unittest.main()
