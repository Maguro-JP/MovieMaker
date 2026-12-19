"""既存の MP4 へ書き出し直して失敗したとき、以前の動画を残す試験（B-001 / Issue #5）。

偽の ffmpeg は、渡された出力先へ途中までのバイト列を書いてから失敗する。
書き出しが出力先へ直接書いていれば以前の動画が壊れる。
"""
import os
import stat
import tempfile
import unittest
from unittest import mock

from moviemaker import pipeline
from moviemaker.frames import Frame

_FAKE_FFMPEG = """#!/bin/sh
for last; do :; done
cat > /dev/null
printf 'broken' > "$last"
exit 1
"""


def _frames(n=3, w=16, h=16):
    return [Frame(w, h, bytearray([i * 40 % 256]) * (w * h * 3)) for i in range(n)]


@unittest.skipIf(os.name == "nt", "偽の ffmpeg は sh で書いている")
class KeepPreviousVideoOnFailure(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fake = os.path.join(self.tmp.name, "ffmpeg")
        with open(self.fake, "w") as f:
            f.write(_FAKE_FFMPEG)
        os.chmod(self.fake, os.stat(self.fake).st_mode | stat.S_IXUSR)
        self.out = os.path.join(self.tmp.name, "movie.mp4")
        self.previous = b"previous complete video"
        with open(self.out, "wb") as f:
            f.write(self.previous)

    def _assert_previous_kept(self):
        with open(self.out, "rb") as f:
            self.assertEqual(f.read(), self.previous)
        leftovers = [n for n in os.listdir(self.tmp.name)
                     if n not in ("ffmpeg", "movie.mp4")]
        self.assertEqual(leftovers, [])

    def test_encode_failure_keeps_previous(self):
        with mock.patch.object(pipeline, "find_ffmpeg", return_value=self.fake), \
                self.assertRaises(RuntimeError):
            pipeline._encode(_frames(), 8, self.out, self.tmp.name)
        self._assert_previous_kept()

    def test_sink_failure_keeps_previous(self):
        with mock.patch.object(pipeline, "find_ffmpeg", return_value=self.fake):
            sink = pipeline._open_sink(self.out, 16, 16, 8)
            with self.assertRaises(RuntimeError):
                try:
                    sink.write(_frames())
                finally:
                    sink.close()
        self._assert_previous_kept()

    def test_sink_abort_keeps_previous(self):
        # 実際の ffmpeg で途中まで流してから、生成側の失敗で中断する。
        sink = pipeline._open_sink(self.out, 16, 16, 8)
        sink.write(_frames())
        sink.abort()
        self._assert_previous_kept()

    def test_success_replaces_previous(self):
        pipeline._encode(_frames(), 8, self.out, self.tmp.name)
        with open(self.out, "rb") as f:
            self.assertNotEqual(f.read(), self.previous)
        self.assertGreater(os.path.getsize(self.out), 0)
        self.assertEqual(sorted(os.listdir(self.tmp.name)), ["ffmpeg", "movie.mp4"])


if __name__ == "__main__":
    unittest.main()
