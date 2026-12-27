"""超解像モデルの取得が、遅い回線や途切れる回線で作成を止めないことを、手元のサーバーで確かめる試験。"""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from moviemaker import portrait

BODY = bytes(range(256)) * 1200
DIGEST = hashlib.sha256(BODY).hexdigest()


class FetchTests(unittest.TestCase):
    def setUp(self):
        test = self
        self.mode, self.ranges = "whole", []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                wanted = self.headers.get("Range")
                test.ranges.append(wanted)
                start = int(wanted[6:-1]) if wanted and test.mode != "no_range" else 0
                if start >= len(BODY):
                    self.send_response(416)
                    self.end_headers()
                    return
                body = BODY[start:]
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    if test.mode == "cut":
                        self.wfile.write(body[:100000])
                    elif test.mode == "drip":
                        for i in range(0, len(body), 1000):
                            self.wfile.write(body[i:i + 1000])
                            self.wfile.flush()
                            time.sleep(.05)
                    else:
                        self.wfile.write(body)
                except OSError:
                    pass  # 受け取る側が打ち切った

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.block_on_close = False
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model.pth"
        self.part = Path(folder.name) / "model.pth.part"
        proxies = patch.dict("os.environ", {"no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"})
        proxies.start()
        self.addCleanup(proxies.stop)

    def fetch(self, seconds=None):
        portrait._fetch(f"http://127.0.0.1:{self.server.server_port}/model.pth", self.path, DIGEST, seconds)

    def test_the_whole_file_arrives(self):
        self.fetch()
        self.assertEqual(self.path.read_bytes(), BODY)
        self.assertFalse(self.part.exists())

    def test_a_dripping_line_is_given_up_and_continued_next_time(self):
        self.mode = "drip"
        start = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.fetch(.5)
        self.assertLess(time.monotonic() - start, 5)
        self.assertFalse(self.path.exists())
        have = self.part.stat().st_size
        self.assertGreater(have, 0)
        self.mode = "whole"
        self.fetch()
        self.assertEqual(self.ranges[-1], f"bytes={have}-")
        self.assertEqual(self.path.read_bytes(), BODY)

    def test_a_cut_line_is_continued(self):
        self.mode = "cut"
        with self.assertRaises(ConnectionError):
            self.fetch()
        self.assertEqual(self.part.stat().st_size, 100000)
        self.mode = "whole"
        self.fetch()
        self.assertEqual(self.path.read_bytes(), BODY)

    def test_a_server_without_ranges_starts_over(self):
        self.part.write_bytes(BODY[:5000])
        self.mode = "no_range"
        self.fetch()
        self.assertEqual(self.path.read_bytes(), BODY)

    def test_a_complete_part_is_used_without_a_download(self):
        self.part.write_bytes(BODY)
        self.fetch()
        self.assertEqual(self.path.read_bytes(), BODY)

    def test_two_downloads_at_once_do_not_mix(self):
        self.mode = "drip"
        self.part.write_bytes(BODY[:200000])
        errors = []

        def run(pid):
            pids.set(pid)
            try:
                self.fetch()
            except Exception as exc:
                errors.append(exc)

        class Pids(threading.local):
            def set(self, value):
                self.value = value
        pids = Pids()
        with patch.object(portrait.os, "getpid", side_effect=lambda: pids.value):
            threads = [threading.Thread(target=run, args=(pid,)) for pid in (1, 2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(60)
        self.assertEqual(errors, [])
        self.assertEqual(self.path.read_bytes(), BODY)
        self.assertEqual([file.name for file in self.path.parent.iterdir()], ["model.pth"])

    @unittest.skipUnless(os.name == "nt", "名前の変更が、開いたファイルに効くのは Windows だけ")
    def test_the_rest_cannot_be_moved_away_while_it_is_being_continued(self):
        """もう片方の作成の名前の変更が遅れて届いても、続きを書くファイルを持っていかれない。"""
        self.part.write_bytes(BODY[:200000])
        mine = self.path.with_name(f"{self.path.name}.{os.getpid()}.part")
        from urllib.request import urlopen
        refused = []

        def late(*args, **kwargs):
            try:
                os.replace(mine, self.path.with_name("model.pth.2.part"))
            except PermissionError as exc:
                refused.append(exc)
            return urlopen(*args, **kwargs)
        with patch("urllib.request.urlopen", late):
            self.fetch()
        self.assertEqual(len(refused), 1)
        self.assertEqual(self.path.read_bytes(), BODY)

    def test_the_rest_that_another_one_is_moving_is_left_to_it(self):
        """もう片方が引き取っている途中は開けない。移り終わったら、始めから取る。"""
        self.part.write_bytes(BODY[:200000])
        mine, theirs = (self.path.with_name(f"{self.path.name}.{name}.part") for name in (os.getpid(), 2))
        opened, tries = Path.open, []

        def busy(path, *args, **kwargs):
            if path == mine and not tries:
                tries.append(path)
                os.replace(mine, theirs)
                raise PermissionError(13, "使用中")
            return opened(path, *args, **kwargs)
        with patch.object(Path, "open", busy):
            self.fetch()
        self.assertEqual(self.ranges, [None])
        self.assertEqual(self.path.read_bytes(), BODY)
        self.assertEqual(theirs.read_bytes(), BODY[:200000])

    def test_nothing_is_left_when_nothing_arrives(self):
        with patch("urllib.request.urlopen", side_effect=OSError("つながらない")), self.assertRaises(OSError):
            self.fetch()
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_a_wrong_file_is_thrown_away_and_taken_again(self):
        self.part.write_bytes(b"x" * len(BODY))
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertFalse(self.path.exists())
        self.fetch()
        self.assertEqual(self.path.read_bytes(), BODY)


if __name__ == "__main__":
    unittest.main()
