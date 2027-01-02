"""モデルの大きいファイルを、遅いときだけ何本かに分けて取得する所の試験。"""
import hashlib
import io
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import random
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

from moviemaker import lanes
from moviemaker import video_model_store as store

KB = 1024
# 作るたびに、Windows では証明書の一覧を読み、0.1 秒ほどほかのスレッドも止まる。試験の 1 回分（0.1 秒）と同じ長さなので、1 つを使い回す
OPENER = build_opener(ProxyHandler({}))
BODY = random.Random(1).randbytes(6 * KB * KB)


class Server:
    """接続 1 本ごとの速さ each と、全部を合わせた速さ line（バイト毎秒）を決められる配布元。"""

    def __init__(self, each, line=None, ranges=True, cut=None):
        self.opened, self.most, self._now = [], 0, 0
        self._lock = threading.Lock()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                asked = self.headers.get("Range") if ranges else None
                start = int(asked.split("=")[1].rstrip("-")) if asked else 0
                with owner._lock:
                    owner.opened.append(start)
                    order = len(owner.opened)
                    owner._now += 1
                    owner.most = max(owner.most, owner._now)
                try:
                    self.send_response(206 if asked else 200)
                    self.send_header("Content-Length", str(len(BODY) - start))
                    if ranges:
                        self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    for at in range(start, len(BODY), 32 * KB):
                        if cut and cut(order, at - start):
                            self.close_connection = True
                            return
                        if line:
                            with owner._lock:
                                time.sleep(32 * KB / line)
                        else:
                            time.sleep(32 * KB / each)
                        self.wfile.write(BODY[at:at + 32 * KB])
                except OSError:
                    pass  # 受け取る側が、要る分だけを取って閉じた
                finally:
                    with owner._lock:
                        owner._now -= 1
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def open(self, _artifact, start=0):
        headers = {"Range": f"bytes={start}-"} if start else {}
        return OPENER.open(Request(f"http://127.0.0.1:{self.http.server_port}/", headers=headers), timeout=10)

    def close(self):
        self.http.shutdown()
        self.http.server_close()


class FetchTest(unittest.TestCase):
    """本物の取得の処理（_install）で、手元の配布元から取得する。"""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "model"
        self.item = store.ModelFile("unet/big.safetensors", len(BODY), hashlib.sha256(BODY).hexdigest())
        for name, value in (("WATCH", .15), ("LEAST", 512 * KB), ("PIECE", (128 * KB, 512 * KB)), ("PIECE_SECONDS", .08)):
            self.enterContext(patch.object(lanes, name, value))
        self.enterContext(patch.object(store, "GATHER_SECONDS", .05))  # 小さい試験のファイルでは、集めて待つ間に終わってしまう

    def server(self, *args, **settings):
        made = Server(*args, **settings)
        self.addCleanup(made.close)
        return made

    def fetch(self, server, **settings):
        began = time.perf_counter()
        store._install(self.root, (self.item,), server.open, resume=server.open, **settings)
        self.assertEqual((self.root / "unet/big.safetensors").read_bytes(), BODY)
        return time.perf_counter() - began

    def test_slow_connections_are_used_side_by_side(self):
        """1 本ごとの速さが抑えられている配布元では、何本かに分けた分だけ速く終わる。"""
        with patch.object(lanes, "ENOUGH", 0):  # 1 本のままの時間。待つ時間の刻みは PC ごとに違うので、計算で決めずに測る
            alone = self.fetch(self.server(2_000_000))
        (self.root / "unet/big.safetensors").unlink()
        server = self.server(2_000_000)
        seconds = self.fetch(server)
        self.assertGreater(server.most, 3)
        self.assertLess(seconds, alone * .7)

    def test_a_fast_connection_is_left_alone(self):
        server = self.server(20_000_000)
        with patch.object(lanes, "ENOUGH", 5_000_000):
            self.fetch(server)
        self.assertEqual(server.opened, [0])

    def test_a_narrow_line_goes_back_to_one(self):
        """回線そのものが遅いときは、分けても速くならない。1 本に戻して、ほかの通信の邪魔をしない。"""
        server = self.server(0, line=4_000_000)
        with patch.object(lanes, "LEAST", 64 * KB):
            self.fetch(server)
        self.assertGreater(server.most, 1)
        self.assertLess(len(server.opened), len(BODY) // (512 * KB))  # 分けたままなら、残りの全部を、小分けに頼み続ける

    def test_a_cut_lane_loses_nothing(self):
        server = self.server(2_000_000, cut=lambda order, sent: order in (4, 9) and sent >= 64 * KB)
        self.fetch(server)

    def test_a_busy_server_is_asked_by_one_again(self):
        """同時に頼んで断られたら（HTTP 429）、1 本に戻して最後まで取る。続けて頼むと、断られる時間が延びる。"""
        server = self.server(2_000_000)
        refused = []

        def opened(artifact, start=0):
            if threading.current_thread().name == "model-lane":
                refused.append(start)
                raise HTTPError("https://huggingface.co/", 429, "Too Many Requests", {}, None)
            return server.open(artifact, start)
        store._install(self.root, (self.item,), opened, resume=opened)
        self.assertEqual((self.root / "unet/big.safetensors").read_bytes(), BODY)
        self.assertTrue(refused)
        self.assertLessEqual(len(refused), lanes.LANES * lanes.FAILURES)

    def test_a_server_that_cannot_resume_is_never_split(self):
        """途中からの取得に応じない配布元で、つなぎ直すと、そこまで取った分を捨てて、最初からになる。"""
        server = self.server(8_000_000, ranges=False)
        self.fetch(server)
        self.assertEqual(server.opened, [0])

    def test_a_stop_keeps_what_came_and_the_next_time_goes_on(self):
        server = self.server(2_000_000)
        stop = lambda: server.most > 3 and len(server.opened) > 9
        with self.assertRaises(store.ModelDownloadCancelled):
            store._install(self.root, (self.item,), server.open, cancel=stop, resume=server.open)
        part = (self.root / "unet/big.safetensors.part").read_bytes()
        self.assertGreater(len(part), 0)
        self.assertEqual(part, BODY[:len(part)])
        before = len(server.opened)
        self.fetch(server)
        self.assertIn(len(part), server.opened[before:])  # 止めたときに開きかけていた接続が、先に届くことがある


class PlaceTest(unittest.TestCase):
    """案内の窓口（huggingface.co）は、頼める回数が決まっている。分けた取得では、初めに案内された場所から続けて取る。"""

    HUB, PLACE = "https://huggingface.co/", "https://us.aws.cdn.hf.co/file?signed=1"

    def setUp(self):
        self.item = store.ModelFile("unet/big.safetensors", len(BODY), hashlib.sha256(BODY).hexdigest())
        self.asked, self.refusal = [], None
        self.enterContext(patch.object(store, "_open_url", self.open_url))
        mark = store._places.set({})
        self.addCleanup(store._places.reset, mark)

    def open_url(self, url, headers, refuse=None):
        self.asked.append(url)
        if self.refusal and url == self.PLACE:
            raise self.refusal
        start = int(headers.get("Range", "bytes=0-").split("=")[1].rstrip("-"))
        stream = io.BytesIO(BODY[start:])
        stream.status = 206 if start else 200
        stream.headers = {"Content-Length": str(len(BODY) - start)}
        if start:
            stream.headers["Content-Range"] = f"bytes {start}-{len(BODY) - 1}/{len(BODY)}"
        stream.geturl = lambda: self.PLACE
        return stream

    def straight(self, start):
        return store._straight(lambda _item, at: store._request_stream(self.item, start=at), self.item, start)

    def test_the_hub_is_asked_once(self):
        store._request_stream(self.item).close()
        for start in (100, 200, 300):
            with self.straight(start) as src:
                self.assertEqual(src.read(8), BODY[start:start + 8])
        self.assertEqual([url.startswith(self.HUB) for url in self.asked], [True, False, False, False])

    def test_an_expired_place_is_asked_again(self):
        """案内された場所には期限がある。切れていたら、窓口に聞き直す。"""
        store._request_stream(self.item).close()
        self.refusal = HTTPError(self.PLACE, 403, "expired", {}, None)
        with self.straight(100) as src:
            self.assertEqual(src.read(8), BODY[100:108])
        self.assertEqual([url.startswith(self.HUB) for url in self.asked], [True, False, True])

    def test_a_busy_place_is_not_passed_by(self):
        """混雑の返事は、別の口から頼み直さずに、待つ所へ伝える。"""
        store._request_stream(self.item).close()
        self.refusal = HTTPError(self.PLACE, 429, "busy", {}, None)
        with self.assertRaises(HTTPError):
            self.straight(100)
        self.assertEqual(len(self.asked), 2)

    def test_one_connection_always_asks_the_hub(self):
        """1 本の取得がつなぎ直すのは、切れたあと。同じ場所の具合が悪いことがあるので、案内から受け直す。"""
        store._request_stream(self.item).close()
        store._request_stream(self.item, start=100).close()
        self.assertTrue(all(url.startswith(self.HUB) for url in self.asked))


class LanesTest(unittest.TestCase):
    def test_what_waits_for_its_turn_is_bounded(self):
        """始めの 1 本だけが遅いと、ほかの分がメモリーに溜まる。本数の分より先へは進まない。"""
        asked, gate = [], threading.Event()

        class Source:
            def __init__(self, at):
                self.at = at
                asked.append(at)

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

        def take(src, _left):
            if src.at == 0:
                gate.wait(5)
            part, src.at = b"x" * 10, src.at + 10
            return part, False
        with lanes.Lanes(Source, take, 0, 1000, 10, count=3) as got:
            time.sleep(.2)
            self.assertEqual(sorted(asked), [0, 10, 20])
            gate.set()
            total = 0
            while chunk := got.read():
                total += len(chunk)
        self.assertEqual(total, 1000)

    def test_repeated_failures_end_the_splitting(self):
        pace = lanes.Pace()
        for _ in range(lanes.FAILURES):
            pace.wide = True
            pace.failed()
        with patch.object(lanes.time, "monotonic", side_effect=[0, 100]):
            self.assertFalse(pace.change(1, lanes.LEAST * 2, False))
            self.assertFalse(pace.change(1, lanes.LEAST * 2, False))

    def test_four_lanes_are_judged_after_their_pieces_arrive(self):
        """順番を待つ分は、始めの分が届き終わるまで渡せない。その前に測ると、4 倍届いていても、1 本と同じ速さに見えて、やめてしまう。"""
        for speed in (150_000, 1_000_000, 3_000_000, 10_000_000, 40_000_000):
            with self.subTest(speed=speed):
                pace, now = lanes.Pace(), [0.]
                with patch.object(lanes.time, "monotonic", lambda: now[0]):
                    pace.change(1, 8 * 10 ** 9, False)
                    now[0] = lanes.WATCH
                    self.assertTrue(pace.change(speed * lanes.WATCH, 8 * 10 ** 9, False))
                    each, late = pace.piece() / speed, .5  # つなぐまでの時間
                    steps, given = 400, 0
                    for step in range(steps):
                        now[0] += each / 20
                        spent = (step + 1) * each / 20
                        rounds = int(spent / (each + late))
                        ready = int(speed * (rounds * each * lanes.LANES + max(0, spent - rounds * (each + late) - late)))
                        self.assertFalse(pace.change(ready - given, 8 * 10 ** 9, True), f"{spent:.0f} 秒でやめた")
                        given = ready
                self.assertTrue(pace.wide)


if __name__ == "__main__":
    unittest.main()
