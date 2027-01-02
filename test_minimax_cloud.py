"""MiniMax のオンライン版: 鍵の行き先、頼み直さないこと、断られたときの文。本物の MiniMax には送らない。"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from moviemaker import kept_key, minimax_cloud as cloud, pc_memory

SECRET = "dummy-key-for-test"
SIZE = (864, 480)


class Server:
    def __init__(self, answer):
        self.seen = seen = []

        class Handler(BaseHTTPRequestHandler):
            def reply(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.command, self.path, self.headers.get("Authorization"), body))
                code, headers, data = answer(self.command, self.path, len(seen))
                if code is None:  # 返事をせずに切る
                    self.connection.close()
                    return
                self.send_response(code)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            do_GET = do_POST = reply

            def log_message(self, *args):
                pass
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, args=(.02,), daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def sent(self, command):
        return [row for row in self.seen if row[0] == command]


def said(code, **data):
    return code, {"Content-Type": "application/json"}, json.dumps(data).encode()


class MakeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.files = self.serve(lambda *_: (200, {"Content-Type": "video/mp4"}, b"movie"))
        for held in (patch.dict(os.environ, LOCALAPPDATA=str(self.folder), no_proxy="127.0.0.1", NO_PROXY="127.0.0.1"),
                     patch.dict(pc_memory._kept, clear=True), patch.object(cloud, "ASK_EVERY", .05),
                     patch.object(cloud, "_is_https", lambda url: True)):
            held.start()
            self.addCleanup(held.stop)
        self.states = ["queued", "running", "succeeded"]
        self.api = self.serve(self.answer)
        held = patch.object(cloud, "ROOT", self.api.url)
        held.start()
        self.addCleanup(held.stop)
        self.stages = []

    def serve(self, answer):
        server = Server(answer)
        self.addCleanup(server.close)
        return server

    def answer(self, command, path, _):
        if command == "POST":
            return said(200, task_id="42")
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        if isinstance(state, int):
            return said(state)
        return said(200, task=dict(id="42", status=state, content={"url": self.files.url + "/out.mp4"}))

    def make(self, body=None, check=lambda: None, key=SECRET):
        target = self.folder / "out.mp4"
        with cloud.paying(cloud.Budget("きれい", [5])):
            cloud.make(key, body or cloud.order("海", 5, SIZE, "きれい"), target, check, lambda *said: self.stages.append(said))
        return target.read_bytes()

    def test_the_key_goes_only_to_minimax(self):
        self.assertEqual(self.make(), b"movie")
        self.assertTrue(self.api.seen)
        self.assertEqual({row[2] for row in self.api.seen}, {f"Bearer {SECRET}"})
        self.assertEqual([row[2] for row in self.files.seen], [None])

    def test_the_key_does_not_follow_a_redirect(self):
        api = self.serve(lambda *_: (302, {"Location": self.files.url + "/stolen"}, b""))
        with patch.object(cloud, "ROOT", api.url), self.assertRaises(ValueError):
            self.make()
        self.assertEqual(self.files.seen, [])

    def test_the_key_is_written_nowhere(self):
        self.states = ["failed"]
        with patch.object(cloud.debuglog, "write") as log, self.assertRaises(RuntimeError) as raised:
            self.make()
        kept = b"".join(path.read_bytes() for path in self.folder.rglob("*") if path.is_file())
        self.assertNotIn(SECRET, kept.decode() + str(log.call_args_list) + str(raised.exception) + str(self.stages))

    def test_what_is_ordered(self):
        self.make()
        (_, path, _, body), = self.api.sent("POST")
        self.assertEqual(path, "/v2/video_generation")
        self.assertEqual(json.loads(body), dict(model="MiniMax-H3", content=[dict(type="text", text="海")], resolution="768P",
                                                duration=5, ratio="16:9", generate_audio=False))
        self.assertEqual({row[1] for row in self.api.sent("GET")}, {"/v2/query/video_generation/42"})

    def test_an_accepted_order_is_taken_up_again_without_paying_twice(self):
        self.states = ["running"]
        def stop():
            if len(self.api.sent("GET")) > 1:
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.make(check=stop)
        pc_memory._kept.clear()  # アプリを開き直した
        self.states = ["succeeded"]
        self.assertEqual(self.make(), b"movie")
        self.assertEqual(len(self.api.sent("POST")), 1)

    def test_a_remake_is_a_new_order(self):
        """受け取り終えた物は、同じ内容でも、もう一度頼める。"""
        self.make()
        self.make()
        self.assertEqual(len(self.api.sent("POST")), 2)

    def test_an_order_is_never_sent_twice_when_the_answer_is_lost(self):
        api = self.serve(lambda *_: (None, {}, b""))
        with patch.object(cloud, "ROOT", api.url), self.assertRaisesRegex(ValueError, "料金がかかっている場合があります"):
            self.make()
        self.assertEqual(len(api.seen), 1)

    def test_no_connection_says_nothing_was_charged(self):
        with patch.object(cloud, "ROOT", "http://127.0.0.1:1"), self.assertRaisesRegex(ValueError, "料金はかかっていません"):
            self.make()

    def test_a_short_trouble_while_waiting_does_not_lose_the_movie(self):
        self.states = [500, 429, "running", 502, "succeeded"]
        self.assertEqual(self.make(), b"movie")
        self.assertEqual(len(self.api.sent("POST")), 1)

    def test_each_refusal_says_what_to_do(self):
        for code, words in ((401, "API キーが違います"), (402, "残高が足りません"), (422, "言い方か絵"), (429, "数分待って"), (500, "時間をおいて")):
            with self.subTest(code):
                api = self.serve(lambda *_, code=code: said(code, type="error", error=dict(message="no")))
                with patch.object(cloud, "ROOT", api.url), self.assertRaisesRegex(ValueError, words):
                    self.make()
                self.assertEqual(len(api.seen), 1)

    def test_an_answer_of_another_shape_is_refused(self):
        for data in (b"[]", b"<html>", b"{}", b'{"task_id": 5}', b'{"task_id": "../x"}', b"null"):
            with self.subTest(data):
                api = self.serve(lambda *_, data=data: (200, {}, data))
                with patch.object(cloud, "ROOT", api.url), self.assertRaises(ValueError):
                    self.make()

    def test_nothing_is_sent_without_a_key(self):
        with self.assertRaisesRegex(ValueError, "API キーが入っていません"):
            self.make(key="")
        self.assertEqual(self.api.seen, [])

    def test_a_stop_before_the_order_sends_nothing(self):
        def stop():
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            self.make(check=stop)
        self.assertEqual(self.api.seen, [])

    def test_a_movie_that_did_not_arrive_is_fetched_again_without_a_new_order(self):
        files, self.files = self.files, self.serve(lambda _c, _p, count: (500, {}, b"") if count < 4 else (200, {}, b"movie"))
        self.states = ["succeeded"]
        with self.assertRaisesRegex(RuntimeError, "頼み直さずに"):
            self.make()
        self.assertEqual(self.make(), b"movie")
        self.assertEqual(len(self.api.sent("POST")), 1)


    def request(self, **changed):
        from moviemaker.instruction import Request
        return Request(**{**dict(prompt="歩く", source=None, seconds=3, fps=24, destination="out.mp4", size=SIZE, engine="h3", seed=3), **changed})

    def real_movie(self, seconds):
        from moviemaker.pipeline import ffmpeg_run
        path = self.folder / "given.mp4"
        done = ffmpeg_run(["-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=1364x768:rate=24:duration={seconds}", "-pix_fmt", "yuv420p", str(path)],
                          capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        movie = path.read_bytes()
        self.files = self.serve(lambda *_: (200, {"Content-Type": "video/mp4"}, movie))

    def chosen(self, name="きれい"):
        for held in (patch.dict(kept_key._open, {cloud.KEY: SECRET}), patch.object(pc_memory, "_kept", {cloud.CHOICE: {"quality": name}})):
            held.start()
            self.addCleanup(held.stop)

    def test_a_request_becomes_a_movie_of_the_asked_length(self):
        """この PC に GPU もモデルも無くても、文章、絵から、次との間、のどれも、頼まれた長さの動画になる。"""
        from moviemaker import minimax_h3
        from moviemaker.cutting import probe
        from PySide6.QtGui import QImage
        picture = str(self.folder / "絵.png")
        image = QImage(400, 300, QImage.Format.Format_RGB888)
        image.fill(0xff8800)
        self.assertTrue(image.save(picture))
        self.chosen()
        for at, (seconds, reference, ending, roles) in enumerate(((3, None, "", []), (5, picture, "", ["first_frame"]),
                                                                 (2, picture, picture, ["first_frame", "last_frame"]))):
            with self.subTest(at):
                self.real_movie(max(4, seconds))
                self.states = ["succeeded"]
                out = self.folder / f"{at}.mp4"
                self.assertEqual(minimax_h3.blocked() + minimax_h3.refusal(), "")
                with cloud.paying(cloud.Budget("きれい", [seconds])):
                    frame = minimax_h3.make(self.request(seconds=seconds, reference=reference, seed=at), str(out), lambda: None, lambda *_: None, ending=ending)
                self.assertEqual((frame.width, frame.height), SIZE)
                self.assertAlmostEqual(probe(str(out)).duration, seconds, delta=.05)
                body = json.loads(self.api.sent("POST")[-1][3])
                self.assertEqual([item["role"] for item in body["content"][1:]], roles)

    def test_the_same_words_sent_after_a_restart_are_not_charged_again(self):
        """アプリを開き直して同じ文を送ると、シードが替わる。受け取っていない動画があれば、それを受け取る。"""
        from moviemaker import minimax_h3
        self.chosen()
        self.real_movie(4)
        self.states = ["running"]
        def stop():
            if len(self.api.sent("GET")) > 1:
                raise InterruptedError
        with cloud.paying(cloud.Budget("きれい", [3])), self.assertRaises(InterruptedError):
            minimax_h3.make(self.request(seed=1), str(self.folder / "1.mp4"), stop, lambda *_: None)
        self.states = ["succeeded"]
        with cloud.paying(cloud.Budget("きれい", [3])):
            minimax_h3.make(self.request(seed=99), str(self.folder / "2.mp4"), lambda: None, lambda *_: None)
        self.assertTrue((self.folder / "2.mp4").is_file())
        self.assertEqual(len(self.api.sent("POST")), 1)

    def test_nothing_is_ordered_beyond_what_was_agreed(self):
        from moviemaker import minimax_h3
        self.chosen()
        self.real_movie(4)
        self.states = ["succeeded"]
        def make(seed):
            minimax_h3.make(self.request(seed=seed), str(self.folder / f"{seed}.mp4"), lambda: None, lambda *_: None)
        with cloud.paying(cloud.Budget("きれい", [3, 3])):
            make(1)
            make(2)
            with self.assertRaisesRegex(ValueError, "料金の確認が済んでいない"):
                make(3)
            refused = []
            def other():
                try:
                    make(4)
                except ValueError as exc:
                    refused.append(str(exc))
            thread = threading.Thread(target=other)  # 同時に動く、ほかの作成
            thread.start()
            thread.join()
        with self.assertRaisesRegex(ValueError, "料金の確認が済んでいない"):
            make(5)
        self.assertEqual(len(refused), 1)
        self.assertEqual(len(self.api.sent("POST")), 2)


class ChoiceTest(unittest.TestCase):
    def test_it_is_off_until_a_key_and_a_quality_are_given(self):
        with patch.dict(pc_memory._kept, clear=True), patch.dict(kept_key._open, {cloud.KEY: ""}), patch.object(pc_memory, "_file", return_value=None):
            self.assertEqual(cloud.quality(), "")
            cloud.choose("きれい")
            self.assertEqual(cloud.quality(), "")
            kept_key._open[cloud.KEY] = SECRET
            self.assertEqual(cloud.quality(), "きれい")
            cloud.choose("")
            self.assertEqual(cloud.quality(), "")


class OrderTest(unittest.TestCase):
    def test_pictures_are_first_and_last_frames(self):
        order = cloud.order("歩く", 3, SIZE, "ふつう", b"a", b"b")
        self.assertEqual([item.get("role") for item in order["content"]], [None, "first_frame", "last_frame"])
        self.assertEqual((order["model"], order["resolution"], order["duration"], order["ratio"]), ("MiniMax-H3-Lite", "768P", 4, "adaptive"))

    def test_the_shape_is_the_nearest_one(self):
        for size, ratio in (((864, 480), "16:9"), ((480, 864), "9:16"), ((640, 640), "1:1"), ((640, 480), "4:3")):
            self.assertEqual(cloud.order("海", 5, size, "きれい")["ratio"], ratio)

    def test_an_empty_or_too_long_request_is_not_ordered(self):
        for prompt, seconds in ((" ", 5), ("海", 16)):
            with self.assertRaises(ValueError):
                cloud.order(prompt, seconds, SIZE, "きれい")

    def test_the_price_counts_the_seconds_that_are_charged(self):
        self.assertAlmostEqual(cloud.price("きれい", [5]), .40)
        self.assertAlmostEqual(cloud.price("ふつう", [5]), .2)
        self.assertAlmostEqual(cloud.price("ふつう", [5, 5, 2]), .56)

    def test_only_https_movies_are_fetched(self):
        self.assertFalse(cloud._is_https("http://example.com/a.mp4"))
        self.assertFalse(cloud._is_https("file:///etc/hosts"))
        self.assertTrue(cloud._is_https("https://example.com/a.mp4"))


if __name__ == "__main__":
    unittest.main()
