"""最初の動画に要るモデルの取得が、会社や学校の回線、壊れた IPv6、遅い回線でも進み、止まったら道を示すかの試験。"""
import dataclasses
import hashlib
from http.client import HTTPResponse, IncompleteRead
import io
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import generate_ai, net_route, translator_model_store as translator, video_model_store as store  # noqa: E402

LOGIN = URLError(OSError("Tunnel connection failed: 407 Proxy Authentication Required"))
CERTIFICATE = URLError(OSError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate"))
# curl の代わり。中継サーバーに名前で通り、転送先を 1 つはさんで、中身を返す
CURL = """
import json, os, sys
url, log, body = sys.argv[-1], os.environ["FAKE_CURL_LOG"], os.environ["FAKE_CURL_BODY"].encode()
with open(log, "a", encoding="utf-8") as out:
    out.write(json.dumps({"args": sys.argv[1:], "proxy": os.environ.get("HTTPS_PROXY"), "cert": os.environ.get("SSL_CERT_FILE")}) + "\\n")
fail = os.environ.get("FAKE_CURL_FAIL")
if fail and "--ssl-revoke-best-effort" not in sys.argv:
    sys.stderr.write(fail)
    sys.exit(35)
out = sys.stdout.buffer
if "huggingface.co" in url:
    out.write(b"HTTP/1.1 302 Found\\r\\nLocation: " + os.environ["FAKE_CURL_TO"].encode() + b"\\r\\n\\r\\n")
    sys.exit(0)
start = next((int(arg[len("Range: bytes="):-1]) for arg in sys.argv if arg.startswith("Range: bytes=")), 0)
if os.environ.get("FAKE_CURL_CUT"):  # 長さを落とす中継サーバー。3 回目までは途中で切れる。続きを頼んでも、始めから返す
    with open(log, encoding="utf-8") as calls:
        cut = sum("huggingface.co" not in line for line in calls) <= 3
    out.write(b"HTTP/1.1 200 OK\\r\\nTransfer-Encoding: chunked\\r\\n\\r\\n" + body[:7 if cut else None])
    out.flush()
    if cut:
        sys.stderr.write("curl: (18) transfer closed with outstanding read data remaining")
    sys.exit(18 if cut else 0)
head = f"HTTP/1.1 {206 if start else 200} OK\\r\\nContent-Length: {len(body) - start}\\r\\n"
if start:
    head += f"Content-Range: bytes {start}-{len(body) - 1}/{len(body)}\\r\\n"
out.write(b"HTTP/1.1 100 Continue\\r\\n\\r\\n" + head.encode() + b"\\r\\n" + body[start:])
"""


class Case(unittest.TestCase):
    fixture = b"0123456789abcdefghij"

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.cache = self.root / "hub"
        self.set_fixture(self.fixture)
        self.pin(patch.object(store, "_sleep"))
        self.pin(patch.object(net_route, "_kept", {}))
        self.pin(patch.object(net_route, "_curl", None, create=True))
        self.pin(patch.object(net_route, "WINDOWS", False))
        self.pin(patch.object(net_route.urllib.request, "getproxies", return_value={"https": "http://proxy.corp.example:8080"}))
        self.pin(patch.object(net_route.urllib.request, "proxy_bypass", return_value=False))

    def pin(self, fixed):
        value = fixed.start()
        self.addCleanup(fixed.stop)
        return value

    def set_fixture(self, data):
        self.fixture = data
        self.item = store.ModelFile("split_files/vae/lines.safetensors", len(data), hashlib.sha256(data).hexdigest())
        self.pin(patch.object(store, "FILES", (self.item,)))

    def download(self, **options):
        return store.download_video_files(confirmed_revision=store.REVISION, cache=self.cache, **options)[0]

    def opener(self, **how):
        return self.pin(patch.object(store, "build_opener")).return_value.open.configure_mock(**how)

    def refused(self, error):
        self.opener(side_effect=error)
        with self.assertRaises(store.ModelStoreError) as failed:
            self.download()
        text = str(failed.exception)
        self.assertNotIn("corp", text)  # 会社の中の名前を出さない
        return text


class ReasonTest(Case):
    """待っても押し直しても変わらない失敗では、何が止めているかと、要る宛先と、別の道を伝える。"""

    def assertOtherWay(self, text):
        for word in ("huggingface.co", "hf.co", "別の回線", f"「{store.LOCAL}」"):
            self.assertIn(word, text)

    def test_a_proxy_that_wants_a_login_is_named(self):
        text = self.refused(LOGIN)
        self.assertIn("ユーザー名とパスワード", text)
        self.assertNotIn("インターネットへの接続を確かめて", text)
        self.assertOtherWay(text)

    def test_a_certificate_that_is_not_trusted_is_named(self):
        text = self.refused(CERTIFICATE)
        self.assertIn("証明書", text)
        self.assertIn("日付と時刻", text)
        self.assertOtherWay(text)

    def test_a_line_that_refuses_the_hub_is_named(self):
        for code in (403, 451):
            with self.subTest(code=code):
                text = self.refused(HTTPError("https://huggingface.co/x", code, "Forbidden", {}, io.BytesIO()))
                self.assertIn(f"HTTP {code}", text)
                self.assertNotIn("時間をおいて", text)
                self.assertOtherWay(text)

    def test_a_block_page_in_place_of_the_model_is_named(self):
        def page(request, timeout):
            stream = io.BytesIO(b"<html>blocked</html>....")
            stream.status, stream.headers = 200, {"Content-Length": "24"}
            stream.geturl = lambda: request.full_url
            return stream
        self.assertOtherWay(self.refused(page))
        redirect = store._HubRedirect()
        with self.assertRaises(store.ModelStoreError) as failed:
            redirect.redirect_request(None, None, 302, "", {}, "https://filter.example/blocked")
        self.assertOtherWay(self.refused(failed.exception))

    def page(self, body, kind="text/html; charset=utf-8", chunked=True, pieces=1):
        """長さを伝えない応答を返す回線。続きを頼んでも、始めからの 200 を返す。pieces は、分けて届く数。"""
        def answer(request, timeout):
            lines = ["HTTP/1.1 200 OK", *([f"Content-Type: {kind}"] if kind else []),
                     "Transfer-Encoding: chunked" if chunked else "Connection: close"]
            size = -(-len(body) // pieces) or 1
            parts = [body[at:at + size] for at in range(0, len(body), size)]
            data = b"".join(f"{len(part):x}\r\n".encode() + part + b"\r\n" for part in parts) + b"0\r\n\r\n" if chunked else body

            class Link:
                def makefile(self, _mode):
                    return io.BufferedReader(io.BytesIO("\r\n".join([*lines, "", ""]).encode() + data))
            stream = HTTPResponse(Link())
            stream.begin()
            stream.url = request.full_url
            return stream
        return answer

    def half(self, size):
        """途中まで取った取りかけを置き、その場所を返す。"""
        part = store._partial_path(store.snapshot_root(self.cache) / self.item.path)
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(self.fixture[:size])
        return part

    def test_a_block_page_without_a_length_is_named_and_the_part_is_kept(self):
        """制限の画面は、長さを伝えずに返ることがある。取りかけを、その画面の中身で上書きしない。"""
        self.set_fixture(bytes(range(256)) * 12_000)
        html = b"<!DOCTYPE html>\n<html>" + b"blocked " * 80 + b"</html>"
        for name, how in {"HTML": {}, "種類の無い HTML": {"kind": ""}, "長さも区切りも無い HTML": {"kind": "", "chunked": False},
                          "文だけ": {"body": b"Access denied by policy", "kind": "text/plain"}}.items():
            for size in (0, 2_000_000):
                with self.subTest(name, size=size):
                    part = self.half(size)
                    text = self.refused(self.page(**{"body": html, **how}))
                    self.assertOtherWay(text)
                    self.assertIn("別の物が返ってきました", text)
                    self.assertEqual(part.read_bytes() if size else part.exists(), self.fixture[:size] if size else False)
                    self.assertIn(store.KEPT_BOTH if size else store.KEPT_VERIFIED, text)

    def test_a_block_page_longer_than_a_small_file_is_named(self):
        part = self.half(5)
        self.assertOtherWay(self.refused(self.page(b"Access denied by the policy of this line", "text/plain")))
        self.assertEqual(part.read_bytes(), self.fixture[:5])

    def test_a_block_page_that_arrives_little_by_little_is_named(self):
        """短い制限の画面が、何秒もかけて届くことがある。全部が届くまで見てから、取りかけを書き換えるかを決める。"""
        self.set_fixture(bytes(range(256)) * 12_000)
        self.pin(patch.object(store, "GATHER_SECONDS", 0))  # 1 つ届くたびに、1 回分として返す
        for size in (0, 2_000_000):
            with self.subTest(size=size):
                part = self.half(size)
                self.assertOtherWay(self.refused(self.page(b'{"error": "blocked by the policy of this line"}', "application/json", pieces=8)))
                self.assertEqual(part.stat().st_size if part.exists() else 0, size)

    def test_an_answer_that_never_grows_does_not_erase_the_part(self):
        """少しずつ届き続けて終わらない応答を、いつまでも待たない。モデルかどうか決められない間は、取りかけを残す。"""
        self.set_fixture(bytes(range(256)) * 12_000)
        now = [0.0]

        def tick():
            now[0] += 1
            return now[0]
        self.pin(patch.object(store.time, "monotonic", tick))
        part = self.half(2_000_000)
        text = self.refused(self.page(b"." * 5000, "text/plain", pieces=5000))
        self.assertIn("途中で止まりました", text)
        self.assertEqual(part.read_bytes(), self.fixture[:2_000_000])

    def test_a_stop_is_heard_while_the_answer_is_looked_at(self):
        self.set_fixture(bytes(range(256)) * 12_000)
        self.pin(patch.object(store, "GATHER_SECONDS", 0))
        part, asked = self.half(2_000_000), []

        def cancel():
            asked.append(1)
            return len(asked) > 40
        self.opener(side_effect=self.page(b"." * 5000, "text/plain", pieces=5000))
        with self.assertRaises(store.ModelDownloadCancelled):
            self.download(cancel=cancel)
        self.assertLess(len(asked), 60)
        self.assertEqual(part.read_bytes(), self.fixture[:2_000_000])

    def test_an_answer_that_ends_at_once_does_not_erase_the_part(self):
        """長さも区切りも無い応答は、切れたのか、短い画面なのかを見分けられない。どちらでも、取りかけを残す。"""
        self.set_fixture(bytes(range(256)) * 12_000)
        part = self.half(2_000_000)
        for body in (b"", b"denied"):
            with self.subTest(body=body):
                self.refused(self.page(body, "text/plain", chunked=False))
                self.assertEqual(part.read_bytes(), self.fixture[:2_000_000])

    def test_a_model_without_a_length_is_still_taken(self):
        """途中の中継サーバーが、長さの行を落とすことがある。中身が正しければ、そのまま受け取る。"""
        for data in (self.fixture, bytes(range(256)) * 12_000):
            for chunked in (True, False):
                for size in (0, 7):
                    with self.subTest(length=len(data), chunked=chunked, size=size):
                        self.cache = Path(self.enterContext(TemporaryDirectory())).resolve()
                        self.set_fixture(data)
                        self.half(size)
                        self.opener(side_effect=self.page(data, "application/octet-stream", chunked))
                        self.assertEqual(self.download().path.read_bytes(), data)

    def test_a_silent_line_tells_the_hosts_too(self):
        text = self.refused(URLError(TimeoutError("timed out")))
        self.assertIn("通信に失敗しました", text)
        self.assertOtherWay(text)

    def test_the_login_is_told_even_when_another_way_only_timed_out(self):
        """初めの失敗が切断でも、替えた先の中継サーバーが名前を求めたなら、そちらを伝える。"""
        net_route.WINDOWS = True
        self.pin(patch.object(net_route, "curl_command", return_value=None, create=True))
        self.pin(patch.object(net_route, "ask", return_value=["ROUTE http://other.corp.example:8080/"]))
        self.assertIn("ユーザー名とパスワード", self.refused([URLError("down"), LOGIN]))


class CurlTest(Case):
    """Python では越えられない中継サーバーと証明書は、Windows の curl に取らせる。"""

    def setUp(self):
        super().setUp()
        script = self.root / "curl.py"
        script.write_text(CURL, encoding="utf-8")
        self.log = self.root / "log.txt"
        self.pin(patch.dict(os.environ, {"FAKE_CURL_LOG": str(self.log), "FAKE_CURL_BODY": self.fixture.decode(),
                                         "FAKE_CURL_TO": "https://us.aws.cdn.hf.co/x", "SSL_CERT_FILE": str(script)}))
        net_route.WINDOWS = True
        self.pin(patch.object(net_route, "curl_command", return_value=[sys.executable, str(script)], create=True))
        self.ask = self.pin(patch.object(net_route, "ask", return_value=[]))

    def calls(self):
        import json
        return [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()] if self.log.exists() else []

    def test_a_proxy_with_a_login_is_passed_with_the_name_of_the_windows_user(self):
        self.opener(side_effect=LOGIN)
        self.assertEqual(self.download().path.read_bytes(), self.fixture)
        first, second = self.calls()
        self.assertEqual(first["args"][first["args"].index("--proxy-user") + 1], ":")
        self.assertEqual(first["proxy"], "http://proxy.corp.example:8080")
        self.assertNotIn("corp", " ".join(first["args"]))
        self.assertIsNone(first["cert"])  # Windows の証明書で確かめる
        self.assertNotIn("-k", first["args"])
        self.assertEqual(second["args"][-1], "https://us.aws.cdn.hf.co/x")

    def test_the_second_file_goes_straight_to_curl(self):
        opened = self.pin(patch.object(store, "build_opener")).return_value.open
        opened.side_effect = CERTIFICATE
        self.download().path.unlink()
        before = opened.call_count
        self.download()
        self.assertEqual((opened.call_count, self.ask.call_count), (before, 0))

    def test_the_rest_is_taken_from_where_it_stopped(self):
        part = store._partial_path(store.snapshot_root(self.cache) / self.item.path)
        part.parent.mkdir(parents=True)
        part.write_bytes(self.fixture[:7])
        self.opener(side_effect=LOGIN)
        self.download()
        self.assertIn("Range: bytes=7-", self.calls()[-1]["args"])

    def test_a_list_of_revoked_certificates_that_cannot_be_read_does_not_stop(self):
        os.environ["FAKE_CURL_FAIL"] = "curl: (35) schannel: CRYPT_E_REVOCATION_OFFLINE (0x80092013)"
        self.opener(side_effect=CERTIFICATE)
        self.download()
        self.assertEqual(["--ssl-revoke-best-effort" in call["args"] for call in self.calls()], [False, True, True])

    def test_an_unknown_place_is_refused(self):
        os.environ["FAKE_CURL_TO"] = "https://filter.example/blocked"
        text = self.refused(LOGIN)
        self.assertIn("止めている", text)
        self.assertEqual(len(self.calls()), 1)

    def test_the_first_reason_is_told_when_curl_fails_too(self):
        os.environ["FAKE_CURL_FAIL"] = "curl: (56) CONNECT tunnel failed, response 407"
        self.assertIn("ユーザー名とパスワード", self.refused(LOGIN))
        self.assertIsNone(net_route.curl_known())

    def test_an_answer_cut_by_the_line_is_not_taken_for_a_block_page(self):
        """長さの無い応答が途中で切れたことは、curl の終了コードでしか分からない。切れただけなら、つなぎ直す。"""
        os.environ["FAKE_CURL_CUT"] = "1"
        self.opener(side_effect=LOGIN)
        self.assertEqual(self.download().path.read_bytes(), self.fixture)
        self.assertEqual(sum("huggingface.co" not in call["args"][-1] for call in self.calls()), 5)  # 切れたあとは、続きと始めからの 2 回ずつ頼む

    def test_a_whole_answer_of_curl_ends_without_an_error(self):
        with net_route.CurlStream(net_route.curl_command(), "https://us.aws.cdn.hf.co/x", {}, None) as stream:
            self.assertEqual((stream.read1(100), stream.read1(100), stream.read(100), stream.read()), (self.fixture, b"", b"", b""))
        os.environ["FAKE_CURL_CUT"] = "1"
        with net_route.CurlStream(net_route.curl_command(), "https://us.aws.cdn.hf.co/x", {}, None) as stream:
            self.assertEqual(stream.read(5), self.fixture[:5])
            with self.assertRaises(IncompleteRead) as cut:
                stream.read(5)
            self.assertEqual(cut.exception.partial, self.fixture[5:7])

    def test_a_cut_line_does_not_start_curl(self):
        self.refused(URLError("getaddrinfo failed"))
        self.assertEqual(self.calls(), [])


class Silent:
    """返事の来ない宛先へのつなぎかけ。書けるようにならないので、待つ側からは、つながらないまま見える。"""

    def __init__(self):
        self._near, self._far = socket.socketpair()
        self._near.setblocking(False)
        try:
            while True:
                self._near.send(b"0" * 65536)
        except BlockingIOError:
            pass

    def fileno(self):
        return self._near.fileno()

    def setblocking(self, _on):
        pass

    def connect_ex(self, _place):
        return 0

    def close(self):
        self._near.close()
        self._far.close()


class ConnectTest(unittest.TestCase):
    """IPv6 の返事だけが届かない回線で、IPv4 につながるまで待たせない。"""

    def setUp(self):
        self.server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(self.server.close)
        self.port = self.server.getsockname()[1]
        self.good = (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", self.port))

    def connect(self, found, real=socket.socket, timeout=30):
        quiet = [Silent() for row in found if row[0] == socket.AF_INET6]  # Windows の socketpair は socket.socket を使うので、差し替える前に作る

        def make(family, *rest):
            return quiet.pop() if family == socket.AF_INET6 else real(family, *rest)
        began = time.monotonic()
        with patch.object(net_route.socket, "getaddrinfo", return_value=found), patch.object(net_route.socket, "socket", make):
            link = net_route.connect(("huggingface.co", 443), timeout)
        self.addCleanup(link.close)
        return link, time.monotonic() - began

    def test_four_silent_ipv6_places_do_not_hold_the_line(self):
        silent = [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", (f"2001:db8::{n}", 443, 0, 0)) for n in range(4)]
        link, spent = self.connect([*silent, self.good])
        self.assertEqual(link.getpeername()[1], self.port)
        self.assertEqual(link.gettimeout(), 30)
        self.assertLess(spent, 10)  # 1 つずつ待つと 120 秒

    def test_all_silent_ends_at_the_limit(self):
        silent = [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", (f"2001:db8::{n}", 443, 0, 0)) for n in range(4)]
        with self.assertRaises(TimeoutError):
            self.connect(silent, timeout=.5)

    def test_a_refused_place_goes_on_and_all_refused_tells_so(self):
        closed = socket.socket()
        closed.bind(("127.0.0.1", 0))
        self.addCleanup(closed.close)
        bad = (*self.good[:4], closed.getsockname())
        self.assertEqual(self.connect([bad, self.good])[0].getpeername()[1], self.port)
        with self.assertRaises(OSError):
            self.connect([bad, bad], timeout=20)

    def test_ipv6_that_connects_and_then_goes_silent_is_left(self):
        """大きい包みだけが IPv6 で届かない回線。つながったあとに黙るので、つなぐ段だけでは分からない。"""
        class Link(socket.socket):  # IPv6 の無い PC でも同じに動くように、中身は IPv4 で、名乗りだけを IPv6 にする
            family = socket.AF_INET6
        six = (socket.AF_INET6, socket.SOCK_STREAM, 0, "", self.good[4])
        real = socket.socket
        with patch.object(net_route, "_ipv6", {"last": False, "off": False}), \
                patch.object(net_route.socket, "getaddrinfo", return_value=[six, self.good]), \
                patch.object(net_route.socket, "socket",
                             lambda family, *rest: (Link if family == socket.AF_INET6 else real)(socket.AF_INET, *rest)):
            with net_route.connect(("huggingface.co", 443), 20) as link:
                self.assertEqual(link.family, socket.AF_INET6)
            self.assertFalse(net_route.leave_ipv6(URLError("reset")))
            self.assertTrue(net_route.leave_ipv6(URLError(TimeoutError("_ssl.c:993: The handshake operation timed out"))))
            with net_route.connect(("huggingface.co", 443), 20) as link:
                self.assertEqual(link.family, socket.AF_INET)
            self.assertFalse(net_route.leave_ipv6(URLError("timed out")))  # 2 度は繰り返さない
            net_route.forget_ipv6()
            with net_route.connect(("huggingface.co", 443), 20) as link:
                self.assertEqual(link.family, socket.AF_INET6)

    def test_the_download_uses_it(self):
        opener = store.build_opener(store._HubRedirect())
        self.assertEqual([type(h) for h in opener.handlers if isinstance(h, store.HTTPRedirectHandler)], [store._HubRedirect])
        with patch.object(net_route.urllib.request.AbstractHTTPHandler, "do_open") as opened:
            store._HubRedirect().https_open(object())
        self.assertIs(opened.call_args.args[0]("huggingface.co")._create_connection, net_route.connect)


class SlowLineTest(Case):
    def response(self, start, piece, clock=lambda: None):
        """start から piece バイトだけ届いて、切れる応答。"""
        rest, sent = self.fixture[start:], []
        head = f"HTTP/1.1 200 OK\r\nContent-Length: {len(rest)}\r\n\r\n".encode()

        class Line(io.RawIOBase):
            def readable(self):
                return True

            def readinto(self, buffer):
                clock()
                if not sent:
                    sent.append(head)
                    buffer[:len(head)] = head
                    return len(head)
                got = sum(map(len, sent[1:]))
                if got >= min(piece, len(rest)):
                    if got == len(rest):
                        return 0
                    raise ConnectionResetError(10054, "reset")
                part = rest[got:min(piece, len(rest))][:min(len(buffer), 16384)]
                sent.append(part)
                buffer[:len(part)] = part
                return len(part)

        class Link:
            def makefile(self, _mode):
                return io.BufferedReader(Line())
        answer = HTTPResponse(Link())
        answer.begin()
        return answer

    def test_a_line_that_is_cut_before_each_megabyte_still_finishes(self):
        """1 MB そろう前に切れる回線。届いた分を捨てると、何度つなぎ直しても同じ所から始まる。"""
        self.set_fixture(bytes(range(256)) * 12_000)  # 約 3 MB
        starts = []

        def serve(start):
            starts.append(start)
            return self.response(start, 300_000)
        with patch.object(store, "_official_stream", side_effect=lambda _: serve(0)), \
                patch.object(store, "_official_resume", side_effect=lambda _, start: serve(start)):
            self.assertEqual(self.download().status, "verified")
        self.assertEqual(starts, list(range(0, len(self.fixture), 300_000)))

    def test_the_screen_moves_while_less_than_a_megabyte_arrives(self):
        self.set_fixture(b"x" * 200_000)
        now = [0.0]

        def tick():
            now[0] += .5
        seen = []
        with patch.object(store, "_official_stream", side_effect=lambda _: self.response(0, 10 ** 9, tick)), \
                patch.object(store.time, "monotonic", lambda: now[0]):
            self.download(progress=lambda _item, done, _size: seen.append(done))
        self.assertGreater(len(seen), 3)


class LocalFilesTest(Case):
    """配布元に届かない PC で、別の PC で取得した物を使う。"""

    def test_files_are_found_by_their_contents(self):
        """ブラウザーで取ると、フォルダーが無くなり、名前に (1) が付く。"""
        folder = self.root / "usb"
        (folder / "a").mkdir(parents=True)
        (folder / "a" / "lines (1).safetensors").write_bytes(self.fixture)
        (folder / "lines.safetensors").write_bytes(b"x" * len(self.fixture))  # 大きさだけが同じ別の物
        opened = self.pin(patch.object(store, "build_opener"))
        with store.using_local(store.LocalFiles(folder, store.FILES)):
            self.assertEqual(self.download().path.read_bytes(), self.fixture)
        opened.assert_not_called()
        self.assertEqual(len(list(folder.rglob("*.safetensors"))), 2)  # 選んだフォルダーの中は変えない
        self.assertIsNone(store._local.get())

    def test_what_is_missing_is_told_before_anything_is_copied(self):
        folder = self.root / "usb"
        folder.mkdir()
        local = store.LocalFiles(folder, store.FILES)
        absent = store.lacking(store.snapshot_root(self.cache), store.FILES, local)
        self.assertEqual(absent, store.FILES)
        self.assertIn(self.item.path, store.absent_note(absent))


class HalfTranslatorTest(unittest.TestCase):
    """翻訳モデルは半分の大きさの重みを取る。前の版で取った人には、取り直させない。"""

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.hub = self.root / "hub"
        self.data = {}

        def small(files, size):
            made = []
            for item in files:
                data = (item.path.encode() * size)[:size]
                self.data[item.path] = data
                made.append(dataclasses.replace(item, size=size, sha256=hashlib.sha256(data).hexdigest()))
            return tuple(made)
        vocab = small(translator._VOCAB, 10)
        self.enterContext(patch.object(translator, "_VOCAB", vocab))
        self.enterContext(patch.object(translator, "_FULL_FILES", small(translator._FULL_FILES[:2], 100) + vocab))
        self.enterContext(patch.object(translator, "_FILES", small(translator._FILES[:2], 50) + vocab))
        self.fetched = []

        def opened(item, start=0):
            self.fetched.append((item.path, start))
            return io.BytesIO(self.data[item.path][start:])
        self.enterContext(patch.object(translator, "_open", side_effect=opened))
        self.place = translator.snapshot_root(self.hub)

    def put(self, files, folder=None):
        for item in files:
            path = (folder or self.place) / item.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(self.data[item.path])

    def fetch(self):
        return translator.download(confirmed_revision=translator.REVISION, cache=self.hub)

    def test_sizes(self):
        import importlib
        fresh = importlib.util.module_from_spec(translator.__spec__)
        sys.modules[fresh.__name__], kept = fresh, sys.modules[fresh.__name__]
        try:
            translator.__spec__.loader.exec_module(fresh)
        finally:
            sys.modules[fresh.__name__] = kept
        self.assertEqual((sum(item.size for item in fresh._FULL_FILES), fresh.TOTAL_BYTES), (431_179_900, 217_410_829))

    def test_a_new_person_takes_only_the_half(self):
        self.fetch()
        self.assertEqual([path for path, _ in self.fetched], [item.path for item in translator._FILES])
        self.assertEqual(translator.find(self.hub), self.place)
        self.assertEqual(generate_ai.translator_weights(self.place), generate_ai._TRANSLATOR_WEIGHTS)

    def test_a_person_with_the_former_weights_takes_nothing(self):
        self.put(translator._FULL_FILES)
        self.assertEqual(translator.find(self.hub), self.place)
        self.assertEqual(translator.verified_root(self.hub), self.place)
        self.assertEqual(generate_ai.translator_weights(self.place), generate_ai._TRANSLATOR_FULL_WEIGHTS)
        self.fetch()
        self.assertEqual(self.fetched, [])

    def test_a_person_who_had_almost_all_of_the_former_goes_on_with_it(self):
        self.put(translator._FULL_FILES[:1])
        last = translator._FULL_FILES[1]
        store._partial_path(self.place / last.path).write_bytes(self.data[last.path][:70])
        self.fetch()
        self.assertEqual(self.fetched[0], (last.path, 70))
        self.assertEqual(translator.find(self.hub), self.place)
        self.assertNotIn("fp16", " ".join(path for path, _ in self.fetched))

    def test_the_former_weights_in_the_shared_folder_are_used(self):
        for folder, files in translator.shared_places(self.hub, translator._FULL_FILES):
            self.put([item for item in files if item.path.startswith("onnx/")], folder)
        with patch.object(translator, "_SHARED_VOCAB", translator._VOCAB):
            self.put(translator._VOCAB, translator.shared_places(self.hub)[1][0])
            self.assertEqual(translator.find(self.hub), "")

        def snapshot(repo, *, allow_patterns, local_files_only=False, revision=None):
            self.assertTrue(local_files_only, "取り直しを始めた")
            return str(translator.shared_places(self.hub)[0 if repo == translator.REPOSITORY else 1][0])
        from types import SimpleNamespace
        with patch.dict(sys.modules, huggingface_hub=SimpleNamespace(snapshot_download=snapshot)), patch.dict(os.environ):
            for name in ("MOVIEMAKER_TRANSLATOR", "MOVIEMAKER_TRANSLATOR_LOCAL_ONLY", "MOVIEMAKER_WAN_LOCAL_ONLY"):
                os.environ.pop(name, None)
            self.assertEqual(generate_ai.translator_weights(generate_ai.translator_assets()[0]),
                             generate_ai._TRANSLATOR_FULL_WEIGHTS)


class ScreenTest(unittest.TestCase):
    def setUp(self):
        from PySide6.QtWidgets import QApplication
        self.app = QApplication.instance() or QApplication([])

    def dialog(self):
        from types import SimpleNamespace
        from moviemaker import first_setup
        dialog = first_setup.FirstSetup.__new__(first_setup.FirstSetup)
        dialog._have, dialog._marks = 0, ()
        return dialog, SimpleNamespace(setup=first_setup)

    def test_the_time_left_ignores_the_hours_of_sleep(self):
        """100 秒で 1 GB 取り、8 時間眠り、また同じ速さで取る。始めからの平均だと、残りが何百倍にも出る。"""
        dialog, _ = self.dialog()
        now = 0.0
        for _ in range(100):
            now, dialog._have = now + 1, dialog._have + 10_000_000
            speed = dialog._speed(now)
        self.assertAlmostEqual(speed, 10_000_000, delta=1)
        now += 8 * 3600
        self.assertEqual(dialog._speed(now), 0)  # 戻った直後は、まだ分からない
        for _ in range(15):
            now, dialog._have = now + 1, dialog._have + 10_000_000
            speed = dialog._speed(now)
        self.assertAlmostEqual(speed, 10_000_000, delta=1)

    def test_a_stopped_download_goes_on_with_a_folder_from_another_pc(self):
        from PySide6.QtCore import QEventLoop, QTimer
        from moviemaker import first_setup, model_download_view, turbo_model_store as turbo
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        items = {}
        for module in (turbo, translator):
            files = tuple(dataclasses.replace(item, size=9, sha256=hashlib.sha256(f"{n:09}".encode()).hexdigest())
                          for n, item in enumerate(module._FILES, len(items) * 100))
            items[module] = files
            self.enterContext(patch.object(module, "_FILES", files))
        usb = root / "usb"
        for module, files in items.items():
            for n, item in enumerate(files, list(items).index(module) * 100):
                path = usb / module.__name__ / item.path
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(f"{n:09}".encode())
        hub = root / "hub"
        blocked = self.enterContext(patch.object(store, "_open_url", side_effect=URLError("down")))
        for module in (first_setup, model_download_view):
            if hasattr(module, "hub_folder"):
                self.enterContext(patch.object(module, "hub_folder", return_value=hub))
        plan = first_setup.Plan("")
        plan.setup, plan.engine = False, "turbo"
        plan.items = [first_setup._model_item("絵", model_download_view.turbo_profile()),
                      first_setup._model_item("翻訳", model_download_view.translator_profile())]
        dialog = first_setup.FirstSetup(None, plan)
        self.addCleanup(dialog.deleteLater)

        def until(done):
            loop, end = QEventLoop(), time.monotonic() + 60
            while not done():
                self.assertLess(time.monotonic(), end)
                QTimer.singleShot(20, loop.quit)
                loop.exec()
        dialog._begin()
        until(lambda: not dialog.start_button.isHidden())
        self.assertIn(f"「{store.LOCAL}」", dialog.message.text())
        self.assertFalse(dialog.local_button.isHidden())
        calls = blocked.call_count
        empty = root / "empty"
        empty.mkdir()
        with patch.object(model_download_view.QFileDialog, "getExistingDirectory", return_value=str(empty)):
            dialog.local_button.click()
        until(lambda: not dialog.start_button.isHidden())
        self.assertIn("model_index.json", dialog.message.text())
        with patch.object(model_download_view.QFileDialog, "getExistingDirectory", return_value=str(usb)):
            dialog.local_button.click()
        until(lambda: dialog.outcome == "ok")  # 続く翻訳モデルも、同じフォルダーから使う
        self.assertEqual(blocked.call_count, calls)
        self.assertTrue(store.files_present(turbo.snapshot_root(hub), turbo._FILES))


class SetupFetchTest(HalfTranslatorTest):
    """「はじめに」の窓で取得が止まったあとの、進み方と進み具合。"""

    test_sizes = test_a_new_person_takes_only_the_half = test_a_person_with_the_former_weights_takes_nothing = None
    test_a_person_who_had_almost_all_of_the_former_goes_on_with_it = test_the_former_weights_in_the_shared_folder_are_used = None

    def setUp(self):
        super().setUp()
        from PySide6.QtWidgets import QApplication
        from moviemaker import first_setup, model_download_view
        self.app = QApplication.instance() or QApplication([])
        self.setup, self.view = first_setup, model_download_view
        self.usb = self.root / "usb"
        self.usb.mkdir()
        self.line = {"up": True}
        open_file = translator._open

        def opened(item, start=0):
            if local := store._local.get():
                return local.open(item, start)
            if not self.line["up"]:
                raise URLError("down")
            return open_file(item, start)
        self.enterContext(patch.object(translator, "_open", side_effect=opened))
        self.enterContext(patch.object(first_setup, "hub_folder", return_value=self.hub))
        self.enterContext(patch.object(store, "shared_hub_dir", return_value=self.hub))

    def open(self):
        plan = self.setup.Plan("")
        plan.setup, plan.engine = False, "turbo"
        plan.items = [self.setup._model_item(self.setup.TRANSLATOR, self.view.translator_profile())]
        dialog = self.setup.FirstSetup(None, plan)
        self.addCleanup(dialog.deleteLater)
        self.bars = []
        dialog.bar.valueChanged.connect(self.bars.append)
        return dialog

    def until(self, done):
        from PySide6.QtCore import QEventLoop, QTimer
        loop, end = QEventLoop(), time.monotonic() + 60
        while not done():
            self.assertLess(time.monotonic(), end)
            QTimer.singleShot(20, loop.quit)
            loop.exec()

    def stopped(self, dialog):
        self.until(lambda: not dialog.start_button.isHidden())

    def choose(self, button):
        with patch.object(self.view.QFileDialog, "getExistingDirectory", return_value=str(self.usb)):
            button.click()

    def test_the_line_is_used_again_after_a_wrong_folder(self):
        """足りないフォルダーを選んだあとでも、「続きから取得する」で通信に戻る。"""
        self.line["up"] = False
        dialog = self.open()
        dialog._begin()
        self.stopped(dialog)
        self.choose(dialog.local_button)
        self.stopped(dialog)
        self.assertIn("次のファイルがありません", dialog.message.text())
        self.line["up"] = True
        dialog.start_button.click()
        self.until(lambda: dialog.job is None)
        self.assertEqual(dialog.outcome, "ok", dialog.message.text())
        self.assertEqual([path for path, _ in self.fetched], [item.path for item in translator._FILES])

    def test_the_folder_is_still_used_when_the_rest_is_asked_again(self):
        """正しいフォルダーから写す途中で止めた人は、続きもそのフォルダーから写す。通信できない PC で、選び直させない。"""
        self.line["up"] = False
        dialog = self.open()
        dialog._begin()
        self.stopped(dialog)
        self.choose(dialog.local_button)
        self.stopped(dialog)
        self.put(translator._FILES, self.usb)  # 足りなかった物を、あとから足した
        dialog.start_button.click()
        self.until(lambda: dialog.job is None)
        self.assertEqual(dialog.outcome, "ok", dialog.message.text())

    def test_the_former_weights_of_another_pc_are_accepted(self):
        self.line["up"] = False
        self.put(translator._FULL_FILES, self.usb)
        dialog = self.open()
        dialog._begin()
        self.stopped(dialog)
        self.choose(dialog.local_button)
        self.until(lambda: dialog.job is None)
        self.assertEqual(dialog.outcome, "ok", dialog.message.text())
        self.assertEqual(self.fetched, [])
        self.assertEqual(translator.verified_root(self.hub), self.place)
        self.assertEqual(translator.find(self.hub), self.place)
        self.assertEqual(generate_ai.translator_weights(self.place), generate_ai._TRANSLATOR_FULL_WEIGHTS)
        self.assertEqual(self.bars[-1], 100)
        self.assertEqual(self.bars, sorted(self.bars))

    def test_the_half_is_accepted_while_the_former_is_half_way(self):
        """この PC では 32 ビットの物が途中で、別の PC にあるのは 16 ビットの物、という逆の組み合わせ。"""
        self.line["up"] = False
        self.put(translator._FULL_FILES[:1])
        store._partial_path(self.place / translator._FULL_FILES[1].path).write_bytes(self.data[translator._FULL_FILES[1].path][:70])
        self.put(translator._FILES, self.usb)
        dialog = self.open()
        self.assertEqual(dialog.plan.items[0].profile.files, translator._FULL_FILES)
        dialog._begin()
        self.stopped(dialog)
        self.choose(dialog.local_button)
        self.until(lambda: dialog.job is None)
        self.assertEqual(dialog.outcome, "ok", dialog.message.text())
        self.assertTrue(store.files_present(self.place, translator._FILES))

    def test_what_the_folder_lacks_is_told_for_the_nearer_set(self):
        self.line["up"] = False
        self.put(translator._FULL_FILES[:1] + translator._VOCAB, self.usb)
        dialog = self.open()
        dialog._begin()
        self.stopped(dialog)
        self.choose(dialog.local_button)
        self.stopped(dialog)
        self.assertIn("onnx/decoder_model.onnx", dialog.message.text())
        self.assertNotIn("fp16", dialog.message.text())

    def damaged(self):
        """大きさだけが合う、壊れたファイル。写し始めて中身を照合するまで、足りないとは分からない。"""
        self.put(translator._FULL_FILES)
        last = translator._FULL_FILES[1]
        (self.place / last.path).write_bytes(b"#" * last.size)
        return last

    def test_a_damaged_file_is_taken_from_the_line_when_the_former_folder_lacks_it(self):
        """前のモデルで選んだフォルダーに無い物は、通信で取り直す。"""
        last = self.damaged()
        for files in ((), translator._FILES[:2]):
            with self.subTest(files=len(files)):
                (self.place / last.path).write_bytes(b"#" * last.size)
                self.put(files, self.usb)
                dialog = self.open()
                dialog._local, dialog._local_for = str(self.usb), object()  # 前の段で選んだ
                dialog._begin()
                self.until(lambda: dialog.job is None)
                self.assertEqual(dialog.outcome, "ok", dialog.message.text())
                self.assertEqual((self.place / last.path).read_bytes(), self.data[last.path])

    def test_a_damaged_file_the_chosen_folder_lacks_is_named(self):
        last = self.damaged()
        self.line["up"] = False
        dialog = self.open()
        dialog._begin()
        self.stopped(dialog)
        (self.place / last.path).write_bytes(b"#" * last.size)
        self.choose(dialog.local_button)
        self.stopped(dialog)
        self.assertIn("次のファイルがありません", dialog.message.text())
        self.assertIn(last.path, dialog.message.text())
        self.assertNotIn(last.sha256, dialog.message.text())

    def test_the_bar_moves_while_a_broken_former_file_is_taken_again(self):
        self.put(translator._FULL_FILES)
        last = translator._FULL_FILES[1]
        (self.place / last.path).write_bytes(b"#" * last.size)
        self.enterContext(patch.object(store, "CHUNK_SIZE", 10))
        dialog = self.open()
        dialog._begin()
        self.until(lambda: dialog.job is None)
        self.assertEqual(dialog.outcome, "ok", dialog.message.text())
        self.assertEqual([path for path, _ in self.fetched], [last.path])  # 使える物は、取り直さない
        self.assertLess(self.bars[0], 70)
        self.assertEqual(self.bars[-1], 100)
        self.assertGreater(len(self.bars), 5)

    def test_the_catalog_window_accepts_the_former_weights(self):
        self.line["up"] = False
        self.put(translator._FULL_FILES, self.usb)
        dialog = self.view.ModelDownloadView(cache=self.hub, profile=self.view.translator_profile())
        self.addCleanup(dialog.deleteLater)
        dialog.consent.setChecked(True)
        dialog.start(True)
        self.until(lambda: dialog.worker is None)
        self.choose(dialog.local_button)
        self.until(lambda: dialog.worker is None)
        self.assertIn("5点を照合済みです", dialog.message.text())
        self.assertTrue(dialog.already_present())
        self.assertEqual(self.fetched, [])


if __name__ == "__main__":
    unittest.main()
