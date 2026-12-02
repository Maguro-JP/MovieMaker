import http.client
import json
import os
import threading
import unittest
import urllib.request

from moviemaker import server


def _serve():
    srv = server.make_server(port=0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, port


def _post(port: int, body: bytes):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", "/api/make", body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _get(port: int, path: str):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


class ServerTest(unittest.TestCase):
    def test_top_page_served(self):
        srv, port = _serve()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
                body = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("MovieMaker", body)
            self.assertIn("指示", body)
        finally:
            srv.shutdown()
            srv.server_close()


class BadRequestTest(unittest.TestCase):
    """壊れた依頼は接続を切らず、400 の JSON で返す。"""

    def setUp(self):
        self.srv, self.port = _serve()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def _assert_400_json(self, body: bytes):
        status, raw = _post(self.port, body)
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(raw.decode("utf-8")))

    def test_non_object_json_is_400(self):
        self._assert_400_json(b"[1, 2, 3]")

    def test_data_url_without_comma_is_400(self):
        body = json.dumps({"instruction": "x",
                           "source_data_url": "data:image/png;base64"}).encode()
        self._assert_400_json(body)

    def test_array_for_seconds_is_400(self):
        body = json.dumps({"instruction": "x", "seconds": [4]}).encode()
        self._assert_400_json(body)

    def test_array_for_width_is_400(self):
        body = json.dumps({"instruction": "x", "width": [320]}).encode()
        self._assert_400_json(body)

    def test_non_string_instruction_is_400(self):
        body = json.dumps({"instruction": ["x"]}).encode()
        self._assert_400_json(body)


class QueryStringTest(unittest.TestCase):
    """URL のクエリ文字列が付いても経路の判定がずれない。"""

    def setUp(self):
        self.srv, self.port = _serve()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def test_top_page_with_query(self):
        status, body = _get(self.port, "/?v=1")
        self.assertEqual(status, 200)
        self.assertIn("MovieMaker", body.decode("utf-8"))

    def test_out_file_with_query(self):
        job_dir = os.path.join(server.OUT_DIR, "jobq")
        os.makedirs(job_dir, exist_ok=True)
        fpath = os.path.join(job_dir, "x.png")
        with open(fpath, "wb") as fh:
            fh.write(b"12345")
        try:
            status, body = _get(self.port, "/out/jobq/x.png?dl=1")
            self.assertEqual(status, 200)
            self.assertEqual(body, b"12345")
        finally:
            os.remove(fpath)
            os.rmdir(job_dir)


if __name__ == "__main__":
    unittest.main()
