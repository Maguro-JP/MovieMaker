import base64
import http.client
import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.request
from unittest import mock

from moviemaker import server
from moviemaker.frames import solid
from moviemaker.pipeline import Result, Stage
from moviemaker.pngcodec import write_png


def _serve():
    srv = server.make_server(port=0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, port


def _post_to(port: int, path: str, body: bytes):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("POST", path, body=body,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _post(port: int, body: bytes):
    return _post_to(port, "/api/make", body)


def _post_json(port: int, path: str, obj):
    status, raw = _post_to(port, path, json.dumps(obj).encode())
    return status, json.loads(raw.decode("utf-8"))


def _png_data_url(color, width: int = 4, height: int = 2) -> str:
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    try:
        frame = solid(width, height, color)
        write_png(path, width, height, bytes(frame.data))
        with open(path, "rb") as fh:
            raw = fh.read()
    finally:
        os.remove(path)
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


class _FakeMaker:
    """make_from_keyframes のモック。呼ばれ方を記録し、形だけの結果を返す。"""

    def __init__(self):
        self.calls = []

    def __call__(self, keyframes, out_path, **kwargs):
        self.calls.append((list(keyframes), out_path, kwargs))
        first = keyframes[0]
        return Result(out_path, first.width, first.height, kwargs.get("fps", 24),
                      42, list(keyframes), first.copy(),
                      [Stage("手動", "モックで作りました")])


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


class ManualRenderTest(unittest.TestCase):
    """手動モードと編集（再書き出し）の通し。pipeline はモックに差し替える。"""

    RED = (255, 0, 0)
    GREEN = (0, 200, 0)
    BLUE = (0, 0, 255)
    YELLOW = (255, 220, 0)

    def setUp(self):
        self.srv, self.port = _serve()
        self.fake = _FakeMaker()
        patcher = mock.patch.object(server.pipeline, "make_from_keyframes",
                                    self.fake, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.jobs = []
        self.addCleanup(self._clean_jobs)

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def _clean_jobs(self):
        for job in self.jobs:
            shutil.rmtree(os.path.join(server.OUT_DIR, job), ignore_errors=True)

    def _manual(self, colors=(RED, GREEN, BLUE), **extra):
        body = {"frames": [_png_data_url(c) for c in colors], "fps": 12}
        body.update(extra)
        status, data = _post_json(self.port, "/api/manual", body)
        self.assertEqual(status, 200, data)
        self.jobs.append(data["job"])
        return data

    # --- /api/manual ---

    def test_manual_passes_frames_and_returns_make_shape(self):
        data = self._manual(segment_seconds=0.5)
        self.assertEqual(data["video"], f"/out/{data['job']}/video.mp4")
        self.assertEqual(data["thumbnail"], f"/out/{data['job']}/thumbnail.png")
        self.assertEqual(data["keyframes"],
                         [f"/out/{data['job']}/kf{i}.png" for i in range(3)])
        self.assertEqual(data["total_frames"], 42)
        self.assertEqual(data["stages"], [{"name": "手動", "detail": "モックで作りました"}])
        self.assertEqual(len(self.fake.calls), 1)
        frames, out_path, kwargs = self.fake.calls[0]
        self.assertTrue(out_path.endswith(os.path.join(data["job"], "video.mp4")))
        self.assertEqual([fr.pixel(0, 0) for fr in frames],
                         [self.RED, self.GREEN, self.BLUE])
        self.assertTrue(all(fr.width == 4 and fr.height == 2 for fr in frames))
        self.assertEqual(kwargs["fps"], 12)
        self.assertEqual(kwargs["segment_seconds"], [0.5, 0.5])

    def test_manual_segment_seconds_list(self):
        self._manual(segment_seconds=[0.5, 2])
        _frames, _out, kwargs = self.fake.calls[0]
        self.assertEqual(kwargs["segment_seconds"], [0.5, 2.0])

    def test_manual_odd_first_image_is_400(self):
        body = {"frames": [_png_data_url(self.RED, width=3, height=2),
                           _png_data_url(self.BLUE)], "fps": 12}
        status, data = _post_json(self.port, "/api/manual", body)
        self.assertEqual(status, 400)
        self.assertIn("偶数", data["error"])
        self.assertEqual(self.fake.calls, [])

    def test_manual_single_frame_is_400(self):
        status, data = _post_json(self.port, "/api/manual",
                                  {"frames": [_png_data_url(self.RED)], "fps": 12})
        self.assertEqual(status, 400)
        self.assertIn("2 枚以上", data["error"])
        self.assertEqual(self.fake.calls, [])

    # --- /api/render ---

    def test_render_reorder_and_delete_reach_pipeline(self):
        job = self._manual()["job"]
        self.fake.calls.clear()
        status, data = _post_json(self.port, "/api/render", {
            "job": job,
            "frames": ["kf2.png", "kf0.png"],
            "segments": [{"seconds": 2, "transition": "dissolve"}],
        })
        self.assertEqual(status, 200, data)
        self.assertEqual(data["keyframes"],
                         [f"/out/{job}/kf2.png", f"/out/{job}/kf0.png"])
        self.assertEqual(len(self.fake.calls), 1)
        frames, _out, kwargs = self.fake.calls[0]
        # 並べ替え（kf2 が先）と削除（kf1 が外れている）が並びに反映される。
        self.assertEqual([fr.pixel(0, 0) for fr in frames], [self.BLUE, self.RED])
        self.assertEqual(kwargs["segment_seconds"], [2.0])
        self.assertEqual(kwargs["transitions"], ["dissolve"])
        # fps は作成時に保存した値（12）が引き継がれる。
        self.assertEqual(kwargs["fps"], 12)

    def test_render_traversal_is_400(self):
        job = self._manual()["job"]
        for bad in ("../kf0.png", "/etc/passwd", "..\\kf0.png"):
            status, data = _post_json(self.port, "/api/render", {
                "job": job, "frames": [bad, "kf0.png"],
                "segments": [{"seconds": 1, "transition": "cut"}]})
            self.assertEqual(status, 400, bad)
            self.assertIn("error", data)
        self.assertEqual(len(self.fake.calls), 1)  # manual の 1 回だけ

    def test_render_unknown_job_is_400(self):
        status, data = _post_json(self.port, "/api/render", {
            "job": "job9999", "frames": ["kf0.png", "kf1.png"]})
        self.assertEqual(status, 400)
        self.assertIn("見つかりません", data["error"])

    def test_render_single_frame_is_400(self):
        job = self._manual()["job"]
        status, data = _post_json(self.port, "/api/render",
                                  {"job": job, "frames": ["kf0.png"]})
        self.assertEqual(status, 400)
        self.assertIn("2 枚以上", data["error"])

    def test_render_bad_transition_is_400(self):
        job = self._manual()["job"]
        status, data = _post_json(self.port, "/api/render", {
            "job": job, "frames": ["kf0.png", "kf1.png"],
            "segments": [{"seconds": 1, "transition": "warp"}]})
        self.assertEqual(status, 400)
        self.assertIn("つなぎ方", data["error"])

    def test_render_segment_count_mismatch_is_400(self):
        job = self._manual()["job"]
        status, _data = _post_json(self.port, "/api/render", {
            "job": job, "frames": ["kf0.png", "kf1.png", "kf2.png"],
            "segments": [{"seconds": 1, "transition": "cut"}]})
        self.assertEqual(status, 400)

    # --- /api/addframes ---

    def test_addframes_then_render_uses_new_frame(self):
        job = self._manual()["job"]
        status, data = _post_json(self.port, "/api/addframes", {
            "job": job, "frames": [_png_data_url(self.YELLOW)]})
        self.assertEqual(status, 200, data)
        self.assertEqual(data["frames"], ["kf3.png"])
        self.assertTrue(os.path.isfile(os.path.join(server.OUT_DIR, job, "kf3.png")))
        self.fake.calls.clear()
        status, data = _post_json(self.port, "/api/render", {
            "job": job, "frames": ["kf0.png", "kf3.png"]})
        self.assertEqual(status, 200, data)
        frames, _out, kwargs = self.fake.calls[0]
        self.assertEqual([fr.pixel(0, 0) for fr in frames], [self.RED, self.YELLOW])
        self.assertIsNone(kwargs["segment_seconds"])
        self.assertIsNone(kwargs["transitions"])

    def test_addframes_unknown_job_is_400(self):
        status, _data = _post_json(self.port, "/api/addframes", {
            "job": "job9999", "frames": [_png_data_url(self.RED)]})
        self.assertEqual(status, 400)

    def test_addframes_traversal_job_is_400(self):
        status, _data = _post_json(self.port, "/api/addframes", {
            "job": "../job0001", "frames": [_png_data_url(self.RED)]})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
