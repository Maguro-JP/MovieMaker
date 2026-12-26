import base64
import http.client
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
import urllib.request
from unittest import mock

from moviemaker import server
from moviemaker.ai_provider import DiffusersProvider, ModelLoadError
from moviemaker.frames import solid
from moviemaker.pipeline import Result, Stage
from moviemaker.pngcodec import write_png
from test_ai_provider import FakeFactory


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

    def test_the_file_is_let_go_before_it_is_sent(self):
        """Windows では、開いたままのファイルを消せない。受け取る側が遅い間も、できた物を消せるようにする。"""
        job_dir = os.path.join(server.OUT_DIR, "jobheld")
        os.makedirs(job_dir, exist_ok=True)
        self.addCleanup(shutil.rmtree, job_dir)
        with open(os.path.join(job_dir, "x.png"), "wb") as fh:
            fh.write(b"12345")
        opened, closed, send = [], [], server.Handler._send

        def watched_open(*args, **rest):
            opened.append(open(*args, **rest))
            return opened[-1]

        def watched_send(handler, *args):
            closed.extend(each.closed for each in opened)
            send(handler, *args)

        with mock.patch.object(server, "open", watched_open, create=True), mock.patch.object(server.Handler, "_send", watched_send):
            self.assertEqual(_get(self.port, "/out/jobheld/x.png"), (200, b"12345"))
        self.assertEqual(closed, [True])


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
        self.assertTrue(all(fr.width == 16 and fr.height == 16 for fr in frames))
        self.assertFalse(kwargs["flicker_fix"])
        self.assertEqual(kwargs["fps"], 12)
        self.assertEqual(kwargs["segment_seconds"], [0.5, 0.5])

    def test_manual_segment_seconds_list(self):
        self._manual(segment_seconds=[0.5, 2])
        _frames, _out, kwargs = self.fake.calls[0]
        self.assertEqual(kwargs["segment_seconds"], [0.5, 2.0])

    def test_manual_odd_and_mixed_sources_preserve_uploaded_pngs(self):
        from pathlib import Path
        import base64
        urls = [_png_data_url(self.RED, width=65, height=49),
                _png_data_url(self.BLUE, width=48, height=73)]
        body = {"frames": urls, "fps": 12}
        status, data = _post_json(self.port, "/api/manual", body)
        self.assertEqual(status, 200, data)
        job = data["job"]
        self.jobs.append(job)
        frames, _out, kwargs = self.fake.calls[0]
        self.assertEqual([(fr.width, fr.height) for fr in frames], [(66, 74)] * 2)
        self.assertEqual(frames[0].pixel(64, 59), self.RED)
        self.assertEqual(frames[1].pixel(9, 72), self.BLUE)
        self.assertFalse(kwargs["flicker_fix"])
        files = [Path(server.OUT_DIR) / job / f"kf{i}.png" for i in range(2)]
        expected = [base64.b64decode(url.split(",", 1)[1]) for url in urls]
        self.assertEqual([f.read_bytes() for f in files], expected)
        status, data = _post_json(self.port, "/api/render", {
            "job": job, "frames": ["kf1.png", "kf0.png"],
            "segments": [{"seconds": 1, "transition": "cut"}],
        })
        self.assertEqual(status, 200, data)
        frames, _out, _kwargs = self.fake.calls[-1]
        self.assertEqual([(fr.width, fr.height) for fr in frames], [(66, 74)] * 2)
        self.assertEqual([fr.pixel(32, 36) for fr in frames], [self.BLUE, self.RED])
        self.assertEqual([f.read_bytes() for f in files], expected)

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


class _FailingProvider:
    """読み込みに失敗するプロバイダ。理由の文が状態へ出るかを確かめる。"""

    name = "diffusers"

    def __init__(self, **kw):
        self.records = []

    def thumbnail(self, *args):
        raise ModelLoadError(
            "モデル fake/x には safetensors 形式の重みが無いため読み込めません")

    def keyframes(self, *args):
        raise AssertionError("thumbnail で止まるので呼ばれない")


class _BlockingProvider:
    """ゲートが開くまで生成で止まるプロバイダ。作成中の重なりを確かめる。"""

    name = "diffusers"
    gate = threading.Event()

    def __init__(self, **kw):
        self.records = []

    def thumbnail(self, instruction, width, height, source):
        self.gate.wait(10)
        return solid(width, height, (10, 20, 30))

    def keyframes(self, instruction, count, width, height, source):
        return [solid(width, height, (10, 20, 30)) for _ in range(count)]


class AiEndpointTest(unittest.TestCase):
    """/api/ai: ジョブを受けて状態を返し、結果は /api/make と同じ形。"""

    def setUp(self):
        self.srv, self.port = _serve()
        self.jobs = []
        self.addCleanup(self._clean_jobs)

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def _clean_jobs(self):
        for job in self.jobs:
            shutil.rmtree(os.path.join(server.OUT_DIR, job), ignore_errors=True)
            server._ai_jobs.pop(job, None)

    def _start(self, **extra):
        body = {"instruction": "赤いボールが転がる", "seconds": 1, "fps": 6,
                "width": 64, "height": 48, "keyframes": 3}
        body.update(extra)
        return _post_json(self.port, "/api/ai", body)

    def _wait_done(self, job, timeout=30):
        deadline = time.time() + timeout
        while time.time() < deadline:
            status, data = _get(self.port, f"/api/ai/status?job={job}")
            self.assertEqual(status, 200, data)
            state = json.loads(data.decode("utf-8"))
            if state["status"] != "running":
                return state
            time.sleep(0.1)
        self.fail(f"ジョブが終わりません: {job}")

    def _patch_real_provider(self, captured):
        def build(**kw):
            captured.update(kw)
            return DiffusersProvider(pipeline_factory=FakeFactory(), **kw)
        return mock.patch("moviemaker.ai_provider.DiffusersProvider", build)

    def test_page_has_ai_section(self):
        status, body = _get(self.port, "/")
        self.assertEqual(status, 200)
        text = body.decode("utf-8")
        self.assertIn("生成 AI で作る", text)
        self.assertIn('id="aigo"', text)
        self.assertIn('id="aimodel"', text)
        self.assertIn('id="aiseed"', text)

    def test_ai_job_completes_with_make_shape(self):
        captured = {}
        with self._patch_real_provider(captured):
            status, data = self._start(model="fake/model", seed=7, steps=5,
                                       negative="ぼやけた絵")
            self.assertEqual(status, 200, data)
            self.assertEqual(data["status"], "running")
            job = data["job"]
            self.jobs.append(job)
            state = self._wait_done(job)
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["phase"], "完成しました")
        result = state["result"]
        self.assertEqual(result["video"], f"/out/{job}/video.mp4")
        self.assertEqual(result["thumbnail"], f"/out/{job}/thumbnail.png")
        self.assertEqual(result["keyframes"],
                         [f"/out/{job}/kf{i}.png" for i in range(3)])
        self.assertTrue(os.path.isfile(
            os.path.join(server.OUT_DIR, job, "video.mp4")))
        # 指定したモデル・seed・steps・negative がプロバイダへ届いている。
        self.assertEqual(captured["model_id"], "fake/model")
        self.assertEqual(captured["seed"], 7)
        self.assertEqual(captured["steps"], 5)
        self.assertEqual(captured["negative_prompt"], "ぼやけた絵")
        # 生成記録（実際にモデルへ渡した内容）が結果に付く。
        records = result["records"]
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]["model"], "fake/model")
        self.assertEqual(records[0]["seed"], 7)
        self.assertEqual(records[0]["prompt"], "赤いボールが転がる")

    def test_ai_job_failure_reason_is_reported(self):
        with mock.patch("moviemaker.ai_provider.DiffusersProvider",
                        _FailingProvider):
            status, data = self._start()
            self.assertEqual(status, 200, data)
            job = data["job"]
            self.jobs.append(job)
            state = self._wait_done(job)
        self.assertEqual(state["status"], "error")
        self.assertIn("safetensors", state["error"])
        self.assertIn("fake/x", state["error"])

    def test_ai_validation_errors_are_400(self):
        for extra in ({"steps": 0}, {"seed": [7]}, {"negative": 5},
                      {"model": 5}, {"instruction": ["x"]}):
            status, data = self._start(**extra)
            self.assertEqual(status, 400, extra)
            self.assertIn("error", data)

    def test_ai_subject_person_applies_profile(self):
        # 題材プロファイルを選ぶと、人物向けの既定がプロバイダへ届く。
        from moviemaker.presets import PERSON_NEGATIVE
        captured = {}
        with self._patch_real_provider(captured):
            status, data = self._start(subject="person")
            self.assertEqual(status, 200, data)
            job = data["job"]
            self.jobs.append(job)
            state = self._wait_done(job)
        self.assertEqual(state["status"], "done")
        self.assertEqual(captured["steps"], 25)
        self.assertEqual(captured["gen_long_side"], 768)
        self.assertEqual(captured["guidance_scale"], 7.5)
        self.assertEqual(captured["negative_prompt"], PERSON_NEGATIVE)

    def test_ai_subject_explicit_options_override_profile(self):
        captured = {}
        with self._patch_real_provider(captured):
            status, data = self._start(subject="person", steps=5,
                                       negative="ぼやけた絵")
            self.assertEqual(status, 200, data)
            job = data["job"]
            self.jobs.append(job)
            state = self._wait_done(job)
        self.assertEqual(state["status"], "done")
        self.assertEqual(captured["steps"], 5)
        self.assertEqual(captured["negative_prompt"], "ぼやけた絵")
        self.assertEqual(captured["gen_long_side"], 768)

    def test_ai_subject_unknown_or_bad_type_is_400(self):
        for extra in ({"subject": "scenery"}, {"subject": 5}):
            status, data = self._start(**extra)
            self.assertEqual(status, 400, extra)
            self.assertIn("error", data)

    def test_ai_second_job_while_running_is_400(self):
        _BlockingProvider.gate.clear()
        with mock.patch("moviemaker.ai_provider.DiffusersProvider",
                        _BlockingProvider):
            status, data = self._start()
            self.assertEqual(status, 200, data)
            job = data["job"]
            self.jobs.append(job)
            status, data = self._start()
            self.assertEqual(status, 400)
            self.assertIn("作成中", data["error"])
            _BlockingProvider.gate.set()
            state = self._wait_done(job)
        self.assertEqual(state["status"], "done")

    def test_ai_corrupt_source_is_400_and_next_job_is_accepted(self):
        # 壊れた PNG（base64 としては正しいが画像として壊れている）は
        # ジョブ登録の前に弾かれ、実行中扱いが残らない。直後に正しい
        # 元絵で頼めば、再起動なしで受け付けられる（N-3 の回帰試験）。
        corrupt = "data:image/png;base64," + base64.b64encode(
            b"\x89PNG\r\n\x1a\n" + b"\x00" * 32).decode("ascii")
        body = {"instruction": "赤いボールが転がる", "seconds": 1,
                "fps": 6, "keyframes": 3, "source_data_url": corrupt}
        status, data = _post_json(self.port, "/api/ai", body)
        self.assertEqual(status, 400, data)
        self.assertIn("error", data)
        self.assertIsNone(server._ai_running)
        captured = {}
        with self._patch_real_provider(captured):
            status, data = self._start(
                source_data_url=_png_data_url((200, 30, 30)))
            self.assertEqual(status, 200, data)
            job = data["job"]
            self.jobs.append(job)
            state = self._wait_done(job)
        self.assertEqual(state["status"], "done")

    def test_ai_status_unknown_job_is_400(self):
        status, raw = _get(self.port, "/api/ai/status?job=job9999")
        self.assertEqual(status, 400)
        self.assertIn("error", json.loads(raw.decode("utf-8")))


if __name__ == "__main__":
    unittest.main()
