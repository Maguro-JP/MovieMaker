"""Real local protocol process + real video decoding; synthetic media, not AI inference."""
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest

from moviemaker import comfy_video as v, managed_runtime
from moviemaker.frames import solid
from moviemaker.pipeline import find_ffmpeg, make_from_keyframes
try:
    import psutil
except ImportError:
    psutil = None


class GraphTest(unittest.TestCase):
    def test_only_native_nodes_and_prompt_is_not_code(self):
        prompt = "夕空; /some path"
        g = v.workflow(prompt)
        self.assertEqual({x["class_type"] for x in g.values()}, set(v.NODES))
        self.assertEqual(g["5"]["inputs"]["text"], prompt)
        save = g[v.OUTPUT_NODE]["inputs"]
        self.assertEqual(save["format"], "mp4")
        self.assertEqual(save["format.codec"], "h264")
        self.assertNotIn("codec", save)
        for args in ({"width": 651}, {"frames": 18}, {"fps": "bad"}, {"seed": True}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                v.workflow(prompt, **args)

    def test_preflight_uses_pinned_v3_container_codec_choice(self):
        def combo(*entries):
            return ["COMFY_DYNAMICCOMBO_V3", {"options": [
                {"key": name, "inputs": child} for name, child in entries]}]
        class PinnedApi:
            codecs = ("auto", "h264", "av1")
            def json(self, path):
                name = path.rsplit("/", 1)[-1]
                required = {}
                if name in v.REQUIRED_MODELS:
                    key, filename = v.REQUIRED_MODELS[name]
                    required[key] = [[filename], {}]
                if name == "SaveVideo":
                    required["format"] = combo(("mp4", {"required": {
                        "codec": combo(*[(codec, {}) for codec in self.codecs])
                    }}), ("webm", {"required": {"codec": combo(("av1", {}))}}))
                # Even when the legacy field has h264, MP4 must support it independently.
                return {name: {"input": {"required": required, "optional": {
                    "codec": combo(("h264", {}))
                }}}}
        api = PinnedApi()
        v._preflight(api)
        api.codecs = ("auto", "av1")
        with self.assertRaisesRegex(v.VideoEngineError, "H.264"):
            v._preflight(api)

    def test_external_output_path_is_rejected(self):
        def output(name, folder):
            return {"fake": {"status": {"completed": True},
                             "outputs": {v.OUTPUT_NODE: {"videos": [
                                {"filename": name, "subfolder": folder, "type": "output"}]}}}}
        with tempfile.TemporaryDirectory() as root:
            for name, folder in (("../file.mp4", ""), ("a.mp4", "../../escape"), ("a.mp4", "/root"), ("a.png", "")):
                with self.assertRaises(v.VideoEngineError):
                    v._result_path(output(name, folder), "fake", root)


class StandaloneImageVideoTest(unittest.TestCase):
    def test_explicit_image_worker_requires_runtime_input_and_preserves_original(self):
        from contextlib import contextmanager
        from unittest.mock import patch
        from moviemaker.pngcodec import read_png

        class Api:
            see_image = True
            image_port = True

            def json(self, path):
                if path.endswith("/LoadImage"):
                    return {"LoadImage": {"input": {"required": {
                        "image": [["condition.png"] if self.see_image else [], {}]
                    }}}}
                if path.endswith("/Wan22ImageToVideoLatent"):
                    return {"Wan22ImageToVideoLatent": {"input": {
                        "optional": {"start_image": ["IMAGE", {}]} if self.image_port else {}
                    }}}
                raise AssertionError(path)

        api = Api()
        source = solid(113, 191, (25, 100, 211))
        source.set_pixel(0, 0, (31, 0, 23))
        source.set_pixel(112, 190, (6, 29, 77))
        original = bytes(source.data)
        sessions = []

        @contextmanager
        def engine(*, session_root, **kwargs):
            sessions.append(session_root)
            for name in ("input", "output"):
                (session_root / name).mkdir()
            yield api

        def submit(actual_api, output, graph, **kwargs):
            self.assertIs(actual_api, api)
            width, height, data = read_png(str(output.parent / "input" / "condition.png"))
            self.assertEqual((width, height), (192, 192))
            offsets = [(y * width + 39) * 3 for y in range(191)]
            self.assertEqual(b"".join(data[i:i + 113*3] for i in offsets), original)
            self.assertEqual(graph["7"]["inputs"]["start_image"], ["11", 0])
            result = output / "generated.mp4"
            result.write_bytes(b"fixture output")
            return result

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(v.managed_runtime, "_verified_runtime"), \
             patch.object(v, "verify_video_files", return_value=[]), \
             patch.object(v, "owned_engine", side_effect=engine), \
             patch.object(v, "request_video", side_effect=submit) as request, \
             patch.object(v, "verify_changing_video") as verify:
            dest = Path(temp) / "new.mp4"
            for see_image, image_port in ((False, True), (True, False)):
                api.see_image, api.image_port = see_image, image_port
                with self.assertRaises(v.VideoEngineError):
                    v.standalone_image_video("鳥が動く", source, dest, frames=17, local_app_data=temp, cache=temp)
                self.assertFalse(dest.exists())
                request.assert_not_called()
            api.see_image = api.image_port = True
            v.standalone_image_video("鳥が動く", source, dest, frames=17, local_app_data=temp, cache=temp)
            self.assertEqual(dest.read_bytes(), b"fixture output")
            self.assertEqual(verify.call_args.kwargs["expected_size"], (192, 192))
            dest.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                v.standalone_image_video("鳥が動く", source, dest, frames=17, local_app_data=temp, cache=temp)
            self.assertEqual(dest.read_bytes(), b"keep")
            self.assertTrue(all(not session.exists() for session in sessions))
            self.assertEqual(bytes(source.data), original)

    def test_oversized_image_is_rejected_before_worker_start(self):
        from unittest.mock import patch

        with patch.object(v, "_standalone_video") as launch:
            with self.assertRaisesRegex(ValueError, "縮小や切り抜きはしません"):
                v.standalone_image_video("鳥が動く", solid(833, 1, (0, 0, 0)), "never.mp4")
            launch.assert_not_called()


@unittest.skipIf(psutil is None, "psutil")
class OwnedWorkerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.server = self.root / "fixture.py"

    def test_real_child_owns_loopback_and_exits_on_close(self):
        self.server.write_text(textwrap.dedent("""
            import json, sys
            from http.server import BaseHTTPRequestHandler, HTTPServer
            class LocalFixture(BaseHTTPRequestHandler):
                def do_GET(self):
                    body = json.dumps({"pid": __import__("os").getpid()}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
            HTTPServer(("127.0.0.1", int(sys.argv[-1])), LocalFixture).serve_forever()
        """), encoding="utf-8")

        def config(*, port, **ignored):
            return managed_runtime.StartPlan((sys.executable, "-s", str(self.server), str(port)),
                                             self.root, dict(os.environ), b"{}")
        with v.owned_engine(runtime_root=self.root, model_snapshot=self.root,
                            session_root=self.root/"session", runtime_config=config, timeout=10) as api:
            pid = api.json("/test")["pid"]
            self.assertNotEqual(pid, os.getpid())
            self.assertTrue(api.owned())
            child = psutil.Process(pid)
            port = int(api.base.rsplit(":", 1)[1])
        self.assertFalse(api.owned())
        # Windows can retain an exited PID while handles are open. Confirm
        # the same process actually exited and that its listening socket closed.
        child.wait(timeout=3)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(.5)
            self.assertNotEqual(sock.connect_ex(("127.0.0.1", port)), 0)
        with self.assertRaises(v.VideoEngineError):
            api.json("/test")


class VideoDecodeTest(unittest.TestCase):
    def test_mislabeled_or_wrong_codec_rejected(self):
        try:
            ffmpeg = find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        colors = [(255, 0, 0)] * 6 + [(0, 220, 0)] * 6 + [(0, 0, 250)] * 5
        rgb = b"".join(bytes(color) * (64 * 36) for color in colors)
        with tempfile.TemporaryDirectory() as root:
            for container, codec, expected in (
                ("mp4", "libx264", True), ("webm", "libvpx-vp9", False),
                ("mp4", "mpeg4", False), ("mov", "libx264", False),
            ):
                with self.subTest(container=container, codec=codec):
                    path = Path(root) / f"{container}-{codec}.mp4"
                    subprocess.run(
                        [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", "64x36", "-r", "8", "-i", "pipe:0", "-c:v", codec,
                         "-pix_fmt", "yuv420p", "-f", container, str(path)],
                        input=rgb, check=True, capture_output=True, timeout=20,
                    )
                    opts = dict(ffmpeg=ffmpeg, expected_size=(64, 36), expected_fps=8)
                    if expected:
                        v.verify_changing_video(path, 17, **opts)
                    else:
                        with self.assertRaisesRegex(v.VideoEngineError, "MP4/H.264"):
                            v.verify_changing_video(path, 17, **opts)

    def test_static_valid_container_rejected(self):
        try:
            ffmpeg = find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root)/"varying.mp4")
            frames = [solid(64, 36, color) for color in [(255, 0, 0), (0, 220, 0), (0, 0, 250)]]
            make_from_keyframes(frames, path, fps=8, transitions=["dissolve", "dissolve"])
            v.verify_changing_video(path, 17, ffmpeg=ffmpeg, expected_size=(64, 36), expected_fps=8)
            with self.assertRaisesRegex(v.VideoEngineError, "寸法が指定と異なります"):
                v.verify_changing_video(path, 17, ffmpeg=ffmpeg, expected_size=(96, 64), expected_fps=8)
            with self.assertRaisesRegex(v.VideoEngineError, "再生速度が指定と異なります"):
                v.verify_changing_video(path, 17, ffmpeg=ffmpeg, expected_size=(64, 36), expected_fps=12)
            path = str(Path(root)/"still.mp4")
            make_from_keyframes([frames[0]]*3, path, fps=8, transitions=["dissolve", "dissolve"])
            with self.assertRaisesRegex(v.VideoEngineError, "変化"):
                v.verify_changing_video(path, 17, ffmpeg=ffmpeg)


class ImageConditioningPlanTest(unittest.TestCase):
    def test_keeps_source_pixels_and_text_only_dag_unchanged(self):
        from copy import deepcopy
        from moviemaker.frames import Frame
        from moviemaker.i2v_probe import CONDITION_FILE, image_conditioning_plan

        prompt = "赤い車が右から左へ進む"
        for (w, h), (cw, ch) in [
            ((480, 288), (480, 288)), ((512, 224), (512, 224)),
            ((277, 503), (288, 512)), ((719, 319), (736, 320)),
            ((113, 191), (192, 192)),
        ]:
            with self.subTest(size=(w, h)):
                rgb = bytes((i * 37 + i // 11) % 256 for i in range(w * h * 3))
                source = Frame(w, h, rgb)
                text_dag = v.workflow(prompt, width=cw, height=ch)
                padded, image_dag = image_conditioning_plan(prompt, source)
                self.assertEqual((padded.width, padded.height), (cw, ch))
                left, top = (cw - w) // 2, (ch - h) // 2
                rows = [(y + top) * cw * 3 + left * 3 for y in range(h)]
                self.assertEqual(b"".join(padded.data[i:i + w * 3] for i in rows), rgb)
                self.assertEqual(source.data, rgb)
                self.assertEqual(padded.data[:3], rgb[:3])
                self.assertEqual(padded.data[-3:], rgb[-3:])
                self.assertEqual(image_dag["11"], {
                    "class_type": "LoadImage", "inputs": {"image": CONDITION_FILE}})
                self.assertEqual(image_dag["7"]["inputs"]["start_image"], ["11", 0])
                without_image = deepcopy(image_dag)
                del without_image["11"], without_image["7"]["inputs"]["start_image"]
                self.assertEqual(without_image, text_dag)
                self.assertEqual(v.workflow(prompt, width=cw, height=ch), text_dag)

    def test_large_input_does_not_get_scaled_to_fit(self):
        from moviemaker.frames import Frame
        from moviemaker.i2v_probe import image_conditioning_plan
        for w, h in [(833, 192), (192, 833)]:
            with self.subTest(size=(w, h)), self.assertRaisesRegex(ValueError, "縮小や切り抜き"):
                image_conditioning_plan("車", Frame(w, h, bytes(w * h * 3)))


if __name__ == "__main__":
    unittest.main()
