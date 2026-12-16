"""Regression checks for the explicit, pinned video backend selection."""
import unittest
from unittest.mock import patch

from moviemaker import comfy_video as engine, video_backends as backends, video_model_store as stores


class VideoBackendTest(unittest.TestCase):
    def test_wan_keeps_the_identical_default_graph(self):
        self.assertEqual(backends.text_graph(backends.DEFAULT_BACKEND, "walk"), engine.workflow("walk"))

    def test_hunyuan_routes_to_its_own_graph_and_snapshot(self):
        key = backends.HUNYUAN_T2V
        with patch.object(engine, "_standalone_video") as launch:
            engine.standalone_text_video("walk", "out.mp4", model_id=key)
        graph = launch.call_args.args[0]
        manifest = launch.call_args.kwargs["manifest"]
        self.assertIs(manifest, backends.BACKENDS[key])
        self.assertEqual(graph["7"]["class_type"], "EmptyHunyuanVideo15Latent")
        self.assertEqual(graph["2"]["inputs"]["type"], "hunyuan_video_15")
        self.assertEqual(graph["8"]["inputs"]["steps"], 50)
        self.assertNotEqual(stores.snapshot_root("./cache"), stores.snapshot_root("./cache", manifest=manifest))

    def test_wrong_mode_and_unknown_model_fail_before_worker_or_download(self):
        with patch.object(engine, "_standalone_video") as launch:
            with self.assertRaises(engine.VideoEngineError):
                engine.standalone_text_video("walk", "out.mp4", model_id="unknown")
            with self.assertRaises(engine.VideoEngineError):
                engine.standalone_image_video("walk", None, "out.mp4", model_id=backends.HUNYUAN_T2V)
            launch.assert_not_called()
        with patch.object(stores, "_install") as install:
            with self.assertRaises(stores.ModelStoreError):
                stores.download_video_files(confirmed_revision=stores.REVISION,
                                            cache="./cache", manifest=backends.BACKENDS[backends.HUNYUAN_T2V])
            install.assert_not_called()

    def test_preflight_accepts_relocated_model_node_and_rejects_wrong_output(self):
        graph = backends.text_graph(backends.HUNYUAN_T2V, "walk")
        graph["27"] = graph.pop("7")
        graph["8"]["inputs"]["latent_image"] = ["27", 0]
        def api_json(path):
            name = path.rsplit("/", 1)[1]
            node = next((x for x in graph.values() if x["class_type"] == name), None)
            if node is None:
                return {}
            choices = {key: [[value]] for key, value in node["inputs"].items()
                       if key in {"unet_name", "clip_name1", "clip_name2", "vae_name"}}
            if name == "SaveVideo":
                codec = ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "h264"}]}]
                choices["format"] = ["COMFY_DYNAMICCOMBO_V3", {"options": [
                    {"key": "mp4", "inputs": {"required": {"codec": codec}}}]}]
            return {name: {"input": {"required": choices}}}
        class Api:
            json = staticmethod(api_json)
        engine._preflight(Api(), graph)
        graph[engine.OUTPUT_NODE]["inputs"]["format"] = "webm"
        with self.assertRaises(engine.VideoEngineError):
            engine._preflight(Api(), graph)
