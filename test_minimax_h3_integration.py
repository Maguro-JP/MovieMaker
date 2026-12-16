import json
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from moviemaker import ai_setup, comfy_video as engine, managed_runtime, video_backends as registry, pngcodec
from moviemaker.frames import Frame
from moviemaker.minimax_h3_candidate import MINIMAX_H3_LOCAL as H3, MINIMAX_H3_MANIFEST, VIDEO_FRAMES, VIDEO_FPS

class H3Integration(unittest.TestCase):
    def test_image_only_routes_verified_manifest_with_exact_native_profile(self):
        self.assertIn(H3, registry.IMAGE_BACKENDS)
        self.assertNotIn(H3, registry.TEXT_BACKENDS)
        self.assertIs(registry.BACKENDS[H3], MINIMAX_H3_MANIFEST)
        self.assertEqual(ai_setup.video_profile(H3), dict(width=640, height=640, frames=124, fps=24, steps=20))
        frame = Frame(2, 2, bytes(range(12)))
        with patch.object(engine, "_standalone_video") as render:
            engine.standalone_image_video("walk", frame, "out.mp4", model_id=H3)
            graph = render.call_args.args[0]
            self.assertEqual(graph["7"]["class_type"], "MiniMaxH3ImageToVideo")
            self.assertEqual(graph["7"]["inputs"]["first_frame"], ["11", 0])
            self.assertEqual(graph["7"]["inputs"]["length"], VIDEO_FRAMES)
            self.assertEqual(graph["10"]["inputs"]["fps"], VIDEO_FPS)
            self.assertIs(render.call_args.kwargs["manifest"], MINIMAX_H3_MANIFEST)
            with self.assertRaises(engine.VideoEngineError):
                engine.standalone_text_video("walk", "out.mp4", model_id=H3)
            with self.assertRaisesRegex(ValueError, "変更"):
                engine.standalone_image_video("walk", frame, "out.mp4", model_id=H3, fps=12)
            self.assertEqual(render.call_count, 1)

    def test_runtime_uses_only_pinned_layout_choices(self):
        root = Path.cwd()
        common = dict(runtime_root=root, model_snapshot=root / "models", session_root=root / "session", port=8188)
        with patch.object(managed_runtime, "_verified_runtime", return_value=(root / "python", root / "main.py")):
            h3 = managed_runtime.start_plan(**common, model_layout="minimax-h3")
            wan = managed_runtime.start_plan(**common)
            with self.assertRaises(ValueError):
                managed_runtime.start_plan(**common, model_layout="/other")
        actual = json.loads(h3.model_config)["moviemaker"]
        self.assertEqual({k: v for k, v in actual.items() if k != "base_path"},
                         {"diffusion_models":"diffusion_models", "text_encoders":"text_encoders", "vae":"vae"})
        self.assertIn("--offline", h3.arguments)
        self.assertEqual(json.loads(wan.model_config)["moviemaker"]["diffusion_models"],
                         "split_files/diffusion_models")

    def test_source_port_is_validated_before_queue_on_exact_graph_node(self):
        node = "MiniMaxH3ImageToVideo"
        frame = Frame(1, 1, bytes([1, 2, 3]))
        def api_for(port, value):
            return SimpleNamespace(json=lambda path: ({"LoadImage":{"input":{"required":{"image":[["condition.png"]]}}}}
                if path.endswith("/LoadImage") else {node:{"input":{"optional":{port:[value]}}}}))
        with patch.object(pngcodec, "write_png") as write:
            engine._stage_condition(api_for("first_frame","IMAGE"), Path.cwd(), frame,
                                    node=node, port="first_frame")
            self.assertEqual(write.call_args.args[1:], (1,1,frame.data))
            for port,value in [("start_image","IMAGE"),("first_frame","LATENT")]:
                with self.assertRaises(engine.VideoEngineError):
                    engine._stage_condition(api_for(port,value), Path.cwd(), frame, node=node, port="first_frame")

    def test_worker_h3_enforces_audio_and_124_without_affecting_wan(self):
        root = Path.cwd()
        frame = Frame(2,2,bytes(12))
        for model in (H3, registry.DEFAULT_BACKEND, registry.HUNYUAN_I2V):
            with (
                self.subTest(model=model),
                patch.object(engine.managed_runtime, "_verified_runtime"),
                patch.object(engine, "verify_video_files", return_value=[SimpleNamespace(status="verified")]),
                patch("tempfile.TemporaryDirectory",return_value=nullcontext(str(root))),
                patch.object(engine, "owned_engine", return_value=nullcontext(object())) as launch,
                patch.object(engine, "_stage_condition") as stage,
                patch.object(engine, "request_video", return_value=root/"result.mp4"),
                patch.object(engine, "verify_changing_video") as verify,
                patch("moviemaker.atomic_output.atomic_output")
            ):
                engine.standalone_image_video("walk", frame, root/"out.mp4", model_id=model,
                                              local_app_data=root, cache=root)
                flags = verify.call_args.kwargs
                if model == H3:
                    self.assertEqual(verify.call_args.args[1],124)
                    self.assertTrue(flags["require_audio"])
                    self.assertTrue(flags["extended_profile"])
                    self.assertEqual(stage.call_args.kwargs["port"], "first_frame")
                    self.assertEqual(launch.call_args.kwargs["runtime_config"].keywords["model_layout"], "minimax-h3")
                else:
                    self.assertNotIn("require_audio",flags)
                    self.assertNotIn("extended_profile",flags)
                    self.assertNotIn("port",stage.call_args.kwargs)
                    self.assertNotIn("runtime_config",launch.call_args.kwargs)

    def test_first_run_is_backend_specific(self):
        root = Path.cwd()
        plan = ai_setup.Setup(root, root/"cache", ai_setup.Device("GPU","driver","uuid",24000,20000), H3)
        with (
            patch.object(ai_setup, "inspect_setup", return_value=plan),
            patch.object(ai_setup, "_need_space"),
            patch.object(ai_setup, "_runtime_already_installed", return_value=True),
            patch.object(ai_setup.models, "download_video_files") as download,
            patch.object(ai_setup.tempfile, "TemporaryDirectory", return_value=nullcontext(str(root))),
            patch.object(Path, "is_file", return_value=True),
            patch.object(ai_setup, "standalone_image_video") as image,
            patch.object(ai_setup, "standalone_text_video") as text,
            patch.object(ai_setup, "atomic_output") as receipt
        ):
            ai_setup.setup_and_check(confirmed_asset_id=ai_setup.archives.ASSET_ID,
                                     confirmed_model_revision=MINIMAX_H3_MANIFEST.revision, model_id=H3)
        self.assertIs(download.call_args.kwargs["manifest"],MINIMAX_H3_MANIFEST)
        self.assertEqual(image.call_args.kwargs["frames"],124)
        self.assertEqual(image.call_args.kwargs["model_id"],H3)
        self.assertEqual((image.call_args.args[1].width,image.call_args.args[1].height),(640,640))
        text.assert_not_called()
        self.assertEqual(receipt.call_args.args[0].name, f"moviemaker-first-run-{H3}.json")

    def test_real_qt_explicit_h3_requires_image_and_no_default_ui_change(self):
        from PySide6.QtWidgets import QApplication, QFileDialog
        from moviemaker.instruction import Instructions
        app = QApplication.instance() or QApplication([])
        base, ui = Instructions(), Instructions(experimental_models=True)
        try:
            self.assertEqual(base.selected_model(), registry.DEFAULT_BACKEND)
            self.assertFalse(base.experimental_models)
            ui.model_choice.setCurrentIndex(ui.model_choice.findData(H3))
            ui.use_native_ai(None)
            ui.prompt.setPlainText("walk slowly")
            self.assertFalse(ui.run_button.isEnabled())
            ui.reference = "source.png"
            ui.update_ready()
            self.assertTrue(ui.run_button.isEnabled())
            sent = []
            ui.requested.connect(sent.append)
            with patch.object(QFileDialog, "getSaveFileName", return_value=("out.mp4", "")):
                ui.choose_output()
            self.assertEqual([(q.model_id, q.image_video, q.source) for q in sent],[(H3,True,"source.png")])
        finally:
            base.close()
            ui.close()
            app.processEvents()
