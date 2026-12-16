"""Local MiniMax H3 text mode uses the existing FL2VA assets, without any keyframes."""
import os
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QFileDialog
from moviemaker import ai_setup, comfy_video, instruction, video_backends, video_model_store
from moviemaker.minimax_h3_candidate import MINIMAX_H3_TEXT, MINIMAX_H3_LOCAL

class H3TextMode(unittest.TestCase):
    def test_identical_downloaded_assets_and_different_readiness(self):
        image = video_backends.BACKENDS[MINIMAX_H3_LOCAL]
        text = video_backends.BACKENDS[MINIMAX_H3_TEXT]
        self.assertIs(image, text)
        root = Path.cwd()
        gpu = ai_setup.Device("GPU","driver","uuid",24000,20000)
        image_plan = ai_setup.Setup(root, root/"cache", gpu, MINIMAX_H3_LOCAL)
        text_plan = ai_setup.Setup(root, root/"cache", gpu, MINIMAX_H3_TEXT)
        self.assertEqual(video_model_store.snapshot_root(root,manifest=image),
                         video_model_store.snapshot_root(root,manifest=text))
        self.assertNotEqual(ai_setup._readiness_path(image_plan),ai_setup._readiness_path(text_plan))
        self.assertNotEqual(ai_setup._record_key(image_plan),ai_setup._record_key(text_plan))

    def test_native_graph_has_no_image_input_and_uses_h3_audio_and_video(self):
        text = video_backends.text_graph(MINIMAX_H3_TEXT, "a bird sings")
        self.assertFalse(any(node["class_type"] == "LoadImage" for node in text.values()))
        frame_node = text["7"]
        self.assertEqual(frame_node["class_type"], "MiniMaxH3ImageToVideo")
        self.assertTrue({"first_frame","last_frame"}.isdisjoint(frame_node["inputs"]))
        self.assertEqual(frame_node["inputs"]["length"], 124)
        self.assertEqual(frame_node["inputs"]["prompt"], "a bird sings")
        self.assertEqual(text["10"]["inputs"]["fps"], 24)
        self.assertEqual(text["10"]["inputs"]["audio"], ["15",0])
        self.assertEqual(text[comfy_video.OUTPUT_NODE]["inputs"]["format.codec"], "h264")
        with self.assertRaises(ValueError):
            video_backends.text_graph(MINIMAX_H3_TEXT, "a bird sings", frames=25)

    def test_text_worker_stages_no_image_and_decodes_audio_before_publish(self):
        root = Path.cwd()
        with (patch.object(comfy_video.managed_runtime, "_verified_runtime"),
              patch.object(comfy_video, "verify_video_files", return_value=[SimpleNamespace(status="verified")]),
              patch("tempfile.TemporaryDirectory", return_value=nullcontext(str(root))),
              patch.object(comfy_video, "owned_engine", return_value=nullcontext(object())) as launch,
              patch.object(comfy_video, "_stage_condition") as stage,
              patch.object(comfy_video, "request_video", return_value=root/"result.mp4") as request,
              patch.object(comfy_video, "verify_changing_video") as verify,
              patch("moviemaker.atomic_output.atomic_output") as output):
            comfy_video.standalone_text_video("a bird sings", root/"out.mp4", model_id=MINIMAX_H3_TEXT,
                                             local_app_data=root, cache=root)
            stage.assert_not_called()
            self.assertEqual(launch.call_args.kwargs["runtime_config"].keywords["model_layout"], "minimax-h3")
            self.assertNotIn("11", request.call_args.args[2])
            verify.assert_called_once_with(root/"result.mp4",124,expected_size=(640,640),expected_fps=24,
                                           extended_profile=True,require_audio=True)
            output.assert_called_once()
            output.reset_mock()
            with self.assertRaises(comfy_video.VideoEngineError):
                comfy_video.standalone_image_video("walk",None,root/"out.mp4",model_id=MINIMAX_H3_TEXT)
            verify.side_effect = comfy_video.VideoEngineError("audio invalid")
            with self.assertRaises(comfy_video.VideoEngineError):
                comfy_video.standalone_text_video("a bird sings", root/"out.mp4", model_id=MINIMAX_H3_TEXT,
                                                 local_app_data=root, cache=root)
            output.assert_not_called()

    def test_first_run_requires_native_text_output_before_receipt(self):
        root = Path.cwd()
        gpu = ai_setup.Device("GPU","driver","uuid",24000,20000)
        plan = ai_setup.Setup(root, root/"cache", gpu, MINIMAX_H3_TEXT)
        manifest = video_backends.BACKENDS[MINIMAX_H3_TEXT]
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
                                     confirmed_model_revision=manifest.revision, model_id=MINIMAX_H3_TEXT)
        self.assertIs(download.call_args.kwargs["manifest"],manifest)
        self.assertEqual(text.call_args.kwargs["model_id"],MINIMAX_H3_TEXT)
        self.assertEqual(text.call_args.kwargs["frames"],124)
        image.assert_not_called()
        self.assertEqual(receipt.call_args.args[0].name, f"moviemaker-first-run-{MINIMAX_H3_TEXT}.json")

    def test_qt_explicit_text_selection_does_not_require_or_forward_old_image(self):
        app = QApplication.instance() or QApplication([])
        normal = instruction.Instructions()
        ui = instruction.Instructions(experimental_models=True)
        try:
            self.assertEqual(normal.selected_model(), video_backends.DEFAULT_BACKEND)
            self.assertEqual(ui.selected_model(), video_backends.DEFAULT_BACKEND)
            ui.model_choice.setCurrentIndex(ui.model_choice.findData(MINIMAX_H3_TEXT))
            ui.use_native_ai(None)
            ui.reference = "old.png"
            ui.prompt.setPlainText("a bird sings")
            self.assertTrue(ui.run_button.isEnabled())
            self.assertTrue(ui.pick_reference.isHidden())
            self.assertEqual(ui.reference, "old.png")
            sent = []
            ui.requested.connect(sent.append)
            with patch.object(QFileDialog, "getSaveFileName", return_value=("out.mp4","")):
                ui.choose_output()
            self.assertEqual([(q.model_id,q.image_video,q.source) for q in sent],[(MINIMAX_H3_TEXT,False,None)])
        finally:
            normal.close()
            ui.close()
            app.processEvents()
