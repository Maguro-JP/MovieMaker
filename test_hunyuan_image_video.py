import unittest
from unittest.mock import patch

from moviemaker import comfy_video as worker, video_backends as b
from moviemaker.frames import Frame
from moviemaker.i2v_probe import image_conditioning_plan


class HunyuanImageTest(unittest.TestCase):
    def test_original_pixels_and_native_i2v_graph(self):
        w, h = 277, 213
        source = Frame(w, h, bytes((i * 29) % 251 for i in range(w*h*3)))
        canvas, graph = image_conditioning_plan("walk", source, model_id=b.HUNYUAN_I2V)
        self.assertEqual((canvas.width, canvas.height), (288, 224))
        # locate original within centered edge padding, byte for byte
        x = (canvas.width-w)//2
        y = (canvas.height-h)//2
        original = b"".join(canvas.data[((y+i)*canvas.width+x)*3:((y+i)*canvas.width+x+w)*3] for i in range(h))
        self.assertEqual(original, source.data)
        self.assertEqual(graph["7"]["class_type"], "HunyuanVideo15ImageToVideo")
        self.assertEqual(graph["7"]["inputs"]["start_image"], ["11",0])
        self.assertEqual(graph["8"]["inputs"]["latent_image"], ["7",2])
        self.assertEqual(graph["8"]["inputs"]["cfg"], 1.0)
        self.assertEqual(graph["8"]["inputs"]["steps"], 12)
        self.assertEqual(graph["13"]["class_type"], "CLIPVisionLoader")

    def test_dispatch_rejects_wrong_modes_and_selects_artifacts(self):
        with patch.object(worker, "_standalone_video") as runner:
            worker.standalone_image_video("walk", Frame(2,2,b"\x20"*12), "a.mp4", model_id=b.HUNYUAN_I2V)
            self.assertIs(runner.call_args.kwargs["manifest"], b.BACKENDS[b.HUNYUAN_I2V])
            with self.assertRaises(worker.VideoEngineError):
                worker.standalone_text_video("walk", "n.mp4", model_id=b.HUNYUAN_I2V)
            with self.assertRaises(worker.VideoEngineError):
                worker.standalone_image_video("walk", Frame(2,2,b"\x20"*12), "n.mp4", model_id=b.HUNYUAN_T2V)
            self.assertEqual(runner.call_count,1)

    def test_manifest_has_only_needed_weights(self):
        t2v, i2v = (b.BACKENDS[key] for key in (b.HUNYUAN_T2V,b.HUNYUAN_I2V))
        names = lambda m: {file.path for file in m.files}
        self.assertEqual(t2v.repository,i2v.repository)
        self.assertEqual(t2v.revision,i2v.revision)
        self.assertEqual(len(names(t2v) & names(i2v)),3)
        self.assertEqual(len(names(t2v) - names(i2v)),1)
        self.assertEqual(len(names(i2v) - names(t2v)),2)

    def test_selected_first_run_records_only_image_probe(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from moviemaker import ai_setup

        key = b.HUNYUAN_I2V
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plan = ai_setup.Setup(root / "local", root / "cache",
                                  ai_setup.Device("GPU", "driver", "uuid", 24000, 20000), key)
            receipt = ai_setup._readiness_path(plan)
            receipt.parent.mkdir(parents=True)
            self.assertTrue(receipt.is_absolute())
            with (patch.object(ai_setup, "inspect_setup", return_value=plan),
                  patch.object(ai_setup, "_need_space"),
                  patch.object(ai_setup, "_runtime_already_installed", return_value=True),
                  patch.object(ai_setup.models, "download_video_files") as download,
                  patch.object(ai_setup, "standalone_image_video") as image,
                  patch.object(ai_setup, "standalone_text_video") as text):
                options = dict(confirmed_asset_id=ai_setup.archives.ASSET_ID,
                               confirmed_model_revision=b.BACKENDS[key].revision, model_id=key)
                with self.assertRaises(ai_setup.SetupError):
                    ai_setup.setup_and_check(**options)
                self.assertFalse(receipt.exists())
                # Stand-in for the already-verified result from the engine, not real inference.
                image.side_effect = lambda prompt, source, output, **kwargs: output.write_bytes(b"simulated")
                ai_setup.setup_and_check(**options)
            self.assertIs(download.call_args.kwargs["manifest"], b.BACKENDS[key])
            self.assertIsInstance(image.call_args.args[1], Frame)
            self.assertEqual(image.call_args.kwargs["model_id"], key)
            self.assertEqual(image.call_count, 2)
            text.assert_not_called()
            self.assertEqual(receipt.name, f"moviemaker-first-run-{key}.json")
            record = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(record["probe"], key)
            self.assertEqual(record["generation"]["steps"], 12)
            self.assertEqual(list(receipt.parent.glob("moviemaker-first-run*.json")), [receipt])

    def test_qt_image_model_requires_source_and_emits_selected_backend(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from PySide6.QtWidgets import QApplication, QFileDialog
        except ImportError:
            self.skipTest("PySide6 unavailable")
        from moviemaker.instruction import Instructions
        app = QApplication.instance() or QApplication([])
        ui = Instructions(experimental_models=True)
        try:
            ui.model_choice.setCurrentIndex(ui.model_choice.findData(b.HUNYUAN_I2V))
            ui.use_native_ai(None)
            ui.prompt.setPlainText("walk slowly")
            self.assertFalse(ui.run_button.isEnabled())
            ui.reference = "source.png"
            ui.update_ready()
            self.assertTrue(ui.run_button.isEnabled())
            got = []
            ui.requested.connect(got.append)
            with patch.object(QFileDialog, "getSaveFileName", return_value=("out.mp4", "")):
                ui.choose_output()
            self.assertEqual(len(got), 1)
            self.assertTrue(got[0].image_video)
            self.assertEqual(got[0].source, "source.png")
            self.assertEqual(got[0].model_id, b.HUNYUAN_I2V)
        finally:
            ui.close()
            app.processEvents()
