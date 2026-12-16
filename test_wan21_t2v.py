"""Wan2.1 local experimental T2V routing, not a GPU test."""
from contextlib import nullcontext
from io import BytesIO
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QFileDialog

from moviemaker import ai_setup, comfy_video, instruction, video_backends as backends
from moviemaker import video_model_store as store

W21 = backends.WAN21_T2V


class Wan21LocalT2VTest(unittest.TestCase):
    def test_exact_public_model_assets_and_official_text_graph(self):
        self.assertEqual(sum(f.size for f in store.WAN21_MANIFEST.files),9_828_025_775)
        self.assertEqual(store.WAN21_MANIFEST.files[1],store.WAN_MANIFEST.files[1])
        self.assertNotEqual(store.WAN21_MANIFEST.files[0],store.WAN_MANIFEST.files[0])
        self.assertNotEqual(store.WAN21_MANIFEST.files[2],store.WAN_MANIFEST.files[2])
        self.assertIn(W21,backends.TEXT_BACKENDS)
        self.assertNotIn(W21,backends.IMAGE_BACKENDS)
        g = backends.text_graph(W21,"walk")
        self.assertEqual(g["1"]["inputs"]["unet_name"],"wan2.1_t2v_1.3B_fp16.safetensors")
        self.assertEqual(g["3"]["inputs"]["vae_name"],"wan_2.1_vae.safetensors")
        self.assertEqual(g["2"]["inputs"]["type"],"wan")
        self.assertEqual(g["7"]["class_type"],"EmptyHunyuanLatentVideo")
        self.assertEqual(g["7"]["inputs"],dict(width=832,height=480,length=33,batch_size=1))
        self.assertNotIn("LoadImage", [node["class_type"] for node in g.values()])
        self.assertEqual(g["8"]["inputs"]["steps"],30)
        self.assertEqual(g["8"]["inputs"]["cfg"],6)
        self.assertEqual(g["8"]["inputs"]["sampler_name"],"uni_pc")
        self.assertEqual(g["8"]["inputs"]["scheduler"],"simple")
        self.assertEqual(g["4"]["inputs"]["shift"],8)
        self.assertEqual(g["10"]["inputs"]["fps"],16)
        self.assertEqual(g[comfy_video.OUTPUT_NODE]["inputs"]["format.codec"],"h264")
        with self.assertRaises(ValueError):
            backends.text_graph(W21,"walk",frames=81)

    def test_download_requires_exact_consent_and_only_verified_encoder_reuses(self):
        correct = store.WAN21_MANIFEST.revision
        artifact = store.WAN21_MANIFEST.files[1]
        root = Path.cwd()
        with patch.object(store, "_install") as install:
            with self.assertRaises(store.ModelStoreError):
                store.download_video_files(confirmed_revision=store.WAN_MANIFEST.revision,
                                           cache=root,manifest=store.WAN21_MANIFEST)
            install.assert_not_called()
            store.download_video_files(confirmed_revision=correct,cache=root,manifest=store.WAN21_MANIFEST)
            self.assertEqual(install.call_args.args[0],store.snapshot_root(root,manifest=store.WAN21_MANIFEST))
            self.assertEqual(install.call_args.args[1],store.WAN21_MANIFEST.files)
        with (patch.object(store, "_check", return_value=SimpleNamespace(status="verified")) as check,
              patch.object(store, "_location",return_value=SimpleNamespace(open=lambda mode: BytesIO(b"verified"))),
              patch.object(store, "_request_stream",return_value=BytesIO(b"official")) as request):
            self.assertEqual(store._wan21_stream(artifact,cache=root,cancel=None).read(),b"verified")
            check.assert_called_once_with(store.snapshot_root(root),artifact,None)
            request.assert_not_called()
            for different in (store.WAN21_MANIFEST.files[0],store.WAN21_MANIFEST.files[2]):
                request.return_value = BytesIO(b"official")
                self.assertEqual(store._wan21_stream(different,cache=root,cancel=None).read(),b"official")
                request.assert_called_with(different,manifest=store.WAN21_MANIFEST)
            check.return_value.status="invalid"
            request.return_value=BytesIO(b"official")
            self.assertEqual(store._wan21_stream(artifact,cache=root,cancel=None).read(),b"official")
            check.side_effect=store.ModelDownloadCancelled("cancelled")
            with self.assertRaises(store.ModelDownloadCancelled):
                store._wan21_stream(artifact,cache=root,cancel=None)

    def test_local_text_worker_decodes_exact_profile_before_publish(self):
        root = Path.cwd()
        with (patch.object(comfy_video.managed_runtime, "_verified_runtime"),
              patch.object(comfy_video, "verify_video_files", return_value=[SimpleNamespace(status="verified")]) as verify_files,
              patch("tempfile.TemporaryDirectory",return_value=nullcontext(str(root))),
              patch.object(comfy_video, "owned_engine", return_value=nullcontext(object())),
              patch.object(comfy_video, "_stage_condition") as stage,
              patch.object(comfy_video, "request_video",return_value=root/"result.mp4"),
              patch.object(comfy_video, "verify_changing_video") as verify,
              patch("moviemaker.atomic_output.atomic_output") as publish):
            comfy_video.standalone_text_video("walk",root/"out.mp4",model_id=W21,
                                             local_app_data=root,cache=root)
            stage.assert_not_called()
            self.assertIs(verify_files.call_args.kwargs["manifest"],store.WAN21_MANIFEST)
            verify.assert_called_once_with(root/"result.mp4",33,expected_size=(832,480),expected_fps=16)
            publish.assert_called_once()
            publish.reset_mock()
            with self.assertRaises(comfy_video.VideoEngineError):
                comfy_video.standalone_image_video("walk",None,root/"out.mp4",model_id=W21)
            verify.side_effect = comfy_video.VideoEngineError("bad movie")
            with self.assertRaises(comfy_video.VideoEngineError):
                comfy_video.standalone_text_video("walk",root/"out.mp4",model_id=W21,
                                                 local_app_data=root,cache=root)
            publish.assert_not_called()

    def test_first_run_uses_distinct_wan21_receipt_no_other_backend(self):
        root = Path.cwd()
        gpu = ai_setup.Device("GPU","driver","uuid",24000,20000)
        plan = ai_setup.Setup(root,root/"cache",gpu,W21)
        with (patch.object(ai_setup,"inspect_setup",return_value=plan),
              patch.object(ai_setup,"_need_space"),
              patch.object(ai_setup,"_runtime_already_installed",return_value=True),
              patch.object(ai_setup.models,"download_video_files") as download,
              patch.object(ai_setup.tempfile,"TemporaryDirectory",return_value=nullcontext(str(root))),
              patch.object(Path,"is_file",return_value=True),
              patch.object(ai_setup,"standalone_text_video") as text,
              patch.object(ai_setup,"standalone_image_video") as image,
              patch.object(ai_setup,"atomic_output") as receipt):
            ai_setup.setup_and_check(confirmed_asset_id=ai_setup.archives.ASSET_ID,
                                     confirmed_model_revision=store.WAN21_MANIFEST.revision,model_id=W21)
        self.assertIs(download.call_args.kwargs["manifest"],store.WAN21_MANIFEST)
        self.assertEqual(text.call_args.kwargs["model_id"],W21)
        self.assertEqual(text.call_args.kwargs["steps"],30)
        image.assert_not_called()
        self.assertEqual(receipt.call_args.args[0].name,f"moviemaker-first-run-{W21}.json")

    def test_real_qt_experimental_selection_and_download_route_no_image(self):
        app = QApplication.instance() or QApplication([])
        default, ui = instruction.Instructions(), instruction.Instructions(experimental_models=True)
        try:
            self.assertEqual(default.selected_model(),backends.DEFAULT_BACKEND)
            self.assertEqual(ui.selected_model(),backends.DEFAULT_BACKEND)
            ui.model_choice.setCurrentIndex(ui.model_choice.findData(W21))
            with patch.object(instruction,"ModelDownloadView") as dialog:
                ui.open_selected_download()
                dialog.assert_called_once_with(ui,model_id=W21)
                dialog.return_value.exec.assert_called_once()
            ui.use_native_ai(None)
            ui.reference = "old.png"
            ui.prompt.setPlainText("歩く")
            self.assertTrue(ui.run_button.isEnabled())
            self.assertTrue(ui.pick_reference.isHidden())
            sent = []
            ui.requested.connect(sent.append)
            with patch.object(QFileDialog,"getSaveFileName",return_value=("out.mp4","")):
                ui.choose_output()
            self.assertEqual([(r.model_id,r.image_video,r.source) for r in sent],[(W21,False,None)])
        finally:
            default.close()
            ui.close()
            app.processEvents()

    def test_real_cache_copy_is_hashed_again_and_tampered_cache_uses_official(self):
        import hashlib
        from tempfile import TemporaryDirectory

        def entry(original, data):
            return store.ModelFile(original.path,len(data),hashlib.sha256(data).hexdigest())

        both = b"shared verified UMT5 fixture"
        native = (b"1.3B fixture",both,b"Wan1 VAE fixture")
        source_files = store.WAN_MANIFEST.files
        source = store.ModelManifest(store.WAN_MANIFEST.repository,store.WAN_MANIFEST.revision,
                                     (source_files[0],entry(source_files[1],both),source_files[2]))
        target_files = store.WAN21_MANIFEST.files
        target = store.ModelManifest(store.WAN21_MANIFEST.repository,store.WAN21_MANIFEST.revision,
                                      tuple(entry(f,data) for f,data in zip(target_files,native)))
        for valid in (True,False):
            with self.subTest(valid=valid), TemporaryDirectory() as folder:
                cache = Path(folder)
                root = store.snapshot_root(cache)
                cached = root / source_files[1].path
                cached.parent.mkdir(parents=True)
                existing = both if valid else b"X" + both[1:]
                cached.write_bytes(existing)
                def request(artifact, *, start=0, manifest):
                    self.assertIs(manifest,target)
                    return BytesIO(native[target.files.index(artifact)][start:])
                with (patch.object(store,"WAN_MANIFEST",source),
                      patch.object(store,"WAN21_MANIFEST",target),
                      patch.object(store,"_request_stream",side_effect=request) as net):
                    states = store.download_video_files(confirmed_revision=target.revision,cache=cache,
                                                        manifest=target)
                self.assertEqual([s.status for s in states],["verified"]*3)
                self.assertEqual(states[1].path.read_bytes(),both)
                self.assertEqual(cached.read_bytes(),existing)
                self.assertEqual([c.args[0] for c in net.call_args_list],
                                 [target.files[0],target.files[2]] if valid else list(target.files))
