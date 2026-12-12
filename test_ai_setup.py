"""A model-free or failed probe must never create a standalone-ready receipt."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
import unittest

from moviemaker import ai_setup as m
from moviemaker.comfy_video import VideoEngineError


class SetupTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.plan = m.Setup(root, root / "models",
                            m.Device("test GPU", "580.01",
                                     "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", 8192, 7990))
        self.approval = {"confirmed_asset_id": m.archives.ASSET_ID, "confirmed_model_revision": m.models.REVISION}

    def test_no_confirmation_or_insufficient_disk_cannot_download(self):
        with mock.patch.object(m, "inspect_setup", return_value=self.plan) as inspect, \
                mock.patch.object(m.archives, "download_runtime_archive") as fetch, \
                mock.patch.object(m, "_need_space", side_effect=m.SetupError("not enough disk")):
            with self.assertRaises(m.SetupError):
                m.setup_and_check(confirmed_asset_id=0, confirmed_model_revision="bad")
            inspect.assert_not_called()
            with self.assertRaises(m.SetupError):
                m.setup_and_check(**self.approval)
            fetch.assert_not_called()

    def test_known_fat_model_destination_stops_before_any_download(self):
        with mock.patch.object(m, "inspect_setup", return_value=self.plan), \
                mock.patch.object(m.models, "_windows_volume_format", return_value="FAT32"), \
                mock.patch.object(m.archives, "download_runtime_archive") as runtime_fetch, \
                mock.patch.object(m.models, "download_video_files") as model_fetch, \
                mock.patch.object(m.extractor, "obtain") as extractor_fetch:
            with self.assertRaisesRegex(m.SetupError, "FAT32"):
                m.setup_and_check(**self.approval)
            runtime_fetch.assert_not_called()
            model_fetch.assert_not_called()
            extractor_fetch.assert_not_called()
            self.assertFalse(self.plan.cache.exists())

    def test_inference_failure_does_not_create_a_readiness_receipt(self):
        with mock.patch.object(m, "inspect_setup", return_value=self.plan), \
                mock.patch.object(m, "_need_space"), \
                mock.patch.object(m.archives, "download_runtime_archive"), \
                mock.patch.object(m.models, "download_video_files"), \
                mock.patch.object(m.extractor, "obtain"), \
                mock.patch.object(m, "install_runtime"), \
                mock.patch.object(m, "standalone_text_video", side_effect=VideoEngineError("test rejected")):
            with self.assertRaises(VideoEngineError):
                m.setup_and_check(**self.approval)
        self.assertFalse(m._readiness_path(self.plan).exists())

    def test_missing_result_does_not_create_receipt_even_when_worker_returns(self):
        with mock.patch.object(m, "inspect_setup", return_value=self.plan), \
                mock.patch.object(m, "_need_space"), \
                mock.patch.object(m.archives, "download_runtime_archive"), \
                mock.patch.object(m.models, "download_video_files"), \
                mock.patch.object(m.extractor, "obtain"), \
                mock.patch.object(m, "install_runtime"), \
                mock.patch.object(m, "standalone_text_video") as worker:
            with self.assertRaisesRegex(m.SetupError, "作られなかった"):
                m.setup_and_check(**self.approval)
            self.assertEqual(worker.call_args.kwargs["cuda_uuid"], self.plan.device.uuid)
            for key, value in m.NATIVE_VIDEO_PROFILE.items():
                self.assertEqual(worker.call_args.kwargs[key], value)
            self.assertEqual(m._record_key(self.plan)["generation"], dict(m.NATIVE_VIDEO_PROFILE))
        self.assertFalse(m._readiness_path(self.plan).exists())


    def test_readiness_keeps_validated_gpu_when_free_memory_ranking_changes(self):
        from types import SimpleNamespace
        import hashlib
        import json
        import subprocess

        # Both cards remain eligible; only which one has more free memory changes.
        recorded = self.plan.device
        competing_uuid = "GPU-11111111-2222-3333-4444-555555555555"
        options = {"local_app_data": self.plan.local_app_data, "cache": self.plan.cache}
        artifact = m.models.ModelFile("fixture.safetensors", 4, hashlib.sha256(b"test").hexdigest())
        weights = m.models.snapshot_root(self.plan.cache) / artifact.path
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"test")
        receipt = m._readiness_path(self.plan)
        receipt.parent.mkdir(parents=True)

        def scan(free, driver=recorded.driver):
            return subprocess.CompletedProcess([], 0, stdout=(
                f"{recorded.name}, {driver}, {recorded.uuid}, {recorded.memory_mib}, {free}\n"
                f"other GPU, 580.01, {competing_uuid}, 12288, 11000\n"
            ))

        with mock.patch.object(m, "os", SimpleNamespace(name="nt")), \
                mock.patch.object(m.platform, "machine", return_value="AMD64"), \
                mock.patch.object(m, "_driver_tool", return_value="nvidia-smi"), \
                mock.patch.object(m.subprocess, "run", return_value=scan(7500)) as query, \
                mock.patch.object(m.runtime, "_verified_runtime"), \
                mock.patch.object(m.models, "FILES", (artifact,)):
            self.assertEqual(m.inspect_setup(**options).device.uuid, competing_uuid)
            key = m._record_key(self.plan)
            receipt.write_text(json.dumps(key), encoding="utf-8")
            self.assertEqual(m.inspect_setup(**options).device.uuid, recorded.uuid)
            self.assertEqual(m.checked_setup(**options).device.uuid, recorded.uuid)
            with self.subTest("insufficient free memory"):
                query.return_value = scan(7199)
                self.assertEqual(m.inspect_setup(**options).device.uuid, competing_uuid)
                with self.assertRaisesRegex(m.SetupError, "動作確認"):
                    m.checked_setup(**options)
            with self.subTest("updated driver"):
                query.return_value = scan(7500, driver="581.02")
                with self.assertRaisesRegex(m.SetupError, "動作確認"):
                    m.checked_setup(**options)
            with self.subTest("changed generation profile"):
                query.return_value = scan(7500)
                receipt.write_text(json.dumps({**key, "generation": {}}), encoding="utf-8")
                with self.assertRaisesRegex(m.SetupError, "動作確認"):
                    m.checked_setup(**options)

    def test_a_previous_receipt_cannot_claim_a_missing_model_is_usable(self):
        import json
        receipt = m._readiness_path(self.plan)
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps(m._record_key(self.plan)), encoding="utf-8")
        with mock.patch.object(m.runtime, "_verified_runtime"):
            with self.assertRaisesRegex(m.SetupError, "動画モデル"):
                m.validate_setup(self.plan)


class NativeRequestRoutingTest(unittest.TestCase):
    def test_no_receipt_is_not_silently_replaced_by_simplified_video(self):
        try:
            from moviemaker.instruction import InstructionJob, Request
        except ModuleNotFoundError as exc:
            if exc.name == "PySide6":
                self.skipTest("Qt required")
            raise
        with TemporaryDirectory() as tmp:
            destination = Path(tmp) / "existing.mp4"
            destination.write_bytes(b"keep this")
            job = InstructionJob(Request("make actual AI video", None, 2, 12,
                                         str(destination), native_video=True), None)
            results = []
            job.outcome.connect(lambda *args: results.append(args))
            with mock.patch("moviemaker.instruction.checked_setup",
                            side_effect=m.SetupError("本物のAIの準備ができていません")), \
                    mock.patch("moviemaker.instruction.make_animation") as fake, \
                    mock.patch("moviemaker.instruction.standalone_text_video") as actual:
                job.run()
            fake.assert_not_called()
            actual.assert_not_called()
            self.assertEqual(results, [("", "本物のAIの準備ができていません", False)])
            self.assertEqual(destination.read_bytes(), b"keep this")


    def test_text_generation_and_first_run_share_the_same_render_profile(self):
        from moviemaker.instruction import InstructionJob, Request
        from types import SimpleNamespace
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = InstructionJob(Request("固定カメラ", None, 2, 12,
                                         str(root / "result.mp4"), native_video=True), None)
            settings = SimpleNamespace(local_app_data=root, cache=root / "cache",
                                       device=SimpleNamespace(uuid="GPU-fixture"))
            with mock.patch("moviemaker.instruction.checked_setup", return_value=settings), \
                    mock.patch("moviemaker.instruction.standalone_text_video",
                               side_effect=VideoEngineError("fixture stopped before output")) as generation:
                job.run()
            for key, value in m.NATIVE_VIDEO_PROFILE.items():
                self.assertEqual(generation.call_args.kwargs[key], value)
            self.assertFalse((root / "result.mp4").exists())


class SetupViewTest(unittest.TestCase):
    def test_dialog_starts_with_no_install_and_explicit_consent_is_required(self):
        try:
            from PySide6.QtWidgets import QApplication
            from moviemaker.ai_setup_view import AiSetupView
        except ModuleNotFoundError as exc:
            if exc.name == "PySide6":
                self.skipTest("Qt required")
            raise
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        widget = AiSetupView(None)
        self.addCleanup(widget.close)
        with mock.patch("moviemaker.ai_setup_view.Provision") as worker:
            widget.start_install()
            worker.assert_not_called()
            self.assertFalse(widget.install.isEnabled())
            self.assertFalse(widget.consent.isChecked())
        self.assertIsNotNone(app)
