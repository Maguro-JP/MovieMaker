from collections import namedtuple
from dataclasses import replace
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QEventLoop, QSettings, QTimer, Qt
from PySide6.QtWidgets import QDialog
from moviemaker.desktop import Editor, create_application
from moviemaker import wan22_model_store, wan_i2v_model_store as ltx
from moviemaker import video_model_store
from moviemaker.local_video import configure
from moviemaker.model_catalog import ENTRIES
from moviemaker.model_catalog_view import ModelCatalogView
from moviemaker.model_download_view import ModelDownloadView


class WanCatalogTest(unittest.TestCase):
    def test_official_manifest_capacity_refuses_before_download(self):
        DiskUsage = namedtuple("DiskUsage", "total used free")
        with TemporaryDirectory() as d, patch.object(wan22_model_store.store, "_request_stream") as fetch:
            with patch.object(wan22_model_store.store.shutil, "disk_usage",
                              return_value=DiskUsage(wan22_model_store.TOTAL_BYTES, 1, wan22_model_store.TOTAL_BYTES-1)):
                with self.assertRaisesRegex(wan22_model_store.store.ModelStoreError, f"{wan22_model_store.TOTAL_BYTES:,}"):
                    wan22_model_store.download(cache=d, confirmed_revision=wan22_model_store.REVISION)
            with patch.object(wan22_model_store.store, "_windows_volume_format", return_value="FAT32"):
                with self.assertRaisesRegex(wan22_model_store.store.ModelStoreError, "4 GB"):
                    wan22_model_store.download(cache=d, confirmed_revision=wan22_model_store.REVISION)
            fetch.assert_not_called()
            self.assertEqual(list(Path(d).iterdir()), [])


    def test_editor_catalog_click_download_verify_select(self):
        cmd = [sys.executable, '-u', '-c',
               'from test_wan22_catalog import WanCatalogTest; '
               'WanCatalogTest()._exercise_editor_catalog()']
        try:
            completed = subprocess.run(cmd, capture_output=True, timeout=30,
                                       text=True, encoding='utf-8', errors='replace',
                                       env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'})
        except subprocess.TimeoutExpired as exc:
            self.fail(f'Catalog fixture exceeded 30s. Last steps: {exc.stdout!r}; {exc.stderr!r}')
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def _exercise_editor_catalog(self):
        app = create_application()
        payload = {f.path: f.path.encode() for f in ltx._FILES}
        sums = {hashlib.sha256(b).hexdigest(): b for b in payload.values()}
        files = tuple(replace(f, size=len(payload[f.path]), sha256=hashlib.sha256(payload[f.path]).hexdigest()) for f in ltx._FILES)
        count = len(files)

        def wait(view, stage):
            job = view.worker
            self.assertIsNotNone(job, f"{stage}: worker did not start")
            loop = QEventLoop()
            clock = QTimer()
            clock.setSingleShot(True)
            clock.timeout.connect(loop.quit)
            job.finished.connect(loop.quit, Qt.ConnectionType.QueuedConnection)
            clock.start(6000)
            loop.exec()
            clock.stop()
            if view.worker is not None:
                self.fail(
                    f"{stage}: worker did not finish; running={job.isRunning()} "
                    f"completed={job.isFinished()} opened={fetch.call_count}, "
                    f"published={sum((root / f.path).is_file() for f in files)}, "
                    f"message={view.message.text()!r}"
                )

        # Use real staging, hashing, and exclusive file publication. Disk-flush
        # latency on a hosted VM is not part of this synthetic UI assertion.
        with TemporaryDirectory() as d, patch.object(ltx,"_FILES",files), patch.object(
            ltx,"_FULL_FILES",files), patch.object(
            video_model_store,"_request_stream",side_effect=lambda f,**kw: io.BytesIO(sums[f.sha256])
        ) as fetch, patch("moviemaker.model_download_view.shared_hub_dir",return_value=d), patch.object(
            video_model_store.os, "fsync", return_value=None
        ):
            settings=QSettings(str(Path(d)/"local.ini"),QSettings.IniFormat)
            editor=Editor(settings)
            original=editor.video_backend()
            errors=[]
            root=ltx.snapshot_root(d)
            def operate_dialog(view):
                print("download dialog opened", flush=True)
                try:
                    self.assertIsInstance(view, ModelDownloadView)
                    self.assertFalse(view.download.isEnabled())
                    view.select.click()
                    wait(view, "missing snapshot check")
                    self.assertIn("揃っていません",view.message.text())
                    fetch.assert_not_called()
                    print("selected incomplete snapshot; starting simulated downloads", flush=True)
                    view.consent.setChecked(True)
                    view.download.click()
                    wait(view, "simulated download")
                    self.assertIn(f"{count}点を照合済み",view.message.text())
                    self.assertEqual(fetch.call_count,count)
                    self.assertEqual({(call.kwargs["repository"], call.kwargs["revision"]) for call in fetch.call_args_list},
                                     {item.source for item in files})
                    self.assertEqual(editor.video_backend(),original)
                    for path,data in payload.items():
                        self.assertEqual((root/path).read_bytes(),data)
                    bad=root/"text_encoder/model-00003-of-00003.safetensors"
                    bad.write_bytes(b"bad")
                    view.select.click()
                    wait(view, "corrupt snapshot check")
                    self.assertIn("揃っていません",view.message.text())
                    self.assertEqual(editor.video_backend(),original)
                    bad.write_bytes(payload[bad.relative_to(root).as_posix()])
                    view.select.click()
                    wait(view, "verified selection")
                    self.assertEqual(fetch.call_count,count)
                except BaseException as exc:
                    errors.append(exc)
                    if view.worker is not None:
                        view.worker.cancel.set()
                        view.worker.wait(1000)
                    QDialog.done(view, QDialog.DialogCode.Rejected)
            def operate_catalog(catalog):
                print("catalog dialog opened", flush=True)
                try:
                    self.assertIsInstance(catalog,ModelCatalogView)
                    catalog.entries.setCurrentRow(next(i for i,e in enumerate(ENTRIES) if e.model_id=="wan22-i2v-a14b"))
                    self.assertTrue(catalog.download.isEnabled())
                    self.assertIn("資料絵から", catalog.details.text())
                    self.assertNotIn("テキスト", catalog.entries.currentItem().text())
                    catalog.download.click()
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    if isinstance(catalog,ModelCatalogView):
                        catalog.accept()
            class FixtureDownloadView(ModelDownloadView):
                def exec(self):
                    QTimer.singleShot(0, lambda: operate_dialog(self))
                    return super().exec()

            class FixtureCatalogView(ModelCatalogView):
                def exec(self):
                    QTimer.singleShot(0, lambda: operate_catalog(self))
                    return super().exec()

            with patch("moviemaker.desktop.ModelCatalogView", FixtureCatalogView), patch(
                "moviemaker.model_catalog_view.ModelDownloadView", FixtureDownloadView
            ):
                editor.model_catalog_action.trigger()
            print("catalog and download dialogs exited", flush=True)
            if errors:
                raise errors[0]
            self.assertEqual(editor.video_backend(),("wan14i",str(root)))
            reopened=Editor(settings)
            with patch.object(reopened,"start_instruction") as run:
                reopened.sample_idle()
            request=run.call_args.args[0]
            self.assertTrue(request.anchor)
            self.assertEqual(request.model_profile,"wan22-i2v-a14b")
            with patch.object(reopened,"start_instruction") as run:
                reopened.chat.input.setPlainText("1秒。手を振る。")
                reopened.chat.send()
            standard=run.call_args.args[0]
            self.assertFalse(standard.anchor)
            self.assertEqual(standard.model_profile,"wan22-i2v-a14b")
            final_shard = "text_encoder/model-00003-of-00003.safetensors"
            target = root / final_shard
            target.unlink()
            with self.assertRaisesRegex(ValueError, "model-00003"):
                configure(vars(standard), {})
            target.write_bytes(b"!")
            with self.assertRaisesRegex(ValueError, "model-00003"):
                configure(vars(standard), {})
            target.write_bytes(payload[final_shard])
            env = {}
            configure(vars(standard), env)
            self.assertEqual(env, {"MOVIEMAKER_WAN14_PICTURE": str(root), "HF_HUB_OFFLINE": "1"})
            self.assertEqual(fetch.call_count,count)
            for picked in (root, root / ".." / root.name):
                with patch("moviemaker.desktop.QFileDialog.getExistingDirectory", return_value=str(picked)):
                    reopened.change_weights()
                self.assertEqual(reopened.video_backend(),("wan14i",str(root)))
                with patch.object(reopened,"start_instruction") as run:
                    reopened.retry_video()
                new = run.call_args.args[0]
                self.assertEqual(new.model_profile,"wan22-i2v-a14b")
                target.unlink()
                with self.assertRaisesRegex(ValueError,"model-0000"):
                    configure(vars(new),{})
                target.write_bytes(payload[final_shard])
                self.assertEqual(fetch.call_count,len(files))
            restored=Editor(settings)
            self.assertEqual(restored.video_backend(),("wan14i",str(root)))
            self.assertEqual(restored._model_profile("wan14i",str(root)),"wan22-i2v-a14b")
            restored.close()
            manual_root = root.parent.parent / "manual-fixture" / root.parent.name / "own"  # 中身が見本なので、種類は置き場の名前から分かる
            shutil.copytree(root,manual_root)
            self.assertTrue(reopened._select_native_video_folder(manual_root))
            with patch.object(reopened,"start_instruction") as run:
                reopened.retry_video()
            manual = run.call_args.args[0]
            self.assertEqual(manual.model_profile,"")
            env = {}
            configure(vars(manual), env)
            self.assertEqual(env, {"MOVIEMAKER_WAN14_PICTURE": str(manual_root)})
            env={}
            configure(vars(request),env)
            self.assertEqual(env,{"MOVIEMAKER_WAN14_PICTURE":str(root), "HF_HUB_OFFLINE": "1"})
            reopened.close()
            editor.close()

    def test_worker_uses_installed_path_without_remote_model_lookup(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from moviemaker import wan_idle
        with TemporaryDirectory() as d:
            Path(d, "model_index.json").touch()
            vae = Mock()
            pipeline = Mock()
            pipe = pipeline.from_pretrained.return_value
            torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                                                       is_bf16_supported=lambda: True),
                                    float32=object(), bfloat16=object())
            diffusers = SimpleNamespace(AutoencoderKLWan=vae, WanImageToVideoPipeline=pipeline)
            with patch.dict(sys.modules, {"torch": torch, "diffusers": diffusers}), patch.dict(
                os.environ, {"MOVIEMAKER_WAN22": d, "HF_HUB_OFFLINE": "1"}
            ), patch.object(wan_idle, "condition", return_value="prepared"), patch.object(
                wan_idle, "sample", return_value=["synthetic"]
            ):
                result = wan_idle.infer({"prompt": "wave", "size": (64,64), "count": 25,
                                         "seed": 42}, None, lambda *a: None, lambda s:s)
            self.assertEqual(result, ["synthetic"])
            for loader in (vae, pipeline):
                args, kwargs = loader.from_pretrained.call_args
                self.assertEqual(args, (d,))
                self.assertTrue(kwargs["local_files_only"])
                self.assertNotIn("revision", kwargs)
