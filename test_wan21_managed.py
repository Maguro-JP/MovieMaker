import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from moviemaker import generate_ai, local_video, wan21_model_store as store


class Wan21ManagedTests(unittest.TestCase):
    def test_manifest_roles_and_total(self):
        self.assertEqual(len(store._FILES), 19)
        self.assertEqual(store.TOTAL_BYTES, 28_928_887_859)
        self.assertEqual(len([a for a in store._FILES if a.path.endswith(".safetensors")]), 8)
        self.assertTrue(all(len(a.sha256) == 64 for a in store._FILES))

    def test_no_download_for_unconfirmed_revision(self):
        with patch.object(store.store, "_install") as download:
            with self.assertRaises(store.store.ModelStoreError):
                store.download(confirmed_revision="other")
            download.assert_not_called()

    def test_configure_and_cancel_before_worker_if_shard_disappears(self):
        with TemporaryDirectory() as temp:
            root = store.snapshot_root(temp)
            payload = {"model_index.json": json.dumps({"_class_name":"WanPipeline"}).encode(),
                       "transformer/config.json": json.dumps(
                           {"_class_name":"WanTransformer3DModel","in_channels":16}).encode()}
            parts = [store._Artifact(a.path, len(data := payload.get(a.path, b"test")),
                                    hashlib.sha256(data).hexdigest()) for a in store._FILES]
            for item in parts:
                p=root/item.path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(payload.get(item.path, b"test"))
            managed = {"engine":"wan", "model_path":str(root), "model_profile":"wan21-diffusers"}
            with patch.object(store, "_FILES", parts):
                self.assertEqual(store.verified_root(temp), root)
                env={}
                local_video.configure(managed, env)
                self.assertEqual(env, {"MOVIEMAKER_WAN":str(root), "HF_HUB_OFFLINE":"1",
                                       "MOVIEMAKER_WAN_LOCAL_ONLY":"1"})
                env={}
                local_video.configure(dict(managed,model_profile=""), env)
                self.assertEqual(env, {"MOVIEMAKER_WAN":str(root)})
                (root/"text_encoder/model-00005-of-00005.safetensors").unlink()
                with self.assertRaisesRegex(ValueError, "model-00005"):
                    local_video.configure(managed, {})

    def test_managed_t2v_loaders_both_use_only_local_snapshot(self):
        vae = Mock()
        pipeline = Mock()
        pipe = pipeline.from_pretrained.return_value
        pipe.return_value = SimpleNamespace(frames=[["one"]])
        torch = SimpleNamespace(float32=object(), bfloat16=object(),
                                Generator=lambda _:SimpleNamespace(manual_seed=lambda _:object()))
        with TemporaryDirectory() as temp, patch.dict(sys.modules, {
            "torch":torch, "diffusers":SimpleNamespace(WanPipeline=pipeline, AutoencoderKLWan=vae)
        }), patch.dict(os.environ, {"MOVIEMAKER_WAN":temp,"MOVIEMAKER_WAN_LOCAL_ONLY":"1"},
                       clear=False), patch.object(generate_ai, "stage"):
            self.assertEqual(list(generate_ai.wan_frames("look left", (832,480), 1, 4)), ["one"])
            for loader in (vae,pipeline):
                args,kw = loader.from_pretrained.call_args
                self.assertEqual(args,(temp,))
                self.assertTrue(kw["local_files_only"])


class Wan21CatalogTests(unittest.TestCase):
    def test_real_catalog_download_select_and_send_without_artwork(self):
        import subprocess
        code = ("from test_wan21_managed import Wan21CatalogTests; "
                "Wan21CatalogTests()._exercise_catalog()")
        try:
            result = subprocess.run([sys.executable, "-u", "-c", code], capture_output=True,
                                    timeout=30, env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
        except subprocess.TimeoutExpired as exc:
            self.fail(f"Catalog fixture exceeded 30s. stdout={exc.stdout!r}; stderr={exc.stderr!r}")
        self.assertEqual(result.returncode, 0, f"{result.stdout!r}\n{result.stderr!r}")

    def _exercise_catalog(self):
        import io
        from PySide6.QtCore import QEventLoop, QSettings, Qt, QTimer
        from PySide6.QtWidgets import QApplication, QDialog
        from moviemaker.desktop import Editor
        from moviemaker.model_catalog import ENTRIES
        from moviemaker.model_catalog_view import ModelCatalogView
        from moviemaker.model_download_view import ModelDownloadView

        app = QApplication.instance() or QApplication([])
        config = {"model_index.json": {"_class_name":"WanPipeline"},
                  "transformer/config.json": {"_class_name":"WanTransformer3DModel","in_channels":16}}
        payload = {f.path: json.dumps(config[f.path]).encode() if f.path in config else b"fixture"
                   for f in store._FILES}
        files = [store._Artifact(p, len(data), hashlib.sha256(data).hexdigest())
                 for p, data in payload.items()]
        with TemporaryDirectory() as d, patch.object(store, "_FILES", files), patch.object(
            store.store, "_request_stream", side_effect=lambda item, **_: io.BytesIO(payload[item.path])
        ) as stream, patch("moviemaker.model_download_view.shared_hub_dir", return_value=d), patch.object(
            store.store.os, "fsync", return_value=None
        ):
            settings = QSettings(str(Path(d)/"settings.ini"), QSettings.IniFormat)
            editor = Editor(settings)
            errors = []
            root = store.snapshot_root(d)

            def wait(view, stage):
                print(stage, flush=True)
                job = view.worker
                if job is None:
                    return
                loop = QEventLoop()
                deadline = QTimer()
                deadline.setSingleShot(True)
                deadline.timeout.connect(loop.quit)
                job.finished.connect(loop.quit, Qt.ConnectionType.QueuedConnection)
                deadline.start(6000)
                loop.exec()
                deadline.stop()
                self.assertIsNone(view.worker, f"{stage}: {view.message.text()}")

            def act(view):
                try:
                    self.assertFalse(view.download.isEnabled())
                    self.assertIn("参照画像は不要", view.profile.description)
                    self.assertEqual(view.profile.revision, store.REVISION)
                    stream.assert_not_called()
                    view.select.click()
                    wait(view, "missing snapshot")
                    self.assertIn("揃っていません", view.message.text())
                    stream.assert_not_called()
                    view.consent.setChecked(True)
                    view.download.click()
                    wait(view, "19 simulated downloads")
                    self.assertEqual(stream.call_count, 19)
                    self.assertIn("19点を照合済み", view.message.text())
                    self.assertNotEqual(editor.video_backend(), ("wan", str(root)))
                    for call in stream.call_args_list:
                        self.assertEqual(call.kwargs["repository"], store.REPOSITORY)
                        self.assertEqual(call.kwargs["revision"], store.REVISION)
                    view.select.click()
                    wait(view, "verified selection")
                except BaseException as exc:
                    errors.append(exc)
                    if view.worker is not None:
                        view.worker.cancel.set()
                        if not view.worker.wait(1000):
                            # The subprocess has a hard timeout; do not destroy a running QThread.
                            return
                    QDialog.done(view, QDialog.DialogCode.Rejected)

            def choose(catalog):
                try:
                    catalog.entries.setCurrentRow(next(i for i,e in enumerate(ENTRIES)
                                                       if e.model_id=="wan21-diffusers"))
                    self.assertTrue(catalog.download.isEnabled())
                    catalog.download.click()
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    catalog.accept()

            class Download(ModelDownloadView):
                def exec(self):
                    QTimer.singleShot(0, lambda: act(self))
                    return super().exec()

            class Catalog(ModelCatalogView):
                def exec(self):
                    QTimer.singleShot(0, lambda: choose(self))
                    return super().exec()

            with patch("moviemaker.desktop.ModelCatalogView", Catalog), patch(
                "moviemaker.model_catalog_view.ModelDownloadView", Download
            ):
                editor.model_catalog_action.trigger()
            if errors:
                raise errors[0]
            self.assertEqual(editor.video_backend(), ("wan", str(root)))
            reopened = Editor(settings)
            self.assertEqual(reopened.video_backend(), ("wan", str(root)))
            alias = root / ".." / root.name
            with patch("moviemaker.desktop.QFileDialog.getExistingDirectory", return_value=str(alias)):
                reopened.change_weights()
            with patch.object(reopened, "start_instruction") as run:
                reopened.chat.input.setPlainText("2秒。手を振る。")
                reopened.chat.send()
            req = run.call_args.args[0]
            self.assertEqual(req.engine, "wan")
            self.assertFalse(req.reference)
            self.assertEqual(req.seconds, 2)
            self.assertEqual(req.model_profile, "wan21-diffusers")
            env = {}
            local_video.configure(vars(req), env)
            self.assertEqual(env, {"MOVIEMAKER_WAN": str(root), "HF_HUB_OFFLINE": "1",
                                   "MOVIEMAKER_WAN_LOCAL_ONLY": "1"})
            (root/"text_encoder/model-00005-of-00005.safetensors").unlink()
            with self.assertRaisesRegex(ValueError, "model-00005"):
                local_video.configure(vars(req), {})
            self.assertEqual(stream.call_count, 19)
            reopened.close()
            editor.close()


class Wan21TranslatorTests(unittest.TestCase):
    def test_missing_japanese_assets_fail_without_remote_fallback(self):
        download = Mock(side_effect=FileNotFoundError("not cached"))
        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=download)}), patch.dict(
            os.environ, {"MOVIEMAKER_WAN_LOCAL_ONLY": "1", "MOVIEMAKER_TRANSLATOR": ""}
        ):
            with self.assertRaisesRegex(ValueError, "翻訳モデルが見つかりません"):
                generate_ai.translate("手を振る")
            self.assertEqual(generate_ai.translate("wave slowly"), "wave slowly")
        self.assertEqual(download.call_count, 1)
        self.assertTrue(download.call_args.kwargs["local_files_only"])

    def test_cached_japanese_assets_resolve_both_repositories(self):
        with TemporaryDirectory() as d, patch.dict(
            os.environ, {"MOVIEMAKER_WAN_LOCAL_ONLY": "1", "MOVIEMAKER_TRANSLATOR": ""}
        ):
            weights, vocab = Path(d)/"weights", Path(d)/"vocab"
            for root, files in ((weights, generate_ai._TRANSLATOR_WEIGHTS),
                                (vocab, generate_ai._TRANSLATOR_VOCAB)):
                for name in files:
                    p = root/name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"fixture")
            download = Mock(side_effect=[weights, vocab])
            with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=download)}):
                self.assertEqual(generate_ai.translator_assets(), (weights, vocab))
            self.assertEqual(download.call_count, 2)
            self.assertTrue(all(c.kwargs["local_files_only"] for c in download.call_args_list))
            with patch.dict(os.environ, {"MOVIEMAKER_TRANSLATOR": str(weights)}):
                with self.assertRaisesRegex(ValueError, "翻訳モデルが見つかりません"):
                    generate_ai.translator_assets()

    def test_manual_mode_preserves_online_fallback(self):
        download = Mock(side_effect=[FileNotFoundError("not cached"), "/fixture/online"])
        with patch.dict(sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=download)}):
            self.assertEqual(generate_ai.model_dir("fixture/test", ["file"]), Path("/fixture/online"))
        self.assertEqual(download.call_count, 2)
        self.assertNotIn("local_files_only", download.call_args.kwargs)
