from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import threading

from moviemaker import generate_ai, translator_model_store as model, video_model_store as store


class TranslatorModelStoreTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.root = model.snapshot_root(self.cache)
        self.files = {
            name: ('fixture:' + name).encode() for name in
            (*generate_ai._TRANSLATOR_WEIGHTS, *generate_ai._TRANSLATOR_VOCAB)
        }
        fixtures = tuple(model._Artifact(name, len(data), sha256(data).hexdigest())
                         for name, data in self.files.items())
        self.addCleanup(patch.stopall)
        patch.object(model, "_FILES", fixtures).start()

    def open_fixture(self, artifact, start=0, **kwargs):
        return BytesIO(self.files[artifact.path][start:])

    def test_explicit_confirmation(self):
        with patch.object(model, "_open") as opener:
            with self.assertRaises(store.ModelStoreError):
                model.download(confirmed_revision="", cache=self.cache)
            opener.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_five_roles_match_local_worker(self):
        with patch.object(store, "_request_stream", side_effect=self.open_fixture) as stream:
            root = model.download(confirmed_revision=model.REVISION, cache=self.cache)
            self.assertEqual(stream.call_count, 5)
            for call in stream.call_args_list:
                self.assertEqual(call.kwargs["repository"], model.REPOSITORY)
                self.assertEqual(call.kwargs["revision"], model.REVISION)
            stream.reset_mock()
            root = model.verified_root(self.cache)
            model.download(confirmed_revision=model.REVISION, cache=self.cache)
            stream.assert_not_called()
        with patch.dict("os.environ", {"MOVIEMAKER_WAN_LOCAL_ONLY": "1",
                                     "MOVIEMAKER_TRANSLATOR": str(root)}):
            self.assertEqual(generate_ai.translator_assets(), (root, root))

    def test_corruption_refused_even_when_same_size(self):
        with patch.object(model, "_open", side_effect=self.open_fixture):
            model.download(confirmed_revision=model.REVISION, cache=self.cache)
        path = self.root / "source.spm"
        corrupt = b"x" * path.stat().st_size
        path.write_bytes(corrupt)
        with patch.object(model, "_open") as opener:
            with self.assertRaises(store.ModelStoreError):
                model.verified_root(self.cache)
            with self.assertRaises(store.ModelStoreError):
                model.download(confirmed_revision=model.REVISION, cache=self.cache)
            opener.assert_not_called()
        self.assertEqual(path.read_bytes(), corrupt)

    def test_cancel_does_not_activate_partial_pack(self):
        cancel = threading.Event()
        def progress(*_):
            cancel.set()
        with patch.object(model, "_open", side_effect=self.open_fixture):
            with self.assertRaises(store.ModelDownloadCancelled):
                model.download(confirmed_revision=model.REVISION, cache=self.cache,
                               progress=progress, cancel=cancel.is_set)
        with self.assertRaises(store.ModelStoreError):
            model.verified_root(self.cache)
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_english_and_manual_video_never_verify_pack(self):
        with patch.object(model, "verified_root") as verify:
            for config in ({"prompt":"blink once","model_profile":"wan21-diffusers"},
                           {"prompt":"まばたき","model_profile":""}):
                env = {}
                model.configure_worker(config, env, self.cache)
                self.assertEqual(env, {})
            verify.assert_not_called()

    def test_managed_new_launch_selects_verified_pack_without_network(self):
        c = {"prompt":"一度まばたき","model_profile":"wan21-diffusers"}
        env = {}
        model.configure_worker(c, env, self.cache)
        self.assertEqual(env, {"MOVIEMAKER_TRANSLATOR_LOCAL_ONLY":"1"})
        with patch.object(model, "_open", side_effect=self.open_fixture):
            model.download(confirmed_revision=model.REVISION, cache=self.cache)
        env = {}
        with patch.object(model, "_open") as opener:
            model.configure_worker(c, env, self.cache)
            opener.assert_not_called()
        self.assertEqual(env["MOVIEMAKER_TRANSLATOR"], str(self.root))
        with patch.dict("os.environ", env, clear=True):
            self.assertEqual(generate_ai.translator_assets(), (self.root,self.root))
        env["MOVIEMAKER_TRANSLATOR"] = "/manual-override"
        model.configure_worker(c, env, self.cache)
        self.assertEqual(env["MOVIEMAKER_TRANSLATOR"], "/manual-override")
        (self.root/"source.spm").write_text("damaged")
        with self.assertRaises(store.ModelStoreError):
            model.configure_worker(c, {}, self.cache)

    def test_catalog_opens_optional_pack_and_download_requires_consent(self):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        from moviemaker import model_catalog_view as catalog
        from moviemaker import model_download_view as view
        app = QApplication.instance() or QApplication([])
        panel = catalog.ModelCatalogView(None)
        dialog = view.ModelDownloadView(panel, cache=self.cache, profile=view.translator_profile())
        done = []
        before = panel.entries.currentRow()
        timer = QTimer(dialog)
        timer.setInterval(20)
        def watch():
            if dialog.worker is None and "5点を照合済み" in dialog.message.text():
                done.append(dialog.message.text())
                dialog.reject()
        timer.timeout.connect(watch)
        refused = []
        def setup():
            refused.append(not dialog.download.isEnabled())
            dialog.download.click()
            refused.append(dialog.worker is None)
            dialog.consent.setChecked(True)
            dialog.download.click()
            timer.start()
        QTimer.singleShot(0, dialog, setup)
        QTimer.singleShot(7000, dialog, dialog.reject)
        with patch.object(catalog, "ModelDownloadView", return_value=dialog) as ctor, \
                patch.object(model, "_open", side_effect=self.open_fixture) as stream:
            panel.translator.click()
            self.assertEqual(ctor.call_args.kwargs["profile"].file_count,5)
            self.assertEqual(stream.call_count,5)
        self.assertEqual(refused,[True,True])
        self.assertEqual(len(done),1)
        self.assertEqual(panel.entries.currentRow(),before)
        self.assertEqual(model.verified_root(self.cache),self.root)
        panel.close()

    def test_real_child_receives_verified_local_environment(self):
        import json
        import os
        import sys
        from moviemaker import ai_movie, local_video

        with patch.object(model, "_open", side_effect=self.open_fixture):
            model.download(confirmed_revision=model.REVISION, cache=self.cache)
        folder = self.cache / "job"
        folder.mkdir()
        probe = (
            "import json, os, pathlib, sys;"
            "cfg=json.load(sys.stdin);"
            "fields=['MOVIEMAKER_TRANSLATOR','MOVIEMAKER_TRANSLATOR_LOCAL_ONLY'];"
            "pathlib.Path('child.json').write_text(json.dumps([cfg, "
            "{k:os.getenv(k) for k in fields}]),encoding='utf8')"
        )
        probe = "import os,sys;os.chdir(sys.argv[1]);" + probe
        def run(prompt):
            config = {"prompt": prompt, "model_profile": "wan21-diffusers"}
            ai_movie.run_process([sys.executable, "-c", probe, str(folder)], folder,
                                 lambda: None, lambda *_: None, config=config)
            got, env = json.loads((folder/"child.json").read_text(encoding="utf8"))
            self.assertEqual(got, config)
            return env

        parent = {key: value for key, value in os.environ.items() if key not in {
            "MOVIEMAKER_TRANSLATOR", "MOVIEMAKER_TRANSLATOR_LOCAL_ONLY",
        }}
        with patch.dict(os.environ, parent, clear=True), \
                patch.object(local_video, "configure"), \
                patch.object(store, "shared_hub_dir", return_value=str(self.cache)):
            env = run("一度まばたき")
            self.assertEqual(env, {"MOVIEMAKER_TRANSLATOR": str(self.root),
                                   "MOVIEMAKER_TRANSLATOR_LOCAL_ONLY": "1"})
            self.assertEqual(run("blink once"), dict.fromkeys(env))
            (self.root/"source.spm").write_bytes(b"corrupt")
            (folder/"child.json").unlink()
            with self.assertRaises(store.ModelStoreError):
                run("一度まばたき")
            self.assertFalse((folder/"child.json").exists())
