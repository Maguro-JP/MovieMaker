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


def setUpModule():
    """取得済みのモデルの有無を、動かす PC に任せない（無い PC では、作成の代わりに取得の窓が出る）。"""
    for name in ("model_ready", "translator_ready", "writer_ready"):
        ready = patch(f"moviemaker.first_setup.{name}", return_value=True)
        ready.start()
        unittest.addModuleCleanup(ready.stop)


def _index_payloads(files):
    """分割された重みのインデックスの中身。登録のときに読まれるので、同じフォルダーの分割を指す、読める中身にする。"""
    paths = [item.path for item in files]
    return {path: json.dumps({"metadata": {}, "weight_map": {
                str(i): Path(shard).name for i, shard in enumerate(
                    p for p in paths if p.startswith(path.split("/")[0] + "/") and "-of-" in p)}}).encode()
            for path in paths if path.endswith(".safetensors.index.json")}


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
                           {"_class_name":"WanTransformer3DModel","in_channels":16}).encode(),
                       **_index_payloads(store._FILES)}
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

    def test_broken_downloaded_snapshot_asks_to_download_again(self):
        """取得済みの保存先が同じ大きさのまま壊れたら、フォルダー選びではなく取得し直しを案内する。"""
        with TemporaryDirectory() as temp:
            root = store.snapshot_root(temp)
            good = {"model_index.json": json.dumps({"_class_name":"WanPipeline"}).encode(),
                    "transformer/config.json": json.dumps(
                        {"_class_name":"WanTransformer3DModel","in_channels":16}).encode(),
                    **_index_payloads(store._FILES)}
            parts = [store._Artifact(a.path, len(data := good.get(a.path, b"test")),
                                    hashlib.sha256(data).hexdigest()) for a in store._FILES]
            managed = {"engine":"wan", "model_path":str(root), "model_profile":"wan21-diffusers"}
            for broken in ({"model_index.json": b"#" * len(good["model_index.json"])},
                           {"transformer/config.json": b"#" * len(good["transformer/config.json"])},
                           # 読めても、別の種類のモデルの設定に変わっている
                           {"transformer/config.json": json.dumps(
                               {"_class_name":"WanTransformer3DModel","in_channels":48}).encode()}):
                with self.subTest(broken=sorted(broken)), patch.object(store, "_FILES", parts):
                    for item in parts:
                        p = root/item.path
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(broken.get(item.path, good.get(item.path, b"test")))
                        self.assertEqual(p.stat().st_size, item.size)
                    with self.assertRaises(ValueError) as caught:
                        local_video.configure(managed, {})
                    self.assertEqual(str(caught.exception),
                                     "取得済みのモデルが壊れています。ヘルプメニューの「モデル一覧…」で取得し直してください。")
                    # 利用者が自分で登録したフォルダーは、選び直しの案内のまま
                    with self.assertRaisesRegex(ValueError, "選んでください|登録し直してください|対応していません"):
                        local_video.configure(dict(managed, model_profile=""), {})

    def test_missing_and_damaged_files_are_named_with_the_next_step(self):
        """取得済みの公式モデルに、無いファイルや大きさの違うファイルがあるとき、どれがそうかと、次にすることを出す。"""
        import importlib
        from moviemaker.desktop import _MANAGED_VIDEO_PROFILES
        for engine, module in (("wan", "wan21"), ("wan22", "wan22"), ("vace", "vace"), ("ltx", "ltx")):
            model = importlib.import_module(f"moviemaker.{module}_model_store")
            with self.subTest(engine=engine), TemporaryDirectory() as temp:
                root = model.snapshot_root(temp)
                parts = [model._Artifact(a.path, 4, "0" * 64) for a in model._FILES]
                for item in parts:
                    (root/item.path).parent.mkdir(parents=True, exist_ok=True)
                    (root/item.path).write_bytes(b"test")
                (root/parts[0].path).unlink()
                (root/parts[2].path).write_bytes(b"short"[:3])
                managed = {"engine":engine, "model_path":str(root), "model_profile":_MANAGED_VIDEO_PROFILES[engine][0]}
                with patch.object(model, "_FILES", parts):
                    with self.assertRaises(ValueError) as caught:
                        local_video.configure(managed, {})
                    message = str(caught.exception)
                    self.assertIn(f"{parts[0].path}、{parts[2].path}。", message)
                    self.assertNotIn(parts[1].path, message)
                    self.assertTrue(message.endswith("ヘルプメニューの「モデル一覧…」で取得し直してください。"), message)
                    for item in parts:
                        (root/item.path).unlink(missing_ok=True)
                    with self.assertRaisesRegex(ValueError, f"、ほか {len(parts) - 3} 件。"):  # 全部無いときに、長く並べない
                        local_video.configure(managed, {})

    def _builtin_video_request(self, engine, *, remove=None, override=None, tab=False, registered=False):
        """取得済みの保存先を作り、最初からある項目で送ったときの依頼と環境変数を返す。

        tab=True のときは、チャットではなく「指示」タブの AI 動画の項目から作成する。
        registered=True のときは、利用者が登録した別のフォルダーを「生成モデル」で選んでおく。
        """
        import importlib
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from moviemaker.desktop import Editor
        from moviemaker.pngcodec import write_png

        QApplication.instance() or QApplication([])
        name, pipeline, transformer, channels = {
            "wan": ("wan21", "WanPipeline", "WanTransformer3DModel", 16),
            "wan22": ("wan22", "WanPipeline", "WanTransformer3DModel", 48),
            "vace": ("vace", "WanVACEPipeline", "WanVACETransformer3DModel", 96),
            "ltx": ("ltx", "LTXPipeline", "LTXVideoTransformer3DModel", 128),
        }[engine]
        module = importlib.import_module(f"moviemaker.{name}_model_store")
        config = {"model_index.json": {"_class_name": pipeline},
                  "transformer/config.json": {"_class_name": transformer, "in_channels": channels}}
        for item in module._FILES:
            if item.path.endswith(".safetensors.index.json"):
                shards = [a.path for a in module._FILES
                          if a.path.startswith(item.path.split("/")[0] + "/") and "-of-" in a.path]
                config[item.path] = {"metadata": {}, "weight_map": {str(i): Path(p).name for i, p in enumerate(shards)}}
        payload = {a.path: json.dumps(config[a.path]).encode() if a.path in config else b"fixture"
                   for a in module._FILES}
        files = [module._Artifact(p, len(data), hashlib.sha256(data).hexdigest())
                 for p, data in payload.items()]
        keys = tuple(local_video.ENV_KEYS.values())
        clean = {k: v for k, v in os.environ.items() if k not in keys + ("ATELIER_HOME",)}
        with TemporaryDirectory() as temp:
            clean.update({"LLM_HOME": temp}, **(override or {}))
            with patch.dict(os.environ, clean, clear=True), patch.object(module, "_FILES", files):
                root = module.snapshot_root()
                for path, data in payload.items():
                    (root/path).parent.mkdir(parents=True, exist_ok=True)
                    (root/path).write_bytes(data)
                self.assertEqual(module.verified_root(), root)
                if remove:
                    (root/remove).unlink()
                if tab:
                    req, root = self._tab_request(Editor, engine, temp, root, payload if registered else None)
                    env = {}
                    local_video.configure(vars(req), env)
                    return req, env, str(root)
                editor = Editor(QSettings(str(Path(temp)/"settings.ini"), QSettings.IniFormat))
                self.addCleanup(editor.deleteLater)
                editor.video_mode.setCurrentIndex(editor.video_mode.findData(engine))
                if engine != "wan":
                    editor.artwork = str(Path(temp)/"art.png")
                    write_png(editor.artwork, 64, 96, bytes((90, 120, 150)) * (64 * 96))
                with patch.object(editor, "start_instruction") as run:
                    editor.chat_command("夕暮れの海岸に白い波が打ち寄せる 4秒")
                req = run.call_args.args[0]
                env = {}
                local_video.configure(vars(req), env)
                return req, env, str(root)

    def _tab_request(self, Editor, engine, temp, root, own_payload):
        """「指示」タブで AI 動画を選んで作成したときの依頼と、読み込むはずの保存先を返す。"""
        from PySide6.QtCore import QSettings
        # 作成の開始だけを差し替え、タブの「動画を作成…」から開始までの経路はそのまま通す。
        with patch.object(Editor, "start_instruction") as run:
            editor = Editor(QSettings(str(Path(temp)/"settings.ini"), QSettings.IniFormat))
            self.addCleanup(editor.deleteLater)
            if own_payload is not None:
                root = (Path(temp)/"own-model").resolve()  # Windows では、temp が短い名前（RUNNER~1）で返ることがある
                for path, data in own_payload.items():
                    (root/path).parent.mkdir(parents=True, exist_ok=True)
                    (root/path).write_bytes(data)
                editor.add_native_option(engine, str(root))
                editor.video_mode.setCurrentIndex(editor.video_mode.findData("native:" + str(root)))
                self.assertEqual(editor.video_backend(), (engine, str(root)))
            tab = editor.instructions
            tab.engine.setCurrentIndex(tab.engine.findData(engine))
            tab.prompt.setPlainText("夕暮れ、海岸の灯台に大きな波が打ち寄せる")
            with patch("moviemaker.instruction.QFileDialog.getSaveFileName",
                       return_value=(str(Path(temp)/"out.mp4"), "")):
                tab.choose_output()
        run.assert_called_once()
        return run.call_args.args[0], root

    def test_builtin_items_use_the_downloaded_snapshot(self):
        for engine, profile, extra in (
            ("wan", "wan21-diffusers", {"HF_HUB_OFFLINE": "1", "MOVIEMAKER_WAN_LOCAL_ONLY": "1"}),
            ("wan22", "wan22-diffusers", {"HF_HUB_OFFLINE": "1"}),
            ("vace", "vace13-diffusers", {"HF_HUB_OFFLINE": "1", "MOVIEMAKER_VACE_LOCAL_ONLY": "1"}),
            ("ltx", "ltx-0.9.5", {}),
        ):
            with self.subTest(engine=engine):
                req, env, root = self._builtin_video_request(engine)
                self.assertEqual((req.engine, req.model_path, req.model_profile), (engine, root, profile))
                self.assertEqual(env, {local_video.ENV_KEYS[engine]: root, **extra})

    def test_builtin_item_is_announced_by_its_method_name(self):
        """取得済みの保存先を使う依頼でも、「作成中」の行には保存先のフォルダー名を出さない。"""
        from PySide6.QtCore import QSettings
        from moviemaker.desktop import Editor
        req, _, root = self._builtin_video_request("wan")
        with TemporaryDirectory() as temp:
            editor = Editor(QSettings(str(Path(temp)/"settings.ini"), QSettings.IniFormat))
            self.addCleanup(editor.deleteLater)
            with patch("moviemaker.desktop.InstructionJob"), \
                    patch("moviemaker.getting_started.needs_setup", return_value=False), \
                    patch("moviemaker.getting_started.video_model_blocked", return_value=""):
                editor.start_instruction(req)
            editor._instruction_job = None
            posted = [e["content"] for e in editor.conversation.entries]
            self.assertIn(f"作成中  Wan 2.1  {req.seconds}秒  シード {req.seed}", posted)
            self.assertFalse([line for line in posted if Path(root).name in line])

    def test_builtin_item_keeps_hub_loading_while_snapshot_is_incomplete(self):
        req, env, _ = self._builtin_video_request("wan", remove="vae/config.json")
        self.assertEqual((req.engine, req.model_path, req.model_profile), ("wan", "", ""))
        self.assertEqual(env, {})

    def test_builtin_item_respects_folder_given_by_environment(self):
        req, env, _ = self._builtin_video_request("wan", override={"MOVIEMAKER_WAN": "/manual"})
        self.assertEqual((req.model_path, req.model_profile), ("", ""))
        self.assertEqual(env, {})

    def test_instruction_tab_uses_the_downloaded_snapshot(self):
        req, env, root = self._builtin_video_request("wan", tab=True)
        self.assertEqual((req.engine, req.model_path, req.model_profile), ("wan", root, "wan21-diffusers"))
        self.assertEqual(env, {"MOVIEMAKER_WAN": root, "HF_HUB_OFFLINE": "1", "MOVIEMAKER_WAN_LOCAL_ONLY": "1"})

    def test_instruction_tab_keeps_hub_loading_while_snapshot_is_incomplete(self):
        req, env, _ = self._builtin_video_request("wan", tab=True, remove="vae/config.json")
        self.assertEqual((req.engine, req.model_path, req.model_profile), ("wan", "", ""))
        self.assertEqual(env, {})

    def test_instruction_tab_respects_folder_given_by_environment(self):
        req, env, _ = self._builtin_video_request("wan", tab=True, override={"MOVIEMAKER_WAN": "/manual"})
        self.assertEqual((req.model_path, req.model_profile), ("", ""))
        self.assertEqual(env, {})

    def test_instruction_tab_uses_the_registered_folder_selected_in_chat(self):
        req, env, own = self._builtin_video_request("wan", tab=True, registered=True)
        self.assertEqual((req.engine, req.model_path, req.model_profile), ("wan", own, ""))
        self.assertEqual(env, {"MOVIEMAKER_WAN": own})

    def test_instruction_tab_is_announced_by_its_method_name(self):
        """「指示」タブから作った依頼でも、「作成中」の行には方式の名前を出し、保存先のフォルダー名を出さない。"""
        from PySide6.QtCore import QSettings
        from moviemaker.desktop import Editor
        req, _, root = self._builtin_video_request("wan", tab=True)
        with TemporaryDirectory() as temp:
            editor = Editor(QSettings(str(Path(temp)/"settings.ini"), QSettings.IniFormat))
            self.addCleanup(editor.deleteLater)
            with patch("moviemaker.desktop.InstructionJob"), \
                    patch("moviemaker.getting_started.needs_setup", return_value=False), \
                    patch("moviemaker.getting_started.video_model_blocked", return_value=""):
                editor.start_instruction(req)
            editor._instruction_job = None
            posted = [e["content"] for e in editor.conversation.entries]
            self.assertIn(f"作成中  Wan 2.1  {req.seconds}秒  シード {req.seed}", posted)
            self.assertFalse([line for line in posted if Path(root).name in line])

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
        payload.update(_index_payloads(store._FILES))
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
