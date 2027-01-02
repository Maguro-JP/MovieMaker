"""ほかのアプリが置いたモデルを見つけて使い回し、同じ物をもう一度取得させないこと。"""
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from moviemaker import own_models, video_model_store as store


class Case(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.own_folder = self.root / "home"
        self.own_folder.mkdir()
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.own_folder), "USERPROFILE": str(self.own_folder), "LOCALAPPDATA": str(self.root / "local")}))
        for name in ("HF_HOME", "HF_HUB_CACHE", "APPDATA"):
            os.environ.pop(name, None)
        self.enterContext(patch.object(own_models, "SMALLEST", 10))
        self.enterContext(patch.object(own_models, "_drives", return_value=[self.root / "drive"]))
        self.enterContext(patch.dict(own_models._state, {"on": True, "files": (), "places": (), "at": 0.}))
        own_models._state.pop("added", None)

    def put(self, path, data=b"x" * 100):
        path = self.root / path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path


class Forms:
    """別の形の重みを読めるモデルの、置き場の部品の代わり。"""

    def __init__(self, done=False):
        self.done, self.asked = done, []

    def snapshot_root(self, cache):
        return Path(cache or "root")

    def fetched(self, root):
        return self.done

    def use_own(self, paths, cache):
        self.asked.append(sorted(path.name for path in paths))
        return {"high": paths[0]}


class AdoptTest(Case):
    """同じファイルでなくても、同じモデルの別の形なら、取得せずに使う。"""

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(own_models, "WEIGHTS", 50))
        self.put("drive/ComfyUI/models/unet/wan-high-Q5.gguf")
        self.put("drive/ComfyUI/models/vae/small.safetensors", b"x" * 20)
        self.picked = self.put("elsewhere/mine-high.safetensors")
        own_models.add(self.picked)
        own_models.scan()

    def test_weights_on_the_pc_are_offered_to_the_model(self):
        model = Forms()
        own_models.adopt(model)
        self.assertEqual(model.asked, [["mine-high.safetensors", "wan-high-Q5.gguf"]])

    def test_a_complete_set_is_replaced_only_by_what_the_user_picked(self):
        model = Forms(done=True)
        own_models.adopt(model)
        self.assertEqual(model.asked, [["mine-high.safetensors"]])
        own_models.remove(self.picked)
        own_models.scan()
        self.assertEqual(own_models.adopt(model), {})
        self.assertEqual(len(model.asked), 1)


class PlacesTest(Case):
    def test_links_are_followed_once(self):
        """モデルを別のドライブに置き、置き場からはリンクでつなぐ人が多い。"""
        kept = self.put("big/models/wan.gguf")
        store = self.root / "drive/ComfyUI/models"
        (store / "vae").mkdir(parents=True)
        try:
            os.symlink(kept.parent, store / "unet", target_is_directory=True)
            os.symlink(store, store / "vae" / "loop", target_is_directory=True)
        except OSError:
            self.skipTest("この PC では、リンクを作れません")
        self.assertEqual([item.path.name for item in own_models.scan()], ["wan.gguf"])

    def test_a_stopped_search_keeps_the_last_answer(self):
        self.put("home/Downloads/a.gguf")
        before = own_models.scan()
        self.put("home/Downloads/b.gguf")
        self.assertEqual(own_models.scan(stop=lambda: True), before)
        self.assertEqual(len(own_models.scan()), 2)

    def test_models_of_other_apps_are_found(self):
        comfy = "drive/AI/ComfyUI_windows_portable/ComfyUI/"
        wanted = {self.put(path) for path in (
            comfy + "models/unet/wan-high.gguf", comfy + "models/vae/wan.safetensors", comfy + "models/text_encoders/umt5.safetensors",
            "drive/webui/models/Stable-diffusion/anime.safetensors", "drive/webui/models/VAE/a.pt", "drive/webui/models/Lora/b.safetensors",
            "home/.lmstudio/models/who/what/Qwen3.gguf", "home/.cache/huggingface/hub/models--a--b/blobs/0123", "home/Downloads/picked.safetensors")}
        self.put(comfy + "custom_nodes/node/readme.json")
        self.put("home/Documents/letter.json")
        self.put("home/Downloads/movie.mp4")
        self.put("home/Downloads/tiny.json", b"{}")
        self.assertEqual({item.path for item in own_models.scan()}, wanted)

    def test_the_extra_places_of_comfyui_are_read(self):
        self.put("drive/ComfyUI/custom_nodes/x.py")
        far = self.put("far/away/diffusion_models/m.safetensors")
        self.put("drive/ComfyUI/extra_model_paths.yaml", f"other:\n    base_path: {self.root / 'far' / 'away'}\n".encode())
        self.assertIn(far, [item.path for item in own_models.scan()])

    def test_what_the_person_adds_is_kept(self):
        file, inside = self.put("any/one.bin"), self.put("box/deep/two.gguf")
        own_models.add(file)
        own_models.add(self.root / "box")
        self.assertEqual({item.path for item in own_models.scan()}, {file, inside})
        self.assertEqual(own_models.added(), (file, self.root / "box"))
        own_models.remove(file)
        self.assertEqual({item.path for item in own_models.scan()}, {inside})
        self.assertTrue(file.exists())

    def test_nothing_is_searched_until_the_app_starts(self):
        self.put("home/Downloads/picked.safetensors")
        own_models._state["on"] = False
        self.assertEqual((own_models.scan(), own_models.seen()), ((), ()))


class FetchTest(Case):
    def setUp(self):
        super().setUp()
        self.big, self.small = b"B" * 5000, b"S" * 300
        self.files = tuple(store.ModelFile(path, len(data), sha256(data).hexdigest())
                           for path, data in (("unet/big.safetensors", self.big), ("vae/small.safetensors", self.small)))
        self.hub = self.root / "hub"
        self.fetched = []

    def opener(self, item, start=0):
        import io
        if store._own.get() and store._own.get().has(item):
            with patch.object(store, "_open_url", side_effect=AssertionError("通信しました")):
                return store._request_stream(item, start=start)
        self.fetched.append(item.path)
        return io.BytesIO({"unet/big.safetensors": self.big, "vae/small.safetensors": self.small}[item.path][start:])

    def fetch(self, found):
        own = store.OwnFiles(found, self.files)
        with store.using_own(own):
            store._install(self.hub, self.files, self.opener, resume=self.opener)

    def test_only_what_is_lacking_is_fetched(self):
        mine = self.put("comfy/other-name.safetensors", self.big)
        self.fetch([mine])
        self.assertEqual(self.fetched, ["vae/small.safetensors"])
        self.assertTrue(os.path.samefile(mine, self.hub / "unet/big.safetensors"))  # 写さないので、場所も時間も使わない
        self.assertTrue(store.files_present(self.hub, self.files))

    def test_another_drive_gets_a_copy(self):
        mine = self.put("comfy/other-name.safetensors", self.big)
        with patch.object(store, "_link", side_effect=OSError("別のドライブ")):
            self.fetch([mine])
        self.assertEqual(self.fetched, ["vae/small.safetensors"])
        self.assertEqual((self.hub / "unet/big.safetensors").read_bytes(), self.big)
        self.assertFalse(os.path.samefile(mine, self.hub / "unet/big.safetensors"))

    def test_a_file_of_the_same_size_but_not_the_same_is_not_used(self):
        self.fetch([self.put("comfy/x.safetensors", b"?" * len(self.big))])
        self.assertEqual(sorted(self.fetched), ["unet/big.safetensors", "vae/small.safetensors"])

    def test_the_file_of_the_other_app_stays_when_ours_is_deleted(self):
        mine = self.put("comfy/x.safetensors", self.big)
        self.fetch([mine])
        (self.hub / "unet/big.safetensors").unlink()
        self.assertEqual(mine.read_bytes(), self.big)


class ChangedAfterTheCheckTest(Case):
    """照合したあとに、ほかのアプリが同じ大きさの別の中身に変えたファイルを、照合済みとして使わないこと。"""

    def setUp(self):
        super().setUp()
        self.good, self.bad = b"B" * 5000, b"?" * 5000
        self.item = store.ModelFile("unet/big.safetensors", len(self.good), sha256(self.good).hexdigest())
        self.hub = self.root / "hub"
        self.mine = self.put("comfy/mine.safetensors", self.good)
        self.target = self.hub / self.item.path
        self.part = store._partial_path(self.target)
        self.asked = []

    def swap(self):
        """ほかのアプリの更新。新しいファイルを作って、名前を入れ替える。"""
        os.replace(self.put("comfy/new.tmp", self.bad), self.mine)

    def rewrite(self):
        """ほかのアプリの更新。同じファイルに書き込む。"""
        at = self.mine.stat().st_mtime_ns + 10**9
        self.mine.write_bytes(self.bad)
        os.utime(self.mine, ns=(at, at))

    def hosted(self, url, headers, *_):
        """配布元の代わり。"""
        import io
        start = int(headers.get("Range", "bytes=0-")[6:-1])
        self.asked.append(start)
        reply = io.BytesIO(self.good[start:])
        reply.status, reply.geturl = 206 if start else 200, lambda: url
        reply.headers = {"Content-Length": str(len(self.good) - start)}
        if start:
            reply.headers["Content-Range"] = f"bytes {start}-{len(self.good) - 1}/{len(self.good)}"
        return reply

    def fetch(self, change=lambda: None):
        own = store.OwnFiles([self.mine], (self.item,))
        self.assertTrue(own.has(self.item))
        change()
        with store.using_own(own), patch.object(store, "_open_url", self.hosted):
            return store._install(self.hub, (self.item,), store._official_stream, resume=store._official_resume)

    def check(self, asked):
        self.assertEqual(self.target.read_bytes(), self.good)
        self.assertEqual(self.asked, asked)
        self.assertEqual(self.mine.read_bytes(), self.bad)  # ほかのアプリのファイルには触らない
        self.assertFalse(os.path.samefile(self.mine, self.target))

    def test_a_replaced_file_is_fetched_instead(self):
        self.fetch(self.swap)
        self.check([0])

    def test_a_rewritten_file_is_fetched_instead(self):
        self.fetch(self.rewrite)
        self.check([0])

    def test_a_replaced_file_is_not_copied_to_another_drive(self):
        with patch.object(store, "_link", side_effect=OSError("別のドライブ")):
            self.fetch(self.swap)
        self.check([0])

    def test_what_was_fetched_halfway_is_kept_and_continued(self):
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(self.good[:2000])
        self.fetch(self.swap)
        self.check([2000])

    def test_a_file_replaced_just_before_the_link_is_let_go(self):
        link = os.link

        def late(source, target):
            self.swap()
            link(source, target)
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(self.good[:2000])
        with patch.object(store, "_link", late):
            self.fetch()
        self.check([2000])

    def test_an_unchanged_file_is_linked_without_reading_it_again(self):
        self.part.parent.mkdir(parents=True)
        self.part.write_bytes(self.good[:2000])
        with patch.object(store.OwnFiles, "open", side_effect=AssertionError("読み直しました")):
            self.fetch()
        self.assertEqual(self.asked, [])
        self.assertTrue(os.path.samefile(self.mine, self.target))
        self.assertFalse(self.part.exists())


class ScreenTest(FetchTest):
    test_only_what_is_lacking_is_fetched = test_another_drive_gets_a_copy = None
    test_a_file_of_the_same_size_but_not_the_same_is_not_used = test_the_file_of_the_other_app_stays_when_ours_is_deleted = None

    def setUp(self):
        super().setUp()
        from PySide6.QtWidgets import QApplication
        from moviemaker import model_download_view as view
        self.app, self.view = QApplication.instance() or QApplication([]), view

        def download(cache=None, progress=None, cancel=None, **_):
            store._install(Path(cache), self.files, self.opener, progress, cancel, resume=self.opener)
            return len(self.files)
        self.profile = view.DownloadProfile("絵のモデル", "説明", "r", 5300, 2, Path, download, lambda *_a, **_k: 2, "同意", files=self.files)

    def until(self, done):
        import time
        from PySide6.QtCore import QEventLoop, QTimer
        loop, end = QEventLoop(), time.monotonic() + 30
        while not done():
            self.assertLess(time.monotonic(), end)
            QTimer.singleShot(10, loop.quit)
            loop.exec()

    def test_the_amount_and_the_fetch_leave_out_what_the_pc_has(self):
        self.put("home/Downloads/mine.safetensors", self.big)
        own_models.scan()
        self.assertEqual(self.view.remaining(self.profile, self.hub), len(self.small))
        dialog = self.view.ModelDownloadView(cache=self.hub, profile=self.profile)
        self.addCleanup(dialog.deleteLater)
        self.assertFalse(dialog.own_button.isHidden())
        dialog.consent.setChecked(True)
        dialog.start(True)
        self.until(lambda: dialog.worker is None)
        self.assertEqual(self.fetched, ["vae/small.safetensors"])
        self.assertTrue(dialog.already_present())

    def test_a_file_the_person_downloaded_is_taken_by_hand(self):
        from moviemaker.own_models_view import FOUND, LACK, OwnModelsView
        mine = self.put("any/where/renamed.safetensors", self.big)
        window = OwnModelsView(None, self.profile, self.hub)
        self.addCleanup(window.deleteLater)
        self.until(lambda: window.job is None)
        states = lambda: [window.table.item(row, 2).text() for row in range(2)]
        self.assertEqual(states(), [LACK, LACK])
        with patch("moviemaker.own_models_view.QFileDialog.getOpenFileNames", return_value=([str(mine)], "")):
            window.pick_files.click()
        self.until(lambda: window.job is None)
        self.assertEqual(states(), [FOUND, LACK])
        self.assertIn("300 バイト", window.summary.text())
        window.accept()


if __name__ == "__main__":
    unittest.main()
