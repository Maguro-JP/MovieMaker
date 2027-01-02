"""ほかのアプリが置いたモデルを見つけて使い回し、同じ物をもう一度取得させないこと。"""
from dataclasses import replace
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
        self.assertEqual(self.view.remaining(self.profile, self.hub), len(self.big) + len(self.small))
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


class OwnCandidateConsentTest(ScreenTest):
    test_the_amount_and_the_fetch_leave_out_what_the_pc_has = None
    test_a_file_the_person_downloaded_is_taken_by_hand = None

    def size_fixture(self, large):
        if large:
            self.big, self.small = b"B" * 5_000_000, b"S" * 300_000
            self.files = tuple(store.ModelFile(path, len(data), sha256(data).hexdigest())
                               for path, data in ((self.files[0].path, self.big), (self.files[1].path, self.small)))
            self.profile = replace(self.profile, files=self.files, total_bytes=len(self.big) + len(self.small))

    def initial_plan(self):
        from moviemaker import first_setup
        self.enterContext(patch.object(first_setup, "hub_folder", return_value=self.hub))
        self.enterContext(patch.object(self.view, "wan_a14b_profile", return_value=self.profile))
        self.enterContext(patch.object(first_setup, "translator_ready", return_value=True))
        self.enterContext(patch.object(first_setup.getting_started, "ai_state", return_value=("gpu", "")))
        self.enterContext(patch.object(first_setup.getting_started, "needs_setup", return_value=False))
        self.enterContext(patch.object(first_setup.getting_started, "needs_gpu_setup", return_value=False))
        self.assertFalse(first_setup.model_ready("wan14"))
        return first_setup, first_setup.Plan("wan14")

    def exercise(self, good_big, good_small, large=False, tight=False):
        from moviemaker.own_models_view import FOUND, OwnModelsView
        self.size_fixture(large)
        big = self.big if good_big else b"?" * len(self.big)
        small = self.small if good_small else b"?" * len(self.small)
        originals = (self.put("home/Downloads/big.safetensors", big),
                     self.put("home/Downloads/small.safetensors", small))
        own_models.scan()
        total = len(self.big) + len(self.small)
        window = OwnModelsView(None, self.profile, self.hub)
        self.addCleanup(window.deleteLater)
        self.until(lambda: window.job is None)
        with patch.object(store.LocalFiles, "_sum", side_effect=AssertionError("画面で SHA を計算しました")):
            window.show_state()
            self.assertEqual([window.table.item(row, 2).text() for row in range(2)], [FOUND, FOUND])
            self.assertIn("未照合", window.summary.text())
            self.assertIn("最大", window.summary.text())
            self.assertNotIn("全部あります", window.summary.text())
            self.assertEqual(self.view.remaining(self.profile, self.hub), total)
            first_setup, plan = self.initial_plan()
            self.assertIn("未照合", first_setup.fetch_note("wan14"))
            self.assertIn("最大", first_setup.fetch_note("wan14"))
            self.assertNotIn("取得済みです", first_setup.fetch_note("wan14"))
            self.assertEqual(len(plan.items), 1)
            self.assertEqual((plan.items[0].size, plan.items[0].space, plan.items[0].rough), (total, total, True))
            self.assertIn("最大", first_setup.notes(plan))
            facts = first_setup.Facts(plan)
            table = first_setup.PlanTable(plan)
            self.addCleanup(facts.deleteLater)
            self.addCleanup(table.deleteLater)
            self.assertIn("未照合", facts.note.text())
            self.assertEqual(table.total.text(), first_setup.size_text(total))
            dialog = self.view.ModelDownloadView(cache=self.hub, profile=self.profile)
            self.addCleanup(dialog.deleteLater)
            self.assertIn("未照合", dialog.amount())
            self.assertIn("最大", dialog.amount())
        window.accept()
        from collections import namedtuple
        Disk = namedtuple("Disk", "total used free")
        with patch("shutil.disk_usage", return_value=Disk(10**9, 0, 0 if tight else 10**9)):
            self.assertEqual(plan.shortage(), [])
            self.assertEqual(plan.space()[0][1], total)
            dialog.consent.setChecked(True)
            dialog.start(True)
            self.until(lambda: dialog.worker is None)
        if tight and not (good_big and good_small):
            self.assertEqual(self.fetched, [])
            self.assertFalse(dialog.already_present())
            self.assertIn("空き容量", dialog.message.text())
        else:
            expected = [item.path for item, good in zip(self.files, (good_big, good_small)) if not good]
            self.assertEqual(sorted(self.fetched), sorted(expected))
            self.assertTrue(dialog.already_present())
            self.assertEqual((self.hub / self.files[0].path).read_bytes(), self.big)
            self.assertEqual((self.hub / self.files[1].path).read_bytes(), self.small)
        self.assertEqual([path.read_bytes() for path in originals], [big, small])

    def test_small_all_match(self):
        self.exercise(True, True)

    def test_small_partial_match(self):
        self.exercise(True, False)

    def test_small_no_match(self):
        self.exercise(False, False)

    def test_large_all_match(self):
        self.exercise(True, True, large=True)

    def test_large_partial_match(self):
        self.exercise(True, False, large=True)

    def test_large_no_match(self):
        self.exercise(False, False, large=True)

    def test_all_match_needs_no_space(self):
        self.exercise(True, True, tight=True)

    def test_mismatch_without_space_stops_before_transport(self):
        self.exercise(False, False, tight=True)

    def test_managed_files_and_partial_bytes_still_reduce_the_remaining_amount(self):
        self.put("hub/" + self.files[0].path, self.big)
        self.put("home/Downloads/candidate.safetensors", b"?" * len(self.small))
        own_models.scan()
        # The partial-file scanner is independent of external candidate discovery.
        with patch.object(self.view, "_partials", return_value=((self.files[1].path, 100),)):
            self.assertEqual(self.view.remaining(self.profile, self.hub), len(self.small) - 100)
        self.assertEqual(tuple(self.view.own_candidates(self.profile, self.hub)), (self.files[1],))

    def test_reuse_still_reduces_the_remaining_amount(self):
        self.put("home/Downloads/candidate.safetensors", self.big)
        own_models.scan()
        profile = replace(self.profile, reuse=lambda *_: len(self.small))
        self.assertEqual(self.view.remaining(profile, self.hub), len(self.big))


if __name__ == "__main__":
    unittest.main()
