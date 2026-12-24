"""動画モデルの取得と作成が、PC の状態で途中で止まらないこと。

起こすのは、GPU のメモリー不足、書けない保存先、続けざまの切断、ほかのアプリにつかまれたファイル。
GPU、空き容量、時計、置き場は全部差し替えるので、動かす PC の状態には左右されない。
"""
import contextlib
import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import URLError

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PIL import Image

from moviemaker import local_video, model_paths, wan21_model_store as wan21, video_model_store as store
from test_wan22_decode import WORKER_DIR, OutOfMemoryError, fake_torch, load_worker


class Embeds:
    """文を読んだ結果の代役。どこで作り、どこへ移したかを覚える。"""

    def __init__(self, made, at=None):
        self.made, self.at = made, at or made

    def to(self, device):
        return Embeds(self.made, str(device))


class Pipe:
    """本物のパイプラインと同じ順（文を読む、描く）で動く代役。GPU では、文を読む部品が載らない。"""

    fits = False
    error = OutOfMemoryError("CUDA out of memory. Tried to allocate 11.40 GiB")
    made = []

    def __init__(self):
        self.vae = SimpleNamespace(config=SimpleNamespace(patch_size=None), enable_tiling=lambda: None)
        self.text_encoder = SimpleNamespace(to=lambda device: self.moves.append(device))
        self.moves, self.hooks, self.drawn, self._execution_device = [], [], None, "cuda:0"
        self.made.append(self)

    @classmethod
    def from_pretrained(cls, *_, **__):
        return cls()

    def enable_model_cpu_offload(self):
        self.hooks = ["text_encoder"] * (self.text_encoder is not None) + ["transformer", "vae"]

    def remove_all_hooks(self):
        self.hooks = []

    def set_progress_bar_config(self, **_):
        pass

    def encode_prompt(self, prompt, negative_prompt=None, device=None):
        device = str(device)
        if device != "cpu" and not self.fits:
            raise self.error
        if device == "cpu" and "text_encoder" in self.hooks:
            raise AssertionError("フックが残っていて、GPU に載せ直されます")
        return Embeds(device), None, Embeds(device)

    def __call__(self, **kw):
        embeds, _, negative = self.encode_prompt(prompt=kw["prompt"], negative_prompt=kw.get("negative_prompt"), device="cuda:0")
        self.drawn = SimpleNamespace(prompt=embeds, negative=negative, hooks=list(self.hooks), encoder=self.text_encoder)
        return SimpleNamespace(frames=[[Image.new("RGB", (kw["width"], kw["height"]), (90, 120, 60))] * kw["num_frames"]])


class TextOnCpuTest(unittest.TestCase):
    ENGINES = ("wan", "vace", "wan22", "ltx")

    def make(self, engine, **changes):
        """作成の処理の入口から、その生成モデルの作成を最後まで通す。(できたコマの数, 使ったパイプライン, 知らせ)"""
        kind = type("Pipe", (Pipe,), dict(changes, made=[]))
        torch, diffusers = fake_torch([]), ModuleType("diffusers")
        torch.device, torch.get_num_threads, torch.set_num_threads = str, lambda: 1, lambda _: None
        for name in ("WanPipeline", "WanVACEPipeline", "WanImageToVideoPipeline", "LTXImageToVideoPipeline"):
            setattr(diffusers, name, kind)
        diffusers.AutoencoderKLWan = SimpleNamespace(from_pretrained=lambda *_, **__: None)
        modules = {"torch": torch, "diffusers": diffusers,
                   "idle_review": SimpleNamespace(sample_check=lambda _: None, warning=lambda *_: "")}
        folder = Path(self.enterContext(TemporaryDirectory()))
        Image.new("RGB", (64, 64), (200, 90, 60)).save(folder / "reference.png")
        out = io.StringIO()
        with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(WORKER_DIR), *sys.path]), \
                patch.dict(os.environ), contextlib.redirect_stdout(out):
            for key in [key for key in os.environ if key.startswith("MOVIEMAKER_")]:
                del os.environ[key]
            for name in ("wan_idle", "ltx_video", "ltx_input", "reference_video"):
                sys.modules.pop(name, None)
            load_worker("generate_ai").main(dict(
                engine=engine, prompt="a cat walks", size=(64, 64), count=5, seed=1, folder=str(folder),
                **({} if engine == "wan" else {"reference": str(folder / "reference.png")})))
        told = [detail for _, detail in map(json.loads, out.getvalue().splitlines()) if "CPU で" in str(detail)]
        return len(list(folder.glob("0*.png"))), kind.made[-1], told

    def test_a_full_gpu_reads_the_text_on_the_cpu_and_finishes(self):
        for engine in self.ENGINES:
            with self.subTest(engine):
                count, pipe, told = self.make(engine)
                self.assertEqual(count, 5)
                self.assertEqual((pipe.drawn.prompt.made, pipe.drawn.prompt.at), ("cpu", "cuda:0"))
                self.assertEqual(pipe.drawn.negative.at, "cuda:0")
                self.assertEqual(pipe.moves, ["cpu"])
                # 描く部品は GPU で動き、使い終えた部品はメモリーに残さない
                self.assertEqual((pipe.drawn.hooks, pipe.drawn.encoder), (["transformer", "vae"], None))
                self.assertEqual(len(told), 1)
                self.assertIn("GPU のメモリーが足りない", told[0])

    def test_a_gpu_with_room_is_left_as_it_was(self):
        for engine in self.ENGINES:
            with self.subTest(engine):
                count, pipe, told = self.make(engine, fits=True)
                self.assertEqual((count, pipe.drawn.prompt.made, pipe.moves, told), (5, "cuda:0", [], []))
                self.assertIsNotNone(pipe.drawn.encoder)

    def test_other_failures_are_not_hidden(self):
        with self.assertRaisesRegex(ValueError, "boom"):
            self.make("wan", error=ValueError("boom"))


class Case(unittest.TestCase):
    """小さなファイルで、Wan 2.1 の取得を、共有の置き場（LLM_HOME）に向けて通す。"""

    data = {item.path: (item.path[-20:] * 3).encode() for item in wan21._FILES}

    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.home = self.base / "LLM"
        self.enterContext(patch.dict(os.environ, {
            "LLM_HOME": str(self.home), "LOCALAPPDATA": str(self.base / "local"), "ATELIER_HOME": str(self.base / "atelier"),
            "HOME": str(self.base / "user"), "USERPROFILE": str(self.base / "user")}))
        files = tuple(dataclasses.replace(item, size=len(self.data[item.path]), sha256=hashlib.sha256(self.data[item.path]).hexdigest())
                      for item in wan21._FILES)
        self.enterContext(patch.object(wan21, "_FILES", files))
        self.opened = []
        self.enterContext(patch.object(wan21, "_open", side_effect=self.serve))
        self.clock = 0.0
        self.enterContext(patch.object(store, "_sleep", side_effect=self.sleep))
        self.enterContext(patch.object(store.shutil, "disk_usage", return_value=SimpleNamespace(free=10**12)))
        self.notes, self.places = [], []
        self.spare = self.base / "local" / "MovieMaker" / "models"

    def sleep(self, seconds):
        self.clock += seconds

    def serve(self, artifact, start=0):
        self.opened.append((artifact.path, start))
        return io.BytesIO(self.data[artifact.path][start:])

    def download(self, cancel=None):
        def progress(*_):
            pass
        progress.note = lambda item, text: self.notes.append(text)
        progress.place = self.places.append
        return wan21.download(confirmed_revision=wan21.REVISION, cache=model_paths.hub_folder(), progress=progress, cancel=cancel)

    def assertWhole(self, root):
        for path, data in self.data.items():
            self.assertEqual((root / path).read_bytes(), data)
        self.assertEqual(list(root.rglob("*.part")), [])

    def lock(self, folder):
        """folder の下を、フォルダーも作れず、ファイルも書けない場所にする。"""
        mkdir, write = os.mkdir, Path.write_bytes

        def inside(path):
            return Path(path).is_relative_to(folder)

        def no_folder(path, *args, **options):
            if inside(path):
                raise PermissionError(13, "Access is denied", str(path))
            return mkdir(path, *args, **options)

        def no_file(path, data):
            if inside(path):
                raise PermissionError(13, "Access is denied", str(path))
            return write(path, data)
        self.enterContext(patch.object(os, "mkdir", no_folder))
        self.enterContext(patch.object(Path, "write_bytes", no_file))


class PlaceTest(Case):
    def test_an_unwritable_place_moves_to_the_next_one_and_is_found_by_the_creation(self):
        self.lock(self.home)
        root = self.download()
        self.assertTrue(root.is_relative_to(self.spare), root)
        self.assertWhole(root)
        self.assertFalse(self.home.exists())
        self.assertEqual(len(self.places), 1)
        self.assertIn(str(root), self.places[0])
        self.assertLess(self.clock, 1)  # 書けないと分かっている所で、2 分待たない
        # 取得の画面と、チャットからの作成と、短編が、同じ場所を見る
        self.assertEqual(wan21.verified_root(model_paths.hub_folder()), root)
        env = {}
        local_video.use_fetched({"engine": "wan"}, env, model_paths.hub_folder())
        self.assertEqual(env["MOVIEMAKER_WAN"], str(root))
        # もう一度押しても、取り直さず、知らせも繰り返さない
        self.opened.clear()
        self.assertEqual(self.download(), root)
        self.assertEqual((self.opened, len(self.places)), ([], 1))

    def test_a_place_below_a_file_moves_too(self):
        self.home.write_text("フォルダーではない", encoding="utf-8")
        self.assertWhole(self.download())
        self.assertEqual(len(self.places), 1)

    def test_when_the_first_spare_is_unwritable_the_next_one_is_used(self):
        self.lock(self.home)
        self.lock(self.base / "local")
        root = self.download()
        self.assertTrue(root.is_relative_to(self.base / "user"), root)
        self.assertWhole(root)

    def test_nowhere_to_write_is_told_as_before(self):
        self.lock(self.base)
        with self.assertRaises(PermissionError) as caught:
            self.download()
        self.assertIn(str(self.home), str(caught.exception.filename))
        self.assertEqual((self.opened, self.places), ([], []))

    def test_an_interrupted_download_continues_in_the_spare(self):
        self.lock(self.home)
        with self.assertRaises(store.ModelDownloadCancelled):
            self.download(cancel=lambda: len(self.opened) >= 5)
        done = len(self.opened)
        root = self.download()
        self.assertTrue(root.is_relative_to(self.spare))
        self.assertWhole(root)
        self.assertLessEqual(len(self.opened), len(self.data) + 1)
        self.assertGreater(done, 0)

    def test_a_whole_model_in_a_readonly_place_is_used_there(self):
        root = self.download()
        self.lock(self.home)
        self.opened.clear()
        self.assertEqual(self.download(), root)
        self.assertEqual((self.opened, self.places), ([], []))

    def test_a_broken_model_in_a_readonly_place_is_fetched_to_the_spare(self):
        first = self.download()
        path = first / next(iter(self.data))
        path.write_bytes(b"#" * path.stat().st_size)  # 大きさは同じで、中身だけ違う
        self.lock(self.home)
        root = self.download()
        self.assertTrue(root.is_relative_to(self.spare))
        self.assertWhole(root)
        # 前に選んだときの場所が残っている依頼も、そろった方を使う
        for item, content in (("model_index.json", {"_class_name": "WanPipeline"}),
                              ("transformer/config.json", {"_class_name": "WanTransformer3DModel", "in_channels": 16})):
            self.assertTrue((root / item).is_file(), item)
        env = {}
        with patch.object(local_video, "identify", return_value="wan"):
            local_video.configure({"engine": "wan", "model_path": str(first), "model_profile": "wan21-diffusers"}, env)
        self.assertEqual(env["MOVIEMAKER_WAN"], str(root))

    def test_choosing_another_place_leaves_the_spare_unless_it_is_whole(self):
        self.lock(self.home)
        with self.assertRaises(store.ModelDownloadCancelled):
            self.download(cancel=lambda: len(self.opened) >= 3)
        with patch.dict(os.environ, {"LLM_HOME": str(self.base / "other")}):
            self.assertTrue(self.download().is_relative_to(self.base / "other"))

    def test_a_detached_drive_and_a_full_disk_do_not_move(self):
        with patch.object(store.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(store.ModelStoreError, "空き容量が足りません"):
                self.download()
        with patch.object(Path, "exists", return_value=False), \
                patch.object(store, "_write_error", side_effect=AssertionError("外れたドライブに書いて試さない")):
            with self.assertRaisesRegex(store.ModelStoreError, "見つかりません"):
                self.download()
        self.assertEqual(self.places, [])

    def test_a_drive_that_cannot_hold_large_files_moves(self):
        # 大きさの札だけを 4 GB 以上にする。取得は始まらず、次の場所の空きの確かめまで進めば十分
        big = (dataclasses.replace(wan21._FILES[0], size=2**32),)
        root = wan21.snapshot_root(model_paths.hub_folder())
        with patch.object(store, "_windows_volume_format", side_effect=lambda path: "NTFS" if Path(path).is_relative_to(self.base / "local") else "FAT32"), \
                patch.object(store, "_stage_one", side_effect=InterruptedError) as stage:
            (self.base / "local").mkdir()
            with self.assertRaises(InterruptedError):
                store._install(root, big, None)
        self.assertTrue(stage.call_args.args[0].is_relative_to(self.spare))

    def test_a_cache_named_by_the_caller_never_moves(self):
        self.lock(self.base / "named")
        with self.assertRaises(PermissionError):
            wan21.download(confirmed_revision=wan21.REVISION, cache=self.base / "named")

    def test_the_window_shows_the_new_place(self):
        from PySide6.QtWidgets import QApplication
        from PySide6.QtTest import QTest
        from moviemaker.model_download_view import ModelDownloadView, wan21_diffusers_profile
        app = QApplication.instance() or QApplication([])
        self.lock(self.home)
        dialog = ModelDownloadView(cache=str(model_paths.hub_folder()), profile=wan21_diffusers_profile())
        self.addCleanup(dialog.deleteLater)
        self.assertIn("LLM", dialog.info.text())
        dialog.consent.setChecked(True)
        dialog.download.click()
        for _ in range(2000):
            if dialog.worker is None:
                break
            QTest.qWait(5)
        app.processEvents()
        # 文には、折り返しのための見えない印が入る
        place, said = (label.text().replace("\u200b", "").replace("\u2060", "") for label in (dialog.info, dialog.message))
        self.assertIn("照合済みです", said)
        self.assertIn("次の場所に保存します", said)
        self.assertIn(str(self.spare), place)


class CutTest(Case):
    """通信が切れても、進みがある限り続ける。"""

    def setUp(self):
        super().setUp()
        self.target = max(self.data, key=lambda path: len(self.data[path]))

    def cutting(self, artifact, start=0, *, piece=4, cuts=10):
        """target だけ、piece バイトごとに cuts 回切れる。"""
        self.opened.append((artifact.path, start))
        rest = self.data[artifact.path][start:]
        if artifact.path != self.target or self.cuts >= cuts:
            return io.BytesIO(rest)
        self.cuts += 1
        chunks = [rest[:piece]]

        class Cut(io.BytesIO):
            def read(self, _size=-1):
                if chunks:
                    return chunks.pop()
                raise ConnectionResetError(10054, "reset")
        return Cut()

    def test_ten_cuts_that_advance_finish(self):
        self.cuts = 0
        wan21._open.side_effect = self.cutting
        self.assertWhole(self.download())
        self.assertEqual(self.cuts, 10)
        # 取れた分は取り直さない
        self.assertEqual([start for path, start in self.opened if path == self.target], [4 * i for i in range(11)])

    def test_a_line_that_is_down_for_a_minute_is_waited_for(self):
        self.cuts = 0

        def serve(artifact, start=0):
            if self.cuts and self.clock < 60:
                raise URLError("getaddrinfo failed")
            return self.cutting(artifact, start, cuts=1)
        wan21._open.side_effect = serve
        self.assertWhole(self.download())
        self.assertIn(store.CUT_NOTE, self.notes)
        self.assertEqual(self.notes[-1], "")  # つながったら、知らせを消す

    def test_no_progress_gives_up_and_keeps_what_was_taken(self):
        self.cuts = 0

        def serve(artifact, start=0):
            if self.cuts:
                self.cuts += 1
                raise URLError("down")
            return self.cutting(artifact, start, cuts=1)
        wan21._open.side_effect = serve
        with self.assertRaisesRegex(store.ModelStoreError, "続きから取ります"):
            self.download()
        self.assertEqual(self.cuts, 1 + store.MAX_RANGE_RETRIES)
        self.assertGreaterEqual(self.clock, 120)
        self.assertLess(self.clock, 180)
        part = wan21.snapshot_root(model_paths.hub_folder()) / (self.target + ".part")
        self.assertEqual(part.read_bytes(), self.data[self.target][:4])

    def test_a_server_that_restarts_and_stops_at_the_same_place_ends(self):
        self.cuts = 0

        def serve(artifact, start=0):
            if start:
                raise store.ModelRangeError("続きに応じない")
            return self.cutting(artifact, cuts=1000)
        wan21._open.side_effect = serve
        with self.assertRaisesRegex(store.ModelStoreError, "途中で止まりました"):
            self.download()
        self.assertLessEqual(self.cuts, 2 + store.MAX_RANGE_RETRIES)

    def test_no_connection_from_the_start_is_told_at_once(self):
        wan21._open.side_effect = URLError("down")
        with self.assertRaisesRegex(store.ModelStoreError, "通信に失敗しました"):
            self.download()
        self.assertEqual((wan21._open.call_count, self.clock), (1, 0))

    def test_cancel_works_while_waiting_for_the_line(self):
        self.cuts = 0

        def serve(artifact, start=0):
            if self.cuts:
                raise URLError("down")
            return self.cutting(artifact, start, cuts=1)
        wan21._open.side_effect = serve
        with self.assertRaises(store.ModelDownloadCancelled):
            self.download(cancel=lambda: self.clock > 10)
        self.assertLess(self.clock, 12)


class HeldTest(Case):
    """ウイルス対策などが、できたばかりのファイルを 60 秒つかむ。"""

    def held(self, real, seconds=60):
        since = []

        def call(*args, **options):
            since[:] = since or [self.clock]
            if self.clock - since[0] < seconds:
                raise PermissionError(13, "being used by another process")
            return real(*args, **options)
        return call

    def test_a_file_held_for_a_minute_is_waited_for_and_told(self):
        for name in ("commit_new_file", "_open_partial"):
            with self.subTest(name), patch.object(store, name, side_effect=self.held(getattr(store, name))):
                self.notes.clear()
                begun = self.clock
                with patch.dict(os.environ, {"LLM_HOME": str(self.base / name)}):
                    self.assertWhole(self.download())
                self.assertGreaterEqual(self.clock - begun, 60)
                self.assertLess(self.clock - begun, 62)
                self.assertEqual(self.notes, [store.HOLD_NOTE, ""])  # 使えるようになったら、知らせを消す
                self.assertEqual(self.places, [])

    def test_the_last_check_waits_too(self):
        real, calls = store._check, []
        slow = self.held(real)

        def check(root, artifact, cancel=None):
            calls.append(artifact.path)
            return (slow if len(calls) > len(self.data) else real)(root, artifact, cancel)
        with patch.object(store, "_check", side_effect=check):
            self.assertWhole(self.download())
        self.assertGreaterEqual(self.clock, 60)
        self.assertIn(store.HOLD_NOTE, self.notes)

    def test_waiting_can_be_cancelled(self):
        with patch.object(store, "commit_new_file", side_effect=self.held(store.commit_new_file)):
            with self.assertRaises(store.ModelDownloadCancelled):
                self.download(cancel=lambda: self.clock > 5)
        self.assertLess(self.clock, 6.1)

    def test_it_gives_up_after_two_minutes(self):
        with patch.object(store, "commit_new_file", side_effect=self.held(store.commit_new_file, 10**9)):
            with self.assertRaisesRegex(store.ModelStoreError, "ウイルス対策など"):
                self.download()
        self.assertEqual(self.clock, 120)

    def test_a_broken_file_is_set_aside_after_the_wait(self):
        path = self.base / "weights.safetensors"
        path.write_bytes(b"broken")
        told = []
        with patch.object(store.os, "rename", side_effect=self.held(os.rename)):
            kept = store.set_aside(path, tell=lambda: told.append(True))
        self.assertEqual((kept.read_bytes(), told), (b"broken", [True]))
        self.assertGreaterEqual(self.clock, 60)


if __name__ == "__main__":
    unittest.main()
