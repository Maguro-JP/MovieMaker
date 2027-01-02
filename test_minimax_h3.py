"""資料絵から動画（MiniMax H3）の取得、動かす道具への渡し方、止め方、失敗の伝え方、画面のつながり。

本物の重みと道具（sd-cli.exe）は、取得も実行もしない。道具の代わりに、小さい Python のスクリプトを動かす。
"""
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from moviemaker import (ai_movie, chat_video, cleanup, first_setup, generate_ai, local_video, long_movie, minimax_h3 as h3,
                        minimax_h3_model_store as model, model_download_view, model_repair, pipeline, video_model_store as store, video_preflight)
from moviemaker.instruction import Request
from test_fine_model_store import Answer

app = QApplication.instance() or QApplication([])
HERE = Path(__file__).resolve().parent
START = h3._start  # 試験の間は差し替えるので、本物を控えておく

# 道具の代わり。受けた引数とカレントを書き残し、決められたふるまいをする
FAKE = r'''
import json, os, shutil, sys, time
here = os.listdir(".")
with open(os.environ["H3_FAKE_TOLD"], "w", encoding="utf-8") as out:
    json.dump(dict(args=sys.argv[1:], files=sorted(here), first=open("first.png", "rb").read()[:8].hex() if "first.png" in here else ""), out)
does = os.environ.get("H3_FAKE", "ok")
def say(text):
    sys.stderr.write(text)
    sys.stderr.flush()
if sys.argv[1:] == ["--version"]:
    sys.exit(7 if does == "broken" else 0)
say("[I] loading\n\r  |=====>     | 50/100 - 1.20GB/s")
if does == "memory":
    say("\n[E] ggml_backend_cuda_buffer_type_alloc_buffer: failed to allocate CUDA0 buffer of size 123\n")
    sys.exit(1)
if does == "crash":
    say("\n[E] something went wrong\n")
    sys.exit(3)
time.sleep(.4)
say("\n\r  |===>       | 2/6 - 1.23s/it")
if does == "hang":
    time.sleep(60)
time.sleep(.4)
say("\r  |==========>| 6/6 - 1.23s/it\n\r  |==>  | 3/9 - 2.00it/s")
if does != "nothing":
    shutil.copyfile(os.environ["H3_FAKE_" + ("BLACK" if does == "black" else "SHORT" if does == "short" else "MOVIE")], "out.avi")
sys.exit(1 if does == "late" else 0)
'''


def zipped(files):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as out:
        for name, body in files.items():
            out.writestr(name, body)
    return data.getvalue()


class Base(unittest.TestCase):
    """小さい中身の一式。通信は代わりの物で受ける。"""

    def setUp(self):
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.data = {item.path: item.path.encode() * 3 for item in model._FILES}
        self.data[model.TOOL_ZIP] = zipped({"build/sd-cli.exe": FAKE, "build/ggml.dll": "main", "build/both.dll": "main", "other/x.dll": "no", "../evil.dll": "no"})
        self.data[model.CUDA_ZIP] = zipped({"cublas64_12.dll": "cuda", "sub/cudart64_12.dll": "cuda", "both.dll": "cuda", "readme.txt": "no"})
        small = tuple(replace(item, size=len(self.data[item.path]), sha256=hashlib.sha256(self.data[item.path]).hexdigest()) for item in model._FILES)
        self.official = model._FILES
        self.enterContext(mock.patch.multiple(model, _FILES=small, _TOOLS=small[:2], UNPACKED_BYTES=1))
        self.asked = []

        def answer(url, headers, refuse=None):
            start = int(headers.get("Range", "bytes=0-").split("=")[1].split("-")[0])
            self.asked.append(url)
            item = next(item for item in small if (f"/{item.source[0]}/resolve/{item.source[1]}/{item.name or item.path}?" in url if item.source
                                                   else url == model._RELEASE + item.path.split("/")[-1]))
            return Answer(self.data[item.path], start, url)
        self.net = self.enterContext(mock.patch.object(store, "_open_url", side_effect=answer))
        self.told = self.cache / "told.json"
        self.enterContext(mock.patch.dict(os.environ, H3_FAKE_TOLD=str(self.told), H3_FAKE="ok"))
        os.environ.pop(model.KEY, None)
        self.enterContext(mock.patch.object(h3, "_start", lambda command, **how: START([sys.executable, *command], **how)))
        self.enterContext(mock.patch("moviemaker.model_paths.hub_folder", return_value=self.cache))
        self.enterContext(mock.patch.object(model_repair, "hub_folder", return_value=self.cache))

    def fetch(self):
        return model.download(confirmed_revision=model.REVISION, cache=self.cache)

    def usable_pc(self, **changes):
        given = dict(absent=False, known="", memory=32 * 2 ** 30, windows=True, cards=()) | changes
        self.enterContext(mock.patch.object(h3, "WINDOWS", given["windows"]))
        self.enterContext(mock.patch.multiple(video_preflight, nvidia_absent=lambda: given["absent"], known_blocked=lambda: given["known"],
                                              inspect_nvidia=lambda: given["cards"]))
        self.enterContext(mock.patch("moviemaker.fine_model_store.total_memory", return_value=given["memory"]))


class StoreTest(Base):
    def test_the_list_is_the_official_one(self):
        self.assertEqual(sum(item.size for item in self.official if item.source), 44_560_936_936)
        self.assertEqual([item.size for item in self.official if not item.source], [450_331_959, 563_452_046])
        self.assertEqual(model.TOTAL_BYTES, sum(item.size for item in self.official))
        self.assertTrue(all(len(item.sha256) == 64 for item in self.official))

    def test_the_tool_comes_first_and_each_file_from_its_own_publisher(self):
        root = self.fetch()
        self.assertEqual([url.split("/")[2] for url in self.asked], ["github.com"] * 2 + ["huggingface.co"] * 5)
        self.assertEqual(sum("/leejet/MiniMax-H3-GGUF/resolve/eee1dd2f" in url for url in self.asked), 1)
        for item in model._FILES:
            self.assertEqual((root / item.path).read_bytes(), self.data[item.path])
        self.assertEqual(model.verified_root(self.cache), root)
        model.require_complete(root)
        self.asked.clear()
        self.fetch()
        self.assertEqual(self.asked, [])

    def test_only_the_wanted_parts_of_the_zips_are_taken_out(self):
        root = self.fetch()
        folder = root / model.UNPACKED
        taken = {path.name: path.read_text() for path in model.unpacked_files(root) if path.suffix == ".dll"}
        self.assertEqual(taken, {"ggml.dll": "main", "both.dll": "main", "cublas64_12.dll": "cuda", "cudart64_12.dll": "cuda"})
        self.assertEqual({path.name for path in folder.iterdir()} - set(taken), {model.TOOL, model._LISTING})
        self.assertTrue(model._lock_path(root).is_file())
        self.assertFalse(list(self.cache.rglob("evil.dll")))
        (folder / "ggml.dll").unlink()  # ウイルス対策に消された。通信をせずに出し直す
        self.asked.clear()
        self.assertEqual(model.ready_tool(root), folder / model.TOOL)
        self.assertTrue((folder / "ggml.dll").is_file())
        self.assertEqual(self.asked, [])

    def test_same_size_extracted_tool_and_dll_recover_from_the_checked_zips(self):
        root = self.fetch()
        folder = root / model.UNPACKED
        self.asked.clear()
        for name in (model.TOOL, "ggml.dll"):
            with self.subTest(name=name):
                path = folder / name
                original = path.read_bytes()
                before = path.stat()
                path.write_bytes(b"!" * len(original))
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                self.assertEqual(path.stat().st_size, before.st_size)
                self.assertEqual(model.verified_root(self.cache), root)  # downloads still complete
                self.assertEqual(model.ready_tool(root), folder / model.TOOL)
                self.assertEqual(path.read_bytes(), original)
        self.assertEqual(self.asked, [])
        for item in model._FILES:
            self.assertEqual((root / item.path).read_bytes(), self.data[item.path])
        self.assertEqual(h3.tool_fault(folder / model.TOOL), "")

    def test_legacy_size_only_listing_is_replaced_with_checked_content(self):
        root = self.fetch()
        folder = root / model.UNPACKED
        path = folder / model._LISTING
        listing = json.loads(path.read_text(encoding="utf-8"))
        listing["files"] = {name: item["size"] for name, item in listing["files"].items()}
        path.write_text(json.dumps(listing), encoding="utf-8")
        (folder / "ggml.dll").write_text("evil")
        self.asked.clear()
        model.ready_tool(root)
        self.assertEqual((folder / "ggml.dll").read_text(), "main")
        self.assertEqual(json.loads(path.read_text())["files"]["ggml.dll"]["sha256"], hashlib.sha256(b"main").hexdigest())
        self.assertEqual(self.asked, [])

    def test_same_size_extracted_corruption_and_bad_zip_refuses_without_replacing(self):
        root = self.fetch()
        folder = root / model.UNPACKED
        exe = folder / model.TOOL
        bad = b"!" * exe.stat().st_size
        exe.write_bytes(bad)
        archive = root / model.TOOL_ZIP
        archive.write_bytes(b"!" * archive.stat().st_size)
        self.asked.clear()
        with self.assertRaisesRegex(store.ModelStoreError, "動かす道具のファイルが不足または破損"):
            model.ready_tool(root)
        self.assertEqual(exe.read_bytes(), bad)
        self.assertEqual(self.asked, [])

    def test_cancel_during_repair_preserves_weights_and_can_retry(self):
        root = self.fetch()
        folder = root / model.UNPACKED
        exe = folder / model.TOOL
        exe.write_bytes(b"!" * exe.stat().st_size)
        before = (folder / model._LISTING).read_bytes()
        real = zipfile.ZipFile.open
        stopped = threading.Event()
        def opening(self, *args, **kwargs):
            stopped.set()
            return real(self, *args, **kwargs)
        self.asked.clear()
        with mock.patch.object(zipfile.ZipFile, "open", opening):
            with self.assertRaises(store.ModelDownloadCancelled):
                model.ready_tool(root, stopped.is_set)
        self.assertEqual((folder / model._LISTING).read_bytes(), before)
        self.assertIsNone(model._unpacked(root, verify=True))
        self.assertFalse(list(folder.glob(".h3-*.part")))
        self.assertEqual(model.ready_tool(root), exe)
        self.assertEqual(exe.read_bytes(), FAKE.encode())
        for item in model._FILES:
            self.assertEqual((root / item.path).read_bytes(), self.data[item.path])
        self.assertEqual(self.asked, [])

    def test_concurrent_repair_uses_one_extraction_and_valid_tool(self):
        root = self.fetch()
        folder = root / model.UNPACKED
        exe = folder / model.TOOL
        exe.write_bytes(b"!" * exe.stat().st_size)
        self.asked.clear()
        from concurrent.futures import ThreadPoolExecutor
        barrier = threading.Barrier(2)
        def use():
            barrier.wait(timeout=3)
            return model.ready_tool(root)
        with mock.patch.object(model, "_members", wraps=model._members) as members, ThreadPoolExecutor(2) as pool:
            results = [pool.submit(use) for _ in range(2)]
            self.assertEqual([f.result(timeout=5) for f in results], [exe, exe])
            self.assertEqual(members.call_count, 1)
        self.assertEqual(exe.read_bytes(), FAKE.encode())
        self.assertFalse(list(folder.glob(".h3-*.part")))
        self.assertEqual(self.asked, [])

    def test_model_removal_does_not_split_the_repair_lock(self):
        from moviemaker import model_manage
        root = self.fetch()
        lock_path = model._lock_path(root)
        before = lock_path.stat()
        # Simulate an already-admitted removal with no active FetchMark check left.
        with model._repair_lock(root, None):
            outcome = model_manage.remove(model_manage.usage("minimax-h3", self.cache))
            self.assertFalse(outcome.refused)
            self.assertFalse(outcome.left)
            self.assertFalse(root.exists())
            self.assertEqual(lock_path.stat().st_ino, before.st_ino)
            with lock_path.open("r+b") as second:
                self.assertFalse(model._try_repair_lock(second))
        self.fetch()
        self.assertEqual(lock_path.stat().st_ino, before.st_ino)
        self.assertEqual(h3.tool_fault(root / model.UNPACKED / model.TOOL), "")

    def test_repair_lock_does_not_write_a_foreign_file_or_alias(self):
        root = self.fetch()
        exe = root / model.UNPACKED / model.TOOL
        bad = b"!" * exe.stat().st_size
        exe.write_bytes(bad)
        lock = model._lock_path(root)
        lock.write_bytes(b"someone else's data")
        self.asked.clear()
        with self.assertRaisesRegex(store.ModelStoreError, "印が通常のファイルではありません"):
            model.ready_tool(root)
        self.assertEqual(lock.read_bytes(), b"someone else's data")
        self.assertEqual(exe.read_bytes(), bad)
        lock.unlink()
        foreign = self.cache / "foreign.txt"
        foreign.write_bytes(b"")
        try:
            os.link(foreign, lock)
        except OSError:
            self.skipTest("hard links unavailable on test filesystem")
        with self.assertRaisesRegex(store.ModelStoreError, "印が通常のファイルではありません"):
            model.ready_tool(root)
        self.assertEqual(foreign.read_bytes(), b"")
        self.assertEqual(exe.read_bytes(), bad)
        self.assertEqual(self.asked, [])

    def test_repair_lock_rejects_symlink(self):
        root = self.fetch()
        exe = root / model.UNPACKED / model.TOOL
        bad = b"!" * exe.stat().st_size
        exe.write_bytes(bad)
        lock = model._lock_path(root)
        lock.unlink()
        foreign = self.cache / "foreign.txt"
        foreign.write_bytes(b"")
        try:
            lock.symlink_to(foreign)
        except OSError:
            self.skipTest("symlinks require permission on some Windows PCs")
        self.asked.clear()
        with self.assertRaisesRegex(store.ModelStoreError, "印が通常のファイルではありません"):
            model.ready_tool(root)
        self.assertTrue(lock.is_symlink())
        self.assertEqual(foreign.read_bytes(), b"")
        self.assertEqual(exe.read_bytes(), bad)
        self.assertEqual(self.asked, [])

    def test_healthy_tool_needs_no_write_and_size_check_does_not_hash(self):
        root = self.fetch()
        self.asked.clear()
        with mock.patch.object(model, "_repair_folder", side_effect=AssertionError("must not write")):
            self.assertEqual(model.ready_tool(root), root / model.UNPACKED / model.TOOL)
        with mock.patch.object(store, "_check", side_effect=AssertionError("must not hash")):
            self.assertEqual(model._unpacked(root), root / model.UNPACKED / model.TOOL)
            model.require_complete(root)
        self.assertEqual(self.asked, [])

    def test_lock_unavailable_and_cancel_while_waiting_do_not_repair(self):
        root = self.fetch()
        folder = root / model.UNPACKED
        exe = folder / model.TOOL
        bad = b"!" * exe.stat().st_size
        exe.write_bytes(bad)
        original_listing = (folder / model._LISTING).read_bytes()
        self.asked.clear()
        with mock.patch.object(model, "_try_repair_lock", side_effect=store.ModelStoreError("ロックを取得できません")):
            with self.assertRaisesRegex(store.ModelStoreError, "ロック"):
                model.ready_tool(root)
        stopped = threading.Event()
        def busy(_file):
            stopped.set()
            return False
        with mock.patch.object(model, "_try_repair_lock", side_effect=busy):
            with self.assertRaises(store.ModelDownloadCancelled):
                model.ready_tool(root, stopped.is_set)
        self.assertEqual(exe.read_bytes(), bad)
        self.assertEqual((folder / model._LISTING).read_bytes(), original_listing)
        self.assertEqual(model.ready_tool(root), exe)
        self.assertEqual(exe.read_bytes(), FAKE.encode())
        self.assertEqual(self.asked, [])

    def test_retry_with_complete_weights_does_not_claim_they_were_not_fetched(self):
        root = self.fetch()
        exe = root / model.UNPACKED / model.TOOL
        exe.write_bytes(b"!" * exe.stat().st_size)
        self.asked.clear()
        with mock.patch.object(model, "os", mock.Mock(wraps=os)) as here:
            here.name = "nt"
            self.assertEqual(self.fetch(), root)
            self.assertEqual(h3.tool_fault(exe), "")
            # A real platform/startup fault after valid extraction is distinct from missing weights.
            with mock.patch.object(h3, "tool_fault", return_value="起動できませんでした。"):
                with self.assertRaisesRegex(store.ModelStoreError, "取得済みの重みは残しています"):
                    self.fetch()
        self.assertEqual(self.asked, [])

    def test_preflight_fault_with_partial_weights_reports_only_this_attempt(self):
        root = self.fetch()
        weight = root / model.MAIN
        weight.write_bytes(b"incomplete")
        self.asked.clear()
        with mock.patch.object(model, "os", mock.Mock(wraps=os)) as here, mock.patch.object(h3, "tool_fault", return_value="起動できませんでした。"):
            here.name = "nt"
            with self.assertRaisesRegex(store.ModelStoreError, "今回、重み.*既存ファイルは残しています"):
                self.fetch()
        self.assertEqual(weight.read_bytes(), b"incomplete")
        self.assertEqual(self.asked, [])

    def test_a_changed_zip_is_neither_kept_nor_run(self):
        good = self.data[model.TOOL_ZIP]
        self.data[model.TOOL_ZIP] = b"!" * len(good)
        with self.assertRaisesRegex(store.ModelStoreError, "SHA-256"):
            self.fetch()
        self.data[model.TOOL_ZIP] = good
        root = self.fetch()
        (root / model.TOOL_ZIP).write_bytes(b"!" * len(good))
        (root / model.UNPACKED / model._LISTING).unlink()
        with self.assertRaisesRegex(store.ModelStoreError, "破損"):
            model.ready_tool(root)

    def test_a_pc_that_cannot_start_the_tool_does_not_fetch_the_weights(self):
        with mock.patch.object(h3, "tool_fault", return_value="起動できませんでした。"), mock.patch.object(model, "os", mock.Mock(wraps=os)) as here:
            here.name = "nt"
            with self.assertRaisesRegex(store.ModelStoreError, "まだ取得していません"):
                self.fetch()
        self.assertEqual(len(self.asked), 2)

    def test_the_space_for_the_unpacked_tool_is_counted(self):
        need = sum(item.size for item in model._FILES)
        for free, enough in ((need, False), (need + 1, True)):
            with mock.patch.object(model.shutil, "disk_usage", return_value=mock.Mock(free=free)):
                if enough:
                    model._require_space(model.snapshot_root(self.cache))
                else:
                    with self.assertRaisesRegex(store.ModelStoreError, "空き容量"):
                        self.fetch()
        self.net.assert_not_called()

    def test_only_an_agreed_download_starts_and_a_stop_is_a_stop(self):
        with self.assertRaises(store.ModelStoreError):
            model.download(confirmed_revision="", cache=self.cache)
        with self.assertRaises(store.ModelDownloadCancelled):
            model.download(confirmed_revision=model.REVISION, cache=self.cache, cancel=lambda: True)
        self.net.assert_not_called()

    def test_the_tool_may_come_only_from_the_release(self):
        for url, passes in ((model._RELEASE + "a.zip", True), ("https://release-assets.githubusercontent.com/x", True), ("http://github.com/x", False),
                            ("https://github.com.evil.example/x", False), ("https://user@github.com/x", False), ("https://huggingface.co/x", False),
                            ("https://github.com:8443/x", False)):
            self.assertEqual(model._from_release(url), passes, url)
        redirect = store._HubRedirect(lambda url: self.assertTrue(model._from_release(url), url))
        with self.assertRaises(AssertionError):
            redirect.redirect_request(mock.Mock(), None, 302, "", {}, "https://evil.example/x")
        self.net.side_effect = lambda url, headers, refuse=None: Answer(self.data[model.TOOL_ZIP], 0, "https://evil.example/x")
        with self.assertRaises(store.ModelStoreError):
            model._open(model._TOOLS[0])

    def test_the_app_knows_the_folder_and_can_clean_it(self):
        root = self.fetch()
        self.assertEqual(local_video.identify(root), "h3")
        with (root / model.MAIN).open("ab") as grown:
            grown.truncate(2_000_000)  # 1 MB より小さい一式は出さない
        where = mock.Mock(hub=self.cache, spares=(), shared=False, model_paths=(), using=frozenset(), last_used={})
        found = [item for item in cleanup.models(where, lambda: None) if "MiniMax H3" in item.title]
        self.assertEqual(len(found), 1)
        self.assertIn(str(Path(model.UNPACKED) / model.TOOL), found[0].names)

    def test_a_damaged_weight_is_found_after_a_crash(self):
        root = self.fetch()
        (root / model.SCREEN).write_bytes(b"!" * len(self.data[model.SCREEN]))
        said = h3._why(3, "something", root, lambda: None, lambda *_: None)
        self.assertIn(Path(model.SCREEN).name, said)


class MakeTest(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.place = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.place.cleanup)
        for name, picture, frames in (("MOVIE", "testsrc=s=864x480:r=24", h3.FRAMES), ("SHORT", "testsrc=s=864x480:r=24", 40), ("BLACK", "color=black:s=864x480:r=24", h3.FRAMES)):
            pipeline.ffmpeg_run(["-v", "error", "-f", "lavfi", "-i", picture, "-frames:v", str(frames), "-c:v", "rawvideo", "-pix_fmt", "bgr24",
                                 str(Path(cls.place.name) / f"{name}.avi")], check=True)

    def setUp(self):
        super().setUp()
        self.usable_pc()
        self.enterContext(mock.patch.dict(os.environ, {f"H3_FAKE_{name}": str(Path(self.place.name) / f"{name}.avi") for name in ("MOVIE", "SHORT", "BLACK")}))
        self.root = self.fetch()
        self.picture = self.cache / "資料 絵.png"
        image = QImage(1600, 900, QImage.Format.Format_ARGB32)
        image.fill(0)  # 透明
        image.save(str(self.picture))
        self.movie = self.cache / "できた.mp4"
        self.stages = []

    def request(self, prompt="a cat waves its hand", **changes):
        return replace(Request(prompt, None, 3, 24, str(self.movie), size=(864, 480), engine="h3", seed=77, reference=str(self.picture), model_path=str(self.root)), **changes)

    def make(self, does="ok", check=lambda: None, **changes):
        self.stages.clear()
        with mock.patch.dict(os.environ, H3_FAKE=does):
            return ai_movie.generate(self.request(**changes), str(self.movie), check, lambda title, detail: self.stages.append((title, detail)))

    def test_the_tool_gets_the_planned_arguments_in_a_working_folder(self):
        frame = self.make()
        told = json.loads(self.told.read_text(encoding="utf-8"))
        at = lambda name: str(self.root / name)
        self.assertEqual(told["args"], [
            "-M", "dgl", "--script", "minimax_h3.dgl", "--dgl-arg", "model_path=" + at(model.MAIN), "--dgl-arg", "text_path=" + at(model.READER),
            "--dgl-arg", "vae_path=" + at(model.SCREEN), "--dgl-arg", "audio_vae_path=" + at(model.SOUND),
            "--dgl-arg", "lora_paths=" + json.dumps([at(model.FAST)], ensure_ascii=False), "--dgl-arg", 'first_frame_paths=["first.png"]',
            "--dgl-arg", "prompt=a cat waves its hand", "--dgl-arg", "seed=77", "--dgl-arg", "width=864", "--dgl-arg", "height=480",
            "--dgl-arg", "frames=124", "--dgl-arg", "output_path=out.avi"])
        self.assertTrue({"first.png", "minimax_h3.dgl"} <= set(told["files"]))
        self.assertEqual(told["first"], "89504e470d0a1a0a")
        self.assertEqual((frame.width, frame.height), (864, 480))
        from moviemaker.cutting import probe
        self.assertAlmostEqual(probe(str(self.movie)).duration, 3, delta=.05)

    def test_a_full_drive_while_readying_the_tool_names_the_model_folder(self):
        """道具は、モデルの保存先に出し直す。空きが無いときに、作業用のフォルダーを指すと、違うドライブを片付けさせる。"""
        import errno
        import tempfile
        with mock.patch.object(model, "ready_tool", side_effect=OSError(errno.ENOSPC, "No space left on device")):
            with self.assertRaises(ValueError) as caught:
                self.make()
        self.assertIn(str(self.root), str(caught.exception))
        self.assertNotIn(f"（{tempfile.gettempdir()}）", str(caught.exception))

    def test_the_progress_reaches_the_screen(self):
        self.make()
        shown = [detail for title, detail in self.stages if title == h3.NAME]
        for text in ("モデルを読み込んでいます（50%）。", "2 / 6 ステップ", "描き終えました。映像に直しています。"):
            self.assertEqual(shown.count(text), 1, shown)
        self.assertFalse([text for text in shown if "/ 9" in text])

    def test_the_stop_button_stops_the_tool(self):
        class Stop(Exception):
            pass
        started = []

        def start(command, **how):
            started.append(START([sys.executable, *command], **how))
            return started[-1]
        asked = threading.Event()

        def check():
            if any("2 / 6" in detail for _, detail in self.stages):
                asked.set()
                raise Stop
        began = time.monotonic()
        with mock.patch.object(h3, "_start", start), self.assertRaises(Stop):
            self.make("hang", check)
        self.assertTrue(asked.is_set())
        self.assertLess(time.monotonic() - began, 30)
        self.assertIsNotNone(started[-1].poll())
        self.assertFalse(self.movie.exists())

    def test_each_failure_tells_its_reason(self):
        for does, words in (("memory", "メモリーが足りず"), ("crash", "終了コード 3"), ("nothing", "途中で止まりました"), ("short", "途中で止まりました"), ("black", "黒い")):
            with self.subTest(does), self.assertRaisesRegex(RuntimeError, words):
                self.make(does)
        self.make("late")  # 映像を書き終えたあとの後始末で落ちただけなら、できた映像を捨てない
        self.assertTrue(self.movie.is_file())

    def test_a_refused_tool_tells_what_to_allow(self):
        with mock.patch.object(h3, "_start", side_effect=PermissionError(13, "denied")):
            with self.assertRaisesRegex(RuntimeError, "許可してから"):
                self.make()
            self.assertIn("許可してから", h3.tool_fault(self.root / model.UNPACKED / model.TOOL))
        self.assertEqual(h3.tool_fault(self.root / model.UNPACKED / model.TOOL), "")
        with mock.patch.dict(os.environ, H3_FAKE="broken"):
            self.assertIn("終了コード 7", h3.tool_fault(self.root / model.UNPACKED / model.TOOL))

    def test_a_japanese_order_is_put_into_english_first(self):
        def worker(folder, check, stage, config):
            self.assertEqual((config["engine"], config["prompt"]), ("translate", "猫が手を振る"))
            with mock.patch.object(generate_ai, "translate", return_value="A cat waves."):
                generate_ai.main(config)
        with mock.patch.object(ai_movie, "run_on_cpu", side_effect=worker):
            self.make(prompt="猫が手を振る")
        self.assertIn("prompt=A cat waves.", json.loads(self.told.read_text(encoding="utf-8"))["args"])

    def test_the_picture_is_turned_into_the_first_frame(self):
        from moviemaker.pngcodec import read_png
        h3.write_picture(self.picture, self.cache / "first.png", (480, 864))
        width, height, rgb = read_png(str(self.cache / "first.png"))
        self.assertEqual((width, height, min(rgb)), (480, 864, 255))  # 透明な所は白

    def test_a_length_the_model_cannot_make_is_refused(self):
        with self.assertRaisesRegex(ValueError, "5秒"):
            self.make(seconds=6)
        self.assertEqual(ai_movie.frame_count("h3", 5) % 17, 5)


class PcTest(Base):
    def test_a_pc_that_cannot_run_it_is_told_why(self):
        root = self.fetch()
        for changes, words in ((dict(windows=False), "Windows 版だけ"), (dict(absent=True), "NVIDIA の GPU が見つからない"), (dict(known="old_driver"), "ドライバーが古い"),
                               (dict(known="gpu_model"), "世代が古い"), (dict(memory=8 * 2 ** 30), "16 GB 以上"), ({}, "")):
            with self.subTest(changes):
                self.usable_pc(**changes)
                self.assertIn(words, h3.refusal(str(root)))
                self.assertEqual(bool(h3.refusal(str(root))), bool(words))
                self.assertEqual("この PC では動きません" in model_download_view.h3_profile().description, bool(words))

    def test_a_small_gpu_is_refused_before_the_work(self):
        self.usable_pc(cards=(video_preflight.NvidiaDevice("GT 1030", 2048, 2000),))
        with self.assertRaisesRegex(ValueError, "VRAM が 4 GB 以上"):
            h3._require_vram()
        self.usable_pc(cards=(video_preflight.NvidiaDevice("RTX", 4096, 4000),))
        h3._require_vram()

    def test_a_missing_model_leads_to_the_terms(self):
        """「まとめて準備」で黙って取得させない。使えない地域があるので、利用条件を見せてから取る。"""
        self.usable_pc()
        self.assertIn("利用条件", h3.refusal(""))
        self.assertIn("モデル一覧", h3.refusal(""))


class ScreenTest(Base):
    def test_the_consent_shows_the_terms_the_size_and_what_is_not_checked(self):
        from moviemaker.model_download_view import ModelDownloadView, h3_profile
        dialog = ModelDownloadView(None, cache=str(self.cache), profile=h3_profile())
        self.addCleanup(dialog.close)
        text = dialog.profile.description + dialog.profile.consent_text
        for words in ("米国、EU、英国、韓国", model.LICENSE_URL, "44.6 GB", "約 1 GB", "32 GB", "この組み込みは GPU の実機で確かめていません", "利用条件"):
            self.assertIn(words, text)
        self.assertFalse(dialog.download.isEnabled())
        dialog.consent.setChecked(True)
        self.assertTrue(dialog.download.isEnabled())

    def test_a_picture_and_a_sentence_become_a_request_of_this_model(self):
        picture = self.cache / "絵.png"
        for size, wanted in (((1600, 900), (864, 480)), ((900, 1600), (480, 864)), ((800, 800), (640, 640))):
            image = QImage(*size, QImage.Format.Format_RGB32)
            image.fill(0x336699)
            image.save(str(picture))
            req = chat_video.request(picture, "犬が走る 12秒", "out.mp4", engine="h3", fps=24)
            self.assertEqual((req.engine, req.size, req.seconds, req.fps), ("h3", wanted, 12, 24))
            self.assertFalse(any(side % 32 for side in req.size))
        self.assertTrue(long_movie.goes_on(req))
        self.assertTrue(all(seconds <= h3.SECONDS for _, seconds in long_movie.parts_of(req)))

    def test_the_chat_refuses_before_it_starts_and_does_not_fetch(self):
        from moviemaker.desktop import Editor
        settings = QSettings(str(self.cache / "s.ini"), QSettings.Format.IniFormat)
        window = Editor(settings=settings)
        self.addCleanup(window.close)
        window.video_mode.setCurrentIndex(window.video_mode.findData("h3"))
        window._choose_model()
        self.assertIn("米国、EU、英国、韓国", window.model_note.text())
        self.assertFalse(window.output_rate.isEnabled())
        self.assertEqual(window._video_fps(), 24)
        self.usable_pc()
        with mock.patch("moviemaker.getting_started.offer_setup") as offered:
            window.start_instruction(Request("犬が走る", None, 3, 24, str(self.cache / "o.mp4"), size=(864, 480), engine="h3", reference="x.png"))
        offered.assert_not_called()
        self.assertIsNone(window._instruction_job)
        self.assertIn("利用条件", window.instructions.explanation.text())

    def test_the_prepared_list_has_no_gpu_parts(self):
        with mock.patch("moviemaker.getting_started.ai_state", return_value=("", "")), mock.patch("moviemaker.getting_started.needs_setup", return_value=True):
            self.usable_pc()
            plan = first_setup.Plan("h3", japanese=False, model_path=str(self.cache))
        self.assertEqual(plan.kind, "cpu")

    def test_the_script_travels_with_the_app(self):
        self.assertIn('("moviemaker/minimax_h3.dgl", "moviemaker")', (HERE / "MovieMaker.spec").read_text(encoding="utf-8"))
        script = h3.SCRIPT.read_text(encoding="ascii")
        self.assertIn("Copyright (c) 2023 leejet", script)
        self.assertIn('codec = "rgb"', script)
        sigmas = script.split("tensor::vector([1.0,")[1].split("]")[0].split(",")
        self.assertEqual(len(sigmas), h3.STEPS)
        for name in ("model_path", "text_path", "vae_path", "audio_vae_path", "lora_paths", "first_frame_paths", "output_path", "prompt", "seed", "width", "height", "frames"):
            self.assertRegex(script, rf"(?m)^    {name} = ")


if __name__ == "__main__":
    unittest.main()
