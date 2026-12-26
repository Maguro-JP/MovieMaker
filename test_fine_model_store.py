"""「きれいな絵」のモデルの取得、照合、続きからの取得、使える PC の見分け、片付け。通信は代わりの物で受ける。"""
from dataclasses import replace
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import cleanup, fine_model_store as fine, fine_picture, model_repair
from moviemaker import video_model_store as store

HERE = Path(__file__).resolve().parent
TOTAL_MEMORY = fine.total_memory  # 試験の間は差し替えるので、本物を控えておく


class Answer(io.BytesIO):
    """配布元の応答の代わり。"""

    def __init__(self, data, start, url):
        super().__init__(data[start:])
        self.status, self.url = 206 if start else 200, url
        self.headers = {"Content-Length": str(len(data) - start)}
        if start:
            self.headers["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"

    def geturl(self):
        return self.url


class FineStoreTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.data = {item.path: item.path.encode() * 3 for item in fine._FILES}
        small = tuple(replace(item, size=len(self.data[item.path]), sha256=hashlib.sha256(self.data[item.path]).hexdigest()) for item in fine._FILES)
        self.enterContext(mock.patch.object(fine, "_FILES", small))
        self.enterContext(mock.patch.object(fine, "total_memory", return_value=16 * 2 ** 30))
        self.asked = []

        def answer(url, headers):
            start = int(headers.get("Range", "bytes=0-").split("=")[1].split("-")[0])
            self.asked.append((url, start))
            item = next(item for item in small if f"/{item.source[0]}/resolve/{item.source[1]}/{item.name}?" in url)
            return Answer(self.data[item.path], start, url)
        self.net = self.enterContext(mock.patch.object(store, "_open_url", side_effect=answer))

    def fetch(self):
        return fine.download(confirmed_revision=fine.REVISION, cache=self.cache)

    def test_each_file_comes_from_its_own_publisher_and_lands_where_the_worker_reads(self):
        root = self.fetch()
        self.assertEqual({path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}, self.data)
        self.assertEqual({item.path for item in fine._FILES}, {getattr(fine_picture, name) for name in ("READER", "PAINTER", "STEADY", "WORDS", "SCREEN", "SCREEN_SHAPE")})
        self.assertEqual(len({url.split("/resolve/")[0] for url, _ in self.asked}), 3)
        self.assertTrue(fine.ready(self.cache))
        self.asked.clear()
        self.fetch()
        self.assertEqual(self.asked, [])  # そろっていれば、取りに行かない

    def test_a_stopped_download_continues_from_where_it_was(self):
        part = fine.snapshot_root(self.cache) / (fine_picture.PAINTER + ".part")
        part.parent.mkdir(parents=True)
        part.write_bytes(self.data[fine_picture.PAINTER][:7])
        self.assertFalse(fine.ready(self.cache))
        self.fetch()
        self.assertIn(7, [start for url, start in self.asked if "nf2-Q4_0" in url])
        self.assertTrue(fine.ready(self.cache))

    def test_a_different_file_is_refused(self):
        self.data[fine_picture.STEADY] = b"!" * len(self.data[fine_picture.STEADY])
        with self.assertRaisesRegex(store.ModelStoreError, "SHA-256"):
            self.fetch()
        self.assertFalse(fine.ready(self.cache))

    def test_only_an_agreed_download_starts(self):
        with self.assertRaises(store.ModelStoreError):
            fine.download(confirmed_revision="", cache=self.cache)
        self.net.assert_not_called()

    def test_the_worker_is_told_only_when_the_pc_can_use_it(self):
        """メモリーの足りない PC と、取得していない PC では渡さない。渡さなければ、これまでの絵のモデルで描く。"""
        env = {}
        fine.configure_worker(env, self.cache)
        self.assertEqual(env, {})
        root = self.fetch()
        for memory, told in ((4 * 2 ** 30, False), (5.8 * 2 ** 30, False), (7.7 * 2 ** 30, True), (6.2 * 2 ** 30, True), (15.7 * 2 ** 30, True), (None, True)):
            with self.subTest(memory=memory), mock.patch.object(fine, "total_memory", return_value=memory):
                env = {}
                fine.configure_worker(env, self.cache)
                self.assertEqual(env, {fine.KEY: str(root)} if told else {})
                self.assertEqual(fine.unfit_reason() == "", told)
        with mock.patch.object(fine, "total_memory", return_value=4 * 2 ** 30):
            self.assertIn("8 GB 以上", fine.unfit_reason())
            self.assertIn("約 4 GB", fine.unfit_reason())
        env = {fine.KEY: "自分で決めた場所"}
        fine.configure_worker(env, self.cache)
        self.assertEqual(env, {fine.KEY: "自分で決めた場所"})

    def test_this_pc_tells_its_memory(self):
        with mock.patch.object(fine, "total_memory", TOTAL_MEMORY):
            self.assertGreater(fine.total_memory(), 2 ** 29)

    def test_a_damaged_file_is_set_aside_and_fetched_again(self):
        """重みが壊れて描けなかったあと、その 1 つだけを取り直す。"""
        root = self.fetch()
        (root / fine_picture.SCREEN).write_bytes(b"!" * len(self.data[fine_picture.SCREEN]))
        with mock.patch.object(model_repair, "hub_folder", return_value=self.cache):
            text = model_repair.repair({"engine": "drawing", "prompt": "a cat"}, {fine.KEY: str(root)})
        self.assertIn("diffusion_pytorch_model.safetensors", text)
        self.assertFalse(fine.ready(self.cache))
        self.asked.clear()
        self.fetch()
        self.assertEqual([url.split("/")[-1].split("?")[0] for url, _ in self.asked], ["diffusion_pytorch_model.safetensors"])

    def test_the_model_can_be_removed_in_the_cleanup(self):
        root = self.fetch()
        # 1 MB より小さい一式は、設定のファイルだけの置き場とみなして出さないので、大きさを足す
        with (root / fine_picture.PAINTER).open("ab") as grown:
            grown.write(b"\0" * 1_100_000)
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop(fine.KEY, None)
        where = cleanup.Places(hub=str(self.cache))
        found = [item for item in cleanup.models(where, lambda: None) if item.root == str(root)]
        self.assertEqual([item.title for item in found], ["NitroFusion2（AI 作画のきれいな絵）"])
        with mock.patch.dict(os.environ, {fine.KEY: str(root)}):  # 自分で選んで使っている間は、消す物に並べない
            self.assertEqual([item for item in cleanup.models(where, lambda: None) if item.root == str(root)], [])
        self.assertEqual([outcome.error for outcome in cleanup.remove(found)], [None])
        self.assertFalse(root.exists())


class FineScreenTest(unittest.TestCase):
    def test_a_pc_without_enough_memory_reads_why_before_fetching(self):
        from moviemaker import model_download_view as view
        for memory, words in ((8 * 2 ** 30, False), (4 * 2 ** 30, True)):
            with mock.patch.object(fine, "total_memory", return_value=memory):
                self.assertEqual("8 GB 以上" in view.fine_profile().description, words)

    def test_the_worker_file_travels_with_the_app(self):
        """AI 用の Python は、アプリの中の写しではなく、ファイルのまま置いた物を読む。"""
        self.assertIn('("moviemaker/fine_picture.py", "moviemaker")', (HERE / "MovieMaker.spec").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
