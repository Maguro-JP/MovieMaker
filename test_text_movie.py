"""文章から作る動画モデル Wan 2.2 A14B を、選べて、取得した物で作り、前の版の設定と動画も使い続けられることを確かめる。"""
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from moviemaker import (cleanup, first_setup, getting_started, local_video, model_catalog_view, model_download_view,
                        wan21_model_store, wan22_model_store, wan_a14b, video_model_store, wan_a14b_model_store as model)
from moviemaker.desktop import Editor, _downloaded_video_folder
from moviemaker.instruction import Instructions, Request
from moviemaker.story import CANVASES, ENGINES, SIZES, scene_limit
from moviemaker.story_view import StoryView

app = QApplication.instance() or QApplication([])


def placed(folder):
    """モデルの保存先を folder の下にする環境変数と、その保存先。

    HF_HUB_CACHE では、Windows の既定の保存先が先に使われ、試験の置いたファイルが見つからない。"""
    folder = Path(folder).resolve()
    return {"LLM_HOME": str(folder), "ATELIER_HOME": str(folder)}, folder / "huggingface"


class TextMovieTest(unittest.TestCase):
    def setUp(self):
        places, self.root = placed(self.enterContext(TemporaryDirectory()))
        self.root.mkdir()
        self.settings = QSettings(str(self.root / "s.ini"), QSettings.Format.IniFormat)
        self.enterContext(patch.dict(os.environ, places))
        for name in ("MOVIEMAKER_WAN", "MOVIEMAKER_WAN14", "MOVIEMAKER_WAN22", "MOVIEMAKER_LTX", "MOVIEMAKER_VIDEO_MODE"):
            os.environ.pop(name, None)
        for module, names in ((model, ("_FILES", "_FULL_FILES")), (wan21_model_store, ("_FILES",)), (wan22_model_store, ("_FILES",))):
            for name in names:  # 本物の代わりに、4 バイトの実ファイルを照合する
                files = tuple(replace(item, size=4, sha256=sha256(b"0000").hexdigest()) if module is model
                              else replace(item, size=4) for item in getattr(module, name))
                self.enterContext(patch.object(module, name, files))
        # Reader identity is checked against the official manifest dimensions; only this fixture uses tiny files.
        self.enterContext(patch.object(wan_a14b, "READER_SIZES", {3: (4,) * 3, 5: (4,) * 5}))
        self.enterContext(patch.object(video_model_store, "_request_stream", side_effect=AssertionError("local fixture: no download")))

    def fetch(self, module, files=None, cache=None):
        root = module.snapshot_root(self.root if cache is None else cache)
        for item in files or module._FILES:
            (root / item.path).parent.mkdir(parents=True, exist_ok=True)
            (root / item.path).write_bytes(b"0000")
        return root

    def test_the_bigger_model_is_told_while_the_small_one_is_chosen(self):
        """Wan 2.1 を取得済みの人は、更新しても Wan 2.1 のままなので、替えられることが見えないと、崩れた動画を作り続ける。"""
        editor = self.editor()
        for engine, told in (("wan", True), ("wan14", False), ("turbo", False)):
            with self.subTest(engine):
                editor.video_mode.setCurrentIndex(editor.video_mode.findData(engine))
                editor._model_changed()
                self.assertEqual(getting_started.BIGGER in editor.model_note.text(), told)

    def editor(self):
        editor = Editor(settings=self.settings)
        self.addCleanup(editor.close)
        return editor

    def seen(self, box, key):
        at = box.findData(key)
        self.assertGreaterEqual(at, 0, "前の動画の作り直しが探せるように、項目は残す")
        self.assertEqual(box.view().isRowHidden(at), not box.model().item(at).isEnabled())
        return not box.view().isRowHidden(at)

    def test_the_best_fetched_model_is_used(self):
        for files in (model._FILES, model._FULL_FILES):
            with self.subTest(len(files)), TemporaryDirectory() as folder, patch.dict(os.environ, placed(folder)[0]):
                cache = placed(folder)[1]
                self.assertEqual(getting_started.text_movie(), "wan14")
                self.fetch(wan21_model_store, cache=cache)
                self.assertEqual(getting_started.text_movie(), "wan")  # 取得してある人に、数十 GB の取得を求めない
                root = self.fetch(model, files, cache)
                self.assertEqual(getting_started.text_movie(), "wan")  # サイズだけでは照合済み扱いをしない
                self.assertEqual(model.verified_root(cache), root)
                self.assertEqual(getting_started.text_movie(), "wan14")
                self.damage_same_size(root / files[0].path)
                self.assertEqual(getting_started.text_movie(), "wan")  # 変わったファイルを使わせない

    @staticmethod
    def damage_same_size(path):
        before = path.stat()
        path.write_bytes(b"1111")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))

    def test_either_set_of_files_is_enough(self):
        for files in (model._FILES, model._FULL_FILES):
            with self.subTest(len(files)), TemporaryDirectory() as folder, patch.dict(os.environ, placed(folder)[0]):
                self.assertFalse(first_setup.model_ready("wan14"))
                root = model.snapshot_root(placed(folder)[1])
                for item in files:
                    (root / item.path).parent.mkdir(parents=True, exist_ok=True)
                    (root / item.path).write_bytes(b"0000")
                self.assertFalse(first_setup.model_ready("wan14"))
                self.assertEqual(model.readiness(root), "check")
                self.assertEqual(local_video.identify(root), "wan14")
                self.assertEqual(model.verified_root(placed(folder)[1]), root)
                self.assertTrue((root / wan_a14b.READER_CHOICE).is_file())
                record = wan_a14b.reader_record(root)
                self.assertTrue(record.valid)
                self.assertEqual(record.count, sum(item.path.startswith("text_encoder/model-") for item in files))
                self.assertEqual(model.readiness(root), "verified")
                self.assertTrue(first_setup.model_ready("wan14"))
                self.assertEqual(local_video.identify(root), "wan14")
                path = root / files[0].path
                self.damage_same_size(path)
                self.assertFalse(first_setup.model_ready("wan14"))
                with self.assertRaises(video_model_store.ModelStoreError):
                    model.verified_root(placed(folder)[1])
                path.write_bytes(b"0000")
                self.assertEqual(model.verified_root(placed(folder)[1]), root)
                self.assertTrue(first_setup.model_ready("wan14"))
                path.unlink()
                self.assertFalse(first_setup.model_ready("wan14"))

    def test_a_half_fetched_model_is_refused_before_it_starts(self):
        root = self.fetch(model)
        (root / next(item.path for item in model._FILES if "low-noise-Q4" in item.path)).unlink()
        with self.assertRaises(ValueError):
            local_video.identify(root)
        self.assertEqual(_downloaded_video_folder("wan14"), "")

    def test_the_worker_is_given_the_fetched_folder(self):
        for files in (model._FILES, model._FULL_FILES):
            with self.subTest(len(files)), TemporaryDirectory() as folder, patch.dict(os.environ, placed(folder)[0]):
                cache = placed(folder)[1]
                root = self.fetch(model, files, cache)
                config = {"engine": "wan14", "model_path": str(root), "model_profile": "wan22-a14b"}
                self.assertEqual(_downloaded_video_folder("wan14"), "")
                with self.assertRaisesRegex(ValueError, "確認"):
                    local_video.configure(config, {})
                self.assertEqual(model.verified_root(cache), root)
                self.assertEqual(_downloaded_video_folder("wan14"), str(root))
                env = {}
                local_video.configure(config, env)
                self.assertEqual((env["MOVIEMAKER_WAN14"], env["HF_HUB_OFFLINE"]), (str(root), "1"))
                self.damage_same_size(root / files[0].path)
                self.assertEqual(_downloaded_video_folder("wan14"), "")
                with self.assertRaisesRegex(ValueError, "確認"):
                    local_video.configure(config, {})

    def test_a_new_person_sees_only_the_new_model(self):
        editor = self.editor()
        self.assertTrue(self.seen(editor.video_mode, "wan14"))
        self.assertTrue(self.seen(editor.video_mode, "vace"))
        for engine in ("wan", "wan22", "ltx"):
            self.assertFalse(self.seen(editor.video_mode, engine), engine)
        self.assertTrue(self.seen(editor.instructions.engine, "wan14"))
        self.assertFalse(self.seen(editor.instructions.engine, "wan"))

    def test_a_person_who_has_the_old_models_keeps_them(self):
        self.fetch(wan21_model_store)
        self.fetch(wan22_model_store)
        editor = self.editor()
        self.assertTrue(self.seen(editor.video_mode, "wan"))
        self.assertTrue(self.seen(editor.video_mode, "wan22"))
        self.assertTrue(self.seen(editor.instructions.engine, "wan"))

    def test_a_saved_choice_opens_as_it_was(self):
        self.settings.setValue("video/nativeSelected", "wan")
        editor = self.editor()
        self.assertEqual(editor.video_mode.currentData(), "wan")
        self.assertTrue(self.seen(editor.video_mode, "wan"))

    def test_an_old_instruction_comes_back_and_the_new_limit_holds(self):
        form = Instructions()
        form.restore_ai({"engine": "wan", "prompt": "海", "seconds": 4, "fps": 24, "seed": 3})
        self.assertEqual(form.engine.currentData(), "wan")
        self.assertTrue(self.seen(form.engine, "wan"))
        form.engine.setCurrentIndex(form.engine.findData("wan14"))
        self.assertFalse(self.seen(form.engine, "wan"))
        self.assertEqual(form.seconds.maximum(), 180)
        self.assertIn("12 GB", form.explanation.text())

    def test_the_short_film_uses_it_at_the_full_size(self):
        self.assertEqual(list(ENGINES)[-1], "wan14")  # 前に保存した脚本は、番号ではなく鍵で開くが、並びも変えない
        self.assertEqual(scene_limit("wan14"), 5)
        self.assertTrue(all(size[1] in SIZES for size in CANVASES.values()))

    def test_the_short_film_hides_the_old_model_unless_it_is_in_use(self):
        view = StoryView(self.editor())
        self.addCleanup(lambda: (setattr(view, "saved", view.snapshot()), view.reject(), view.deleteLater()))
        at = {engine: list(ENGINES).index(engine) for engine in ("wan", "wan14")}
        hidden = view.engine.view().isRowHidden
        self.assertEqual((hidden(at["wan"]), hidden(at["wan14"])), (True, False))
        view.engine.setCurrentText(ENGINES["wan"])  # 前に保存した脚本を開いたとき
        self.assertFalse(hidden(at["wan"]))
        self.assertTrue(view.engine.model().item(at["wan"]).isEnabled())

    def test_the_catalog_opens_the_new_fetch(self):
        profile = model_catalog_view.PROFILES["wan22-a14b"]()
        self.assertEqual({len(one.files) for one in (profile, *profile.others)}, {len(model._FILES), len(model._FULL_FILES)})
        self.assertEqual(model_download_view.remaining(profile, self.root), 4 * len(profile.files))
        self.assertIn("12 GB", profile.description)

    def test_the_fetched_files_can_be_cleaned_up(self):
        self.assertIn(("wan_a14b", "wan14"), {row[1:3] for row in cleanup.MODELS})

    def test_the_cleanup_tells_only_the_space_that_comes_back(self):
        """使い回している部品は、片方のモデルを消しても空きにならない。大きさのまま見せると、消したのに空かない。"""
        size = 400_000  # 片付ける物に数えるのは、合わせて 1 MB から
        for module, names in ((model, ("_FILES", "_FULL_FILES")), (wan21_model_store, ("_FILES",))):
            for name in names:
                self.enterContext(patch.object(module, name, tuple(replace(item, size=size) for item in getattr(module, name))))
        old, new = wan21_model_store.snapshot_root(self.root), model.snapshot_root(self.root)
        for item in wan21_model_store._FILES:
            (old / item.path).parent.mkdir(parents=True, exist_ok=True)
            (old / item.path).write_bytes(b"0" * size)
        for item in model._FULL_FILES:
            (new / item.path).parent.mkdir(parents=True, exist_ok=True)
            if "text_encoder/model" in item.path:
                try:
                    os.link(old / item.path, new / item.path)
                except OSError:
                    self.skipTest("この保存先では、ハードリンクを作れません")
            else:
                (new / item.path).write_bytes(b"0" * size)
        where = cleanup.Places(hub=str(self.root))
        items = {item.title: item for item in cleanup.models(where, lambda: None)}
        first, second = (next(item for title, item in items.items() if word in title) for word in ("Wan 2.1", "A14B"))
        self.assertEqual(first.size, size * (len(wan21_model_store._FILES) - 5))
        self.assertIn("空きは増えません", first.note)
        self.assertEqual(second.size, size * (len(model._FULL_FILES) - 5))
        done = cleanup.remove([first, second])
        self.assertEqual([one.error for one in done], [None, None])
        self.assertEqual(done[0].freed, first.size)
        self.assertEqual(done[1].freed, size * len(model._FULL_FILES))  # 最後の 1 つを消すと、使い回していた分も空く

    def test_a_remake_of_an_old_movie_keeps_its_model(self):
        self.fetch(model)
        editor = self.editor()
        editor.instructions.restore_ai({"engine": "wan", "prompt": "海", "seconds": 4, "fps": 24, "seed": 3})
        self.assertEqual(editor.instructions.engine.currentData(), "wan")
        self.assertEqual(Request("海", None, 4, 24, "a.mp4", engine="wan").engine, "wan")


if __name__ == "__main__":
    unittest.main()
