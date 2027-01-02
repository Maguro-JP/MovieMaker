"""文章から作る動画モデル Wan 2.2 A14B を、選べて、取得した物で作り、前の版の設定と動画も使い続けられることを確かめる。"""
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from moviemaker import (cleanup, first_setup, getting_started, local_video, minimax_h3, model_catalog_view, model_download_view,
                        wan21_model_store, wan22_model_store, wan_a14b_model_store as model)
from moviemaker.desktop import Editor, _downloaded_video_folder
from moviemaker.instruction import Instructions
from moviemaker.story import CANVASES, ENGINES, SIZES, Shot, Story, scene_limit
from moviemaker.story_view import StoryView

app = QApplication.instance() or QApplication([])


def placed(folder):
    """モデルの保存先を folder の下にする環境変数と、その保存先。

    HF_HUB_CACHE では、Windows の既定の保存先が先に使われ、試験の置いたファイルが見つからない。"""
    folder = Path(folder).resolve()
    return {"LLM_HOME": str(folder), "ATELIER_HOME": str(folder)}, folder / "huggingface"


class BlockedTest(unittest.TestCase):
    def test_each_model_is_asked_about_its_own_needs(self):
        """H3 は専用の道具で動くので、PyTorch から GPU を使えない PC でも使える。"""
        with patch.object(minimax_h3, "blocked", return_value="H3 の理由"), patch.object(getting_started, "video_model_blocked", return_value="GPU の理由"):
            self.assertEqual([getting_started.engine_blocked(name) for name in ("h3", "wan14", "wan14i", "turbo")],
                             ["H3 の理由", "GPU の理由", "GPU の理由", ""])


class TextMovieTest(unittest.TestCase):
    def setUp(self):
        places, self.root = placed(self.enterContext(TemporaryDirectory()))
        self.root.mkdir()
        self.settings = QSettings(str(self.root / "s.ini"), QSettings.Format.IniFormat)
        self.enterContext(patch.dict(os.environ, places))
        for name in ("MOVIEMAKER_WAN", "MOVIEMAKER_WAN14", "MOVIEMAKER_WAN22", "MOVIEMAKER_LTX", "MOVIEMAKER_VIDEO_MODE"):
            os.environ.pop(name, None)
        for module, names in ((model, ("_FILES", "_FULL_FILES")), (wan21_model_store, ("_FILES",)), (wan22_model_store, ("_FILES",))):
            for name in names:  # 本物の大きさのファイルは置けないので、一覧の大きさを 4 バイトにする
                self.enterContext(patch.object(module, name, tuple(replace(item, size=4) for item in getattr(module, name))))

    def fetch(self, module, files=None):
        root = module.snapshot_root(self.root)
        for item in files or module._FILES:
            (root / item.path).parent.mkdir(parents=True, exist_ok=True)
            (root / item.path).write_bytes(b"0000")
        return root

    def editor(self):
        editor = Editor(settings=self.settings)
        self.addCleanup(editor.close)
        return editor

    def seen(self, box, key):
        at = box.findData(key)
        self.assertGreaterEqual(at, 0, "前の動画の作り直しが探せるように、項目は残す")
        self.assertEqual(box.view().isRowHidden(at), not box.model().item(at).isEnabled())
        return not box.view().isRowHidden(at)

    def test_an_old_fetched_model_is_not_used(self):
        """映像の崩れやすい Wan 2.1 を取得してあっても、それで作らない。"""
        self.fetch(wan21_model_store)
        self.assertEqual(getting_started.text_movie(), "wan14")

    def test_either_set_of_files_is_enough(self):
        for files in (model._FILES, model._FULL_FILES):
            with self.subTest(len(files)), TemporaryDirectory() as folder, patch.dict(os.environ, placed(folder)[0]):
                self.assertFalse(first_setup.model_ready("wan14"))
                root = model.snapshot_root(placed(folder)[1])
                for item in files:
                    (root / item.path).parent.mkdir(parents=True, exist_ok=True)
                    (root / item.path).write_bytes(b"0000")
                self.assertTrue(first_setup.model_ready("wan14"))
                self.assertEqual(local_video.identify(root), "wan14")
                (root / files[0].path).unlink()
                self.assertFalse(first_setup.model_ready("wan14"))

    def test_a_half_fetched_model_is_refused_before_it_starts(self):
        root = self.fetch(model)
        (root / next(item.path for item in model._FILES if "low-noise-Q4" in item.path)).unlink()
        with self.assertRaises(ValueError):
            local_video.identify(root)
        self.assertEqual(_downloaded_video_folder("wan14"), "")

    def test_the_worker_is_given_the_fetched_folder(self):
        root = self.fetch(model)
        self.assertEqual(_downloaded_video_folder("wan14"), str(root))
        env = {}
        local_video.configure({"engine": "wan14", "model_path": str(root), "model_profile": "wan22-a14b"}, env)
        self.assertEqual((env["MOVIEMAKER_WAN14"], env["HF_HUB_OFFLINE"]), (str(root), "1"))

    def test_old_models_remain_selectable(self):
        for fetched in (False, True):
            if fetched:
                self.fetch(wan21_model_store)
                self.fetch(wan22_model_store)
                self.settings.setValue("video/nativeSelected", "wan")  # 前の版で選んでいた人
            editor = self.editor()
            with self.subTest(fetched=fetched):
                for engine in ("h3", "wan14", "wan14i", "wan", "wan22", "vace", "ltx"):
                    self.assertTrue(self.seen(editor.video_mode, engine), engine)
                if fetched:
                    self.assertEqual(editor.video_mode.currentData(), "wan")
                self.assertTrue(self.seen(editor.instructions.engine, "wan14"))
                self.assertTrue(self.seen(editor.instructions.engine, "wan"))

    def test_a_folder_given_by_the_user_is_still_used(self):
        """自分でフォルダーを指定して使っている人の物は、取り上げない。"""
        with patch.dict(os.environ, {"MOVIEMAKER_WAN": str(self.root)}):
            self.assertTrue(self.seen(self.editor().video_mode, "wan"))

    def test_an_old_instruction_keeps_the_selected_model(self):
        with patch.object(getting_started, "first_engine", return_value="wan14"):
            form = Instructions()
            told = form.restore_ai({"engine": "wan", "prompt": "海", "seconds": 4, "fps": 24, "seed": 3})
            self.assertNotIn("使わなくなりました", told)
            self.assertEqual((form.engine.currentData(), form.prompt.toPlainText(), form.seconds.value()), ("wan", "海", 4))
            self.assertTrue(self.seen(form.engine, "wan"))
            self.assertIn("BF16", form.explanation.text())
            self.assertNotIn("使わなくなりました", form.restore_ai({"engine": "wan14", "prompt": "海", "seconds": 4, "fps": 24, "seed": 3}))

    def test_a_genuinely_retired_instruction_explains_replacement(self):
        with patch.dict(getting_started.RETIRED, {"wan": "wan21_model_store"}), \
                patch.dict(os.environ, {"MOVIEMAKER_WAN": ""}), \
                patch.object(getting_started, "first_engine", return_value="wan14"):
            form = Instructions()
            told = form.restore_ai({"engine": "wan", "prompt": "海", "seconds": 4, "fps": 24, "seed": 3})
            self.assertIn("Wan 2.1」は、映像が崩れやすいので、使わなくなりました", told)
            self.assertIn("Wan 2.2 A14B」で作ります", told)
            self.assertEqual((form.engine.currentData(), form.prompt.toPlainText(), form.seconds.value()), ("wan14", "海", 4))
            self.assertEqual(form.seconds.maximum(), 180)
            self.assertIn("12 GB", form.explanation.text())

    def test_the_short_film_has_only_the_models_of_this_version(self):
        self.assertEqual(list(ENGINES), ["fine", "h3", "wan14i"])
        self.assertEqual({scene_limit(engine) for engine in ("h3", "wan14i")}, {5})
        self.assertTrue(all(size[1] in SIZES for size in CANVASES.values()))
        for blocked, first in (("", "h3"), ("GPU がありません。", "fine")):  # 動く PC では、いちばん質の高い物から始まる
            with self.subTest(first), patch.object(minimax_h3, "blocked", return_value=blocked), \
                    patch.object(getting_started, "h3_first", return_value=not blocked):
                view = StoryView(self.editor())
                self.assertEqual(view.engine.currentText(), ENGINES[first])
                view.saved = view.snapshot()
                view.reject()
                view.deleteLater()

    def test_an_old_short_film_opens_with_the_model_of_this_version(self):
        for old in ("wan", "wan14", "vace", "vace_cpu"):
            path = self.root / f"{old}.story.json"
            story = Story("海", (Shot("波が寄せる"),), engine="wan14i")
            story.save(path)
            path.write_text(path.read_text(encoding="utf-8").replace('"wan14i"', f'"{old}"'), encoding="utf-8")
            self.assertEqual(Story.load(path).engine, "wan14i")

    def test_an_old_short_film_tells_that_the_model_changed(self):
        """黙って替えると、前と違う映像になった理由が分からない。開いただけでは、ファイルの中身も変えない。"""
        for old, name in (("turbo", "SD-Turbo 下書き"), ("wan", "Wan 2.1 動画"), ("vace", "Wan VACE 資料絵"), ("wan14", ""), ("wan14i", "")):
            path = self.root / f"{old}.story.json"
            Story("海", (Shot("波が寄せる"),), engine="wan14i").save(path)
            path.write_text(path.read_text(encoding="utf-8").replace('"wan14i"', f'"{old}"'), encoding="utf-8")
            before = path.read_bytes()
            view = StoryView(self.editor())
            with self.subTest(old):
                view.open_file(path)
                while view.job:
                    view.job.wait()
                    QApplication.processEvents()
                if name:
                    self.assertIn(f"「{name}」は、映像が崩れやすいので、使わなくなりました。「{view.engine.currentText()}」で作ります。", view.status.text())
                else:
                    self.assertNotIn("使わなくなりました", view.status.text())
                self.assertEqual(path.read_bytes(), before)
            view.saved = view.snapshot()
            view.reject()
            view.deleteLater()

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


if __name__ == "__main__":
    unittest.main()
