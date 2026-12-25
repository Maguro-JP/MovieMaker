"""「片付け」に出す物と、出さない物、消したあとの残り方。どの場所も、一時フォルダーの中に作る。"""
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import ai_movie, bundled_ai, cleanup, disposal, story, wan21_model_store, wan22_model_store
from moviemaker.atomic_output import PREFIX
from moviemaker.cleanup import Places
from moviemaker.story import Shot, Story

OLD = time.time() - 5 * 86400


class Case(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.path.realpath(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(patch.dict(os.environ))
        for name in ("MOVIEMAKER_AI_PYTHON", "MOVIEMAKER_WAN", "MOVIEMAKER_WAN22", "MOVIEMAKER_LTX", "MOVIEMAKER_VACE", "MOVIEMAKER_TURBO"):
            os.environ.pop(name, None)
        os.environ["MOVIEMAKER_LOG_DIR"] = str(self.root / "logs")
        os.environ["LOCALAPPDATA"] = str(self.root / "local")
        self.data = self.root / "local" / "MovieMaker"
        self.where = Places(folders=(str(self.root / "Videos"), str(self.root / "短編")), temp=str(self.root / "temp"),
                            data=str(self.data), hub=str(self.root / "hub"), shared=True, spares=(str(self.data / "models"),),
                            logs=str(self.root / "logs"))
        self.bundle = self.enterContext(patch.object(bundled_ai, "find", return_value=None))

    def file(self, name, size=10, old=True):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as file:
            file.truncate(size)
        if old:
            os.utime(path, (OLD, OLD))
            os.utime(path.parent, (OLD, OLD))
        return path

    def look(self, *kinds, **places):
        where = Places(**{**vars(self.where), **places})
        return [item for kind in kinds for item in cleanup.SCANS[kind](where, lambda: None)]

    def names(self, items):
        return sorted(Path(path).name for item in items for path, _ in item.paths)


class LeftoverTest(Case):
    def test_only_old_unfinished_files_of_this_app(self):
        self.file(f"Videos/{PREFIX}ab12_d34.mp4")
        self.file(f"Videos/{PREFIX}new12345.mp4", old=False)  # いま作っている物かもしれない
        for name in ("旅行.mp4", ".moviemaker", ".moviemaker-memo.txt", "x.moviemaker-ab12cd34.mp4"):
            self.file(f"Videos/{name}")
        found = self.look("leftover")
        self.assertEqual(self.names(found), [f"{PREFIX}ab12_d34.mp4"])
        self.assertTrue(found[0].safe)

    def test_work_folders_with_a_fresh_file_inside_are_left(self):
        self.file("temp/moviemaker-ai-ab12cd34/a.raw", 100)
        self.file("temp/moviemaker-ab12cd34/a.raw", 100)
        self.file("temp/moviemaker-ai-using123/a.raw", old=False)
        for name in ("motion-ab12cd34", "moviemaker", "moviemaker-my-own-folder", "ほか"):
            self.file(f"temp/{name}/a")  # ほかのアプリも使う名前と、人が作ったフォルダー
        self.assertEqual(self.names(self.look("work")), ["moviemaker-ab12cd34", "moviemaker-ai-ab12cd34"])

    def test_home_as_the_video_folder_offers_nothing(self):
        self.file(f"Videos/{PREFIX}ab12cd34.mp4")
        with patch.object(Path, "home", return_value=self.root / "Videos"):
            self.assertEqual(self.look("leftover"), [])


class PartsTest(Case):
    def test_parts_of_an_older_version_lose_nothing(self):
        self.file("local/MovieMaker/gpu-1.3/Lib/torch.dll", 500)
        self.file("local/MovieMaker/gpu-1.4/Lib/torch.dll", 700)
        for name in ("logs", "models", "python", "videos", "gpu-mine"):
            self.file(f"local/MovieMaker/{name}/a")
        found = {Path(item.paths[0][0]).name: item for item in self.look("parts")}
        self.assertEqual({name: item.safe for name, item in found.items()}, {"gpu-1.3": True, "gpu-1.4": False})
        self.assertEqual(found["gpu-1.4"].size, 700)
        self.assertIn("3.5 GB", found["gpu-1.4"].effect)  # 消すと、また取得が要る

    def test_parts_in_use_are_never_shown(self):
        python = self.file("local/MovieMaker/gpu-1.4/Scripts/python.exe")
        self.file("local/MovieMaker/gpu-1.4/ready")
        self.file("local/MovieMaker/cpu-1.4/Scripts/python.exe")
        self.assertEqual(ai_movie.managed_python()[0], str(python))
        self.assertEqual(self.names(self.look("parts")), ["cpu-1.4"])
        os.environ["MOVIEMAKER_AI_PYTHON"] = str(self.data / "cpu-1.4" / "Scripts" / "python.exe")
        self.assertEqual(self.look("parts"), [])

    def test_nothing_is_offered_while_the_setup_is_running(self):
        self.file("local/MovieMaker/gpu-1.3/a")
        with patch.object(cleanup, "_held", return_value=True):
            self.assertEqual(self.look("parts"), [])

    def test_a_setup_that_starts_after_the_look_stops_the_removal(self):
        self.file("local/MovieMaker/gpu-1.3/a")
        items = self.look("parts")
        with patch.object(cleanup, "_held", return_value=True):
            outcome, = cleanup.remove(items)
        self.assertIsInstance(outcome.error, disposal.Busy)
        self.assertTrue((self.data / "gpu-1.3" / "a").is_file())


class TakesTest(Case):
    def script(self, *actions, name="脚本", **more):
        made = Story("雨", tuple(Shot(action) for action in actions), **more)
        (self.root / "短編").mkdir(exist_ok=True)
        made.save(self.root / "短編" / f"{name}.story.json")
        return made

    def test_only_materials_no_script_or_edit_uses(self):
        folder = self.root / "短編"
        self.file("短編/素材/x")
        made = self.script("黒猫が歩く")
        using = [story.visual_path(made, made.shots[0], folder), story.voice_path(made, made.shots[0], folder)]
        for path in using:
            self.file(path)
        spare = self.file(f"短編/素材/scene-{'a' * 20}.mp4")
        edited = self.file(f"短編/素材/clip-{'b' * 20}.mp4")
        self.file(f"短編/素材/scene-{'c' * 20}.mp4", old=False)
        self.file("短編/素材/自分の絵.mp4")
        from moviemaker.cutting import Clip, Movie
        (self.root / "Videos").mkdir()
        Movie((Clip(str(edited), 1000, 1000),)).save(self.root / "Videos" / "e.movie.json")
        found = self.look("takes")
        self.assertEqual(self.names(found), [spare.name])
        self.assertFalse(found[0].safe)
        self.assertTrue(found[0].trash)
        moved = []
        cleanup.remove(found, trash=lambda path: moved.append(path) or "")
        self.assertEqual(moved, [str(spare)])

    def test_a_script_that_cannot_be_read_hides_the_whole_folder(self):
        self.script("黒猫が歩く")
        self.file(f"短編/素材/scene-{'a' * 20}.mp4")
        self.assertEqual(len(self.look("takes")), 1)
        self.file("短編/壊れた.story.json")
        self.assertEqual(self.look("takes"), [])


class ModelTest(Case):
    def setUp(self):
        super().setUp()
        self.files = (SimpleNamespace(path="unet/big.safetensors", size=3_000_000), SimpleNamespace(path="config.json", size=10))
        for store in (wan21_model_store, wan22_model_store):
            self.enterContext(patch.object(store, "_FILES", self.files))

    def model(self, store, hub="hub"):
        root = store.snapshot_root(self.root / hub)
        for item in self.files:
            self.file(root / item.path, item.size)
        return root

    def test_only_unused_models_are_shown_and_said_to_be_shared(self):
        self.model(wan21_model_store)
        root = self.model(wan22_model_store)
        self.file(root / "メモ.txt")
        found = self.look("models", using=frozenset({"wan"}))
        self.assertEqual([item.root for item in found], [str(root)])
        self.assertFalse(found[0].safe)
        self.assertIn("共有", found[0].effect)
        self.assertIn("3 MB の取得", found[0].effect)
        outcome, = cleanup.remove(found)
        self.assertIsNone(outcome.error)
        self.assertEqual(outcome.freed, 3_000_010)
        self.assertEqual([path.name for path in root.iterdir()], ["メモ.txt"])  # 取得した物ではないファイルは残す

    def test_a_registered_or_named_model_is_in_use(self):
        root = self.model(wan22_model_store)
        self.assertEqual(self.look("models", model_paths=(str(root),)), [])
        os.environ["MOVIEMAKER_WAN22"] = str(root)
        self.assertEqual(self.look("models"), [])

    def test_the_own_folder_is_not_called_shared(self):
        self.model(wan22_model_store, "local/MovieMaker/models")
        found = self.look("models", hub=str(self.data / "models"))
        self.assertNotIn("共有", found[0].effect)

    def test_a_partial_download_is_not_checked_and_a_running_one_is_not_shown(self):
        root = wan22_model_store.snapshot_root(self.root / "hub")
        part = self.file(root / "unet/big.safetensors.part", 2_000_000)
        self.file(root / "unet/big.safetensors.broken", 100)
        found = self.look("partial")
        self.assertEqual(self.names(found), ["big.safetensors.broken", part.name])
        self.assertFalse(found[0].safe)
        with patch.object(cleanup, "_held", return_value=True):
            self.assertEqual(self.names(self.look("partial")), ["big.safetensors.broken"])
            outcome, = cleanup.remove(found)
        self.assertIsInstance(outcome.error, disposal.Busy)
        self.assertTrue(part.is_file())

    def test_a_model_behind_a_link_is_left_alone(self):
        real = self.model(wan22_model_store, "別の置き場")
        link = wan22_model_store.snapshot_root(self.root / "hub")
        link.parent.mkdir(parents=True)
        try:
            os.symlink(real, link, target_is_directory=True)
        except OSError:
            self.skipTest("この PC では、リンクを作れない")
        with patch.object(wan22_model_store, "snapshot_root", return_value=link):
            self.assertEqual(self.look("models"), [])


class RemoveTest(Case):
    def test_a_changed_file_stays_and_the_rest_goes(self):
        a, b = self.file(f"Videos/{PREFIX}aaaaaaaa.mp4", 100), self.file(f"Videos/{PREFIX}bbbbbbbb.mp4", 50)
        items = self.look("leftover")
        a.write_bytes(b"another")
        outcome, = cleanup.remove(items)
        self.assertIsNotNone(outcome.error)
        self.assertEqual((a.exists(), b.exists(), outcome.freed), (True, False, 50))

    def test_every_scan_survives_missing_places(self):
        found = []
        cleanup.scan(Places(folders=(str(self.root / "無い"),), temp=str(self.root / "無い"), data=str(self.root / "無い"),
                            hub=str(self.root / "無い"), logs=str(self.root / "無い")), lambda kind, items: found.append((kind, items)))
        self.assertEqual(found, [(kind, []) for kind, _ in cleanup.KINDS])
        cleanup.scan(Places(hub=str(self.root / "無い"), logs=str(self.root / "無い")), lambda *_: None)

    def test_sizes_are_written_for_people(self):
        self.assertEqual([cleanup.gigabytes(n) for n in (0, 10, 2_500_000, 7_400_000_000)], ["0 KB", "1 KB", "2 MB", "7.4 GB"])


if __name__ == "__main__":
    unittest.main()
