"""「片付け」に出す物と、出さない物、消したあとの残り方。どの場所も、一時フォルダーの中に作る。"""
import json
import os
import re
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings

from moviemaker import ai_movie, bundled_ai, cleanup, disposal, library, save_location, story, video_model_store, wan21_model_store, wan22_model_store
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

    def test_marked_folders_are_checked_and_older_ones_only_named(self):
        for name in ("movie-cut-ab12cd34", "moviemaker-ai-ab12cd34"):
            self.file(f"temp/{name}/0001.png", 100)
            disposal.own_work(self.root / "temp" / name)
        self.file("temp/moviemaker-ab12cd34/0001.png", 100)
        for name in ("moviemaker-projects", "moviemaker-material"):
            self.file(f"temp/{name}/家族の動画.mp4", 100)
        self.file("temp/moviemaker-myphotos/0001.png")
        self.file("temp/moviemaker-myphotos/海/0001.png")
        self.file("temp/moviemaker-ai-empty123/x").unlink()
        for folder in (self.root / "temp").iterdir():
            for path in (*folder.rglob("*"), folder):
                os.utime(path, (OLD, OLD))
        found = {item.title: item for item in self.look("work")}
        self.assertEqual({title: item.safe for title, item in found.items()}, {"作業用のフォルダー 2 個": True, "moviemaker-ab12cd34": False})
        self.assertEqual(sorted(found["作業用のフォルダー 2 個"].names), ["movie-cut-ab12cd34", "moviemaker-ai-ab12cd34"])

    def test_the_movie_folder_used_in_place_of_temp_is_not_searched(self):
        self.file("Videos/moviemaker-ab12cd34/0001.png")
        self.assertEqual(self.look("work", temp=str(self.root / "Videos")), [])
        settings = QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat)
        temp, videos = self.root / "temp", self.root / "別の動画"
        for folder in (temp, videos):
            folder.mkdir()
        with patch.object(save_location.tempfile, "tempdir", str(temp)), \
                patch.object(save_location, "_free", lambda place: 10 ** 12 if str(place) == str(videos) else 0):
            self.assertEqual(save_location.ready_work_folder(videos / "new.mp4"), str(videos))
            self.assertEqual(cleanup.places(settings).temp, str(temp))
            save_location.ready_work_folder(videos / "again.mp4")
            self.assertEqual(cleanup.places(settings).temp, str(temp))

    def test_every_work_folder_is_marked_when_it_is_made(self):
        with patch.object(save_location.tempfile, "tempdir", str(self.root)):
            with save_location.work_folder() as folder:
                self.assertTrue(disposal.is_own_work(folder))
            seen = []
            save_location.save_video(self.root / "a.mp4", lambda path: (seen.append(disposal.is_own_work(Path(path).parent)), Path(path).write_bytes(b"x")))
            self.assertEqual(seen, [True])
        # 直に作る所にも、目印を付け忘れない。素材や原画のフォルダーの中に作る物は、ここでは出さないので数えない
        for path in Path(cleanup.__file__).parent.glob("*.py"):
            for line in re.findall(r".*tempfile\.(?:mkdtemp|TemporaryDirectory)\(.*", path.read_text(encoding="utf-8")):
                self.assertTrue("own_work(" in line or "dir=" in line, f"{path.name}: {line}")

    def test_what_a_failed_removal_left_is_shown_again(self):
        folder = self.root / "temp" / "moviemaker-ab12cd34"
        for name in ("a.raw", "b.raw"):
            self.file(folder / name)
        disposal.own_work(folder)
        os.utime(folder / disposal.OWNER, (OLD, OLD))
        os.utime(folder, (OLD, OLD))
        real = disposal._unlink

        def busy(path):
            if str(path).endswith("b.raw"):
                raise PermissionError(13, "使用中")
            real(path)
        with patch.object(disposal, "_unlink", busy):
            outcome, = cleanup.remove(self.look("work"))
        self.assertIsNotNone(outcome.error)
        again, = self.look("work")
        self.assertIn("途中で止まった", again.title)
        self.assertIsNone(cleanup.remove([again])[0].error)
        self.assertEqual(os.listdir(self.root / "temp"), [])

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

    def test_parts_of_a_newer_version_are_not_checked(self):
        self.file("local/MovieMaker/gpu-1.10/Lib/torch.dll", 500)
        found, = self.look("parts")
        self.assertFalse(found.safe)
        self.assertIn("新しい版", found.effect)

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

    def test_unused_files_made_by_editing_are_shown(self):
        from moviemaker.cutting import Clip, Movie
        (self.root / "Videos").mkdir()
        (self.root / "短編").mkdir()
        spare = [self.file(f"local/MovieMaker/逆再生/逆再生 犬 {'a' * 10}.mp4"), self.file(f"local/MovieMaker/止めた絵/止めた絵 犬 {'b' * 10} bt709.png"),
                 self.file(f"temp/MovieMaker/逆再生/逆再生 猫 {'c' * 10}.mp4")]
        used = self.file(f"local/MovieMaker/逆再生/逆再生 海 {'d' * 10}.mp4")
        self.file(f"local/MovieMaker/逆再生/逆再生 山 {'e' * 10}.mp4", old=False)
        self.file("local/MovieMaker/逆再生/自分の動画.mp4")
        Movie((Clip(str(used), 1000, 1000),)).save(self.root / "Videos" / "e.movie.json")
        found = self.look("cuts")
        self.assertEqual(self.names(found), sorted(path.name for path in spare))
        self.assertTrue(all(item.trash and not item.safe for item in found))
        self.file("Videos/壊れた.movie.json")
        self.assertEqual(self.look("cuts"), [])  # 読めない編集が使っているかもしれない

    def test_the_names_of_made_files_are_known(self):
        """作る側が名前を変えたら、片付けに出なくなるのに気付けるように。"""
        from moviemaker import backward, freeze
        from moviemaker.cutting import Clip
        video = self.file("Videos/犬 1.mp4")
        for module, make in ((backward, lambda clip: backward.file(clip, 30)), (freeze, lambda clip: freeze.picture(clip, 0, 30))):
            for matrix in ("", " bt709", " bt2020"):
                with patch.object(module, "_keep", side_effect=lambda name, *_: name), patch.object(module, "_matrix", return_value=matrix), \
                        patch.object(module, "source_color", return_value=""), patch.object(module, "before_joint", side_effect=lambda clip: clip):
                    self.assertRegex(make(Clip(str(video), 1000, 1000)), module.MADE)

    def test_a_script_that_cannot_be_read_hides_the_whole_folder(self):
        self.script("黒猫が歩く")
        (self.root / "Videos").mkdir()  # 見つからないフォルダーがあると、使っていないと言い切れない
        self.file(f"短編/素材/scene-{'a' * 20}.mp4")
        self.assertEqual(len(self.look("takes")), 1)
        self.file("短編/壊れた.story.json")
        self.assertEqual(self.look("takes"), [])

    def test_a_folder_of_edits_that_cannot_be_searched_hides_the_materials(self):
        self.script("黒猫が歩く")
        path = self.file(f"短編/素材/scene-{'a' * 20}.mp4")
        videos = self.root / "Videos"
        videos.mkdir()
        self.assertEqual(len(self.look("takes")), 1)
        videos.rename(self.root / "外したドライブ")
        self.assertEqual(self.look("takes"), [])
        (self.root / "外したドライブ").rename(videos)
        for i in range(30):
            (videos / f"{i:02d}.png").touch()
        (videos / "旅.movie.json").write_text(json.dumps({"movie_version": 1, "clips": [{"path": str(path)}]}), encoding="utf-8")
        real = os.scandir

        @contextmanager
        def by_name(folder):  # Windows は、名前の順に返す
            with real(folder) as found:
                yield iter(sorted(found, key=lambda entry: entry.name))
        with patch.object(library, "FILES_AT_MOST", 20), patch.object(library.os, "scandir", by_name):
            self.assertEqual(self.look("takes"), [])
            (videos / "旅.movie.json").unlink()
            self.assertEqual(len(self.look("takes")), 1)  # 絵が多いだけなら、編集は全部調べられる
            for i in range(21):
                (videos / f"{i}.json").write_text("{}", encoding="utf-8")
            self.assertEqual(self.look("takes"), [])

    def test_the_spare_folder_is_searched_only_when_it_exists(self):
        settings = QSettings(str(self.root / "a.ini"), QSettings.Format.IniFormat)
        self.assertNotIn(str(self.data / "videos"), cleanup.places(settings).folders)
        (self.data / "videos").mkdir(parents=True)
        self.assertIn(str(self.data / "videos"), cleanup.places(settings).folders)

    def test_an_edit_that_cannot_be_read_hides_the_materials(self):
        self.script("黒猫が歩く")
        (self.root / "Videos").mkdir()
        self.file(f"短編/素材/scene-{'a' * 20}.mp4")
        self.assertEqual(len(self.look("takes")), 1)
        memo, edit = self.file("Videos/メモ.json"), self.file("Videos/旅.json")
        memo.write_text("ほかのアプリの書きかけ", encoding="utf-8")
        edit.write_text("{}", encoding="utf-8")
        self.assertEqual(len(self.look("takes")), 1)
        edit.write_text('{"movie_version": 1, "clips": [{"path": "../短', encoding="utf-8")
        self.assertEqual(self.look("takes"), [])

    def test_a_large_edit_is_still_read(self):
        self.script("黒猫が歩く")
        path = self.file(f"短編/素材/scene-{'a' * 20}.mp4")
        edit = self.root / "短編" / "旅.movie.json"
        edit.write_text(json.dumps({"movie_version": 1, "note": "x" * 4_100_000, "clips": [{"path": str(path)}]}), encoding="utf-8")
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
        self.assertIn("今の版では使いません", found[0].effect)
        self.assertNotIn("また使うときは", found[0].effect)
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

    def test_the_finished_files_of_a_running_download_stay(self):
        root = self.model(wan22_model_store)
        items = self.look("models")
        part = self.file(root / "unet/second.safetensors.part", 1000)
        with patch.object(cleanup, "_held", lambda path: Path(path) == part):
            self.assertEqual(self.look("models", "partial"), [])
            outcome, = cleanup.remove(items)
        self.assertIsInstance(outcome.error, disposal.Busy)
        self.assertTrue((root / "unet/big.safetensors").is_file())
        self.assertEqual(len(self.look("models")), 1)  # 取得をやめたあとは、また選べる

    def test_a_model_being_checked_by_a_download_stays(self):
        """取得の処理が照合している間は、取りかけのファイルが無いか、開いていない。"""
        root, seen = self.model(wan22_model_store), []
        items = self.look("models")

        def check(root, item, cancel=None):
            seen.append((self.look("models", "partial"), type(cleanup.remove(items)[0].error)))
            return video_model_store.FileState(item, root / item.path, "verified")
        with patch.object(video_model_store, "_check", side_effect=check):
            video_model_store._install(root, self.files, None)
        self.assertEqual(seen, [([], disposal.Busy)] * 2)
        self.assertTrue((root / "unet/big.safetensors").is_file())
        self.assertEqual(sorted(path.name for path in root.iterdir()), ["config.json", "unet"])
        self.assertEqual(len(self.look("models")), 1)

    def test_a_mark_left_by_a_crash_does_not_keep_the_model(self):
        root = self.model(wan22_model_store)
        self.file(root / f"{video_model_store.FETCHING}ab12cd34", 0)
        found = self.look("models", "partial")
        self.assertEqual(self.names(found), ["big.safetensors", "config.json"])
        self.assertIsNone(cleanup.remove(found)[0].error)
        self.assertFalse(root.exists())  # 印だけが残ったフォルダーを、置いていかない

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
