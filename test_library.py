"""作った動画の記録、削除、名前の変更。画面と、本物のごみ箱は使わない。"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings

from moviemaker import disposal, library
from moviemaker.cutting import Clip, Movie
from moviemaker.disposal import Busy, NoTrash


class Case(unittest.TestCase):
    def setUp(self):
        self.root = Path(os.path.realpath(self.enterContext(tempfile.TemporaryDirectory())))
        self.enterContext(patch.dict(os.environ, {"MOVIEMAKER_LOG_DIR": str(self.root / "logs")}))
        self.settings = QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat)
        self.addCleanup(self.settings.sync)
        self.bin = self.root / "ごみ箱"
        self.bin.mkdir()

    def file(self, name, data=b"movie"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def trash(self, path):
        kept = self.bin / f"{len(os.listdir(self.bin))}-{Path(path).name}"
        os.rename(path, kept)
        return str(kept)

    def entry(self, name, **more):
        return {"path": str(self.file(name)), "prompt": "海", **more}

    def film(self, folder="短編"):
        """短編の完成動画と、そろいの控え。"""
        video = self.file(f"{folder}/作品-01.mp4")
        self.file(f"{folder}/作品-01.movie.json", b'{"movie_version": 1, "clips": []}')
        self.file(f"{folder}/作品-01.story.json", json.dumps({"brief": "雨の街", "shots": []}).encode())
        self.file(f"{folder}/素材/scene-{'a' * 20}.mp4")
        return video


class RecordTest(Case):
    def test_every_movie_is_kept_though_the_history_holds_thirty(self):
        for i in range(120):
            library.record(self.settings, {"path": str(self.root / f"{i}.mp4"), "prompt": f"{i} 番"})
        self.settings.sync()
        again = QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat)
        self.assertEqual(len(library.records(again)), 120)

    def test_history_from_an_older_version_is_included_once(self):
        history = [self.entry("a.mp4"), self.entry("b.mp4"), {"broken": 1}, "x"]
        library.record(self.settings, {**history[0], "prompt": "新しい記録"})
        found = {Path(e["path"]).name: e["prompt"] for e in library.records(self.settings, history)}
        self.assertEqual(found, {"a.mp4": "新しい記録", "b.mp4": "海"})

    def test_broken_records_are_skipped(self):
        for i, value in enumerate(("{", "[]", '{"path": 3, "prompt": ""}', '{"path": "", "prompt": ""}')):
            self.settings.setValue(f"{library.ITEMS}/{i}", value)
        self.assertEqual(library.records(self.settings), [])

    def test_only_the_item_of_a_wrong_kind_is_dropped(self):
        wrong = {"made": ["昨日", 1e20, True, float("nan")], "engine": [["x"], 3], "size_bytes": ["big", -1], "seconds": ["4", {}], "model_path": [7], "prompt": [None, 5]}
        for key, values in wrong.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    entry = {"path": "/a.mp4", "prompt": "海", "engine": "turbo", "made": 5, "size_bytes": 9, "seconds": 4, "model_path": "", key: value}
                    library.restore(self.settings, entry)
                    kept, = library.records(self.settings, [entry])
                    want = {**entry, "prompt": ""} if key == "prompt" else {k: v for k, v in entry.items() if k != key}
                    self.assertEqual(kept, want)

    def test_only_movies_of_this_app_are_found_without_a_record(self):
        self.file("Videos/MovieMaker_20261224_101112.mp4")
        self.file("Videos/MovieMaker_20261224_101112_02.mp4")
        self.file("Videos/旅行.mp4")
        self.file("Videos/作品-01.mp4")  # 短編の控えが無いので、このアプリの物とは言えない
        film = self.film()
        known = [str(self.root / "Videos" / "MovieMaker_20261224_101112.mp4")]
        found = library.discover([self.root / "Videos", film.parent, self.root / "無い"], known)
        self.assertEqual(sorted(Path(e["path"]).name for e in found), ["MovieMaker_20261224_101112_02.mp4", "作品-01.mp4"])
        self.assertEqual([e["prompt"] for e in found if e.get("engine") == "story"], ["雨の街"])

    def test_folders_are_remembered_newest_first_and_bounded(self):
        for i in range(60):
            library.remember_folder(self.settings, self.root / str(i))
        library.remember_folder(self.settings, self.root / "55")
        library.remember_folder(self.settings, "相対")
        library.remember_folder(self.settings, "")
        kept = self.settings.value(library.FOLDERS, [], type=list)
        self.assertEqual((len(kept), Path(kept[0]).name, Path(kept[1]).name), (40, "55", "59"))


class UsesTest(Case):
    def test_edits_stories_and_projects_are_found(self):
        a, b, c = (self.file(f"Videos/{name}.mp4") for name in "abc")
        Movie((Clip(str(a), 1000, 1000),)).save(self.root / "Videos" / "編集.movie.json")  # 同じフォルダーは相対、ほかは絶対
        Movie((Clip(str(a), 1000, 1000),)).save(self.root / "app.movie.json")
        self.file("短編/脚本.story.json", json.dumps({"brief": "", "shots": [{"source": str(b)}, {"source": ""}]}).encode())
        self.file("企画/p.json", json.dumps({"frames": [], "last_video": os.path.join("..", "Videos", "b.mp4")}).encode())
        self.file("企画/壊れた.json", b"{")
        found = library.uses([str(a), str(b), str(c)], [self.root, self.root / "短編", self.root / "企画"])
        self.assertEqual({Path(k).name: sorted(Path(v).name for v in names) for k, names in found.items()},
                         {"a.mp4": ["app.movie.json", "編集.movie.json"], "b.mp4": ["p.json", "脚本.story.json"]})


class DiscardTest(Case):
    def remove(self, entries, made=None, **how):
        return library.discard(entries, [e["path"] for e in entries] if made is None else made, trash=self.trash, **how)

    def test_a_movie_goes_with_its_notes_and_comes_back(self):
        entry = self.entry("a.mp4")
        note, other = self.file("a.motion.json"), self.file("ab.motion.json")
        mine = self.file("a.movie.json")  # 動画編集で、利用者が残した編集の続き
        result, = self.remove([entry])
        self.assertIsNone(result.error)
        self.assertEqual([Path(entry["path"]).exists(), note.exists(), other.exists(), mine.exists()], [False, False, True, True])
        library.bring_back(result)
        self.assertEqual([Path(entry["path"]).exists(), note.exists()], [True, True])

    def test_an_unrecorded_movie_stays(self):
        entry = self.entry("旅行.mp4")
        result, = self.remove([entry], made=[])
        self.assertIsNotNone(result.error)
        self.assertTrue(Path(entry["path"]).is_file())

    def test_a_film_leaves_the_script_being_written_and_edited_notes(self):
        video = self.film()
        story, edit = video.with_suffix(".story.json"), video.with_suffix(".movie.json")
        self.assertEqual({p.name for p in library.companions(video)}, {story.name, edit.name})
        self.assertEqual({p.name for p in library.companions(video, keep=[str(story)])}, {edit.name})
        done = video.stat().st_mtime
        os.utime(edit, (done + 3600, done + 3600))  # 動画ができたあとに、続きを編集した
        self.assertEqual({p.name for p in library.companions(video)}, {story.name})
        self.remove([{"path": str(video), "prompt": ""}])
        self.assertTrue(edit.is_file())
        self.assertEqual(len(os.listdir(video.parent / "素材")), 1)  # 素材は、続きの脚本も使う

    def test_one_failure_does_not_stop_the_rest(self):
        entries = [self.entry("a.mp4"), self.entry("b.mp4"), self.entry("c.mp4")]
        os.unlink(entries[0]["path"])
        results = self.remove(entries, locked=[entries[1]["path"]])
        self.assertEqual([type(r.error) for r in results], [disposal.Gone, Busy, type(None)])
        self.assertTrue(Path(entries[1]["path"]).is_file())
        self.assertFalse(Path(entries[2]["path"]).exists())

    def test_a_lost_connection_keeps_the_results_so_far(self):
        entries, real = [self.entry(name) for name in ("a.mp4", "b.mp4", "c.mp4")], library.companions

        def lost(video, keep=()):
            if Path(video).name == "b.mp4":
                raise OSError(64, "切断")
            return real(video, keep)
        with patch.object(library, "companions", lost):
            results = self.remove(entries)
        self.assertEqual([bool(each.moved) for each in results], [True, False, True])
        self.assertIn("切断", str(results[1].error))

    def test_another_movie_under_the_same_name_stays(self):
        entry = self.entry("a.mp4", size_bytes=5)
        self.file("a.mp4", b"a different movie")
        result, = self.remove([entry])
        self.assertEqual(str(result.error), disposal.REPLACED)
        self.assertTrue(Path(entry["path"]).is_file())

    def test_a_movie_put_back_by_hand_counts_as_back(self):
        entry = self.entry("a.mp4")
        result, = self.remove([entry])
        os.rename(result.moved[0].kept, entry["path"])
        library.bring_back(result)
        os.unlink(entry["path"])
        self.file("a.mp4", b"a different movie")
        with self.assertRaises(disposal.Gone):
            library.bring_back(result)

    def test_without_a_trash_nothing_goes_until_agreed(self):
        entry = self.entry("a.mp4")

        def none(path):
            raise NoTrash("ごみ箱が無い")
        result, = library.discard([entry], [entry["path"]], trash=none)
        self.assertIsInstance(result.error, NoTrash)
        self.assertTrue(Path(entry["path"]).is_file())
        result, = library.discard([entry], [entry["path"]], trash=none, forever=True)
        self.assertEqual((result.error, result.moved[0].kept, Path(entry["path"]).exists()), (None, "", False))


class RenameTest(Case):
    def test_the_movie_and_its_motion_are_renamed(self):
        entry = self.entry("a.mp4")
        self.file("a.motion.json")
        target = library.rename(entry["path"], " 海の夕暮れ.mp4 ", [entry["path"]])
        self.assertEqual(target, self.root / "海の夕暮れ.mp4")
        self.assertTrue(target.is_file() and (self.root / "海の夕暮れ.motion.json").is_file())
        self.assertFalse((self.root / "a.mp4").exists() or (self.root / "a.motion.json").exists())

    def test_names_windows_cannot_use_are_refused(self):
        for name in ("", "  ", ".mp4", "a/b", "a\\b", "a:b", "a?", "CON", "com1.x", "a.", "海" * 80, "a\nb"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                library.new_name(self.root / "a.mp4", name)

    def test_another_file_is_never_overwritten(self):
        entry, other = self.entry("a.mp4"), self.file("b.mp4", b"other")
        for text in ("b", "c"):
            self.file("c.motion.json", b"other")
            self.file("a.motion.json")
            with self.subTest(text=text), self.assertRaises(ValueError):
                library.rename(entry["path"], text, [entry["path"]])
        self.assertEqual(other.read_bytes(), b"other")
        self.assertTrue(Path(entry["path"]).is_file())

    def test_a_film_and_an_unrecorded_movie_keep_their_names(self):
        film, other = self.film(), self.file("旅行.mp4")
        for path, made in ((film, [str(film)]), (other, [])):
            with self.assertRaises(ValueError):
                library.rename(path, "別の名前", made)
            self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
