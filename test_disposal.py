"""消してよい物の判定。保存先の外、リンクの先、ドライブの根、記録の無い動画を、消せないこと。"""
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from moviemaker import disposal
from moviemaker.disposal import Busy, Gone, Moved, NoTrash, Refused


class Case(unittest.TestCase):
    def setUp(self):
        self.base = Path(os.path.realpath(self.enterContext(tempfile.TemporaryDirectory())))
        self.root = self.base / "置き場"
        self.root.mkdir()

    def file(self, path, data=b"x"):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def link(self, path, target, folder=False):
        try:
            os.symlink(target, path, target_is_directory=folder)
        except (OSError, NotImplementedError):
            self.skipTest("この PC では、リンクを作れない")
        return path


class InsideTest(Case):
    def test_a_file_in_the_folder_is_allowed(self):
        path = self.file(self.root / "a" / "b.tmp")
        self.assertEqual(disposal.inside(path, self.root), path)

    def test_the_folder_itself_and_anything_outside_are_refused(self):
        beside = self.file(self.base / "置き場の隣" / "a.tmp")
        for path in (self.root, self.base, beside, self.root / ".." / "置き場の隣" / "a.tmp", Path("a.tmp"), "", self.root / "..",
                     str(self.root / "a") + "\0b"):
            with self.subTest(path=str(path)), self.assertRaises(Refused):
                disposal.inside(path, self.root)
        self.assertTrue(beside.is_file())

    def test_a_name_that_only_starts_the_same_is_outside(self):
        beside = self.file(self.base / "置き場2" / "a.tmp")
        with self.assertRaises(Refused):
            disposal.inside(beside, self.root)

    def test_drives_home_and_their_parents_cannot_be_the_folder(self):
        home = self.base / "利用者"
        own = self.file(home / "AppData" / "Local" / "MovieMaker" / "gpu-1.3" / "x")
        env = {"USERPROFILE": str(home), "LOCALAPPDATA": str(home / "AppData" / "Local")}
        with patch.dict(os.environ, env), patch.object(Path, "home", return_value=home):
            for root in (Path(own.anchor), self.base, home, home / "AppData", home / "AppData" / "Local"):
                with self.subTest(root=str(root)), self.assertRaises(Refused):
                    disposal.inside(own, root)
            self.assertEqual(disposal.inside(own, home / "AppData" / "Local" / "MovieMaker"), own)

    def test_a_mounted_drive_cannot_be_the_folder_or_the_thing(self):
        path = self.file(self.root / "drive" / "x")
        with patch.object(os.path, "ismount", side_effect=lambda p: Path(p) == path.parent):
            for args in ((path, path.parent), (path.parent, self.root), (path, self.root)):
                with self.assertRaises(Refused):
                    disposal.inside(*args)

    def test_links_are_refused_wherever_they_are(self):
        other = self.file(self.base / "ほか" / "大事.txt")
        self.link(self.root / "file", other)
        self.link(self.root / "folder", other.parent, True)
        for path in (self.root / "file", self.root / "folder", self.root / "folder" / "大事.txt"):
            with self.subTest(path=path.name):
                with self.assertRaises(Refused):
                    disposal.inside(path, self.root)
                with self.assertRaises(Refused):
                    disposal.erase(path, self.root)
        self.assertTrue(other.is_file())

    def test_a_root_that_leads_to_a_drive_is_refused(self):
        link = self.link(self.base / "近道", Path(self.base.anchor), True)
        with self.assertRaises(Refused):
            disposal.inside(link / "x", link)

    def test_junctions_are_links_but_cloud_files_are_not(self):
        info = lambda tag: SimpleNamespace(st_mode=stat.S_IFDIR, st_reparse_tag=tag)
        self.assertTrue(disposal.is_link(info(0xA0000003)))  # ジャンクション
        self.assertTrue(disposal.is_link(info(0xA000000C)))  # シンボリックリンク
        self.assertFalse(disposal.is_link(info(0x9000001A)))  # OneDrive の、まだ手元に無いファイル
        self.assertFalse(disposal.is_link(info(0)))

    def test_a_missing_file_is_told_apart(self):
        with self.assertRaises(Gone):
            disposal.inside(self.root / "無い", self.root)


class VideoTest(Case):
    def test_only_a_recorded_movie_can_be_removed(self):
        mine, other = self.file(self.root / "作った.mp4"), self.file(self.root / "旅行.mp4")
        self.assertEqual(disposal.made_video(mine, [str(mine)]), mine)
        for path, made in ((other, [str(mine)]), (mine, []), (self.root, [str(self.root)])):
            with self.assertRaises(Refused):
                disposal.made_video(path, made)

    def test_other_kinds_of_files_are_refused_even_if_recorded(self):
        for name in ("a.txt", "a.mov", "mp4"):
            path = self.file(self.root / name)
            with self.subTest(name=name), self.assertRaises(Refused):
                disposal.made_video(path, [str(path)])

    def test_a_link_to_someone_elses_movie_is_refused(self):
        other = self.file(self.base / "旅行.mp4")
        link = self.link(self.root / "a.mp4", other)
        with self.assertRaises(Refused):
            disposal.made_video(link, [str(link)])

    def test_only_notes_that_belong_to_the_movie_go_with_it(self):
        video = self.file(self.root / "a.mp4")
        good = [self.file(self.root / name) for name in ("a.motion.json", "a.movie.json", "a.story.json", "素材/元の脚本-ab.story.json")]
        bad = [self.file(path) for path in (self.root / "b.motion.json", self.root / "a.json", self.root / "素材" / "scene.mp4",
                                            self.base / "ほか" / "a.motion.json", self.base / "ほか" / "素材" / "元の脚本-ab.story.json")]
        for path in good:
            self.assertEqual(disposal.beside(path, video), path)
        for path in bad:
            with self.subTest(path=str(path)), self.assertRaises(Refused):
                disposal.beside(path, video)


class EraseTest(Case):
    def test_a_folder_goes_and_what_links_point_at_stays(self):
        kept = self.file(self.base / "ほか" / "大事.txt")
        self.file(self.root / "gpu" / "a" / "b.dll")
        os.chmod(self.file(self.root / "gpu" / "読むだけ.py"), stat.S_IREAD)
        self.link(self.root / "gpu" / "link", kept.parent, True)
        disposal.erase(self.root / "gpu", self.root)
        self.assertEqual(os.listdir(self.root), [])
        self.assertTrue(kept.is_file())

    def test_something_that_changed_after_the_look_stays(self):
        path = self.file(self.root / "a.tmp")
        mark = disposal.mark(path)
        path.write_bytes(b"another")
        with self.assertRaises(Refused):
            disposal.erase(path, self.root, mark)
        self.assertTrue(path.is_file())

    def test_a_stopped_removal_does_not_leave_a_usable_looking_folder(self):
        for name in "abc":
            self.file(self.root / "gpu-1.3" / name)
        calls = []

        def check():
            calls.append(1)
            if len(calls) > 2:
                raise InterruptedError
        with self.assertRaises((InterruptedError, Refused)):
            disposal.erase(self.root / "gpu-1.3", self.root, check=check)
        left = os.listdir(self.root)
        self.assertEqual(len(left), 1)
        self.assertTrue(left[0].endswith(disposal.REMOVING))
        disposal.erase(self.root / left[0], self.root)
        self.assertEqual(os.listdir(self.root), [])

    def test_a_file_in_use_is_told_in_plain_words(self):
        path = self.file(self.root / "a.tmp")
        held = PermissionError(13, "in use")
        held.winerror = 32
        with patch.object(disposal.os, "unlink", side_effect=held), self.assertRaises(Busy) as told:
            disposal.erase(path, self.root)
        self.assertNotIn("in use", str(told.exception))

    def test_size_does_not_follow_links(self):
        self.file(self.root / "a", b"1234")
        self.file(self.root / "b" / "c", b"12")
        big = self.file(self.base / "ほか" / "big", b"0" * 1000)
        self.link(self.root / "link", big.parent, True)
        self.assertEqual(disposal.size_of(self.root)[0], 6)


class TrashTest(Case):
    """本物のごみ箱には触らない。QFile を差し替えて、答えの読み方を確かめる。"""

    def trash(self, works, kept=""):
        case = self

        class File:
            def __init__(self, name):
                self.name = name

            def moveToTrash(self):
                if works:
                    place = case.base / "trash" / Path(self.name).name
                    place.parent.mkdir(exist_ok=True)
                    os.rename(self.name, place)
                    self.name = str(place) if kept else ""
                return works

            def fileName(self):
                return self.name
        return patch("PySide6.QtCore.QFile", File)

    def test_the_place_in_the_trash_is_returned_and_can_be_put_back(self):
        path = self.file(self.root / "a.mp4")
        with self.trash(True, "yes"):
            kept = disposal.to_trash(path)
        self.assertFalse(path.exists())
        disposal.put_back(Moved(str(path), kept))
        self.assertTrue(path.is_file())

    def test_a_system_that_hides_the_place_is_not_an_error(self):
        path = self.file(self.root / "a.mp4")
        with self.trash(True):
            self.assertEqual(disposal.to_trash(path), "")
        with self.assertRaises(Gone):
            disposal.put_back(Moved(str(path), ""))

    def test_without_a_trash_nothing_is_removed(self):
        path = self.file(self.root / "a.mp4")
        with self.trash(False), self.assertRaises(NoTrash):
            disposal.to_trash(path)
        self.assertTrue(path.is_file())

    def test_a_movie_in_use_is_not_mistaken_for_a_missing_trash(self):
        path = self.file(self.root / "a.mp4")
        held = PermissionError(13, "in use")
        held.winerror = 32
        with self.trash(False), patch.object(disposal.os, "rename", side_effect=held), self.assertRaises(Busy):
            disposal.to_trash(path)

    def test_a_read_only_place_is_told(self):
        path = self.file(self.root / "a.mp4")
        with self.trash(False), patch.object(disposal.os, "access", return_value=False), self.assertRaises(Refused) as told:
            disposal.to_trash(path)
        self.assertEqual(str(told.exception), disposal.READ_ONLY)

    def test_putting_back_does_not_overwrite(self):
        path, kept = self.file(self.root / "a.mp4", b"new"), self.file(self.base / "trash" / "a.mp4", b"old")
        with self.assertRaises(Refused):
            disposal.put_back(Moved(str(path), str(kept)))
        self.assertEqual((path.read_bytes(), kept.read_bytes()), (b"new", b"old"))

    def test_the_note_in_the_trash_goes_with_the_movie(self):
        for kept, note in ((self.base / "$Recycle.Bin" / "S-1" / "$RAB12.mp4", self.base / "$Recycle.Bin" / "S-1" / "$IAB12.mp4"),
                           (self.base / "Trash" / "files" / "a.mp4", self.base / "Trash" / "info" / "a.mp4.trashinfo")):
            self.file(kept), self.file(note)
            path = self.root / "a.mp4"
            disposal.put_back(Moved(str(path), str(kept)))
            self.assertTrue(path.is_file())
            self.assertFalse(note.exists())
            path.unlink()


if __name__ == "__main__":
    unittest.main()
