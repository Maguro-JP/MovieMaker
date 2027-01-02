"""API キーの置き方: 読める形でファイルに残さない、消せる、写しても使えない。"""
import base64
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from moviemaker import kept_key, pc_memory

NAME, KEY = "MOVIEMAKER_TEST_KEY", "dummy-key-for-test"


class KeptKeyTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        env = {name: value for name, value in os.environ.items() if name != NAME}
        for held in (patch.dict(os.environ, {**env, "LOCALAPPDATA": str(self.folder)}, clear=True), patch.dict(pc_memory._kept, clear=True),
                     patch.dict(kept_key._open, clear=True),
                     patch.object(kept_key.debuglog, "log_file", lambda: self.folder / "MovieMaker" / "moviemaker.log")):  # Windows では、鍵と同じ所に記録が入る
            held.start()
            self.addCleanup(held.stop)

    def reopen(self):
        pc_memory._kept.clear()
        kept_key._open.clear()

    def written(self):
        return b"".join(path.read_bytes() for path in self.folder.rglob("*") if path.is_file())

    def turned(self):
        """Windows のデータ保護の代わり。"""
        return patch.multiple(kept_key, protect=lambda data: data[::-1], reveal=lambda data: data[::-1])

    def test_the_key_comes_back_and_is_not_written_as_it_is(self):
        with self.turned():
            self.assertTrue(kept_key.keep(NAME, f"  {KEY}\n"))
            self.reopen()
            self.assertEqual(kept_key.read(NAME), KEY)
        self.assertTrue(self.written())
        self.assertNotIn(KEY.encode(), self.written())

    def test_a_pc_that_cannot_protect_it_writes_nothing(self):
        with patch.object(kept_key, "protect", side_effect=OSError):
            self.assertFalse(kept_key.keep(NAME, KEY))
        self.assertEqual(kept_key.read(NAME), KEY)
        self.assertEqual([path.name for path in self.folder.rglob("*") if path.is_file()], ["moviemaker.log"])
        for shape in (KEY.encode(), base64.b64encode(KEY.encode())):  # できなかったことの記録にも、鍵は残さない
            self.assertNotIn(shape, self.written())
        self.reopen()
        self.assertEqual(kept_key.read(NAME), "")

    def test_a_key_is_forgotten_and_the_others_stay(self):
        with self.turned():
            kept_key.keep(NAME, KEY)
            kept_key.keep("OTHER_TEST_KEY", "other")
            kept_key.keep(NAME, "")
            self.reopen()
            self.assertEqual((kept_key.read(NAME), kept_key.read("OTHER_TEST_KEY")), ("", "other"))
            kept_key.keep("OTHER_TEST_KEY", "")
        self.assertEqual(self.written(), b"")

    def test_a_key_of_another_pc_is_asked_again(self):
        with self.turned():
            kept_key.keep(NAME, KEY)
        self.reopen()
        with patch.object(kept_key, "reveal", side_effect=OSError), patch.object(kept_key.debuglog, "write") as log:
            self.assertEqual(kept_key.read(NAME), "")
        self.assertNotIn(KEY, str(log.call_args_list))

    def test_a_broken_file_is_no_key(self):
        for broken in ("{}", "[]", "{", '{"%s": 5}' % NAME, '{"%s": "%%"}' % NAME):
            with self.subTest(broken), self.turned():
                (self.folder / "MovieMaker").mkdir(exist_ok=True)
                (self.folder / "MovieMaker" / kept_key.FILE).write_text(broken, encoding="utf-8")
                self.reopen()
                self.assertEqual(kept_key.read(NAME), "")

    def test_the_environment_wins(self):
        with self.turned(), patch.dict(os.environ, {NAME: " given "}):
            kept_key.keep(NAME, KEY)
            self.assertEqual(kept_key.read(NAME), "given")

    def test_a_key_that_cannot_be_sent_is_refused(self):
        for key in ("鍵", "a b", "a\nb"):
            with self.assertRaisesRegex(ValueError, "使えない文字"):
                kept_key.keep(NAME, key)
        self.assertEqual(kept_key.read(NAME), "")

    @unittest.skipUnless(os.name == "nt", "Windows のデータ保護は、Windows だけにある")
    def test_windows_protects_it(self):
        self.assertTrue(kept_key.keep(NAME, KEY))
        self.assertNotIn(KEY.encode(), self.written())
        self.reopen()
        self.assertEqual(kept_key.read(NAME), KEY)


if __name__ == "__main__":
    unittest.main()
