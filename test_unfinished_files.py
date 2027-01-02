"""強制終了で残った作りかけのファイルだけを、次の起動で片づけること。

本物のプロセスを途中で強制終了させて確かめる。作成中のファイル、完成した動画、ユーザーのファイルは消さない。
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker import atomic_output, debuglog, desktop, pipeline
from moviemaker.frames import Frame

ROOT = Path(__file__).resolve().parent
# 書き込みの途中で止まり続ける、別のアプリの代わり
WRITING = """
import sys, time
from pathlib import Path
from moviemaker.atomic_output import atomic_output
def write(tmp):
    Path(tmp).write_bytes(b"half")
    print("writing", flush=True)
    time.sleep(60)
atomic_output(sys.argv[1], write, ".mp4")
"""
SINK = """
import sys, time
from moviemaker import pipeline
from moviemaker.frames import Frame
sink = pipeline._open_sink(sys.argv[1], 64, 64, 8)
sink.write([Frame(64, 64, bytes(64 * 64 * 3))])
print("writing", flush=True)
time.sleep(60)
"""
MOTION = """
import hashlib, sys, time
from pathlib import Path
from unittest.mock import patch
from moviemaker.motion_plan import MotionPlan
reference = Path(sys.argv[1]).with_name("ref.png")
def take(*args, **kwargs):
    print("writing", flush=True)
    time.sleep(60)
with patch("moviemaker.story.portrait_take", take):
    MotionPlan(hashlib.sha256(reference.read_bytes()).hexdigest(), (1, 2, 3, 4), 0, True, 3).render(
        reference, sys.argv[1], lambda: None, lambda _: None)
"""


class UnfinishedFileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.saved = self.root / "動画"
        self.saved.mkdir()
        (self.saved / "ref.png").write_bytes(b"picture")
        env = patch.dict(os.environ, {"MOVIEMAKER_LOG_DIR": str(self.root / "logs")})
        env.start()
        self.addCleanup(env.stop)

    def start(self, code, name="a.mp4"):
        """code を別のプロセスで動かし、書き始めるまで待つ。"""
        process = subprocess.Popen([sys.executable, "-c", code, str(self.saved / name)], cwd=ROOT, stdout=subprocess.PIPE)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        self.assertEqual(process.stdout.readline().strip(), b"writing")
        return process

    def names(self):
        return sorted(path.name for path in self.saved.iterdir() if path.name != "ref.png")

    def records(self):
        return list((self.root / "logs" / "unfinished").glob("*"))

    def settle(self):
        """止めたアプリの ffmpeg が、書きかけのファイルを放すまで待ちながら片づける。"""
        for _ in range(50):
            if not atomic_output.clear_unfinished():
                return
            time.sleep(.1)

    def test_killed_writing_is_cleared_at_the_next_start(self):
        for code, left in ((WRITING, ".moviemaker-"), (SINK, ".moviemaker-"), (MOTION, "a.motion.json")):
            with self.subTest(left=left):
                process = self.start(code)
                self.assertTrue(any(name.startswith(left) for name in self.names()), self.names())
                process.kill()
                process.wait()
                if code is SINK:
                    # 残された ffmpeg が書き終えるまで待つ。書き始める前に消すと、ffmpeg が同じ名前で作り直す。
                    for _ in range(100):
                        if (self.saved / self.names()[0]).stat().st_size:
                            break
                        time.sleep(.1)
                self.assertTrue(self.names())
                self.settle()
                self.assertEqual(self.names(), [])
                self.assertEqual(self.records(), [])

    def test_files_being_written_by_another_app_are_kept(self):
        for code in (WRITING, MOTION):
            self.start(code, f"{len(code)}.mp4")
        before = self.names()
        self.assertEqual(len(before), 2)
        atomic_output.clear_unfinished()
        self.assertEqual(self.names(), before)
        self.assertEqual(len(self.records()), 2)

    def test_files_that_are_not_left_by_the_app_are_kept(self):
        for name in (".moviemaker-memo.mp4", "b.motion.json"):
            (self.saved / name).write_text("mine")
        # 強制終了のあとに、動画ができた設定、中身を書き換えた設定は、消さない。
        for change in (lambda: (self.saved / "a.mp4").write_bytes(b"video"),
                       lambda: (self.saved / "a.motion.json").write_text("edited")):
            process = self.start(MOTION)
            process.kill()
            process.wait()
            change()
            self.settle()
            self.assertIn("a.motion.json", self.names())
            self.assertEqual(self.records(), [])
            (self.saved / "a.motion.json").unlink()
            (self.saved / "a.mp4").unlink(missing_ok=True)
        self.assertEqual(self.names(), [".moviemaker-memo.mp4", "b.motion.json"])

    def test_broken_records_delete_nothing(self):
        mine = self.saved / "mine.mp4"
        mine.write_bytes(b"video")
        folder = self.root / "logs" / "unfinished"
        folder.mkdir(parents=True)
        for number, text in enumerate(("{", "[]", json.dumps({"file": str(mine)}), json.dumps({"file": 3}),
                                       json.dumps({"file": str(self.saved)}), json.dumps({"file": ".moviemaker-memo.mp4"}))):
            (folder / f"{number}.json").write_text(text, encoding="utf-8")
        atomic_output.clear_unfinished()
        self.assertEqual(self.names(), ["mine.mp4"])

    def test_finished_failed_and_stopped_writing_leave_no_record(self):
        atomic_output.atomic_output(self.saved / "a.txt", lambda tmp: Path(tmp).write_text("ok"), ".txt")
        with self.assertRaises(ZeroDivisionError):
            atomic_output.atomic_output(self.saved / "b.txt", lambda tmp: 1 / 0, ".txt")
        sink = pipeline._open_sink(str(self.saved / "c.mp4"), 64, 64, 8)
        self.assertEqual(len(self.records()), 1)
        sink.write([Frame(64, 64, bytes(64 * 64 * 3))])
        sink.abort()
        sink = pipeline._open_sink(str(self.saved / "d.mp4"), 64, 64, 8)
        sink.write([Frame(64, 64, bytes(64 * 64 * 3))])
        sink.close()
        pipeline._encode([Frame(64, 64, bytes(64 * 64 * 3))], 8, str(self.saved / "e.mp4"), str(self.root))
        self.assertEqual(self.names(), ["a.txt", "d.mp4", "e.mp4"])
        self.assertEqual(self.records(), [])

    def test_writing_goes_on_when_the_record_cannot_be_kept(self):
        (self.root / "logs").write_text("not a folder")
        atomic_output.atomic_output(self.saved / "a.txt", lambda tmp: Path(tmp).write_text("ok"), ".txt")
        self.assertEqual(self.names(), ["a.txt"])
        self.assertFalse(atomic_output.clear_unfinished())

    def test_app_clears_them_when_it_starts(self):
        process = self.start(WRITING)
        process.kill()
        process.wait()
        app = desktop.create_application()
        before = set(threading.enumerate())
        with patch.object(desktop, "Editor"), patch.object(debuglog, "start"), patch.object(sys, "argv", ["MovieMaker"]), \
                patch.object(desktop, "create_application", return_value=type("App", (), {"exec": lambda self: 0})()):
            self.assertEqual(desktop.main(), 0)
        for _ in range(100):
            if not self.names():
                break
            time.sleep(.05)
        self.assertEqual(self.names(), [])
        self.assertIsNotNone(app)
        for thread in set(threading.enumerate()) - before:  # 裏の処理が記録を書く間に片付けると、ディレクトリを消せない
            thread.join(20)


if __name__ == "__main__":
    unittest.main()
