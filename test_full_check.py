"""配布したアプリに通しの確認をさせる full_check の判定を確かめる。AI の部品は使わない。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import QDialog, QLabel, QPlainTextEdit, QPushButton
from moviemaker import full_check, getting_started, gpu_setup
from moviemaker.desktop import Editor, create_application
from moviemaker.pipeline import find_ffmpeg


def movie(path, source, frames=48):
    subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", source, "-frames:v", str(frames),
                    "-pix_fmt", "yuv420p", str(path)], check=True, timeout=60)


class FakeSetupDialog(QDialog):
    """準備の画面の代わり。outcome の結果で、すぐに終わる。"""
    outcome = "ok"
    finished_with = Signal(str)

    def __init__(self, parent=None, done_note=""):
        super().__init__(parent)
        self.result = self.outcome
        self.output, self.message = QPlainTextEdit(self), QLabel("回線を確かめてください", self)
        self.close_button = QPushButton("閉じる", self)
        self.close_button.clicked.connect(self.close)
        self.setup = SimpleNamespace(mode="cpu")

    def running(self):
        return False


class FullCheckTests(unittest.TestCase):
    def setUp(self):
        self.app = create_application()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.window = Editor(QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(self.window.deleteLater)

    def run_check(self, outcome="ok", source="testsrc2=size=320x180:rate=24"):
        """準備と生成だけを差し替え、指示の欄、案内の窓、作成の流れは本物を通す。"""
        ready = []

        def generate(req, *_args):
            movie(req.destination + ".tmp.mp4", source, req.seconds * req.fps)
            os.replace(req.destination + ".tmp.mp4", req.destination)

        class Job(full_check_job()):
            def run(self):
                generate(self.request)
                self.outcome.emit(self.request.destination, "", False)

        FakeSetupDialog.outcome = outcome
        with (patch.object(getting_started, "needs_setup", lambda: not ready),
              patch.object(getting_started, "ai_state", lambda: ready.append(1) or ("cpu", "")),
              patch.object(gpu_setup, "GpuSetupDialog", FakeSetupDialog), patch("moviemaker.desktop.InstructionJob", Job)):
            code = full_check.FullCheck(self.app, self.window, self.root / "out", setup_limit=10, movie_limit=30).run()
        return code, json.loads((self.root / "out" / "result.json").read_text(encoding="utf-8"))

    def test_setup_and_movie_pass_through_the_real_screens(self):
        code, record = self.run_check()
        self.assertEqual((code, record["ok"], record["error"]), (0, True, ""))
        self.assertEqual(record["steps"][1]["mode"], "cpu")
        self.assertEqual(record["steps"][2]["frames"], full_check.SECONDS * self.window.instructions.fps.value())

    def test_a_setup_that_stops_is_reported_with_its_message(self):
        code, record = self.run_check("network")
        self.assertEqual(code, 1)
        self.assertIn("回線を確かめてください", record["error"])
        self.assertEqual(len(record["steps"]), 1)

    def test_a_plain_or_still_movie_does_not_pass(self):
        for source, reason in (("color=red:size=320x180:rate=24", "ほぼ 1 色"), ("smptebars=size=320x180:rate=24", "同じです")):
            with self.subTest(source):
                movie(self.root / "a.mp4", source)
                with self.assertRaisesRegex(full_check.CheckFailed, reason):
                    full_check.look(self.root / "a.mp4", 48)

    def test_missing_frames_and_a_broken_file_do_not_pass(self):
        movie(self.root / "a.mp4", "testsrc2=size=320x180:rate=24", 40)
        with self.assertRaisesRegex(full_check.CheckFailed, "40 枚（正しくは 48 枚）"):
            full_check.look(self.root / "a.mp4", 48)
        (self.root / "b.mp4").write_bytes(b"x")
        with self.assertRaisesRegex(full_check.CheckFailed, "読めません"):
            full_check.look(self.root / "b.mp4", 48)


def full_check_job():
    from moviemaker.instruction import InstructionJob
    return InstructionJob


if __name__ == "__main__":
    unittest.main()
