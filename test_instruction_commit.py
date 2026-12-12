"""動画の保存確定と停止を別の地点で疑う。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    from moviemaker.instruction import InstructionJob, Request
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    InstructionJob = None
from moviemaker.frames import solid
from moviemaker.pipeline import find_ffmpeg


@unittest.skipIf(InstructionJob is None, "Desktop UI tests require PySide6")
class InstructionCommitTest(unittest.TestCase):
    def setUp(self):
        try:
            find_ffmpeg()
        except RuntimeError:
            self.skipTest("ffmpeg missing")
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.target = Path(self.temp.name) / "existing.mp4"
        self.prior = b"PREVIOUS"
        self.target.write_bytes(self.prior)
        self.job = InstructionJob(Request("青空の下で赤いボール", None, 1, 8,
                                          str(self.target)), None)
        self.results = []
        self.job.outcome.connect(lambda *args: self.results.append(args))

    def test_non_video_never_replaces_existing_output(self):
        def broken(_prompt, path, **kwargs):
            Path(path).write_bytes(b"\x00\x00\x00\x10ftypfakefake")
            return SimpleNamespace(thumbnail=solid(2, 2, (255, 0, 0)))
        with patch("moviemaker.instruction.make_animation", side_effect=broken):
            self.job.run()
        self.assertEqual(self.target.read_bytes(), self.prior)
        path, error, stopped = self.results[-1]
        self.assertEqual(path, "")
        self.assertIn("再生できない", error)
        self.assertFalse(stopped)

    def test_stop_before_commit_preserves_previous_file(self):
        commit = self.job._commit
        accepted = []
        def stop_then_commit(src, dest):
            accepted.append(self.job.stop())
            return commit(src, dest)
        with patch.object(self.job, "_commit", side_effect=stop_then_commit):
            self.job.run()
        self.assertEqual(accepted, [True])
        self.assertEqual(self.results, [("", "", True)])
        self.assertEqual(self.target.read_bytes(), self.prior)

    def test_after_commit_decision_stop_cannot_claim_success(self):
        self.target.unlink()
        rename = self.job._rename
        accepted = []
        def already_committing(src, dest):
            accepted.append(self.job.stop())
            return rename(src, dest)
        with patch.object(self.job, "_rename", side_effect=already_committing):
            self.job.run()
        self.assertEqual(accepted, [False])
        self.assertEqual(self.results, [(str(self.target), "", False)])
        self.assertEqual(self.target.read_bytes()[4:8], b"ftyp")


    def test_another_writer_creating_output_at_commit_is_not_clobbered(self):
        self.target.unlink()
        rename = self.job._rename
        def create_conflict(src, dest):
            Path(dest).write_bytes(b"other writer")
            return rename(src, dest)
        with patch.object(self.job, "_rename", side_effect=create_conflict):
            self.job.run()
        self.assertEqual(self.target.read_bytes(), b"other writer")
        self.assertEqual(self.results[-1][0], "")
        self.assertIn("上書きしません", self.results[-1][1])
        self.assertFalse(list(self.target.parent.glob(".moviemaker-*")))


if __name__ == "__main__":
    unittest.main()
