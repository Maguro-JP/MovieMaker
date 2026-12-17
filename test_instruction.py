"""指示画面の品質・題材・画角の選択欄と、生成への配線の確認。"""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtWidgets import QApplication, QFileDialog
except ModuleNotFoundError as exc:
    if exc.name != "PySide6":
        raise
    QApplication = None

if QApplication is not None:
    from moviemaker.frames import Frame
    from moviemaker.instruction import InstructionJob, Instructions, Request
    from moviemaker.pipeline import DEFAULT_CRF
    from moviemaker.presets import resolve_preset, resolve_subject_profile


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class TestInstructionChoices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.widget = Instructions()

    def test_defaults_match_legacy_behaviour(self):
        # 未選択なら従来どおり: 320x180・既定プリセット・題材なし。
        self.assertEqual(self.widget.quality.currentData(), "standard")
        self.assertIsNone(self.widget.subject.currentData())
        self.assertEqual(self.widget.aspect.currentData(), "16:9")
        self.assertEqual(self.widget.width.value(), 320)
        self.assertEqual(self.widget.height.value(), 180)

    def test_aspect_choices_set_size(self):
        cases = {(16, 9): (320, 180), (4, 3): (320, 240),
                 (9, 16): (180, 320), (1, 1): (320, 320)}
        for ratio, expected in cases.items():
            index = self.widget.aspect.findData(f"{ratio[0]}:{ratio[1]}")
            self.assertGreaterEqual(index, 0)
            self.widget.aspect.setCurrentIndex(index)
            self.assertEqual(
                (self.widget.width.value(), self.widget.height.value()),
                expected, ratio)

    def test_subject_profile_drives_long_side(self):
        # 題材 person の gen_long_side が生成サイズの長辺になる。
        index = self.widget.subject.findData("person")
        self.assertGreaterEqual(index, 0)
        self.widget.subject.setCurrentIndex(index)
        long_side = resolve_subject_profile("person")["gen_long_side"]
        self.assertEqual(self.widget.width.value(), long_side)
        self.assertEqual(self.widget.height.value(), long_side * 9 // 16)

    def test_manual_size_becomes_custom_and_survives_subject_change(self):
        self.widget.width.setValue(640)
        self.widget.height.setValue(360)
        self.assertIsNone(self.widget.aspect.currentData())
        index = self.widget.subject.findData("person")
        self.widget.subject.setCurrentIndex(index)
        self.assertEqual(
            (self.widget.width.value(), self.widget.height.value()),
            (640, 360))

    def test_choose_output_emits_request_with_choices(self):
        self.widget.prompt.setPlainText("夕焼けの空")
        self.widget.quality.setCurrentIndex(
            self.widget.quality.findData("high"))
        self.widget.subject.setCurrentIndex(
            self.widget.subject.findData("person"))
        self.widget.aspect.setCurrentIndex(
            self.widget.aspect.findData("4:3"))
        seen = []
        self.widget.requested.connect(seen.append)
        with tempfile.TemporaryDirectory() as tmp:
            dest = str(Path(tmp) / "out.mp4")
            with patch.object(QFileDialog, "getSaveFileName",
                              return_value=(dest, "")):
                self.widget.choose_output()
        self.assertEqual(len(seen), 1)
        req = seen[0]
        self.assertEqual(req.quality, "high")
        self.assertEqual(req.subject, "person")
        long_side = resolve_subject_profile("person")["gen_long_side"]
        self.assertEqual((req.width, req.height),
                         (long_side, long_side * 3 // 4))
        self.assertEqual(req.destination, dest)

    def test_odd_size_is_rejected_before_request(self):
        self.widget.prompt.setPlainText("夕焼けの空")
        self.widget.width.setValue(321)
        seen, errors = [], []
        self.widget.requested.connect(seen.append)
        self.widget.save_error.connect(errors.append)
        self.widget.choose_output()
        self.assertEqual(seen, [])
        self.assertEqual(len(errors), 1)


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class TestInstructionJobWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _run_job(self, request, dest):
        captured = {}

        def fake_make(prompt, out_path, **kwargs):
            captured.update(kwargs)
            captured["prompt"] = prompt
            captured["out_path"] = out_path
            return SimpleNamespace(
                thumbnail=Frame(2, 2, bytes(2 * 2 * 3)))

        outcomes = []
        job = InstructionJob(request, None)
        job.outcome.connect(lambda *args: outcomes.append(args))
        with patch("moviemaker.instruction.make_animation", fake_make), \
                patch("moviemaker.instruction.require_decodable_video",
                      lambda path: None):
            job.run()
        return captured, outcomes

    def test_request_choices_reach_make_animation(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = str(Path(tmp) / "out.mp4")
            req = Request("空", None, 1, 8, dest,
                          width=640, height=360, quality="high",
                          subject="person")
            captured, outcomes = self._run_job(req, dest)
        self.assertEqual(captured["width"], 640)
        self.assertEqual(captured["height"], 360)
        self.assertEqual(captured["crf"], resolve_preset("high")["crf"])
        self.assertEqual(outcomes, [(dest, "", False)])

    def test_default_request_keeps_legacy_size_and_crf(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = str(Path(tmp) / "out.mp4")
            req = Request("空", None, 1, 8, dest)
            captured, outcomes = self._run_job(req, dest)
        self.assertEqual((captured["width"], captured["height"]), (320, 180))
        self.assertEqual(captured["crf"], DEFAULT_CRF)
        self.assertEqual(outcomes, [(dest, "", False)])


if __name__ == "__main__":
    unittest.main()
