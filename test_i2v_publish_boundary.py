"""Exercise real Qt worker + two real atomic publications; model is a test double."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from moviemaker import instruction
from moviemaker.atomic_output import atomic_output, publish_new_file
from moviemaker.pngcodec import write_png
from moviemaker.video_backends import DEFAULT_BACKEND, HUNYUAN_I2V
from moviemaker.minimax_h3_candidate import MINIMAX_H3_LOCAL

PAYLOAD = b"native-worker-test-only-video-bytes"
EXISTING = b"user-or-racing-writer-video"


class ImagePublishBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def run_case(self, root, *, model_id=DEFAULT_BACKEND, behavior="normal"):
        source, target = root / "元絵@2x.png", root / "書き出し.mp4"
        rgb = bytes((i * 17) % 256 for i in range(5 * 3 * 3))
        write_png(str(source), 5, 3, rgb)
        job = instruction.InstructionJob(instruction.Request(
            "手を振る", str(source), 3, 12, str(target), True, True, model_id), None)
        events, passed = [], []
        job.outcome.connect(lambda *args: events.append(args))
        plan = SimpleNamespace(local_app_data=root, cache=root,
                               device=SimpleNamespace(uuid="GPU-isolated-test"))

        if behavior == "exists":
            target.write_bytes(EXISTING)

        def native(prompt, frame, path, **options):
            staged = Path(path)
            passed.append(staged)
            self.assertEqual((frame.width, frame.height, bytes(frame.data)), (5, 3, rgb))
            self.assertEqual(prompt, "手を振る")
            self.assertEqual(options.get("model_id", DEFAULT_BACKEND), model_id)
            # Exercise the real inner exclusive publisher used by all I2V backends.
            atomic_output(staged,
                          lambda tmp: Path(tmp).write_bytes(b"" if behavior == "empty" else PAYLOAD),
                          suffix=".mp4", publish=publish_new_file)
            if behavior == "race":
                target.write_bytes(EXISTING)
            elif behavior == "cancel":
                self.assertTrue(job.stop())
            elif behavior == "error":
                raise RuntimeError("fixture failure after native staging")

        with (patch.object(instruction, "checked_setup", return_value=plan),
              patch.object(instruction, "standalone_image_video", side_effect=native) as image,
              patch.object(instruction, "standalone_text_video") as text,
              patch.object(instruction, "make_animation") as simple):
            job.run()
        image.assert_called_once()
        text.assert_not_called()
        simple.assert_not_called()
        self.assertEqual(len(events), 1)
        self.assertEqual(len(passed), 1)
        if behavior == "normal":
            self.assertEqual(events[0], (str(target), "", False))
            self.assertEqual(target.read_bytes(), PAYLOAD)
        elif behavior in ("exists", "race"):
            self.assertFalse(events[0][0])
            self.assertIn("上書きしません", events[0][1])
            self.assertEqual(target.read_bytes(), EXISTING)
        else:
            self.assertFalse(target.exists())
            if behavior == "cancel":
                self.assertEqual(events[0], ("", "", True))
            elif behavior == "empty":
                self.assertIn("空", events[0][1])
            elif behavior == "error":
                self.assertEqual(events[0], ("", "fixture failure after native staging", False))
        self.assertFalse(passed[0].exists())
        self.assertEqual({p.name for p in root.iterdir()},
                         {source.name, target.name} if target.exists() else {source.name})

    def test_new_file_for_each_image_backend_with_unicode_paths(self):
        for model in (DEFAULT_BACKEND, HUNYUAN_I2V, MINIMAX_H3_LOCAL):
            with self.subTest(model=model), TemporaryDirectory(prefix="動画 作業-") as folder:
                self.run_case(Path(folder), model_id=model)

    def test_existing_target_and_racing_target_are_never_replaced(self):
        for behavior in ("exists", "race"):
            with self.subTest(behavior=behavior), TemporaryDirectory(prefix="動画 作業-") as folder:
                self.run_case(Path(folder), behavior=behavior)

    def test_no_zero_byte_or_other_residue_on_cancel_or_error(self):
        for behavior in ("cancel", "error", "empty"):
            with self.subTest(behavior=behavior), TemporaryDirectory(prefix="動画 作業-") as folder:
                self.run_case(Path(folder), behavior=behavior)
