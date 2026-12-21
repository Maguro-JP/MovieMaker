"""GPU の準備が済んだ人には最初から AI 動画を選び、下書きを本番と取り違えさせない。"""
import os
import sys
import unittest
from unittest.mock import patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import getting_started  # noqa: E402
from moviemaker.instruction import Instructions  # noqa: E402


class EngineDefaultTest(unittest.TestCase):
    def test_ai_video_is_selected_when_gpu_is_ready(self):
        with patch.object(getting_started, "gpu_ready", return_value=(True, "")):
            form = Instructions()
        self.assertEqual(form.engine.currentData(), "wan")

    def test_draft_is_default_without_gpu_and_says_it_is_only_a_draft(self):
        with patch.object(getting_started, "gpu_ready", return_value=(False, "まだです")):
            form = Instructions()
        self.assertEqual(form.engine.currentData(), "simple")
        self.assertIn("下書き", form.explanation.text())
        self.assertIn("AI 動画", form.explanation.text())

    def test_gpu_check_failure_does_not_break_the_form(self):
        with patch.object(getting_started, "gpu_ready", side_effect=OSError("x")):
            form = Instructions()
        self.assertEqual(form.engine.currentData(), "simple")


if __name__ == "__main__":
    unittest.main()
