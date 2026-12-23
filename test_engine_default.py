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


class WanLengthTest(unittest.TestCase):
    """AI 動画（Wan 2.1）は 5 秒分のコマしか作れない。それより長い動画は、動きを遅くして作らずに断る。"""

    def form(self, engine="wan"):
        with patch.object(getting_started, "gpu_ready", return_value=(False, "")):
            form = Instructions()
        form.prompt.setPlainText("雪山の上にオーロラが揺れる")
        form.engine.setCurrentIndex(form.engine.findData(engine))
        return form

    def test_limit_matches_the_story_scenes(self):
        from moviemaker.instruction import WAN_SECONDS
        from moviemaker.story import scene_limit
        self.assertEqual(WAN_SECONDS, scene_limit("wan"))

    def test_wan_length_stops_at_five_seconds(self):
        form = self.form()
        self.assertEqual(form.seconds.maximum(), 5)
        form.seconds.setValue(8)
        self.assertEqual(form.seconds.value(), 5)
        self.assertIn("AI 生成 81 枚", form.estimate.text())
        self.assertTrue(form.run_button.isEnabled())
        self.assertIn("5 秒まで", form.seconds.toolTip())
        for engine in ("turbo", "simple"):
            form.engine.setCurrentIndex(form.engine.findData(engine))
            self.assertEqual(form.seconds.maximum(), 10)
            self.assertEqual(form.seconds.toolTip(), "")

    def test_longer_length_is_kept_and_refused_with_a_reason(self):
        form = self.form("turbo")
        form.seconds.setValue(8)
        asked = []
        form.requested.connect(asked.append)
        form.engine.setCurrentIndex(form.engine.findData("wan"))
        # 入力済みの秒数は、黙って縮めない。作れない理由と、次の手を見せる
        self.assertEqual((form.seconds.value(), form.seconds.maximum()), (8, 8))
        self.assertRegex(form.estimate.text(), "5 秒まで.*5 秒以下")
        self.assertNotIn("81 枚", form.estimate.text())
        self.assertFalse(form.run_button.isEnabled())
        with patch("moviemaker.instruction.QFileDialog.getSaveFileName") as dialog:
            form.choose_output()
            dialog.assert_not_called()
        self.assertEqual(asked, [])
        # 5 秒以下に直すと作れて、また長い秒数は入れられない
        form.seconds.setValue(5)
        self.assertEqual(form.seconds.maximum(), 5)
        self.assertIn("AI 生成 81 枚", form.estimate.text())
        self.assertTrue(form.run_button.isEnabled())
        # ほかの方式に替えれば、8 秒のまま作れる
        form.seconds.setMaximum(10)
        form.seconds.setValue(8)
        form.engine.setCurrentIndex(form.engine.findData("turbo"))
        self.assertTrue(form.run_button.isEnabled())
        self.assertIn("AI 生成 17 枚", form.estimate.text())

    def test_history_with_a_longer_length_is_restored_as_recorded(self):
        form = self.form("turbo")
        form.restore_ai({"engine": "wan", "prompt": "海", "seconds": 8, "fps": 24, "seed": 3})
        self.assertEqual((form.engine.currentData(), form.seconds.value()), ("wan", 8))
        self.assertFalse(form.run_button.isEnabled())
        form.restore_ai({"engine": "wan", "prompt": "海", "seconds": 4, "fps": 24, "seed": 3})
        self.assertEqual((form.seconds.value(), form.seconds.maximum()), (4, 5))
        self.assertTrue(form.run_button.isEnabled())


if __name__ == "__main__":
    unittest.main()
