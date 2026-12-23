import subprocess
import unittest
from unittest.mock import patch

from moviemaker.video_preflight import describe, gpu_blocked, inspect_nvidia, parse_devices


class VideoPreflightTest(unittest.TestCase):
    def blocked(self, *replies):
        """問い合わせ（世代も聞く物、ドライバーだけの物）の答えを順に渡したときの gpu_blocked。"""
        done = [reply if isinstance(reply, Exception) else subprocess.CompletedProcess([], reply[0], reply[1], "")
                for reply in replies]
        with patch("moviemaker.video_preflight._driver_tool", return_value="nvidia-smi"), \
                patch("moviemaker.video_preflight.subprocess.run", side_effect=done):
            return gpu_blocked()

    def test_only_a_gpu_that_surely_cannot_work_is_blocked(self):
        invalid = (2, 'Field "compute_cap" is not a valid field to query.\n')
        for replies, expected in (
                ([(0, "572.61, 8.9\n")], ""),
                ([(0, "610.10, 13.0\n")], ""),          # この版より新しい世代は、試してみないと分からない
                ([(0, "560.94, 6.1\n")], ""),           # GTX 10 シリーズは、Windows の wheel に入っている
                ([(0, "560.94, 6.0\n")], "gpu_model"),
                ([(0, "560.94, 5.2\n")], "gpu_model"),
                ([(0, "560.94, 5.2\n560.94, 8.6\n")], ""),   # 1 枚でも使えるなら止めない
                ([(0, "560.94, 5.2\n560.94, [N/A]\n")], ""),
                ([(0, "516.94, 8.6\n")], "old_driver"),
                ([(0, "516.94, 5.2\n")], "gpu_model"),  # ドライバーを新しくしても使えない
                ([(0, "527.41, 8.6\n")], ""),
                ([(0, "528.33, 8.6\n")], ""),
                ([invalid, (0, "472.12\n")], "old_driver"),
                ([invalid, (0, "535.98\n")], ""),
                ([invalid, (0, "[N/A]\n")], ""),
                ([(0, "")], ""), ([(0, "broken\n")], ""), ([invalid, invalid], ""),
                ([OSError("x"), OSError("x")], ""),
                ([subprocess.TimeoutExpired("nvidia-smi", 3)], "")):
            with self.subTest(replies=replies):
                self.assertEqual(self.blocked(*replies), expected)
        with patch("moviemaker.video_preflight._driver_tool", return_value=None), \
                patch("moviemaker.video_preflight.shutil.which", return_value=None):
            self.assertEqual(gpu_blocked(), "")

    def test_no_gpu_does_not_claim_playback_or_model_support(self):
        with patch("moviemaker.video_preflight._driver_tool", return_value=None), \
                patch("moviemaker.video_preflight.subprocess.run") as run:
            self.assertIn("素材編集はそのまま", describe(inspect_nvidia()))
        run.assert_not_called()

    def test_free_memory_is_used_not_only_model_name_or_total(self):
        devices = parse_devices('RTX A, 12288, 5000\nRTX B, 8192, 7120\n')
        self.assertIn("7.0 GiB", describe(devices))
        self.assertNotIn("条件の目安を満たします", describe(devices))
        self.assertIn("実生成の検証は別", describe(parse_devices("RTX A, 12288, 11500")))

    def test_partial_or_bad_reports_ignored(self):
        self.assertEqual(parse_devices("broken\nRTX, 10, 20\nRTX, 30, N/A"), ())
        with patch("moviemaker.video_preflight._driver_tool", return_value="nvidia-smi"), \
                patch("moviemaker.video_preflight.subprocess.run",
                      side_effect=subprocess.TimeoutExpired("nvidia-smi", 3)) as run:
            self.assertEqual(inspect_nvidia(), ())
        self.assertNotIn("shell", run.call_args.kwargs)
