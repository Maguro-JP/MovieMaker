import subprocess
import unittest
from unittest.mock import patch

from moviemaker.video_preflight import describe, inspect_nvidia, parse_devices


class VideoPreflightTest(unittest.TestCase):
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
