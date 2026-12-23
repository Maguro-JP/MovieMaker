import subprocess
import threading
import time
import unittest
from unittest.mock import patch

from moviemaker import video_preflight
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

    def test_a_generation_is_read_from_the_name_when_the_driver_cannot_tell_it(self):
        """この世代のドライバーは 527.41 まで上げられない。更新を勧めると、何度やり直しても同じ案内に戻る。"""
        invalid = (2, 'Field "compute_cap" is not a valid field to query.\n')
        for name in ("NVIDIA GeForce GT 710", "GeForce GTX 780 Ti", "NVIDIA GeForce GTX 750 Ti", "GeForce GTX TITAN Black", "GeForce 920M",
                     "NVIDIA GeForce GTX 980", "Quadro K2200", "Quadro M2000", "Quadro 2000", "Tesla K40c", "NVIDIA NVS 510"):
            with self.subTest(name):
                self.assertEqual(self.blocked(invalid, (0, f"475.14, {name}\n")), "gpu_model")
                self.assertEqual(self.blocked((0, f"475.14, [N/A], {name}\n")), "gpu_model")
        for name in ("NVIDIA GeForce GTX 1060 6GB", "GeForce GT 1030", "NVIDIA GeForce RTX 3060", "NVIDIA TITAN Xp", "GeForce MX150",
                     "Quadro P2000", "Quadro RTX 4000", "NVIDIA T400", "NVIDIA RTX A2000", "NVIDIA GeForce RTX 5090"):
            with self.subTest(name):
                self.assertEqual(self.blocked(invalid, (0, f"472.12, {name}\n")), "old_driver")
                self.assertEqual(self.blocked(invalid, (0, f"560.94, {name}\n")), "")
        self.assertEqual(self.blocked((0, "560.94, 8.6, GeForce GTX 980\n")), "")  # 世代の答えがあれば、名前より先に使う
        self.assertEqual(self.blocked(invalid, (0, "472.12, GeForce GT 710\n472.12, GeForce GTX 1060\n")), "old_driver")

    def test_the_answer_is_told_for_the_record(self):
        told = []
        with patch("moviemaker.video_preflight._driver_tool", return_value="nvidia-smi"), \
                patch("moviemaker.video_preflight.subprocess.run",
                      side_effect=[subprocess.CompletedProcess([], 2, "bad field\n", ""),
                                   subprocess.CompletedProcess([], 0, "475.14, GeForce GT 710\n", "")]):
            gpu_blocked(tell=told.append)
        text = "\n".join(told)
        for part in ("--query-gpu=driver_version,compute_cap", "bad field", "475.14, GeForce GT 710"):
            self.assertIn(part, text)
        told.clear()
        with patch("moviemaker.video_preflight._driver_tool", return_value="nvidia-smi"), \
                patch("moviemaker.video_preflight.subprocess.run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 3)):
            gpu_blocked(tell=told.append)
        self.assertIn("TimeoutExpired", "\n".join(told))

    def test_the_screen_never_waits_and_the_question_is_asked_once(self):
        release, asked = threading.Event(), []

        def slow(command, **_):
            asked.append(command)
            release.wait(10)
            return subprocess.CompletedProcess(command, 0, "560.94, 5.2, GeForce GTX 980\n", "")
        self.addCleanup(release.set)
        with patch.object(video_preflight, "_known", video_preflight._Known()), \
                patch("moviemaker.video_preflight._driver_tool", return_value="nvidia-smi"), \
                patch("moviemaker.video_preflight.subprocess.run", side_effect=slow):
            began = time.monotonic()
            self.assertEqual([video_preflight.known_blocked() for _ in range(3)], ["", "", ""])
            self.assertLess(time.monotonic() - began, 1)
            self.assertTrue(video_preflight.asking())
            self.assertFalse(video_preflight.nvidia_absent())  # GPU があるかも、待たずに答える
            self.assertLess(time.monotonic() - began, 1)
            release.set()
            until = time.monotonic() + 10
            while video_preflight.asking() and time.monotonic() < until:
                time.sleep(.01)
            self.assertEqual(video_preflight.known_blocked(), "gpu_model")
            self.assertFalse(video_preflight.nvidia_absent())
            self.assertEqual(len(asked), 1)

    def test_a_driver_without_a_gpu_is_remembered_too(self):
        failed = subprocess.CompletedProcess([], 9, "No devices were found\n", "")
        with patch.object(video_preflight, "_known", video_preflight._Known()), \
                patch("moviemaker.video_preflight._driver_tool", return_value="nvidia-smi"), \
                patch("moviemaker.video_preflight.subprocess.run", return_value=failed) as run:
            video_preflight.known_blocked()
            video_preflight._known.thread.join(10)
            count = run.call_count
            self.assertEqual((video_preflight.known_blocked(), video_preflight.nvidia_absent()), ("", True))
            self.assertEqual(run.call_count, count)

    def test_no_answer_is_asked_again_next_time(self):
        """起動の直後は、nvidia-smi の答えが遅いことがある。その 1 回で、分からないままにしない。"""
        with patch.object(video_preflight, "_known", video_preflight._Known()), \
                patch("moviemaker.video_preflight._driver_tool", return_value="nvidia-smi"), \
                patch("moviemaker.video_preflight.subprocess.run",
                      side_effect=[subprocess.TimeoutExpired("nvidia-smi", 3),
                                   subprocess.TimeoutExpired("nvidia-smi", 3),
                                   subprocess.CompletedProcess([], 0, "516.94, 8.6, GeForce RTX 3060\n", "")]):
            for _ in range(2):
                video_preflight.known_blocked()
                until = time.monotonic() + 10
                while video_preflight.asking() and time.monotonic() < until:
                    time.sleep(.01)
            self.assertEqual(video_preflight.known_blocked(), "old_driver")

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
