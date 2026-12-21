import errno
import unittest

from moviemaker import story_worker


class ConnectTimeout(Exception):
    pass


class StoryWorkerErrorTest(unittest.TestCase):
    def test_network_failure_is_japanese(self):
        self.assertIn("インターネット", story_worker.failure_text(ConnectTimeout("timed out")))

    def test_disk_full_is_japanese(self):
        self.assertIn("ディスク", story_worker.failure_text(OSError(errno.ENOSPC, "No space")))

    def test_other_errors_keep_their_text(self):
        self.assertEqual(story_worker.failure_text(ValueError("台本が空です")), "台本が空です")


if __name__ == "__main__":
    unittest.main()
