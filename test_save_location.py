"""Save suggestion is deterministic and never proposes an existing filename."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from moviemaker.save_location import save_suggestion, selected_mp4


class SaveLocationTest(unittest.TestCase):
    def test_timestamp_collision_does_not_overwrite_and_uses_next_suffix(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            base = folder / "MovieMaker_20261212_122001.mp4"
            second = folder / "MovieMaker_20261212_122001_02.mp4"
            base.write_bytes(b"original")
            second.write_bytes(b"second")
            with patch("moviemaker.save_location.video_folder", return_value=folder):
                new = Path(save_suggestion(None, datetime(2026, 12, 12, 12, 20, 1)))
            self.assertEqual(new.name, "MovieMaker_20261212_122001_03.mp4")
            self.assertEqual(base.read_bytes(), b"original")
            self.assertEqual(second.read_bytes(), b"second")
            self.assertFalse(new.exists())
            self.assertEqual(selected_mp4(str(folder / "video.MP4")), str(folder / "video.MP4"))
