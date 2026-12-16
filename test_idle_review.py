import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from moviemaker.desktop import create_application
from moviemaker.story_view import StoryView
from moviemaker.story import Shot
from PySide6.QtGui import QPixmap


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def test_choice_only_appends_on_accept(self):
        dialog = StoryView(None)
        self.addCleanup(dialog.deleteLater)
        dialog.set_rows((Shot("元の場面"),),refresh=False)
        original = dialog.snapshot().shots
        sample = QPixmap("examples/idle/03-fox.png")
        with patch.object(dialog,"portrait") as again,patch.object(dialog,"refresh_boards"), \
                patch("moviemaker.story_view.Playback") as playback:
            for choice in (0,2,1):
                playback.return_value.review.return_value = choice
                dialog.review_idle(Path("new.mp4"),"待機",4,sample)
                shots = dialog.snapshot().shots
                if choice in (0,2):
                    self.assertEqual(original,shots)
                else:
                    self.assertEqual(original,shots[:-1])
                    self.assertEqual(shots[-1].source,"new.mp4")
            again.assert_called_once_with(previous=Path("new.mp4"))
