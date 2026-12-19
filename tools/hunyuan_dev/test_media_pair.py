import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from hunyuan15_media_pair import check_media_pair, media_pair


class MediaPairTests(unittest.TestCase):
    def test_packaged_pair_does_not_search_path_or_mix_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            pkg=root/"media-tools"
            pkg.mkdir()
            ffmpeg=pkg/"ffmpeg.exe"
            ffprobe=pkg/"ffprobe.exe"
            ffmpeg.touch()
            self.assertIsNone(media_pair(root,windows=True))
            ffprobe.touch()
            self.assertEqual(media_pair(root,windows=True),(ffmpeg,ffprobe))
            self.assertIsNone(media_pair(root,ffmpeg=ffmpeg,windows=True))
            self.assertIsNone(media_pair(root,ffmpeg,ffmpeg,windows=True))
            self.assertIsNone(media_pair(root,Path("ffmpeg.exe"),ffprobe,windows=True))
            self.assertIsNone(media_pair(root,root/"missing.exe",ffprobe,windows=True))

    def test_bad_process_and_swap_detected(self):
        pair=(Path("/mock/one"),Path("/mock/two"))
        good=subprocess.CompletedProcess([],0,b"ffmpeg version dev\n",b"")
        self.assertIn("ffprobe",check_media_pair(pair,run=lambda *a,**kw:good))
        self.assertIn("ffmpeg",check_media_pair(pair[::-1],run=lambda *a,**kw:subprocess.CompletedProcess([],0,b"ffprobe version dev",b"")))
        def timeout(*a,**kw):
            raise subprocess.TimeoutExpired([],1)
        self.assertIn("ffmpeg",check_media_pair(pair,run=timeout))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe") and os.name!="nt","local Linux media tools required")
    def test_real_packaged_binary_paths(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            pkg=root/"media-tools"
            pkg.mkdir()
            for stem in ("ffmpeg","ffprobe"):
                shutil.copyfile(shutil.which(stem),pkg/stem)
                (pkg/stem).chmod(0o755)
            self.assertEqual(check_media_pair(media_pair(root)),"")
            self.assertIn("ffmpeg",check_media_pair(media_pair(root,pkg/"ffprobe",pkg/"ffmpeg")))
