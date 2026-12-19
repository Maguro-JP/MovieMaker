from pathlib import Path
import shutil
import unittest

from hunyuan15_package_smoke import check_roundtrip, PackageSmokeError


class PackageSmoke(unittest.TestCase):
    def test_missing_pair_fails_closed(self):
        with self.assertRaises(PackageSmokeError):
            check_roundtrip(None)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"),"media binaries unavailable")
    def test_real_h264_roundtrip(self):
        pair=tuple(Path(shutil.which(n)) for n in ("ffmpeg","ffprobe"))
        self.assertEqual(check_roundtrip(pair),
                        {"codec":"h264","width":64,"height":48,"fps":5,"frames":6,"gpu":False})
