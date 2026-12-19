from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
from hunyuan15_windows_package_smoke import windows_package_check, PackageSmokeError


class GateTest(TestCase):
    def setUp(self):
        self.discover=Mock(return_value=Path("/external/python"))
        self.resolve=Mock(return_value=(Path("/external/ffmpeg"),Path("/external/ffprobe")))
        self.verify=Mock(return_value={"codec":"h264","frames":6})

    def go(self, python=None, media=(None,None), *, windows=True, frozen=True):
        return windows_package_check(Path("/installed/Dev"),python,*media,windows=windows,frozen=frozen,
            discover=self.discover,resolve_media=self.resolve,verify_media=self.verify)

    def test_packaged_registry_and_bundled_route(self):
        code, result=self.go()
        self.assertEqual((code,result["ok"],result["gpu_tested"]),(0,True,False))
        self.assertEqual(result["python"]["source"],"PythonCore registry")
        self.assertEqual(result["media"]["roundtrip"]["frames"],6)
        self.discover.assert_called_once_with(None)
        self.resolve.assert_called_once_with(Path("/installed/Dev"),None,None,windows=True)

    def test_explicit_routes_are_forwarded(self):
        self.assertEqual(self.go("python",("ffmpeg","ffprobe"))[0],0)
        self.discover.assert_called_once_with("python")
        self.resolve.assert_called_once_with(Path("/installed/Dev"),"ffmpeg","ffprobe",windows=True)

    def test_non_windows_or_unfrozen_are_fail_closed(self):
        for windows,frozen in [(False,True),(True,False)]:
            code,result=self.go(windows=windows,frozen=frozen)
            self.assertEqual((code,result["stage"]),(1,"host"))
        self.discover.assert_not_called()
        self.verify.assert_not_called()

    def test_single_override_does_not_fall_back(self):
        code,result=self.go(media=("ffmpeg",None))
        self.assertEqual((code,result["stage"]),(1,"media"))
        self.discover.assert_not_called()

    def test_no_python_does_not_run_media(self):
        self.discover.return_value=None
        code,result=self.go("wrong")
        self.assertEqual((code,result["stage"]),(1,"python"))
        self.verify.assert_not_called()

    def test_missing_or_wrong_media_cannot_pass(self):
        self.resolve.return_value=None
        code,result=self.go()
        self.assertEqual((code,result["stage"]),(1,"media"))
        self.verify.assert_not_called()
        self.resolve.return_value=("ffmpeg","ffprobe")
        self.verify.side_effect=PackageSmokeError("wrong executable")
        code,result=self.go()
        self.assertEqual((code,result["stage"],result["reason"]),(1,"media","wrong executable"))
