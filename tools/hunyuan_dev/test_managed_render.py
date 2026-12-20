import json, os, shutil, subprocess, sys, tempfile, unittest, venv
from pathlib import Path
from unittest.mock import patch
from hunyuan15_managed_render import render, RenderError, run_external

class ManagedRender(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name)
        key="a"*32
        cls.slot=cls.root/"slots"/key
        venv.EnvBuilder(with_pip=False).create(cls.slot)
        (cls.root/"hunyuan15-active.json").write_text(json.dumps({"slot":key}))
        cls.worker=cls.root/"worker.py"
        cls.worker.write_text("""
import json, os, sys, subprocess
from pathlib import Path
r=json.load(sys.stdin.buffer)
assert os.path.samefile(sys.prefix, r['prefix']), 'fixture-venv'
assert sys.flags.isolated and sys.flags.dont_write_bytecode, 'fixture-flags'
assert os.environ['HF_HUB_OFFLINE']=='1', 'fixture-offline'
assert r['prompt']=='全身キャラ', 'fixture-prompt'
p=Path(r['output'])
if r.get('fail'):
    p.write_bytes(b'aborted')
    sys.exit(1)
if r.get('slow'):
    import time
    p.write_bytes(b'partial')
    time.sleep(10)
if r.get('bad'):
    p.write_bytes(b'not a video')
    sys.exit(0)
if r.get('race'): Path(r['race']).write_bytes(b'existing')
subprocess.run([r['ffmpeg'],'-v','error','-f','lavfi','-i','testsrc2=size=32x32:rate=5','-frames:v','5','-c:v','libx264',str(p)],check=True)
if 'receipt' in r: p.with_suffix('.size.json').write_text(r['receipt'], encoding='utf-8')
""",encoding="utf-8")

    def setUp(self):
        self.out=self.root/"試験.mp4"
        self.out.unlink(missing_ok=True)
        media_dir = os.environ.get("MOVIEMAKER_DEV_MEDIA_DIR")
        if media_dir:
            suffix = ".exe" if os.name == "nt" else ""
            media = Path(media_dir)
            ffmpeg, ffprobe = (media / (name + suffix) for name in ("ffmpeg", "ffprobe"))
            self.assertTrue(ffmpeg.is_absolute() and ffmpeg.is_file(), "Pinned FFmpeg missing")
            self.assertTrue(ffprobe.is_absolute() and ffprobe.is_file(), "Pinned ffprobe missing")
            ffmpeg, ffprobe = str(ffmpeg), str(ffprobe)
        else:
            ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
        self.req={"mode":"text","prompt":"全身キャラ","prefix":str(self.slot),"ffmpeg":ffmpeg}
        self.probe=ffprobe

    def invoke(self, expected_frames=5, **kwargs):
        def diagnose_worker(args, **launch):
            if str(self.worker) not in args:
                return run_external(args, **launch)
            launch["stderr"] = subprocess.PIPE
            result = run_external(args, **launch)
            if result.returncode and not self.req.get("fail"):
                report = result.stderr[-4096:]
                reasons = (
                    (b"fixture-venv", "venv identity"),
                    (b"fixture-flags", "isolated Python flags"),
                    (b"fixture-offline", "offline environment"),
                    (b"fixture-prompt", "prompt roundtrip"),
                    (b"JSONDecodeError", "JSON decoding"),
                    (b"UnicodeDecodeError", "Unicode decoding"),
                    (b"CalledProcessError", "FFmpeg fixture subprocess"),
                    (b"FileNotFoundError", "fixture input/output missing"),
                )
                stage = next((label for marker, label in reasons if marker in report), "unclassified")
                print(f"Synthetic I2V worker exited {result.returncode}: {stage}", file=sys.stderr)
            return result

        with patch("hunyuan15_managed_render.run_external", side_effect=diagnose_worker):
            return render(self.root,self.req,self.out,self.probe,_worker=self.worker,expected_frames=expected_frames,**kwargs)

    def test_real_venv_ffmpeg(self):
        self.assertEqual(self.invoke(_check=lambda _:{"ready":True}),5)
        raw=subprocess.check_output([self.req["ffmpeg"],"-v","error","-i",str(self.out),"-f","rawvideo","-pix_fmt","rgb24","-"])
        n=32*32*3
        self.assertEqual(len(raw),5*n)
        self.assertNotEqual(raw[:n],raw[-n:])

    def test_failed_or_invalid_never_published(self):
        for key in ("fail","bad"):
            self.req[key]=True
            with self.assertRaises(RenderError):
                self.invoke(_check=lambda _:{"ready":True})
            del self.req[key]
            self.assertFalse(self.out.exists())
            self.assertEqual(list(self.root.glob(".movie-dev-*")),[])

    def test_existing_race_not_overwritten(self):
        self.req["race"]=str(self.out)
        with self.assertRaisesRegex(RenderError,"上書きしません"):
            self.invoke(_check=lambda _:{"ready":True})
        self.assertEqual(self.out.read_bytes(),b"existing")

    @unittest.skipUnless(os.name == "nt", "Windows rename semantics required")
    def test_windows_publish_without_hardlink(self):
        # Model a filesystem without hard-link support; the rename and actual
        # encoded data below use the Windows runner's real filesystem.
        with patch("hunyuan15_managed_render.os.link", side_effect=OSError("no hard links")) as link:
            self.assertEqual(self.invoke(expected_fps=5, _check=lambda _:{"ready":True}), 5)
            self.assertTrue(self.out.is_file())
            self.out.unlink()
            self.req["race"] = str(self.out)
            with self.assertRaisesRegex(RenderError, "上書きしません"):
                self.invoke(expected_fps=5, _check=lambda _:{"ready":True})
            self.assertEqual(self.out.read_bytes(), b"existing")
            self.assertEqual(list(self.root.glob(".movie-dev-*")), [])
            link.assert_not_called()

    def test_bad_admission_stops(self):
        with self.assertRaisesRegex(RenderError,"先に準備"):
            self.invoke(_check=lambda _:{"ready":False})
        self.assertFalse(self.out.exists())

    def test_shortened_video_not_published(self):
        with self.assertRaisesRegex(RenderError,"完成した動画"):
            self.invoke(expected_frames=6,_check=lambda _:{"ready":True})
        self.assertFalse(self.out.exists())

    def test_timeout_cleans_stage(self):
        self.req["slow"]=True
        with self.assertRaisesRegex(RenderError,"時間切れ"):
            self.invoke(timeout=0.4,_check=lambda _:{"ready":True})
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.glob(".movie-dev-*")),[])

    def test_profile_mismatch_not_published(self):
        for kwargs in ({"expected_fps":15},{"expected_size":(64,32)}):
            with self.assertRaises(RenderError):
                self.invoke(_check=lambda _:{"ready":True},**kwargs)
            self.assertFalse(self.out.exists())

    def test_image_dimensions_checked_against_independent_decode(self):
        self.req.update(mode="image", receipt="[32,32]")
        self.assertEqual(self.invoke(expected_fps=5,_check=lambda _:{"ready":True}),5)
        self.assertTrue(self.out.is_file())
        self.out.unlink()
        for receipt in ("[64,32]", "[32,64]"):
            with self.subTest(receipt=receipt):
                self.req["receipt"]=receipt
                with self.assertRaisesRegex(RenderError,"動画の寸法が指定と違います"):
                    self.invoke(expected_fps=5,_check=lambda _:{"ready":True})
                self.assertFalse(self.out.exists())
                self.assertEqual(list(self.root.glob(".movie-dev-*")),[])

    def test_image_missing_or_malformed_dimensions_fail_closed(self):
        self.req["mode"]="image"
        for receipt in (None,"[true,32]","[31,32]","[1922,32]","[32,32,32]","[32,32]"+" "*40):
            with self.subTest(receipt=receipt):
                if receipt is None:
                    self.req.pop("receipt",None)
                else:
                    self.req["receipt"]=receipt
                with self.assertRaisesRegex(RenderError,"予定寸法を確認できません"):
                    self.invoke(expected_fps=5,_check=lambda _:{"ready":True})
                self.assertFalse(self.out.exists())
                self.assertEqual(list(self.root.glob(".movie-dev-*")),[])
