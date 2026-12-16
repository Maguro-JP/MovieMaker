from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from moviemaker.comfy_video import verify_changing_video, VideoEngineError
from moviemaker.pipeline import find_ffmpeg

class ExtendedProfileTest(unittest.TestCase):
    def test_extended_profile_real_mp4_keeps_exact_count_fps_size_and_change(self):
        ffmpeg=find_ffmpeg()
        def create(path,count, *, static=False):
            colors=([(255,0,0)]*count if static else
                    [(255,0,0)]*(count//3) + [(0,220,0)]*(count//3) + [(0,0,250)]*(count-2*(count//3)))
            data=b''.join(bytes(color)*64*36 for color in colors)
            subprocess.run([ffmpeg,'-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','64x36','-r','24','-i','pipe:0',
                            '-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(path)],input=data,check=True,timeout=20)
        with TemporaryDirectory() as temp:
            ok, extra, still=(Path(temp)/(name+'.mp4') for name in ('ok','extra','still'))
            create(ok,124); create(extra,125); create(still,124,static=True)
            opts=dict(ffmpeg=ffmpeg,expected_size=(64,36),expected_fps=24)
            with self.assertRaises(ValueError): verify_changing_video(ok,124,**opts)
            verify_changing_video(ok,124,extended_profile=True,**opts)
            for bad in (extra,still):
                with self.subTest(bad=bad.name),self.assertRaises(VideoEngineError):
                    verify_changing_video(bad,124,extended_profile=True,**opts)
            for overrides in ({'expected_fps':23},{'expected_size':(64,38)}):
                with self.subTest(overrides=overrides),self.assertRaises(VideoEngineError):
                    verify_changing_video(ok,124,extended_profile=True,**(opts|overrides))
            with self.assertRaises(ValueError): verify_changing_video(extra,125,extended_profile=True,**opts)

    def test_audio_profile_requires_real_decodable_track(self):
        ffmpeg=find_ffmpeg()
        colors=[(255,0,0)]*42+[(0,220,0)]*42+[(0,0,250)]*40
        data=b"".join(bytes(color)*64*36 for color in colors)
        with TemporaryDirectory() as temp:
            sound, silent, none=(Path(temp)/(name+".mp4") for name in ("sound","silent","none"))
            for path, source in ((sound,"sine=frequency=440:sample_rate=32000"),
                                 (silent,"anullsrc=r=32000:cl=stereo"),(none,None)):
                args=[ffmpeg,"-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","64x36","-r","24","-i","pipe:0"]
                if source is not None:
                    args+=["-f","lavfi","-i",source,"-c:a","aac","-shortest"]
                args+=["-c:v","libx264","-threads","1","-pix_fmt","yuv420p",str(path)]
                subprocess.run(args,input=data,check=True,timeout=20)
            opts=dict(ffmpeg=ffmpeg,expected_size=(64,36),expected_fps=24,extended_profile=True,require_audio=True)
            verify_changing_video(sound,124,**opts)
            verify_changing_video(silent,124,**opts)
            with self.assertRaisesRegex(VideoEngineError,"音声"):
                verify_changing_video(none,124,**opts)
