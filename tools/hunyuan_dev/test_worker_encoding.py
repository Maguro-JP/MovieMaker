import venv
import io, json, shutil, subprocess, tempfile, unittest
from pathlib import Path
import numpy as np
from hunyuan15_worker_dev import encode, read_request

class Encoder(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix=".movie-dev-")
        self.addCleanup(self.tmp.cleanup)
        self.file=Path(self.tmp.name)/"output.mp4"
        self.req={"mode":"text","prompt":"全身キャラ","ffmpeg":shutil.which("ffmpeg"),"output":str(self.file)}
        self.frames=np.zeros((5, 32, 32, 3), dtype=np.float32)
        for t in range(5): self.frames[t,4:16,t*4:t*4+8]=1.0

    def test_real_h264(self):
        req=read_request(io.BytesIO(json.dumps(self.req).encode()))
        encode(req,self.frames,profiles={"text":(5,15)})
        p=subprocess.check_output([shutil.which("ffprobe"),"-v","error","-count_frames","-show_entries","stream=codec_name,width,height,avg_frame_rate,nb_read_frames","-of","json",str(self.file)])
        self.assertEqual(json.loads(p)["streams"],[{"codec_name":"h264","width":32,"height":32,"avg_frame_rate":"15/1","nb_read_frames":"5"}])
        rgb=subprocess.check_output([self.req["ffmpeg"],"-v","error","-i",str(self.file),"-f","rawvideo","-pix_fmt","rgb24","-"])
        self.assertNotEqual(rgb[:3072],rgb[-3072:])

    def test_nan_aborts(self):
        self.frames[2,0,0,0]=np.nan
        with self.assertRaisesRegex(ValueError,"RGB sample"):
            encode(self.req,self.frames,profiles={"text":(5,15)})

    def test_bad_inputs_rejected(self):
        for edits in ({"mode":"image"},{"mode":"text","image":"bad.png"},{"seed":True},{"output":"/tmp/output.mp4"}):
            with self.assertRaises(ValueError):
                read_request(io.BytesIO(json.dumps(self.req|edits).encode()))
        with self.assertRaises(ValueError):
            encode(self.req,self.frames[:4],profiles={"text":(5,15)})
        self.assertFalse(self.file.exists())

class WorkerProcess(unittest.TestCase):
    def test_both_profiles_through_actual_subprocess(self):
        from hunyuan15_managed_render import render
        import hunyuan15_worker_dev as worker
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            key="b"*32
            venv.EnvBuilder(with_pip=False,system_site_packages=True).create(root/"slots"/key)
            (root/"hunyuan15-active.json").write_text(json.dumps({"slot":key}))
            script=Path(shutil.copy(worker.__file__,root))
            (root/"hunyuan15_native_dev.py").write_text("""
import numpy as np
from PIL import Image
class RenderFailure(RuntimeError):
    pass
def render_request(req):
    if req['mode']=='text':
        assert 'image' not in req
        return np.broadcast_to(np.zeros((1,480,832,3),dtype=np.uint8),(61,480,832,3))
    with Image.open(req['image']) as i:
        x=np.asarray(i.convert('RGB'))
    assert tuple(x[0,0])==(31,51,71)
    return np.broadcast_to(x[None],(121,32,32,3))
""",encoding="utf-8")
            from PIL import Image
            im=root/"原画.png"
            Image.new("RGB",(32,32),(31,51,71)).save(im)
            for mode, count, fps, size in (("text",61,15,(832,480)),("image",121,24,(32,32))):
                req={"mode":mode,"prompt":"全身キャラ","ffmpeg":shutil.which("ffmpeg")}
                if mode=="image": req["image"]=str(im)
                self.assertEqual(render(root,req,root/(mode+".mp4"),shutil.which("ffprobe"),
                    expected_frames=count,expected_fps=fps,expected_size=size,
                    _worker=script,_check=lambda _:{"ready":True}),count)
