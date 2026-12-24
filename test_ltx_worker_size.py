from contextlib import contextmanager
from pathlib import Path
import importlib, os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageOps
from moviemaker.chat_video import request
from moviemaker.desktop import create_application


@contextmanager
def temporary_modules(injected):
    missing = object()
    existing = {name: sys.modules.get(name, missing) for name in injected}
    sys.modules.update(injected)
    try:
        yield
    finally:
        for name, module in existing.items():
            if module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class LtxWorkerSizeTest(unittest.TestCase):
    def check_path(self, orientation, anchor, wrong=False, managed=False):
        app = create_application()
        with TemporaryDirectory() as d:
            root = Path(d)
            p = root/("source.jpg" if orientation else "source.png")
            if orientation:
                image = Image.frombytes("RGB",(213,277),bytes((i*73)%256 for i in range(213*277*3)))
                exif = image.getexif()
                exif[274] = 6
                image.save(p,exif=exif)
            else:
                Image.frombytes("RGBA",(277,213),bytes((i*83)%256 for i in range(277*213*4))).save(p)
            with Image.open(p) as source:
                canonical = ImageOps.exif_transpose(source).convert("RGBA")
                expected = Image.alpha_composite(Image.new("RGBA",canonical.size,"white"),canonical).convert("RGB")
            req = request(p, "idle 1秒" if anchor else "look left 1秒", root/"out.mp4", engine="ltx")
            self.assertEqual(req.size,(288,224))
            self.assertEqual(req.anchor,anchor)
            visit = []
            class Pipe:
                vae = SimpleNamespace(enable_tiling=lambda: None)
                @classmethod
                def from_pretrained(cls,*args,**kwargs):
                    if managed and (args[0]!=d or not kwargs["local_files_only"]):
                        raise AssertionError("managed model must be loaded from the local path only")
                    return cls()
                def encode_prompt(self, **_): return None, None
                def enable_model_cpu_offload(self): pass
                def set_progress_bar_config(self,**_): pass
                def __call__(self,**kwargs):
                    visit.append(kwargs)
                    seen = kwargs["conditions"][0].image if anchor else kwargs["image"]
                    return SimpleNamespace(frames=[[seen.crop((0,0,287,224)) if wrong else seen]*25])
            diffusers = SimpleNamespace(LTXConditionPipeline=Pipe,LTXImageToVideoPipeline=Pipe)
            torch=SimpleNamespace(bfloat16=object(),cuda=SimpleNamespace(
                is_available=lambda: True,is_bf16_supported=lambda: True),get_num_threads=lambda:1,
                set_num_threads=lambda _: None, Generator=lambda _:SimpleNamespace(manual_seed=lambda _:object()))
            modules={"idle_review":SimpleNamespace(sample_check=lambda _:None, warning=lambda *_:""),
                     "torch":torch,"diffusers":diffusers,"diffusers.pipelines.ltx.pipeline_ltx_condition":
                     SimpleNamespace(LTXVideoCondition=SimpleNamespace)}
            with temporary_modules(modules), patch.object(sys,"path",[str(Path(__file__).parent/"moviemaker"),*sys.path]):
                worker=importlib.import_module("moviemaker.generate_ai")
                cfg=dict(engine="ltx",size=req.size,count=25,seed=3,prompt="idle",
                         folder=d,reference=str(p),anchor=anchor,model_profile="ltx-0.9.5" if managed else "")
                (root/"model_index.json").write_text("{}")
                with patch.object(worker,"stage"), patch.dict(os.environ,{"MOVIEMAKER_LTX": d}):
                    if wrong:
                        with self.assertRaisesRegex(ValueError,"拡縮せず停止"):
                            worker.main(cfg)
                    else:
                        worker.main(cfg)
            got=visit[0]
            if managed: self.assertEqual((got["decode_timestep"],got["image_cond_noise_scale"],got["guidance_scale"]),(0.05,0.025,5.0))
            if anchor:
                self.assertEqual([entry.frame_index for entry in got["conditions"]],[0,24])
                images=[entry.image for entry in got["conditions"]]
            else:
                images=[got["image"]]
            for framed in images:
                self.assertEqual(framed.crop((5,5,282,218)).tobytes(),expected.tobytes())
            if wrong:
                self.assertFalse((root/"0000.png").exists())
            else:
                self.assertEqual(len(list(root.glob("[0-9][0-9][0-9][0-9].png"))),25)
                with Image.open(root/"0024.png") as last:
                    self.assertEqual(last.size,(288,224))
                    self.assertEqual(last.crop((5,5,282,218)).tobytes(),expected.tobytes())

    def test_rotated_jpeg_start_and_end(self): self.check_path(True, True)
    def test_transparent_png(self): self.check_path(False, False)
    def test_generated_shape_is_not_rescaled(self): self.check_path(False, False, True)

    def test_managed_rotated_jpeg_start_and_end(self): self.check_path(True, True, managed=True)
    def test_managed_transparent_png(self): self.check_path(False, False, managed=True)
    def test_managed_wrong_shape(self): self.check_path(False, False, True, True)


class VaceShapeTest(unittest.TestCase):
    """VACE は 16 の倍数の寸法で作る。頼まれた寸法に合わせるときに、絵の縦横の比を変えない。"""

    def frames(self, size, picture, **options):
        """picture(幅, 高さ, 生成に渡った引数) を生成の結果にして、ワーカーが書いた 1 枚目を返す。"""
        class Vae:
            config = SimpleNamespace(patch_size=None)
            @classmethod
            def from_pretrained(cls,*args,**kwargs): return cls()
            def enable_tiling(self): pass
        class Pipe:
            vae = Vae()
            @classmethod
            def from_pretrained(cls,*args,**kwargs): return cls()
            def encode_prompt(self, **_): return None, None
            def enable_model_cpu_offload(self): pass
            def set_progress_bar_config(self,**_): pass
            def __call__(self,**kwargs):
                frame = picture(kwargs["width"],kwargs["height"],kwargs)
                return SimpleNamespace(frames=[[frame]*kwargs["num_frames"]])
        torch = SimpleNamespace(bfloat16=object(),float32=object(),cuda=SimpleNamespace(
            is_available=lambda: True,is_bf16_supported=lambda: True),get_num_threads=lambda: 1,
            set_num_threads=lambda _: None,Generator=lambda _: SimpleNamespace(manual_seed=lambda _: object()))
        modules = {"idle_review":SimpleNamespace(sample_check=lambda _: None,warning=lambda *_: ""),"torch":torch,
                   "diffusers":SimpleNamespace(WanPipeline=Pipe,WanVACEPipeline=Pipe,AutoencoderKLWan=Vae)}
        with TemporaryDirectory() as d:
            if "reference" in options:
                options["reference"].save(Path(d)/"reference.png")
                options["reference"] = str(Path(d)/"reference.png")
            with temporary_modules(modules), patch.object(sys,"path",[str(Path(__file__).parent/"moviemaker"),*sys.path]):
                worker = importlib.import_module("moviemaker.generate_ai")
                with patch.object(worker,"stage"), patch.object(worker,"translate",lambda text: text):
                    worker.main(dict(dict(engine="vace",size=size,count=5,seed=3,prompt="walk",folder=d),**options))
            with Image.open(Path(d)/"0000.png") as first:
                return first.convert("RGB")

    @staticmethod
    def circle(width, height, _=None):
        frame = Image.new("RGB",(width,height),"black")
        x,y = width//2,height//2
        ImageDraw.Draw(frame).ellipse((x-100,y-100,x+99,y+99),fill="white")
        return frame

    @staticmethod
    def extent(frame):
        left,top,right,bottom = frame.convert("L").point(lambda v: 255*(v>127)).getbbox()
        return right-left,bottom-top

    def test_circle_stays_round_in_every_canvas(self):
        reference = Image.new("RGB",(320,480),"gray")
        for size in ((640,360),(360,640),(640,640),(768,432),(512,768)):
            with self.subTest(size=size):
                frame = self.frames(size,self.circle,reference=reference)
                self.assertEqual(frame.size,size)
                self.assertEqual(self.extent(frame),(200,200))

    def test_idle_keeps_the_whole_reference(self):
        # 始めと終わりの姿勢に使う資料絵は、切り落とす端に掛からないように置く。
        for size in ((640,360),(360,640)):
            with self.subTest(size=size):
                art = self.circle(*size)
                ImageDraw.Draw(art).rectangle((0,0,size[0]-1,size[1]-1),outline="red")
                frame = self.frames(size,lambda w,h,sent: sent["video"][0],reference=art,anchor=True)
                self.assertEqual(frame.tobytes(),art.tobytes())

    def test_joined_clip_drops_the_padding_of_the_edges(self):
        # 動画編集の「つなぎ」は、832x468 の映像に帯を足した 832x480 のコマを手掛かりに渡す。
        with TemporaryDirectory() as d:
            edge = Path(d)/"edge.png"
            clip = Image.new("RGB",(832,480),"black")
            clip.paste(ImageOps.expand(self.circle(830,466),1,"white"),(0,6))
            clip.save(edge)
            frame = self.frames((832,468),lambda w,h,sent: sent["video"][0],count=4,
                                context=dict(left=[str(edge)]*5,right=[]))
        self.assertEqual(frame.tobytes(),clip.crop((0,6,832,474)).tobytes())


class InterpolatedShapeTest(unittest.TestCase):
    """AI 作画の補間は、作画の寸法のまま行い、そのあと頼まれた寸法へ拡大する。拡大で縦横の比を変えない。"""

    def frames(self, drawn, output, move):
        import numpy as np
        from moviemaker import key_motion
        from moviemaker.camera import boxes
        class Session:
            def __init__(self,*args,**kwargs): pass
            def run(self,names,sent): return [np.maximum(sent["img0"],sent["img1"])]
        runtime = SimpleNamespace(SessionOptions=SimpleNamespace,InferenceSession=Session)
        with TemporaryDirectory() as d:
            art = Path(d)/"art.png"
            picture = Image.new("RGB",drawn,"black")
            x,y = drawn[0]//2,drawn[1]//2
            ImageDraw.Draw(picture).ellipse((x-60,y-60,x+59,y+59),fill="white")
            picture.save(art)
            with temporary_modules({"onnxruntime":runtime}), patch.object(key_motion,"model_path",return_value="m"):
                key_motion.draw(dict(drawings=[str(art)]*2,count=4,size=drawn,output=output,video=True,folder=d,
                                     boxes=list(boxes(move,drawn,4)) if move else None),lambda *_: None)
            for index in range(4):
                with Image.open(Path(d)/f"{index:04d}.png") as frame:
                    yield frame.convert("RGB")

    def test_circle_stays_round(self):
        # 下書き（320x176）と標準（512x288、1024x576）を、横、縦、正方形に拡大する。
        for drawn,output in (((320,176),(640,360)),((320,176),(1280,720)),((176,320),(360,640)),
                             ((320,320),(640,640)),((512,288),(640,360)),((1024,576),(1280,720))):
            for move in (None,"still","right","up","in","out"):
                with self.subTest(drawn=drawn,output=output,move=move):
                    for frame in self.frames(drawn,output,move):
                        self.assertEqual(frame.size,output)
                        across,down = VaceShapeTest.extent(frame)
                        # 円の端の測り方で、元の 1 画素（1% 未満）までは違って出る。
                        self.assertAlmostEqual(across/down,1,delta=.01)

    def test_only_the_side_that_does_not_fit_is_cut(self):
        from moviemaker.key_motion import same_shape
        left,top,right,bottom = same_shape((0,0,320,176),(640,360))
        self.assertEqual((top,bottom),(0,176))
        self.assertAlmostEqual(left,320-right)
        self.assertLess(left,3.6)  # 片側 1.1%
        for box,output in (((0,0,512,288),(640,360)),((10.5,7.25,330.5,187.25),(1280,720))):
            self.assertEqual(same_shape(box,output),box)  # 比が合う枠は、少しも動かさない


class CpuVaceShapeTest(unittest.TestCase):
    """VACE CPU は 320x192 などで作る。資料絵や前後の映像と重ねる所は、頼まれた寸法の比のまま置いて、余白だけを切る。"""

    def frames(self, size, picture, folder, **options):
        from moviemaker import reference_video
        class Part:
            @classmethod
            def from_pretrained(cls,*args,**kwargs): return cls()
            def enable_tiling(self): pass
        class Pipe:
            def __init__(self,**parts): self.vae = parts["vae"]
            def __call__(self,**sent):
                self.sizes.append((sent["width"],sent["height"]))
                made = [picture(sent).copy() for _ in range(sent["num_frames"])]
                for index,frame in enumerate(made):
                    frame.putpixel((0,0),(index,9,9))  # 同じ絵が続くと、失敗と見なされる
                return SimpleNamespace(frames=[made])
        Pipe.sizes = self.sizes = []
        torch = SimpleNamespace(float32=object(),Generator=lambda _: SimpleNamespace(manual_seed=lambda _: object()))
        modules = {"torch":torch,"safetensors":SimpleNamespace(),
                   "safetensors.torch":SimpleNamespace(load_file=lambda _: {"states":[0,0]}),
                   "diffusers":SimpleNamespace(WanVACEPipeline=Pipe,AutoencoderKLWan=Part,
                                               WanVACETransformer3DModel=Part,UniPCMultistepScheduler=Part)}
        args = SimpleNamespace(**dict(dict(image=None,context=None,anchor=False,prompt="walk",frames=5,seed=3,steps=2),**options))
        with temporary_modules(modules):
            reference_video.render(args,Path(folder),desktop_size=size,progress=lambda _: None)
        with Image.open(Path(folder)/"0002.png") as frame:
            return frame.convert("RGB")

    def test_joined_clip_has_no_bands_and_keeps_its_shape(self):
        # 前後の映像に帯を足した 832x480 などのコマを手掛かりに渡す。帯は、上下か左右の 6 画素。
        for size,framed,made in (((832,468),(832,480),(320,192)),((468,832),(480,832),(192,320)),
                                 ((624,624),(624,624),(320,320))):
            for right in (0,4):
                with self.subTest(size=size,right=right), TemporaryDirectory() as d:
                    edge = Path(d)/"edge.png"
                    clip = Image.new("RGB",size,(200,30,30))
                    x,y = size[0]//2,size[1]//2
                    ImageDraw.Draw(clip).ellipse((x-150,y-150,x+149,y+149),fill="white")
                    canvas = Image.new("RGB",framed,"black")
                    canvas.paste(clip,((framed[0]-size[0])//2,(framed[1]-size[1])//2))
                    canvas.save(edge)
                    frame = self.frames(size,lambda sent: sent["video"][0],d,frames=4,
                                        context=dict(left=[str(edge)]*5,right=[str(edge)]*right))
                    self.assertEqual((frame.size,self.sizes),(size,[made]))
                    reds = frame.getchannel("R")
                    self.assertGreaterEqual(reds.crop((8,0,*size)).getextrema()[0],190,"端に黒い帯が残っています。")
                    across,down = VaceShapeTest.extent(frame.getchannel("G"))
                    self.assertAlmostEqual(across,down,delta=3)
                    self.assertAlmostEqual(across,300,delta=4)

    def test_idle_keeps_the_shape_and_the_whole_reference(self):
        for size,made in (((640,360),(320,192)),((360,640),(192,320)),((640,640),(320,320))):
            with self.subTest(size=size), TemporaryDirectory() as d:
                art = VaceShapeTest.circle(*size)
                ImageDraw.Draw(art).rectangle((0,0,size[0]-1,size[1]-1),outline="red",width=8)
                art.save(Path(d)/"art.png")
                frame = self.frames(size,lambda sent: sent["video"][0],d,image=str(Path(d)/"art.png"),anchor=True)
                self.assertEqual((frame.size,self.sizes),(size,[made]))
                across,down = VaceShapeTest.extent(frame.getchannel("G"))
                self.assertAlmostEqual(across,down,delta=2)
                for x,y in ((size[0]//2,2),(size[0]//2,size[1]-3),(2,size[1]//2),(size[0]-3,size[1]//2)):
                    self.assertGreater(frame.getpixel((x,y))[0],200,"資料絵の端が切れています。")
