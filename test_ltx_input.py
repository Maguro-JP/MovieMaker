from pathlib import Path
from tempfile import TemporaryDirectory
import os
import unittest
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QSettings
from moviemaker.chat_video import request
from moviemaker.ltx_input import reference_size, pad_reference
from moviemaker.desktop import Editor, create_application

def setUpModule():
    """取得済みのモデルの有無を、動かす PC に任せない（無い PC では、作成の代わりに取得の窓が出る）。"""
    for name in ("model_ready", "translator_ready", "writer_ready"):
        ready = patch(f"moviemaker.first_setup.{name}", return_value=True)
        ready.start()
        unittest.addModuleCleanup(ready.stop)


class LtxInputTest(unittest.TestCase):
    def test_worker_padding_keeps_all_pixels(self):
        for w,h,expected in ((277,213,(288,224)),(257,501,(288,512)),(512,768,(512,768))):
            with self.subTest(w=w,h=h):
                source=Image.frombytes("RGB",(w,h),bytes((i*83)%256 for i in range(w*h*3)))
                size=reference_size(w,h)
                self.assertEqual(size,expected)
                actual=pad_reference(source,size)
                x,y=(size[0]-w)//2,(size[1]-h)//2
                self.assertEqual(actual.crop((x,y,x+w,y+h)).tobytes(),source.tobytes())

    def test_chat_keeps_original_and_fits_oversize_only_for_ltx(self):
        app=create_application()
        with TemporaryDirectory() as d:
            p=Path(d)/"reference.png"
            Image.new("RGB",(277,213)).save(p)
            self.assertEqual(request(p,"1秒","out.mp4",engine="ltx").size,(288,224))
            self.assertEqual(request(p,"1秒","out.mp4",engine="wan22").size,(768,512))
            for source,expected in (((1024,1024),(640,640)),((832,1216),(512,768)),
                                    ((1920,1080),(768,448)),((769,512),(768,512))):
                with self.subTest(source=source):
                    Image.new("RGB",source).save(p)
                    self.assertEqual(request(p,"1秒","out.mp4",engine="ltx").size,expected)
            # 上限を超える絵でも、ほかのモデルの寸法の決め方は変わらない。
            Image.new("RGB",(900,1100)).save(p)
            self.assertEqual(request(p,"1秒","out.mp4",engine="ltx").size,(544,640))
            self.assertEqual(request(p,"1秒","out.mp4",engine="wan22").size,(640,640))
            Image.new("RGB",(900,1200)).save(p)
            self.assertEqual(request(p,"1秒","out.mp4",engine="wan22").size,(512,768))

    def test_worker_shrinks_oversize_without_distortion_or_crop(self):
        # 四隅まで赤い絵の中央に青い正方形を置き、切り取りと縦横比の崩れを見分ける。
        for (w,h),(cw,ch) in (((1024,1024),(640,640)),((832,1216),(512,748)),((1920,1080),(768,432))):
            with self.subTest(w=w,h=h):
                source=Image.new("RGB",(w,h),"red")
                source.paste("blue",(w//2-200,h//2-200,w//2+200,h//2+200))
                size=reference_size(w,h)
                actual=pad_reference(source,size)
                self.assertEqual(actual.size,size)
                self.assertTrue(cw<=size[0] and ch<=size[1])
                box=actual.getchannel("B").point(lambda v:255 if v>127 else 0).getbbox()
                side=400*cw/w
                self.assertAlmostEqual(box[2]-box[0],side,delta=2)
                self.assertAlmostEqual(box[3]-box[1],side,delta=2)

    def test_worker_accepts_size_kept_when_switching_models(self):
        # Wan 2.2 で 512x768 に決めた依頼を、LTX に替えて再生成する場合。
        self.assertEqual(pad_reference(Image.new("RGB",(820,1000)),(512,768)).size,(512,768))
        with self.assertRaisesRegex(ValueError,"一致しません"):
            pad_reference(Image.new("RGB",(600,500)),(512,512))

    def test_editor_tells_the_user_when_the_reference_is_shrunk(self):
        app=create_application()
        with TemporaryDirectory() as d:
            p=Path(d)/"reference.png"
            window=Editor(QSettings(str(Path(d)/"settings.ini"),QSettings.IniFormat))
            self.addCleanup(window.deleteLater)
            for size,engine,shown in (((1920,1080),"ltx",1),((768,512),"ltx",0),((1920,1080),"wan22",0)):
                with self.subTest(size=size,engine=engine):
                    Image.new("RGB",size).save(p)
                    req=request(p,"1秒",Path(d)/"out.mp4",engine=engine)
                    before=len(window.conversation.entries)
                    # AI の準備がまだの Windows では、作成の代わりに準備を勧める窓が出る。ここで確かめるのは
                    # 作成を始めたあとの文なので、準備の状態は、この PC に任せずに「済み」に決める
                    # 前の版のモデルは、場所を環境変数で示した人だけが使う
                    with patch("moviemaker.desktop.InstructionJob") as job, \
                            patch.dict(os.environ, MOVIEMAKER_LTX=d, MOVIEMAKER_WAN22=d), \
                            patch("moviemaker.getting_started.needs_setup", return_value=False), \
                            patch("moviemaker.first_setup.model_ready", return_value=True), \
                            patch("moviemaker.getting_started.video_model_blocked", return_value=""):
                        window.start_instruction(req)
                        window._instruction_job=None
                    posts=[e["content"] for e in window.conversation.entries[before:]]
                    notes=[t for t in posts if "縮小" in t]
                    self.assertEqual(len(notes),shown)
                    if shown:
                        self.assertIn("1920×1080",notes[0])
                        self.assertIn("768×432",notes[0])
                    job.return_value.start.assert_called_once_with()

    def test_wide_and_tall_references_are_not_letterboxed(self):
        # 1 コマ目に渡る絵に、余白の帯（左上の画素の色の行・列）が入らないこと。
        from moviemaker.reference_video import reference_conditions
        from moviemaker.wan_idle import condition
        create_application()
        with TemporaryDirectory() as d:
            p=Path(d)/"reference.png"
            for w,h in ((1920,1080),(1080,1920),(1280,720),(720,1280)):
                source=Image.new("RGB",(w,h),(200,200,200))
                source.putpixel((0,0),(0,0,0))
                source.save(p)
                for engine,step in (("wan22",32),("vace",16)):
                    with self.subTest(size=(w,h),engine=engine):
                        size=request(p,"4秒。手を振る","out.mp4",engine=engine).size
                        self.assertEqual((size[0]%step,size[1]%step),(0,0))
                        frame=(condition(source,size) if engine=="wan22"
                               else reference_conditions(source,17,size,True)["video"][0])
                        self.assertEqual(frame.size,size)
                        # 各辺の中央が元の絵の色なら、その辺に帯は無い。
                        x,y=size[0]//2,size[1]//2
                        edges=[frame.getpixel(at) for at in ((x,0),(x,size[1]-1),(0,y),(size[0]-1,y))]
                        self.assertEqual(edges,[(200,200,200)]*4)

    def test_chat_wan22_sizes_are_accepted_by_the_idle_take(self):
        from unittest.mock import patch
        from moviemaker.story import wan_idle_take
        create_application()
        with TemporaryDirectory() as d:
            p=Path(d)/"reference.png"
            for wh in ((1920,1080),(1080,1920),(1024,1024),(768,512),(512,768)):
                with self.subTest(size=wh):
                    Image.new("RGB",wh).save(p)
                    size=request(p,"4秒。手を振る","out.mp4",engine="wan22").size
                    with patch("moviemaker.story.generate",side_effect=RuntimeError("reached")):
                        with self.assertRaisesRegex(RuntimeError,"reached"):
                            wan_idle_take(str(p),"blink",4,41,size,Path(d)/"a.mp4",lambda:None,print)

    def test_wan22_keeps_whole_picture_when_the_ratio_is_far(self):
        # 縦横比が大きく違う絵は、切り落とさずに余白で補う（従来の動作）。
        from moviemaker.wan_idle import condition
        source=Image.new("RGB",(1200,1600),(200,200,200))
        source.putpixel((0,0),(0,0,0))
        frame=condition(source,(512,768))
        self.assertEqual(frame.getpixel((256,0)),(0,0,0))

    def test_wan22_wide_and_tall_sizes_keep_the_pixel_count(self):
        # 横長・縦長の資料絵でも、Wan 2.2 の画素数（VRAM と時間）を 768x512 から増やさない。
        create_application()
        base=768*512
        with TemporaryDirectory() as d:
            p=Path(d)/"reference.png"
            for wh,expected in (((1920,1080),(832,480)),((1280,720),(832,480)),((1080,1920),(480,832)),
                                ((2520,1080),(832,480)),((1500,900),(832,480)),((1000,2000),(480,832)),
                                ((1920,1200),(768,512)),((1600,1200),(768,512)),((1024,1024),(640,640))):
                with self.subTest(size=wh):
                    Image.new("RGB",wh).save(p)
                    size=request(p,"4秒。手を振る","out.mp4",engine="wan22").size
                    self.assertEqual(size,expected)
                    self.assertEqual((size[0]%32,size[1]%32),(0,0))
                    self.assertLessEqual(size[0]*size[1],base*1.05)

    def test_size_is_chosen_per_model_from_the_reference(self):
        # 寸法の決まりは生成モデルごとに違う。同じ資料絵でも、モデルごとに選ぶ。
        from moviemaker.chat_video import video_size
        create_application()
        with TemporaryDirectory() as d:
            p=Path(d)/"reference.png"
            Image.new("RGB",(1920,1080)).save(p)
            self.assertEqual([video_size(p,engine) for engine in ("wan22","vace","ltx")],
                             [(832,480),(768,432),(768,448)])
            for engine in ("wan22","vace","ltx"):
                self.assertEqual(request(p,"1秒","out.mp4",engine=engine).size,video_size(p,engine))
            p.write_bytes(b"not an image")
            with self.assertRaisesRegex(ValueError,"資料絵を読めません。"):
                video_size(p,"wan22")

    @staticmethod
    def turned(path, orientation, size=(70,50)):
        """左上から順に色が変わる絵に、EXIF の向きを付けて保存する。"""
        image=Image.new("RGB",size)
        image.putdata([(x*3,y*5,(x+y)*2) for y in range(size[1]) for x in range(size[0])])
        exif=image.getexif()
        exif[274]=orientation
        image.save(path,exif=exif,**({"lossless":True} if path.suffix==".webp" else {}))

    def test_exif_orientation_is_read_like_the_worker(self):
        # 受付とワーカーが、同じ向き、同じ寸法の絵として読むこと。
        from PySide6.QtGui import QImage
        from moviemaker.generate_ai import reference_image
        from moviemaker.reference_picture import load
        create_application()
        with TemporaryDirectory() as d:
            for suffix in (".png",".webp"):
                for orientation in range(1,9):
                    with self.subTest(suffix=suffix,orientation=orientation):
                        p=Path(d)/f"turned{orientation}{suffix}"
                        self.turned(p,orientation)
                        seen=load(p).convertToFormat(QImage.Format.Format_RGB888)
                        worker=reference_image(p)
                        self.assertEqual((seen.width(),seen.height()),worker.size)
                        rows=b"".join(bytes(seen.constScanLine(y))[:seen.width()*3] for y in range(seen.height()))
                        self.assertEqual(rows,worker.tobytes())
            jpeg=Path(d)/"turned.jpg"
            self.turned(jpeg,6)
            self.assertEqual(load(jpeg).size().toTuple(),(50,70))  # Qt が回す形式を、二度回さない

    def test_turned_picture_reaches_the_worker_at_the_agreed_size(self):
        from moviemaker.chat_video import shrink_notice
        from moviemaker.generate_ai import reference_image
        create_application()
        with TemporaryDirectory() as d:
            for suffix in (".png",".webp"):
                with self.subTest(suffix=suffix):
                    small,large=Path(d)/("small"+suffix),Path(d)/("large"+suffix)
                    self.turned(small,6,(700,500))
                    size=request(small,"手を振る","out.mp4",engine="ltx").size
                    self.assertEqual(size,(512,704))
                    self.assertEqual(pad_reference(reference_image(small),size).size,size)
                    self.turned(large,6,(1920,1080))
                    req=request(large,"手を振る","out.mp4",engine="ltx")
                    self.assertEqual(req.size,(448,768))
                    self.assertIn("（1080×1920）は LTX-Video の上限を超えるため、縦横比を保って 432×768 に",shrink_notice(req))

    def test_portrait_take_keeps_the_shape_of_a_turned_picture(self):
        # 目の位置は、向きを直した絵の上で選ぶ。動画の縦横も同じ向きにする。
        from moviemaker.story import portrait_take
        create_application()
        with TemporaryDirectory() as d:
            p=Path(d)/"turned.png"
            self.turned(p,6,(700,350))
            with patch("moviemaker.story.generate",side_effect=InterruptedError) as made:
                with self.assertRaises(InterruptedError):
                    portrait_take(p,(1,1,20,1),1,0,1,Path(d)/"out.mp4",lambda: None,lambda _: None,acting=dict(full=True))
            self.assertEqual(made.call_args.args[0].size,(384,768))

    def test_broken_exif_is_ignored(self):
        from moviemaker.reference_picture import exif_orientation, load
        create_application()
        with TemporaryDirectory() as d:
            for suffix in (".png",".webp"):
                p=Path(d)/("turned"+suffix)
                self.turned(p,6)
                data=p.read_bytes()
                at=data.index(b"eXIf" if suffix==".png" else b"EXIF")
                for cut in range(at,min(len(data),at+60)):
                    p.write_bytes(data[:cut])
                    self.assertIn(exif_orientation(p),(1,6))
                p.write_bytes(data[:at+8]+b"\xff"*20+data[at+28:])
                self.assertEqual(exif_orientation(p),1)
            p=Path(d)/"plain.png"
            Image.new("RGB",(70,50)).save(p)
            self.assertEqual((exif_orientation(p),load(p).size().toTuple()),(1,(70,50)))

    def test_too_large_picture_says_so(self):
        # 読める大きさの上限を下げて、小さい絵で確かめる（大きい絵を作ると、試験の PC のメモリーに頼るため）。
        from PySide6.QtGui import QImageReader
        create_application()
        limit=QImageReader.allocationLimit()
        self.addCleanup(QImageReader.setAllocationLimit,limit)
        with TemporaryDirectory() as d:
            for suffix in (".png",".jpg",".webp"):
                with self.subTest(suffix=suffix):
                    p=Path(d)/("large"+suffix)
                    Image.new("RGB",(1000,500)).save(p)
                    QImageReader.setAllocationLimit(1)
                    with self.assertRaisesRegex(ValueError,r"資料絵（1000×500）が大きすぎて読めません。.*720×360 以下"):
                        request(p,"手を振る","out.mp4",engine="wan22")
                    Image.new("RGB",(720,360)).save(p)  # 案内した大きさなら読める
                    self.assertEqual(request(p,"手を振る","out.mp4",engine="wan22").size,(832,480))
                    p.write_bytes(b"not an image")
                    with self.assertRaisesRegex(ValueError,"^資料絵を読めません。$"):
                        request(p,"手を振る","out.mp4",engine="wan22")

    def test_choosing_a_too_large_picture_in_the_story_window_says_so(self):
        from PySide6.QtGui import QImageReader
        from PySide6.QtWidgets import QFileDialog
        from moviemaker.story_view import StoryView
        create_application()
        limit=QImageReader.allocationLimit()
        self.addCleanup(QImageReader.setAllocationLimit,limit)
        view=StoryView(None)
        self.addCleanup(view.deleteLater)
        with TemporaryDirectory() as d:
            p=Path(d)/"large.png"
            def choose():
                with patch.object(QFileDialog,"getOpenFileName",return_value=(str(p),"")):
                    view.choose_reference()
                return view.status.text()
            Image.new("RGB",(1000,500)).save(p)
            QImageReader.setAllocationLimit(1)
            self.assertRegex(choose(),r"資料絵（1000×500）が大きすぎて読めません。.*720×360 以下")
            self.assertEqual(view.reference,"")
            p.write_bytes(b"not an image")
            self.assertEqual(choose(),"資料絵を読み込めません。")
            self.assertEqual(view.reference,"")
            Image.new("RGB",(720,360)).save(p)
            choose()
            self.assertEqual(view.reference,str(p))

    def test_turned_reference_picks_the_turned_size(self):
        # 縦と横を入れ替えた絵には、縦と横を入れ替えた寸法を選び、帯と切り落としがいちばん少ない物にする。
        from moviemaker.chat_video import closest_size, _WIDE
        def lost(size,w,h):
            across,down=size[0]*h,size[1]*w
            return 1-min(across,down)/max(across,down)
        for engine in _WIDE:
            self.assertEqual((closest_size(1220,1000,engine),closest_size(1000,1220,engine)),((640,640),(640,640)))
            every=((512,768),(768,512),(640,640),*_WIDE[engine])
            for w in range(100,2100,37):
                for h in range(100,2100,41):
                    size=closest_size(w,h,engine)
                    self.assertEqual(closest_size(h,w,engine),size[::-1],(engine,w,h))
                    self.assertEqual(lost(size,w,h),min(lost(s,w,h) for s in every),(engine,w,h))
