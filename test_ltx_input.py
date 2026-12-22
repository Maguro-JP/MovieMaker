from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from PySide6.QtCore import QSettings
from moviemaker.chat_video import request
from moviemaker.ltx_input import reference_size, pad_reference
from moviemaker.desktop import Editor, create_application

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
                    with patch("moviemaker.desktop.InstructionJob") as job, \
                            patch("moviemaker.getting_started.needs_setup", return_value=False):
                        window.start_instruction(req)
                        window._instruction_job=None
                    posts=[e["content"] for e in window.conversation.entries[before:]]
                    notes=[t for t in posts if "縮小" in t]
                    self.assertEqual(len(notes),shown)
                    if shown:
                        self.assertIn("1920×1080",notes[0])
                        self.assertIn("768×432",notes[0])
                    job.return_value.start.assert_called_once_with()
