from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
from moviemaker.chat_video import request
from moviemaker.ltx_input import reference_size, pad_reference
from moviemaker.desktop import create_application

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

    def test_chat_uses_original_and_rejects_oversize_only_for_ltx(self):
        app=create_application()
        with TemporaryDirectory() as d:
            p=Path(d)/"reference.png"
            Image.new("RGB",(277,213)).save(p)
            self.assertEqual(request(p,"1秒","out.mp4",engine="ltx").size,(288,224))
            self.assertEqual(request(p,"1秒","out.mp4",engine="wan22").size,(768,512))
            Image.new("RGB",(900,1100)).save(p)
            with self.assertRaisesRegex(ValueError,"縮小せず停止"):
                request(p,"1秒","out.mp4",engine="ltx")
            self.assertEqual(request(p,"1秒","out.mp4",engine="wan22").size,(512,768))
