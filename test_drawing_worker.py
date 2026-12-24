import base64
import io
import os
import json
import tempfile
import unittest
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from unittest.mock import MagicMock, patch
from moviemaker import generate_ai
from moviemaker.drawing_worker import draw

try:
    from PIL import Image
except ImportError:
    Image = None


@unittest.skipUnless(Image,"Needs Pillow")
class DrawingTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ref = self.root / "私の資料.png"
        Image.new("RGB",(40,60),"gold").save(self.ref)
        self.cfg = dict(provider="openai",folder=str(self.root),reference=str(self.ref),
                        prompt="左を向いて微笑む",size=[64,64],seed=7)

    def run_draw(self):
        draw(self.cfg,lambda *_:None,None,None)

    def test_multipart_contains_image_and_action(self):
        def transport(req,timeout):
            self.assertEqual(req.full_url,'https://api.openai.com/v1/images/edits')
            self.assertEqual(req.get_header('Authorization'),'Bearer test-key')
            msg = BytesParser(policy=default).parsebytes(
                b"Content-Type: "+req.get_header('Content-type').encode()+b"\r\n\r\n"+req.data)
            fields = {p.get_param('name',header='content-disposition'):p.get_payload(decode=True)
                      for p in msg.iter_parts()}
            self.assertIn(self.cfg["prompt"],fields["prompt"].decode())
            self.assertEqual(Image.open(io.BytesIO(fields['image[]'])).getpixel((2,2)),(255,215,0))
            self.assertNotIn(self.ref.name.encode(),req.data)
            sheet = Image.new("RGB",(512,512))
            for i in range(4):
                x,y=i%2*256,i//2*256
                sheet.paste((i*30,10,10),(x,y,x+256,y+256))
            buf=io.BytesIO()
            sheet.save(buf,format="PNG")
            return io.BytesIO(json.dumps({"data":[{"b64_json":base64.b64encode(buf.getvalue()).decode()}]}).encode())
        with patch.dict(os.environ,OPENAI_API_KEY="test-key"),patch('urllib.request.urlopen',transport):
            self.run_draw()
        for i in range(4):
            with Image.open(self.root/f"key{i}.png") as im:
                self.assertEqual(im.getpixel((0,0)),(i*30,10,10))
        self.assertNotIn('test-key',(self.root/'request.json').read_text())

    def test_missing_key_and_no_fallback(self):
        with patch.dict(os.environ,OPENAI_API_KEY=""),patch('urllib.request.urlopen') as call:
            with self.assertRaisesRegex(ValueError,"OPENAI_API_KEY"):
                self.run_draw()
            call.assert_not_called()
        self.assertFalse((self.root/'key0.png').exists())

    def test_full_body_six(self):
        self.cfg.update(provider="openai_full",size=[64,64])
        def transport(req,timeout):
            msg = BytesParser(policy=default).parsebytes(
                b"Content-Type: "+req.get_header('Content-type').encode()+b"\r\n\r\n"+req.data)
            fields = {p.get_param('name',header='content-disposition'):p.get_payload(decode=True)
                      for p in msg.iter_parts()}
            self.assertEqual(fields["size"],b"1536x1024")
            self.assertIn(b"THREE columns",fields["prompt"])
            self.assertIn(self.cfg["prompt"].encode(),fields["prompt"])
            self.assertEqual(Image.open(io.BytesIO(fields["image[]"])).size,(40,60))
            sheet = Image.new("RGB",(768,512))
            for i in range(6):
                x,y=i%3*256,i//3*256
                sheet.paste((i*30,10,10),(x,y,x+256,y+256))
            buf=io.BytesIO()
            sheet.save(buf,format="PNG")
            return io.BytesIO(json.dumps({"data":[{"b64_json":base64.b64encode(buf.getvalue()).decode()}]}).encode())
        with patch.dict(os.environ,OPENAI_API_KEY="test-key"),patch('urllib.request.urlopen',transport):
            self.run_draw()
        for i in range(6):
            with Image.open(self.root/f"key{i}.png") as im:
                self.assertEqual(im.getpixel((0,0)),(i*30,10,10))
        meta=json.loads((self.root/"request.json").read_text(encoding="utf8"))
        self.assertEqual((meta["columns"],meta["rows"]),(3,2))

    def test_black_picture_blames_the_model_only_when_drawn_here(self):
        """重みが空になった手元のモデルは、黒い絵を描く。アプリがモデルを照合できるように知らせる。"""
        black = [Image.new("RGB",(64,64))]
        for provider, way, told in (("local","local_frames",True),("openai","cloud_frames",False)):
            self.cfg.update(provider=provider)
            with self.subTest(provider), patch(f"moviemaker.drawing_worker.{way}",return_value=black):
                with self.assertRaisesRegex(ValueError,"黒い画像") as caught:
                    draw(self.cfg,lambda *_:None,None,None)
                with patch.object(generate_ai,"stage") as stage:
                    generate_ai.tell_broken(caught.exception)
                self.assertEqual(stage.called,told)

    def test_local_translates_whole_prompt_once(self):
        """設定の語だけの文（4秒）があっても失敗せず、翻訳モデルの読み込みは 1 回で済む。"""
        self.cfg.update(provider="local",prompt="手を振る。4秒\nうなずく 4秒")
        english = {"手を振る":"Wave a hand","うなずく":"Nod"}
        received, prompts = [], []
        def translate(text):
            # 句の切り方と設定の語の除き方は本物を使い、モデルの推論だけを差し替える。
            received.append(text)
            clauses = generate_ai.content_clauses(text)
            result = generate_ai.join_clauses([english[c] for c in clauses])
            if not result:
                raise ValueError("翻訳できませんでした。英語の指示を試してください。")
            return result
        class Pipe:
            text_encoder = "文を読む部品"
            def encode_prompt(self,text,*_):
                prompts.append(text)
                return (text,)
            def __call__(self,prompt_embeds,image,**_):
                drawn.append((prompt_embeds,self.text_encoder))
                return MagicMock(images=[Image.new("RGB",image.size,(len(drawn)*30,10,10))])
        drawn, pipe = [], Pipe()
        with patch.dict("sys.modules",torch=MagicMock()):
            draw(self.cfg,lambda *_:None,translate,lambda image_input:(pipe,"cpu",None))
        self.assertEqual(received,[self.cfg["prompt"]])
        self.assertEqual(len(prompts),4)
        self.assertEqual(drawn,[(text,None) for text in prompts])  # 文を読む部品は、絵を描き始める前に捨てる
        for text in prompts:
            self.assertTrue(text.endswith("same character and clothing, Wave a hand, Nod"),text)
