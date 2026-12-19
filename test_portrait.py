import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from moviemaker.portrait import pose, model_path


class PortraitTests(unittest.TestCase):
    def test_loop(self):
        for d in (-1, 0, 1):
            for smile in (True, False):
                self.assertEqual(pose(0,d,smile),pose(1,d,smile))
                for i in range(96):
                    p = pose(i/96,d,smile)
                    self.assertEqual(len(p),45)
                    self.assertTrue(all(-1 <= x <= 1 for x in p))
                self.assertEqual(pose(.43,d,False)[14],0)
                self.assertEqual(pose(.5,d,True)[14:16],[1,1])
                self.assertAlmostEqual(pose(.2,d,smile)[38],-pose(.2,-d,smile)[38])

    def test_bad_weights(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.onnx'
            path.write_bytes(b'bad')
            with patch.dict('os.environ', MOVIEMAKER_THA3=str(path)):
                with self.assertRaises(ValueError):
                    model_path()

    def test_motion_suggestions(self):
        from moviemaker.portrait import suggested_motion
        self.assertEqual(suggested_motion("右に視線を移し、瞬きする"),(-1,False))
        self.assertEqual(suggested_motion("左を向いて微笑む"),(1,True))
        self.assertEqual(suggested_motion("正面でまばたき"),(0,False))

    def test_render_settings(self):
        try:
            from moviemaker.story import portrait_take
        except ModuleNotFoundError as exc:
            if exc.name.startswith("PySide6"):
                self.skipTest("Requires Qt")
            raise
        eyes = [230,134,263,132]
        with TemporaryDirectory() as tmp, patch("moviemaker.story.generate") as generate, \
                patch("moviemaker.story.require_decodable_video"):
            generate.side_effect = lambda req, dest, *args, **kwargs: Path(dest).write_bytes(b"sample")
            for hd, width in [(True,1024),(False,512)]:
                dest = Path(tmp)/f"{width}.mp4"
                portrait_take("fox.png",eyes,-1,False,4,dest,lambda:None,print,hd=hd)
                req = generate.call_args.args[0]
                self.assertEqual(req.size,(width,width))
                self.assertEqual(req.reference,"fox.png")
                self.assertEqual(req.engine,"portrait")
                self.assertEqual(generate.call_args.kwargs["portrait"],(eyes,-1,False))
                self.assertEqual(dest.read_bytes(),b"sample")
