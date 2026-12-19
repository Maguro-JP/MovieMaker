"""The same conditioning layout must be used for extension and for two-sided fills."""
import tempfile
import unittest
from pathlib import Path
from moviemaker.reference_video import video_conditions


class VideoConditionsTest(unittest.TestCase):
    def test_locked_frames_are_outside_the_hole(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is installed with the AI worker")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"test.png"
            Image.new("RGB", (64,64), "red").save(path)
            for trailing in (0,4):
                for seconds in (1,2,3,4):
                    ctx = {"left":[path]*5, "right":[path]*trailing}
                    result = video_conditions(ctx, 16*seconds, (32,32))
                    self.assertEqual(len(result["video"]) % 4, 1)
                    self.assertEqual([m.getpixel((0,0))[0] for m in result["mask"]],
                                     [0]*5+[255]*16*seconds+[0]*trailing)
                    self.assertEqual(result["video"][4].getpixel((0,0)), (255,0,0))
                    if trailing:
                        self.assertEqual(result["video"][-1].getpixel((0,0)), (255,0,0))
            with self.assertRaises(ValueError):
                video_conditions({"left":[path]*4, "right":[]}, 16, (32,32))

    def test_anchored_idle(self):
        from moviemaker.reference_video import reference_conditions
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow required")
        pic = Image.new("RGB",(32,48),"blue")
        self.assertEqual(set(reference_conditions(pic,17,(64,64),False)),{"reference_images"})
        result = reference_conditions(pic,17,(64,64),True)
        self.assertEqual(len(result["video"]),17)
        self.assertEqual([m.getpixel((0,0))[0] for m in result['mask']],[0]+[255]*15+[0])
        self.assertEqual(result["video"][0].size,(64,64))

    def test_loop_timing(self):
        from moviemaker.key_motion import timing
        ticks = [i+t for i,t in timing(72,4,True)]
        self.assertEqual(len(ticks),72)
        self.assertEqual(ticks[0],0)
        self.assertGreater(max(ticks),2.99)
        self.assertLess(ticks[-1],.01)
        with self.assertRaises(ValueError):
            list(timing(10,1,True))
