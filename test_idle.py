from pathlib import Path
from hashlib import sha256
import unittest

from moviemaker.motion_plan import MotionPlan
from tools.idle_metrics import flags


class IdleRegression(unittest.TestCase):
    def test_fixture(self):
        folder = Path(__file__).parent/"examples"/"idle"
        plan = MotionPlan.load(folder/"idle.motion.json",
                               sha256((folder/"03-fox.png").read_bytes()).hexdigest())
        self.assertEqual((plan.seconds,plan.full,plan.smile,plan.nod),(4,True,False,False))

    def test_reject_bad_motion(self):
        normal = dict(foot_max_mae=0,eye_motion=10,blink_red_ratio=.1,reopen_red_ratio=1,
                      chest_motion=2,seam_mae=.05,step_max_mae=.8,step_median_mae=.2)
        self.assertFalse(flags(normal))
        for key,bad in dict(foot_max_mae=8,eye_motion=0,blink_red_ratio=1,reopen_red_ratio=.1,
                            chest_motion=0,seam_mae=10,step_max_mae=12).items():
            with self.subTest(key=key):
                self.assertTrue(flags({**normal,key:bad}))

    def test_tail_is_required_for_full_body(self):
        report = dict(foot_max_mae=0,eye_motion=10,blink_red_ratio=.1,reopen_red_ratio=1,
                      chest_motion=2,seam_mae=.05,step_max_mae=.8,step_median_mae=.2,
                      hair_motion=3,tail_motion=.002)
        self.assertFalse(flags(dict(report,engine="tha3")))
        self.assertTrue(flags(dict(report,engine="wan22")))

    def test_wan_reference(self):
        from moviemaker.ai_movie import frame_count
        from moviemaker.wan_idle import condition
        from PIL import Image
        with Image.open("examples/idle/03-fox.png") as pic:
            source=pic.convert("RGB")
            self.assertEqual(condition(source,(512,768)).tobytes(),source.tobytes())
        self.assertEqual(frame_count("wan22",4),97)
        with self.assertRaises(ValueError):
            frame_count("wan22",6)

    def test_wan_error_keeps_edit_intact(self):
        from moviemaker.story import wan_idle_take
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as td,patch("moviemaker.story.generate",side_effect=RuntimeError("GPU")) as gen:
            dest=Path(td)/"test.mp4"
            with self.assertRaisesRegex(RuntimeError,"GPU"):
                wan_idle_take("ref.png","blink",4,41,(512,768),dest,lambda:None,print)
            self.assertFalse(dest.exists())
            req = gen.call_args.args[0]
            self.assertEqual((req.engine,req.reference,req.prompt),("wan14i","ref.png","blink"))

    def test_reference_damage_on_first_or_single_frame(self):
        from tools.idle_metrics import ReferenceCheck, REGIONS
        from PIL import Image
        with Image.open("examples/idle/03-fox.png") as src:
            original = src.convert("RGB")
        tracker = ReferenceCheck(original)
        for i in range(5):
            pic = original.copy()
            pic.paste("black",REGIONS["hand"][0])
            if i == 3:
                pic.paste("black",REGIONS["face"][0])
            tracker.add(pic,i)
        self.assertEqual(tracker.failures,{"hand":[0,1,2,3,4],"face":[3]})

    def test_delayed_side_and_locked_feet(self):
        import numpy as np
        from moviemaker.key_motion import idle_sequence
        def render(j,t):
            return np.full((32,32,3),round(100*(j+t)),dtype=np.uint8)
        for side in ("left","right"):
            frames = np.stack(list(idle_sequence(render,48,32,32,
                              dict(side=side,lag=5,lock=True),lambda *_:None)))
            delay_col = 30 if side=="right" else 1
            self.assertTrue((frames[:,30]==0).all())
            self.assertEqual(frames[:,3,16,0].argmax(),24)
            self.assertEqual(frames[:,21,delay_col,0].argmax(),29)

    def test_sample_review_finds_mid_shot_drift(self):
        from moviemaker.idle_review import sample_check, warning, REGIONS
        config = dict(reference="examples/idle/03-fox.png", anchor=True)
        review = sample_check(config)
        review.add(review.original, 0)
        self.assertEqual(warning(review,24), "")
        changed = review.original.copy()
        changed.paste("black", REGIONS["face"][0])
        review.add(changed, 120)
        review.add(review.original, 239)
        self.assertIn("顔 5.00秒", warning(review,24))
        self.assertIsNone(sample_check(dict(config,anchor=False)))


class NegativePromptTest(unittest.TestCase):
    """頼まれたカメラの動きを、避ける物の語で打ち消さない。"""

    def test_asked_zoom_is_not_refused(self):
        from moviemaker.wan_idle import negative_for
        for prompt in ("a fox, the camera slowly zooms in", "The camera moves closer to the girl", "dolly in on a car", "the camera pulls back", "the camera backs away slowly"):
            self.assertNotIn("zoom", negative_for(prompt).split(", "), prompt)
            self.assertIn("camera shake", negative_for(prompt), prompt)

    def test_asked_shake_is_not_refused(self):
        from moviemaker.wan_idle import negative_for
        self.assertNotIn("camera shake", negative_for("handheld camera, a man runs"))
        self.assertIn("zoom", negative_for("handheld camera, a man runs"))

    def test_nothing_changes_when_not_asked(self):
        from moviemaker.wan_idle import NEGATIVE, negative_for
        for prompt in ("a fox blinks", "a girl looks at the camera", "a boy holds a camera in a park", "no zoom, a fox runs", "the camera does not move in, a fox runs"):
            self.assertEqual(negative_for(prompt), NEGATIVE, prompt)
