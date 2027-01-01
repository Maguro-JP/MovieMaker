import json
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from moviemaker.motion_plan import MotionPlan
from moviemaker.portrait import acting_pose


class MotionPlanTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.src = self.root/"image.png"
        self.src.write_bytes(b"reference")
        self.digest = sha256(self.src.read_bytes()).hexdigest()
        self.plan = MotionPlan(self.digest,(230,134,263,132),1,True,4,True,True,115)
        self.path = self.root/"local.motion.json"

    def test_round_trip(self):
        self.plan.save(self.path)
        self.assertEqual(self.plan,MotionPlan.load(self.path,self.digest))
        with self.assertRaises(FileExistsError):
            self.plan.save(self.path)
        with self.assertRaises(ValueError):
            MotionPlan.load(self.path,"wrong")
        data = json.loads(self.path.read_text())
        data["settings"]["strength"]=200
        self.path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            MotionPlan.load(self.path,self.digest)

    def test_snapshot_and_retry(self):
        def verify(source,*args,**options):
            self.assertEqual(source.read_bytes(),b"reference")
            self.assertEqual(options["acting"],dict(full=True,nod=True,strength=115))
        with patch("moviemaker.story.portrait_take",side_effect=verify) as render:
            for _ in range(2):
                self.plan.render(self.src,self.root/"local.mp4",lambda:None,lambda msg:None)
            self.assertEqual(render.call_count,2)
            self.src.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                self.plan.render(self.src,self.root/"local.mp4",lambda:None,print)
            self.assertEqual(render.call_count,2)

    def test_failed_or_stopped_render_removes_only_its_own_settings(self):
        class Stopped(Exception):
            pass
        output = self.root/"local.mp4"
        before = sorted(p.name for p in self.root.iterdir())
        for error in (RuntimeError("failed"),Stopped()):
            with self.subTest(type(error).__name__):
                def interrupted(*args,**options):
                    self.assertTrue(self.path.exists())
                    raise error
                with patch("moviemaker.story.portrait_take",side_effect=interrupted):
                    with self.assertRaises(type(error)):
                        self.plan.render(self.src,output,lambda:None,lambda msg:None)
                self.assertEqual(sorted(p.name for p in self.root.iterdir()),before)
        with self.subTest("progress"):
            def progress(msg):
                raise Stopped
            with self.assertRaises(Stopped):
                self.plan.render(self.src,output,lambda:None,progress)
            self.assertEqual(sorted(p.name for p in self.root.iterdir()),before)

    def test_failed_render_keeps_existing_settings(self):
        self.plan.save(self.path)
        saved = self.path.read_bytes()
        with patch("moviemaker.story.portrait_take",side_effect=RuntimeError("failed")):
            with self.assertRaises(RuntimeError):
                self.plan.render(self.src,self.root/"local.mp4",lambda:None,lambda msg:None)
        self.assertEqual(self.path.read_bytes(),saved)

    def test_successful_render_keeps_new_settings(self):
        with patch("moviemaker.story.portrait_take"):
            self.plan.render(self.src,self.root/"local.mp4",lambda:None,lambda msg:None)
        self.assertEqual(MotionPlan.load(self.path,self.digest),self.plan)

    def test_strength_and_timing(self):
        settings = dict(nod=True,strength=140)
        def at(t):
            return acting_pose(t,1,True,settings)
        self.assertEqual(at(0),at(1))
        self.assertGreater(at(.52)[39],.7)
        self.assertEqual(at(.52)[14:16],[1,1])
        self.assertTrue(all(abs(v)<=1 for i in range(96) for v in at(i/96)))

    def test_breeze_saved_and_reloaded(self):
        from dataclasses import replace
        from moviemaker.portrait import secondary_pose
        enabled = replace(self.plan,breeze=75)
        enabled.save(self.path)
        self.assertEqual(MotionPlan.load(self.path,self.digest),enabled)
        for options in (dict(full=False),dict(breeze=101),dict(breeze=-1)):
            with self.assertRaises(ValueError):
                replace(enabled,**options)
        for a,b in zip(secondary_pose(0,75),secondary_pose(1,75)):
            self.assertAlmostEqual(a,b)
        self.assertNotEqual(secondary_pose(.25,75),secondary_pose(.75,75))

    def test_seed_changes_the_motion_and_repeats(self):
        """B-229: 同じシードなら同じ動き、違うシードなら、待機の間合いが目に見えて違う。"""
        from itertools import combinations
        from moviemaker.portrait import secondary_pose
        def motion(seed,smile):
            settings = dict(strength=100,seed=seed)
            return [acting_pose(i/96,1,smile,settings) for i in range(96)]
        for smile in (True,False):
            takes = {seed:motion(seed,smile) for seed in (1,2,3,41,42,43,2147483647)}
            self.assertEqual(takes[41],motion(41,smile))
            for a,b in combinations(takes,2):
                apart = max(abs(x-y) for p,q in zip(takes[a],takes[b]) for x,y in zip(p[37:],q[37:]))
                self.assertGreater(apart,.1,(smile,a,b))
        self.assertEqual(secondary_pose(.3,75,41),secondary_pose(.3,75,41))
        self.assertNotEqual(secondary_pose(.3,75,41),secondary_pose(.3,75,42))

    def test_every_seed_loops_smoothly_within_the_model_range(self):
        from moviemaker.portrait import secondary_pose
        for seed in range(200):
            for smile in (True,False):
                settings = dict(strength=140,nod=seed%2==0,seed=seed)
                takes = [acting_pose(i/96,1,smile,settings) for i in range(97)]
                self.assertTrue(all(abs(a-b)<1e-9 for a,b in zip(takes[0],takes[96])),seed)
                self.assertTrue(all(abs(v)<1e-9 for v in takes[0]),seed)  # 最初のコマは、資料絵の姿勢のまま
                self.assertTrue(all(-1<=v<=1 for p in takes for v in p),seed)
                self.assertGreater(max(max(p[12:16]) for p in takes),.95,seed)  # 目を閉じきるコマが必ずある
                # 頭と体が、1 コマで飛ばない。視線（38）は、まぶたが閉じる間に戻すので、ここでは見ない
                self.assertLess(max(abs(x-y) for p,q in zip(takes,takes[1:]) for x,y in zip(p[39:],q[39:])),.2,seed)
            for a,b in zip(secondary_pose(0,100,seed),secondary_pose(1,100,seed)):
                self.assertAlmostEqual(a,b)

    def test_seed_reaches_the_drawing_and_is_saved(self):
        from dataclasses import replace
        seeded = replace(self.plan,seed=7)
        output = self.root/"local.mp4"
        with patch("moviemaker.story.portrait_take",return_value=output) as render:
            seeded.render(self.src,output,lambda:None,lambda msg:None)
        self.assertEqual(render.call_args.kwargs["acting"]["seed"],7)
        self.assertEqual(MotionPlan.load(self.path,self.digest),seeded)
        for bad in (-1,2147483648,True,"7",1.5):
            with self.assertRaises(ValueError):
                replace(seeded,seed=bad)

    def test_old_settings_keep_their_motion_without_a_seed(self):
        self.plan.save(self.path)
        doc=json.loads(self.path.read_text())
        doc["settings"].pop("seed",None)
        self.path.write_text(json.dumps(doc))
        self.assertIsNone(MotionPlan.load(self.path,self.digest).seed)

    def test_old_settings_load_without_breeze(self):
        self.plan.save(self.path)
        doc=json.loads(self.path.read_text())
        del doc["settings"]["breeze"]
        self.path.write_text(json.dumps(doc))
        self.assertEqual(MotionPlan.load(self.path,self.digest).breeze,0)
