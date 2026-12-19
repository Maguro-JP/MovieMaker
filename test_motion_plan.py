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

    def test_old_settings_load_without_breeze(self):
        self.plan.save(self.path)
        doc=json.loads(self.path.read_text())
        del doc["settings"]["breeze"]
        self.path.write_text(json.dumps(doc))
        self.assertEqual(MotionPlan.load(self.path,self.digest).breeze,0)
