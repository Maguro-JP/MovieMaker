import json, os, sys, subprocess, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from hunyuan15_runtime_admission import check_python, selected_python, bundled_worker

class Admission(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp=Path(t.name)
    def fake_worker(self,doc,code=0,setup=""):
        s=self.tmp/"worker.py"
        s.write_text(setup+"\nprint("+repr(json.dumps(doc))+")\nraise SystemExit("+str(code)+")\n",encoding="utf-8")
        return s
    def check(self,doc,code=0,setup=""):
        return check_python(Path(sys.executable),worker=self.fake_worker(doc,code,setup),timeout=8)
    def test_both_modes_and_no_pythonpath(self):
        d={"check":"hunyuan15-runtime-v1","ready":True,"modes":["image","text"]}
        with patch.dict(os.environ,{"PYTHONPATH":str(self.tmp)}):
            self.assertEqual(self.check(d,setup="import os\nassert 'PYTHONPATH' not in os.environ\nassert os.environ['HF_HUB_OFFLINE']=='1'"),{"ready":True})
        for fields in ({"modes":["text"]},{"modes":["image","image"]},{"ready":1},{"check":"mismatch"}):
            self.assertFalse(self.check(d|fields)["ready"])
        self.assertFalse(self.check(d,3)["ready"])
    def test_timeout_and_bad_json(self):
        script=self.tmp/"late.py"
        script.write_text("import time;time.sleep(10)")
        self.assertIn("時間切れ",check_python(Path(sys.executable),worker=script,timeout=.2)["reason"])
        script.write_text("print('not a protocol result')")
        self.assertFalse(check_python(Path(sys.executable),worker=script)["ready"])
    def test_selection_stays_at_venv_path(self):
        sid="a"*32
        slot=self.tmp/"slots"/sid
        subprocess.run([sys.executable,"-I","-m","venv","--without-pip",slot],check=True)
        (self.tmp/"hunyuan15-active.json").write_text(json.dumps({"slot":sid}))
        result=selected_python(self.tmp)
        self.assertEqual(subprocess.check_output([str(result),"-I","-c","import sys; print(sys.prefix)"],text=True).strip(),str(slot))
        actual=check_python(result)
        self.assertIs(actual["ready"],False)
        self.assertIn("PackageNotFoundError",actual["reason"])
        (self.tmp/"hunyuan15-active.json").write_text(json.dumps({"slot":"../other"}))
        self.assertIsNone(selected_python(self.tmp))
