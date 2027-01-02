from pathlib import Path
from tempfile import TemporaryDirectory
import os, shutil, subprocess, sys, time, unittest
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from hunyuan15_runtime_panel import RuntimePanel
from hunyuan15_render_dialog import RenderDialog
from hunyuan15_managed_render import render


def wait_for(app,predicate):
    for _ in range(700):
        app.processEvents()
        if predicate(): return
        time.sleep(.01)
    raise AssertionError("timed out")


class Flow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])

    def test_tab_to_distinct_modes_and_real_save(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        worker=root/"fixture.py"
        ff=shutil.which("ffmpeg")
        probe=shutil.which("ffprobe")
        self.assertTrue(ff and probe)
        worker.write_text("""
import json,sys,subprocess
from pathlib import Path
r=json.load(sys.stdin)
assert r['prompt']=='全身キャラ'
if r['mode']=='text':
 assert 'image' not in r
else:
 assert Path(r['image']).is_file()
 Path(r['output']).with_suffix('.size.json').write_text('[32,32]')
n=6 if r['mode']=='text' else 7
subprocess.run([r['ffmpeg'],'-v','error','-f','lavfi','-i','testsrc2=size=32x32:rate=15','-frames:v',str(n),'-c:v','libx264',r['output']],check=True)
""",encoding="utf-8")
        calls=[]
        def run(req,path):
            calls.append(dict(req))
            n=6 if req["mode"]=="text" else 7
            return render(root,{**req,"ffmpeg":ff},path,probe,expected_frames=n,expected_fps=15,
                expected_size=(32,32),_worker=worker,_check=lambda _:{"ready":True})
        with patch("hunyuan15_runtime_panel.selected_python",return_value=Path(sys.executable)), \
             patch("hunyuan15_managed_render.selected_python",return_value=Path(sys.executable)):
            panel=RuntimePanel(root,None,check=lambda _:{"ready":True},make_render=lambda p:RenderDialog(run,p))
            panel.show()
            self.assertFalse(panel.render_button.isEnabled())
            QTest.mouseClick(panel.status_button,Qt.MouseButton.LeftButton)
            wait_for(self.app,lambda:panel.render_button.isEnabled())
            QTest.mouseClick(panel.render_button,Qt.MouseButton.LeftButton)
            d=panel.child
            self.assertIsNotNone(d)
            self.assertFalse(d.image.isEnabled())
            d.prompt.setPlainText("全身キャラ")
            d.output.setText(str(root/"文章.mp4"))
            QTest.mouseClick(d.submit,Qt.MouseButton.LeftButton)
            wait_for(self.app,lambda:d.job is None)
            self.assertIn("6フレーム",d.state.text())
            self.assertTrue((root/"文章.mp4").is_file())
            d.mode.setCurrentIndex(1)
            d.output.setText(str(root/"画像.mp4"))
            QTest.mouseClick(d.submit,Qt.MouseButton.LeftButton)
            self.assertIn("元絵",d.state.text())
            self.assertEqual(len(calls),1)
            im=root/"原画.png"
            from PIL import Image
            Image.new("RGB",(32,32)).save(im)
            d.image.setText(str(im))
            QTest.mouseClick(d.submit,Qt.MouseButton.LeftButton)
            self.assertFalse(d.submit.isEnabled())
            wait_for(self.app,lambda:d.job is None)
            self.assertIn("7フレーム",d.state.text())
            self.assertTrue((root/"画像.mp4").is_file())
            QTest.mouseClick(d.submit,Qt.MouseButton.LeftButton)
            self.assertEqual(len(calls),2)
            self.assertIn("既存",d.state.text())
            d.reject()
            wait_for(self.app,lambda:panel.render_button.isEnabled())
            panel.close()
