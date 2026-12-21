import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest import TestCase, skipUnless

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtWidgets import QApplication
except ImportError:
    QApplication = None
else:
    from tools.kandinsky6_dev.render_window import RenderWindow

FFMPEG, FFPROBE = shutil.which("ffmpeg"), shutil.which("ffprobe")

# Only model loading/inference are replaced. The child uses the real
# render_worker, frame validation, FFmpeg, inspection and publication.
FAKE_MODEL = r"""
from types import SimpleNamespace
from PIL import Image
from tools.kandinsky6_dev import render_worker
def predict(**kw):
    kw['callback_on_step_end'](None, 0, None, {})
    assert kw['prompt'] == 'テスト'
    ref = kw['image']
    assert ref.getpixel((239,431)) == (3,8,16)
    assert not kw['sample_audio']
    return SimpleNamespace(frames=[[Image.new('RGB',(kw['width'],kw['height']))]*121])
render_worker.load_pipeline = lambda **kw: predict
raise SystemExit(render_worker.main())
"""

CANCEL_CHILD = r"""
import argparse,json,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--cancel-file',type=Path,required=True)
args,_=p.parse_known_args()
assert sys.stdin.buffer.read().decode() == 'テスト'
print(json.dumps({'event':'loading'}),flush=True)
for _ in range(200):
    if args.cancel_file.exists():
        print(json.dumps({'event':'cancelled'}),flush=True)
        sys.exit(130)
    time.sleep(.01)
sys.exit(99)
"""


@skipUnless(QApplication and FFMPEG and FFPROBE, "Qt and FFmpeg tools required")
class WindowTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def run_until(self, condition):
        end = time.monotonic() + 12
        while not condition() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(.01)
        self.assertTrue(condition())

    def window(self, root, program):
        w = RenderWindow(cache=root, ffmpeg=FFMPEG, ffprobe=FFPROBE,
                         worker_program=(sys.executable, "-c", program))
        self.addCleanup(w.close)
        w.show()
        path = root / "動作.mp4"
        w.output.setText(str(path))
        w.prompt.setPlainText("テスト")
        return w, path

    def test_qt_image_job_creates_real_mp4(self):
        from PIL import Image
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        win, out = self.window(root, FAKE_MODEL)
        ref = root / "元.png"
        Image.new("RGB", (2, 2), (3, 8, 16)).save(ref)
        win.reference.setText(str(ref))
        win.size.setCurrentIndex(1)
        win.audio.setChecked(False)
        win.start.click()
        self.assertFalse(win.start.isEnabled())
        self.run_until(lambda: win.process is None)
        self.assertIn("保存しました", win.status.text())
        self.assertTrue(win.start.isEnabled())
        self.assertGreater(out.stat().st_size, 0)

    def test_qt_cancel_waits_for_child_and_leaves_no_output(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        win, out = self.window(root, CANCEL_CHILD)
        win.start.click()
        self.run_until(lambda: "読み込み中" in win.status.text())
        win.stop.click()
        self.assertFalse(win.start.isEnabled())
        self.run_until(lambda: win.process is None)
        self.assertEqual(win.status.text(), "中止しました。")
        self.assertFalse(out.exists())

    def test_qt_does_not_report_success_on_missing_file(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        win, out = self.window(root, 'import sys; sys.stdin.read(); print(\'{"event":"complete"}\')')
        win.start.click()
        self.run_until(lambda: win.process is None)
        self.assertIn("結果を確認できません", win.status.text())
        self.assertFalse(out.exists())

    def test_qt_missing_or_unreadable_output_does_not_disable_next_job(self):
        for error in (FileNotFoundError, PermissionError):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                win, out = self.window(root, 'import sys; sys.stdin.read(); print(\'{"event":"complete"}\')')

                class OutputAtCompletion:
                    def is_file(self):
                        return True

                    def stat(self):
                        raise error("output changed before verification")

                win.start.click()
                marker = win._cancel_path.parent
                win._output = OutputAtCompletion()
                self.run_until(lambda: win.process is None)
                self.assertTrue(win.start.isEnabled())
                self.assertFalse(win.stop.isEnabled())
                self.assertIn("結果を確認できません", win.status.text())
                self.assertFalse(marker.exists())
                self.assertFalse(out.exists())
                win.close()

    def test_qt_empty_output_and_directory_are_not_success(self):
        for directory in (False, True):
            with self.subTest(directory=directory), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                script = ('import argparse,sys; from pathlib import Path; '
                          'p=argparse.ArgumentParser(); p.add_argument("--output",type=Path); '
                          'a,_=p.parse_known_args(); sys.stdin.read(); '
                          + ('a.output.mkdir(); ' if directory else 'a.output.touch(); ')
                          + 'print(\'{"event":"complete"}\')')
                win, out = self.window(root, script)
                win.start.click()
                self.run_until(lambda: win.process is None)
                self.assertIn("結果を確認できません", win.status.text())
                self.assertTrue(win.start.isEnabled())
                self.assertTrue(out.exists())
                win.close()
