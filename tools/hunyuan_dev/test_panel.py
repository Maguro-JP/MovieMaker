import json, sys, tempfile, time, unittest
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog
from PySide6.QtTest import QTest
from hunyuan15_runtime_panel import RuntimePanel, eligible_windows_python
class Panel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
    def spin(self,d):
        t=time.monotonic()+10
        while d.job is not None and time.monotonic()<t: QTest.qWait(15)
        self.assertIsNone(d.job)
    def test_no_implicit_setup_parent_child_recheck_and_repeat(self):
        with tempfile.TemporaryDirectory() as p:
            roots=Path(p)
            calls=[]
            def factory(parent):
                calls.append(parent)
                return QDialog(parent)
            d=RuntimePanel(roots,factory)
            d.show()
            self.assertEqual(calls,[])
            QTest.mouseClick(d.status_button,Qt.LeftButton)
            self.spin(d)
            self.assertIn("未設定",d.state.text())
            QTest.mouseClick(d.setup_button,Qt.LeftButton)
            self.assertEqual(calls,[d])
            self.assertTrue(d.child.isModal())
            self.assertFalse(d.status_button.isEnabled())
            d.child.reject()
            self.spin(d)
            self.assertTrue(d.setup_button.isEnabled())
            d.close()
    def test_unsupported_gate_disables_acquisition(self):
        if sys.platform=="win32": self.skipTest("Linux host condition")
        self.assertFalse(eligible_windows_python(Path(sys.executable)))
        d=RuntimePanel(Path("/not-a-runtime"),None)
        d.show()
        self.assertFalse(d.setup_button.isEnabled())
        self.assertTrue(d.status_button.isEnabled())
        d.close()
    def test_bundled_archive_and_sizes_match(self):
        p=Path(__file__).parent
        a=json.loads((p/"windows_wheels.json").read_text())
        s=json.loads((p/"windows_wheel_sizes.json").read_text())
        self.assertEqual(a.keys(),s.keys())
        self.assertEqual((len(a),sum(s.values())),(40,3340196910))

    def test_python_discovery_keeps_qt_responsive_and_only_opens_valid_setup(self):
        from threading import Event
        from PySide6.QtCore import QTimer
        release,started=Event(),Event()
        calls=[]
        wanted=Path("/registered/python.exe")
        def discover():
            started.set()
            if not release.wait(6):
                raise OSError("did not receive GUI timer")
            return wanted
        def factory(parent,base):
            calls.append(base)
            return QDialog(parent)
        d=RuntimePanel(Path("/dev/runtime"),factory,discover=discover)
        d.show()
        QTest.mouseClick(d.setup_button,Qt.LeftButton)
        self.assertIsNotNone(d.job)
        self.assertFalse(d.status_button.isEnabled())
        self.assertFalse(d.close())
        QTimer.singleShot(30,release.set)
        self.spin(d)
        self.assertTrue(started.is_set())
        self.assertEqual(calls,[wanted])
        self.assertIsNotNone(d.child)
        d.child.reject()
        self.spin(d)
        d.close()

    def test_missing_python_shows_status_without_opening_setup(self):
        calls=[]
        d=RuntimePanel(Path("/dev/runtime"),lambda *a:calls.append(a),discover=lambda:None)
        d.show()
        QTest.mouseClick(d.setup_button,Qt.LeftButton)
        self.spin(d)
        self.assertEqual(calls,[])
        self.assertIsNone(d.child)
        self.assertIn("Python 3.12 x64",d.state.text())
        self.assertTrue(d.setup_button.isEnabled())
        self.assertTrue(d.models_button.isEnabled())
        d.close()

    def test_cp314_missing_selection_does_not_open_setup_or_render(self):
        calls=[]
        d=RuntimePanel(Path("/dev/runtime-cp314-win-amd64-cu128"),
                       lambda *a:calls.append(a),discover=lambda:None,cp314=True,
                       make_render=lambda *a:calls.append(a))
        d.show()
        QTest.mouseClick(d.setup_button,Qt.LeftButton)
        self.spin(d)
        self.assertIn("Python 3.14 (実験用)",d.windowTitle())
        self.assertIn("docs.python.org/3.14/",d.state.text())
        self.assertIn("3.12には切り替えません",d.state.text())
        self.assertFalse(d.render_button.isEnabled())
        self.assertTrue(d.models_button.isEnabled())
        self.assertEqual(calls,[])
        d.close()
