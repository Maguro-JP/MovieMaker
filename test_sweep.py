"""閉じた窓の片付けは、画面のスレッドだけで行う。裏のスレッドが片付けると、画面が使っている物を壊して、アプリが突然終わる。"""
import gc
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QDialog

from moviemaker import background
from moviemaker.window_fit import keep_inside

HERE = Path(__file__).parent
# 窓を開いて閉じることを繰り返しながら、裏のスレッドで、ごみ集めが始まるだけの物を作り続ける。
# 大きさを見張る物が、どのスレッドで壊されたかを数える。落ちることもあるので、別のプロセスで動かす
RACE = '''
import threading, time
from PySide6.QtCore import QThread, Qt
from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QVBoxLayout
from moviemaker.window_fit import keep_inside

app = QApplication([])
screen, places, going = threading.get_ident(), [], True

def gone(*_):
    places.append(threading.get_ident() == screen)

class Window(QDialog):
    def __init__(self):
        super().__init__()
        keep_inside(self)
        button = QPushButton("閉じる")
        button.clicked.connect(self.close)
        QVBoxLayout(self).addWidget(button)
        self.fitter.destroyed.connect(gone, Qt.ConnectionType.DirectConnection)
        self.itself = self  # 参照の輪。ごみ集めが来るまで、片付かない

class Work(QThread):
    def run(self):
        while going:
            kept = [[] for _ in range(5000)]

work = Work()
work.start()
began = time.monotonic()
while time.monotonic() < began + 3 or not places and time.monotonic() < began + 40:  # 遅い PC では、3 秒で窓が足りるほど開かない
    window = Window()
    window.show()
    app.processEvents()
    window.close()
    del window
    app.processEvents()
going = False
work.wait()
print(len(places), places.count(False))
'''


class Cell:
    pass


class SweepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def loop(self):
        """自分を指す物。数えるだけでは片付かず、ごみ集めが要る。"""
        cell = Cell()
        cell.itself = cell
        return weakref.ref(cell)

    def test_windows_are_cleared_only_on_the_screen_thread(self):
        done = subprocess.run([sys.executable, "-c", RACE], cwd=HERE, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr[-600:])
        cleared, elsewhere = map(int, done.stdout.split())
        self.assertGreater(cleared, 0, "片付けが 1 回も動いていません。")
        self.assertEqual(elsewhere, 0, "裏のスレッドが、窓の物を壊しました。")

    def test_opening_a_window_moves_the_sweep_to_the_screen_thread(self):
        self.addCleanup(gc.enable)
        gc.enable()
        window = QDialog()
        keep_inside(window)
        self.assertFalse(gc.isenabled())

        class Work(QThread):
            def run(worker):
                worker.kept = [[] for _ in range(50_000)]
        cell, work = self.loop(), Work()
        work.start()
        work.wait()
        self.assertIsNotNone(cell(), "裏のスレッドで、ごみ集めが動きました。")

    def test_the_main_window_starts_it(self):
        """窓を 1 つも開かないうちから、動画の絵や音の形を読む裏のスレッドが動く。"""
        from moviemaker import desktop
        with patch.object(desktop, "sweep_on_screen", side_effect=InterruptedError), self.assertRaises(InterruptedError):
            desktop.Editor()

    def test_what_is_left_is_cleared_when_enough_has_gathered(self):
        window = QDialog()
        keep_inside(window)
        gc.collect()
        cell = self.loop()
        background.sweep()
        self.assertIsNotNone(cell(), "少ししか無いときは、何もしません。")
        kept = [[] for _ in range(gc.get_threshold()[0] + 100)]
        background.sweep()
        self.assertIsNone(cell())
        self.assertTrue(kept)

    def test_old_things_are_cleared_in_turn(self):
        """長く残った窓も、いつかは片付く。"""
        window = QDialog()
        keep_inside(window)
        cell = self.loop()
        gc.collect(1)  # 古い世代へ移す
        self.assertIsNone(cell())
        cell = self.loop()
        gc.freeze()
        gc.unfreeze()  # いちばん古い世代へ移す
        kept = []
        for _ in range(200):
            kept.append([[] for _ in range(gc.get_threshold()[0] + 100)])  # 捨てると、たまった数が戻る
            background.sweep()
        self.assertIsNone(cell())

    def test_the_sweep_runs_by_itself_while_the_app_is_running(self):
        window = QDialog()
        keep_inside(window)
        timer = background._sweeper
        self.assertTrue(timer.isActive())
        self.assertGreaterEqual(timer.interval(), 1000, "使っていないときに、CPU を使い続けません。")
        self.assertIs(timer.parent(), QApplication.instance())


if __name__ == "__main__":
    unittest.main()
