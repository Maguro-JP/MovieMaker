"""画面を止めずに、1 つの関数を別のスレッドで動かす。Python のごみ集めは、画面のスレッドだけで行う。"""
import gc

from PySide6.QtCore import QCoreApplication, QThread, QTimer, Signal

SWEEP_EVERY = 5_000  # ミリ秒
_sweeper = None


def sweep():
    """たまった分だけ、ごみ集めをする。画面のスレッドから呼ぶ。自動のときと同じく、新しい物から見て、古い物はたまに見る。"""
    counts, limits = gc.get_count(), gc.get_threshold()
    if counts[0] > limits[0]:
        gc.collect(max(age for age in range(len(counts)) if counts[age] > limits[age]))


def sweep_on_screen():
    """この先のごみ集めを、画面のスレッドだけで行う。窓を作る所から呼ぶ。何度呼んでもよい。

    Python は、物がたまった所のスレッドで、ごみ集めを始める。閉じた窓を裏のスレッドが片付けると、画面のスレッドが
    まだ使っている物（QWidget でない Qt の物は、片付けたスレッドで壊される）が無くなり、アプリが突然終わる。
    """
    global _sweeper
    gc.disable()
    if _sweeper is None:
        _sweeper = QTimer(QCoreApplication.instance())
        _sweeper.timeout.connect(sweep)
        _sweeper.start(SWEEP_EVERY)
    sweep()


class Stopped(Exception):
    """途中でやめた。"""


class Task(QThread):
    """work(task) を動かす。task.check は、やめるように言われていたら例外を出し、task.told は、途中の知らせを送る。"""
    told = Signal(object)
    done = Signal(object)

    def __init__(self, work, parent=None):
        super().__init__(parent)
        self._work = work
        self.answer = self.error = None

    def check(self):
        if self.isInterruptionRequested():
            raise Stopped

    def run(self):
        try:
            self.answer = self._work(self)
            self.done.emit(self.answer)
        except Stopped:
            self.done.emit(None)
        except Exception as exc:  # 理由を画面に出せるように残す。詳しくはログに書く
            from . import debuglog
            debuglog.failure("裏の処理が止まりました", exc)
            self.error = exc
            self.done.emit(None)
