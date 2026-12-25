"""画面を止めずに、1 つの関数を別のスレッドで動かす。"""
from PySide6.QtCore import QThread, Signal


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
