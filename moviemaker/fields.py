"""値を選ぶ欄。画面に置く選択と数字の欄は、必ずここの物を使う（test_small_screen.py が確かめる）。

低い画面では、どの窓も上下に送って使う。Qt の欄をそのまま置くと、送る途中でポインターの下に来た欄の値が、黙って変わる。
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QSpinBox


class ChosenWheel:
    """クリックして選んでいるときだけ、マウスのホイールで値を変える欄。

    選んでいないときは、欄全体のスクロールに回す。下へ送る途中で、気付かないうちに値が変わるのを防ぐ。"""

    def __init__(self, *args, **how):
        super().__init__(*args, **how)
        # 標準のままだと、ホイールを回しただけで選んだことになる
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class Choice(ChosenWheel, QComboBox):
    pass


def hide_choice(box, at, hidden):
    """box の at 番目を、一覧に出さず、選べなくする。項目は消さない。前に作った物の設定が、名前や番号で探すため。"""
    box.view().setRowHidden(at, hidden)
    box.model().item(at).setEnabled(not hidden)  # 隠すだけだと、矢印キーで選べてしまう


class Stepped(ChosenWheel):
    """矢印キー、ホイール、欄の上下のボタンで動かしている間だけ、stepping が真になる数字の欄。

    打って決めた値と区別する。valueChanged だけでは、どちらで変わったか分からない。"""
    stepping = False

    def stepBy(self, steps):
        self.interpretText()  # 打ちかけの数字を先に決める。決めずに動かすと、打った値へ戻れなくなる
        self.stepping = True
        try:
            super().stepBy(steps)
        finally:
            self.stepping = False


class Whole(Stepped, QSpinBox):
    pass


class Decimal(Stepped, QDoubleSpinBox):
    pass
