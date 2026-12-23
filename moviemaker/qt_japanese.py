"""Qt が自分で出す文（確認の窓のボタン、入力欄・リンク・スクロールバーの右クリックのメニュー）を日本語にする。

配布物に Qt の翻訳ファイルが入っているかどうかに左右されないよう、要る文だけをここに持つ。
"""
from PySide6.QtCore import QTranslator

# 入力欄の右クリックのメニュー。1 行の欄（QLineEdit）と複数行の欄（QWidgetTextControl）で同じ文を引く。
_EDIT_MENU = {
    "&Undo": "元に戻す(&U)",
    "&Redo": "やり直す(&R)",
    "Cu&t": "切り取り(&T)",
    "&Copy": "コピー(&C)",
    "&Paste": "貼り付け(&P)",
    "Delete": "削除",
    "Select All": "すべて選択",
}

# キーは、Qt が引く文脈と元の文。Alt と文字で選べる項目は、元の文と同じ文字を「(&Y)」の形で残す。
WORDS = {
    # 確認の窓などの標準のボタン
    "QPlatformTheme": {
        "OK": "OK",
        "Save": "保存",
        "Save All": "すべて保存",
        "Open": "開く",
        "&Yes": "はい(&Y)",
        "Yes to &All": "すべてはい(&A)",
        "&No": "いいえ(&N)",
        "N&o to All": "すべていいえ(&O)",
        "Abort": "中止",
        "Retry": "再試行",
        "Ignore": "無視",
        "Close": "閉じる",
        "Cancel": "キャンセル",
        "Discard": "保存しない",
        "Help": "ヘルプ",
        "Apply": "適用",
        "Reset": "リセット",
        "Restore Defaults": "既定に戻す",
    },
    "QLineEdit": _EDIT_MENU,
    # リンクの上で右クリックすると、コピーの項目が 1 つ増える。
    "QWidgetTextControl": {**_EDIT_MENU, "Copy &Link Location": "リンクの URL をコピー(&L)"},
    # 数を入れる欄の右クリックのメニュー
    "QAbstractSpinBox": {
        "&Select All": "すべて選択(&S)",
        "&Step up": "1 つ上げる(&U)",
        "Step &down": "1 つ下げる(&D)",
    },
    # スクロールバーの右クリックのメニュー
    "QScrollBar": {
        "Scroll here": "ここまでスクロール",
        "Top": "いちばん上",
        "Bottom": "いちばん下",
        "Left edge": "左端",
        "Right edge": "右端",
        "Page up": "1 画面上へ",
        "Page down": "1 画面下へ",
        "Page left": "1 画面左へ",
        "Page right": "1 画面右へ",
        "Scroll up": "上へスクロール",
        "Scroll down": "下へスクロール",
        "Scroll left": "左へスクロール",
        "Scroll right": "右へスクロール",
    },
}


class JapaneseWords(QTranslator):
    """WORDS にある文だけを日本語にする翻訳。ファイルは読まない。"""

    def isEmpty(self):
        # 空の翻訳は、入れても使われない。
        return False

    def translate(self, context, source_text, disambiguation=None, n=-1):
        # 持っていない文は None を返し、Qt に元の文を使わせる（空の文字列を返すと、空の文字で表示される）。
        return WORDS.get(context, {}).get(source_text)


def install(app):
    """アプリに 1 つだけ入れる。アプリを親にして、アプリが終わるまで生かしておく。"""
    if app.findChild(JapaneseWords) is None:
        app.installTranslator(JapaneseWords(app))
