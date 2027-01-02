"""Qt が自分で出す文（確認の窓のボタン、入力欄・リンク・スクロールバーの右クリックのメニュー）を日本語にする。

配布物に Qt の翻訳ファイルが入っているかどうかに左右されないよう、要る文だけをここに持つ。
"""
import struct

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


# 翻訳のデータ（.qm）の形。Qt の qtranslator.cpp が読む順に、印と長さと中身を並べる。
_MAGIC = bytes.fromhex("3cb86418caef9c95cd211cbf60a1bddd")
_HASHES, _MESSAGES = 0x42, 0x69
_END, _TRANSLATION, _SOURCE, _CONTEXT = 1, 3, 6, 7


def _hashed(text):
    """Qt が元の文を探すときの数（ELF のハッシュ）。"""
    value = 0
    for byte in text:
        value = (value << 4) + byte
        value = (value ^ (value & 0xF0000000) >> 24) & 0x0FFFFFFF
    return value or 1


def _block(tag, data):
    return struct.pack(">BI", tag, len(data)) + data


def packed(words):
    """words を、Qt が自分で引ける翻訳のデータにする。"""
    messages, places = b"", []
    for context, pairs in words.items():
        for source, text in pairs.items():
            places.append((_hashed(source.encode()), len(messages)))
            messages += (_block(_TRANSLATION, text.encode("utf-16-be")) + _block(_SOURCE, source.encode())
                         + _block(_CONTEXT, context.encode()) + bytes([_END]))
    hashes = b"".join(struct.pack(">II", *place) for place in sorted(places))
    return _MAGIC + _block(_HASHES, hashes) + _block(_MESSAGES, messages)


class JapaneseWords(QTranslator):
    """WORDS にある文だけを日本語にする翻訳。ファイルは読まない。

    translate を Python で書かない。Qt は、絵を読む部品を選ぶ間、その部品の鍵を持ったまま文を引く。そこで Python の順番を待つと、
    画面の側が Python の順番を持ったまま同じ鍵を待ち、どちらも進まなくなる（作成を始めた所で、画面が固まったまま戻らない）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data = packed(WORDS)  # Qt は写しを取らずに読むので、翻訳がある間は残す
        if not self.load(self._data):
            raise RuntimeError("Qt の文の日本語訳を用意できません。")


def install(app):
    """アプリに 1 つだけ入れる。アプリを親にして、アプリが終わるまで生かしておく。"""
    if app.findChild(JapaneseWords) is None:
        app.installTranslator(JapaneseWords(app))
        # PySide は、初めの 1 回だけ、Python で書き換えてあるかを調べる。ほかのスレッドがいないうちに済ませる
        app.translate("QPlatformTheme", "Save")
