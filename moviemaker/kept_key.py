"""有料のサービスの API キーを、この PC の、この利用者だけが読める形で覚える。

Windows のデータ保護（DPAPI）で暗号にして、%LOCALAPPDATA%\\MovieMaker に置く。ほかの PC や、ほかの利用者が写しても読めない。
暗号にできない PC では、ファイルに書かず、アプリを開いている間だけ覚える。
"""
import base64
import ctypes
import os

from . import debuglog, pc_memory

FILE = "service-keys.json"
_open = {}  # 環境変数の名前ごとの、いま使っている鍵


class _Blob(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("data", ctypes.POINTER(ctypes.c_char))]


def _windows(name, data):
    """crypt32 の CryptProtectData か CryptUnprotectData に data を通す。できなければ OSError。画面は出させない。"""
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    free = ctypes.WinDLL("kernel32").LocalFree
    free.argtypes, free.restype = [ctypes.c_void_p], ctypes.c_void_p
    call = getattr(crypt, name)
    call.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(_Blob)]
    call.restype = ctypes.c_int
    held = ctypes.create_string_buffer(data, len(data))
    given, made = _Blob(len(data), ctypes.cast(held, ctypes.POINTER(ctypes.c_char))), _Blob()
    if not call(ctypes.byref(given), None, None, None, None, 1, ctypes.byref(made)):  # 1: 画面を出さない
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return ctypes.string_at(made.data, made.size)
    finally:
        free(made.data)


def protect(data):
    if os.name != "nt":
        raise OSError("Windows のデータ保護が無い")
    return _windows("CryptProtectData", data)


def reveal(data):
    if os.name != "nt":
        raise OSError("Windows のデータ保護が無い")
    return _windows("CryptUnprotectData", data)


def read(name):
    """name の鍵。無いか読めなければ空。環境変数に入れてあれば、それを使う。"""
    if given := os.environ.get(name, "").strip():
        return given
    if name not in _open:
        kept = (pc_memory.read(FILE) or {}).get(name)
        try:
            _open[name] = reveal(base64.b64decode(kept)).decode("utf-8") if isinstance(kept, str) else ""
        except (OSError, ValueError) as exc:  # ほかの PC から写した物など。入れ直してもらう
            debuglog.write("覚えた API キーを読めませんでした", f"{name}: {type(exc).__name__}")
            _open[name] = ""
    return _open[name]


def keep(name, key):
    """鍵を覚える。空なら忘れる。次に開いたときも使えるなら True。"""
    key = key.strip()
    if key and not (key.isascii() and key.isprintable() and " " not in key):
        raise ValueError("API キーに使えない文字が入っています。発行の画面から、もう一度コピーしてください。")
    _open[name] = key
    others = {other: kept for other, kept in (pc_memory.read(FILE) or {}).items() if other != name}
    lasting = True
    if key:
        try:
            others[name] = base64.b64encode(protect(key.encode("utf-8"))).decode("ascii")
        except OSError as exc:
            debuglog.write("API キーを暗号にできないので、アプリを閉じるまで覚えます", type(exc).__name__)
            lasting = False
    if others:
        pc_memory.write(FILE, others)
    else:
        pc_memory.forget(FILE)
    return lasting
