"""exe の入口。MovieMaker のウェブ画面（ローカルサーバ）を起動する。

PyInstaller で固めた MovieMaker.exe はこのファイルから起動する。
サーバは http://127.0.0.1:8771/ で待ち受け、起動後に既定の
ブラウザで画面を開く。終了はこのコンソール窓を閉じる（Ctrl+C）。
"""
from __future__ import annotations

import threading
import webbrowser

from moviemaker.server import PORT, main

def _open_browser() -> None:
    try:
        webbrowser.open(f"http://127.0.0.1:{PORT}/")
    except Exception:
        pass  # ブラウザが開けなくてもサーバ自体は使い続けられる


if __name__ == "__main__":
    threading.Timer(1.0, _open_browser).start()
    main()
