"""PyInstaller で配布する MovieMaker デスクトップ版の起動入口。"""
from moviemaker.startup import run


if __name__ == "__main__":
    raise SystemExit(run())
