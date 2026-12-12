"""PyInstaller で配布する MovieMaker デスクトップ版の起動入口。"""
from moviemaker.desktop import main


if __name__ == "__main__":
    raise SystemExit(main())
