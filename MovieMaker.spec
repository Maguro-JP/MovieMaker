# MovieMaker の exe を作る PyInstaller spec。
#
# 使い方: python -m PyInstaller --noconfirm MovieMaker.spec
# 成果物: dist/MovieMaker/MovieMaker(.exe)（onedir 形式）。
# ブラウザーやローカルサーバーなしで編集画面を開く。
#
# 同梱する物:
# - moviemaker 本体とデスクトップ UI（PySide6）
# - imageio-ffmpeg の静的 ffmpeg バイナリ（動画の書き出しに必須。
#   利用者の PC に ffmpeg が無くても書き出せるようにするため）
# 同梱しない物:
# - torch / diffusers / transformers とモデルの重み。実測で
#   ライブラリだけで約 1GB、重みはさらに数 GB になる。ライブラリは、
#   exe ではなく、別のプロセスで動く専用の Python の一式
#   （tools/build_ai_python.py）として、インストーラーが隣に置く。

from PyInstaller.utils.hooks import collect_data_files

# collect_data_files は (コピー元, コピー先) の組を返す。
# コピー先は imageio_ffmpeg/binaries で、凍結後も get_ffmpeg_exe() が
# パッケージ相対で同梱バイナリを見つけられる配置にする。
ffmpeg_datas = collect_data_files("imageio_ffmpeg",
                                  includes=["binaries/*"])

a = Analysis(
    ["app_entry.py"],
    pathex=[],
    binaries=[],
    datas=ffmpeg_datas + [("Setup-GPU.cmd", "."),
                           ("requirements-ai.txt", "."),
                           ("moviemaker/idle_review.py", "moviemaker"),
                           ("moviemaker/light_model.py", "moviemaker"),
                           ("moviemaker/lighting.py", "moviemaker"),
                           ("moviemaker/ltx_video.py", "moviemaker"),
                           ("moviemaker/ltx_input.py", "moviemaker"),
                           ("moviemaker/chat_worker.py", "moviemaker"),
                           ("examples/idle/03-fox.png", "examples/idle"),
                           ("examples/idle/idle.motion.json", "examples/idle"),
                           ("moviemaker/generate_ai.py", "moviemaker"),
                           ("moviemaker/story_worker.py", "moviemaker"),
                           ("moviemaker/reference_video.py", "moviemaker"),
                           ("moviemaker/key_motion.py", "moviemaker"),
                           ("moviemaker/drawing_worker.py", "moviemaker"),
                           ("moviemaker/wan_idle.py", "moviemaker"),
                           ("moviemaker/portrait.py", "moviemaker"),
                           ("examples/rain/雨宿り.story.json", "examples/rain"),
                           ("examples/rain/素材/shot*.mp4", "examples/rain/素材")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["torch", "diffusers", "transformers", "accelerate",
              "numpy", "PIL"],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MovieMaker",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="MovieMaker",
)
