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

import os

from PyInstaller.utils.hooks import collect_data_files

# collect_data_files は (コピー元, コピー先) の組を返す。
# コピー先は imageio_ffmpeg/binaries で、凍結後も get_ffmpeg_exe() が
# パッケージ相対で同梱バイナリを見つけられる配置にする。
ffmpeg_datas = collect_data_files("imageio_ffmpeg",
                                  includes=["binaries/*"])

# 絵を奥行きに合わせて動かすためのモデル（約 27 MB）。利用者の PC で取得させないように、ここに入れる。
# git には入れず、python tools/build_models.py depth が置く。配布する物を作るワークフローは、置けなければそこで止まる。
# 無いまま作った exe でも動画は作れる（取得できなければ、立体感の無い動きになる）ので、開発の途中の組み立ては止めない。
depth_datas = []
if os.path.isfile("moviemaker/depth-anything-v2-small.onnx"):
    depth_datas = [("moviemaker/depth-anything-v2-small.onnx", "moviemaker"),
                   ("licenses/Depth-Anything-V2.txt", "licenses")]
else:
    print("奥行きのモデルを入れずに作ります。入れるときは、先に python tools/build_models.py depth を動かしてください。")

# 絵の中の水と空を見分けるモデル（約 24 MB）。python tools/build_models.py scene が置く。無ければ、水や雲は止まったままになる。
if os.path.isfile("moviemaker/pp-mobileseg-base-ade20k.onnx"):
    depth_datas += [("moviemaker/pp-mobileseg-base-ade20k.onnx", "moviemaker"),
                    ("licenses/PP-MobileSeg.txt", "licenses")]
else:
    print("場面を見分けるモデルを入れずに作ります。入れるときは、先に python tools/build_models.py scene を動かしてください。")

a = Analysis(
    ["app_entry.py"],
    pathex=[],
    binaries=[],
    datas=ffmpeg_datas + depth_datas + [("Setup-GPU.cmd", "."),
                           ("requirements-ai.txt", "."),
                           ("moviemaker/idle_review.py", "moviemaker"),
                           ("moviemaker/light_model.py", "moviemaker"),
                           ("moviemaker/fine_picture.py", "moviemaker"),
                           ("moviemaker/own_picture.py", "moviemaker"),
                           ("moviemaker/clip-merges.txt.gz", "moviemaker"),
                           ("licenses/CLIP.txt", "licenses"),
                           ("moviemaker/wan_a14b.py", "moviemaker"),
                           ("moviemaker/lighting.py", "moviemaker"),
                           ("moviemaker/ltx_video.py", "moviemaker"),
                           ("moviemaker/ltx_input.py", "moviemaker"),
                           ("moviemaker/chat_worker.py", "moviemaker"),
                           ("examples/idle/03-fox.png", "examples/idle"),
                           ("examples/idle/idle.motion.json", "examples/idle"),
                           ("moviemaker/generate_ai.py", "moviemaker"),
                           ("moviemaker/named_things.py", "moviemaker"),
                           ("moviemaker/unseen_people.py", "moviemaker"),
                           ("moviemaker/plain_ending.py", "moviemaker"),
                           ("moviemaker/camera_words.py", "moviemaker"),
                           ("moviemaker/minimax_h3.dgl", "moviemaker"),
                           ("moviemaker/story_worker.py", "moviemaker"),
                           ("moviemaker/reference_video.py", "moviemaker"),
                           ("moviemaker/key_motion.py", "moviemaker"),
                           ("moviemaker/parallax.py", "moviemaker"),
                           ("moviemaker/falling.py", "moviemaker"),
                           ("moviemaker/flowing.py", "moviemaker"),
                           ("moviemaker/drawing_worker.py", "moviemaker"),
                           ("moviemaker/wan_idle.py", "moviemaker"),
                           ("moviemaker/portrait.py", "moviemaker"),
                           ("examples/rain/雨宿り.story.json", "examples/rain"),
                           ("examples/rain/素材/shot*.mp4", "examples/rain/素材"),
                           ("moviemaker/app-icon.png", "moviemaker")],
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
    icon="moviemaker/app-icon.ico",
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
