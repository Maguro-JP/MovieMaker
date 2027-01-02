# Separate opt-in package. MovieMaker.spec and the stable installer are unchanged.
from pathlib import Path
import os

root = Path(SPECPATH)
data = [
    "windows_wheels.json", "windows_wheel_sizes.json", "hunyuan15_snapshots.json",
    # These files run from external admitted Python, not the frozen interpreter.
    "hunyuan15_runtime_probe.py", "hunyuan15_worker_dev.py",
    "windows_runtime_cp314.json", "hunyuan15_cp314_imports.py",
    "hunyuan15_native_dev.py", "hunyuan15_condition.py", "hunyuan15_snapshot_verify.py",
]
# Explicit trusted build inputs. Never search PATH or the current directory.
media = []
if configured := os.environ.get("MOVIEMAKER_DEV_MEDIA_DIR"):
    tools = Path(configured)
    ext = ".exe" if os.name == "nt" else ""
    pair = [tools / (stem + ext) for stem in ("ffmpeg", "ffprobe")]
    if not tools.is_absolute() or not all(p.is_file() for p in pair) or pair[0].samefile(pair[1]):
        raise ValueError("MOVIEMAKER_DEV_MEDIA_DIR must contain distinct ffmpeg and ffprobe binaries")
    media = [(str(p), "media-tools") for p in pair]
a = Analysis(
    [str(root / "hunyuan15_runtime_panel.py")],
    pathex=[str(root)],
    binaries=media,
    datas=[(str(root / f), ".") for f in data],
    excludes=["torch", "diffusers", "transformers", "accelerate", "numpy", "PIL"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="MovieMaker-Hunyuan-Dev",
          console=True, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="MovieMaker-Hunyuan-Dev", upx=False)

