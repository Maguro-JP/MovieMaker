"""Resolve the complete, explicitly provisioned encoder/decoder pair."""
from pathlib import Path
import subprocess
from hunyuan15_external import run_external

from hunyuan15_runtime_admission import child_env


def media_pair(bundle, ffmpeg=None, ffprobe=None, *, windows=False):
    if ffmpeg is not None or ffprobe is not None:
        if ffmpeg is None or ffprobe is None:
            return None
        paths = Path(ffmpeg), Path(ffprobe)
    else:
        root = Path(bundle) / "media-tools"
        ext = ".exe" if windows else ""
        paths = root / ("ffmpeg" + ext), root / ("ffprobe" + ext)
    if any(not p.is_absolute() or not p.is_file() for p in paths):
        return None
    try:
        if paths[0].samefile(paths[1]):
            return None
    except OSError:
        return None
    return paths


def check_media_pair(pair, *, run=run_external):
    if pair is None:
        return "動画生成には FFmpeg と FFprobe の両方が必要です。"
    for binary, kind in zip(pair, ("ffmpeg", "ffprobe"), strict=True):
        try:
            result = run([str(binary), "-version"], capture_output=True, timeout=5,
                         cwd=binary.parent, env=child_env(),
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode != 0 or not result.stdout.startswith((kind + " version ").encode("ascii")):
                return f"{kind} の起動を確認できませんでした。"
        except (OSError, subprocess.TimeoutExpired):
            return f"{kind} の起動を確認できませんでした。"
    return ""
