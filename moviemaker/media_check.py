"""実ファイルから映像を読めるか、保存確定の前に確認する。"""
import subprocess

from .pipeline import find_ffmpeg


def require_decodable_video(path):
    """ヘッダーだけでなく最低1枚をデコードする。全画質の検査ではない。"""
    try:
        result = subprocess.run(
            [find_ffmpeg(), "-nostdin", "-v", "error", "-i", str(path),
             "-map", "0:v:0", "-an", "-vf", "scale=48:32", "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("作成した動画を確認できませんでした。") from exc
    if result.returncode != 0 or len(result.stdout) != 48 * 32 * 3:
        raise ValueError("作成した動画を再生できないため保存しませんでした。")
