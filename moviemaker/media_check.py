"""実ファイルから映像を読めるか、保存確定の前に確認する。"""
import re
import subprocess
from pathlib import Path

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


def first_frame_png(path):
    """サムネイル用に最初の 1 枚を PNG で返す。読めないときは空を返す。"""
    try:
        result = subprocess.run(
            [find_ffmpeg(), "-nostdin", "-v", "error", "-i", str(path),
             "-map", "0:v:0", "-an", "-frames:v", "1",
             "-f", "image2pipe", "-c:v", "png", "pipe:1"],
            capture_output=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return b""
    return result.stdout if result.returncode == 0 else b""


def source_codec(path):
    """差し替え素材の映像コーデック名を返す。映像を読めないファイルは日本語で断る。

    ffprobe は同梱していないため、ffmpeg で 1 枚デコードし、入力の情報も同時に読む。
    0:V は、音楽ファイルのジャケット画像を除いた映像を指す。
    """
    name = Path(path).name
    try:
        result = subprocess.run(
            [find_ffmpeg(), "-nostdin", "-hide_banner", "-i", str(path),
             "-map", "0:V:0", "-vf", "scale=48:32", "-frames:v", "1",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"{name} を確認できませんでした。別の動画を選んでください。") from exc
    if result.returncode != 0 or len(result.stdout) != 48 * 32 * 3:
        raise ValueError(f"{name} から映像を読み込めません。映像の入った動画を選んでください。")
    for line in result.stderr.decode(errors="replace").splitlines():
        found = re.match(r"\s*Stream #0:.*?: Video: (\w+)", line)
        if found and "(attached pic)" not in line:
            return found.group(1)
    return ""


def clipping_warning(path):
    """Warn about a sharp increase in clipped channels, never reject a creative decision."""
    try:
        result = subprocess.run(
            [find_ffmpeg(), "-nostdin", "-v", "error", "-i", str(path),
             "-an", "-vf", "fps=8,scale=192:192", "-frames:v", "32",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
            capture_output=True, timeout=20,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    size = 192*192*3
    if result.returncode or len(result.stdout) < size*6:
        return ""
    table = bytes(int(x < 5 or x > 250) for x in range(256))
    flags = result.stdout.translate(table)
    rates = [flags[j:j+size].count(1)/size for j in range(0,len(flags)-size+1,size)]
    n = max(2,len(rates)//4)
    first = sum(rates[:n])/n
    last = sum(rates[-n:])/n
    if last > first + .04 and last > first*1.6:
        return "後半で白飛び・黒つぶれが増えています。元動画と比較し、必要なら元に戻して再生成してください。"
    return ""
