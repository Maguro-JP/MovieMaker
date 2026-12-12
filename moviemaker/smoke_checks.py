"""独立デコードで、簡易アニメの受け入れ試験だけを行う。AI 生成は対象外。"""
from pathlib import Path
import re
import subprocess

from .pipeline import find_ffmpeg


# 既定は左から右。逆方向を明示し、指示を無視する欠陥も検出する。
PROMPT = "青空の下、赤いボールが右から左へ進む"
SAMPLE_WIDTH = 160
SAMPLE_HEIGHT = 90


def require_bundled_ffmpeg(bundle_root, executable=None):
    """凍結版で PATH やランナーに偶然入っている ffmpeg を合格にしない。"""
    path = Path(executable if executable is not None else find_ffmpeg()).resolve()
    binaries = (Path(bundle_root) / "imageio_ffmpeg" / "binaries").resolve()
    if not path.is_file() or not path.is_relative_to(binaries):
        raise RuntimeError("同梱の ffmpeg が見つかりません")
    return str(path)


def verify_red_ball(path, *, seconds=1, fps=8, ffmpeg=None):
    """実コンテナ・指定フレーム数・フレーム時刻・被写体の方向を検査。"""
    expected = seconds * fps
    if not 3 <= expected <= 300:
        raise ValueError("受け入れ試験用のフレーム数の範囲外です")
    decoder = ffmpeg or find_ffmpeg()

    def decode(args):
        try:
            proc = subprocess.run(
                [decoder, "-nostdin", "-hide_banner", "-loglevel", "info",
                 "-filter_threads", "1", "-i", str(path), "-map", "0:v:0", "-an",
                 *args, "-frames:v", str(expected + 1), "pipe:1"],
                capture_output=True, timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("生成された動画のデコードがタイムアウトしました") from exc
        if proc.returncode != 0:
            lines = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
            raise ValueError("生成された動画をデコードできません: " + " / ".join(lines[-3:]))
        return proc

    # 画像を取り出す経路は、時刻を記録する経路と分ける。Windowsの
    # rawvideo 出力をスレッド1で実行し、ランナーの状態で判定を変えない。
    pixels = decode(["-vf", f"scale={SAMPLE_WIDTH}:{SAMPLE_HEIGHT}", "-fps_mode", "passthrough",
                     "-threads:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24"])
    size = SAMPLE_WIDTH * SAMPLE_HEIGHT * 3
    if len(pixels.stdout) != expected * size:
        raise ValueError("指定と実動画のフレーム数が一致しません")
    timeline = decode(["-vf", "showinfo", "-fps_mode", "passthrough", "-f", "null"])
    metadata = re.findall(
        rb"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([-\d.e+]+).*?\bs:(\d+)x(\d+)\b",
        timeline.stderr,
    )
    # FFmpeg はフィルターパイプを先読みすることがある。出力した分だけ使う。
    metadata = metadata[:expected]
    if len(metadata) != expected or any((w, h) != (b"320", b"180") for _, w, h in metadata):
        raise ValueError("指定と実動画の解像度が一致しません")
    start = float(metadata[0][0])
    if any(abs((float(pts) - start) - i / fps) > 0.015
           for i, (pts, _, _) in enumerate(metadata)):
        raise ValueError("指定と実動画のフレーム時刻が一致しません")

    def red_center(frame):
        xs = [i // 3 % SAMPLE_WIDTH for i in range(0, size, 3)
              if frame[i] >= 140 and frame[i] - max(frame[i + 1:i + 3]) >= 65]
        if len(xs) < 40:
            raise ValueError("実動画に検出できる赤い被写体がありません")
        return sum(xs) / len(xs)

    centers = [red_center(pixels.stdout[i*size:(i+1)*size])
               for i in (0, expected // 2, expected - 1)]
    if not (centers[0] > SAMPLE_WIDTH * .70
            and abs(centers[1] - SAMPLE_WIDTH * .50) <= SAMPLE_WIDTH * .22
            and centers[2] < SAMPLE_WIDTH * .30):
        raise ValueError("赤い被写体の右から左への移動を検出できません")
    return centers
