"""Encode and verify a Kandinsky Dev result before exposing the final path."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from moviemaker.atomic_output import publish_new_file
from .render_request import FPS, FRAME_COUNT, SIZES, RenderCancelled


def _run(argv, check):
    with subprocess.Popen([str(x) for x in argv], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        end = time.monotonic() + 120
        while True:
            try:
                check()
                if time.monotonic() >= end:
                    raise TimeoutError("動画の書き出し・検証が時間内に終わりませんでした。")
                out, _ = process.communicate(timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                continue
            except BaseException:
                process.kill()
                process.communicate()
                raise
        if process.returncode:
            raise RuntimeError(f"動画の書き出し・検証に失敗しました (終了コード {process.returncode})。")
        return out


def save_video(result, destination, *, ffmpeg, ffprobe, cancel=None):
    """Never overwrite, pad/trim audio, or publish before successful decode."""
    def check():
        if cancel is not None and cancel():
            raise RenderCancelled("動画の保存を中止しました。")

    check()
    destination = Path(destination).absolute()
    if destination.suffix.lower() != ".mp4":
        raise ValueError("保存名には .mp4 を指定してください。")
    if destination.exists():
        raise FileExistsError("同名の動画を上書きしません。")
    if len(result.frames) != FRAME_COUNT or result.fps != FPS:
        raise ValueError("動画のフレーム数または速度が不正です。")
    size = result.frames[0].size
    if size not in SIZES or any(f.size != size or f.mode != "RGB" for f in result.frames):
        raise ValueError("動画の寸法または画素形式が不正です。")
    rate = result.audio_sample_rate
    samples = result.audio
    target_duration = FRAME_COUNT / FPS
    # Allow quantization of model audio lengths; reject substantial A/V mismatch.
    # Preserve the actual track length and validate the encoded duration separately.
    if samples is not None:
        if hasattr(samples, "detach"):
            samples = samples.detach().cpu().float().numpy()
        samples = np.asarray(samples, dtype="<f4", order="C")
        if (type(rate) is not int or rate <= 0 or samples.ndim != 1
                or not samples.size or abs(samples.size / rate - target_duration) > 0.1
                or not np.isfinite(samples).all()):
            raise ValueError("音声の形式、長さまたは値が不正です。")
    elif rate is not None:
        raise ValueError("音声データがありません。")
    with tempfile.TemporaryDirectory(prefix=".kandinsky6-", dir=destination.parent) as staging:
        root = Path(staging)
        raw = root / "frames.rgb"
        temporary = root / "result.mp4"
        with raw.open("wb") as file:
            for frame in result.frames:
                check()
                file.write(frame.tobytes())
        width, height = size
        cmd = [ffmpeg, "-v", "error", "-nostdin", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", raw]
        if samples is not None:
            audio = root / "audio.f32"
            samples.tofile(audio)
            cmd += ["-f", "f32le", "-ar", str(rate), "-ac", "1", "-i", audio]
        cmd += ["-map", "0:v:0", "-c:v", "libx264", "-pix_fmt", "yuv420p"]
        if samples is not None:
            cmd += ["-map", "1:a:0", "-c:a", "aac"]
        _run([*cmd, "-movflags", "+faststart", temporary], check)
        streams = json.loads(_run([ffprobe, "-v", "error", "-count_frames", "-show_streams",
                                   "-of", "json", temporary], check))["streams"]
        v, *a = streams
        if (v["codec_type"] != "video" or v["codec_name"] != "h264"
                or (v["width"], v["height"]) != size or Fraction(v["avg_frame_rate"]) != FPS
                or int(v["nb_read_frames"]) != FRAME_COUNT or len(a) != int(samples is not None)):
            raise ValueError("保存前の動画検査でフレーム・寸法・音声構成が一致しません。")
        if a and (a[0]["codec_type"] != "audio" or a[0]["codec_name"] != "aac"
                  or int(a[0]["channels"]) != 1 or int(a[0]["sample_rate"]) != rate
                  or abs(float(a[0]["duration"]) - samples.size / rate) > 0.05):
            raise ValueError("保存前の検査で音声の形式または長さが一致しません。")
        _run([ffmpeg, "-v", "error", "-xerror", "-nostdin", "-i", temporary,
              "-map", "0:v:0", "-map", "0:a:0?", "-f", "null", "-"], check)
        check()
        publish_new_file(temporary, destination)
    return destination
