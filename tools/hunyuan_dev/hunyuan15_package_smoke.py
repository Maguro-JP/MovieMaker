"""Offline self-check for the media binaries in a specific Dev distribution."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
from hunyuan15_external import run_external
import tempfile

from hunyuan15_media_pair import check_media_pair
from hunyuan15_runtime_admission import child_env


class PackageSmokeError(RuntimeError):
    pass


def check_roundtrip(pair):
    why = check_media_pair(pair)
    if why:
        raise PackageSmokeError(why)
    ffmpeg, ffprobe = pair
    def run(exe, *args):
        try:
            result = run_external(
                [str(exe), *args], cwd=exe.parent, env=child_env(),
                capture_output=True, timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PackageSmokeError(f"{exe.name} を起動できません。") from exc
        if result.returncode or result.stderr:
            raise PackageSmokeError(f"{exe.name} が動画の試験処理に失敗しました。")
        return result.stdout
    with tempfile.TemporaryDirectory(prefix="MovieMaker Dev メディア検査 ") as folder:
        movie = str(Path(folder) / "確認用.mp4")
        run(ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            "testsrc2=size=64x48:rate=5", "-frames:v", "6", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", "-threads", "1", movie)
        try:
            report = json.loads(run(ffprobe, "-v", "error", "-count_frames",
                "-select_streams", "v:0", "-show_entries",
                "stream=codec_name,width,height,avg_frame_rate,nb_read_frames",
                "-of", "json", movie))
            stream, = report["streams"]
            actual = (stream["codec_name"], stream["width"], stream["height"],
                      Fraction(stream["avg_frame_rate"]), int(stream["nb_read_frames"]))
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise PackageSmokeError("動画の検査結果を読めません。") from exc
        if actual != ("h264", 64, 48, 5, 6):
            raise PackageSmokeError("H.264・64×48・5fps・6フレームを確認できません。")
        rgb = run(ffmpeg, "-nostdin", "-v", "error", "-i", movie,
                  "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "pipe:1")
        size = 64 * 48 * 3
        if len(rgb) != size * 6 or len({rgb[i:i+size] for i in range(0,len(rgb),size)}) < 2:
            raise PackageSmokeError("6フレームに変化のある動画としてデコードできません。")
        return {"codec":"h264","width":64,"height":48,"fps":5,"frames":6,"gpu":False}
