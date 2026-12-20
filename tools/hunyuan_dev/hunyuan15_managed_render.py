"""Dev render subprocess using only the admitted managed runtime."""
import json
from fractions import Fraction
import os
from pathlib import Path
import subprocess
from hunyuan15_external import run_external
import sys
import tempfile

from hunyuan15_runtime_admission import selected_python, check_python, child_env


class RenderError(RuntimeError):
    pass


WORKER_FAILURES = {
    10: "CUDAとネイティブBF16を使用できません。NVIDIAドライバーと専用環境を確認してください。",
    11: "GPUメモリが不足しました。他のGPU利用アプリを閉じてから再試行してください。",
    12: "モデルファイルの照合に失敗しました。Devのモデル管理で選択したモデルを確認してください。",
    13: "FFmpegで動画を保存できません。動画ツールと保存先の空き容量・権限を確認してください。",
    14: "モデルが有効な動画フレームを返しませんでした。",
}


def read_image_size(stage):
    receipt = stage.with_suffix(".size.json")
    if receipt.is_symlink() or not receipt.is_file():
        raise RenderError("画像から作った動画の予定寸法を確認できません。")
    with receipt.open("rb") as file:
        raw = file.read(33)
    try:
        if len(raw) > 32:
            raise ValueError("oversized receipt")
        size = json.loads(raw)
        if (not isinstance(size, list) or len(size) != 2
                or any(type(v) is not int or not 2 <= v <= 1920 or v % 2 for v in size)):
            raise ValueError("invalid receipt")
    except ValueError as exc:
        raise RenderError("画像から作った動画の予定寸法を確認できません。") from exc
    return tuple(size)


def render(root, request, output, ffprobe, *, expected_frames, expected_fps=None, expected_size=None, timeout=3600, _worker=None, _check=check_python):
    """Worker receives request plus an owned stage path over stdin. Never overwrite."""
    if not isinstance(request, dict) or request.get("mode") not in ("text", "image"):
        raise RenderError("文章または画像モードを指定してください。")
    if type(expected_frames) is not int or expected_frames < 2:
        raise RenderError("期待するフレーム数を指定してください。")
    dest = Path(output).absolute()
    if dest.suffix.lower() != ".mp4" or not dest.parent.is_dir() or os.path.lexists(dest):
        raise RenderError("保存先には既存ファイルのないMP4名を指定してください。")
    exe = selected_python(root)
    if exe is None or _check(exe).get("ready") is not True:
        raise RenderError("専用ランタイムを先に準備してください。")
    bundle = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    worker = Path(_worker) if _worker is not None else bundle / "hunyuan15_worker_dev.py"
    probe = Path(ffprobe)
    if not worker.is_absolute() or not worker.is_file() or not probe.is_absolute() or not probe.is_file():
        raise RenderError("描画ワーカーまたは動画検査プログラムが見つかりません。")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    env = child_env()
    try:
        with tempfile.TemporaryDirectory(prefix=".movie-dev-", dir=dest.parent) as tmp:
            stage = Path(tmp) / "output.mp4"
            data = json.dumps({**request, "output": str(stage)}, allow_nan=False).encode("utf-8")
            if len(data) > 256 * 1024:
                raise ValueError("request too large")
            done = run_external([str(exe), "-I", "-B", str(worker)], cwd=worker.parent,
                                input=data, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                env=env, timeout=timeout, creationflags=flags)
            if done.returncode in WORKER_FAILURES:
                raise RenderError(WORKER_FAILURES[done.returncode])
            if done.returncode != 0 or not stage.is_file() or stage.is_symlink():
                raise RenderError("専用ワーカーが動画を完成できませんでした。")
            if request["mode"] == "image":
                image_size = read_image_size(stage)
                if expected_size is not None and expected_size != image_size:
                    raise RenderError("動画の予定寸法が指定と違います。")
                expected_size = image_size
            result = run_external([str(probe), "-v", "error", "-select_streams", "v:0",
                                     "-count_frames", "-show_entries",
                                     "stream=codec_name,width,height,nb_read_frames,avg_frame_rate:format=format_name",
                                     "-of", "json", str(stage)], stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, timeout=120, env=env, creationflags=flags)
            if result.returncode != 0 or result.stderr:
                raise RenderError("動画を最後までデコードできません。")
            info = json.loads(result.stdout)
            stream, = info["streams"]
            frames = int(stream["nb_read_frames"])
            if (stream["codec_name"] != "h264" or stream["width"] < 1 or stream["height"] < 1
                    or frames != expected_frames or "mp4" not in info["format"]["format_name"].split(",")):
                raise RenderError("完成した動画を確認できません。")
            if expected_fps is not None and Fraction(stream["avg_frame_rate"]) != expected_fps:
                raise RenderError("動画のフレームレートが指定と違います。")
            if expected_size is not None and (stream["width"],stream["height"]) != expected_size:
                raise RenderError("動画の寸法が指定と違います。")
            if os.name == "nt":
                # The stage is under dest.parent. Windows rename refuses an
                # existing destination, without requiring hard-link support.
                os.rename(stage, dest)
            else:
                os.link(stage, dest)  # Unix rename could replace an existing name
            return frames
    except FileExistsError as exc:
        raise RenderError("同名の動画が作成されたため上書きしませんでした。") from exc
    except subprocess.TimeoutExpired as exc:
        raise RenderError("動画処理が時間切れになりました。") from exc
    except (ValueError, KeyError, TypeError, OSError, ZeroDivisionError) as exc:
        raise RenderError("動画の確認または保存に失敗しました。") from exc
