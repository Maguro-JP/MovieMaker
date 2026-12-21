"""One-job Kandinsky Dev process. Never launch from stable MovieMaker."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import signal
import sys

from PIL import Image

from .load_pipeline import load_pipeline
from .render_request import RenderCancelled, render
from .save_video import save_video

LANDSCAPE = (864, 480)
PORTRAIT = (480, 864)


def run_job(args, prompt, emit, *, cancel=None):
    prompt = prompt.strip()
    if not prompt or args.gpu < 0:
        raise ValueError("指示またはGPU番号が不正です。")
    destination = args.output.absolute()
    if destination.suffix.lower() != ".mp4" or not destination.parent.is_dir():
        raise ValueError("保存先には既存フォルダ内のMP4ファイルを指定してください。")
    if destination.exists():
        raise FileExistsError("既存の動画は上書きしません。")
    ffmpeg, ffprobe = args.ffmpeg.absolute(), args.ffprobe.absolute()
    if not ffmpeg.is_file() or not ffprobe.is_file():
        raise ValueError("FFmpegとFFprobeの実行ファイルが必要です。")
    size = PORTRAIT if args.portrait else LANDSCAPE
    reference = None
    if args.reference is not None:
        with Image.open(args.reference) as source:
            if (source.mode != "RGB" or getattr(source, "n_frames", 1) != 1
                    or source.width > size[0] or source.height > size[1]
                    or source.getexif().get(274, 1) != 1):
                raise ValueError("元の比率・画素を保つため、向きが標準の単一RGB画像を指定してください。")
            reference = source.copy()
    emit("loading")
    pipeline = load_pipeline(cache=args.cache, gpu_index=args.gpu, cancel=cancel)
    emit("rendering")
    result = render(
        pipeline, prompt=prompt, canvas_size=size, reference=reference,
        with_audio=not args.no_audio, cancel=cancel,
        progress=lambda step, total: emit("progress", step=step, total=total),
    )
    del pipeline
    emit("saving")
    return save_video(result, destination, ffmpeg=ffmpeg, ffprobe=ffprobe, cancel=cancel)


def main(argv=None, *, stdin=None, stdout=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ffmpeg", required=True, type=Path)
    parser.add_argument("--ffprobe", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--portrait", action="store_true")
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--cancel-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    stdin = stdin if stdin is not None else sys.stdin.buffer
    stdout = stdout if stdout is not None else sys.stdout
    phase = "input"

    def emit(event, **fields):
        nonlocal phase
        if event in {"loading", "rendering", "saving"}:
            phase = event
        print(json.dumps({"event": event, **fields}), file=stdout, flush=True)

    try:
        instruction = stdin.read(65_537)
        if len(instruction) > 65_536:
            raise ValueError("指示が長すぎます。")
        with redirect_stdout(sys.stderr):
            run_job(args, instruction.decode("utf-8"), emit,
                    cancel=args.cancel_file.exists if args.cancel_file is not None else None)
    except (KeyboardInterrupt, RenderCancelled):
        emit("cancelled")
        return 130
    except Exception:
        emit("failed", phase=phase)
        return {"input": 2, "loading": 10, "rendering": 11, "saving": 12}[phase]
    emit("complete")
    return 0


if __name__ == "__main__":
    def interrupt(_signal, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(main())
