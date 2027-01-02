"""Private Hunyuan Dev worker: validate renderer frames and encode the staged video."""
from contextlib import suppress
import json
import os
from pathlib import Path
import subprocess
import sys

PROFILES = {"text": (61, 15), "image": (121, 24)}
LIMIT = 256 * 1024


def read_request(stream):
    raw = stream.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("request too large")
    req = json.loads(raw)
    if not isinstance(req, dict) or req.get("mode") not in PROFILES:
        raise ValueError("invalid mode")
    prompt = req.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 12000:
        raise ValueError("prompt is required")
    for key in ("ffmpeg", "output"):
        if not isinstance(req.get(key), str) or not Path(req[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    output = Path(req["output"])
    if output.name != "output.mp4" or not output.parent.name.startswith(".movie-dev-") or os.path.lexists(output):
        raise ValueError("invalid staging output")
    if not Path(req["ffmpeg"]).is_file():
        raise FileNotFoundError("FFmpeg is missing")
    image = req.get("image")
    if req["mode"] == "image":
        if not isinstance(image, str) or not Path(image).is_absolute() or not Path(image).is_file():
            raise ValueError("image is required")
    elif image is not None:
        raise ValueError("text mode does not take an image")
    seed = req.get("seed", 0)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("invalid seed")
    return req


def encode(req, frames, *, profiles=PROFILES):
    import numpy as np
    count, fps = profiles[req["mode"]]
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.shape[0] != count or frames.shape[3] != 3:
        raise ValueError("expected complete FHWC RGB sequence")
    _, h, w, _ = frames.shape
    if not (2 <= w <= 1920 and 2 <= h <= 1920 and w % 2 == h % 2 == 0):
        raise ValueError("invalid frame size")
    if frames.dtype != np.uint8 and not np.issubdtype(frames.dtype, np.floating):
        raise ValueError("invalid RGB type")
    if req["mode"] == "text" and profiles is PROFILES and (w,h) != (832,480):
        raise ValueError("wrong text profile size")
    ff = [req["ffmpeg"], "-v","error","-n","-f","rawvideo","-pixel_format","rgb24",
          "-video_size",f"{w}x{h}","-framerate",str(fps),"-i","pipe:0","-an",
          "-c:v","libx264","-threads","2","-pix_fmt","yuv420p","-movflags","+faststart",req["output"]]
    with subprocess.Popen(ff, stdin=subprocess.PIPE) as proc:
        try:
            for frame in frames:
                if frame.dtype != np.uint8:
                    if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
                        raise ValueError("invalid RGB sample")
                    frame = np.rint(frame * 255).astype(np.uint8)
                proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("FFmpeg did not finish")
        except BaseException:
            proc.kill()
            with suppress(OSError):
                proc.stdin.close()
            proc.wait()
            raise

    return w, h


def main():
    try:
        try:
            req = read_request(sys.stdin.buffer)
        except FileNotFoundError:
            return 13
        # -I excludes the script directory; only the packaged location is added.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from hunyuan15_native_dev import render_request, RenderFailure
        try:
            frames = render_request(req)
        except RenderFailure as exc:
            return exc.code if exc.code in (10, 11, 12, 14) else 1
        try:
            size = encode(req, frames)
            if req["mode"] == "image":
                # Native renderer already requires these exact dimensions to match its canvas.
                with Path(req["output"]).with_suffix(".size.json").open("xb") as receipt:
                    receipt.write(json.dumps(size).encode("ascii"))
        except (OSError, RuntimeError):
            return 13
        except ValueError:
            return 14
        return 0
    except Exception:
        return 1


if __name__=="__main__":
    raise SystemExit(main())
