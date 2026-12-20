"""LongCat Dev output bridge for one float RGB video; no model invocation."""
from pathlib import Path

import numpy as np

from moviemaker.atomic_output import atomic_output, publish_new_file
from moviemaker.frames import Frame
from moviemaker.media_check import require_decodable_video
from moviemaker.pipeline import _open_sink


class ExportCancelled(RuntimeError):
    pass


def save_model_frames(frames, destination, *, fps=15, cancel=None):
    """Save an F×H×W×3 float [0, 1] tensor from the NumPy pipeline output."""
    if (not isinstance(frames, np.ndarray) or frames.ndim != 4
            or frames.shape[0] < 1 or frames.shape[3] != 3
            or not np.issubdtype(frames.dtype, np.floating)):
        raise ValueError("LongCat output must contain float RGB video frames")
    _, h, w, _ = frames.shape
    if h < 2 or w < 2 or h % 2 or w % 2:
        raise ValueError("H.264 output needs even frame dimensions; no resize is applied")
    if type(fps) is not int or not 1 <= fps <= 120:
        raise ValueError("Invalid frame rate")
    destination = Path(destination)
    if destination.suffix.lower() != ".mp4":
        raise ValueError("Select a .mp4 destination")
    if destination.exists():
        raise FileExistsError(destination)

    def check_cancel():
        if cancel is not None and cancel():
            raise ExportCancelled("LongCat export cancelled")

    def write(tmp):
        check_cancel()
        sink = _open_sink(tmp, w, h, fps)
        try:
            for frame in frames:
                check_cancel()
                if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
                    raise ValueError("LongCat RGB pixels must be finite and within [0, 1]")
                b = np.rint(frame * 255).astype(np.uint8).tobytes()
                sink.write([Frame(w, h, b)])
        except BaseException:
            sink.abort()
            raise
        sink.close()
        check_cancel()
        require_decodable_video(tmp)

    def publish(tmp, path):
        check_cancel()
        publish_new_file(tmp, path)

    atomic_output(destination, write, ".mp4", publish=publish)
    return destination
