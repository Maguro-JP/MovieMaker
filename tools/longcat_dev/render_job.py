"""Join LongCat Dev inference methods to the guarded input/output boundaries."""
from pathlib import Path

import numpy as np

from .reference_canvas import for_pipeline
from .video_output import ExportCancelled, save_model_frames


def render(pipeline, *, prompt, destination, reference=None, num_frames=93,
           num_inference_steps=50, resolution="480p", generator=None, cancel=None):
    """Use one already-loaded upstream pipeline, without a fake-motion fallback.

    Runtime creation and platform/GPU acceptance are deliberately separate.
    """
    target = Path(destination)
    if target.suffix.lower() != ".mp4":
        raise ValueError("Select a .mp4 destination")
    if target.exists():
        raise FileExistsError(target)
    if not target.parent.is_dir():
        raise ValueError("Select an existing output directory")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Enter a video instruction")
    if type(num_inference_steps) is not int or num_inference_steps < 1:
        raise ValueError("LongCat needs a positive step count")
    stride = pipeline.vae_scale_factor_temporal
    if type(num_frames) is not int or num_frames < 2 or (num_frames - 1) % stride:
        raise ValueError(f"LongCat frame count must be at least two and fit 1 + k×{stride}")
    if resolution not in ("480p", "720p"):
        raise ValueError("Select the 480p or 720p output profile")

    def check_cancel():
        if cancel is not None and cancel():
            raise ExportCancelled("LongCat render cancelled")

    check_cancel()
    args = dict(prompt=prompt.strip(), num_frames=num_frames,
                num_inference_steps=num_inference_steps, generator=generator,
                output_type="np")
    if reference is None:
        width, height = (832, 480) if resolution == "480p" else (1280, 720)
        batch = pipeline.generate_t2v(width=width, height=height, **args)
    else:
        prepared = for_pipeline(reference, pipeline, resolution)
        width, height = prepared.image.size
        check_cancel()
        batch = pipeline.generate_i2v(image=prepared.image, resolution=resolution, **args)
    check_cancel()
    if not isinstance(batch, np.ndarray) or batch.shape != (1, num_frames, height, width, 3):
        raise ValueError("LongCat result did not match the requested frame count and dimensions")
    return save_model_frames(batch[0], target, cancel=cancel)
