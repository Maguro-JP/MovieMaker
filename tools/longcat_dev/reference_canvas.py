"""Reference preparation for LongCat Dev; no resizing or inference."""
from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class PreparedReference:
    image: Image.Image
    source_box: tuple[int, int, int, int]


def pad_reference(image, *, bucket_config, condition_shape):
    """Pad to a supported fixed point so the upstream shape chooser won't resize it."""
    if image.mode != "RGB" or min(image.size) <= 0:
        raise ValueError("LongCat Dev needs a nonempty RGB reference image")
    w, h = image.size
    fits = {tuple(row[0]) for row in bucket_config.values()
            if row[0][1] >= w and row[0][0] >= h}
    def rank(d):
        a, b = d[0] * w, d[1] * h
        return (max(a, b) / min(a, b), d[0] * d[1], d)

    for out_h, out_w in sorted(fits, key=rank):
        padded = Image.new("RGB", (out_w, out_h))
        if tuple(condition_shape(padded)) != (out_h, out_w):
            continue
        x, y = (out_w - w) // 2, (out_h - h) // 2
        padded.paste(image, (x, y))
        return PreparedReference(padded, (x, y, x + w, y + h))
    raise ValueError("No LongCat canvas fits the original pixels without resizing")


def for_pipeline(image, pipeline, resolution):
    from longcat_video.utils.bukcet_config import get_bucket_config

    scale = pipeline.vae_scale_factor_spatial * 2
    if pipeline.dit.cp_split_hw is not None:
        scale *= max(pipeline.dit.cp_split_hw)
    return pad_reference(
        image,
        bucket_config=get_bucket_config(resolution, scale_factor_spatial=scale),
        condition_shape=lambda padded: pipeline.get_condition_shape(
            padded, resolution, scale_factor_spatial=scale),
    )
