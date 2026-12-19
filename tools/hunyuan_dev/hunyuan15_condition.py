"""Fit the source into a fixed-point Hunyuan bucket without scaling it."""
from math import log
from pathlib import Path


def read_rgb(path):
    from PIL import Image
    if not isinstance(path,str) or not Path(path).is_absolute():
        raise ValueError("image mode requires an absolute local image path")
    with Image.open(path) as im:
        if "A" in im.getbands() or "transparency" in im.info:
            if im.convert("RGBA").getchannel("A").getextrema() != (255,255):
                raise ValueError("transparent images need a background before generation")
        return im.convert("RGB")


def condition(source, processor, target, *, _bucket_fn=None):
    import numpy as np
    from PIL import Image
    if _bucket_fn is None:
        from diffusers.pipelines.hunyuan_video1_5.image_processor import generate_crop_size_list as _bucket_fn
    w,h=source.size
    candidates=sorted({(bw,bh) for bw,bh in _bucket_fn(base_size=target,patch_size=processor.config.vae_scale_factor)
                       if bw>=w and bh>=h},
                      key=lambda size:(abs(log((size[0]*h)/(size[1]*w))),size[0]*size[1],size))
    arr=np.asarray(source)
    for bw,bh in candidates:
        if tuple(processor.calculate_default_height_width(height=bh,width=bw,target_size=target)) != (bh,bw):
            continue
        x,y=(bw-w)//2,(bh-h)//2
        extra=((y,bh-h-y),(x,bw-w-x),(0,0))
        canvas=Image.fromarray(np.pad(arr,extra,mode="edge"))
        # The pinned pipeline unconditionally calls resize(..., resize_mode="crop").
        # Reject candidates whose own processor changes even a single RGB sample.
        replay=processor.resize(canvas,height=bh,width=bw,resize_mode="crop")
        if replay.size==canvas.size and replay.tobytes()==canvas.tobytes():
            return canvas
    raise ValueError("this image does not fit without scaling; original pixels were not changed")
