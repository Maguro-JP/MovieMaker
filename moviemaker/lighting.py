"""Optional postprocess for locked-off shots with drifting light."""
from pathlib import Path


def stabilize(folder, count, stage):
    import numpy as np
    from PIL import Image, ImageFilter
    files = [Path(folder)/f"{i:04d}.png" for i in range(count)]
    samples = []
    for path in files:
        with Image.open(path) as frame:
            size = tuple(max(1,x//8) for x in frame.size)
            low = frame.convert("RGB").resize(size,Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(1.2))
            samples.append(np.asarray(low))
    # 直した絵は、全部できてから置き換える。途中で止まっても、直した絵と元の絵が混ざらない
    made = [path.with_name(f"fixed-{path.name}") for path in files]
    base = np.median(samples,axis=0).astype(np.float32)
    for i,path in enumerate(files):
        with Image.open(path) as frame:
            change = np.clip(128 + .85*(base-samples[i]),80,176).astype(np.uint8)
            delta = np.asarray(Image.fromarray(change).resize(frame.size,Image.Resampling.BICUBIC),dtype=np.int16)-128
            corrected = np.clip(np.asarray(frame.convert("RGB")) + delta,0,255).astype(np.uint8)
        Image.fromarray(corrected).save(made[i],compress_level=2)
        if i%12==0 or i+1==count:
            stage("色のちらつき補正",f"{i+1} / {count}")
    for new, path in zip(made, files):
        new.replace(path)
