"""Exercise local RIFE from the bundled, previously drawn full-body sheet."""
import argparse
from pathlib import Path
import tempfile
import json
import subprocess
import numpy as np
from PIL import Image

from moviemaker.sheet import split_sheet
from moviemaker.story import correct_motion


def inspect(video, folder):
    metrics = {k: [] for k in ("feet","hair","tail","eyes")}
    sheet = Image.new("RGB",(896,672))
    steps = []
    with subprocess.Popen(["ffmpeg","-v","error","-xerror","-i",str(video),"-pix_fmt","rgb24",
                           "-f","rawvideo","-"],stdout=subprocess.PIPE) as proc:
        prev = None  # 前のコマ。最初のコマ（i==0）では使わない
        for i in range(96):
            frame = np.frombuffer(proc.stdout.read(512*512*3),np.uint8).reshape(512,512,3)
            if i%8==0:
                sheet.paste(Image.fromarray(frame).resize((224,224)),(i//8%4*224,i//32*224))
            current = frame.astype(np.int16)
            if i==0:
                first = current
            else:
                steps.append(float(np.abs(current-prev).mean()))
            prev = current
            diff = np.abs(current-first)
            for name,(x,y,r,b) in {"feet":(221,454,310,506),"tail":(340,252,445,407),
                                    "hair":(116,127,206,279),"eyes":(190,62,279,110)}.items():
                metrics[name].append(float(diff[y:b,x:r].mean()))
        if proc.stdout.read() or proc.wait():
            raise ValueError("Unexpected frame count or decode error")
    sheet.save(folder/"frames.png")
    peaks = {k:max(v) for k,v in metrics.items()}
    seam = float(np.abs(first-prev).mean())
    report = dict(peak_mae=peaks,peak_index={k:int(np.argmax(v)) for k,v in metrics.items()},
                  seam_mae=seam,max_step_mae=max(steps),manual_review_required=True)
    (folder/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)
    if peaks["feet"]>2 or min(peaks[k] for k in ("eyes","hair","tail"))<2 or seam>max(steps)*1.5:
        raise ValueError("Check feet, hair, tail and loop seam")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("review"))
    parser.add_argument("--inspect",type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    folder = Path(tempfile.mkdtemp(prefix="key-idle-",dir=args.out))
    print(folder)
    video = args.inspect
    if not video:
        ref = Path(__file__).resolve().parents[1]/"examples"/"idle"/"poses.png"
        keys = split_sheet(ref,3,2,folder/"keys",True)
        video = correct_motion(keys[:3],4,"正方形 1:1",folder/"idle.mp4",True,lambda:None,print,
                               idle=dict(side="right",lag=9,lock=True))
    inspect(video,folder)
