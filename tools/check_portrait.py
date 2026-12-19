"""Render the public fixture and expose frames for review, never auto-approve quality."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image


def inspect_clip(path, size, folder):
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)
    ]))["streams"][0]
    if (info["width"],info["height"],info["avg_frame_rate"]) != (size,size,"24/1"):
        raise ValueError("Unexpected size or frame rate")
    # Include the closing transition and keep only two full frames in memory.
    sheet = Image.new("RGB",(1440,768))
    deltas = []
    eyes = []
    with subprocess.Popen(["ffmpeg","-v","error","-xerror","-i",str(path),
                           "-pix_fmt","rgb24","-f","rawvideo","-"],stdout=subprocess.PIPE) as proc:
        previous = None  # 前のコマ。最初のコマでは使わない
        for index in range(96):
            data = proc.stdout.read(size*size*3)
            frame = np.frombuffer(data,dtype=np.uint8).reshape(size,size,3)
            face = Image.fromarray(frame).crop(tuple(x*size//512 for x in (196,88,316,184)))
            sheet.paste(face.resize((120,96), Image.Resampling.LANCZOS), (index%12*120,index//12*96))
            eyes.append(np.asarray(face)[face.height*4//10:face.height*6//10].mean())
            current = frame.astype(np.int16)
            if index:
                deltas.append(float(np.abs(current-previous).mean()))
            else:
                first = current
            previous = current
        extra = proc.stdout.read()
        if extra or proc.wait():
            raise ValueError("Unexpected frame count or decode failure")
    sheet.save(folder/"faces.png")
    seam = float(np.abs(first-previous).mean())
    report = {"frames":96,"width":size,"height":size,"fps":24,
              "seam_rgb_mae":seam,"median_rgb_mae":float(np.median(deltas)),
              "max_internal_rgb_mae":max(deltas),"eye_band_range":float(np.ptp(eyes)),
              "duplicate_neighbors":deltas.count(0.)}
    print(json.dumps(report,indent=2))
    (folder/"metrics.json").write_text(json.dumps(report,indent=2))
    if max(deltas)==0 or np.ptp(eyes)<1 or seam>max(2.,3*max(deltas)):
        raise ValueError("Check for frozen frames or a discontinuity at the loop boundary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,help="Inspect an existing MP4 instead of rendering")
    parser.add_argument("--hd",action="store_true")
    parser.add_argument("--folder",type=Path,default=Path("review"))
    args = parser.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    video = args.input
    if not video:
        from moviemaker.story import portrait_take
        video = portrait_take("reference.png",[230,134,263,132],1,True,4,
                              args.folder/"fox.mp4",lambda:None,print,hd=args.hd)
    inspect_clip(video,1024 if args.hd else 512,args.folder)
