"""Fixture-specific motion regression checks, not a general quality score."""
import json
import subprocess
import numpy as np
from PIL import Image
from pathlib import Path


from moviemaker.idle_review import REGIONS, ReferenceCheck


def flags(m):
    failures = []
    if m["foot_max_mae"]>1:
        failures.append("feet moved")
    if m["eye_motion"]<3 or m["blink_red_ratio"]>.75 or m["reopen_red_ratio"]<.70:
        failures.append("check blink and reopening")
    if m["chest_motion"]<.5:
        failures.append("upper body is static")
    if m["seam_mae"]>max(.05,m["step_max_mae"]*1.5):
        failures.append("loop seam")
    if m["step_max_mae"]>max(3,m["step_median_mae"]*12):
        failures.append("abrupt jump")
    if m.get("engine") in ("wan22","breeze","ltx"):
        if m["tail_motion"]<1 or m["hair_motion"]<1:
            failures.append("check hair and tail motion")
    for name,result in m.get("reference",{}).items():
        if result["flagged_indices"]:
            failures.append(f"reference mismatch: {name}")
    return failures


def inspect_idle(path,folder,engine="tha3"):
    from moviemaker.pipeline import find_ffmpeg
    ffmpeg = find_ffmpeg()
    # Check dimensions and source rate via a YUV4MPEG header, including on
    # Windows installations which ship ffmpeg but no separate ffprobe.
    header = subprocess.check_output([
        ffmpeg,"-v","error","-i",str(path),"-frames:v","1","-pix_fmt","yuv420p",
        "-f","yuv4mpegpipe","-"
    ]).split(b"\n",1)[0].split()
    fps = 60 if engine=="ltx" and b"F60:1" in header else 24
    count = fps * (10 if engine=="ltx" else 4)
    small = engine=="ltx" and {b"W384",b"H576"}.issubset(header)
    if f"F{fps}:1".encode() not in header or not (small or {b"W512",b"H768"}.issubset(header)):
        raise ValueError("Unexpected resolution or frame rate for idle test")
    with Image.open(Path(__file__).resolve().parents[1]/"examples"/"idle"/"03-fox.png") as original:
        comparison = ReferenceCheck(original)
    sheet = Image.new("RGB",(120*12,100*(count//12)))
    interval = fps//3
    full = Image.new("RGB",(192*4,288*((count+4*interval-1)//(4*interval))))
    hair,tail = [],[]
    steps,eyes,feet,chest,reds = [],[],[],[],[]
    with subprocess.Popen([ffmpeg,"-v","error","-xerror","-i",str(path),"-vf","scale=512:768","-pix_fmt","rgb24",
                           "-f","rawvideo","-"],stdout=subprocess.PIPE) as proc:
        prev = None  # 前のコマ。最初のコマ（i==0）では使わない
        for i in range(count):
            raw = proc.stdout.read(512*768*3)
            if len(raw)!=512*768*3:
                raise ValueError(f"Incomplete frame {i}")
            frame = np.frombuffer(raw,np.uint8).reshape(768,512,3)
            comparison.add(Image.fromarray(frame),i)
            sheet.paste(Image.fromarray(frame[82:182,186:306]),(i%12*120,i//12*100))
            if i%interval==0:
                full.paste(Image.fromarray(frame).resize((192,288)),(i//interval%4*192,i//(4*interval)*288))
            current = frame.astype(np.int16)
            if i==0:
                first = current
            else:
                steps.append(float(np.abs(current-prev).mean()))
            prev = current
            diff = np.abs(current-first)
            hair.append(float(diff[160:310,345:425].mean()))
            tail.append(float(diff[440:597,372:487].mean()))
            feet.append(float(diff[665:760,175:340].mean()))
            eyes.append(float(diff[119:147,213:281].mean()))
            chest.append(float(diff[210:315,160:346].mean()))
            eye = current[124:144,216:278]
            reds.append(int(((eye[:,:,0]-eye[:,:,1]>45)&(eye[:,:,1]<95)).sum()))
        if proc.stdout.read(1) or proc.wait():
            raise ValueError("Unexpected extra frames or decode error")
    sheet.save(folder/"faces.png")
    full.save(folder/"poses.png")
    blink = int(np.argmin(reds[10:count-10]))+10 if engine in ("wan22","ltx") else 42
    baseline = max(1,float(np.median(reds[blink-10:blink-4])))
    report = dict(engine=engine,blink_index=blink,hair_motion=max(hair),tail_motion=max(tail),frames=count,fps=fps,foot_max_mae=max(feet),eye_motion=max(eyes),
                  blink_red_ratio=min(reds[blink-3:blink+5])/baseline,
                  reopen_red_ratio=float(np.median(reds[blink+5:blink+11]))/baseline,
                  chest_motion=max(chest),step_max_mae=max(steps),
                  step_median_mae=float(np.median(steps)),seam_mae=float(np.abs(first-prev).mean()))
    report["reference"] = comparison.save(folder)
    report["flags"] = flags(report)
    report["manual_review_required"] = True
    (folder/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report["flags"])
    if report["flags"]:
        raise ValueError(report["flags"])
    return report
