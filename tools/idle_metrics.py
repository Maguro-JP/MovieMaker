"""Fixture-specific motion regression checks, not a general quality score."""
import json
import subprocess
import numpy as np
from PIL import Image
from pathlib import Path


# This fixture uses a locked camera. Thresholds are review triggers in RGB
# levels, never an estimate of character identity or anatomical correctness.
REGIONS = {
    "ears": ((192,22,296,88), 32),
    "face": ((205,91,286,176), 32),
    "hand": ((236,217,306,286), 36),
    "belt": ((167,222,237,298), 32),
    "sleeve": ((290,194,362,326), 36),
    "feet": ((180,670,335,761), 12),
}


class ReferenceCheck:
    def __init__(self, reference):
        if reference.size != (512,768):
            raise ValueError("Expected original 512x768 artwork")
        self.original = reference.convert("RGB")
        self.samples = {name:self.feature(self.original.crop(box))
                        for name,(box,_) in REGIONS.items()}
        self.worst = {}
        self.failures = {}

    @staticmethod
    def feature(tile):
        return np.asarray(tile.resize((24,24),Image.Resampling.BOX),dtype=np.int16)

    def add(self, frame, index):
        for name,(box,limit) in REGIONS.items():
            tile = frame.crop(box)
            score = float(np.abs(self.feature(tile)-self.samples[name]).mean())
            if name not in self.worst or score>self.worst[name][0]:
                self.worst[name] = score,index,tile
            if score>limit:
                self.failures.setdefault(name,[]).append(index)

    def save(self, folder):
        from PIL import ImageDraw,ImageOps
        canvas = Image.new("RGB",(640,54+158*len(REGIONS)),"#172330")
        label = ImageDraw.Draw(canvas)
        label.text((32,20),"AREA",fill="white")
        label.text((200,20),"ARTWORK",fill="white")
        label.text((434,20),"LARGEST CHANGE",fill="white")
        summary = {}
        for row,(name,(box,limit)) in enumerate(REGIONS.items()):
            y = 54+158*row
            score,index,tile = self.worst[name]
            color = "#ff9a81" if name in self.failures else "#cedce6"
            label.multiline_text((30,y+48),f"{name.upper()}\nFrame {index+1}\nMAE {score:.2f}",
                                 fill=color,spacing=6)
            for x,pic in ((132,self.original.crop(box)),(384,tile)):
                sample = ImageOps.contain(pic,(230,145),Image.Resampling.LANCZOS)
                canvas.paste(sample,(x+(230-sample.width)//2,y+(145-sample.height)//2))
            summary[name] = dict(peak_mae=score,peak_index=index,limit=limit,
                                 flagged_indices=self.failures.get(name,[]))
        canvas.save(folder/"reference.png")
        return summary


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
    if m.get("engine") in ("wan22","breeze"):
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
    if not {b"W512",b"H768",b"F24:1"}.issubset(header):
        raise ValueError("Expected 512x768 at 24 fps")
    with Image.open(Path(__file__).resolve().parents[1]/"examples"/"idle"/"03-fox.png") as original:
        comparison = ReferenceCheck(original)
    sheet = Image.new("RGB",(120*12,100*8))
    full = Image.new("RGB",(192*4,288*3))
    hair,tail = [],[]
    steps,eyes,feet,chest,reds = [],[],[],[],[]
    with subprocess.Popen([ffmpeg,"-v","error","-xerror","-i",str(path),"-pix_fmt","rgb24",
                           "-f","rawvideo","-"],stdout=subprocess.PIPE) as proc:
        for i in range(96):
            raw = proc.stdout.read(512*768*3)
            if len(raw)!=512*768*3:
                raise ValueError(f"Incomplete frame {i}")
            frame = np.frombuffer(raw,np.uint8).reshape(768,512,3)
            comparison.add(Image.fromarray(frame),i)
            sheet.paste(Image.fromarray(frame[82:182,186:306]),(i%12*120,i//12*100))
            if i%8==0:
                full.paste(Image.fromarray(frame).resize((192,288)),(i//8%4*192,i//32*288))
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
        if proc.stdout.read() or proc.wait():
            raise ValueError("Unexpected extra frames or decode error")
    sheet.save(folder/"faces.png")
    full.save(folder/"poses.png")
    blink = int(np.argmin(reds[10:86]))+10 if engine=="wan22" else 42
    baseline = max(1,float(np.median(reds[blink-10:blink-4])))
    report = dict(engine=engine,blink_index=blink,hair_motion=max(hair),tail_motion=max(tail),frames=96,fps=24,foot_max_mae=max(feet),eye_motion=max(eyes),
                  blink_red_ratio=min(reds[blink-3:blink+5])/baseline,
                  reopen_red_ratio=float(np.median(reds[blink+5:blink+11]))/baseline,
                  chest_motion=max(chest),step_max_mae=max(steps),
                  step_median_mae=float(np.median(steps)),seam_mae=float(np.abs(first-prev).mean()))
    report["reference"] = comparison.save(folder)
    report["flags"] = flags(report)
    report["manual_review_required"] = True
    (folder/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report)
    if report["flags"]:
        raise ValueError(report["flags"])
    return report
