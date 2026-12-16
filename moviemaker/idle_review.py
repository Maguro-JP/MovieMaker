"""Compare the locked camera AtelIer sample against the source artwork."""
from hashlib import sha256
from pathlib import Path
import numpy as np
from PIL import Image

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



def sample_check(config):
    if not config.get("anchor") or not config.get("reference"):
        return None
    path = Path(config["reference"])
    if sha256(path.read_bytes()).hexdigest() != "5908314f0a9da45e4e9bf7463c90ee0b49bca4023530c22fd9e89ac6f23bf119":
        return None
    with Image.open(path) as ref:
        return ReferenceCheck(ref)


def warning(review, fps):
    labels = dict(ears="耳", face="顔", hand="手", belt="帯", sleeve="袖", feet="足元")
    parts = []
    for name in review.failures:
        _, index, _ = review.worst[name]
        parts.append(f"{labels[name]} {index/fps:.2f}秒")
    if parts:
        return "要確認　元絵との差が大きい箇所（各部の最大差）\n" + "、".join(parts)
    return ""
