"""RIFE conversion for constant-rate, silent model outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from moviemaker.key_motion import draw


def convert(source, destination, rate, loop=False):
    stream = json.loads(subprocess.check_output(["ffprobe","-v","error","-show_streams","-of","json",str(source)]))["streams"]
    if len(stream)!=1 or stream[0]["codec_type"]!="video":
        raise ValueError("Specify a silent model clip")
    info = stream[0]
    count = round(float(info["duration"])*rate)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        subprocess.run(["ffmpeg","-v","error","-i",str(source),"-fps_mode","passthrough",
                        str(root/"src%05d.png")],check=True)
        paths = sorted(root.glob("src*.png"))
        if len(paths)<2 or count<=len(paths):
            raise ValueError("Expected a lower frame rate source with at least two frames")
        paths.append(paths[0] if loop else paths[-1])
        def progress(title,message):
            if title!="中割り" or int(message.split()[0])%60==0:
                print(title,message,flush=True)
        draw(dict(folder=folder,drawings=paths,count=count,size=(info["width"],info["height"]),video=True),progress)
        subprocess.run(["ffmpeg","-v","error","-n","-framerate",str(rate),"-i",str(root/"%04d.png"),
                        "-frames:v",str(count),"-c:v","libx264","-crf","15","-pix_fmt","yuv420p",
                        "-movflags","+faststart",str(destination)],check=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--fps",type=int,choices=[30,48,60,120],default=60)
    parser.add_argument("--loop",action="store_true")
    args = parser.parse_args()
    convert(args.source,args.destination,args.fps,args.loop)
