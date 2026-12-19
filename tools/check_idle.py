"""Render and check MovieMaker's local idle animation. Quality approval remains manual."""
from pathlib import Path
from hashlib import sha256
import argparse
import tempfile


def render(folder, engine="tha3"):
    from moviemaker.motion_plan import MotionPlan
    example = Path(__file__).resolve().parents[1]/"examples"/"idle"
    ref = example/"03-fox.png"
    plan = MotionPlan.load(example/"idle.motion.json",sha256(ref.read_bytes()).hexdigest())
    if engine=="ltx":
        from moviemaker.ai_movie import generate
        from moviemaker.instruction import Request
        from moviemaker.wan_idle import FOX
        out = folder/"idle.mp4"
        req = Request(FOX,None,10,60,str(out),size=(512,768),engine="ltx",
                      reference=str(ref),anchor=True,seed=41)
        generate(req,out,lambda:None,print)
        return out
    if engine=="wan22":
        import json
        from moviemaker.story import wan_idle_take
        from moviemaker.wan_idle import FOX,REVISION,MODEL
        (folder/"request.json").write_text(json.dumps(dict(model=MODEL,revision=REVISION,
            prompt=FOX,seed=41,seconds=4,reference_sha256=plan.source_sha256),indent=2))
        return wan_idle_take(ref,FOX,4,41,(512,768),folder/"idle.mp4",lambda:None,print)
    if engine=="breeze":
        from dataclasses import replace
        plan = replace(plan,breeze=75)
    elif engine != "tha3":
        raise ValueError(engine)
    return plan.render(ref,folder/"idle.mp4",lambda:None,print)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("review"))
    parser.add_argument("--engine",choices=("tha3","breeze","wan22","ltx"),default="tha3")
    parser.add_argument("--inspect",type=Path,help="Check an existing fox idle MP4 without rendering")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="idle-",dir=args.out))
    print(directory,flush=True)
    video = args.inspect if args.inspect else render(directory,args.engine)
    from tools.idle_metrics import inspect_idle
    inspect_idle(video,directory,args.engine)


if __name__=="__main__":
    main()
