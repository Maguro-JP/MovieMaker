"""Prepare local image-to-video requests from the active illustration."""
from pathlib import Path
from hashlib import sha256
from dataclasses import replace
import re
from .instruction import Request
from .motion_plan import MotionPlan
from .chat_commands import acting,describe


def sample():
    return Path(__file__).resolve().parents[1]/"examples"/"idle"/"03-fox.png"


def output_fps(text, default=60):
    rates = re.findall(r"(\d+(?:\.\d+)?)\s*(?:fps|コマ毎秒)",text,re.I)
    if not rates:
        return default
    rate = float(rates[-1])
    if rate not in (24,30,48,60,120):
        raise ValueError("出力は24、30、48、60、120 fpsから指定してください。")
    return int(rate)


def request(reference,text,output,previous=None,wan=False,*,engine=None,model_path="",seed=41,fps=60,stabilize=False):
    reference = Path(reference)
    if not reference.is_file():
        raise ValueError("資料絵を選び直してください。")
    engine = engine or ("wan22" if wan else "portrait")
    if engine in ("wan22","ltx","vace"):
        from PySide6.QtGui import QImageReader
        reader = QImageReader(str(reference))
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            raise ValueError("資料絵を読めません。")
        size = min(((512,768),(768,512),(640,640)),key=lambda s:abs(s[0]/s[1]-image.width()/image.height()))
        if engine == "ltx":
            from .ltx_input import reference_size
            size = reference_size(image.width(), image.height())
        n = re.search(r"(\d+(?:\.\d+)?)\s*秒",text)
        if n and "." in n[1]:
            raise ValueError("秒数は整数で指定してください。")
        seconds = int(n[1]) if n else 4
        limit = 10 if engine=="ltx" else 5
        if not 1<=seconds<=limit:
            raise ValueError(f"この方式は1〜{limit}秒で指定してください。")
        anchor = bool(re.search(r"待機|元の姿勢に戻|\bidle\b", text, re.I))
        return Request(text,None,seconds,output_fps(text,fps),str(output),stabilize=stabilize,size=size,anchor=anchor,engine=engine,reference=str(reference),model_path=model_path,seed=seed)
    if re.search("歩[くきい]|走[るりっ]|踊|ジャンプ|飛び|振り向|手を振|回転|ダンス|立ち上が",text):
        raise ValueError("待機モデルではその全身動作を生成できません。Wan 2.2 を選んでください。")
    digest = sha256(reference.read_bytes()).hexdigest()
    config = Path(previous).with_suffix(".motion.json") if previous else sample().with_name("idle.motion.json")
    if not previous and digest!=sha256(sample().read_bytes()).hexdigest():
        return None
    plan = MotionPlan.load(config,digest)
    if not previous:
        plan = replace(plan,breeze=45)
    from .chat import normalized
    prompt = normalized(text)
    if re.search(r"\d+\.\d+秒",prompt):
        raise ValueError("秒数は整数で指定してください。")
    try:
        plan = acting(plan,prompt)
    except ValueError:
        if not re.fullmatch(r"(?:待機(?:モーション|アニメ)?|動画|再生成|別案)(?:を?作って|を?作成)?",prompt):
            raise
    return Request(text+"  "+describe(plan),None,plan.seconds,24,str(output),
                   engine="portrait",reference=str(reference),plan=plan)
