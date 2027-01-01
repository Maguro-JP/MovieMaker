"""THA3 portrait inference. Eye coordinates are in oriented input pixels."""
import hashlib
import math
import os
import random
from pathlib import Path

CHECKSUM = "a739183e044cb6b5f103143603ed6c93d6d0dd02c4df982c380476e3892a787e"


def suggested_motion(text):
    """Only suggest controls the portrait model actually supports."""
    left, right = "左" in text, "右" in text
    center = "正面" in text or "まっすぐ" in text
    direction = 0 if left and right else 1 if left else -1 if right else 0 if center else 1
    blink = any(word in text for word in ("まばたき", "瞬き", "瞬く"))
    smile = any(word in text for word in ("微笑", "ほほえ", "笑顔", "笑う"))
    return direction, smile or not blink


def model_path():
    path = os.getenv("MOVIEMAKER_THA3")
    bundled = Path(__file__).with_name("tha3-tensorrt-fp16.onnx")
    if not path and bundled.is_file():
        path = bundled
    if not path:
        from huggingface_hub import hf_hub_download
        source = ("queuerra/tha3-onnx", "tha3-tensorrt-fp16.onnx", "c8567ef8e4e24ae81c3dfdc70813e7023038ab27")
        path = hf_hub_download(*source[:2], revision=source[2])
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != CHECKSUM:
            try:
                from key_motion import fetch_own
            except ImportError:
                from moviemaker.key_motion import fetch_own
            path = fetch_own(*source, CHECKSUM)
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("THA3 のモデルが一致しません。")
    return str(path)


def timing(t, seed):
    """シードで間合いをずらした時刻。1 周の初めと終わりは動かないので、ループはつながる。seed が None なら t のまま。"""
    if seed is None:
        return t
    rng = random.Random(seed)
    # 係数の大きさの和を 1 より小さくして、時刻が戻らないようにする
    once,twice = 1.3*rng.random()-.65, .5*rng.random()-.25
    return t + once*math.sin(2*math.pi*t)/(2*math.pi) + twice*math.sin(4*math.pi*t)/(4*math.pi)


def blinks(seed):
    """まばたきの中心の時刻の並び。シードで、1 回か 2 回と、その間合いが変わる。"""
    if seed is None:
        return (.455,)
    rng = random.Random(f"blink {seed}")
    if rng.random() < .5:
        return (.2+.6*rng.random(),)
    return .15+.25*rng.random(), .6+.25*rng.random()


def pose(t, direction, smile, seed=None):
    clock = t
    t = timing(t,seed)
    def ease(a, b, at=None):
        x = min(1, max(0, ((t if at is None else at)-a)/(b-a)))
        return x*x*x*(10+x*(6*x-15))

    gaze = ease(.08,.15) - ease(.74,.82)
    turn = ease(.12,.39) - ease(.68,.97)
    happy = ease(.31,.52) - ease(.69,.92)
    shut = ease(.405,.46) - ease(.61,.70) if smile else sum(
        ease(c-.045,c-.015,clock)-ease(c-.005,c+.045,clock) for c in blinks(seed))
    p = [0.] * 45
    if smile:
        p[8:10] = [.25*happy]*2
        p[14:16] = [shut]*2
        p[34:36] = [.85*happy]*2
        p[26] = .09*happy
        p[41] = -.16*happy
    else:
        p[12:14] = [shut]*2
    p[38] = direction*(.58*gaze-.24*turn)*(1-shut)
    p[39] = .19*(ease(.37,.55)-ease(.56,.78))
    p[40] = direction*.34*turn
    p[42] = direction*.11*(ease(.23,.52)-ease(.72,.99))
    p[44] = .34*(1-math.cos(2*math.pi*t))
    if seed is not None:  # 体の揺れの向きと大きさも変える。初めと終わりは 0 なので、資料絵の姿勢から始まって戻る
        rng = random.Random(f"sway {seed}")
        for i,size in ((40,.10),(41,.16),(42,.16),(43,.12)):
            p[i] += size*((2*rng.random()-1)*math.sin(2*math.pi*clock)+(2*rng.random()-1)*math.sin(4*math.pi*clock))
    return p


def acting_pose(t,direction,smile,settings):
    seed = settings.get("seed")
    p = pose(t,direction,smile,seed)
    t = timing(t,seed)
    strength = settings.get("strength",100)/100
    if settings.get("nod"):
        nod = math.sin(math.pi*(t-.24)/.56)**2 if .24 < t < .80 else 0.0
        p[39] = .53*nod
        p[41] = -.11*nod
        p[37] = .18*nod
    for i in range(37,45):
        p[i] = max(-1,min(1,p[i]*strength))
    return p


def prepare(path, eyes, full=False, body=False):
    import numpy as np
    from PIL import Image, ImageOps, ImageDraw
    with Image.open(path) as src:
        img = ImageOps.exif_transpose(src).convert("RGBA")
    x, y, u, v = eyes
    if not (0 <= x < u < img.width and 0 <= y < img.height and 0 <= v < img.height
            and u-x >= 8 and abs(y-v) < .35*(u-x)):
        raise ValueError("画面左、右の順で両目の中心を指定してください。")
    if max(img.size)>1536:
        w,h = img.size
        img.thumbnail((1536,1536),Image.Resampling.LANCZOS)
        x,u = x*img.width/w,u*img.width/w
        y,v = y*img.height/h,v*img.height/h
    if full:
        original = img.copy()
    if img.getextrema()[3][0] == 255:
        # Estimate simple vertical gradients. Preserve enclosed costume highlights.
        rgb = np.asarray(img, dtype='float32')[:,:,:3]
        bg = np.median(rgb[:,:6], axis=1)
        diff = np.linalg.norm(rgb-bg[:,None], axis=2)
        if np.median(diff[:,-6:]) > 28:
            raise ValueError("背景透過または無地の背景の資料絵を使ってください。")
        mask = Image.fromarray((diff < 44).astype('uint8'))
        padded = ImageOps.expand(mask, 1, fill=1)
        ImageDraw.floodfill(padded, (0,0), 2)
        outside = np.asarray(padded)[1:-1,1:-1] == 2
        # Pale fur needs a softer matte than the higher contrast hair around the face.
        alpha = ((diff-7)*13 if body else (diff-18)*10).clip(0,255)
        img.putalpha(Image.fromarray(np.where(outside,alpha,255).astype("uint8")))
    step = (u-x)/40
    if body:
        step = max(step,(img.height*.81-(y+v)/2)/320,
                   max((x+u)/2,img.width-(x+u)/2)/248)
    if not body and (y+v)/2 + 375*step > img.height:
        raise ValueError("胸から下まで入る資料絵を使ってください。")
    crop = img.transform((512,512), Image.Transform.AFFINE,
                         (step,0,(x+u)/2-256*step,0,step,(y+v)/2-137*step),
                         Image.Resampling.BICUBIC)
    a = np.asarray(crop, dtype='float32')/255
    rgb = a[:,:,:3]
    rgb[a[:,:,3]==0] = 0
    rgb[:] = np.where(rgb<=.04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    tensor = (a*2-1).transpose(2,0,1)[None]
    if not full:
        return tensor
    # Map the model window back into the original framing. Fade out above the
    # fixed lower body, keeping the feet and the ground shadow pixel-stable.
    left, top = (x+u)/2-256*step, (y+v)/2-137*step
    if original.getextrema()[3][0] < 255:
        base = Image.new("RGB",img.size,"#192f42")
        base.paste(original,mask=original.getchannel("A"))
        back = Image.new("RGB",img.size,"#192f42")
    else:
        base = original.convert("RGB")
        back = Image.fromarray(bg.astype("uint8")[:,None,:]).resize(img.size)
    yy,xx = np.ogrid[:img.height,:img.width]
    edge = np.minimum.reduce([np.broadcast_to(z, (img.height,img.width)) for z in (
        (xx-left)/step,512-(xx-left)/step,(yy-top)/step, (485-(yy-top)/step)*.18)])
    blend = Image.fromarray((255*(edge/16).clip(0,1)).astype("uint8"))
    if body:
        # Use the wide pass only for loose material beyond the torso. Keep the
        # high-resolution face, hands and planted feet from the primary pass.
        def ease(q):
            q = np.clip(q,0,1)
            return q*q*(3-2*q)
        margin = 2.85-.85*ease((yy/img.height-.48)/.13)
        spread = ease((np.abs(xx-(x+u)/2)/(u-x)-margin)/1.3)
        vertical = ease((yy-(y+v)/2)/(3*(u-x)))*ease((.88-yy/img.height)/.13)
        blend = Image.fromarray(np.rint(np.asarray(blend)*spread*vertical).astype("uint8"))
    def composite(layer,under=None):
        mapped = layer.transform(img.size, Image.Transform.AFFINE,
            (1/step,0,-left/step,0,1/step,-top/step),Image.Resampling.BICUBIC)
        scene = back.copy()
        scene.paste(mapped,mask=mapped.getchannel("A"))
        return Image.composite(scene,base if under is None else under,blend)
    return tensor,composite


def secondary_pose(t,strength,seed=None):
    # Body controls of the wide inference pass are offset from the face.
    phase = 2*math.pi*timing(t,seed)
    phase -= .65*math.sin(phase)
    scale = strength/100
    p = [0.]*45
    p[42] = scale*.52*math.sin(phase-.45)
    p[43] = scale*.36*math.sin(phase-.9)
    p[44] = .28*(1-math.cos(phase))
    return p


def draw(config, stage):
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    eyes, direction, smile = config["portrait"]
    settings = config.get("acting",{})
    full = settings.get("full",False)
    breeze = settings.get("breeze",0)
    if breeze:
        if not full or not 0<=breeze<=100:
            raise ValueError("風の強さと構図を確認してください。")
        wide,overlay = prepare(config["reference"],eyes,True,body=True)
    if full:
        a,composite = prepare(config["reference"],eyes,True)
    else:
        a = prepare(config["reference"], eyes)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 2
    session = ort.InferenceSession(model_path(), sess_options=opt, providers=["CPUExecutionProvider"])
    count = config["count"]
    enhance = anime_detail() if config["size"][0] == 1024 else None
    y,x = np.mgrid[:512,:512]
    glow = np.exp(-((x-210)**2+(y-150)**2)/85000)
    bg = Image.fromarray(([13,24,42]+glow[:,:,None]*[47,76,72]).astype('uint8'))
    def infer(tensor,params):
        p = np.array([params],dtype="float32")
        out = session.run(None, {"image":tensor,"pose":p})[0]
        if not np.isfinite(out).all():
            raise RuntimeError("THA3 の出力に無効な画素があります。")
        rgba = (out[0].transpose(1,2,0)*.5+.5).clip(0,1)
        rgb = rgba[:,:,:3]
        rgb[:] = np.where(rgb<=.0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)
        return Image.fromarray(np.rint(rgba*255).astype("uint8"))

    for i in range(count):
        t = i/count
        layer = infer(a,acting_pose(t,direction,smile,settings))
        if full:
            frame = composite(layer)
            if breeze:
                frame = overlay(infer(wide,secondary_pose(t,breeze,settings.get("seed"))),frame)
            frame = frame.resize(tuple(config["size"]),Image.Resampling.LANCZOS)
        else:
            frame = bg.copy()
            frame.paste(layer, mask=layer.getchannel("A"))
        if enhance:
            frame = enhance(frame)
        frame.save(Path(config["folder"])/f"{i:04d}.png", compress_level=1)
        stage("THA3", f"{i+1} / {count} 枚")


# Real-ESRGAN の小さい超解像モデル（4 倍）。名前、畳み込みの層の数、照合の値。
# anime は輪郭の線、general は質感のある絵（風景、写真風）に向く。
SR_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
SR_MODELS = {"anime": ("realesr-animevideov3.pth", 17, "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d"),
             "general": ("realesr-general-x4v3.pth", 33, "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292")}

SR_BYTES = 4_885_111  # general の大きさ。画面に出す取得量に使う
SR_HASH = SR_MODELS["anime"][2]

SR_SECONDS = 60


def _hold(part):
    """続きを書くファイルを開き、取り終わるまで開いたままにする。

    Windows の名前の変更は、ファイルを開いてから行われる。2 つの作成が同時に残りを引き取ると、両方が成功し、後の方へ移る。
    開いておけば移されない。移される途中は開けないので、移り終わるのを待ち、空のファイルから取る。
    """
    import time
    for wait in (.05, .1, .2, .4, .8, 1.6):
        try:
            return part.open("ab")
        except PermissionError:
            time.sleep(wait)
    return part.open("ab")


def _fetch(url, path, digest, seconds=None):
    """超解像モデルを取得する。seconds を渡すと、その秒数で打ち切る（遅い回線で作成を止めたままにしないため）。

    途中まで届いた分は path + ".part" に残し、次の作成で続きから取る。"""
    import time
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen
    left = path.with_name(path.name + ".part")
    # 2 つの作成が同時に取っても混ざらないよう、書くファイルはプロセスごとに分ける。残りは、先に名前を変えた方だけが使う。
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        os.replace(left, part)
    except OSError:
        pass
    try:
        deadline = time.monotonic() + seconds if seconds else None
        try:
            with _hold(part) as out:
                have = out.tell()
                with urlopen(Request(url, headers={"Range": f"bytes={have}-"} if have else {}), timeout=15) as response:
                    if response.status != 206:
                        have = 0  # 続きからの取得に応じない配布元からは、始めから取り直す
                        out.truncate(0)
                    total = have + int(response.headers.get("Content-Length") or 0)
                    while block := response.read1(1 << 16):
                        out.write(block)
                        if deadline and time.monotonic() > deadline:
                            raise TimeoutError("超解像モデルの取得に時間がかかりすぎています。")
            if part.stat().st_size < total:
                raise ConnectionError("超解像モデルの取得が途中で切れました。")
        except HTTPError as exc:
            # 416 は、残りが無いという返事。中身は下の照合で確かめる。
            if exc.code != 416 or not have:
                raise
        if hashlib.sha256(part.read_bytes()).hexdigest() != digest:
            # 長さが足りているのに合わない物は、続きを取っても直らないので捨てる。
            part.unlink()
            raise ValueError("超解像モデルが一致しません。")
        try:
            os.replace(part, path)
        except PermissionError:
            # Windows では、もう片方の作成が先に置いて読んでいる間は置き換えられない。中身は呼び出し元が照合する。
            if not path.exists():
                raise
            part.unlink()
    finally:
        if part.is_file():
            if part.stat().st_size:
                os.replace(part, left)
            else:
                part.unlink()


def enlarger(kind, threads=2):
    """超解像モデルを用意し、絵を指定の寸法へ拡大する関数を返す。モデルが手元に無ければ取得する。"""
    import torch
    from torch import nn
    import numpy as np
    from PIL import Image
    name, depth, digest = SR_MODELS[kind]
    path = Path(__file__).with_name(name)
    given = os.environ.get("MOVIEMAKER_SHARPEN") if kind == "general" else ""  # アプリに同梱した物（bundled_models）
    if given and Path(given).is_file():
        path = Path(given)
    def intact():
        return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest

    if not path.exists():
        path = Path(torch.hub.get_dir()) / "checkpoints" / name
        # 壊れたファイルが残っていると、つながっていてもずっと使えない。照合が合わなければ取り直す。
        if not intact():
            path.parent.mkdir(parents=True, exist_ok=True)
            # 立ち絵の仕上げには代わりの拡大が無いので、届くまで待つ。
            _fetch(SR_URL+name, path, digest, SR_SECONDS if kind == "general" else None)
    if not intact():
        raise ValueError("超解像モデルが一致しません。")
    torch.set_num_threads(threads)
    layers = []
    for i in range(depth):
        layers.extend([nn.Conv2d(64 if i else 3,64,3,padding=1),nn.PReLU(64)])
    layers.append(nn.Conv2d(64,48,3,padding=1))
    model = nn.Sequential(*layers).eval()
    weights = torch.load(path,map_location="cpu",weights_only=True)["params"]
    model.load_state_dict({k.removeprefix("body."):v for k,v in weights.items()})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device, memory_format=torch.channels_last)

    @torch.inference_mode()
    def enlarge(frame, size):
        x = torch.from_numpy(np.array(frame)).to(device).float().permute(2,0,1)[None]/255
        result = nn.functional.pixel_shuffle(model(x),4) + nn.functional.interpolate(x,scale_factor=4)
        rgb = (result[0].clamp(0,1)*255).round().byte().permute(1,2,0).cpu().numpy()
        return Image.fromarray(rgb).resize(tuple(size),Image.Resampling.LANCZOS)
    return enlarge


def anime_detail():
    enlarge = enlarger("anime")
    return lambda frame: enlarge(frame, (1024,1024))
