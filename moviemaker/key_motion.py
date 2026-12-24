"""RIFE 4.22 lite interpolation worker for a sequence of approved drawings."""
from pathlib import Path
import hashlib
import os
import ssl
import time

REPO = "square-zero-labs/rife-onnx"
REVISION = "3e37ca8a1cece12c13111d66533f11d569d231a7"
CHECKSUM = "a87479275b07bd529fcfcd3b7229f4b0504e1ea8b56b68698c00e44e82b56e1b"
BUILT = "f2a99315329f1fe05ceb66aaac579cd60e8087190fb1db228b584fdcc7641dcb"  # 同梱の物（bundled_models）。同じ計算をする
SIZE = 19_553_943
FILE = "rife422lite_fp32.onnx"
# 配布元に届くかを確かめる時間の上限（秒）。届かない PC で、作画の前に長く待たせないための値。
PROBE_SECONDS = 5
# 配布元が一時的な不調（500 番台）を返したときと、接続を途中で切られたときに、問い合わせ直すまで待つ時間（秒）。
RETRY_PAUSE = 1


def download_seconds():
    """取得の部品が、配布元の最初の返事を待つ上限（秒）。設定（HF_HUB_ETAG_TIMEOUT）があれば、それに従う。"""
    try:
        from huggingface_hub import constants
        return constants.HF_HUB_ETAG_TIMEOUT
    except (ImportError, AttributeError):
        return 10


def was_cut(exc):
    """つながったあとで接続を切られた失敗か。取得の部品は切断を別の例外で包むので、原因の連鎖をたどる。

    断られた・名前を引けない・返事が無い失敗は含めない。届かない PC で問い合わせ直しても、待つ時間が延びるだけのため。
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, ssl.SSLEOFError)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def reach_source(seconds=PROBE_SECONDS):
    """配布元に届くかを、時間を区切って確かめる。届かなければ ConnectionError を出す。

    取得の部品は、届かない配布元に 20 秒あまり問い合わせを繰り返す。先に届くことを確かめておけば、
    届かない PC では短く切り上げられ、遅いが届く回線での取得は途中で打ち切らずに済む。
    問い合わせは 1 回。配布元の一時的な不調（500 番台）と、接続を途中で切られたときだけ、少し待ってもう 1 回問い合わせる。
    """
    try:
        from huggingface_hub import get_session, hf_hub_url
    except ImportError:
        return  # 問い合わせの部品が無い版では、取得の部品の判断に任せる
    import threading
    def ask(answer):
        try:
            answer.append(get_session().head(hf_hub_url(REPO, FILE, revision=REVISION),
                                             timeout=seconds).status_code)
        except Exception as exc:
            answer.append(exc)
    for last in (False, True):
        answer = []
        # 名前を引く処理は timeout で切れないことがあるため、別のスレッドで問い合わせ、待つ時間をこちらで区切る。
        asker = threading.Thread(target=ask, args=(answer,), daemon=True)
        asker.start()
        asker.join(seconds)
        result = answer[0] if answer else None
        busy = isinstance(result, int) and result >= 500
        if last or not (busy or isinstance(result, Exception) and was_cut(result)):
            break
        time.sleep(RETRY_PAUSE)
    if result is None or isinstance(result, OSError) or busy:
        raise ConnectionError("補間モデルの配布元に届きません。") from (result if isinstance(result, OSError) else None)


def intact(path, checksum):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() == checksum


def fetch_own(repo, name, revision, checksum, reach=lambda: None):
    """共有の置き場の物が壊れているときに、その物には触れず、アプリの置き場の物を使う。無いか壊れていれば取得する。

    reach は、取得の前に、配布元に届くかを確かめる関数。"""
    from huggingface_hub import hf_hub_download
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    folder = str(Path(os.environ.get("HF_HUB_CACHE") or Path(home) / "hub") / "moviemaker-video" / "hub")
    try:
        path = hf_hub_download(repo, name, revision=revision, cache_dir=folder, local_files_only=True)
        if intact(path, checksum):
            return path
    except (OSError, ValueError):
        pass  # まだ取得していないか、読めない。下で取得する
    reach()
    return hf_hub_download(repo, name, revision=revision, cache_dir=folder, force_download=True)


def model_path(patient=False):
    """補間モデルの場所。patient は、取得できないと作成が止まる呼び方で、取得の部品と同じ長さまで返事を待つ。"""
    path = os.getenv("MOVIEMAKER_RIFE")
    if not path:
        from huggingface_hub import hf_hub_download
        try:
            # 取得済みの物があれば、配布元に問い合わせずに使う。
            path = hf_hub_download(REPO, FILE, revision=REVISION, local_files_only=True)
        except Exception:
            reach_source(download_seconds() if patient else PROBE_SECONDS)
            path = hf_hub_download(REPO, FILE, revision=REVISION)
        if not intact(path, CHECKSUM):
            try:
                path = fetch_own(REPO, FILE, REVISION, CHECKSUM,
                                 lambda: reach_source(download_seconds() if patient else PROBE_SECONDS))
            except Exception as exc:  # 原因をつなぐので、つながらない PC では、補間なしの作り方に進める
                raise ValueError("取得済みの RIFE 4.22 Lite のモデルが公式の物と一致しません。取得し直すこともできませんでした。") from exc
    if not intact(path, CHECKSUM) and not intact(path, BUILT):
        raise ValueError("RIFE 4.22 Lite のモデルが一致しません。")
    return str(path)


def video_timing(count, keys):
    """Source includes one endpoint. Output ends just before that endpoint."""
    if count < 1 or keys < 2:
        raise ValueError("動画補間に必要なフレームが不足しています。")
    for i in range(count):
        j, remainder = divmod(i * (keys - 1), count)
        yield j, remainder / count


def timing(count, keys, loop):
    """Ease the complete gesture without pausing at every key."""
    from math import cos, pi
    if not 2 <= keys <= 48 or count < keys:
        raise ValueError("原画は2〜48枚、動画の総フレーム数以下で指定してください。")
    for i in range(count):
        phase = i/(count-1)
        if loop:
            # Let the expression settle before returning to the resting pose.
            peak = count * .55
            phase = i/peak if i <= peak else (count-i)/(count-peak)
        pos = (1-cos(pi*phase))*.5*(keys-1)
        j = min(int(pos), keys-2)
        yield j, pos-j


def idle_sequence(render, count, width, height, settings, stage):
    """Sample the model's trajectory with independent phase for loose material."""
    import numpy as np
    from math import cos,pi
    half = count//2
    lag = settings["lag"]/count
    if not 0 <= lag <= .25 or settings["side"] not in ("left","right"):
        raise ValueError("遅れと方向を確認してください。")
    y,x = np.ogrid[:height,:width]
    x = x/width if settings["side"]=="right" else 1-x/width
    def ease(t):
        u = np.clip(t,0,1)
        return u*u*(3-2*u)
    # Fade the offset in beyond the torso, keeping the head on its own clock.
    region = ease((x-.565)/.115)*ease((y/height-.28)/.20)
    lock = ease((y/height-.81)/.08)
    original = render(0,0)
    samples = [original]
    for i in range(1,half+1):
        phase = i/half
        # Spend most of the cycle between the two open-eye poses.
        pos = .5*(1-cos(pi*phase)) + ease((phase-.64)/.36)
        j = min(1,int(pos))
        samples.append(render(j,float(pos-j)))
        stage("待機の中割り",f"{i} / {half}")
    for i in range(count):
        # Adjacent regions use continuous time to avoid a double silhouette.
        phase = i/count - region*lag
        index = (1-np.abs(2*(phase%1)-1))*half
        low = index.astype(np.int32)
        frame = np.empty_like(original,dtype=np.float32)
        for k in range(int(low.min()),int(low.max())+1):
            mask = low==k
            f = (index[mask]-k)[:,None]
            frame[mask] = samples[k][mask]*(1-f)+samples[min(k+1,half)][mask]*f
        if settings["lock"]:
            frame = frame*(1-lock[:,:,None])+original*lock[:,:,None]
        yield np.rint(frame).astype("uint8")


def same_shape(box, size):
    """枠 box を、中央をそろえたまま、size と同じ縦横の比まで狭める。比の違う枠を size に広げると、人や円がつぶれる。"""
    left, top, right, bottom = box
    width, height = right-left, bottom-top
    scale = min(width/size[0], height/size[1])
    across, down = (width-size[0]*scale)/2, (height-size[1]*scale)/2
    # 比が合っているときの計算の誤差では、枠を動かさない。
    if max(across, down) < 1e-6:
        return box
    return left+across, top+down, right-across, bottom-down


def draw(config, stage):
    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps

    paths = config["drawings"]
    count = config["count"]
    w,h = config["size"]
    # output があるときは、size の寸法で補間してから、1 枚ずつ output の寸法へ拡大して書く。
    output = tuple(config["output"]) if config.get("output") else None
    width,height = ((x+63)//64*64 for x in (w,h))
    stage("原画", "RIFE 4.22 Lite を準備中")
    opts = ort.SessionOptions()
    # 補間は動画の作成時間の多くを占める。画面の操作のために 1 つ残して、CPU のコアを使う。
    opts.intra_op_num_threads = max(2, min(8, (os.cpu_count() or 4)-1))
    session = ort.InferenceSession(model_path(), sess_options=opts, providers=["CPUExecutionProvider"])
    x,y = np.meshgrid(np.linspace(-1,1,width,dtype=np.float32),np.linspace(-1,1,height,dtype=np.float32))
    fixed = {"tenFlow_div":np.array([(width-1)/2,(height-1)/2],dtype=np.float32),
             "backwarp_tenGrid":np.stack((x,y))[None]}

    def read(path):
        with Image.open(path, formats=["PNG","JPEG","WEBP"]) as src:
            rgba = ImageOps.exif_transpose(src).convert("RGBA")
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba,mask=rgba.getchannel('A'))
            pic = ImageOps.pad(rgb,(w,h),method=Image.Resampling.LANCZOS,color="black")
            pix = np.pad(np.asarray(pic),((0,height-h),(0,width-w),(0,0)),mode="edge")
            return np.ascontiguousarray(pix.transpose(2,0,1)[None],dtype=np.float32)/255

    cache = {}
    def render(j,t):
        nonlocal cache
        cache = {k:cache[k] if k in cache else read(paths[k]) for k in (j,j+1)}
        if t < 1e-6 or t > 1-1e-6:
            result = cache[j+round(t)]
        else:
            result = session.run(["frame"],dict(fixed,img0=cache[j],img1=cache[j+1],
                                 timestep=np.full((1,1,1,1),t,dtype=np.float32)))[0]
        if not np.isfinite(result).all():
            raise ValueError("中割りに失敗しました。")
        image = np.rint(result[0,:,:h,:w].transpose(1,2,0).clip(0,1)*255).astype(np.uint8)
        return image

    if config.get("video"):
        sequence = (render(j,t) for j,t in video_timing(count,len(paths)))
    elif config.get("idle"):
        if len(paths)!=3:
            raise ValueError("待機モーションは原画を3枚指定してください。")
        sequence = idle_sequence(render,count,w,h,config["idle"],stage)
    else:
        sequence = (render(j,t) for j,t in timing(count,len(paths),config["loop"]))
    for i,image in enumerate(sequence):
        picture = Image.fromarray(image)
        box = config["boxes"][i] if config.get("boxes") else None
        if output and (box or output != picture.size):
            box = same_shape(box or (0, 0, *picture.size), output)
            # 枠は小数のまま渡す。整数に丸めると、ゆっくりした動きが 1 画素ずつがたつく。
            picture = picture.resize(output, Image.Resampling.LANCZOS, box=box)
        picture.save(Path(config["folder"])/f"{i:04d}.png",compress_level=2)
        stage("中割り",f"{i+1} / {count}")
