"""1 枚の絵を、奥行きに合わせたカメラの動きで動画のコマにする。AI 用の Python で動く。

絵を描き直してつなぐと、コマの間で形が溶けたり、別の絵に変わったりする。描いた 1 枚を最後まで使えば、それは起きない。
近い所ほど大きく動かすので、同じ絵でも、カメラが中を進むように見える。人や動物が動作をすることはない。

輪郭がゆがまないようにする考え方: 奥行きの段差をそのまま動かすと、物の縁の画素が引き伸ばされる。
settle は、近い物の奥行きを変えずに、その周りの奥の側だけをなだらかにする。伸びるのは背景だけで、伸び方にも上限がある。

奥行きを測れないときは、全部を同じ遠さと見なす。立体感は無くなるが、同じ動きの動画ができる。
AI 用の Python は moviemaker をパッケージとして読めないので、ほかのモジュールは使わない。
"""
import hashlib
import math
import os
from pathlib import Path

REPO = "onnx-community/depth-anything-v2-small"
REVISION = "4472b7362082ad9968fee890ca0f1e5aca36b93d"
# 8 ビットの重みの 2 種類のうち、符号の無い方を使う。符号のある方は、古い CPU（VNNI の無い物）の速い計算で値があふれることがある。
FILE = "onnx/model_uint8.onnx"
CHECKSUM = "fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d"
SIZE = 27_258_801
NAME = "depth-anything-v2-small.onnx"  # アプリに同梱するときの名前。このファイルの隣に置く
FETCH_SECONDS = 60  # 同梱の物が無いとき（ソースからの起動）に、取得を待つ上限

SIDE = 700  # 奥行きを測る絵の、長い辺の目安
FIELD = 320  # 奥行きの並びの、長い辺
# いちばん近い所と遠い所の、動く量の割合。遠い所も動かないと、背景が貼り紙に見える。差を大きくすると、後ろの建物の柱が曲がって見える。
NEAR, FAR = 1., .45
STRETCH = .12  # 動きの差で、背景が伸び縮みする割合の上限。大きいと、近い物のすぐ後ろのまっすぐな線が折れる

ALIVE = "alive"  # 絵の中に、時間の流れで動く物があるときに、コマのフォルダーに置く印

FLAT = "奥行きを測れないため、絵の全体を同じ遠さとして動かします。動画は作れますが、立体感は出ません。"


def model_path(kind=None, variable="MOVIEMAKER_DEPTH", label="奥行きのモデル"):
    """同梱して配る小さいモデルの場所。同梱の物、取得済みの物、の順に探し、無ければ時間を区切って取得する。

    kind は、REPO などを持つモジュール。省くと、奥行きのモデル。"""
    repo, revision, file, checksum, name = (REPO, REVISION, FILE, CHECKSUM, NAME) if kind is None else (
        kind.REPO, kind.REVISION, kind.FILE, kind.CHECKSUM, kind.NAME)
    for path in (os.environ.get(variable), Path(__file__).with_name(name)):
        if path and Path(path).is_file() and _intact(path, checksum):
            return str(path)
    import threading
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(repo, file, revision=revision, local_files_only=True)
    except Exception:
        found = []

        def fetch():
            try:
                found.append(hf_hub_download(repo, file, revision=revision))
            except Exception as error:
                found.append(error)
        worker = threading.Thread(target=fetch, daemon=True)  # 少しずつしか届かない回線では、取得の部品の時間の上限が効かない
        worker.start()
        worker.join(FETCH_SECONDS)
        if not found:
            raise TimeoutError(f"{label}を {FETCH_SECONDS} 秒で取得できませんでした。")
        path = found[0]
        if isinstance(path, Exception):
            raise path
    if not _intact(path, checksum):
        raise ValueError(f"{label}が、公式の物と一致しません。")
    return str(path)


def _intact(path, checksum=None):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest() == (checksum or CHECKSUM)


def measure(picture, threads=2):
    """絵の奥行き（0 が遠く、1 が近い）を、縦×横の並びで返す。"""
    import numpy as np
    import onnxruntime
    from PIL import Image
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(model_path(), sess_options=options, providers=["CPUExecutionProvider"])
    scale = SIDE / max(picture.size)
    size = tuple(max(14, round(side * scale / 14) * 14) for side in picture.size)
    pixels = np.asarray(picture.convert("RGB").resize(size, Image.Resampling.BICUBIC), dtype=np.float32) / 255
    pixels = (pixels - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
    depth = session.run(None, {session.get_inputs()[0].name: pixels.transpose(2, 0, 1)[None]})[0].squeeze()
    if not np.isfinite(depth).all():
        raise ValueError("奥行きの値が壊れています。")
    low, high = np.percentile(depth, [1, 99])
    # 文字だけの紙や無地の絵では、わずかなむらを大きな段差に引き伸ばしてしまう。
    if high - low < .02 * max(1e-6, abs(high)):
        raise ValueError("絵に奥行きの差がありません。")
    return ((depth - low) / (high - low)).clip(0, 1).astype(np.float32)


def settle(depth, slope):
    """depth 以上で、隣との差が slope を超えない、いちばん低い面を返す。

    近い物の所は元の値のままで、物の外の、奥の側だけが、縁からなだらかに下がる。
    """
    import torch
    from torch.nn import functional
    # 物の縁の画素は、測った奥行きでは半分くらい背景に入る。2 画素ぶん外へ広げ、縁を物と一緒に動かす。
    surface = functional.max_pool2d(depth, 5, 1, 2)
    diagonal = slope * math.sqrt(2)
    for _ in range(math.ceil(1 / slope)):
        before = surface
        padded = functional.pad(surface, (1, 1, 1, 1), mode="replicate")
        straight = torch.stack((padded[..., :-2, 1:-1], padded[..., 2:, 1:-1], padded[..., 1:-1, :-2], padded[..., 1:-1, 2:])).amax(0)
        across = torch.stack((padded[..., :-2, :-2], padded[..., :-2, 2:], padded[..., 2:, :-2], padded[..., 2:, 2:])).amax(0)
        surface = torch.maximum(surface, torch.maximum(straight - slope, across - diagonal))
        if torch.equal(surface, before):
            break
    # 折れ目を丸める。ならすと縁の値が少し下がるが、上で外へ広げた分の中に収まる。
    return functional.avg_pool2d(functional.pad(surface, (1, 1, 1, 1), mode="replicate"), 3, 1)


def render(picture, depth, size, path, device="cpu", over=None, flow=None, whole=()):
    """picture を、path（1 コマごとの横、縦、前の動き、動かない遠さ）どおりに動かし、size の絵を 1 枚ずつ返す。

    横は絵の幅に、縦は絵の高さに対する割合、前の動きは近い所の拡大の割合。depth が None なら、絵の全体が同じ遠さとして動く。
    over(コマ, 何コマ目か, カメラの位置, 先に拡大した割合, 枠の中の遠さ) があれば、書き出す前のコマに描き足す。
    flow(元の絵, 画素ごとの絵の中の位置, コマ, 何コマ目か) があれば、絵の中の水や雲を流す。
    whole は、同じ絵を続ける前の場面の動き。先に拡大する割合をそろえて、場面の切れ目で大きさが変わらないようにする。
    """
    import numpy as np
    import torch
    from torch.nn import functional
    path = list(path)
    reach = [*path, *whole]
    width, height = size
    source = torch.from_numpy(np.asarray(picture.convert("RGB")).copy()).to(device).permute(2, 0, 1)[None].float()
    # 絵と出力の縦横の比が違うときは、中央をそろえて切る。
    fit = min(picture.width / width, picture.height / height)
    span = torch.tensor([width * fit / picture.width, height * fit / picture.height], device=device)
    grid = (FIELD, max(2, round(FIELD * height / width))) if width >= height else (max(2, round(FIELD * width / height)), FIELD)
    ys, xs = torch.meshgrid((torch.arange(grid[1], device=device) + .5) * 2 / grid[1] - 1,
                            (torch.arange(grid[0], device=device) + .5) * 2 / grid[0] - 1, indexing="ij")
    base = torch.stack((xs, ys), -1)[None]  # 出力の枠の中の位置（-1〜1）
    if depth is None:
        far = torch.full((1, 1, grid[1], grid[0]), (NEAR + FAR) / 2, device=device)
    else:
        raw = torch.from_numpy(np.ascontiguousarray(depth)).to(device)[None, None]
        # 細い物の奥行きが薄まらないよう、縮める前に近い側を残す。
        step = max(1, min(raw.shape[-1] // grid[0], raw.shape[-2] // grid[1]))
        raw = functional.max_pool2d(raw, 2 * step - 1, 1, step - 1)
        raw = functional.grid_sample(raw, base * span, mode="bilinear", padding_mode="border", align_corners=False)
        # 近い所と遠い所の動きの差の、いちばん大きい物から、奥行きの傾きの上限を決める。
        most = max(max(abs(x) * 2, abs(y) * 2, abs(z)) for x, y, z, _still in reach) * (NEAR - FAR)
        far = FAR + (NEAR - FAR) * settle(raw, min(1., max(1 / FIELD, STRETCH * 2 / FIELD / max(most, 1e-6))))
    # どのコマでも絵の外が見えないように、先に少し拡大しておく。
    margin = max(_reach(x, y, z, still) for x, y, z, still in reach)
    for index, (x, y, z, still) in enumerate(path):
        move = torch.tensor([x, y], device=device, dtype=torch.float32) * 2
        place = base / margin
        # 出力の画素から、元の絵の位置を求める。動く量はその位置の遠さで決まるので、求めた位置で見直す。
        for _ in range(3):
            near = functional.grid_sample(far, place, mode="bilinear", padding_mode="border", align_corners=False)[:, 0, ..., None]
            place = base / margin * (1 - z * near) + move * (near - still)
        place = functional.interpolate(place.permute(0, 3, 1, 2), size=(height, width), mode="bicubic", align_corners=False)
        place = place * span[:, None, None]
        image = functional.grid_sample(source, place.permute(0, 2, 3, 1), mode="bicubic", padding_mode="reflection", align_corners=False)
        if flow is not None:
            image = flow(source, place, image, index)
        if over is None:
            yield image[0].clamp(0, 255).round().byte().permute(1, 2, 0).cpu().numpy()
            continue
        image = image[0].clamp(0, 255).permute(1, 2, 0).contiguous().cpu().numpy()
        # 奥行きが分からない絵では、どの粒も隠さない
        over(image, index, (x, y, z, still), margin, np.full(grid[::-1], FAR, np.float32) if depth is None else near[0, ..., 0].cpu().numpy())
        yield image.round().astype(np.uint8)


def _reach(x, y, z, still):
    """この動きで、枠の端から、元の絵のどこまでを見るか（1 が絵の端）。"""
    worst = 1.
    for near in (NEAR, FAR):
        for shift in (abs(x) * 2, abs(y) * 2):
            shift *= abs(near - still)
            if shift < 1:
                worst = max(worst, (1 - z * near) / (1 - shift))
    return worst


def _falling(config, picture, stage):
    """指示が頼んでいる、落ちる物を描き足す関数。頼んでいないか、描けないときは None（カメラの動きだけで仕上げる）。"""
    if not config.get("falling"):
        return None
    try:
        try:
            from falling import Falling
        except ImportError:
            from moviemaker.falling import Falling
        flakes = Falling(config["falling"], tuple(config["size"]), config.get("seed", 0), picture)
    except Exception as error:
        stage("logged", f"落ちる物を描かずに進めます: {type(error).__name__}: {error}")
        return None
    stopped = []

    def paint(image, index, camera, margin, near):
        if stopped:
            return
        try:
            flakes.paint(image, config.get("since", 0) + index / config["fps"], camera, margin, near)
        except Exception as error:  # 飾りのために、動画の作成を止めない
            stopped.append(error)
            stage("logged", f"落ちる物を描くのをやめました: {type(error).__name__}: {error}")
    return paint


def _flowing(config, picture, depth, threads, stage):
    """指示にある水や雲を流す関数。絵に見当たらないか、見分けられないときは None（カメラの動きだけで仕上げる）。"""
    if not config.get("flowing"):
        return None
    try:
        try:
            import flowing
        except ImportError:
            from moviemaker import flowing
        points = flowing.see(picture, model_path(flowing, "MOVIEMAKER_SCENE", "場面を見分けるモデル"), threads)
        scale = flowing.FIELD / max(picture.size)
        found = flowing.areas(points, config["flowing"], [max(8, round(side * scale)) for side in picture.size], picture, depth)
        if not found:
            return None
        flow = flowing.Flowing(found, picture.width / picture.height, config.get("seed", 0), depth)
    except Exception as error:
        stage("logged", f"水や雲を流さずに進めます: {type(error).__name__}: {error}")
        return None
    stopped = []

    def paint(source, place, image, index):
        if stopped:
            return image
        try:
            return flow.paint(source, place, image, config.get("since", 0) + index / config["fps"])
        except Exception as error:  # 飾りのために、動画の作成を止めない
            stopped.append(error)
            stage("logged", f"水や雲を流すのをやめました: {type(error).__name__}: {error}")
            return image
    return paint


def draw(config, stage):
    """config の絵 1 枚から、動画のコマを全部作る。"""
    import torch
    from PIL import Image
    threads = max(2, min(8, (os.cpu_count() or 4) - 1))  # 画面の操作のために 1 つ残す
    torch.set_num_threads(threads)
    with Image.open(config["picture"]) as opened:
        picture = opened.convert("RGB")
    size, path = tuple(config["size"]), config["path"]
    stage("動き", "絵の奥行きを測っています")
    depth = None
    try:
        depth = measure(picture, threads)
    except Exception as error:
        # 立体感だけの違いなので、作成は止めない。"logged" は、アプリがログに残す知らせ（generate_ai.LOGGED）。
        stage("logged", f"奥行きを使わずに動かします: {type(error).__name__}: {error}")
        stage("動き", FLAT)
    with torch.inference_mode():
        over, flow = _falling(config, picture, stage), _flowing(config, picture, depth, threads, stage)
        if over or flow:  # 逆向きに再生すると、雪が昇り、川が上る。同じ絵を続ける場面は、この印を見て、時間を進めて作る
            (Path(config["folder"]) / ALIVE).touch()
        for index, image in enumerate(render(picture, depth, size, path, over=over, flow=flow, whole=config.get("whole", ()))):
            Image.fromarray(image).save(Path(config["folder"]) / f"{index:04d}.png", compress_level=1)
            stage("動き", f"{index + 1} / {len(path)}")
