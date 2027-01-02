"""インストーラーに入れるモデルの一式（dist/models）を作り、置き、取り、確かめる。

最初の動画に要るモデルを利用者の PC で取得させると、回線・プロキシ・配布元の遮断のどれか 1 つで止まる。
ここで配れる形に作り直し、固定のタグ（bundled_models.TAG）の Release に 1 回だけ置く。リリースのたびに配布元から
取り直して作ると、配布元が消えたり変わったりした日に、アプリを配れなくなる。

使い方:
  python tools/build_models.py make [作る場所]     配布元から取得して作り、照合する（省くと dist/models）
  python tools/build_models.py pack [一式の場所]   Release に置く 1 つのファイル（dist/models-N.tar）にまとめる
  python tools/build_models.py fetch [置く場所]    Release からまとめたファイルを取り、開いて、照合する（リリースの手順が使う）
  python tools/build_models.py check [一式の場所]  一式を照合する
  python tools/build_models.py depth               奥行きのモデルを取り、照合して moviemaker に置く（exe を作る前に動かす）
  python tools/build_models.py scene               絵の中の水と空を見分けるモデルを、同じように置く
  python tools/build_models.py setting             インストーラーに入れるかの設定（bundled_models.BUNDLE_MODELS）を、環境変数の形で出す
make には、同梱する AI 用の Python（tools/build_ai_python.py の一式）と、onnx==1.24.0 が要る。ほかは、ふつうの Python 3.12 で動く。

作り直す物と、その理由:
- SD-Turbo: 16 ビットのままだと、Release の 1 ファイルの上限（2 GiB）に入らないので、8 ビットにする（moviemaker/light_model.py）
- 翻訳と補間: 前から取得させている ONNX のファイルは、配布元に許諾の記載が無い。許諾の明らかな元の重みから、ここで作る。
  翻訳の重みは 32 ビットのまま入れる。16 ビットにすると半分の大きさになるが、訳文が変わることがある
- 超解像: 配布元の物をそのまま入れる
モデルを替えたときは、make が出す一覧で bundled_models._FILES を書き直し、TAG の番号を上げ、docs/model-bundle.md の手順で置く。
"""
import argparse
import hashlib
import http.client
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moviemaker import bundled_models, flowing, parallax, portrait, translator_model_store, turbo_model_store  # noqa: E402

HUB = "https://huggingface.co/{}/resolve/{}/{}"
RIFE_ZIP = ("https://drive.usercontent.google.com/download?id=1Smy6gY7BkS_RzCjPCbMEy-TsX8Ma5B0R&export=download&confirm=t",
            "5e123e7a9951940e607353906167a903443be4303ac091d6c6a35a43e35cf840")  # Practical-RIFE の README にある 4.22.lite
OPUS = "Helsinki-NLP/opus-mt-ja-en"
OPUS_FILES = {"config.json": "e289b397c417050d9be37049677abf8929c35b16397389ad591a8d008e6db340",
              "generation_config.json": "2a2ada2b87855613701872484737458add1c5d3a4330185e7fa4a3d1f6888f48",
              "pytorch_model.bin": "ed649116c143fc2d7aea690246f4b2b7caa814e9e00a8d5bbe047822b18de022",
              **{item.path: item.sha256 for item in translator_model_store._SHARED_VOCAB}}
RELEASE = "https://github.com/maguro-jp/MovieMaker/releases/download/{0}/{0}.tar"


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fetch(url, sha256, path):
    """url の物を path に置き、中身を照合する。前に取った物が正しければ、取り直さない。"""
    path = Path(path)
    if path.is_file() and digest(path) == sha256:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for wait in (5, 20, None):
        try:
            download(url, part)
            if digest(part) != sha256:
                raise OSError(f"取得した物が、決めた値と合いません: {url}")
            part.replace(path)
            return path
        except OSError as error:
            if wait is None:
                raise SystemExit(f"取得できませんでした: {error}")
            print(f"{error}。{wait} 秒待って、もう一度試します。", flush=True)
            time.sleep(wait)


def make_turbo(cache, place):
    """文を読む部品と絵を描く部品を 8 ビットにする。絵に戻す部品（VAE）は小さいので、16 ビットのまま入れる。"""
    from safetensors.torch import load_file, save_file
    from moviemaker.light_model import pack, packs
    model = turbo_model_store
    for item in model._FILES:
        source = fetch(HUB.format(model.REPOSITORY, model.REVISION, item.path), item.sha256, cache / "sd-turbo" / item.path)
        target = place / item.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not item.path.startswith(("text_encoder/model", "unet/diffusion")):
            shutil.copyfile(source, target)
            continue
        small = {}
        for name, weight in load_file(source).items():
            small.update(pack(name, weight) if packs(name, weight) else {name: weight.contiguous()})
        save_file(small, target.with_name(target.name.replace(".fp16.", ".light.")),
                  metadata={"modified": "8-bit integer weights with one scale per output; made from the fp16 weights of SD-Turbo"})


def rife_network():
    """RIFE 4.22 lite の計算の部分。

    Practical-RIFE（MIT License, Copyright (c) 2021 hzwer。licenses/RIFE.txt）の配布物の IFNet_HDv3.py と
    warplayer.py から、動かすときに通る所だけを写した物。絵の大きさで決まる値は、呼ぶ側（key_motion.draw）が渡す。
    """
    import torch
    from torch import nn
    from torch.nn import functional

    def conv(inside, outside):
        return nn.Sequential(nn.Conv2d(inside, outside, 3, 2, 1), nn.LeakyReLU(.2))

    def resize(x, scale):
        return functional.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn0, self.cnn1 = nn.Conv2d(3, 16, 3, 2, 1), nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn2, self.cnn3 = nn.Conv2d(16, 16, 3, 1, 1), nn.ConvTranspose2d(16, 4, 4, 2, 1)
            self.relu = nn.LeakyReLU(.2)

        def forward(self, x):
            for layer in (self.cnn0, self.cnn1, self.cnn2):
                x = self.relu(layer(x))
            return self.cnn3(x)

    class Residual(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.conv, self.beta = nn.Conv2d(width, width, 3, 1, 1), nn.Parameter(torch.ones(1, width, 1, 1))
            self.relu = nn.LeakyReLU(.2)

        def forward(self, x):
            return self.relu(self.conv(x) * self.beta + x)

    class Block(nn.Module):
        def __init__(self, inside, width):
            super().__init__()
            self.conv0 = nn.Sequential(conv(inside, width // 2), conv(width // 2, width))
            self.convblock = nn.Sequential(*(Residual(width) for _ in range(8)))
            self.lastconv = nn.Sequential(nn.ConvTranspose2d(width, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

        def forward(self, x, flow, scale):
            x = resize(x, 1 / scale)
            if flow is not None:
                x = torch.cat((x, resize(flow, 1 / scale) / scale), 1)
            found = resize(self.lastconv(self.convblock(self.conv0(x))), scale)
            return found[:, :4] * scale, found[:, 4:5], found[:, 5:]

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.block0, self.block1 = Block(7 + 8, 192), Block(8 + 4 + 8 + 8, 128)
            self.block2, self.block3 = Block(8 + 4 + 8 + 8, 64), Block(8 + 4 + 8 + 8, 32)
            self.encode = Head()

        def forward(self, img0, img1, timestep, tenFlow_div, backwarp_tenGrid):
            def warp(picture, flow):
                grid = (backwarp_tenGrid + flow / tenFlow_div.view(1, 2, 1, 1)).permute(0, 2, 3, 1)
                return functional.grid_sample(picture, grid, mode="bilinear", padding_mode="border", align_corners=True)
            timestep = timestep.expand(-1, -1, img0.shape[2], img0.shape[3])
            first, last = self.encode(img0), self.encode(img1)
            flow, mask, feat = self.block0(torch.cat((img0, img1, first, last, timestep), 1), None, 8)
            for block, scale in ((self.block1, 4), (self.block2, 2), (self.block3, 1)):
                before, after = flow[:, :2], flow[:, 2:4]
                seen = (warp(img0, before), warp(img1, after), warp(first, before), warp(last, after), timestep, mask, feat)
                change, mask, feat = block(torch.cat(seen, 1), flow, scale)
                flow = flow + change
            mask = torch.sigmoid(mask)
            return warp(img0, flow[:, :2]) * mask + warp(img1, flow[:, 2:4]) * (1 - mask)

    return Network().eval()


def make_rife(cache, path):
    import torch
    archive = fetch(*RIFE_ZIP, cache / "rife422lite.zip")
    with zipfile.ZipFile(archive) as opened, opened.open("train_log/flownet.pkl") as weights, tempfile.TemporaryFile() as copied:
        shutil.copyfileobj(weights, copied)
        copied.seek(0)
        state = torch.load(copied, map_location="cpu", weights_only=True)
    network = rife_network()
    # 学習のときだけ使う部分（teacher、caltime）の重みも入っている
    network.load_state_dict({name: state["module." + name] for name in network.state_dict()})
    size = 128, 192
    example = (torch.rand(1, 3, *size), torch.rand(1, 3, *size), torch.full((1, 1, 1, 1), .5),
               torch.tensor([size[1] / 2, size[0] / 2]), torch.zeros(1, 2, *size))
    names = ["img0", "img1", "timestep", "tenFlow_div", "backwarp_tenGrid"]
    axes = {name: {2: "height", 3: "width"} for name in ("img0", "img1", "backwarp_tenGrid", "frame")}
    with torch.inference_mode():
        torch.onnx.export(network, example, str(path), input_names=names, output_names=["frame"], dynamic_axes=axes,
                          opset_version=17, dynamo=False)


def make_translator(cache, place):
    """moviemaker/generate_ai.py の translate が読む形（入り口と出口の名前）で、訳す前半と後半を別々のファイルにする。"""
    import torch
    from transformers import MarianMTModel
    revision = translator_model_store.HUB_REVISIONS[OPUS]
    source = cache / "opus-mt-ja-en"
    for name, sha256 in OPUS_FILES.items():
        fetch(HUB.format(OPUS, revision, name), sha256, source / name)
    # 配布元の重みは pickle の形。上で中身を照合した物だけを、値だけを読む設定で開く
    model = MarianMTModel(MarianMTModel.config_class.from_pretrained(source, attn_implementation="eager"))
    state = torch.load(source / "pytorch_model.bin", map_location="cpu", weights_only=True)
    lacking, _ = model.load_state_dict(state, strict=False)
    if set(lacking) - {"lm_head.weight", "model.encoder.embed_tokens.weight", "model.decoder.embed_tokens.weight",
                       "model.encoder.embed_positions.weight", "model.decoder.embed_positions.weight"}:
        raise SystemExit(f"翻訳モデルの重みが足りません: {lacking}")
    model.tie_weights()
    model.eval()

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model.model.encoder

        def forward(self, input_ids, attention_mask):
            return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model, self.head = model.model.decoder, model.lm_head
            self.register_buffer("bias", model.final_logits_bias)

        def forward(self, input_ids, encoder_attention_mask, encoder_hidden_states):
            hidden = self.model(input_ids=input_ids, encoder_attention_mask=encoder_attention_mask,
                                encoder_hidden_states=encoder_hidden_states, use_cache=False).last_hidden_state
            return self.head(hidden) + self.bias

    ids, mask, prefix = torch.randint(1, 1000, (2, 7)), torch.ones(2, 7, dtype=torch.long), torch.randint(1, 1000, (2, 5))
    words = {name: {0: "batch", 1: "words"} for name in ("input_ids", "attention_mask", "last_hidden_state")}
    (place / "onnx").mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        encoder = Encoder()
        torch.onnx.export(encoder, (ids, mask), str(place / "onnx" / "encoder_model.onnx"), opset_version=17, dynamo=False,
                          input_names=["input_ids", "attention_mask"], output_names=["last_hidden_state"], dynamic_axes=words)
        written = {"input_ids": {0: "batch", 1: "written"}, "logits": {0: "batch", 1: "written"},
                   "encoder_attention_mask": {0: "batch", 1: "words"}, "encoder_hidden_states": {0: "batch", 1: "words"}}
        torch.onnx.export(Decoder(), (prefix, mask, encoder(ids, mask)), str(place / "onnx" / "decoder_model.onnx"),
                          opset_version=17, dynamo=False, input_names=["input_ids", "encoder_attention_mask", "encoder_hidden_states"],
                          output_names=["logits"], dynamic_axes=written,
                          do_constant_folding=False)  # 語の表と出口の表は同じ重み。先に計算させると、転置した写しが増えて倍近くなる
    for item in translator_model_store._SHARED_VOCAB:
        shutil.copyfile(source / item.path, place / item.path)


def put(kind, label, cache):
    """絵を動かすときに使う小さいモデル（kind は、配布元を持つモジュール）を、exe に入れる場所に置く。

    取れないときは、ここで止まる。入れないまま配ると、作った動画から立体感や水の動きが消えたことに、誰も気付かない。
    配布元が落ちている間も作れるように、ワークフローは cache のフォルダーを次の回に引き継ぐ。
    """
    source = fetch(HUB.format(kind.REPO, kind.REVISION, kind.FILE), kind.CHECKSUM, cache / kind.NAME)
    target = ROOT / "moviemaker" / kind.NAME
    shutil.copyfile(source, target)
    print(f"{label}を置きました: {target}", flush=True)


def listing(place):
    return [(path.relative_to(place).as_posix(), path.stat().st_size, digest(path)) for path in sorted(place.rglob("*")) if path.is_file()]


def make(place, cache):
    if place.exists():
        shutil.rmtree(place)
    place.mkdir(parents=True)
    make_turbo(cache, place / bundled_models.TURBO)
    make_translator(cache, place / bundled_models.TRANSLATOR)
    make_rife(cache, place / bundled_models.RIFE)
    name, _, sha256 = portrait.SR_MODELS["general"]
    shutil.copyfile(fetch(portrait.SR_URL + name, sha256, cache / name), place / bundled_models.SHARPEN)
    shutil.copytree(ROOT / "licenses", place / "licenses")
    made = [row for row in listing(place) if not row[0].startswith("licenses/")]
    if made != sorted((item.path, item.size, item.sha256) for item in bundled_models._FILES):
        print("bundled_models._FILES と違う物ができました。意図した変更なら、次の一覧に書き直し、TAG の番号を上げてください。", flush=True)
        for path, size, sha256 in made:
            print(f'    _Artifact("{path}", {size}, "{sha256}"),', flush=True)
        raise SystemExit(1)
    check(place)


def check(place):
    """全部のファイルの中身を、アプリが持つ一覧と照合する。欠け・違いがあれば止める。"""
    for item in bundled_models._FILES:
        path = place / item.path
        if not path.is_file() or path.stat().st_size != item.size or digest(path) != item.sha256:
            raise SystemExit(f"モデルの一式が、決めた物と合いません: {item.path}")
    wanted = {path.name for path in (ROOT / "licenses").iterdir()}
    if lack := wanted - {path.name for path in (place / "licenses").glob("*")}:
        raise SystemExit(f"許諾の表示が足りません: {'、'.join(sorted(lack))}")
    print(f"モデルの一式は正しい物です（{bundled_models.TAG}、{sum(item.size for item in bundled_models._FILES) / 1e6:,.0f} MB）。", flush=True)


def archive_path():
    return ROOT / "dist" / f"{bundled_models.TAG}.tar"


def pack(place):
    """Release に置く 1 つのファイルにまとめる。許諾の表示も入れる（このファイルだけを取った人にも渡るようにする）。"""
    check(place)
    path = archive_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as archive:
        for file in sorted(place.rglob("*")):
            if file.is_file():
                archive.add(file, file.relative_to(place).as_posix(), recursive=False)
    size = path.stat().st_size
    if size >= 2 << 30:
        raise SystemExit("Release の 1 ファイルの上限（2 GiB）を超えています。")
    print(f"{path}（{size:,} バイト）\nこのファイルを Release {bundled_models.TAG} に置く手順は、docs/model-bundle.md にあります。", flush=True)


def download(url, path):
    """url の物を path に置く。返事が途中で切れても例外にならないことがあるので、名乗った長さと比べる。"""
    try:
        with urllib.request.urlopen(url, timeout=60) as reply, path.open("wb") as out:
            shutil.copyfileobj(reply, out, 1 << 20)
            length = reply.headers.get("Content-Length")
    except http.client.HTTPException as error:
        raise OSError(f"取得が途中で切れました（{type(error).__name__}: {error}）") from error
    if length and path.stat().st_size != int(length):
        raise OSError(f"取得が途中で切れました（{path.stat().st_size:,} / {int(length):,} バイト）")


def get(place, archive=None):
    """Release からまとめたファイルを取り、開いて照合する。archive は、取っておいたファイル（手元で確かめるとき）。"""
    if place.exists():
        shutil.rmtree(place)
    place.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=place.parent) as folder:
        path = archive or Path(folder) / "models.tar"
        for wait in (10, 30, None):
            if archive:
                break
            try:
                download(RELEASE.format(bundled_models.TAG), path)
                break
            except OSError as error:
                if wait is None:
                    raise SystemExit(f"モデルの一式を取得できませんでした（Release {bundled_models.TAG}）: {error}。"
                                     "まだ置いていないときは、docs/model-bundle.md の手順で置いてください。")
                print(f"{error}。{wait} 秒待って、もう一度試します。", flush=True)
                time.sleep(wait)
        try:
            with tarfile.open(path) as opened:
                opened.extractall(place, filter="data")
        except (tarfile.TarError, EOFError) as error:
            raise SystemExit(f"まとめたファイルを開けませんでした。途中までしか無いか、壊れています: {path}（{error}）")
    shutil.copytree(ROOT / "licenses", place / "licenses", dirs_exist_ok=True)  # 表示は、アプリと同じ版の物にする
    check(place)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", choices=("make", "pack", "fetch", "check", "depth", "scene", "setting"))
    parser.add_argument("place", nargs="?", type=Path, default=ROOT / "dist" / "models")
    parser.add_argument("--cache", type=Path, default=ROOT / "build" / "models", help="配布元から取得した物を置く場所")
    parser.add_argument("--archive", type=Path, help="fetch で、取得せずに開くファイル")
    options = parser.parse_args()
    place = options.place.resolve()
    if options.work == "setting":
        print(f"BUNDLE_MODELS={str(bundled_models.BUNDLE_MODELS).lower()}")
    elif options.work == "depth":
        put(parallax, "奥行きのモデル", options.cache.resolve())
    elif options.work == "scene":
        put(flowing, "場面を見分けるモデル", options.cache.resolve())
    elif options.work == "make":
        make(place, options.cache.resolve())
    elif options.work == "fetch":
        get(place, options.archive)
    else:
        {"pack": pack, "check": check}[options.work](place)


if __name__ == "__main__":
    main()
