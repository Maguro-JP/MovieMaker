"""Wan 2.2 T2V A14B（文章から動画）の、版を固定したファイルの一覧と取得。

圧縮した重み、4 回の計算で仕上げるための差分の重み、ほかの部品は、配布元が分かれている。どれも配布元の公開の物をそのまま取得し、
1 つの保存先に並べる。作成の処理（wan_a14b.py）が読むのは、ここに並べたファイルだけ。許諾は、どれも Apache License 2.0。

文を読む部品と、映像に戻す部品は、前からある Wan のモデルと同じファイル。取得済みなら、取り直さずに、容量を増やさない形
（ハードリンク）でここにも並べる。ハードリンクを作れない保存先では、通信をせずに写す。どちらのモデルを先に消しても、残した方は
そのまま使える。

ほかのアプリで同じモデルを使っている人は、圧縮や形式が違っても、そのファイルを使える（use_own）。写さず、元の場所のまま読む。
場所は、保存先の own.json に覚える。手元の物で足りる分は、取得する一式から抜く（files_for）。

絵から作る方（I2V）の一覧は wan_i2v_model_store.py が持つ。形が同じなので、処理はここの物を使う。me は、一覧を持つモジュールで、
省くとこのモジュール（文章から作る方）。一覧は、呼ばれたときに me から読む。
"""
from contextlib import suppress
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from . import video_model_store as store
from . import wan_a14b

REPOSITORY = "QuantStack/Wan2.2-T2V-A14B-GGUF"
REVISION = "73eafba53a1a8f29254e4c77f92e74ea27d7cd6f"
_FAST = "lightx2v/Wan2.2-Lightning", "18bccf8884ec0a078eed79785eb4ef13ea16ce1e"
_FAST_FOLDER = "Wan2.2-T2V-A14B-4steps-lora-rank64-Seko-V2.0"
_BASE = "Wan-AI/Wan2.2-T2V-A14B-Diffusers", "5be7df9619b54f4e2667b2755bc6a756675b5cd7"
_SMALL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "0fad780a534b6463e45facd96134c9f345acfa5b"


@dataclass(frozen=True)
class _Artifact:
    path: str
    size: int
    sha256: str
    name: str = ""  # 配布元での場所。空なら path と同じ
    source: tuple = _BASE


# 固定した版の配布元の一覧から写した、大きさと照合の値
_COMMON = (
    _Artifact("transformer/config.json", 495, "5a3b02fb0d9b5893a0e608b8d83d189a5794125b1ddf758d539899ffb2af34cf"),
    _Artifact("text_encoder/config.json", 855, "a2bcb24699f6c009a2427432bdd483ef8b2b42a712abc9503759cdc77d171f07"),
    _Artifact("tokenizer/special_tokens_map.json", 7079, "456b58fd240a06c743a7c2cf8008bec501240d68ebd1fc4018ea569505fea270"),
    _Artifact("tokenizer/spiece.model", 4548313, "e3909a67b780650b35cf529ac782ad2b6b26e6d1f849d3fbb6a872905f452458"),
    _Artifact("tokenizer/tokenizer.json", 16837459, "20a46ac256746594ed7e1e3ef733b83fbc5a6f0922aa7480eda961743de080ef"),
    _Artifact("tokenizer/tokenizer_config.json", 61758, "1d8d2a216bf8e70ac15b7ddcea566c4dd0433c024b39a58ca5e4c66bd78defbd"),
    _Artifact("vae/config.json", 724, "47e8bcf55e93e9c182e1962a8c7a0650faeb34ea0f66826d6f8aaa9f73e08ec9"),
    _Artifact("vae/diffusion_pytorch_model.safetensors", 507591892, "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793"),
    _Artifact(wan_a14b.HIGH_FAST, 1226977424, "78cc2c9b44aca9ded8f69c6619639edca7459308051161253c3aa04ac6169a58",
              f"{_FAST_FOLDER}/high_noise_model.safetensors", _FAST),
    _Artifact(wan_a14b.LOW_FAST, 1226977424, "6bb498f926e71217106c3642e75273580c1de2dec0a6902cbae8e83d2402d5cf",
              f"{_FAST_FOLDER}/low_noise_model.safetensors", _FAST),
    _Artifact(wan_a14b.HIGH, 9650090496, "e0c490c6e316fd91ff52034e4ca66b825717e33ff11624585c0ccfcb5d410c59",
              "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf", (REPOSITORY, REVISION)),
    _Artifact(wan_a14b.LOW, 9650090496, "091a5bae02e14aa016bc9b10a7892efda4c629346b81c5dcebbe30ea2ac8923a",
              "LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf", (REPOSITORY, REVISION)),
)
_FILES = _COMMON + (
    _Artifact("text_encoder/model-00001-of-00003.safetensors", wan_a14b.READER_SIZES[3][0], "a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58"),
    _Artifact("text_encoder/model-00002-of-00003.safetensors", wan_a14b.READER_SIZES[3][1], "d57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7"),
    _Artifact("text_encoder/model-00003-of-00003.safetensors", wan_a14b.READER_SIZES[3][2], "0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f"),
)
# 文を読む部品だけが、Wan 2.1 に付いている物（同じモデルを 2 倍の細かさで持ち、5 つに分けた物）の一式。取得済みの人が使う
_FULL_FILES = _COMMON + (
    _Artifact("text_encoder/model-00001-of-00005.safetensors", wan_a14b.READER_SIZES[5][0], "c0ef3a140898e228a3520c9adec60743d2e8e5b3d229651bb37f1a3921919f99", source=_SMALL),
    _Artifact("text_encoder/model-00002-of-00005.safetensors", wan_a14b.READER_SIZES[5][1], "481c7b2b39771c44df6dd8d13ee12ed072d731b4a650bd092885d4d52db229ad", source=_SMALL),
    _Artifact("text_encoder/model-00003-of-00005.safetensors", wan_a14b.READER_SIZES[5][2], "f93148bcc04052a169e1e49bfcf6125df6cf9bf243cb9c627da75266cf8e35c3", source=_SMALL),
    _Artifact("text_encoder/model-00004-of-00005.safetensors", wan_a14b.READER_SIZES[5][3], "a451792c739c05bca4606190cc2dd16731411bac03b4cf6aacc5767321f857c9", source=_SMALL),
    _Artifact("text_encoder/model-00005-of-00005.safetensors", wan_a14b.READER_SIZES[5][4], "7e76e18d224531b8197a46231cb53daf7f2f6ca707130252becf933026ac4eea", source=_SMALL),
)
TOTAL_BYTES = sum(item.size for item in _FILES)
TITLE = "Wan 2.2 A14B"
INPUTS = 16  # 重みが受け取る値の数。絵から作る方は、印と、最初のコマの映像の分だけ多い
_ME = sys.modules[__name__]

# 手元のファイルを見分ける、重みの形
_PAINTER = dict(width=5120, deep=13824, text=4096, layers=40)
_READER = dict(words=256384, width=4096, deep=10240, heads=64, layers=24)
# 4 回で仕上げる差分などが、もう混ざっている物。アプリも差分を足すので、二重に掛かって映像が崩れる。Wan 2.1 と、続けて何場面も作る
# ように作り替えた物は、形が同じでも、別のモデル
_MIXED = re.compile(r"lightning|lightx2v|rapid|distill|causvid|accvid|fusionx|fastwan|holocine|(?<![a-z])(dmd|aio)|\d[ _-]?steps?(?![a-z])"
                    r"|wan[ _-]?2[ ._-]?1(?!\d)", re.IGNORECASE)


def _home(cache, me=_ME):
    raw = cache if cache is not None else store.shared_hub_dir()
    if raw is None:
        raise store.ModelStoreError("共有モデルの保存先を指定してください。")
    return Path(raw).expanduser().resolve() / "moviemaker-video" / me.REPOSITORY.replace("/", "--") / me.REVISION


def _settled(home, held, me=_ME):
    """held の分を除いた、どちらかの一式を、実際に読む場所。"""
    files, full_files = (_without(files, held) for files in (me._FILES, me._FULL_FILES))
    place = store.settled(home, files)
    if not store.files_present(place, files) and store.files_present(full := store.settled(home, full_files), full_files):
        return full
    return place


def snapshot_root(cache=None, me=_ME):
    home = _home(cache, me)
    for spot in _spots(home):
        if held := wan_a14b.own(spot):
            # 覚えた物と、取得した物は、同じ場所から見つかる必要がある。作成の処理は、場所を 1 つだけ受け取るため
            place = _settled(home, held, me)
            return place if wan_a14b.own(place) == held else spot
    return _settled(home, {}, me)


# --- 利用者が前から持っているファイルを使う ----------------------------------------------

def _painter_shapes(inputs=INPUTS):
    """A14B の、重みの名前と形の全部。"""
    wide, deep, text = _PAINTER["width"], _PAINTER["deep"], _PAINTER["text"]
    made = {"patch_embedding.weight": (wide, inputs, 1, 2, 2), "patch_embedding.bias": (wide,), "head.modulation": (1, 2, wide)}
    layers = {"head.head": (64, wide), "text_embedding.0": (wide, text), "text_embedding.2": (wide, wide), "time_embedding.0": (wide, 256),
              "time_embedding.2": (wide, wide), "time_projection.1": (wide * 6, wide)}
    for at in range(_PAINTER["layers"]):
        block = f"blocks.{at}."
        made[block + "modulation"] = 1, 6, wide
        made[block + "norm3.weight"] = made[block + "norm3.bias"] = (wide,)
        layers[block + "ffn.0"], layers[block + "ffn.2"] = (deep, wide), (wide, deep)
        for part in ("self_attn.", "cross_attn."):
            layers.update({block + part + name: (wide, wide) for name in "qkvo"})
            made[block + part + "norm_q.weight"] = made[block + part + "norm_k.weight"] = (wide,)
    for name, shape in layers.items():
        made[name + ".weight"], made[name + ".bias"] = shape, shape[:1]
    return made


def _reader_shapes():
    """umt5-xxl の文を読む側の、重みの名前と形の全部。"""
    wide, deep = _READER["width"], _READER["deep"]
    made = {"shared.weight": (_READER["words"], wide), "encoder.final_layer_norm.weight": (wide,)}
    for at in range(_READER["layers"]):
        block = f"encoder.block.{at}.layer."
        made.update({f"{block}0.SelfAttention.{name}.weight": (wide, wide) for name in "qkvo"})
        made.update({block + "1.DenseReluDense.wi_0.weight": (deep, wide), block + "1.DenseReluDense.wi_1.weight": (deep, wide),
                     block + "1.DenseReluDense.wo.weight": (wide, deep)})
        made[block + "0.SelfAttention.relative_attention_bias.weight"] = 32, _READER["heads"]
        made[block + "0.layer_norm.weight"] = made[block + "1.layer_norm.weight"] = (wide,)
    return made


def _sides(name):
    """名前に書かれた、前半（high）と後半（low）。slow や flow の中の low は数えない。"""
    words = [word.lower() for word in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", name)]
    return {word.removesuffix("noise") for word, after in zip(words, words[1:] + [""])
            if word in ("high", "low", "highnoise", "lownoise") and after != "vram"}


def _role(shapes, path, me=_ME):
    """重みの名前と形から、使い道を決める。前半と後半は、同じ形なので、名前で見分ける。"""
    if {name: shape for name, shape in shapes.items() if name.startswith(("shared.", "encoder.block.", "encoder.final"))} == _reader_shapes():
        return "reader"
    if shapes != _painter_shapes(me.INPUTS):  # 余分な重みのある物は、別の作り方のモデル
        return ""
    names = path.name, path.parent.name
    if any(map(_MIXED.search, names)):
        return ""
    sides = _sides(names[0]) or _sides(names[1])
    return sides.pop() if len(sides) == 1 else ""


def recognize(path, me=_ME):
    """手元のファイルが、このモデルのどの部品か。"high"、"low"、"reader" のどれか。違う物と、読めない物は ""。

    見出しだけを読む。読めない型の重みが 1 つでもあれば、使えない物として扱う。画面から呼べるように、PyTorch は読み込まない。"""
    try:
        if not os.path.isfile(path):
            return ""
        with wan_a14b.opened(path) as file:
            return _role({name: place[0] for name, place in file.places.items()}, Path(os.path.abspath(path)), me)
    except (OSError, ValueError, TypeError):
        return ""


def _without(files, held):
    """files から、手元の物（held）で足りる分を抜く。抜く物が無ければ、同じ物を返す（画面は、どちらの一式かを、同じ物かで見分ける）。"""
    dropped = {name for name, role in ((wan_a14b.HIGH, "high"), (wan_a14b.LOW, "low")) if role in held}
    kept = tuple(item for item in files if item.path not in dropped
                 and not ("reader" in held and item.path.startswith("text_encoder/") and item.path.endswith(".safetensors")))
    return files if len(kept) == len(files) else kept


def _sets(root, me=_ME):
    """root にそろえるファイルの一覧。どちらかがそろえばよい。"""
    held = own(root)
    return _without(me._FILES, held), _without(me._FULL_FILES, held)


def files_for(root, me=_ME):
    """root で、手元の物で足りない分のファイルの一覧。"""
    return _sets(root, me)[0]


def own(root):
    """root で使うと覚えた、手元のファイル。役から場所へ。今も在って、大きさの変わっていない物だけ。"""
    return wan_a14b.own(root)


def _spots(home):
    """手元のファイルの場所を覚えてあるかもしれない所。もとの保存先と、書けないときの代わりの場所。"""
    yield home
    try:
        if any(os.path.isdir(hub / home.parts[-3]) for hub in store.spare_hubs()):  # 代わりの場所の無い PC では、設定を読まない
            yield from store._spares(home)
    except (OSError, RuntimeError):
        return


def _remember(root, held):
    root.mkdir(parents=True, exist_ok=True)
    note = root / (wan_a14b.OWN + ".new")
    note.write_text(json.dumps({**held, "sizes": {role: os.path.getsize(path) for role, path in held.items()}}, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(note, root / wan_a14b.OWN)  # 書いている途中で止まっても、前に覚えた物を失わない


def _gather(home, held, me=_ME):
    """取得した物のある場所から、覚えた物（held）が見えるようにする。"""
    if held and wan_a14b.own(place := _settled(home, held, me)) != held:
        with suppress(OSError):  # 書けなければ、覚えた場所の方を読む（snapshot_root）
            _remember(place, held)


BULKY = 17 * 10 ** 9  # 8 ビットの重みより大きい物


def _fitness(candidate):
    size, _ = candidate
    return (2, size) if 0 < size <= BULKY else (1, -size) if size else (0, 0)


def use_own(paths, cache=None, me=_ME):
    """paths のうち、このモデルの部品として使える物を覚え、役から場所への辞書で返す。ファイルには触らない。

    同じ役の候補は、大きい方（圧縮の弱い、細かい方）を選ぶ。圧縮していない重みは、メモリーに載りにくいので、ほかに無いときだけにする。前半と後半は、そろったときだけ使う。前に覚えた、ほかの役は残す。
    どこにも書けなければ ModelStoreError。"""
    home = _home(cache, me)
    found = {}
    for path in map(os.path.abspath, paths):
        if home.parents[1].name in Path(path).parts:  # アプリの置き場の物。取得した物として、もう使っている
            continue
        if role := me.recognize(path):
            with suppress(OSError):  # 見ている間に消えた物は、候補から外す
                found[role] = max(found.get(role, (0, "")), (os.path.getsize(path), path), key=_fitness)
    root = snapshot_root(cache, me)
    held = {**own(root), **{role: path for role, (_, path) in found.items()}}
    if not {"high", "low"} <= set(held):
        for side in ("high", "low"):
            held.pop(side, None)
            found.pop(side, None)
    if not found:
        return {}
    try:
        _remember(root, held)
    except OSError as refused:
        for spare in store._spares(home):
            try:
                _remember(spare, held)
                store._moved_from(spare).write_text(str(home), encoding="utf-8")
                break
            except OSError:
                continue
        else:
            raise store.ModelStoreError(f"モデルの保存先に書けません: {root}") from refused
    _gather(home, held, me)
    return {role: held[role] for role in ("high", "low", "reader") if role in found}


def forget_own(cache=None, me=_ME):
    """覚えた手元のファイルを使うのをやめる。ファイルそのものには触らない。"""
    for spot in _spots(_home(cache, me)):
        with suppress(FileNotFoundError, NotADirectoryError):
            (spot / wan_a14b.OWN).unlink()


# --- 取得済みの、同じファイルを使い回す ------------------------------------------------

def _linkable(source, root):
    """source を root の下にハードリンクで置けそうか。書いて試さずに見る（取得の前に、量を見せるため）。"""
    while not root.exists():
        if root == root.parent:
            return False
        root = root.parent
    # exFAT と FAT には、リンクが無い。形式の分からないドライブは、できない物として、取得する量を多い方で見せる
    return source.stat().st_dev == root.stat().st_dev and (os.name != "nt" or store._windows_volume_format(root) in ("NTFS", "REFS"))


def _held(root, cache, item, me=_ME):
    """item と同じ中身の、ほかの Wan のモデルで取得済みのファイル。無いか、使えなければ None。中身は読まない。"""
    from . import vace_model_store, wan21_model_store, wan22_model_store, wan_i2v_model_store
    from .model_repair import usable
    if cache is None:
        cache = store.shared_hub_dir()
    target = root / item.path
    aside = [path for path in target.parent.glob(target.name + store.ASIDE + "*")] if target.parent.is_dir() else []
    for model in (wan22_model_store, vace_model_store, wan21_model_store, wan_i2v_model_store if me is _ME else _ME):
        for same in dict.fromkeys((*model._FILES, *getattr(model, "_FULL_FILES", ()))):
            if same.sha256 != item.sha256:
                continue
            shared = Path(cache) / ("models--" + model.REPOSITORY.replace("/", "--")) / "snapshots" / model.REVISION
            for place in (model.snapshot_root(cache), shared):
                path = place / same.path
                try:
                    # 壊れていて名前を変えた物と同じ実体なら、使わない。つなぎ直すと、同じ所で止まり続ける
                    if usable(path, item.size) and _linkable(real := path.resolve(), root) and not any(real.samefile(old) for old in aside):
                        return real
                except OSError:
                    continue
    return None


def held(cache, files, me=_ME):
    """files のうち、取得せずに、取得済みの物をつなげて済む量。"""
    try:
        root = snapshot_root(cache, me)
        return sum(item.size - sum(size for _, size in store.partial_files(root, (item,)))
                   for item in files if not store.files_present(root, (item,)) and _held(root, cache, item, me))
    except (OSError, store.ModelStoreError):
        return 0


_link = os.link


def _bring(root, cache, files, me=_ME):
    """取得済みの物を、root につなげる。（つなげた場所, つなげられずに写す物の、照合の値から元の場所へ）を返す。"""
    brought, copied = [], {}
    for item in files:
        target = root / item.path
        if os.path.lexists(target) or (source := _held(root, cache, item, me)) is None:
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            _link(source, target)
        except OSError:
            copied[item.sha256] = source
            continue
        brought.append(target)
    return brought, copied


def _near(copied, cancel):
    """copied にある物は、通信をせずに、この PC の中から写す。無い物と、壊れている物は、配布元から取得する。

    ハードリンクを作れない保存先（ネットワークのドライブなど）で、画面が見せた量より多くを通信しないため。"""
    sound = set()

    def opened(item, start=0):
        source = copied.get(item.sha256)
        if source is None:
            return _open(item, start)
        try:
            stream = source.open("rb")
            try:
                if item.sha256 not in sound:
                    if store._hash_open(stream, item, cancel) != item.sha256:
                        raise OSError(f"中身が違います: {source.name}")
                    sound.add(item.sha256)
                stream.seek(start)
                return stream
            except BaseException:
                stream.close()
                raise
        except OSError:
            del copied[item.sha256]
            return _open(item, start)
    return opened


def download_sets(root, me=_ME):
    """取得の選択肢。壊れていると確認した 3 分割は、残り 0 として選ばせない。入れ替われば再び選べる。"""
    files, full = _sets(root, me)
    if files != full and (record := wan_a14b.reader_record(root)) and record.count == 5 and record.bad is not None:
        return (full,)
    return files, full


def wanted(cache, me=_ME):
    """取得する一式。取得済みの物を使って、残りの少なくなる方にする。"""
    root = snapshot_root(cache, me)
    sets = download_sets(root, me)
    if len(sets) == 1:
        return sets[0]
    files, full = sets
    if files != full and (record := wan_a14b.reader_record(root)) and record.count == 5 and store.files_present(root, full):
        return full
    return min(sets, key=lambda files: store._left(root, files) - held(cache, files, me))


def _open(artifact, start=0):
    repository, revision = artifact.source
    return store._request_stream(replace(artifact, path=artifact.name or artifact.path), start=start, repository=repository, revision=revision)


def download(*, confirmed_revision, cache=None, progress=None, cancel=None, files=None, me=_ME):
    """同意をもらったあとにだけ呼ぶ。全部を照合できたときだけ、場所を返す。files は、画面が大きさを見せた一式。"""
    if confirmed_revision != me.REVISION:
        raise store.ModelStoreError("公式モデルのこの版の取得を明示的に確認してください。")
    root = snapshot_root(cache, me)
    files = files or wanted(cache, me)
    kept = own(root)
    brought, copied = _bring(root, cache, files, me)
    opened = _near(copied, cancel)
    try:
        checked = store._install(root, files, opened, progress, cancel, resume=opened)
    except store.ModelInvalidError as exc:
        # つなげた物が壊れていた。利用者が置いた物ではないので、つなぎを外し、その分を取得する
        broken = [path for path in brought if path in exc.paths]
        if not broken:
            raise
        for path in broken:
            path.unlink()
        checked = store._install(root, files, opened, progress, cancel, resume=opened)
    _gather(_home(cache, me), kept, me)
    root = snapshot_root(cache, me)  # 書けない保存先では、代わりの場所に入っている
    _download_reader_choice(root, tuple(files), checked, cancel, me)
    return root


def _download_reader_choice(root, files, checked, cancel, me):
    """取得時の SHA 照合の控えを、そのまま文を読む一式の選択に引き継ぐ。"""
    store._cancelled(cancel)
    primary, full = _sets(root, me)
    if files not in (primary, full) or len(checked) != len(files) or any(
            state.artifact != item or state.path != root / item.path or state.status != "verified"
            for item, state in zip(files, checked)):
        raise store.ModelStoreError("確認したモデルの保存先または一式が変わりました。モデルの選択を確かめてください。")
    if primary == full:
        return  # 文を読む部品は利用者が選んだ物。公式の控えを更新しない
    count = 3 if files == primary else 5
    record = wan_a14b.reader_record(root)
    owned = own(root)
    if owned and record is None and (count == 3 or not store.files_present(root, primary)):
        return  # 利用者が選んだ重みを、公式モデル全体の照合済みにしない
    # 新しい選択には、取得の SHA 照合を引き継げる物だけを使う。後から stat しただけの値を照合済みにはしない。
    by_path = {state.path: state.identity for state in checked}
    evidence = _model_evidence(root, files, by_path, me)
    bad = (record.bad, record.stamp) if record and count == record.count == 5 and record.bad is not None else (None, None)
    _save_reader_choice(root, count, [list(by_path[path]) for path in wan_a14b.reader_paths(root, count)], cancel, bad,
                        official=evidence if not owned else None)


def downloaded(root, me=_ME):
    """ディスク上に一式があるか。照合状態とは別に、削除するときの物の分類に使う。"""
    return any(store.files_present(root, group) for group in _sets(root, me))


def fetched(root, me=_ME):
    """root に、どちらかの一式がそろっているか。手元の物で足りる分は、無くてよい。中身を読み直さない。"""
    files, full = _sets(root, me)
    if files != full and (record := wan_a14b.reader_record(root)):
        return record.valid and store.files_present(root, files if record.count == 3 else full)
    return any(store.files_present(root, group) for group in (files, full))


MODEL_CHECK = "モデルのファイルはそろっていても、照合の控えが無いか変わっています。もう一度、取得済みを確認してください。"


def _model_evidence(root, files, identities, me):
    """SHA 照合した公式の全ファイルと今の実体が同じか。新しい SHA は計算しない。"""
    evidence = []
    for item in files:
        path = root / item.path
        identity = identities.get(path)
        if identity is None or store.file_identity(path) != identity:
            raise store.ModelStoreError(wan_a14b.READER_CHANGED)
        evidence.append([item.path, item.sha256, list(identity)])
    return dict(revision=me.REVISION, files=evidence)


def readiness(root, me=_ME):
    """取得の量ではなく照合の状態を見る。旧控えの文を読む部品だけではモデル全体を照合済みとは言わない。"""
    root = Path(root)
    primary, full = _sets(root, me)
    present = [group for group in (primary, full) if store.files_present(root, group)]
    if not present:
        return "partial"
    if own(root):
        return "own" if fetched(root, me) else "check"
    record = wan_a14b.reader_record(root)
    if record and record.count == 5 and record.bad is not None and full not in present:
        return "partial"  # 既知破損の 3 が揃っていても、選んだ一式はまだ揃っていない
    if not record or not record.valid or record.model is None:
        return "check"
    group = primary if record.count == 3 else full
    if group not in present:
        return "check"
    try:
        evidence = _model_evidence(root, group, {root / item.path: store.file_identity(root / item.path) for item in group}, me)
    except store.ModelStoreError:
        return "check"
    return "verified" if record.model == evidence else "check"


def ready(root, me=_ME):
    return readiness(root, me) in ("verified", "own")


def require_ready(root, me=_ME):
    """アプリが管理するモデルの作成入口。中身を読むのは明示照合の段だけ。"""
    require_complete(root, me)
    if not ready(root, me):
        raise store.ModelStoreError(MODEL_CHECK)


def _save_reader_choice(root, count, stamps, cancel, bad=(None, None), official=None):
    """確認した一式を、別の作成プロセスにも渡す。不正な古い控えは照合した後だけ置き換える。"""
    name, stamp = bad
    if (name is not None and (stamp is None or wan_a14b.reader_stamp(root / "text_encoder" / name) != stamp)
            or any(value is None for value in stamps) or [wan_a14b.reader_stamp(path) for path in wan_a14b.reader_paths(root, count)] != stamps):
        raise store.ModelStoreError(wan_a14b.READER_CHANGED)
    if official is not None and any(store.file_identity(root / name) != tuple(identity) for name, _sha, identity in official["files"]):
        raise store.ModelStoreError(wan_a14b.READER_CHANGED)
    store._cancelled(cancel)
    if (record := wan_a14b.reader_record(root)) and record.count == count and (record.bad, record.stamp) == bad and record.valid and record.model == official:
        return  # 前の控えをそのまま使える。読み取り専用の保存先でも選び直せる
    part = None
    try:
        with tempfile.NamedTemporaryFile(dir=root, prefix=".reader-choice-", suffix=".tmp", delete=False, mode="w", encoding="utf8") as out:
            part = Path(out.name)
            json.dump(dict(version=1, count=count, bad=name, stamp=stamp, files=stamps, model=official), out)
        store._cancelled(cancel)
        os.replace(part, root / wan_a14b.READER_CHOICE)
    except OSError as exc:
        raise store.ModelStoreError("照合した文を読む部品の控えを保存できません。モデルの保存先に書き込めるか確認してください。") from exc
    finally:
        if part is not None:
            with suppress(OSError):
                part.unlink(missing_ok=True)


def verified_root(cache=None, *, cancel=None, me=_ME):
    """通信をせずに、中身まで照合する。画面のスレッドからは呼ばない。"""
    root = snapshot_root(cache, me)
    files, full_files = _sets(root, me)
    owned = own(root)
    for role, path in owned.items():  # 公式の照合の値が無い物なので、見出しが正しく読めるかだけを見る
        if me.recognize(path) != role:
            raise store.ModelStoreError(wan_a14b.OWN_BROKEN.format(path))
    primary, full = wan_a14b.reader_paths(root, 3), wan_a14b.reader_paths(root, 5)
    full_present = files != full_files and store.files_present(root, full_files)
    record = wan_a14b.reader_record(root) if files != full_files else None
    seen, stamps, identities = set(), {}, {}

    def verify(group):
        for artifact in group:
            if artifact in seen:
                continue  # 共通の部品を 2 回読み直さない
            path = root / artifact.path
            reader = path in primary or path in full
            before = wan_a14b.reader_stamp(path) if reader else None
            result = store._check(root, artifact, cancel)
            after = wan_a14b.reader_stamp(path) if reader else None
            if result.status != "verified":
                return artifact, before if before == after else None
            seen.add(artifact)
            identities[path] = result.identity
            if reader:
                stamps[path] = list(result.identity) if result.identity is not None and before == after else None
        return None

    def fail(artifact):
        raise store.ModelStoreError(f"{me.TITLE} のファイルが揃っていません: {artifact.path}")

    def save(count, group, bad=(None, None)):
        if files == full_files:  # 利用者の reader を使うときは公式の控えを作らない
            return
        if owned and record is None and bad[0] is None:
            return
        evidence = _model_evidence(root, group, identities, me) if not owned else None
        paths = primary if count == 3 else full
        _save_reader_choice(root, count, [stamps[path] for path in paths], cancel, bad, official=evidence)

    if record and record.count == 5 and record.bad is not None and full_present:
        bad = (record.bad, record.stamp)
    elif not store.files_present(root, files) and full_present:
        if failed := verify(full_files):
            fail(failed[0])
        save(5, full_files)
        return root
    elif failed := verify(files):
        artifact, stamp = failed
        if not full_present or root / artifact.path not in primary or stamp is None:
            fail(artifact)
        bad = (Path(artifact.path).name, stamp)
    else:
        save(3, files)
        return root
    if failed := verify(full_files):
        fail(failed[0])
    save(5, full_files, bad)
    return root


def select_root(cache=None, *, cancel=None, me=_ME):
    """使うと選ぶだけなら、すでに全照合が済んだ一式を読み直さない。"""
    root = snapshot_root(cache, me)
    store._cancelled(cancel)
    if readiness(root, me) == "verified":
        require_ready(root, me)
        store._cancelled(cancel)
        return root
    return verified_root(cache, cancel=cancel, me=me)


def require_complete(root, me=_ME):
    """作成のたびに、大きさと確認した控えを見る。中身を読み直さない。"""
    files, full_files = _sets(root, me)
    if files != full_files and (record := wan_a14b.reader_record(root)):
        if not record.valid:
            raise store.ModelStoreError(wan_a14b.READER_CHANGED)
        store.require_sizes(root, files if record.count == 3 else full_files, me.TITLE)
    elif not store.files_present(root, full_files):
        store.require_sizes(root, files, me.TITLE)
