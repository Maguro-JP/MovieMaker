"""Recognize native Diffusers video folders without loading tensors or executing code."""
import json
import os
import re
from pathlib import Path

NAMES = {"wan14":"Wan 2.2 A14B","wan14i":"Wan 2.2 A14B 画像","h3":"MiniMax H3","wan22":"Wan 2.2","vace":"Wan VACE","ltx":"LTX-Video","wan":"Wan 2.1 文章"}
ENV_KEYS = {"wan14":"MOVIEMAKER_WAN14","wan14i":"MOVIEMAKER_WAN14_PICTURE","h3":"MOVIEMAKER_H3","wan22":"MOVIEMAKER_WAN22","vace":"MOVIEMAKER_VACE","ltx":"MOVIEMAKER_LTX","wan":"MOVIEMAKER_WAN"}


def _validate_ltx_shards(root):
    for component, stem in (
        ("transformer", "diffusion_pytorch_model"),
        ("text_encoder", "model"),
        ("vae", "diffusion_pytorch_model"),
    ):
        directory = root / component
        index = directory / f"{stem}.safetensors.index.json"
        error = f"LTX-Video: {component} の分割モデルが不完全です。"
        pattern = re.compile(rf"{re.escape(stem)}-([0-9]{{5}})-of-([0-9]{{5}})\.safetensors")
        try:
            with index.open("rb") as stream:
                metadata = stream.read(8 * 1024 * 1024 + 1)
        except FileNotFoundError:
            if not (directory / f"{stem}.safetensors").is_file() and any(
                pattern.fullmatch(path.name) for path in directory.glob(f"{stem}-*-of-*.safetensors")
            ):
                raise ValueError(f"{error} インデックスがありません。") from None
            continue
        except OSError as exc:
            raise ValueError(f"{error} インデックスを読めません。") from exc

        try:
            if len(metadata) > 8 * 1024 * 1024:
                raise ValueError("oversized model index")
            obj = json.loads(metadata)
            weights = obj.get("weight_map") if isinstance(obj, dict) else None
            if not isinstance(weights, dict) or not weights:
                raise ValueError("invalid weight map")
            ordinals, totals = set(), set()
            for name in set(weights.values()):
                match = pattern.fullmatch(name) if isinstance(name, str) else None
                if not match:
                    raise ValueError("invalid shard name")
                ordinal, total = map(int, match.groups())
                ordinals.add(ordinal)
                totals.add(total)
                shard = directory / name
                if not shard.is_file() or shard.stat().st_size <= 0:
                    raise ValueError("missing or empty shard")
            if len(totals) != 1:
                raise ValueError("inconsistent shard totals")
            total = next(iter(totals))
            if len(ordinals) != total or min(ordinals) != 1 or max(ordinals) != total:
                raise ValueError("missing shard index")
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(error) from exc


def _empty(path):
    try:
        return path.stat().st_size == 0
    except OSError:
        return True


# 部品ごとの、重みのファイルの名前（拡張子の前まで）
_WEIGHT_STEMS = {"transformer": "diffusion_pytorch_model", "vae": "diffusion_pytorch_model", "text_encoder": "model"}


def _loaded_weights(component, name):
    """生成のときに読み込まれる重みのファイル。名前が決まりと違って決められないときは空。

    生成は variant を指定せず、safetensors だけを読む。そのとき diffusers の部品（transformer、vae）は、
    索引（….safetensors.index.json）があれば分割された重みを、無ければ単体の重みを読む。
    transformers の部品（text_encoder）は、単体の重みがあればそれを、無ければ索引の分割を読む。
    横にある別の名前のファイル（variant つき、古い重み）は読まれないので、ここには入れない。
    """
    stem = _WEIGHT_STEMS[name]
    single = component / f"{stem}.safetensors"
    index = component / f"{stem}.safetensors.index.json"
    for path in ((single, index) if name == "text_encoder" else (index, single)):
        if not path.is_file():
            continue
        if path is single:
            return [single]
        try:
            shards = set(json.loads(index.read_text(encoding="utf8"))["weight_map"].values())
            # The loaders resolve names relative to the component, including
            # shards in a sibling folder. A directory is not a weight file.
            return sorted(component / shard for shard in shards
                          if isinstance(shard, str)
                          and ((component / shard).is_file()
                               or ((component / shard).is_symlink() and not (component / shard).exists())))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return []
    # リンク先の無い単体の重みは、ファイルとして見えないが、読み込みではこの名前が使われる
    if single.is_symlink():
        return [single]
    # 索引の無い分割は、取得が途中で止まった跡として、空の物があれば断る
    return sorted(component.glob(f"{stem}-[0-9]*-of-[0-9]*.safetensors"))


def _configured_encoder_weight(component):
    try:
        config = json.loads((component / "config.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    return config.get("transformers_weights") if isinstance(config, dict) else None


def _unusable_weights(component, name, weights):
    """読み込めない重み（0 バイト、リンク先が無い）。読み込める重みがあって登録できるときは空。"""
    if name == "text_encoder" and _configured_encoder_weight(component) is not None:
        # The explicitly selected file supersedes the default; _missing_text validates it.
        return []
    loaded = _loaded_weights(component, name)
    if loaded:
        return [path for path in loaded if _empty(path)]
    # どれを読むか決められない置き方では、中身のある重みが 1 つも無いときだけ断る
    return list(weights) if all(_empty(path) for path in weights) else []


def _unusable_text(name, paths):
    names = "、".join(path.name for path in sorted(paths)[:3])
    more = f"、ほか {len(paths) - 3} 件" if len(paths) > 3 else ""
    if all(path.is_symlink() and not path.exists() for path in paths):
        return f"{name} の重み {names}{more} のリンク先がありません。モデル一式を取得し直してください。"
    return f"{name} の重み {names}{more} が空（0 バイト）です。モデル一式を取得し直してください。"


_RESELECT = "そろったモデルフォルダーを選び直すか、ヘルプメニューの「モデル一覧…」で取得してください。"


def _listed(names):
    return "、".join(names[:3]) + (f"、ほか {len(names) - 3} 件" if len(names) > 3 else "")


def _explicit_encoder_problem(component, filename):
    name = "text_encoder"
    invalid = f"{name} の設定 transformers_weights の重み名が正しくありません。{_RESELECT}"

    def path_for(value):
        # A model folder must supply the named files; do not follow arbitrary path names in config/index.
        if not isinstance(value, str) or not value.endswith((".safetensors", ".safetensors.index.json")):
            raise ValueError("invalid weight filename")
        relative = Path(value)
        if relative.is_absolute() or relative.drive or ".." in relative.parts:
            raise ValueError("weight filename outside component")
        return component / relative

    try:
        path = path_for(filename)
    except (ValueError, TypeError):
        return invalid

    def missing_file(file):
        try:
            return not file.is_file() or _empty(file)
        except (OSError, ValueError):
            return True

    def problem(file):
        return f"{name} の重み {name}/{file.relative_to(component).as_posix()} が無いか空です。{_RESELECT}"

    if missing_file(path):
        return problem(path)
    if not filename.endswith(".safetensors.index.json"):
        return ""
    try:
        with path.open("rb") as stream:
            raw = stream.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("oversized weight index")
        index = json.loads(raw)
        weights = index["weight_map"]
        if not isinstance(index["metadata"], dict) or not isinstance(weights, dict) or not weights:
            raise ValueError("invalid weight index")
        shards = [path_for(v) for v in set(weights.values())]
        if any(not file.name.endswith(".safetensors") for file in shards):
            raise ValueError("invalid shard filename")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return f"{name} の重みのインデックス {name}/{path.relative_to(component).as_posix()} を読めません。{_RESELECT}"
    for file in sorted(shards):
        if missing_file(file):
            return problem(file)
    return ""


def _missing_text(component, name):
    """生成の読み込みが、ファイルが足りずに止まる置き方の、断る文。読み込みに進める置き方では空。

    読み込みは、決まった名前の単体の重みか、索引と、そこに書かれた分割の全部を求める（順は _loaded_weights と同じ）。
    別の名前（variant つき）の重みだけ、索引の無い分割だけ、読めない索引、欠けた分割では、登録できても
    生成のたびに止まるので、足りないファイルの場所（モデルフォルダーから見た場所）を添えて、登録で断る。
    """
    stem = _WEIGHT_STEMS[name]
    single = component / f"{stem}.safetensors"
    index = component / f"{stem}.safetensors.index.json"
    if name == "text_encoder":
        # transformers は、設定の transformers_weights に書かれた名前の重みを、決まった名前より先に読む
        filename = _configured_encoder_weight(component)
        if filename is not None:
            return _explicit_encoder_problem(component, filename)
    if index.is_file() and not (name == "text_encoder" and single.is_file()):
        try:
            listed = json.loads(index.read_text(encoding="utf8"))
            shards = sorted(set(listed["weight_map"].values()))
            # 読み込みは、metadata と weight_map を辞書として、分割の名前を文字列として使う
            if not (isinstance(listed["metadata"], dict) and isinstance(listed["weight_map"], dict)
                    and shards and all(isinstance(shard, str) for shard in shards)):
                raise TypeError("unusable model index")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return f"{name} の重みのインデックス {name}/{index.name} を読めません。{_RESELECT}"
        def is_file(path):
            try:
                return path.is_file()
            except (OSError, ValueError):
                return False
        missing = [f"{name}/{shard}" for shard in shards if not is_file(component / shard)]
        if missing:
            return f"{name} の重み {_listed(missing)} がありません。{_RESELECT}"
        empty = [f"{name}/{shard}" for shard in shards if _empty(component / shard)]
        return f"{name} の重み {_listed(empty)} が空（0 バイト）です。{_RESELECT}" if empty else ""
    if single.is_file():
        return ""
    if any(component.glob(f"{stem}-[0-9]*-of-[0-9]*.safetensors")):
        return f"{name} の分割された重みのインデックス {name}/{index.name} がありません。{_RESELECT}"
    others = sorted(path.name for path in component.glob("*.safetensors") if path != single)
    other = f"別の名前の重み（{_listed(others)}）は読み込めません。" if others else ""
    return f"{name} の重み {name}/{single.name} がありません。{other}{_RESELECT}"


def _unready_part_text(root):
    """tokenizer の語彙か、scheduler の設定が無いか空のときの、断る文。読み込みに進めるときは空。

    どちらもフォルダーだけがあると登録でき、作成のたびに、モデルの読み込みで英語のエラーになる。
    語彙は、決まった名前のほかの置き方（版の付いた名前など）も読み込めるので、語彙らしいファイルが 1 つでもあれば断らない。
    """
    vocabulary = [path for path in (root/"tokenizer").iterdir()
                  if path.suffix == ".model" or path.name.startswith("vocab")
                  or path.name.startswith("tokenizer") and path.suffix == ".json" and path.name != "tokenizer_config.json"]
    settings = root/"scheduler"/"scheduler_config.json"
    for text, paths in (("tokenizer の語彙のファイル（tokenizer/spiece.model か tokenizer/tokenizer.json）", vocabulary),
                        ("scheduler の設定 scheduler/scheduler_config.json ", [settings] if settings.is_file() else [])):
        if not paths:
            return f"{text}がありません。{_RESELECT}"
        if all(_empty(path) for path in paths):
            return f"{text}が空（0 バイト）です。{_RESELECT}"
    return ""


def identify(folder):
    root = Path(folder)
    from . import wan_a14b, wan_a14b_model_store, wan_i2v_model_store
    if (root/wan_a14b.HIGH).is_file() or (root/wan_a14b.OWN).is_file():
        # アプリが取得した Wan 2.2 A14B（大きい重みは、手元のファイルを使うことがある）。配布元が分かれた物を、このアプリの並びで置いてあるので、Diffusers の決まりでは見ない
        try:  # 置き場の名前ではなく、重みの形で見分ける。別の名前のディレクトリへ移した一式も、取り違えない
            picture = wan_a14b._from_picture(root)
        except (OSError, ValueError, KeyError):
            picture = wan_i2v_model_store.REPOSITORY.replace("/", "--") in root.parts
        try:
            (wan_i2v_model_store if picture else wan_a14b_model_store).require_complete(root)
        except RuntimeError as exc:
            raise ValueError(f"{exc}{_RESELECT}") from exc
        return "wan14i" if picture else "wan14"
    from . import minimax_h3_model_store
    if (root/minimax_h3_model_store.MAIN).is_file():
        try:
            minimax_h3_model_store.require_complete(root)
        except RuntimeError as exc:
            raise ValueError(f"{exc}{_RESELECT}") from exc
        return "h3"
    try:
        index = json.loads((root/"model_index.json").read_text(encoding="utf8"))
        cfg = json.loads((root/"transformer"/"config.json").read_text(encoding="utf8"))
    except (OSError,ValueError) as exc:
        raise ValueError("model_index.json と transformer/config.json のある Diffusers フォルダーを選んでください。") from exc
    if not isinstance(index,dict) or not isinstance(cfg,dict):
        raise ValueError("モデルの設定ファイルを確認してください。")
    pipeline = index.get("_class_name")
    transformer = cfg.get("_class_name")
    if pipeline in ("LTXPipeline","LTXImageToVideoPipeline","LTXConditionPipeline") and transformer=="LTXVideoTransformer3DModel":
        engine = "ltx"
    elif pipeline=="WanVACEPipeline" and transformer=="WanVACETransformer3DModel":
        engine = "vace"
    elif pipeline in ("WanPipeline","WanImageToVideoPipeline") and transformer=="WanTransformer3DModel":
        if cfg.get("in_channels")==48 and index.get("transformer_2") in (None,[None,None]):
            engine = "wan22"
        elif cfg.get("in_channels")==16 and pipeline=="WanPipeline":
            engine = "wan"
        else:
            raise ValueError("Wan 2.2 TI2V 5B または Wan 2.1 T2V の構成を選んでください。")
    else:
        raise ValueError("この動画モデルの構成には対応していません。")
    for name in ("tokenizer","scheduler","transformer","vae","text_encoder"):
        component = root/name
        weights = list(component.glob("*.safetensors")) if name in ("transformer","vae","text_encoder") else None
        if not component.is_dir() or weights == []:
            raise ValueError(f"{name} が不足しています。モデル一式を確認してください。")
        # 取得が途中で止まった空の重みは、生成の読み込みまで持ち越さず、登録で断る。
        # 読み込まれないファイルが空なだけでは断らない（消しても取得し直しても、利用者には直せないため）
        unusable = _unusable_weights(component, name, weights) if weights else ()
        if unusable:
            raise ValueError(_unusable_text(name, unusable))
    if engine == "ltx":
        _validate_ltx_shards(root)
    for name in _WEIGHT_STEMS:
        missing = _missing_text(root/name, name)
        if missing:
            raise ValueError(missing)
    unready = _unready_part_text(root)
    if unready:
        raise ValueError(unready)
    return engine


class ModelDamaged(ValueError):
    """取得済みの公式モデルの、設定か重みを読めない。大きさは合っているので、中身が壊れている。"""


def use_fetched(config, env, cache):
    """読み込み元の決まっていない作り方（短編、動画編集）に、アプリで取得した公式モデルを使わせる。

    渡さないと、同意をもらって取得した物があるのに、作業の処理が同じ物をもう一度取りに行く。
    """
    from importlib import import_module
    engine = config.get("engine")
    engine = "vace" if engine == "vace_cpu" else engine
    name = {"wan14": "wan_a14b", "wan14i": "wan_i2v", "wan": "wan21", "wan22": "wan22", "vace": "vace"}.get(engine)
    if name is None or config.get("model_path") or env.get(ENV_KEYS[engine]):
        return
    store = import_module(f"{__package__}.{name}_model_store")
    try:
        root = store.snapshot_root(cache)
        store.require_complete(root)
    except (OSError, RuntimeError):
        return
    env[ENV_KEYS[engine]] = str(root)


# Hugging Face のモデルの名前（作った人/モデル）。環境変数には、フォルダーのほかに、これも書ける
_HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")


def _check_wan_setting(value):
    """環境変数 MOVIEMAKER_WAN に書かれたモデルを、作成のプロセスが読み込む前に確かめる。使えなければ ValueError。

    確かめずに渡すと、読み込みの部品の英語のエラーがそのまま画面に出て、どの設定を直せばよいかが分からない。
    Wan 2.2 の場所も指定できるので、どちらの Wan も通す。
    """
    name = ENV_KEYS["wan"]
    action = "正しい場所に直すか、この環境変数を消して、アプリを開き直してください。"
    if not os.path.isdir(value):
        if _HUB_ID.fullmatch(value):
            return
        raise ValueError(f"環境変数 {name} に書かれたモデルの場所「{value}」がありません。{action}")
    try:
        engine = identify(value)
    except ValueError as exc:
        raise ValueError(f"環境変数 {name} に書かれたモデル「{value}」を使えません。{exc}{action}") from exc
    if engine not in ("wan", "wan22"):
        raise ValueError(f"環境変数 {name} に書かれたモデル「{value}」は {NAMES[engine]} なので、Wan 2.1 の作成には使えません。{action}")


def configure(config, env):
    path = config.get("model_path")
    profile = config.get("model_profile")
    if profile:
        if profile == "ltx-0.9.5":
            from . import ltx_model_store as store
            expected = "ltx"
        elif profile == "wan22-diffusers":
            from . import wan22_model_store as store
            expected = "wan22"
        elif profile == "wan21-diffusers":
            from . import wan21_model_store as store
            expected = "wan"
        elif profile == "wan22-a14b":
            from . import wan_a14b_model_store as store
            expected = "wan14"
        elif profile == "wan22-i2v-a14b":
            from . import wan_i2v_model_store as store
            expected = "wan14i"
        elif profile == "vace13-diffusers":
            from . import vace_model_store as store
            expected = "vace"
        else:
            raise ValueError("管理対象のモデルの選択を確認してください。")
        root = Path(path).resolve() if path else None
        home = store.snapshot_root(root.parents[2]) if root is not None and len(root.parents) >= 3 else None
        # 選んだあとに、保存先に書けなくなって別の場所へ取得し直した物は、その場所から読む（最後の 3 つのフォルダーは同じ）
        if config.get("engine") != expected or home is None or root.parts[-3:] != home.parts[-3:]:
            raise ValueError("管理対象のモデルの保存先を確認してください。")
        root = path = home
        try:
            store.require_complete(root)
        except (OSError, RuntimeError) as exc:
            raise ValueError(str(exc)) from exc
    if path:
        try:
            engine = identify(path)
            if engine != config["engine"]:
                raise ValueError("選択したモデルの種類が変わっています。登録し直してください。")
        except ValueError as exc:
            if not profile:
                raise
            # 取得済みの公式モデルは利用者が選んだフォルダーではないので、選び直しではなく取得し直しを案内する。
            raise ModelDamaged("取得済みのモデルが壊れています。ヘルプメニューの「モデル一覧…」で取得し直してください。") from exc
        env[ENV_KEYS[engine]] = str(Path(path).resolve())
        if profile in ("wan22-diffusers", "wan22-a14b", "wan22-i2v-a14b"):
            env["HF_HUB_OFFLINE"] = "1"
        elif profile == "wan21-diffusers":
            env["HF_HUB_OFFLINE"] = "1"
            env["MOVIEMAKER_WAN_LOCAL_ONLY"] = "1"
        elif profile == "vace13-diffusers":
            env["HF_HUB_OFFLINE"] = "1"
            env["MOVIEMAKER_VACE_LOCAL_ONLY"] = "1"
    elif config.get("engine") == "wan" and env.get(ENV_KEYS["wan"]):
        _check_wan_setting(env[ENV_KEYS["wan"]])
