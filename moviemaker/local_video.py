"""Recognize native Diffusers video folders without loading tensors or executing code."""
import json
import re
from pathlib import Path

NAMES = {"wan22":"Wan 2.2","vace":"Wan VACE","ltx":"LTX-Video","wan":"Wan 2.1 文章"}
ENV_KEYS = {"wan22":"MOVIEMAKER_WAN22","vace":"MOVIEMAKER_VACE","ltx":"MOVIEMAKER_LTX","wan":"MOVIEMAKER_WAN"}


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


def identify(folder):
    root = Path(folder)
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
        # 取得が途中で止まった空の重みは、生成の読み込みまで持ち越さず、登録で断る
        if any(_empty(path) for path in weights or ()):
            raise ValueError(f"{name} の重みが空（0 バイト）です。モデル一式を取得し直してください。")
    if engine == "ltx":
        _validate_ltx_shards(root)
    return engine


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
        elif profile == "vace13-diffusers":
            from . import vace_model_store as store
            expected = "vace"
        else:
            raise ValueError("管理対象のモデルの選択を確認してください。")
        root = Path(path).resolve() if path else None
        if (config.get("engine") != expected or root is None or len(root.parents) < 3
                or root != store.snapshot_root(root.parents[2])):
            raise ValueError("管理対象のモデルの保存先を確認してください。")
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
            raise ValueError("取得済みのモデルが壊れています。ヘルプメニューの「モデル一覧…」で取得し直してください。") from exc
        env[ENV_KEYS[engine]] = str(Path(path).resolve())
        if profile == "wan22-diffusers":
            env["HF_HUB_OFFLINE"] = "1"
        elif profile == "wan21-diffusers":
            env["HF_HUB_OFFLINE"] = "1"
            env["MOVIEMAKER_WAN_LOCAL_ONLY"] = "1"
        elif profile == "vace13-diffusers":
            env["HF_HUB_OFFLINE"] = "1"
            env["MOVIEMAKER_VACE_LOCAL_ONLY"] = "1"
