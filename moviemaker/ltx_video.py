"""LTX-Video image conditioning, executed in the isolated video worker."""
import json
import os
from pathlib import Path

# ltx_model_store と同じ版に固定する。上流の更新で中身が変わり、生成が壊れるのを防ぐ。
HUB_REPOSITORY = "Lightricks/LTX-Video-0.9.5"
HUB_REVISION = "e58e28c39631af4d1468ee57a853764e11c1d37e"

# 0.9.7 系の、配布元の指定の設定（Diffusers の LTX-Video の文書と、配布元のモデルの説明による）。
# distilled は guidance 1.0 と専用の timesteps が前提で、ほかの値では絵が崩れる。
# 復号の 2 つの値と資料絵に足すノイズは、時刻つきの VAE（0.9.1 以降）向けの指定。
_DECODE_097 = dict(decode_timestep=0.05, decode_noise_scale=0.025, image_cond_noise_scale=0.025)
PRESETS_097 = {
    "dev": dict(num_inference_steps=30, guidance_scale=5.0, guidance_rescale=0.7, **_DECODE_097),
    "distilled": dict(timesteps=[1000, 993, 987, 981, 975, 909, 725, 0.03], guidance_scale=1.0, **_DECODE_097),
}


def variant_097(folder):
    """登録したフォルダーが 0.9.7 系なら "dev" か "distilled"、それ以外は None。

    dev と distilled は設定ファイルが同じで、中身からは見分けられない。配布元の名前
    （LTX-Video-0.9.7-distilled）のままのフォルダーを選ぶ前提で、フォルダーの名前で見分ける。
    """
    root = Path(folder)
    try:
        index = json.loads((root / "model_index.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    if not isinstance(index, dict) or index.get("_class_name") != "LTXConditionPipeline":
        return None
    return "distilled" if any("distill" in name.lower() for name in _names_097(root)) else "dev"


def _names_097(root):
    """dev と distilled の見分けに使う、フォルダーの名前。"""
    names = [root.name]
    if root.parent.name == "snapshots":
        # Hugging Face のキャッシュでは、モデルの名前が snapshots の上のフォルダーにある
        names.append(root.parent.parent.name)
    return names


def steps_097(variant):
    """0.9.7 系の設定のステップ数。timesteps を渡す設定では、その長さで決まる。"""
    preset = PRESETS_097[variant]
    return len(preset["timesteps"]) if "timesteps" in preset else preset["num_inference_steps"]


def registration_note(folder):
    """0.9.7 系のフォルダーを登録したときに添える文。それ以外のフォルダーでは空。

    設定を取り違えても、作成が始まるまで気づけないので、登録の時点で、どちらの設定で使うかと、
    名前で見分けていることを伝える。
    """
    try:
        # 作成の処理は、リンクをたどった先の場所を受け取る（local_video.configure）。同じ場所で見分けて、
        # 文と実際の設定を食い違わせない。
        root = Path(folder).resolve()
    except (OSError, RuntimeError):
        return ""
    variant = variant_097(root)
    if variant is None:
        return ""
    # 選んだフォルダーの名前と、実際に見る名前が違うときは、どの名前を見るかを添える。
    where = ""
    if root.name.lower() != Path(folder).name.lower():
        where += f"見分けに使うのは、リンクをたどった先のフォルダー「{root.name}」の名前です。"
    if len(_names_097(root)) > 1:
        where += ("Hugging Face のキャッシュの中のフォルダーでは、"
                  f"snapshots の上のフォルダー「{root.parent.parent.name}」の名前も見ます。")
    other = ("dev の重みを使うときは、名前に distill が入っていないフォルダーを選んでください。" if variant == "distilled"
             else "distilled の重みを使うときは、名前に distilled を入れたフォルダーを選んでください。")
    return (f"LTX-Video 0.9.7 {variant} の設定（{steps_097(variant)} ステップ）で使います。"
            "dev と distilled は、フォルダーの名前に distill が入っているかで見分けます（大文字と小文字は区別しません）。"
            f"{where}{other}")


def inputs(image, config):
    if not config.get("anchor"):
        return {"image": image}
    from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
    return {"conditions": [LTXVideoCondition(image=image, frame_index=i)
                           for i in (0, config["count"]-1)]}


def infer(config,image,prompt,stage):
    import torch
    managed = config.get("model_profile") == "ltx-0.9.5"
    local = os.getenv("MOVIEMAKER_LTX")
    variant = variant_097(local) if local and not managed else None
    if managed or variant or config.get("anchor"):
        from diffusers import LTXConditionPipeline as Pipeline
        if config.get("anchor"):
            stage("LTX-Video","待機動作の開始と終了に資料絵を指定します")
    else:
        from diffusers import LTXImageToVideoPipeline as Pipeline
    from wan_idle import TEXT_ON_CPU, encode_on_cpu_when_full, negative_for
    from ltx_input import pad_reference
    reference = pad_reference(image, config["size"])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("LTX-Video には BF16 対応 NVIDIA GPU が必要です。")
    if managed and not local:
        raise ValueError("管理対象の LTX-Video 0.9.5 が見つかりません。")
    if local and not (Path(local)/"model_index.json").is_file():
        raise ValueError("MOVIEMAKER_LTX に Diffusers 形式のフォルダーを指定してください。")
    preset = dict(num_inference_steps=50)
    if managed:
        # Upstream recommendations for timestep-aware, non-distilled LTX variants.
        preset.update(decode_timestep=0.05, image_cond_noise_scale=0.025, guidance_scale=5.0)
    elif variant:
        preset = PRESETS_097[variant]
    # timesteps を渡す設定では、ステップ数は timesteps の長さで決まる
    steps = len(preset["timesteps"]) if "timesteps" in preset else preset["num_inference_steps"]
    if variant:
        # どちらの設定で作るかを見せる。名前の付け方で設定が変わるので、違っていれば利用者が気づける
        stage("LTX-Video",f"0.9.7 {variant} の設定（{steps} ステップ）で作ります。モデルを準備しています")
    else:
        stage("LTX-Video","モデルを準備しています")
    pipe = Pipeline.from_pretrained(
        local or HUB_REPOSITORY, torch_dtype=torch.bfloat16,
        use_safetensors=True,local_files_only=bool(local),
        **({} if local else {"revision": HUB_REVISION}))
    pipe.enable_model_cpu_offload()
    encode_on_cpu_when_full(pipe, lambda: stage("LTX-Video", TEXT_ON_CPU))
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)

    def progress(_,index,timestep,args):
        stage("LTX-Video",f"{index+1} / {steps}")
        return args

    w,h = config["size"]
    frames = pipe(**inputs(reference,config),prompt=prompt,negative_prompt=negative_for(prompt),
                  width=w,height=h,num_frames=config["count"],frame_rate=24,
                  callback_on_step_end=progress,
                  generator=torch.Generator("cpu").manual_seed(config["seed"]),output_type="pil",**preset).frames[0]
    if len(frames)!=config["count"]:
        raise ValueError("LTX の生成枚数が指定と一致しません。")
    return frames
