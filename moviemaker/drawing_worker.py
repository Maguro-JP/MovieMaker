"""Create new drawings using the actual reference image and the motion brief."""
from pathlib import Path
import hashlib
import json


def resized(pic, size):
    from PIL import Image, ImageOps
    return ImageOps.pad(pic, size, Image.Resampling.LANCZOS, color=pic.getpixel((0,0)))


def local_frames(source, cfg, stage, translate, turbo_model):
    import gc
    import torch
    torch.set_num_threads(2)
    # 文に切るのは translate の役目。ここで切ると、「4秒」だけの文で失敗し、文ごとにモデルを読み直す。
    prompt = translate(cfg["prompt"])
    pipe, device, _ = turbo_model(image_input=True)
    w,h = cfg["size"]
    size = tuple(max(64,round(x*512/max(w,h)/8)*8) for x in (w,h))
    image = resized(source,size)
    steps = ("starting pose, before moving", "starting the motion", "mid gesture", "final pose")
    with torch.inference_mode():
        texts = [pipe.encode_prompt(f"{phase}, same character and clothing, {prompt}", device, 1, False)[0] for phase in steps]
        pipe.text_encoder = None  # 絵を描く間は使わない。残すと、メモリーの少ない PC で足りなくなる
        gc.collect()
        for i,text in enumerate(texts):
            stage("原画生成", f"SD-Turbo img2img  {i+1}/4")
            yield pipe(prompt_embeds=text, image=image, strength=0.5, num_inference_steps=2,
                       guidance_scale=0, generator=torch.Generator(device=device).manual_seed(cfg["seed"])).images[0]


def draw(cfg, stage, translate, turbo_model):
    from PIL import Image, ImageOps
    from io import BytesIO
    folder = Path(cfg["folder"])
    data = Path(cfg["reference"]).read_bytes()
    with Image.open(BytesIO(data),formats=["PNG","WEBP","JPEG"]) as pic:
        rgba = ImageOps.exif_transpose(pic).convert("RGBA")
        source = Image.new("RGB",rgba.size,"white")
        source.paste(rgba, mask=rgba.getchannel("A"))
    if cfg["provider"] == "local":
        frames = local_frames(source,cfg,stage,translate,turbo_model)
    elif cfg["provider"] in ("openai","openai_full"):
        frames = cloud_frames(source,cfg,stage)
    else:
        raise ValueError("画像モデルを選択してください。")
    unique = set()
    for i,frame in enumerate(frames):
        pic = resized(frame.convert("RGB"),tuple(cfg["size"]))
        if pic.convert("L").getextrema()[1] < 5:
            error = ValueError("黒い画像が含まれています。")
            error.model_broken = cfg["provider"] == "local"  # 手元のモデルの重みが空になっていても、黒くなる（generate_ai.tell_broken）
            raise error
        unique.add(hashlib.sha256(pic.tobytes()).digest())
        pic.save(folder/f"key{i}.png")
    if len(unique) != (6 if cfg["provider"]=="openai_full" else 4):
        raise ValueError("同じ絵が含まれています。動作の指定を変えてください。")
    info = {k:cfg[k] for k in ("prompt","provider","size","seed")}
    if cfg["provider"] == "openai_full":
        info.update(columns=3,rows=2,model="gpt-image-1.5",model_prompt=full_prompt(cfg["prompt"]))
    info["source_sha256"] = hashlib.sha256(data).hexdigest()
    (folder/"request.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")


def sheet_prompt(prompt):
    return ("Use the attached artwork as the exact character design reference. Draw four "
            "consecutive key poses for ONE continuous shot, as a borderless 2 by 2 animation sheet. "
            "Four equal cells touching at the exact center, reading order top left, top right, "
            "bottom left, bottom right. Show the start, onset, midpoint, and end of the requested action. "
            "Preserve facial features, age, hair, costume details, colors and drawing style in every cell. "
            "Same scale, camera position, background and lighting. No lettering, numbers, frames, "
            "gutters or watermarks. Action and direction: " + prompt)


def full_prompt(prompt):
    return ("Use the attached artwork as the character design. Draw a borderless 3:2 landscape "
            "animation keyframe sheet of exactly THREE columns and TWO rows of equal square cells, "
            "left to right then top to bottom. Six consecutive distinct poses of one continuous "
            "full-body action. Spread the action into small steps including anticipation, onset, "
            "mid-motion, apex, follow-through and settling. Keep camera and scale locked. "
            "Preserve face, hairstyle, anatomy, number of limbs and costume details throughout. "
            "Keep the soles registered when standing. Include every extremity with white margins, "
            "flat white background, no grid lines, shadows, labels or text. Action: " + prompt)


def cloud_frames(source,cfg,stage):
    import base64
    import os
    import secrets
    import urllib.request
    import urllib.error
    from io import BytesIO
    from PIL import Image
    token = os.environ.get("OPENAI_API_KEY","").strip()
    if not token:
        raise ValueError("OpenAI の画像編集には OPENAI_API_KEY を設定して再起動してください。")
    image = BytesIO()
    source.save(image,format="PNG")
    if image.tell() > 49_000_000:
        raise ValueError("資料絵を縮小してください。")
    w,h = cfg["size"]
    full = cfg["provider"] == "openai_full"
    columns = 3 if full else 2
    boundary = secrets.token_hex(20)
    fields = dict(model="gpt-image-1.5",input_fidelity="high",quality="high",output_format="png",
                  size="1536x1024" if full else "1024x1024" if w==h else "1536x1024" if w>h else "1024x1536",
                  prompt=full_prompt(cfg["prompt"]) if full else sheet_prompt(cfg["prompt"]))
    body = bytearray()
    for k,v in fields.items():
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="image[]"; filename="reference.png"\r\nContent-Type: image/png\r\n\r\n'.encode())
    body.extend(image.getvalue())
    body.extend(f'\r\n--{boundary}--\r\n'.encode())
    request = urllib.request.Request("https://api.openai.com/v1/images/edits",data=bytes(body),
        headers={"Authorization":f"Bearer {token}","Content-Type":f"multipart/form-data; boundary={boundary}"})
    stage("OpenAI",f"資料絵と動作を送信し、{columns*2}コマの原画を生成中")
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            raw = json.load(response)["data"][0]["b64_json"]
    except urllib.error.HTTPError as exc:
        message = {401:"API キーを確認してください。",429:"利用上限または残高を確認してください。",
                   403:"画像モデルの利用権限を確認してください。"}.get(exc.code,"画像と依頼内容を確認してください。")
        raise ValueError(f"画像編集 API ({exc.code}) {message}") from None
    except (TimeoutError, urllib.error.URLError, KeyError, IndexError, ValueError):
        raise ValueError("画像編集 API の応答を取得できませんでした。再送信前に利用状況を確認してください。") from None
    with Image.open(BytesIO(base64.b64decode(raw,validate=True)), formats=["PNG"]) as sheet:
        sheet = sheet.convert("RGB")
        sheet.save(Path(cfg["folder"])/"sheet.png")
        width,height = sheet.size
        if min(width,height)<256:
            raise ValueError("原画シートが小さすぎます。")
        for y in range(2):
            for x in range(columns):
                margin = 0 if full else 2
                yield sheet.crop((x*width//columns+margin,y*height//2+margin,
                                  (x+1)*width//columns-margin,(y+1)*height//2-margin))
