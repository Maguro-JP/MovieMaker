"""Actions 用: 指示文からキーフレームを count 枚生成し、
atelier.keyframes.v1 一式（manifest.json + 工程として並ぶ絵）にして出す。

MovieMaker リポジトリの tools/ai_generate/gen_keyframes.py に置く物。
出力フォルダ（GEN_OUT）の中身:
  manifest.json   … atelier.keyframes.v1。stages は keyframe-01..NN、
                    final は最後のキーフレーム。MovieMaker の
                    moviemaker.atelier.read_package でそのまま読める。
  01-keyframe.png … 生成した絵（加工なし）
  record.json     … 実際にモデルへ渡した文面（prompt / negative）、
                    枚ごとの seed、実測時間、版、ピークメモリ。
                    「指示が届くか」の照合はこの記録と入力を突き合わせる。

環境変数: GEN_MODEL, GEN_PROMPT, GEN_NEGATIVE, GEN_SEED, GEN_COUNT,
GEN_STEPS, GEN_SIZE（幅x高さ）, GEN_OUT（出力フォルダ）。

安全の締め（ローカル側 moviemaker/ai_provider.py と同じ）:
- HF へ触れる前に HF_HUB_DISABLE_XET=1 / HF_HUB_DISABLE_TELEMETRY=1 を
  プロセス内で設定する（ワークフロー側でも設定済み。二重の締め）。
- from_pretrained には use_safetensors=True を明示する。safetensors が
  無いモデルは読み込みエラーで止まる。
- trust_remote_code は渡さない（有効にしない）。
- アップロード系の呼び出しは無い。生成物はワークフローの
  upload-artifact が GitHub 内に置くだけ。

失敗した場合は、起きた例外を record.json に残して終了コード 3 で終わる
（事実の記録用。ワークフロー側は if: always() で artifact を残す）。
"""
import json
import os
import resource
import sys
import time
from pathlib import Path

# HF へ触れる部品（huggingface_hub / diffusers）を import する前に設定する。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def write_package(out: Path, prompt: str, model_id: str,
                  frames: list[tuple[int, object]]) -> dict:
    """生成した絵の並びを atelier.keyframes.v1 一式として書く。

    frames は (seed, PIL.Image) の並び。戻り値は manifest の dict。
    """
    out.mkdir(parents=True, exist_ok=True)
    stages = []
    for i, (_seed, image) in enumerate(frames, start=1):
        fname = f"{i:02d}-keyframe.png"
        image.save(out / fname)
        stages.append({"name": f"keyframe-{i:02d}", "file": fname})
    w, h = frames[0][1].size
    manifest = {
        "format": "atelier.keyframes.v1",
        "request": prompt,
        "size": [w, h],
        "source": f"MovieMaker ai-generate (GitHub Actions, {model_id})",
        "stages": stages,
        "final": stages[-1]["file"],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return manifest


def main() -> int:
    out = Path(os.environ.get("GEN_OUT", "gen-out"))
    out.mkdir(parents=True, exist_ok=True)
    model_id = os.environ.get(
        "GEN_MODEL", "cagliostrolab/animagine-xl-4.0")
    prompt = os.environ.get("GEN_PROMPT", "")
    negative = os.environ.get("GEN_NEGATIVE", "")
    seed0 = int(os.environ.get("GEN_SEED", "41"))
    count = int(os.environ.get("GEN_COUNT", "4"))
    steps = int(os.environ.get("GEN_STEPS", "20"))
    w, h = (int(x) for x in os.environ.get("GEN_SIZE", "832x1216").split("x"))
    record = {"model": model_id, "prompt": prompt,
              "negative_prompt": negative, "seed_first": seed0,
              "count": count, "steps": steps, "size": [w, h],
              "frames": []}
    try:
        import torch
        import diffusers
        import transformers
        record["versions"] = {"torch": torch.__version__,
                              "diffusers": diffusers.__version__,
                              "transformers": transformers.__version__}
        t0 = time.perf_counter()
        # use_safetensors=True: safetensors が無いモデルはエラーで止める。
        # trust_remote_code は渡さない（有効にしない）。
        pipe = diffusers.AutoPipelineForText2Image.from_pretrained(
            model_id, torch_dtype=torch.float32, use_safetensors=True)
        # enable_model_cpu_offload は加速器（CUDA 等）が前提で、CPU のみの
        # 環境では RuntimeError（requires accelerator, but not found）に
        # なる。Actions 初回実行（ai-generate #1）はこれで失敗した。
        # 加速器が無い環境ではパイプラインをそのまま CPU に置く。
        # 加速器側の分岐は、この作業環境・Actions ランナーとも CPU のみで
        # 実在確認できていないため、どちらの分岐を取ったかを record に残す。
        if torch.cuda.is_available():
            pipe.enable_model_cpu_offload()
            record["placement"] = "model_cpu_offload (accelerator)"
        else:
            pipe = pipe.to("cpu")
            record["placement"] = "cpu"
        record["load_seconds"] = round(time.perf_counter() - t0, 1)
        frames = []
        for i in range(count):
            seed = seed0 + i
            gen = torch.Generator("cpu").manual_seed(seed)
            t1 = time.perf_counter()
            image = pipe(prompt=prompt, negative_prompt=negative,
                         num_inference_steps=steps,
                         width=w, height=h, generator=gen).images[0]
            seconds = round(time.perf_counter() - t1, 1)
            frames.append((seed, image))
            record["frames"].append({"seed": seed, "seconds": seconds})
            print(f"frame {i + 1}/{count} seed={seed} {seconds}s",
                  flush=True)
        write_package(out, prompt, model_id, frames)
        record["ok"] = True
    except Exception as exc:  # noqa: BLE001  事実を残すための捕捉
        record["ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"[:800]
    record["peak_rss_mb"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0)
    (out / "record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False))
    return 0 if record.get("ok") else 3


if __name__ == "__main__":
    raise SystemExit(main())
