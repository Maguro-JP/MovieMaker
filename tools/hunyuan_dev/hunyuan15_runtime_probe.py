"""Offline dependencies and device gate for the dedicated HunyuanVideo Dev slot."""
import json
from importlib import import_module
from importlib.metadata import version
import sys

CHECK = "hunyuan15-runtime-v1"
MODES = {"text":"HunyuanVideo15Pipeline", "image":"HunyuanVideo15ImageToVideoPipeline"}
PINNED = {"torch":"2.7.1+cu128","diffusers":"0.37.1","transformers":"4.57.6"}

def inspect():
    for pkg, expected in PINNED.items():
        if version(pkg) != expected:
            raise RuntimeError(f"{pkg} {expected} が必要です。")
    torch = import_module("torch")
    if torch.version.cuda != "12.8" or not torch.cuda.is_available():
        raise RuntimeError("この専用環境からNVIDIA CUDA 12.8を利用できません。")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("選択中のNVIDIA GPUはネイティブBF16に対応していません。")
    diffusers = import_module("diffusers.pipelines.hunyuan_video1_5")
    # Lazy import resolves the actual class and dependencies; do not construct
    # a pipeline or load private images/model weights.
    from diffusers.utils import is_torch_available, is_transformers_available
    if not is_torch_available() or not is_transformers_available():
        raise RuntimeError("描画モデルに必要なランタイムを読めません。")
    for name in MODES.values():
        cls = getattr(diffusers,name)
        if not cls.__module__.startswith("diffusers.pipelines.hunyuan_video1_5.") or not callable(getattr(cls,"from_pretrained",None)):
            raise RuntimeError(f"{name} を読めません。")

if __name__ == "__main__":
    report = {"check": CHECK, "ready":False, "modes":[]}
    try:
        inspect()
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
    else:
        report.update(ready=True,modes=list(MODES))
    print(json.dumps(report,ensure_ascii=True))
    sys.exit(0 if report["ready"] else 2)
