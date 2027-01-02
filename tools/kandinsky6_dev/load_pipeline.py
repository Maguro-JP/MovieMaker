"""Load only MovieMaker's verified, installed Kandinsky Dev checkpoint."""
from importlib import import_module

from .acquire_model import REPOSITORY, REVISION, snapshot_root
from .model_store import inventory, verify
from .render_request import RenderCancelled

DIFFUSERS_VERSION = "0.43.0"


def load_pipeline(*, cache, gpu_index=0, cancel=None):
    """Load one pipeline inside the dedicated Dev worker, not the stable app.

    Offload between components to limit GPU occupancy. No CPU inference or
    download fallback. Cancel during from_pretrained by ending the worker.
    """
    def check():
        if cancel is not None and cancel():
            raise RenderCancelled("モデルの読み込みを中止しました。")

    check()
    if type(gpu_index) is not int or gpu_index < 0:
        raise ValueError("GPU番号は 0 以上の整数を指定してください。")
    try:
        torch = import_module("torch")
        diffusers = import_module("diffusers")
    except ImportError as error:
        raise RuntimeError("Kandinsky Dev専用の依存関係が見つかりません。") from error
    if diffusers.__version__ != DIFFUSERS_VERSION:
        raise RuntimeError(f"Kandinsky Devには Diffusers {DIFFUSERS_VERSION} が必要です。")
    if not torch.cuda.is_available() or gpu_index >= torch.cuda.device_count():
        raise RuntimeError("指定したCUDA GPUが見つかりません。")
    with torch.cuda.device(gpu_index):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("指定したGPUはBF16の実行に対応していません。")
    manifest = inventory()
    if (manifest["model"], manifest["revision"]) != (REPOSITORY, REVISION):
        raise RuntimeError("Kandinsky Devのモデル一覧が固定版と一致しません。")
    root = snapshot_root(cache)
    check()
    states = verify(root, manifest, check_cancel=check)
    check()
    if not states or any(state != "ready" for state in states.values()):
        raise RuntimeError("Kandinsky Devのモデルが未取得か破損しています。モデル管理で確認してください。")
    pipeline = diffusers.Kandinsky6TI2VAPipeline.from_pretrained(
        str(root), local_files_only=True, use_safetensors=True, torch_dtype=torch.bfloat16
    )
    check()
    pipeline.enable_model_cpu_offload(gpu_id=gpu_index)
    check()
    return pipeline
