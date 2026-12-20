"""Run inside the experimental Windows CP314 venv; never loads model weights."""
import argparse
from importlib import import_module
from importlib.metadata import version
import os
from pathlib import Path
import struct
import sys
import sysconfig

PINS = {"torch": "2.9.1+cu128", "torchvision": "0.24.1+cu128",
        "diffusers": "0.37.1", "transformers": "4.57.6"}
MODULE = "diffusers.pipelines.hunyuan_video1_5"
CLASSES = ("HunyuanVideo15Pipeline", "HunyuanVideo15ImageToVideoPipeline")


class CheckError(ValueError):
    """Display-safe check failure, independent of third-party exceptions."""


def matching_windows_venv(slot):
    return (sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 14)
            and sys.platform == "win32" and sysconfig.get_platform() == "win-amd64"
            and struct.calcsize("P") == 8 and not sysconfig.get_config_var("Py_GIL_DISABLED")
            and Path(sys.base_prefix).resolve() != slot and Path(sys.prefix).resolve() == slot)


def check(slot, *, check_venv=matching_windows_venv, metadata=version, load=import_module):
    slot = Path(slot)
    if not slot.is_absolute():
        raise CheckError("Expected the absolute path of the experimental venv.")
    slot = slot.resolve()
    if not check_venv(slot):
        raise CheckError("Selected interpreter is not the expected Windows x64 CPython 3.14 venv.")
    for package, expected in PINS.items():
        if metadata(package) != expected:
            raise CheckError(f"Expected {package} {expected}.")
    torch = load("torch")
    if torch.version.cuda != "12.8":
        raise CheckError("Expected the CUDA 12.8 build of PyTorch.")
    load("torchvision")
    load("transformers")
    diffusers = load(MODULE)
    for name in CLASSES:
        cls = getattr(diffusers, name)
        if not cls.__module__.startswith(MODULE + ".") or not callable(getattr(cls, "from_pretrained", None)):
            raise CheckError(f"Could not import {name}.")

    return torch


def check_gpu(torch):
    if not torch.cuda.is_available():
        raise CheckError("NVIDIA CUDA is not available.")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise CheckError("Native GPU BF16 is not supported.")
    # Using .item() synchronizes the actual device result, not just metadata.
    vector = torch.tensor([2.0], dtype=torch.bfloat16, device="cuda")
    if (vector * vector).item() != 4.0:
        raise CheckError("GPU BF16 computation returned an unexpected result.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", required=True)
    parser.add_argument("--gpu", action="store_true", help="also require an actual CUDA BF16 operation")
    args = parser.parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    try:
        torch = check(args.slot)
        if args.gpu:
            check_gpu(torch)
    except Exception as exc:
        # Do not emit raw imports or filesystem paths into setup UI/logs.
        if isinstance(exc, CheckError):
            parser.exit(2, f"{exc}\n")
        parser.exit(2, f"Dependency or GPU check failed ({type(exc).__name__}).\n")
    if args.gpu:
        print("CP314 CUDA BF16 operation verified. Model inference not checked.")
    else:
        print("CP314 dependency imports verified. GPU and model inference not checked.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
