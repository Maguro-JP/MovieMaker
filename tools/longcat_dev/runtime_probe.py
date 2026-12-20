"""Dev-only probe of the baseline LongCat CUDA attention operation, without weights."""
import argparse
from importlib import import_module
import sys


def probe(backend, device_index=0, *, load=import_module):
    try:
        torch = load("torch")
    except Exception:
        return "torch-unavailable"
    if not torch.cuda.is_available() or not 0 <= device_index < torch.cuda.device_count():
        return "cuda-device-unavailable"
    try:
        with torch.cuda.device(device_index):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                return "bf16-unavailable"
            try:
                attention = load("longcat_video.modules.attention")
            except Exception:
                return "upstream-attention-import-failed"
            device = f"cuda:{device_index}"
            with torch.inference_mode():
                # BHSD input as used by the pinned upstream Attention class.
                q = torch.ones((1, 1, 16, 128), device=device, dtype=torch.bfloat16)
                flags = {"enable_flashattn2": backend == "flash2", "enable_xformers": backend == "xformers"}
                model = attention.Attention(128, 1, cp_split_hw=(1, 1), **flags)
                result = model._process_attn(q, q, q, (1, 4, 4))
                torch.cuda.synchronize(device_index)
                if (result.shape != q.shape or result.dtype != q.dtype or result.device != q.device
                        or not torch.allclose(result, q, atol=0.02, rtol=0)):
                    return "attention-output-invalid"
    except Exception:
        return "attention-operation-failed"
    return "attention-probe-passed"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("flash2", "xformers"), default="flash2")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args(argv)
    verdict = probe(args.backend, args.device)
    print(verdict)
    return 0 if verdict == "attention-probe-passed" else 1


if __name__ == "__main__":
    sys.exit(main())
