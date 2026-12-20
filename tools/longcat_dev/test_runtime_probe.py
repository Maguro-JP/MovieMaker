from contextlib import nullcontext
from types import SimpleNamespace
import unittest

from tools.longcat_dev.runtime_probe import probe


class RuntimeProbeTest(unittest.TestCase):
    def setup_fake(self, *, cuda=True, bf16=True, result_good=True, fail_kernel=False):
        calls = []
        def tensor(shape, device, dtype):
            return SimpleNamespace(shape=shape, device=device, dtype=dtype)
        def model(*args, **kwargs):
            calls.append(kwargs)
            def attention(q, _k, _v, shape):
                self.assertEqual(shape, (1, 4, 4))
                if fail_kernel:
                    raise RuntimeError("synthetic kernel failure")
                return q if result_good else tensor((1, 1, 1, 128), q.device, q.dtype)
            return SimpleNamespace(_process_attn=attention)
        torch = SimpleNamespace(cuda=SimpleNamespace(
            is_available=lambda: cuda, device_count=lambda: 2, device=lambda _: nullcontext(),
            is_bf16_supported=lambda including_emulation: bf16 and not including_emulation,
            synchronize=lambda index: calls.append(index),
        ), ones=tensor, bfloat16="bf16", inference_mode=nullcontext, allclose=lambda *a, **k: True)
        return {"torch": torch, "longcat_video.modules.attention": SimpleNamespace(Attention=model)}, calls

    def test_absent_torch_and_cuda(self):
        mods, _ = self.setup_fake(cuda=False)
        self.assertEqual(probe("flash2", load={}.__getitem__), "torch-unavailable")
        self.assertEqual(probe("flash2", load=mods.__getitem__), "cuda-device-unavailable")

    def test_unavailable_index_or_bf16(self):
        mods, _ = self.setup_fake(bf16=False)
        self.assertEqual(probe("flash2", 2, load=mods.__getitem__), "cuda-device-unavailable")
        self.assertEqual(probe("flash2", load=mods.__getitem__), "bf16-unavailable")

    def test_upstream_import_is_a_separate_failure(self):
        mods, _ = self.setup_fake()
        del mods["longcat_video.modules.attention"]
        self.assertEqual(probe("flash2", load=mods.__getitem__), "upstream-attention-import-failed")

    def test_explicit_backend_and_device(self):
        for backend in ("flash2", "xformers"):
            with self.subTest(backend=backend):
                mods, calls = self.setup_fake()
                self.assertEqual(probe(backend, 1, load=mods.__getitem__), "attention-probe-passed")
                self.assertEqual(calls, [{"cp_split_hw": (1, 1), "enable_flashattn2": backend == "flash2",
                                          "enable_xformers": backend == "xformers"}, 1])

    def test_kernel_failure_and_wrong_output(self):
        mods, _ = self.setup_fake(fail_kernel=True)
        self.assertEqual(probe("flash2", load=mods.__getitem__), "attention-operation-failed")
        mods, _ = self.setup_fake(result_good=False)
        self.assertEqual(probe("flash2", load=mods.__getitem__), "attention-output-invalid")
