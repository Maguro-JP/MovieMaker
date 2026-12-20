import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

from hunyuan15_cp314_profile import PINS as LOCK_PINS
from hunyuan15_cp314_imports import check, CheckError, CLASSES, MODULE, PINS


class DependencyImports(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.slot = Path(tmp.name).resolve()
        self.torch = SimpleNamespace(version=SimpleNamespace(cuda="12.8"))
        cls = lambda: SimpleNamespace(__module__=MODULE + ".real", from_pretrained=lambda: None)
        self.pipeline = SimpleNamespace(**{n: cls() for n in CLASSES})
        self.loaded = []

    def load(self, name):
        self.loaded.append(name)
        return {"torch": self.torch, MODULE: self.pipeline}.get(name, object())

    def run_check(self, **kw):
        return check(self.slot, **({"check_venv": lambda p: p == self.slot,
                                    "metadata": LOCK_PINS.__getitem__, "load": self.load} | kw))

    def test_exact_pins_and_both_modes_without_gpu_queries(self):
        self.assertEqual(PINS, LOCK_PINS)
        self.run_check()
        self.assertEqual(self.loaded, ["torch", "torchvision", "transformers", MODULE])

    def test_wrong_interpreter_prevents_imports(self):
        with self.assertRaisesRegex(CheckError, "Selected interpreter"):
            self.run_check(check_venv=lambda p: False)
        self.assertEqual(self.loaded, [])

    def test_wrong_torchvision_version_prevents_imports(self):
        with self.assertRaisesRegex(CheckError, "torchvision"):
            self.run_check(metadata=(LOCK_PINS | {"torchvision": "0"}).__getitem__)
        self.assertEqual(self.loaded, [])

    def test_wrong_cuda_build(self):
        self.torch.version.cuda = None
        with self.assertRaisesRegex(CheckError, "CUDA 12.8"):
            self.run_check()

    def test_dummy_class_rejected(self):
        getattr(self.pipeline, CLASSES[1]).__module__ = "diffusers.utils.dummy"
        with self.assertRaisesRegex(CheckError, CLASSES[1]):
            self.run_check()

    def test_missing_dependency_import_fails(self):
        def fail(name):
            if name == "torchvision":
                raise ImportError("missing DLL")
            return self.load(name)
        with self.assertRaisesRegex(ImportError, "missing DLL"):
            self.run_check(load=fail)

    def test_actual_gpu_operation_is_required(self):
        from hunyuan15_cp314_imports import check_gpu
        from unittest.mock import MagicMock
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        with self.assertRaisesRegex(CheckError, "CUDA"):
            check_gpu(torch)
        torch.tensor.assert_not_called()
        torch.cuda.is_available.return_value = True
        torch.cuda.is_bf16_supported.return_value = False
        with self.assertRaisesRegex(CheckError, "BF16"):
            check_gpu(torch)
        torch.cuda.is_bf16_supported.assert_called_with(including_emulation=False)
        torch.tensor.assert_not_called()
        torch.cuda.is_bf16_supported.return_value = True
        result = torch.tensor.return_value.__mul__.return_value
        result.item.return_value = 3.0
        with self.assertRaisesRegex(CheckError, "unexpected result"):
            check_gpu(torch)
        result.item.return_value = 4.0
        check_gpu(torch)
        torch.tensor.assert_called_with([2.0], dtype=torch.bfloat16, device="cuda")
