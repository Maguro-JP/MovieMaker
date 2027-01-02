from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase, mock

from tools.kandinsky6_dev import load_pipeline as module
from tools.kandinsky6_dev.render_request import RenderCancelled


class LoadTests(TestCase):
    def setUp(self):
        self.cuda = mock.Mock()
        self.cuda.is_available.return_value = True
        self.cuda.device_count.return_value = 2
        self.cuda.device.return_value = nullcontext()
        self.cuda.is_bf16_supported.return_value = True
        self.torch = SimpleNamespace(cuda=self.cuda, bfloat16=object())
        self.pipeline_type = mock.Mock()
        self.diffusers = SimpleNamespace(__version__="0.43.0", Kandinsky6TI2VAPipeline=self.pipeline_type)
        self.imports = self.enterContext(mock.patch.object(
            module, "import_module", side_effect={"torch": self.torch, "diffusers": self.diffusers}.__getitem__))
        self.verify = self.enterContext(mock.patch.object(module, "verify", return_value={"model_index.json": "ready"}))
        self.load = self.pipeline_type.from_pretrained

    def test_only_verified_local_path_and_gpu_selected(self):
        pipe = module.load_pipeline(cache="models", gpu_index=1)
        self.cuda.device.assert_called_once_with(1)
        self.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        root = module.snapshot_root("models")
        self.load.assert_called_once_with(str(root), local_files_only=True, use_safetensors=True,
                                          torch_dtype=self.torch.bfloat16)
        self.assertEqual(self.verify.call_args.args[0], root)
        pipe.enable_model_cpu_offload.assert_called_once_with(gpu_id=1)

    def test_corrupt_model_not_loaded(self):
        self.verify.return_value = {"model_index.json": "invalid"}
        with self.assertRaisesRegex(RuntimeError, "破損"):
            module.load_pipeline(cache="models")
        self.load.assert_not_called()

    def test_no_other_gpu_version_or_cpu_fallback(self):
        for problem, pattern in (("cuda", "CUDA"), ("bf16", "BF16"), ("version", "Diffusers")):
            with self.subTest(problem=problem):
                self.cuda.is_available.return_value = problem != "cuda"
                self.cuda.is_bf16_supported.return_value = problem != "bf16"
                self.diffusers.__version__ = "0.42.0" if problem == "version" else "0.43.0"
                with self.assertRaisesRegex(RuntimeError, pattern):
                    module.load_pipeline(cache="models")
        self.verify.assert_not_called()
        self.load.assert_not_called()

    def test_cancel_after_hash_check_never_loads(self):
        cancelled = iter([False, False, True])
        with self.assertRaises(RenderCancelled):
            module.load_pipeline(cache="models", cancel=lambda: next(cancelled))
        self.verify.assert_called_once()
        self.load.assert_not_called()

    def test_cancel_inside_integrity_scan_never_loads(self):
        def hashing(_root, _manifest, *, check_cancel):
            check_cancel()
            self.cancellation = True
            check_cancel()
            self.fail("continued after cancellation")

        self.cancellation = False
        self.verify.side_effect = hashing
        with self.assertRaises(RenderCancelled):
            module.load_pipeline(cache="models", cancel=lambda: self.cancellation)
        self.load.assert_not_called()
