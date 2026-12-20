from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from hunyuan15_native_dev import render_request, RenderFailure

class TestText(unittest.TestCase):
    def setUp(self):
        self.req={"mode":"text","prompt":"全身キャラ","cache":str(Path.cwd()),"seed":17}
        self.t=Mock()
        self.t.version.cuda="12.8"
        self.t.inference_mode.side_effect=nullcontext
        self.pipeline=Mock()
        self.pipe=self.pipeline.from_pretrained.return_value
        self.pipe.return_value=SimpleNamespace(frames=["video-array"])
        self.verify=Mock(return_value=Path.cwd()/"snapshot")
    def run_text(self):
        return render_request(self.req,_torch=self.t,_pipeline=self.pipeline,_verify=self.verify)
    def test_exact_offline_arguments(self):
        self.assertEqual(self.run_text(),"video-array")
        self.verify.assert_called_once_with(self.req["cache"],"text")
        self.pipeline.from_pretrained.assert_called_once_with(str(Path.cwd()/"snapshot"),local_files_only=True,use_safetensors=True,torch_dtype=self.t.bfloat16)
        self.t.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        self.t.Generator.return_value.manual_seed.assert_called_once_with(17)
        self.assertEqual({k:v for k,v in self.pipe.call_args.kwargs.items() if k!="generator"},
          {"prompt":"全身キャラ","width":832,"height":480,"num_frames":61,"num_inference_steps":30,"output_type":"np"})
    def test_failed_verification_does_not_load(self):
        self.verify.side_effect=ValueError
        with self.assertRaises(RenderFailure) as fail: self.run_text()
        self.assertEqual(fail.exception.code,12)
        self.pipeline.from_pretrained.assert_not_called()
    def test_no_gpu_does_not_read_53gb(self):
        self.t.cuda.is_available.return_value=False
        with self.assertRaises(RuntimeError): self.run_text()
        self.verify.assert_not_called()
    def test_missing_image_is_rejected(self):
        self.req["mode"]="image"
        with self.assertRaises(ValueError): self.run_text()
        self.verify.assert_not_called()
