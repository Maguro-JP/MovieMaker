from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock
from contextlib import nullcontext
import unittest
import numpy as np
from PIL import Image
from hunyuan15_native_dev import render_request, RenderFailure
from hunyuan15_condition import condition

class Processor:
    config=SimpleNamespace(vae_scale_factor=16)
    def calculate_default_height_width(self,height,width,target_size):
        if (width,height)==(32,32): return 48,48
        return height,width

    def resize(self,image, *, height,width,resize_mode):
        assert resize_mode=="crop"
        return image.resize((width,height))

def buckets(**kwargs):
    return [(32,32),(48,48),(48,32)]

class ImagePath(unittest.TestCase):
    def setUp(self):
        p=TemporaryDirectory(); self.addCleanup(p.cleanup)
        self.home=Path(p.name)
        self.path=self.home/"原画.png"
        self.rgb=np.random.default_rng(17).integers(0,256,(27,29,3),dtype=np.uint8)
        Image.fromarray(self.rgb).save(self.path)
        self.req={"mode":"image","image":str(self.path),"cache":str(self.home),"prompt":"全身キャラ"}
    def test_image_to_distinct_local_pipeline(self):
        t=Mock()
        t.version.cuda="12.8"
        t.inference_mode.side_effect=nullcontext
        pipeline=Mock()
        pipe=pipeline.from_pretrained.return_value
        pipe.target_size=48
        pipe.video_processor=Processor()
        video=np.zeros((121,48,48,3),dtype=np.uint8)
        pipe.return_value=SimpleNamespace(frames=[video])
        verify=Mock(return_value=self.home/"image-model")
        self.assertIs(render_request(self.req,_torch=t,_pipeline=pipeline,_verify=verify,_bucket_fn=buckets),video)
        verify.assert_called_once_with(str(self.home),"image")
        got=pipe.call_args.kwargs
        self.assertEqual((got["num_frames"],got["num_inference_steps"]),(121,12))
        self.assertNotIn("width",got)
        self.assertNotIn("height",got)
        im=got["image"]
        self.assertEqual(im.size,(48,48))
        np.testing.assert_array_equal(np.asarray(im)[10:37,9:38],self.rgb)

        for wrong in ((121,48,32,3), (121,32,48,3)):
            with self.subTest(shape=wrong):
                pipe.return_value=SimpleNamespace(frames=[np.zeros(wrong,dtype=np.uint8)])
                with self.assertRaises(RenderFailure) as failure:
                    render_request(self.req,_torch=t,_pipeline=pipeline,_verify=verify,_bucket_fn=buckets)
                self.assertEqual(failure.exception.code,14)

    def test_too_large_is_not_resized(self):
        with self.assertRaisesRegex(ValueError,"without scaling"):
            condition(Image.new("RGB",(50,20)),Processor(),48,_bucket_fn=buckets)

    def test_crop_mismatch_never_enters_pipeline(self):
        proc=Processor()
        proc.resize=lambda image,**_ : Image.new("RGB",image.size)
        with self.assertRaisesRegex(ValueError,"without scaling"):
            condition(Image.fromarray(self.rgb),proc,48,_bucket_fn=buckets)
