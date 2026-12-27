"""重みを小さいまま持つ作り方で、できる物が、全部を 32 ビットで読んだときと変わらないこと。

torch と diffusers のある所（AI 用の Python）だけで動く。無い所では飛ばす。
"""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent
HAVE = all(importlib.util.find_spec(name) for name in ("torch", "diffusers", "transformers", "safetensors", "accelerate"))


@unittest.skipUnless(HAVE, "AI 用の部品がありません")
class LightModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionPipeline, UNet2DConditionModel
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer
        torch.manual_seed(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name)
        words = ["<|startoftext|>", "<|endoftext|>", *"abcdefghijklmnopqrstuvwxyz", *(f"{c}</w>" for c in "abcdefghijklmnopqrstuvwxyz")]
        import json
        (cls.folder / "words").mkdir()
        (cls.folder / "words/vocab.json").write_text(json.dumps({word: i for i, word in enumerate(words)}))
        (cls.folder / "words/merges.txt").write_text("#version: 0.2\n")
        tokenizer = CLIPTokenizer(str(cls.folder / "words/vocab.json"), str(cls.folder / "words/merges.txt"), model_max_length=16)
        reader = CLIPTextModel(CLIPTextConfig(vocab_size=len(words), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                              num_attention_heads=2, max_position_embeddings=16, bos_token_id=0, eos_token_id=1))
        painter = UNet2DConditionModel(sample_size=8, block_out_channels=(32, 64), layers_per_block=1, cross_attention_dim=16,
                                       down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), attention_head_dim=2,
                                       up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), use_linear_projection=True)
        picture = AutoencoderKL(block_out_channels=(32,), latent_channels=4, sample_size=8)
        pipe = StableDiffusionPipeline(picture, reader, tokenizer, painter, EulerDiscreteScheduler(), None, None, requires_safety_checker=False)
        # 配布元の物と同じ、16 ビットの重みで置く。半分の細かさに丸めた値を、ここからの正解にする
        cls.model = cls.folder / "model"
        pipe.to(torch.float16).save_pretrained(cls.model, variant="fp16")
        sys.path.insert(0, str(ROOT / "moviemaker"))
        cls.addClassCleanup(sys.path.remove, str(ROOT / "moviemaker"))
        # 量を決まった数にそろえる（並列の計算では、足し算の順で、終わりの桁が変わることがある）
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def frames(self, folder, *, keep_reader=False):
        """アプリと同じ道（generate_ai.turbo_picture）で、シードの違う 2 枚を描く。戻り値は、絵と、描き始めたときに文を読む部品があったか。"""
        from moviemaker import generate_ai
        seen, load = [], generate_ai.turbo_model

        def loaded(**options):
            pipe, device, dtype = load(**options)
            draw = pipe.unet.forward

            def forward(*a, **k):
                seen.append(pipe.text_encoder is not None)
                return draw(*a, **k)
            pipe.unet.forward = forward
            return pipe, device, dtype
        drop = (lambda pipe: None) if keep_reader else generate_ai.drop_reader
        with (mock.patch.dict(os.environ, MOVIEMAKER_TURBO=str(folder)), mock.patch.object(generate_ai, "turbo_model", loaded),
              mock.patch.object(generate_ai, "stage"), mock.patch.object(generate_ai, "drop_reader", drop),
              mock.patch.object(generate_ai, "turbo_enlarger", return_value=None),
              mock.patch.object(generate_ai, "turbo_size", return_value=(64, 64)),
              mock.patch.object(generate_ai, "turbo_refined_size", return_value=(64, 64)),
              mock.patch("torch.cuda.is_available", return_value=False)):
            made = [frame.tobytes() for seed in (7, 8) for frame in generate_ai.turbo_picture("a dog", [64, 64], seed)]
        self.assertTrue(seen)
        return made, any(seen)

    def packed(self):
        """model の、大きい 2 つの部品を 8 ビットにした写し。"""
        import shutil
        from safetensors.torch import load_file, save_file
        from moviemaker.light_model import pack, packs
        place = Path(tempfile.mkdtemp(dir=self.folder)) / "packed"
        shutil.copytree(self.model, place)
        for name in ("text_encoder/model", "unet/diffusion_pytorch_model"):
            source, small = place / f"{name}.fp16.safetensors", {}
            for key, weight in load_file(source).items():
                small.update(pack(key, weight) if packs(key, weight) else {key: weight})
            save_file(small, place / f"{name}.light.safetensors")
            source.unlink()
        return place

    def test_picture_is_the_same_after_the_reader_is_dropped(self):
        kept, there = self.frames(self.model, keep_reader=True)
        dropped, gone = self.frames(self.model)
        self.assertEqual((there, gone), (True, False))
        self.assertEqual(dropped, kept)

    def test_sixteen_bit_files_make_the_same_picture_as_full_weights(self):
        """取得した物（16 ビット）は、小さいまま持っても、32 ビットで読む前の作り方と 1 画素も違わない。"""
        from moviemaker import generate_ai
        light = self.frames(self.model)[0]
        with mock.patch.object(generate_ai, "light_parts", return_value=None):
            full = self.frames(self.model)[0]
        self.assertEqual(light, full)

    def test_eight_bit_files_are_used_and_stay_small(self):
        import torch
        from moviemaker import generate_ai
        place = self.packed()
        self.assertEqual(len(self.frames(place)[0]), 2)
        with mock.patch.dict(os.environ, MOVIEMAKER_TURBO=str(place)), mock.patch("torch.cuda.is_available", return_value=False):
            pipe, _, dtype = generate_ai.turbo_model()
        kinds = {module.kept.dtype for part in (pipe.unet, pipe.text_encoder) for module in part.modules() if hasattr(module, "kept")}
        self.assertEqual((kinds, dtype), ({torch.int8}, torch.float32))
        self.assertEqual((pipe.unet.dtype, pipe.text_encoder.dtype), (torch.float32, torch.float32))

    def test_eight_bits_keep_each_output_within_half_a_step(self):
        import torch
        from moviemaker.light_model import SCALE, pack
        weight = torch.randn(6, 5, 3, 3) * torch.logspace(-3, 1, 6).view(6, 1, 1, 1)
        small = pack("a.weight", weight)
        back = small["a.weight"] * small["a.weight" + SCALE]
        self.assertTrue(((back - weight).abs() <= small["a.weight" + SCALE] * .5001).all())

    def test_a_loaded_sdxl_painter_calculates_the_same_with_sixteen_bit_weights(self):
        # 手持ちのモデルは、読み終えたあとに軽くする。SDXL は、追加の層（text_time）がある分、SD-Turbo と形が違う。
        import copy
        import torch
        from diffusers import UNet2DConditionModel
        from moviemaker.light_model import lighten
        from moviemaker.own_picture import CONFIGS, SDXL
        torch.manual_seed(0)
        painter = UNet2DConditionModel.from_config(dict(
            CONFIGS[SDXL]["unet/config.json"], block_out_channels=[32, 64, 64], transformer_layers_per_block=[1, 1, 1], cross_attention_dim=32,
            attention_head_dim=[2, 2, 2], addition_time_embed_dim=8, projection_class_embeddings_input_dim=64)).eval().half()
        full = copy.deepcopy(painter).float()
        inputs = dict(sample=torch.randn(2, 4, 16, 16), timestep=5, encoder_hidden_states=torch.randn(2, 7, 32),
                      added_cond_kwargs=dict(text_embeds=torch.randn(2, 16), time_ids=torch.ones(2, 6)))
        with torch.inference_mode():
            self.assertTrue(torch.equal(full(**inputs).sample, lighten(painter)(**inputs).sample))
        self.assertEqual(painter.conv_in.weight.dtype, torch.float16)

    def test_missing_or_unknown_weights_stop_the_loading(self):
        import torch
        from safetensors.torch import save_file
        from moviemaker.light_model import load
        path = self.folder / "part.safetensors"
        save_file({"weight": torch.ones(2, 2)}, path)
        with self.assertRaisesRegex(ValueError, "足りません"):
            load(torch.nn.Linear(2, 2, device="meta"), path)
        save_file({"weight": torch.ones(2, 2), "bias": torch.ones(2), "other": torch.ones(1)}, path)
        with self.assertRaisesRegex(ValueError, "無い重み"):
            load(torch.nn.Linear(2, 2, device="meta"), path)

    def test_every_kind_of_damage_in_the_list_of_weights_is_told_to_the_app(self):
        """見出しの名前・形・場所のどれが 1 文字変わっても、アプリが照合して取り直せるように、壊れていることを伝える。"""
        import shutil
        from moviemaker import generate_ai
        for source, file in ((self.model, "unet/diffusion_pytorch_model.fp16.safetensors"), (self.packed(), "text_encoder/model.light.safetensors"),
                             (self.packed(), "unet/diffusion_pytorch_model.light.safetensors")):
            for old, new in ((b'.weight"', b'.qeight"'), (b'.bias"', b'.qias"'), (b".scale8", b".scale9"), (b'"shape":[', b'"shape":[9')):
                place = Path(tempfile.mkdtemp(dir=self.folder)) / "broken"
                shutil.copytree(source, place)
                data = (place / file).read_bytes()
                if old not in data:
                    continue
                if len(new) > len(old):  # 見出しの長さを変えないように、うしろの空白を 1 つ減らすか、数を書き換える
                    at = data.index(old) + len(old)
                    data = data[:at] + (b"7" if data[at:at + 1] != b"7" else b"6") + data[at + 1:]
                else:
                    data = data.replace(old, new, 1)
                (place / file).write_bytes(data)
                with self.subTest(file, change=new), mock.patch.object(generate_ai, "stage") as told:
                    try:
                        self.frames(place)
                    except Exception as error:
                        told.reset_mock()
                        generate_ai.tell_broken(error)
                    told.assert_called_once_with(generate_ai.MODEL_BROKEN, "")


if __name__ == "__main__":
    unittest.main()
