"""登録した LTX-Video のフォルダーに、その版の配布元の指定の設定で生成を頼む（B-030）。

0.9.7 系（model_index.json が LTXConditionPipeline を指す）は、dev と distilled で指定が違う。
設定ファイルは同じなので、フォルダーの名前で見分ける。0.9.5 以前の経路に渡る値は変えない。
"""
from contextlib import contextmanager
import json
from pathlib import Path
import os
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from moviemaker import ltx_video

# 生成の内容を決める引数（絵・文・乱数・知らせの関数を除く）
CONTENT = ("image", "conditions", "prompt", "negative_prompt", "generator", "callback_on_step_end")
COMMON = dict(width=224, height=352, num_frames=25, frame_rate=24, output_type="pil")
DISTILLED_TIMESTEPS = [1000, 993, 987, 981, 975, 909, 725, 0.03]


@contextmanager
def worker_modules(calls):
    """torch と diffusers の代わりに、渡された値を記録するだけの物を置く。"""
    def pipeline(name):
        class Pipe:
            vae = SimpleNamespace(enable_tiling=lambda: None)

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls()

            def encode_prompt(self, **_): return None, None

            def enable_model_cpu_offload(self):
                pass

            def set_progress_bar_config(self, **_):
                pass

            def __call__(self, **kwargs):
                calls.append((name, kwargs))
                kwargs["callback_on_step_end"](self, 0, None, {})
                return SimpleNamespace(frames=[[object()] * kwargs["num_frames"]])
        return Pipe

    torch = SimpleNamespace(
        bfloat16=object(),
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
        Generator=lambda _: SimpleNamespace(manual_seed=lambda _: object()))
    modules = {
        "torch": torch,
        "diffusers": SimpleNamespace(LTXConditionPipeline=pipeline("LTXConditionPipeline"),
                                     LTXImageToVideoPipeline=pipeline("LTXImageToVideoPipeline")),
        "diffusers.pipelines.ltx.pipeline_ltx_condition": SimpleNamespace(LTXVideoCondition=SimpleNamespace),
    }
    worker_folder = str(Path(ltx_video.__file__).parent)
    with patch.dict(sys.modules, modules), patch.object(sys, "path", [worker_folder, *sys.path]):
        yield


class LtxPresetTest(unittest.TestCase):
    def generate(self, pipeline_class, folder_name="model", *, managed=False, anchor=False):
        """フォルダーを作って infer を通し、(使ったパイプライン, 渡った設定, 知らせの文) を返す。"""
        base = Path(self.enterContext(TemporaryDirectory()))
        folder = base / folder_name
        folder.mkdir(parents=True)
        (folder / "model_index.json").write_text(json.dumps({"_class_name": pipeline_class}), encoding="utf8")
        config = dict(size=(224, 352), count=25, seed=41, anchor=anchor,
                      model_profile="ltx-0.9.5" if managed else "")
        calls, notes = [], []
        with worker_modules(calls), patch.dict(os.environ, {"MOVIEMAKER_LTX": str(folder)}):
            frames = ltx_video.infer(config, Image.new("RGB", (200, 340)), "a girl waving",
                                     lambda title, detail: notes.append(detail))
        self.assertEqual(len(frames), 25)
        (name, kwargs), = calls
        self.assertEqual("conditions" in kwargs, anchor)
        self.assertEqual("image" in kwargs, not anchor)
        return name, {k: v for k, v in kwargs.items() if k not in CONTENT}, notes

    def test_paths_up_to_095_receive_exactly_the_same_values(self):
        managed = dict(COMMON, num_inference_steps=50, decode_timestep=0.05,
                       image_cond_noise_scale=0.025, guidance_scale=5.0)
        registered = dict(COMMON, num_inference_steps=50)
        for pipeline_class, is_managed, anchor, used, expected in (
                ("LTXPipeline", True, False, "LTXConditionPipeline", managed),
                ("LTXPipeline", True, True, "LTXConditionPipeline", managed),
                ("LTXPipeline", False, False, "LTXImageToVideoPipeline", registered),
                ("LTXPipeline", False, True, "LTXConditionPipeline", registered),
                ("LTXImageToVideoPipeline", False, False, "LTXImageToVideoPipeline", registered),
                ("LTXImageToVideoPipeline", False, True, "LTXConditionPipeline", registered)):
            # distill の入った名前でも、0.9.7 系でないフォルダーの設定は変えない
            for folder_name in ("model", "ltx-distilled"):
                with self.subTest(pipeline_class, managed=is_managed, anchor=anchor, folder=folder_name):
                    name, passed, notes = self.generate(pipeline_class, folder_name,
                                                        managed=is_managed, anchor=anchor)
                    self.assertEqual(name, used)
                    self.assertEqual(passed, expected)
                    self.assertIn("モデルを準備しています", notes)
                    self.assertEqual(notes[-1], "1 / 50")
                    self.assertFalse([n for n in notes if "0.9.7" in n])

    def test_097_dev_receives_the_recommended_values(self):
        for anchor in (False, True):
            with self.subTest(anchor=anchor):
                name, passed, notes = self.generate("LTXConditionPipeline", "LTX-Video-0.9.7-dev", anchor=anchor)
                self.assertEqual(name, "LTXConditionPipeline")
                self.assertEqual(passed, dict(
                    COMMON, num_inference_steps=30, guidance_scale=5.0, guidance_rescale=0.7,
                    decode_timestep=0.05, decode_noise_scale=0.025, image_cond_noise_scale=0.025))
                self.assertEqual(notes[-1], "1 / 30")

    def test_097_distilled_receives_the_recommended_values(self):
        for folder_name in ("LTX-Video-0.9.7-distilled", "ltxv-13b-0.9.7-Distilled", "my DISTILL copy"):
            for anchor in (False, True):
                with self.subTest(folder=folder_name, anchor=anchor):
                    name, passed, notes = self.generate("LTXConditionPipeline", folder_name, anchor=anchor)
                    self.assertEqual(name, "LTXConditionPipeline")
                    self.assertEqual(passed, dict(
                        COMMON, timesteps=DISTILLED_TIMESTEPS, guidance_scale=1.0,
                        decode_timestep=0.05, decode_noise_scale=0.025, image_cond_noise_scale=0.025))
                    self.assertEqual(notes[-1], f"1 / {len(DISTILLED_TIMESTEPS)}")

    def test_distilled_is_judged_by_the_model_folder_and_not_by_its_parents(self):
        # 置き場の名前に distill があっても、モデルのフォルダーの名前に無ければ dev
        _, passed, _ = self.generate("LTXConditionPipeline", "distilled-models/LTX-Video-0.9.7-dev")
        self.assertEqual(passed["num_inference_steps"], 30)
        # Hugging Face のキャッシュは、モデルの名前が snapshots の上のフォルダーにある
        _, passed, _ = self.generate(
            "LTXConditionPipeline", "models--Lightricks--LTX-Video-0.9.7-distilled/snapshots/0123abcd")
        self.assertEqual(passed["timesteps"], DISTILLED_TIMESTEPS)
        _, passed, _ = self.generate(
            "LTXConditionPipeline", "models--Lightricks--LTX-Video-0.9.7-dev/snapshots/0123abcd")
        self.assertEqual(passed["num_inference_steps"], 30)

    def test_the_chosen_preset_is_announced_once(self):
        for folder_name, word, steps in (("LTX-Video-0.9.7-dev", "dev", "30 ステップ"),
                                         ("LTX-Video-0.9.7-distilled", "distilled", "8 ステップ")):
            with self.subTest(folder=folder_name):
                _, _, notes = self.generate("LTXConditionPipeline", folder_name)
                told = [n for n in notes if "0.9.7" in n]
                self.assertEqual(len(told), 1)
                self.assertIn(word, told[0])
                self.assertIn(steps, told[0])
                self.assertIn("モデルを準備しています", told[0])


if __name__ == "__main__":
    unittest.main()
