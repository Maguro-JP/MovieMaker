"""手持ちの画像モデル（.safetensors）を見分け、選び、そのモデルで描いた絵が動画になること。

本物の重みでの絵の出来と、GPU での計算は、ここでは確かめられない。
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QFileDialog  # noqa: E402

from moviemaker import ai_movie, desktop, fine_choice, first_setup, getting_started, own_models, own_picture, pc_memory  # noqa: E402
from moviemaker.instruction import Instructions, Request  # noqa: E402
import test_ai_worker_e2e  # noqa: E402
import test_fine_choice  # noqa: E402

UNET = "model.diffusion_model."
VAE = {"first_stage_model.decoder.conv_in.weight": [512, 4, 3, 3]}
SD15 = {UNET + "input_blocks.0.0.weight": [320, 4, 3, 3], UNET + "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight": [320, 768],
        "cond_stage_model.transformer.text_model.embeddings.position_embedding.weight": [77, 768], **VAE}
SDXL = {UNET + "input_blocks.0.0.weight": [320, 4, 3, 3], UNET + "input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight": [640, 2048],
        UNET + "input_blocks.8.1.transformer_blocks.9.attn2.to_k.weight": [1280, 2048],
        "conditioner.embedders.0.transformer.text_model.embeddings.position_embedding.weight": [77, 768],
        "conditioner.embedders.1.model.positional_embedding": [77, 1280], **VAE}


def write(path, shapes, dtype="F16", cut=0):
    """名前と形だけが本物と同じファイル。中身は空なので、ディスクをほとんど使わない。"""
    rows, end = {"__metadata__": {"format": "pt"}}, 0
    for name, shape in shapes.items():
        size = 2
        for side in shape:
            size *= side
        rows[name] = {"dtype": dtype, "shape": shape, "data_offsets": [end, end + size]}
        end += size
    header = json.dumps(rows).encode()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as out:
        out.write(len(header).to_bytes(8, "little") + header)
        out.truncate(8 + len(header) + end - cut)
    return str(path)


class RecognizeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="モデル 置き場 ")))

    def look(self, shapes, name="a.safetensors", **how):
        return own_picture.examine(write(self.root / name, shapes, **how))

    def test_the_two_kinds_are_told_apart(self):
        self.assertEqual(self.look(SD15), ("sd15", ""))
        self.assertEqual(self.look(SDXL), ("sdxl", ""))
        self.assertEqual(own_picture.recognize(self.root / "a.safetensors"), "sdxl")

    def test_other_files_are_refused_with_the_reason(self):
        first, words = UNET + "input_blocks.0.0.weight", UNET + "input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight"
        for shapes, reason in (({**SD15, first: [320, 9, 3, 3]}, own_picture.SPECIAL), ({**SDXL, first: [320, 9, 3, 3]}, own_picture.SPECIAL),
                               ({**SDXL, first: [384, 4, 3, 3]}, own_picture.SPECIAL), ({**SD15, words: [320, 1024]}, own_picture.OTHER),
                               ({"lora_unet_down_blocks_0.lora_down.weight": [4, 320]}, own_picture.LORA), (VAE, own_picture.OTHER),
                               ({name: shape for name, shape in SDXL.items() if "embedders.1" not in name}, own_picture.PARTS),
                               ({name: shape for name, shape in SD15.items() if name not in VAE}, own_picture.PARTS)):
            self.assertEqual(self.look(shapes), ("", reason))
        self.assertEqual(self.look(SD15, dtype="I8"), ("", own_picture.SMALL))

    def test_a_broken_file_never_raises(self):
        self.assertEqual(self.look(SD15, cut=1), ("", own_picture.BROKEN))
        path = self.root / "b.safetensors"
        for data in (b"", b"abc", b"\xff" * 64, (4).to_bytes(8, "little") + b"[1] ", (2).to_bytes(8, "little") + b"{}",
                     (12).to_bytes(8, "little") + b'{"a": "b"}  ', (20).to_bytes(8, "little") + b"\x80" * 20):
            path.write_bytes(data)
            self.assertEqual(own_picture.examine(path), ("", own_picture.BROKEN), data[:20])
        self.assertIn("読めません", own_picture.examine(self.root / "none.safetensors")[1])
        self.assertEqual(own_picture.recognize(self.root), "")

    def test_a_ckpt_is_not_even_opened(self):
        with patch("builtins.open", side_effect=AssertionError("開いてはいけません。")):
            self.assertEqual(own_picture.examine(self.root / "a.ckpt"), ("", own_picture.NOT_SAFE))


class RecipeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_the_size_suits_the_model_and_the_movie(self):
        for size in ((1280, 720), (720, 1280), (1080, 1080), (320, 180), (3000, 500)):
            for kind, area in (("sdxl", 1024 * 1024), ("sd15", 400_000)):
                width, height = own_picture.drawn_size(kind, size)
                self.assertEqual((width % 64, height % 64), (0, 0))
                self.assertLess(abs(width * height / area - 1), .15, (kind, size))
                self.assertEqual(width > height, size[0] > size[1])
        self.assertEqual(own_picture.drawn_size("sdxl", (1280, 720)), (1344, 768))

    def test_models_for_few_steps_are_not_burnt(self):
        def way(name, **more):
            return own_picture.recipe(write(self.root / name, {**SD15, **more}))
        for name in ("a_Lightning_8step.safetensors", "dreamXLTurbo.safetensors", "x-hyper-sd.safetensors", "real_LCM.safetensors"):
            self.assertEqual(way(name)[0], own_picture.FEW_STEPS, name)
        for name in ("normal.safetensors", "hyperrealism.safetensors", "HyperReal_v2.safetensors"):
            self.assertEqual(way(name), (own_picture.STEPS, None, "karras"), name)
        self.assertEqual(way("v.safetensors", v_pred=[0])[2], "v")
        self.assertEqual(way("z.safetensors", v_pred=[0], ztsnr=[0])[2], "v0")

    def test_the_settings_need_no_network(self):
        for kind in own_picture.CONFIGS:
            folder = self.root / kind
            own_picture.write_configs(kind, folder)
            index = json.loads((folder / "model_index.json").read_text(encoding="utf-8"))
            for part, value in index.items():
                if isinstance(value, list) and value[0]:
                    self.assertTrue(any((folder / part).glob("*config.json")), part)
            words = json.loads((folder / "tokenizer" / "vocab.json").read_text(encoding="utf-8"))
            self.assertEqual((len(words), words["!"], words["cat</w>"], words["<|endoftext|>"]), (49408, 0, 2368, 49407))
        # 32 ビットで絵に戻さないと、SDXL は黒い絵になる
        self.assertTrue(own_picture.CONFIGS["sdxl"]["vae/config.json"]["force_upcast"])


OWN_PIPELINE = '''
import torch as _torch
class _Scheduler:
    config = {}
    @classmethod
    def from_config(cls, config, **more):
        _log({"sampler": cls.__name__, **more})
        return cls()
class DPMSolverMultistepScheduler(_Scheduler): pass
class EulerDiscreteScheduler(_Scheduler): pass
class _Own(_Base):
    @classmethod
    def from_single_file(cls, path, config=None, local_files_only=False, torch_dtype=None):
        _log({"single": cls.__name__, "model": path, "local": local_files_only, "dtype": torch_dtype,
              "config": (Path(config) / "model_index.json").is_file()})
        obj = cls()
        obj.scheduler = _Scheduler()
        obj.vae = SimpleNamespace(enable_tiling=lambda: None, to=lambda dtype: None)
        obj.unet = obj.text_encoder = obj.text_encoder_2 = None
        return obj
    def maybe_free_model_hooks(self): pass
    def __call__(self, **kw):
        _log({"steps": kw["num_inference_steps"], "guidance": kw["guidance_scale"], "negative": bool(kw["negative_prompt"])})
        fail = os.environ.get("FAKE_FAIL")
        if fail == "room" and kw["width"] > 1000 or fail == "gpu" and _torch.cuda.is_available():
            raise _torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        for step in range(kw["num_inference_steps"]):
            kw["callback_on_step_end"](self, step, 0, {})
        kw.pop("callback_on_step_end")
        done = super().__call__(**kw)
        if fail == "black":
            done.images[0].paste((0, 0, 0), (0, 0, *done.images[0].size))
        return done
class StableDiffusionXLPipeline(_Own): pass
class StableDiffusionPipeline(_Own): pass
class _Redraw(_Own):
    """渡された絵を描き直す側。描く寸法は、渡された絵の寸法になる。"""
    def __call__(self, **kw):
        from PIL import Image
        _log({"redraw": list(kw["image"].size), "strength": kw["strength"], "steps": kw["num_inference_steps"],
              "guidance": kw["guidance_scale"], "negative": bool(kw["negative_prompt"]), "prompt": kw["prompt"]})
        for step in range(int(kw["num_inference_steps"] * kw["strength"])):
            kw["callback_on_step_end"](self, step, 0, {})
        return SimpleNamespace(images=[Image.new("RGB", kw["image"].size, (40, 90, 160))])
class StableDiffusionXLImg2ImgPipeline(_Redraw): pass
class StableDiffusionImg2ImgPipeline(_Redraw): pass
'''


class DrawTest(test_ai_worker_e2e.WorkerEndToEndTest):
    """依頼から動画のファイルまでを、別のプロセスを含めて通す。"""

    def setUp(self):
        super().setUp()
        stubs = self.root / "stubs"
        with (stubs / "diffusers" / "__init__.py").open("a", encoding="utf8") as out:
            out.write(OWN_PIPELINE)
        with (stubs / "torch" / "__init__.py").open("a", encoding="utf8") as out:
            out.write('\n_Cuda.is_available = staticmethod(lambda: os.environ.get("CUDA_VISIBLE_DEVICES") != "-1")\n'
                      "_Cuda.mem_get_info = staticmethod(lambda: (8e9, 8e9))\n")
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": str(self.root), "MOVIEMAKER_SHARPEN": ""}))
        self.enterContext(patch.object(pc_memory, "_kept", {}))
        self.gpu = self.enterContext(patch.object(ai_movie, "_uses_gpu", return_value=True))
        self.model = write(self.root / "自分の モデル.safetensors", SDXL)
        own_picture.remember(self.model)

    def draw(self, **fields):
        self.log.unlink(missing_ok=True)
        return self.make("own", **{**dict(fps=8, size=(1280, 720), engine="turbo", density=own_picture.OWN), **fields})

    def logged(self, name):
        return [call for call in self.calls() if name in call]

    def test_the_chosen_model_draws_the_picture_of_the_movie(self):
        stages = self.draw()
        self.assertEqual(self.logged("single"), [{"single": "StableDiffusionXLPipeline", "model": self.model, "local": True,
                                                  "dtype": "float16", "config": True}])
        self.assertEqual(self.logged("sampler"), [{"sampler": "DPMSolverMultistepScheduler", "use_karras_sigmas": True}])
        self.assertEqual(self.logged("steps"), [{"steps": 25, "guidance": 6., "negative": True}])
        self.assertEqual([(call["size"], call["prompt"]) for call in self.logged("call")], [([1344, 768], "sea sea, sunset")])
        self.assertIn((own_picture.NAME, "25 / 25 ステップ"), stages)
        self.assertFalse(self.logged("load"), "標準の絵のモデルは要りません。")
        self.assertFalse((self.root / "hub").exists(), "何も取得しません。")

    def test_a_scene_that_goes_on_is_drawn_on_the_picture_before(self):
        """出来事が替わる場面の絵は、前の場面の終わりの絵を元に、同じモデルで描く。文章から描き直すと、人と場所が替わる。"""
        stages = self.draw(reference=str(self.reference))
        self.assertEqual(self.logged("single")[0]["single"], "StableDiffusionXLImg2ImgPipeline")
        self.assertEqual(self.logged("redraw"), [{"redraw": [1344, 768], "strength": own_picture.CHAIN_STRENGTH, "steps": 25, "guidance": 6.,
                                                  "negative": True, "prompt": "sea sea, sunset"}])
        self.assertFalse(self.logged("call"), "文章からは描きません。")
        self.assertIn((own_picture.NAME, "15 / 15 ステップ"), stages)  # 描き直すのは、歩数の一部
        self.assertNotIn((own_picture.NAME, "25 / 25 ステップ"), stages)
        own_picture.remember(write(self.root / "b.safetensors", SD15))
        self.draw(reference=str(self.reference))
        self.assertEqual(self.logged("single")[0]["single"], "StableDiffusionImg2ImgPipeline")
        self.assertEqual(self.logged("redraw")[0]["redraw"], [832, 448])

    def test_an_sd15_model_uses_its_own_way(self):
        own_picture.remember(write(self.root / "b.safetensors", SD15))
        self.draw()
        self.assertEqual(self.logged("single")[0]["single"], "StableDiffusionPipeline")
        self.assertEqual(self.logged("call")[0]["size"], [832, 448])

    def test_a_small_gpu_gets_a_smaller_picture(self):
        os.environ["FAKE_FAIL"] = "room"
        stages = self.draw()
        self.assertEqual([call["size"] for call in self.logged("call")], [[896, 512]])
        self.assertTrue(any("1088×640 に下げて" in str(text) for _, text in stages))

    def test_a_gpu_that_cannot_draw_is_replaced_by_the_cpu(self):
        os.environ["FAKE_FAIL"] = "gpu"
        stages = self.draw()
        self.assertIn((own_picture.NAME, ai_movie.OWN_ON_CPU), stages)
        self.assertIn((own_picture.NAME, own_picture.SLOW["sdxl"]), stages)
        self.assertIsNone(pc_memory.read(ai_movie.gpu_failure.NAME), "大きいモデルが載らなかっただけで、ほかの作り方の GPU を止めません。")

    def test_a_pc_without_a_gpu_draws_on_the_cpu(self):
        self.gpu.return_value = False
        self.assertIn((own_picture.NAME, own_picture.SLOW["sdxl"]), self.draw())

    def test_failures_tell_what_to_do_and_draw_nothing_else(self):
        os.environ["FAKE_FAIL"] = "black"
        with self.assertRaises(RuntimeError) as caught:
            self.draw()
        self.assertIn("自分の モデル.safetensors", str(caught.exception))
        self.assertIn("「絵」で", str(caught.exception))
        self.assertFalse(self.logged("load"))
        Path(self.model).write_bytes(b"broken")
        with self.assertRaisesRegex(RuntimeError, "壊れているか"):
            self.draw()
        Path(self.model).unlink()
        with self.assertRaisesRegex(RuntimeError, "見つかりません"):
            self.draw()


# 親の試験を、この組でもう一度動かさない
for name in dir(test_ai_worker_e2e.WorkerEndToEndTest):
    if name.startswith("test_") and name not in vars(DrawTest):
        setattr(DrawTest, name, None)


class ChooseTest(test_fine_choice.EditorCase):
    def setUp(self):
        super().setUp()
        self.ready.return_value = False
        self.model = write(self.root / "myAnime.safetensors", SDXL)

    def pick(self, editor, path):
        """欄の「手持ちのモデルを選ぶ…」を選び、窓で path を選ぶ。"""
        box = editor.picture_choice
        at = box.findData(desktop.PICK_OWN)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(path, "")):
            box.setCurrentIndex(at)
            box.activated.emit(at)
        return box

    def test_it_is_chosen_in_one_place_and_kept(self):
        editor = self.editor()
        box = editor.picture_choice
        self.assertFalse(box.isHidden())
        self.assertEqual(box.itemText(box.findData(desktop.PICK_OWN)), "手持ちのモデルを選ぶ…")
        self.pick(editor, self.model)
        self.assertIn("myAnime", box.currentText())
        self.assertIn(self.model, box.toolTip())
        req = self.send(editor, "夕暮れの海 4秒")
        self.assertEqual((req.engine, req.density), ("turbo", own_picture.OWN))
        self.assertIn("手持ち・myAnime", editor.conversation.entries[-1]["content"])
        self.finish(editor, req)
        self.assertIn("手持ち・myAnime", editor.history_list.item(0).text())
        again = self.editor()
        self.assertEqual(self.send(again, "朝の海 4秒").density, own_picture.OWN)  # 開き直しても残る
        again._instruction_job = None
        again._refresh_pictures()
        at = again.picture_choice.findData(fine_choice.STANDARD)
        again.picture_choice.setCurrentIndex(at)
        again.picture_choice.activated.emit(at)
        self.assertEqual(self.send(again, "夜の海 4秒").density, fine_choice.STANDARD)  # 元の絵に戻せる
        self.assertGreaterEqual(again.picture_choice.findData(own_picture.OWN), 0)  # 選んだモデルは残り、また選べる

    def test_models_found_on_the_pc_are_listed_and_used_without_a_window(self):
        other = write(self.root / "ComfyUI" / "models" / "checkpoints" / "realXL.safetensors", SDXL)
        write(self.root / "ComfyUI" / "models" / "loras" / "lora.safetensors", {"lora_unet.lora_down.weight": [4, 4]})
        self.enterContext(patch.dict(own_models._state, {"on": True, "files": (), "at": 0.}))
        self.enterContext(patch.object(own_models, "WEIGHTS", 1))
        self.enterContext(patch.object(own_models, "SMALLEST", 1))
        with patch.object(own_models, "places", return_value=(self.root / "ComfyUI",)):
            own_models.scan()
        own_models.find_pictures()
        editor = self.editor()
        editor.watch_own_models()
        box = editor.picture_choice
        found = [box.itemText(at) for at in range(box.count()) if isinstance(box.itemData(at), str)]
        self.assertEqual(found, ["この PC にあるモデル  /  realXL"])
        self.assertEqual(box.currentData(), fine_choice.STANDARD)
        box.setCurrentIndex(box.findData(other))
        with patch.object(QFileDialog, "getOpenFileName", side_effect=AssertionError("ファイルを選ぶ窓が開きました")):
            box.activated.emit(box.currentIndex())
        self.assertEqual((box.currentData(), own_picture.chosen()), (own_picture.OWN, other))
        self.assertEqual(box.findData(other), -1)  # 選んだ物は「手持ち・…」として出るので、2 度は並べない

    def test_closing_the_window_changes_nothing(self):
        editor = self.editor()
        box = self.pick(editor, "")
        self.assertEqual(box.currentData(), fine_choice.STANDARD)
        self.assertEqual(editor._picture_density(), fine_choice.STANDARD)

    def test_a_file_that_cannot_be_used_is_told_why(self):
        editor = self.editor()
        box = self.pick(editor, write(self.root / "lora.safetensors", {"lora_unet.lora_down.weight": [4, 4]}))
        self.assertIn(own_picture.LORA, editor._own_box.text())
        self.assertEqual(box.currentData(), fine_choice.STANDARD)
        self.assertEqual(own_picture.chosen(), "")
        editor._own_box.reject()

    def test_the_instruction_tab_offers_it_too(self):
        editor = self.editor()
        self.pick(editor, self.model)
        self.assertEqual(editor.instructions.density.currentData(), own_picture.OWN)
        self.assertEqual(editor.instructions.density.currentText(), "手持ち・myAnime")
        form = Instructions()
        form.refresh_pictures(False, own_picture.OWN, "手持ち・a")
        form.engine.setCurrentIndex(form.engine.findData("turbo"))
        self.assertIn("手持ちのモデル", form.explanation.text())
        form.refresh_pictures(False, fine_choice.STANDARD, "")
        self.assertEqual(form.density.currentData(), fine_choice.STANDARD)

    def test_the_standard_model_is_not_asked_for(self):
        request = Request("a cat", None, 4, 24, "", engine="turbo", density=own_picture.OWN)
        with patch.object(getting_started, "needs_setup", return_value=False), patch.object(first_setup, "model_ready", return_value=False), \
                patch.object(getting_started, "ai_state", return_value=("cpu", "")):
            self.assertEqual(getting_started.request_plan(request).items, [])
            self.assertEqual(len(getting_started.request_plan(Request("a cat", None, 4, 24, "", engine="turbo")).items), 1)


if __name__ == "__main__":
    unittest.main()
