"""1 枚の絵から動画（Wan 2.2 I2V A14B）の処理、取得、画面のつながり。

本物の重みは大きいので、同じ形の小さいモデルで、参照の実装（diffusers の WanImageToVideoPipeline）と数で比べる。
torch と diffusers の無い所では、取得と画面の試験だけを動かす。
"""
import hashlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from moviemaker import wan_a14b, wan_a14b_model_store, wan_i2v_model_store as model, video_model_store
import test_wan_a14b as base

if base.HAVE:
    import torch


def write_model(root):
    """入力が 36 の、絵から作る形の小さい一式。前半と後半の、正しい重みを返す。"""
    names = base.publisher_names()
    names["patch_embedding.weight"] = (names["patch_embedding.weight"][0], 36, *names["patch_embedding.weight"][2:])
    with mock.patch.object(base, "publisher_names", lambda: names), mock.patch.dict(base.SHAPE, in_channels=36):
        return base.write_model(root)


@unittest.skipUnless(base.HAVE, "AI 用の部品がありません")
class PictureTest(unittest.TestCase):
    def setUp(self):
        from PIL import Image
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(mock.patch.object(wan_a14b, "gpu", lambda: "cpu"))
        self.enterContext(mock.patch.object(wan_a14b, "WORK", "float32"))
        self.picture = Image.effect_noise((32, 32), 80).convert("RGB")

    def test_the_whole_calculation_is_the_one_of_the_reference_pipeline(self):
        """印の並び、絵の入れ方、重みを替える所のどれが違っても、止まらずに、絵と関係のない崩れた映像になる。

        最後のコマも決めるとき（動画編集の「間を生成」）の印と絵も、同じに確かめる。"""
        from PIL import Image
        from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanImageToVideoPipeline
        with mock.patch.dict(base.SHAPE, in_channels=36):
            right = write_model(self.root)
            high, low = map(base.reference, right)
        ending = Image.effect_noise((32, 32), 40).convert("RGB")
        kept = []
        with mock.patch.object(wan_a14b, "_show", lambda root, picture, notify: kept.append(picture) or []):
            for last in (None, ending):
                wan_a14b.frames(self.root, "a cat", (32, 32), 9, 9, lambda *_: None, self.picture, last)
        vae = AutoencoderKLWan.from_pretrained(self.root / "vae")
        pipe = WanImageToVideoPipeline(None, None, vae, FlowMatchEulerDiscreteScheduler(shift=5.0), transformer=high, transformer_2=low,
                                       boundary_ratio=.9)
        pipe.set_progress_bar_config(disable=True)
        real = pipe.scheduler.set_timesteps  # 配布元の時刻の並び。省いたときの並びは、4 回の計算の重みに合わない
        pipe.scheduler.set_timesteps = lambda count, device=None: real(sigmas=[1.0, .75, .5, .25], device=device)
        with torch.inference_mode():
            words = wan_a14b.read_prompt(self.root, "a cat", torch.device("cpu"))
            expected = [pipe(image=self.picture, last_image=last, prompt_embeds=words, negative_prompt_embeds=words, guidance_scale=1.0, width=32, height=32, num_frames=9,
                            num_inference_steps=4, output_type="latent",
                            latents=torch.randn(1, 16, 3, 4, 4, generator=torch.Generator().manual_seed(9))).frames for last in (None, ending)]
        for used, right in zip(pipe.scheduler.sigmas.tolist(), wan_a14b.times(), strict=True):
            self.assertAlmostEqual(used, right, places=5)
        for made, right in zip(kept, expected, strict=True):
            self.assertLess(float((made - right).norm() / right.norm()), 1e-3)
        self.assertGreater(float((kept[1] - kept[0]).norm() / kept[0].norm()), 1e-2)  # 最後のコマの絵が、計算に届いている

    def test_the_picture_is_needed_and_is_not_given_to_the_other_model(self):
        write_model(self.root)
        with self.assertRaisesRegex(ValueError, "資料絵"):
            wan_a14b.frames(self.root, "a cat", (32, 32), 5, 1, lambda *_: None)
        other = Path(self.enterContext(tempfile.TemporaryDirectory()))
        base.write_model(other)
        with self.assertRaises(ValueError):
            wan_a14b.frames(other, "a cat", (32, 32), 5, 1, lambda *_: None, self.picture)

    def test_a_gpu_too_small_for_the_size_still_makes_the_movie(self):
        write_model(self.root)
        real = wan_a14b.Painter

        class Small(real):
            def __call__(painter, picture, words, time):
                if picture.shape[-1] > 6:
                    raise RuntimeError("CUDA out of memory. Tried to allocate")
                return super().__call__(picture, words, time)
        with mock.patch.object(wan_a14b, "Painter", Small):
            made = wan_a14b.frames(self.root, "a cat", (64, 32), 5, 1, lambda *_: None, self.picture.resize((64, 32)))
        self.assertEqual((len(made), made[0].size), (5, (48, 32)))


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.cache)}))
        self.data, self.asked = {}, []
        for module in (wan_a14b_model_store, model):
            for name in ("_FILES", "_FULL_FILES"):
                items = []
                for item in getattr(module, name):
                    data = f"{item.sha256}".encode()
                    items.append(base.small(item, data))
                    self.data[hashlib.sha256(data).hexdigest()] = data
                self.enterContext(mock.patch.object(module, name, tuple(items)))

        def stream(item, *, start=0, repository, revision):
            self.asked.append((repository, revision, item.path))
            return io.BytesIO(self.data[item.sha256][start:])
        self.enterContext(mock.patch.object(video_model_store, "_request_stream", stream))

    def test_only_what_differs_is_fetched_after_the_other_model(self):
        """文を読む部品（約 11 GB）は同じ物。もう一度取得させない。どちらを先に取得しても同じ。"""
        for first, second in ((wan_a14b_model_store, model), (model, wan_a14b_model_store)):
            cache = self.cache / first.REPOSITORY.partition("/")[2]
            first.download(confirmed_revision=first.REVISION, cache=cache)
            self.asked.clear()
            root = second.download(confirmed_revision=second.REVISION, cache=cache)
            self.assertEqual(sorted(path for _, _, path in self.asked), sorted(item.name or item.path for item in second._FILES if item.path.startswith("transformer/")))
            self.assertTrue(second.fetched(root))
            self.assertEqual(second.verified_root(cache), root)
            self.assertNotEqual(first.snapshot_root(cache), root)

    def test_the_app_tells_the_two_models_apart(self):
        from moviemaker import local_video
        for module, engine in ((model, "wan14i"), (wan_a14b_model_store, "wan14")):
            root = module.download(confirmed_revision=module.REVISION, cache=self.cache)
            self.assertEqual(local_video.identify(root), engine)
            env, profile = {}, {"wan14i": "wan22-i2v-a14b", "wan14": "wan22-a14b"}[engine]
            local_video.configure(dict(engine=engine, model_path=str(root), model_profile=profile), env)
            self.assertEqual(env[local_video.ENV_KEYS[engine]], str(root))

    def test_own_files_go_to_the_model_they_belong_to(self):
        self.enterContext(mock.patch.multiple(wan_a14b_model_store, _PAINTER=dict(width=8, deep=16, text=4, layers=2)))
        paths = []
        for inputs, name in ((36, "i2v"), (16, "t2v")):
            for side in ("high", "low"):
                paths.append(self.cache / f"wan2.2_{name}_{side}_noise_fp8.safetensors")
                base.write_heads(paths[-1], wan_a14b_model_store._painter_shapes(inputs))
        held = model.use_own(paths, self.cache)
        self.assertEqual({role: Path(path).name for role, path in held.items()},
                         {side: f"wan2.2_i2v_{side}_noise_fp8.safetensors" for side in ("high", "low")})
        self.assertIn("t2v", wan_a14b_model_store.use_own(paths, self.cache)["high"])


@unittest.skipUnless(base.importlib.util.find_spec("PySide6"), "画面の部品がありません")
class ScreenTest(unittest.TestCase):
    def test_a_picture_and_a_sentence_become_a_request_of_this_model(self):
        from PySide6.QtGui import QImage
        from moviemaker.ai_movie import frame_count, needs_interpolation
        from moviemaker.chat_video import request
        from moviemaker.long_movie import goes_on, parts_of
        picture = Path(self.enterContext(tempfile.TemporaryDirectory())) / "絵.png"
        for size, wanted in (((1600, 900), (832, 480)), ((900, 1600), (480, 832)), ((800, 800), (640, 640)), ((800, 1200), (512, 768))):
            image = QImage(*size, QImage.Format.Format_RGB32)
            image.fill(0x336699)
            image.save(str(picture))
            req = request(picture, "犬が走る 12秒", "out.mp4", engine="wan14i")
            self.assertEqual((req.engine, req.size, req.seconds), ("wan14i", wanted, 12))
        self.assertTrue(goes_on(req))  # 長い動画は、前の場面の最後のコマから続ける
        self.assertTrue(all(seconds <= 5 for _, seconds in parts_of(req)))
        self.assertEqual(frame_count("wan14i", 5), 81)
        self.assertTrue(needs_interpolation(base.dataclasses.replace(req, seconds=5), 81, None))


if __name__ == "__main__":
    unittest.main()
