"""実モデルプロバイダ（moviemaker/ai_provider.py）の試験。

pipeline_factory に偽パイプラインを注入して行うので、torch / diffusers
の無いシステム python3 でそのまま通る。偽パイプラインは呼ばれた
引数を記録し、決まった色の PIL 画像を返す。
"""
import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from moviemaker import __main__ as mm_main
from moviemaker import ai_provider as ai_module
from moviemaker.ai_provider import DiffusersProvider
from moviemaker.broken_detect import is_black_frame
from moviemaker.frames import solid
from moviemaker.provider import _scene

TXT2IMG_COLOR = (200, 30, 30)
IMG2IMG_COLOR = (30, 30, 200)
INSTRUCTION = "赤いボールが左から右へ転がる"


class FakePipe:
    """呼ばれた引数を記録し、決まった色の画像を返す偽パイプライン。"""

    def __init__(self, kind, color):
        self.kind = kind
        self.color = color
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(dict(kwargs))
        if self.kind == "txt2img":
            size = (kwargs["width"], kwargs["height"])
        else:
            size = kwargs["image"].size
        return SimpleNamespace(images=[Image.new("RGB", size, self.color)])


class FakeFactory:
    def __init__(self):
        self.pipes = {}
        self.requested = []

    def __call__(self, kind, model_id):
        self.requested.append((kind, model_id))
        if kind not in self.pipes:
            color = TXT2IMG_COLOR if kind == "txt2img" else IMG2IMG_COLOR
            self.pipes[kind] = FakePipe(kind, color)
        return self.pipes[kind]


def make_provider(factory=None, **kw):
    factory = factory if factory is not None else FakeFactory()
    return DiffusersProvider(pipeline_factory=factory, **kw), factory


class PromptPassthroughTest(unittest.TestCase):
    def test_instruction_passed_verbatim_without_override(self):
        provider, factory = make_provider()
        provider.thumbnail(INSTRUCTION, 320, 240, None)
        call = factory.pipes["txt2img"].calls[0]
        self.assertEqual(call["prompt"], INSTRUCTION)

    def test_override_prompt_replaces_instruction(self):
        provider, factory = make_provider(prompt="a red ball, rolling")
        provider.thumbnail(INSTRUCTION, 320, 240, None)
        call = factory.pipes["txt2img"].calls[0]
        self.assertEqual(call["prompt"], "a red ball, rolling")
        self.assertNotIn(INSTRUCTION, call["prompt"])


class GenerationArgsTest(unittest.TestCase):
    def test_negative_seed_steps_guidance_passed(self):
        provider, factory = make_provider(
            negative_prompt="blurry, low quality", seed=7, steps=9,
            guidance_scale=3.5)
        provider.thumbnail(INSTRUCTION, 320, 240, None)
        call = factory.pipes["txt2img"].calls[0]
        self.assertEqual(call["negative_prompt"], "blurry, low quality")
        self.assertEqual(call["num_inference_steps"], 9)
        self.assertEqual(call["guidance_scale"], 3.5)
        self.assertEqual(call["generator"].seed, 7)

    def test_later_keyframes_use_img2img_with_incrementing_seed(self):
        provider, factory = make_provider(seed=41, strength=0.45)
        provider.keyframes(INSTRUCTION, 3, 320, 240, None)
        img2img = factory.pipes["img2img"]
        self.assertEqual(len(img2img.calls), 2)
        self.assertEqual(img2img.calls[0]["generator"].seed, 42)
        self.assertEqual(img2img.calls[1]["generator"].seed, 43)
        for call in img2img.calls:
            self.assertEqual(call["strength"], 0.45)
            self.assertEqual(call["prompt"], INSTRUCTION)
            self.assertIn("image", call)

    def test_defaults_are_light(self):
        provider, _ = make_provider()
        self.assertEqual(provider.steps, 12)
        self.assertEqual(provider.gen_long_side, 512)
        self.assertEqual(provider.seed, 41)


class RecordsTest(unittest.TestCase):
    def test_records_hold_exactly_what_was_passed(self):
        provider, _ = make_provider(negative_prompt="nsfw", seed=41)
        provider.thumbnail(INSTRUCTION, 320, 240, None)
        provider.keyframes(INSTRUCTION, 3, 320, 240, None)
        self.assertEqual(len(provider.records), 3)
        first = provider.records[0]
        self.assertEqual(first["stage"], "thumbnail")
        self.assertEqual(first["index"], 0)
        self.assertEqual(first["model"],
                         "stable-diffusion-v1-5/stable-diffusion-v1-5")
        self.assertEqual(first["prompt"], INSTRUCTION)
        self.assertEqual(first["negative_prompt"], "nsfw")
        self.assertEqual(first["seed"], 41)
        self.assertEqual(first["steps"], 12)
        self.assertEqual(first["guidance_scale"], 7.5)
        # 生成サイズは長辺 512・8 の倍数（要求 320x240 → 512x384）。
        self.assertEqual((first["width"], first["height"]), (512, 384))
        self.assertNotIn("strength", first)
        second = provider.records[1]
        self.assertEqual(second["stage"], "keyframe")
        self.assertEqual(second["index"], 1)
        self.assertEqual(second["seed"], 42)
        self.assertEqual(second["strength"], 0.45)
        self.assertEqual(provider.records[2]["seed"], 43)


class KeyframesShapeTest(unittest.TestCase):
    def test_count_and_size_match_request(self):
        provider, _ = make_provider()
        keys = provider.keyframes(INSTRUCTION, 4, 320, 240, None)
        self.assertEqual(len(keys), 4)
        for fr in keys:
            self.assertEqual((fr.width, fr.height), (320, 240))
        # 1 枚目は txt2img の色、2 枚目以降は img2img の色。
        self.assertEqual(keys[0].pixel(0, 0), TXT2IMG_COLOR)
        self.assertEqual(keys[1].pixel(0, 0), IMG2IMG_COLOR)

    def test_thumbnail_and_first_keyframe_share_one_generation(self):
        provider, factory = make_provider()
        provider.thumbnail(INSTRUCTION, 320, 240, None)
        provider.keyframes(INSTRUCTION, 3, 320, 240, None)
        self.assertEqual(len(factory.pipes["txt2img"].calls), 1)

    def test_keyframes_need_two(self):
        provider, _ = make_provider()
        with self.assertRaises(ValueError):
            provider.keyframes(INSTRUCTION, 1, 320, 240, None)


class SourceBehaviorTest(unittest.TestCase):
    def test_source_short_circuits_generation(self):
        provider, factory = make_provider()
        source = solid(64, 48, (200, 210, 220))
        source.set_pixel(5, 5, (1, 2, 3))
        thumb = provider.thumbnail("寄っていく", 64, 48, source)
        self.assertEqual(bytes(thumb.data), bytes(source.data))
        self.assertIsNot(thumb, source)
        keys = provider.keyframes("寄っていく", 3, 64, 48, source)
        self.assertEqual(bytes(keys[-1].data), bytes(source.data))
        self.assertEqual(factory.requested, [])
        self.assertEqual(provider.records, [])


class LazyImportTest(unittest.TestCase):
    def test_importing_module_does_not_load_torch(self):
        root = os.path.dirname(os.path.abspath(__file__))
        code = ("import sys; import moviemaker.ai_provider; "
                "sys.exit(1 if 'torch' in sys.modules else 0)")
        proc = subprocess.run([sys.executable, "-c", code],
                              cwd=root, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)


class CliAiTest(unittest.TestCase):
    """--ai の配線: DiffusersProvider が作られ、生成記録が JSON に出る。"""

    def test_ai_flag_builds_provider_and_writes_manifest(self):
        import tempfile
        captured = {}

        class FakeDiffusersProvider:
            name = "diffusers"

            def __init__(self, **kw):
                captured.update(kw)
                self.records = [{"stage": "thumbnail", "index": 0,
                                   "prompt": "x"}]

        def fake_make(instruction, out, **kw):
            captured["provider"] = kw.get("provider")

            class R:
                stages = []
                video_path = out
                total_frames = 0
            return R()

        with tempfile.TemporaryDirectory() as td:
            manifest = os.path.join(td, "manifest.json")
            out = os.path.join(td, "v.mp4")
            with mock.patch("moviemaker.ai_provider.DiffusersProvider",
                            FakeDiffusersProvider), \
                    mock.patch.object(mm_main, "make_animation", fake_make):
                rc = mm_main.main(["指示の文", "--ai", "--prompt", "上書き文",
                                   "--negative", "ぼやけた絵", "--seed", "5",
                                   "--steps", "9", "--ai-manifest", manifest,
                                   "-o", out])
            self.assertEqual(rc, 0)
            self.assertIsInstance(captured["provider"], FakeDiffusersProvider)
            self.assertEqual(captured["prompt"], "上書き文")
            self.assertEqual(captured["negative_prompt"], "ぼやけた絵")
            self.assertEqual(captured["seed"], 5)
            self.assertEqual(captured["steps"], 9)
            with open(manifest, encoding="utf-8") as f:
                written = json.load(f)
            self.assertEqual(written, [{"stage": "thumbnail", "index": 0,
                                        "prompt": "x"}])

    def test_ai_manifest_without_ai_is_an_error(self):
        with self.assertRaises(SystemExit):
            mm_main.main(["指示の文", "--ai-manifest", "x.json"])

    def test_ai_defaults_applied_when_options_omitted(self):
        import tempfile
        captured = {}

        class FakeDiffusersProvider:
            name = "diffusers"

            def __init__(self, **kw):
                captured.update(kw)
                self.records = []

        def fake_make(instruction, out, **kw):
            class R:
                stages = []
                video_path = out
                total_frames = 0
            return R()

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("moviemaker.ai_provider.DiffusersProvider",
                            FakeDiffusersProvider), \
                    mock.patch.object(mm_main, "make_animation", fake_make):
                rc = mm_main.main(["指示の文", "--ai",
                                   "-o", os.path.join(td, "v.mp4")])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["seed"], 41)
        # steps の既定は品質プリセット standard の値（統合ツリーの設計）。
        self.assertEqual(captured["steps"], 25)
        self.assertEqual(captured["negative_prompt"], "")
        self.assertIsNone(captured["prompt"])
        self.assertNotIn("model_id", captured)
        # 題材プロファイル未選択では、その引数は渡らない。
        self.assertNotIn("gen_long_side", captured)
        self.assertNotIn("guidance_scale", captured)


class SafetensorsEnforcementTest(unittest.TestCase):
    """重みの読み込みが safetensors 強制になっていることの確認。

    偽の torch / diffusers を sys.modules に差し込んで実経路
    （pipeline_factory 無し）の _load_txt2img を呼び、from_pretrained
    へ渡った引数を確かめる。実モデルは読み込まない。
    """

    def _fake_modules(self, fail=False):
        captured = {}

        class FakeLoadedPipe:
            def to(self, device):
                captured["device"] = device
                return self

            def enable_model_cpu_offload(self):
                captured["offload"] = True

        class FakeAutoPipelineForText2Image:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                captured["model_id"] = model_id
                captured["kwargs"] = kwargs
                if fail:
                    # safetensors が無いモデルで diffusers が投げる読み込み
                    # エラーを模す。
                    raise OSError("no safetensors weights found")
                return FakeLoadedPipe()

        fake_torch = SimpleNamespace(float32="float32")
        fake_diffusers = SimpleNamespace(
            AutoPipelineForText2Image=FakeAutoPipelineForText2Image)
        return captured, {"torch": fake_torch, "diffusers": fake_diffusers}

    def test_from_pretrained_forces_safetensors(self):
        captured, modules = self._fake_modules()
        provider = DiffusersProvider()
        with mock.patch.dict(sys.modules, modules):
            provider._pipe("txt2img")
        self.assertEqual(captured["model_id"], provider.model_id)
        self.assertIs(captured["kwargs"].get("use_safetensors"), True)
        # trust_remote_code は渡さない（有効にしない）。
        self.assertNotIn("trust_remote_code", captured["kwargs"])

    def test_default_model_is_pinned_to_a_revision(self):
        captured, modules = self._fake_modules()
        provider = DiffusersProvider()
        with mock.patch.dict(sys.modules, modules):
            provider._pipe("txt2img")
        self.assertEqual(len(captured["kwargs"].get("revision", "")), 40)

    def test_user_model_is_not_pinned(self):
        captured, modules = self._fake_modules()
        provider = DiffusersProvider(model_id="someone/other-model")
        with mock.patch.dict(sys.modules, modules):
            provider._pipe("txt2img")
        self.assertNotIn("revision", captured["kwargs"])

    def test_model_without_safetensors_stops_with_load_error(self):
        from moviemaker.ai_provider import ModelLoadError
        _, modules = self._fake_modules(fail=True)
        provider = DiffusersProvider()
        with mock.patch.dict(sys.modules, modules):
            with self.assertRaises(ModelLoadError) as ctx:
                provider._pipe("txt2img")
        # 理由が分かる文になり、元の読み込みエラーが原因として残る。
        self.assertIn("safetensors", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, OSError)
        # 失敗したパイプラインは使い回し置き場に残らない。
        self.assertEqual(provider._pipes, {})


class OfflinePolicyTest(unittest.TestCase):
    """HF への接続方針: 取得済みならオフライン固定、未取得なら
    テレメトリだけ止めて取得に任せることの確認。

    偽の torch / diffusers / huggingface_hub を差し込んで実経路を呼ぶ。
    環境変数は各試験の中で隔離する。
    """

    KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
            "HF_HUB_DISABLE_TELEMETRY", "HF_HUB_DISABLE_XET")

    def _modules(self, cached):
        captured = {"hub_calls": []}

        class FakeLoadedPipe:
            def to(self, device):
                return self

            def enable_model_cpu_offload(self):
                pass

        class FakeAutoPipelineForText2Image:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                captured["kwargs"] = kwargs
                return FakeLoadedPipe()

        def fake_snapshot_download(model_id, **kwargs):
            captured["hub_calls"].append((model_id, kwargs))
            if not cached:
                raise FileNotFoundError("not in cache")
            return "/fake/cache/path"

        modules = {
            "torch": SimpleNamespace(float32="float32"),
            "diffusers": SimpleNamespace(
                AutoPipelineForText2Image=FakeAutoPipelineForText2Image),
            "huggingface_hub": SimpleNamespace(
                snapshot_download=fake_snapshot_download),
        }
        return captured, modules

    def _run(self, provider, modules):
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in self.KEYS:
                os.environ.pop(key, None)
            with mock.patch.dict(sys.modules, modules):
                provider._pipe("txt2img")
            return {key: os.environ.get(key) for key in self.KEYS}

    def test_cached_model_runs_fully_offline(self):
        captured, modules = self._modules(cached=True)
        provider = DiffusersProvider()
        env = self._run(provider, modules)
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertEqual(env["TRANSFORMERS_OFFLINE"], "1")
        self.assertEqual(env["HF_HUB_DISABLE_TELEMETRY"], "1")
        self.assertEqual(env["HF_HUB_DISABLE_XET"], "1")
        self.assertIs(captured["kwargs"].get("local_files_only"), True)
        # キャッシュ確認は local_files_only で、通信していない。
        # 共有の置き場がある環境（Windows の既定など）では、その置き場と既定の
        # キャッシュの両方を確かめるので呼び出しが増える。どの呼び出しも
        # local_files_only であること（通信しないこと）だけを見る。
        self.assertTrue(captured["hub_calls"])
        for model_id, kwargs in captured["hub_calls"]:
            self.assertEqual(model_id, provider.model_id)
            self.assertIs(kwargs.get("local_files_only"), True)

    def test_uncached_model_fetches_with_telemetry_off(self):
        captured, modules = self._modules(cached=False)
        provider = DiffusersProvider()
        env = self._run(provider, modules)
        self.assertIsNone(env["HF_HUB_OFFLINE"])
        self.assertIsNone(env["TRANSFORMERS_OFFLINE"])
        self.assertEqual(env["HF_HUB_DISABLE_TELEMETRY"], "1")
        # 取得時も Xet 経路は使わない（通常の HTTPS 取得だけ）。
        self.assertEqual(env["HF_HUB_DISABLE_XET"], "1")
        self.assertIs(captured["kwargs"].get("local_files_only"), False)

    def test_local_directory_model_is_treated_as_cached(self):
        import tempfile
        captured, modules = self._modules(cached=False)
        with tempfile.TemporaryDirectory() as td:
            provider = DiffusersProvider(model_id=td)
            env = self._run(provider, modules)
        self.assertEqual(env["HF_HUB_OFFLINE"], "1")
        self.assertIs(captured["kwargs"].get("local_files_only"), True)
        # ローカルディレクトリなら hub のキャッシュ確認すらしない。
        self.assertEqual(captured["hub_calls"], [])


class ModelLoadErrorTest(unittest.TestCase):
    """読み込み失敗が、原因の分かる ModelLoadError になることの確認。

    偽の torch / diffusers を差し込んで実経路の _load_txt2img を呼び、
    CLI と画面がそのまま理由として出せる文になるかを確かめる。
    """

    def _provider(self, local_only):
        provider = DiffusersProvider()
        patcher = mock.patch.object(provider, "_hub_local_only",
                                    return_value=local_only)
        patcher.start()
        self.addCleanup(patcher.stop)
        return provider

    def _modules(self, exc):
        class FakeAutoPipelineForText2Image:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                raise exc

        return {
            "torch": SimpleNamespace(float32="float32"),
            "diffusers": SimpleNamespace(
                AutoPipelineForText2Image=FakeAutoPipelineForText2Image),
        }

    def test_error_is_runtime_error(self):
        from moviemaker.ai_provider import ModelLoadError
        self.assertTrue(issubclass(ModelLoadError, RuntimeError))

    def test_missing_library_names_the_environment(self):
        from moviemaker.ai_provider import ModelLoadError
        provider = self._provider(local_only=False)
        # sys.modules に None を入れると import が ImportError になる。
        with mock.patch.dict(sys.modules, {"torch": None}):
            with self.assertRaises(ModelLoadError) as ctx:
                provider._pipe("txt2img")
        self.assertIn("ライブラリ", str(ctx.exception))
        self.assertIn("moviemaker-venv", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, ImportError)
        self.assertEqual(provider._pipes, {})

    def test_model_without_safetensors_says_so(self):
        from moviemaker.ai_provider import ModelLoadError
        provider = self._provider(local_only=False)
        exc = OSError("does not appear to have a file named "
                      "model.safetensors")
        with mock.patch.dict(sys.modules, self._modules(exc)):
            with self.assertRaises(ModelLoadError) as ctx:
                provider._pipe("txt2img")
        self.assertIn("safetensors", str(ctx.exception))
        self.assertIn(provider.model_id, str(ctx.exception))

    def test_uncached_model_failure_mentions_fetch(self):
        from moviemaker.ai_provider import ModelLoadError
        provider = self._provider(local_only=False)
        with mock.patch.dict(sys.modules,
                             self._modules(OSError("connection failed"))):
            with self.assertRaises(ModelLoadError) as ctx:
                provider._pipe("txt2img")
        self.assertIn("取得", str(ctx.exception))
        self.assertIn(provider.model_id, str(ctx.exception))

    def test_cached_model_failure_mentions_broken_cache(self):
        from moviemaker.ai_provider import ModelLoadError
        provider = self._provider(local_only=True)
        with mock.patch.dict(sys.modules,
                             self._modules(OSError("file is truncated"))):
            with self.assertRaises(ModelLoadError) as ctx:
                provider._pipe("txt2img")
        self.assertIn("壊れている", str(ctx.exception))


class OfflineEnvSequenceTest(unittest.TestCase):
    """読み込みをまたいだ環境変数の残留が無いことの確認。

    取得済みモデルを読んだプロセスに HF_HUB_OFFLINE=1 が残ると、
    続けて未取得モデルを読むときに取得へ行けなくなる。読み込みの
    たびに決め直し、未取得では基準（最初に触れた時点の値）へ
    戻ることを確かめる。
    """

    KEYS = OfflinePolicyTest.KEYS

    def setUp(self):
        ai_module._hf_env_baseline = None

    def tearDown(self):
        ai_module._hf_env_baseline = None

    def _modules(self, cached_seq):
        """cached_seq の順に取得済み/未取得を返す偽モジュール一式。"""
        captured = {"kwargs_list": []}
        state = {"calls": 0}

        class FakeLoadedPipe:
            def to(self, device):
                return self

            def enable_model_cpu_offload(self):
                pass

        class FakeAutoPipelineForText2Image:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                captured["kwargs_list"].append(kwargs)
                return FakeLoadedPipe()

        def fake_snapshot_download(model_id, **kwargs):
            cached = cached_seq[min(state["calls"], len(cached_seq) - 1)]
            state["calls"] += 1
            if not cached:
                raise FileNotFoundError("not in cache")
            return "/fake/cache/path"

        modules = {
            "torch": SimpleNamespace(float32="float32"),
            "diffusers": SimpleNamespace(
                AutoPipelineForText2Image=FakeAutoPipelineForText2Image),
            "huggingface_hub": SimpleNamespace(
                snapshot_download=fake_snapshot_download),
        }
        return captured, modules

    def test_offline_does_not_leak_into_next_uncached_load(self):
        captured, modules = self._modules([True, False])
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in self.KEYS:
                os.environ.pop(key, None)
            with mock.patch.dict(sys.modules, modules):
                DiffusersProvider()._pipe("txt2img")
                self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
                # 環境を消さずに、続けて未取得モデルを読む。
                DiffusersProvider(model_id="other/model")._pipe("txt2img")
            self.assertIsNone(os.environ.get("HF_HUB_OFFLINE"))
            self.assertIsNone(os.environ.get("TRANSFORMERS_OFFLINE"))
            # 締めの 2 つは残る。
            self.assertEqual(os.environ.get("HF_HUB_DISABLE_TELEMETRY"), "1")
            self.assertEqual(os.environ.get("HF_HUB_DISABLE_XET"), "1")
        self.assertIs(captured["kwargs_list"][0].get("local_files_only"),
                      True)
        self.assertIs(captured["kwargs_list"][1].get("local_files_only"),
                      False)

    def test_user_set_offline_value_is_the_baseline(self):
        captured, modules = self._modules([False])
        with mock.patch.dict(os.environ, {}, clear=False):
            for key in self.KEYS:
                os.environ.pop(key, None)
            # 利用者が自分でオフラインを指定していた場合が基準になる。
            os.environ["HF_HUB_OFFLINE"] = "1"
            with mock.patch.dict(sys.modules, modules):
                DiffusersProvider()._pipe("txt2img")
            # 未取得でも、利用者の値を勝手に消さない。
            self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertIs(captured["kwargs_list"][0].get("local_files_only"),
                      False)


def _scenery_pil(size):
    """検出器が ok と判定する風景の絵を PIL 画像で返す。"""
    frame = _scene("青い空の下、赤いボールが左から右へ転がる",
                   size[0], size[1], 0.0)
    return Image.frombytes("RGB", size, bytes(frame.data))


class SeedGatePipe:
    """seed で絵が決まる偽パイプライン。

    black_seeds に入っている seed では真っ黒な絵を返し、それ以外は
    風景の絵を返す。第7班が実測した「特定の seed × strength で
    黒化する」経路の再現用。
    """

    def __init__(self, kind, black_seeds):
        self.kind = kind
        self.black_seeds = set(black_seeds)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(dict(kwargs))
        if self.kind == "txt2img":
            size = (kwargs["width"], kwargs["height"])
        else:
            size = kwargs["image"].size
        if kwargs["generator"].seed in self.black_seeds:
            image = Image.new("RGB", size, (0, 0, 0))
        else:
            image = _scenery_pil(size)
        return SimpleNamespace(images=[image])


class SeedGateFactory:
    def __init__(self, black_seeds):
        self.black_seeds = black_seeds
        self.pipes = {}
        self.requested = []

    def __call__(self, kind, model_id):
        self.requested.append((kind, model_id))
        if kind not in self.pipes:
            self.pipes[kind] = SeedGatePipe(kind, self.black_seeds)
        return self.pipes[kind]


class BlackFrameRetryTest(unittest.TestCase):
    """黒フレームの検出と、seed を変えた引き直し（第7班の対策）。"""

    def test_img2img_black_seed_is_regenerated_with_new_seed(self):
        # 第7班の実測の組み合わせ: seed 41 始まり・連番で、3 枚目の
        # seed 43 が黒化した。43 だけ黒くなる偽パイプで再現する。
        factory = SeedGateFactory(black_seeds={43})
        provider = DiffusersProvider(seed=41, pipeline_factory=factory)
        keys = provider.keyframes(INSTRUCTION, 3, 320, 240, None)
        seeds = [c["generator"].seed
                 for c in factory.pipes["img2img"].calls]
        self.assertEqual(seeds, [42, 43, 1043])
        rec = provider.records[2]
        self.assertEqual(rec["seed"], 1043)
        self.assertEqual(rec["black_retries"], 1)
        self.assertEqual(rec["seed_attempts"], [43, 1043])
        self.assertNotIn("black_frame", rec)
        # 採用された絵は黒くない。他の記録に引き直しは無い。
        self.assertFalse(is_black_frame(keys[2]))
        self.assertNotIn("black_retries", provider.records[0])
        self.assertNotIn("black_retries", provider.records[1])

    def test_black_retries_exhausted_marks_record_and_stops(self):
        factory = SeedGateFactory(black_seeds={43, 1043, 2043})
        provider = DiffusersProvider(seed=41, pipeline_factory=factory)
        provider.keyframes(INSTRUCTION, 3, 320, 240, None)
        rec = provider.records[2]
        self.assertEqual(rec["seed_attempts"], [43, 1043, 2043])
        self.assertEqual(rec["black_retries"], 2)
        self.assertIs(rec["black_frame"], True)
        self.assertEqual(rec["seed"], 2043)
        # 上限で止まる: 42 の 1 回 + 43 系の 3 回で終わる。
        seeds = [c["generator"].seed
                 for c in factory.pipes["img2img"].calls]
        self.assertEqual(seeds, [42, 43, 1043, 2043])

    def test_first_frame_black_retries_in_thumbnail(self):
        factory = SeedGateFactory(black_seeds={41})
        provider = DiffusersProvider(seed=41, pipeline_factory=factory)
        provider.thumbnail(INSTRUCTION, 320, 240, None)
        rec = provider.records[0]
        self.assertEqual(rec["seed"], 1041)
        self.assertEqual(rec["black_retries"], 1)
        self.assertEqual(rec["seed_attempts"], [41, 1041])
        self.assertNotIn("black_frame", rec)

    def test_black_retries_zero_disables_regeneration(self):
        factory = SeedGateFactory(black_seeds={41})
        provider = DiffusersProvider(seed=41, black_retries=0,
                                     pipeline_factory=factory)
        provider.thumbnail(INSTRUCTION, 320, 240, None)
        self.assertEqual(len(factory.pipes["txt2img"].calls), 1)
        self.assertIs(provider.records[0]["black_frame"], True)
        self.assertNotIn("black_retries", provider.records[0])


class CheckRecordingTest(unittest.TestCase):
    """壊れ検出の結果が生成記録に残ること（第21班の統合）。"""

    def test_check_is_recorded_for_each_generation(self):
        factory = SeedGateFactory(black_seeds=set())
        provider = DiffusersProvider(seed=41, pipeline_factory=factory)
        provider.keyframes(INSTRUCTION, 3, 320, 240, None)
        self.assertEqual(len(provider.records), 3)
        for rec in provider.records:
            self.assertEqual(rec["check"]["verdict"], "ok")
            self.assertEqual(rec["check"]["reasons"], [])
            self.assertIn("block_cv", rec["check"]["metrics"])
            self.assertNotIn("black_frame", rec)
            self.assertNotIn("black_retries", rec)

    def test_check_flags_unresolved_black_frame_as_broken(self):
        factory = SeedGateFactory(black_seeds={41, 1041, 2041})
        provider = DiffusersProvider(seed=41, pipeline_factory=factory)
        provider.thumbnail(INSTRUCTION, 320, 240, None)
        check = provider.records[0]["check"]
        self.assertEqual(check["verdict"], "broken")
        self.assertIn("blank_black", check["reasons"])

    def test_invalid_check_profile_rejected(self):
        with self.assertRaises(ValueError):
            DiffusersProvider(check_profile="portrait")

    def test_negative_black_retries_rejected(self):
        with self.assertRaises(ValueError):
            DiffusersProvider(black_retries=-1)


if __name__ == "__main__":
    unittest.main()
