"""モデルフォルダーの登録で、作成のときに読み込めない置き方を断る（1.5.23 の直し）。"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from moviemaker import ltx_model_store, vace_model_store, wan21_model_store, wan22_model_store
from moviemaker.local_video import identify

STEMS = {"transformer": "diffusion_pytorch_model", "vae": "diffusion_pytorch_model", "text_encoder": "model"}
KINDS = (("LTXConditionPipeline", "LTXVideoTransformer3DModel", 128, "ltx"),
         ("LTXPipeline", "LTXVideoTransformer3DModel", 128, "ltx"),
         ("WanPipeline", "WanTransformer3DModel", 48, "wan22"),
         ("WanPipeline", "WanTransformer3DModel", 16, "wan"),
         ("WanVACEPipeline", "WanVACETransformer3DModel", 16, "vace"))
WAN = tuple(kind for kind in KINDS if kind[3] != "ltx")
NEXT_STEP = "そろったモデルフォルダーを選び直すか、ヘルプメニューの「モデル一覧…」で取得してください。"


class FolderTestCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for name in ("tokenizer", "scheduler", "text_encoder", "transformer", "vae"):
            (self.root / name).mkdir()
        for name, stem in STEMS.items():
            (self.root / name / f"{stem}.safetensors").write_bytes(b"x")
        (self.root / "tokenizer/spiece.model").write_bytes(b"x")
        (self.root / "scheduler/scheduler_config.json").write_text("{}")
        self.kind(*KINDS[0][:3])

    def kind(self, pipeline, transformer, channels):
        (self.root / "model_index.json").write_text(json.dumps(dict(_class_name=pipeline)))
        (self.root / "transformer/config.json").write_text(
            json.dumps(dict(_class_name=transformer, in_channels=channels)))

    def weight(self, name):
        return self.root / name / f"{STEMS[name]}.safetensors"

    def index(self, name):
        return self.root / name / f"{STEMS[name]}.safetensors.index.json"

    def shards(self, name, count=2):
        return [f"{STEMS[name]}-{i + 1:05d}-of-{count:05d}.safetensors" for i in range(count)]

    def write_index(self, name, shards):
        self.index(name).write_text(
            json.dumps({"metadata": {}, "weight_map": {f"k{i}": shard for i, shard in enumerate(shards)}}))

    def split(self, name, keep_single=False):
        """単体の重みを、索引つきの分割された重みに置き換える。"""
        names = self.shards(name)
        for shard in names:
            (self.root / name / shard).write_bytes(b"x")
        self.write_index(name, names)
        if not keep_single:
            self.weight(name).unlink()
        return names

    def refused(self):
        with self.assertRaises(ValueError) as caught:
            identify(self.root)
        return str(caught.exception)

    def assertTellsWhatToDo(self, message):
        self.assertTrue(message.endswith(NEXT_STEP), message)
        self.assertNotIn("**", message)


class VariantOnlyTest(FolderTestCase):
    """決まった名前の重みが無く、別の名前（variant つき）の重みだけの置き方は、作成のときに読み込めない。"""

    def test_variant_only_weight_is_refused_with_the_missing_file(self):
        for pipeline, transformer, channels, _ in KINDS:
            self.kind(pipeline, transformer, channels)
            for name, stem in STEMS.items():
                with self.subTest(pipeline=pipeline, channels=channels, component=name):
                    variant = self.weight(name).with_name(f"{stem}.fp16.safetensors")
                    self.weight(name).rename(variant)
                    message = self.refused()
                    self.assertIn(f"{name} の重み {name}/{stem}.safetensors がありません。", message)
                    self.assertIn(f"別の名前の重み（{stem}.fp16.safetensors）は読み込めません。", message)
                    self.assertTellsWhatToDo(message)
                    variant.rename(self.weight(name))
                    self.assertTrue(identify(self.root))

    def test_variant_beside_an_empty_other_name_is_refused(self):
        for pipeline, transformer, channels, _ in KINDS:
            with self.subTest(pipeline=pipeline, channels=channels):
                self.setUp()
                self.kind(pipeline, transformer, channels)
                self.weight("transformer").rename(
                    self.root / "transformer" / "diffusion_pytorch_model.fp16.safetensors")
                (self.root / "transformer" / "old.safetensors").write_bytes(b"")
                message = self.refused()
                self.assertIn("transformer/diffusion_pytorch_model.safetensors がありません。", message)
                self.assertTellsWhatToDo(message)

    def test_many_other_names_are_shortened(self):
        self.weight("vae").unlink()
        for i in range(5):
            (self.root / "vae" / f"other{i}.safetensors").write_bytes(b"x")
        message = self.refused()
        self.assertIn("別の名前の重み（other0.safetensors、other1.safetensors、other2.safetensors、ほか 2 件）", message)

    def test_weight_that_is_a_folder_is_refused(self):
        self.weight("vae").unlink()
        self.weight("vae").mkdir()
        (self.root / "vae" / "old.safetensors").write_bytes(b"x")
        self.assertIn("vae/diffusion_pytorch_model.safetensors がありません。", self.refused())


class NamedByTheConfigTest(FolderTestCase):
    """文を読む部品（text_encoder）は、設定の transformers_weights に書かれた名前の重みを読めるので、断らない。"""

    def test_text_encoder_with_a_name_given_by_its_config_is_accepted(self):
        for pipeline, transformer, channels, engine in KINDS:
            with self.subTest(pipeline=pipeline, channels=channels):
                self.setUp()
                self.kind(pipeline, transformer, channels)
                self.weight("text_encoder").rename(self.root / "text_encoder" / "model.fp16.safetensors")
                config = self.root / "text_encoder" / "config.json"
                config.write_text(json.dumps({"transformers_weights": "model.fp16.safetensors"}))
                self.assertEqual(identify(self.root), engine)
                for unused in ("{}", '{"transformers_weights": null}', "[]", "{"):
                    config.write_text(unused)
                    self.assertIn("text_encoder/model.safetensors がありません。", self.refused())

    def test_the_name_in_the_config_is_used_only_by_the_text_encoder(self):
        self.weight("vae").rename(self.root / "vae" / "diffusion_pytorch_model.fp16.safetensors")
        (self.root / "vae" / "config.json").write_text(
            json.dumps({"transformers_weights": "diffusion_pytorch_model.fp16.safetensors"}))
        self.assertIn("vae/diffusion_pytorch_model.safetensors がありません。", self.refused())


    def test_bad_explicit_encoder_weight_is_refused_even_with_default_weight(self):
        config = self.root / "text_encoder" / "config.json"
        for value in ("absent.safetensors", "invalid.bin", "", 9, "empty.safetensors",
                      "folder.safetensors", "invalid.safetensors.index.json",
                      "missing-shard.safetensors.index.json"):
            with self.subTest(value=value):
                component = self.root / "text_encoder"
                (component / "empty.safetensors").touch()
                (component / "folder.safetensors").mkdir(exist_ok=True)
                (component / "invalid.safetensors.index.json").write_text("{")
                (component / "missing-shard.safetensors.index.json").write_text(json.dumps(
                    {"metadata": {}, "weight_map": {"k": "absent-shard.safetensors"}}))
                config.write_text(json.dumps({"transformers_weights": value}))
                message = self.refused()
                self.assertIn("text_encoder", message)
                self.assertTellsWhatToDo(message)

    def test_explicit_weight_ignores_unused_empty_default(self):
        component = self.root / "text_encoder"
        (component / "config.json").write_text(json.dumps({"transformers_weights": "chosen.safetensors"}))
        self.weight("text_encoder").write_bytes(b"")
        (component / "chosen.safetensors").write_bytes(b"x")
        self.assertEqual(identify(self.root), "ltx")

    def test_valid_explicit_encoder_index_keeps_registration(self):
        component = self.root / "text_encoder"
        config = component / "config.json"
        custom_index = "custom.safetensors.index.json"
        config.write_text(json.dumps({"transformers_weights": custom_index}))
        (component / custom_index).write_text(json.dumps(
            {"metadata": {}, "weight_map": {"k": "custom-00001-of-00001.safetensors"}}))
        shard = component / "custom-00001-of-00001.safetensors"
        shard.write_bytes(b"x")
        self.assertEqual(identify(self.root), "ltx")
        shard.write_bytes(b"")
        message = self.refused()
        self.assertIn(shard.name, message)
        self.assertTellsWhatToDo(message)


class BrokenSplitTest(FolderTestCase):
    """索引を読めない、分割が欠けている、索引の無い分割だけの置き方は、作成のときに読み込めない。"""

    def test_index_without_its_shards_is_refused_even_beside_a_valid_single_weight(self):
        # diffusers の部品は、索引があれば単体の重みを読まない
        for pipeline, transformer, channels, _ in WAN:
            self.kind(pipeline, transformer, channels)
            for name in ("transformer", "vae"):
                with self.subTest(pipeline=pipeline, channels=channels, component=name):
                    names = self.shards(name)
                    self.write_index(name, names)
                    message = self.refused()
                    self.assertIn(f"{name} の重み {name}/{names[0]}、{name}/{names[1]} がありません。", message)
                    self.assertTellsWhatToDo(message)
                    self.index(name).unlink()
                    self.assertTrue(identify(self.root))

    def test_unreadable_index_is_refused_with_its_place(self):
        shards = self.shards("transformer")
        contents = {"壊れた JSON": "{", "0 バイト": "",
                    "weight_map がリスト": json.dumps({"metadata": {}, "weight_map": []}),
                    "weight_map が無い": json.dumps({"metadata": {}}),
                    "metadata が無い": json.dumps({"weight_map": {"a": shards[0], "b": shards[1]}}),
                    "分割の名前が文字列でない": json.dumps({"metadata": {}, "weight_map": {"a": 1}}),
                    "中身が辞書でない": "[]"}
        for pipeline, transformer, channels, _ in WAN:
            self.kind(pipeline, transformer, channels)
            for label, content in contents.items():
                with self.subTest(pipeline=pipeline, channels=channels, index=label):
                    self.split("transformer", keep_single=True)
                    self.index("transformer").write_text(content)
                    message = self.refused()
                    self.assertIn("transformer の重みのインデックス "
                                  "transformer/diffusion_pytorch_model.safetensors.index.json を読めません。", message)
                    self.assertTellsWhatToDo(message)

    def test_missing_shard_is_refused_with_its_place(self):
        for pipeline, transformer, channels, _ in WAN:
            self.kind(pipeline, transformer, channels)
            for name in STEMS:
                with self.subTest(pipeline=pipeline, channels=channels, component=name):
                    self.setUp()
                    self.kind(pipeline, transformer, channels)
                    names = self.split(name)
                    self.assertTrue(identify(self.root))
                    (self.root / name / names[1]).unlink()
                    message = self.refused()
                    self.assertIn(f"{name} の重み {name}/{names[1]} がありません。", message)
                    self.assertNotIn(names[0], message)
                    self.assertTellsWhatToDo(message)

    def test_index_shard_that_is_a_folder_is_refused(self):
        for pipeline, transformer, channels, _ in WAN:
            for name in STEMS:
                with self.subTest(pipeline=pipeline, channels=channels, component=name):
                    self.setUp()
                    self.kind(pipeline, transformer, channels)
                    names = self.split(name)
                    shard = self.root / name / names[1]
                    shard.unlink()
                    shard.mkdir()
                    message = self.refused()
                    self.assertIn(f"{name}/{names[1]} がありません。", message)
                    self.assertTellsWhatToDo(message)

    def test_index_shard_in_sibling_folder_must_not_be_empty(self):
        for pipeline, transformer, channels, engine in WAN:
            for name in STEMS:
                with self.subTest(pipeline=pipeline, channels=channels, component=name):
                    self.setUp()
                    self.kind(pipeline, transformer, channels)
                    names = self.split(name)
                    folder = self.root / "shared"
                    folder.mkdir()
                    shard = folder / "shared.safetensors"
                    shard.write_bytes(b"x")
                    self.write_index(name, [names[0], "../shared/shared.safetensors"])
                    self.assertEqual(identify(self.root), engine)
                    shard.write_bytes(b"")
                    self.assertIn("shared.safetensors", self.refused())
                    self.assertIn("空（0 バイト）", self.refused())

    def test_index_in_sibling_folder_ignores_unused_empty_single(self):
        for pipeline, transformer, channels, engine in WAN:
            for name in ("transformer", "vae"):
                with self.subTest(pipeline=pipeline, channels=channels, component=name):
                    self.setUp()
                    self.kind(pipeline, transformer, channels)
                    folder = self.root / "shared"
                    folder.mkdir()
                    (folder / "valid.safetensors").write_bytes(b"x")
                    self.weight(name).write_bytes(b"")
                    self.write_index(name, ["../shared/valid.safetensors"])
                    self.assertEqual(identify(self.root), engine)

    def test_empty_index_weight_map_is_refused(self):
        for pipeline, transformer, channels, _ in WAN:
            self.setUp()
            self.kind(pipeline, transformer, channels)
            self.write_index("transformer", [])
            self.assertIn("transformer/diffusion_pytorch_model.safetensors.index.json を読めません。", self.refused())

    def test_shards_without_an_index_are_refused_with_the_index_place(self):
        for pipeline, transformer, channels, _ in WAN:
            self.kind(pipeline, transformer, channels)
            for name, stem in STEMS.items():
                with self.subTest(pipeline=pipeline, channels=channels, component=name):
                    self.setUp()
                    self.kind(pipeline, transformer, channels)
                    self.split(name)
                    self.index(name).unlink()
                    message = self.refused()
                    self.assertIn(f"{name} の分割された重みのインデックス "
                                  f"{name}/{stem}.safetensors.index.json がありません。", message)
                    self.assertTellsWhatToDo(message)

    def test_text_encoder_without_a_single_weight_follows_the_index(self):
        self.kind("WanPipeline", "WanTransformer3DModel", 48)
        self.weight("text_encoder").unlink()
        (self.root / "text_encoder" / "model.fp16.safetensors").write_bytes(b"x")
        self.index("text_encoder").write_text("{")
        self.assertIn("text_encoder/model.safetensors.index.json を読めません。", self.refused())


class LoadableStaysAcceptedTest(FolderTestCase):
    """作成のときに読み込める置き方は、登録できるままにする。"""

    def test_single_weights(self):
        for pipeline, transformer, channels, engine in KINDS:
            with self.subTest(pipeline=pipeline, channels=channels):
                self.kind(pipeline, transformer, channels)
                self.assertEqual(identify(self.root), engine)

    def test_split_weights_with_or_without_an_unused_single_weight(self):
        for pipeline, transformer, channels, engine in KINDS:
            for name in STEMS:
                for keep_single in (False, True):
                    with self.subTest(pipeline=pipeline, channels=channels, component=name, single=keep_single):
                        self.setUp()
                        self.kind(pipeline, transformer, channels)
                        self.split(name, keep_single=keep_single)
                        self.assertEqual(identify(self.root), engine)

    def test_text_encoder_single_weight_wins_over_a_broken_index(self):
        # transformers の部品は、単体の重みがあれば索引を読まない
        for pipeline, transformer, channels, engine in WAN:
            for content in ("{", "", json.dumps({"metadata": {}, "weight_map": {"a": "model-00001-of-00002.safetensors"}})):
                with self.subTest(pipeline=pipeline, channels=channels, index=content):
                    self.kind(pipeline, transformer, channels)
                    self.index("text_encoder").write_text(content)
                    self.assertEqual(identify(self.root), engine)

    def test_index_that_is_a_folder_is_not_used(self):
        for pipeline, transformer, channels, engine in WAN:
            with self.subTest(pipeline=pipeline, channels=channels):
                self.setUp()
                self.kind(pipeline, transformer, channels)
                self.index("transformer").mkdir()
                self.assertEqual(identify(self.root), engine)

    def test_index_naming_a_file_in_another_folder_is_accepted(self):
        for pipeline, transformer, channels, engine in WAN:
            with self.subTest(pipeline=pipeline, channels=channels):
                self.kind(pipeline, transformer, channels)
                self.write_index("transformer", ["../vae/diffusion_pytorch_model.safetensors"])
                self.assertEqual(identify(self.root), engine)

    def test_stray_shard_beside_a_single_weight_is_accepted(self):
        for pipeline, transformer, channels, engine in KINDS:
            with self.subTest(pipeline=pipeline, channels=channels):
                self.kind(pipeline, transformer, channels)
                stray = self.root / "transformer" / self.shards("transformer")[0]
                stray.write_bytes(b"")
                self.assertEqual(identify(self.root), engine)
                stray.unlink()

    def test_weights_linked_from_a_cache_are_accepted(self):
        blobs = self.root.parent / (self.root.name + "-blobs")
        blobs.mkdir()
        self.addCleanup(lambda: [path.unlink() for path in blobs.iterdir()] and blobs.rmdir())
        try:
            for name in STEMS:
                blob = blobs / name
                self.weight(name).rename(blob)
                os.symlink(blob, self.weight(name))
        except (OSError, NotImplementedError):
            self.skipTest("リンクを作れない環境")
        for pipeline, transformer, channels, engine in KINDS:
            with self.subTest(pipeline=pipeline, channels=channels):
                self.kind(pipeline, transformer, channels)
                self.assertEqual(identify(self.root), engine)


class FetchedShapeTest(unittest.TestCase):
    """モデル一覧の「取得」で入るフォルダーの形は、どの生成モデルでも登録できる。"""
    STORES = ((ltx_model_store, "LTXImageToVideoPipeline", "LTXVideoTransformer3DModel", 128, "ltx"),
              (wan22_model_store, "WanPipeline", "WanTransformer3DModel", 48, "wan22"),
              (wan21_model_store, "WanPipeline", "WanTransformer3DModel", 16, "wan"),
              (vace_model_store, "WanVACEPipeline", "WanVACETransformer3DModel", 16, "vace"))

    def build(self, store, pipeline, transformer, channels):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        paths = [item.path for item in store._FILES]
        for path in paths:
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")
        for path in paths:
            if path.endswith(".safetensors.index.json"):
                folder, stem = path.rsplit("/", 1)[0], path.rsplit("/", 1)[1].split(".")[0]
                shards = sorted(Path(other).name for other in paths
                                if other.startswith(f"{folder}/{stem}-") and other.endswith(".safetensors"))
                self.assertTrue(shards, path)
                (root / path).write_text(json.dumps(
                    {"metadata": {"total_size": len(shards)}, "weight_map": {f"k{i}": s for i, s in enumerate(shards)}}))
        (root / "model_index.json").write_text(json.dumps(dict(_class_name=pipeline)))
        (root / "transformer/config.json").write_text(json.dumps(dict(_class_name=transformer, in_channels=channels)))
        return root

    def test_every_fetched_folder_is_accepted(self):
        for store, pipeline, transformer, channels, engine in self.STORES:
            with self.subTest(engine=engine):
                self.assertEqual(identify(self.build(store, pipeline, transformer, channels)), engine)

    def test_fetched_folder_with_a_shard_removed_is_refused(self):
        for store, pipeline, transformer, channels, engine in self.STORES:
            with self.subTest(engine=engine):
                root = self.build(store, pipeline, transformer, channels)
                shard = next(root / item.path for item in store._FILES
                             if "-00002-of-" in item.path and item.path.startswith("text_encoder/"))
                shard.unlink()
                with self.assertRaisesRegex(ValueError, "text_encoder"):
                    identify(root)


class EmptyPartTest(FolderTestCase):
    """tokenizer と scheduler は、フォルダーがあるだけでは足りない。読み込みに要るファイルが無ければ、登録で断る。"""

    VOCABULARY = "tokenizer の語彙のファイル（tokenizer/spiece.model か tokenizer/tokenizer.json）が"
    SETTINGS = "scheduler の設定 scheduler/scheduler_config.json が"

    def test_missing_or_empty_file_is_refused_with_its_name(self):
        vocabulary, settings = self.root / "tokenizer/spiece.model", self.root / "scheduler/scheduler_config.json"
        # 語彙でないファイルだけが残っていても、読み込めない
        (self.root / "tokenizer/tokenizer_config.json").write_text("{}")
        (self.root / "tokenizer/special_tokens_map.json").write_text("{}")
        for pipeline, transformer, channels, engine in KINDS:
            self.kind(pipeline, transformer, channels)
            for path, text in ((vocabulary, self.VOCABULARY), (settings, self.SETTINGS)):
                with self.subTest(engine=engine, part=path.parent.name):
                    content = path.read_bytes()
                    path.unlink()
                    message = self.refused()
                    self.assertTrue(message.startswith(text + "ありません。"), message)
                    self.assertTellsWhatToDo(message)
                    path.write_bytes(b"")
                    message = self.refused()
                    self.assertTrue(message.startswith(text + "空（0 バイト）です。"), message)
                    self.assertTellsWhatToDo(message)
                    path.write_bytes(content)
                    self.assertEqual(identify(self.root), engine)

    def test_either_vocabulary_file_is_enough(self):
        (self.root / "tokenizer/spiece.model").rename(self.root / "tokenizer/tokenizer.json")
        self.assertEqual(identify(self.root), "ltx")
        (self.root / "tokenizer/spiece.model").write_bytes(b"")  # 使わないほうが空でも断らない
        self.assertEqual(identify(self.root), "ltx")

    def test_other_vocabulary_layouts_are_accepted(self):
        for name in ("tokenizer.4.0.0.json", "sentencepiece.bpe.model", "vocab.json"):
            with self.subTest(name=name):
                (self.root / "tokenizer/spiece.model").unlink(missing_ok=True)
                (self.root / "tokenizer" / name).write_bytes(b"x")
                self.assertEqual(identify(self.root), "ltx")
                (self.root / "tokenizer" / name).unlink()


if __name__ == "__main__":
    unittest.main()
