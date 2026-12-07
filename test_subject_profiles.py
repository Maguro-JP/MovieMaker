"""題材プロファイル（人物既定）の試験（統合候補E）。

根拠は第19班の実走比較（runs/quality-tuning/person/RESULTS.md）と
第25班の実走（runs/quality-tuning/prompt-defaults/REPORT.md）:

- person を選ぶと生成の既定が steps 25・生成の長辺 768・
  guidance 7.5・人物向けネガティブになること。
- 題材の自動判定はしない（選ばなければ従来の既定のまま）。
- 個別指定（--steps / --negative）がプロファイルより優先すること。
- プロンプトへ品質タグ等を既定で足さないこと（指示がそのまま
  モデルへ渡ること）。
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from moviemaker import __main__ as mm_main  # noqa: E402
from moviemaker.ai_provider import DiffusersProvider  # noqa: E402
from moviemaker.presets import (  # noqa: E402
    PERSON_NEGATIVE, SUBJECT_PROFILES, resolve_subject_profile,
    subject_profile_names)
from test_ai_provider import FakeFactory  # noqa: E402

INSTRUCTION = "1girl, solo, adult woman, wearing a pink sweater, upper body"

# 第19班が D / E 設定で実際に使ったネガティブ（RESULTS.md の表と一致）。
TEAM19_NEGATIVE = (
    "deformed, disfigured, bad anatomy, extra fingers, fewer fingers, "
    "fused fingers, mutated hands, extra limbs, missing limbs, long neck, "
    "cross-eyed, asymmetric eyes, blurry, lowres, worst quality, "
    "low quality, jpeg artifacts, duplicate, morbid, mutilated")


class SubjectProfileResolutionTest(unittest.TestCase):
    def test_person_profile_values_match_team19_recommendation(self):
        profile = resolve_subject_profile("person")
        self.assertEqual(profile["steps"], 25)
        self.assertEqual(profile["gen_long_side"], 768)
        self.assertEqual(profile["guidance_scale"], 7.5)
        self.assertEqual(profile["negative_prompt"], PERSON_NEGATIVE)

    def test_person_negative_is_exactly_team19s(self):
        self.assertEqual(PERSON_NEGATIVE, TEAM19_NEGATIVE)

    def test_names(self):
        self.assertEqual(subject_profile_names(), ("person",))

    def test_unknown_profile_rejected_with_reason(self):
        with self.assertRaises(ValueError) as ctx:
            resolve_subject_profile("scenery")
        self.assertIn("scenery", str(ctx.exception))

    def test_resolve_returns_copy(self):
        got = resolve_subject_profile("person")
        got["steps"] = 999
        self.assertNotEqual(SUBJECT_PROFILES["person"]["steps"], 999)


class ProviderPersonDefaultsTest(unittest.TestCase):
    def _provider(self, **kw):
        factory = FakeFactory()
        return DiffusersProvider(pipeline_factory=factory, **kw), factory

    def test_person_kwargs_reach_the_pipe(self):
        profile = resolve_subject_profile("person")
        provider, factory = self._provider(
            steps=profile["steps"],
            gen_long_side=profile["gen_long_side"],
            guidance_scale=profile["guidance_scale"],
            negative_prompt=profile["negative_prompt"])
        provider.thumbnail(INSTRUCTION, 512, 768, None)
        call = factory.pipes["txt2img"].calls[0]
        # 生成サイズは 512x768（長辺 512 の既定では 344x512 になる）。
        self.assertEqual((call["width"], call["height"]), (512, 768))
        self.assertEqual(call["num_inference_steps"], 25)
        self.assertEqual(call["guidance_scale"], 7.5)
        self.assertEqual(call["negative_prompt"], PERSON_NEGATIVE)
        self.assertEqual(provider.records[0]["negative_prompt"],
                         PERSON_NEGATIVE)

    def test_no_quality_or_style_tags_appended(self):
        # 第25班の実測: 品質タグは既定で足しても効かず、作風タグは
        # 構図を変える。どちらも足さず、指示がそのまま渡ること。
        profile = resolve_subject_profile("person")
        provider, factory = self._provider(
            steps=profile["steps"],
            gen_long_side=profile["gen_long_side"],
            guidance_scale=profile["guidance_scale"],
            negative_prompt=profile["negative_prompt"])
        provider.thumbnail(INSTRUCTION, 512, 768, None)
        call = factory.pipes["txt2img"].calls[0]
        self.assertEqual(call["prompt"], INSTRUCTION)
        self.assertNotIn("masterpiece", call["prompt"])
        self.assertNotIn("anime style", call["prompt"])

    def test_defaults_unchanged_without_profile(self):
        # プロファイルを選ばなければ、プロバイダの既定は従来のまま。
        provider, _ = self._provider()
        self.assertEqual(provider.steps, 12)
        self.assertEqual(provider.gen_long_side, 512)
        self.assertEqual(provider.guidance_scale, 7.5)
        self.assertEqual(provider.negative_prompt, "")


class _FakeProvider:
    """CLI 配線の確認用。作られた引数を captured に残す。"""

    name = "diffusers"

    def __init__(self, captured, **kw):
        captured.update(kw)
        self.records = []


class CliSubjectTest(unittest.TestCase):
    def _run_cli(self, argv):
        captured = {}

        def build(**kw):
            return _FakeProvider(captured, **kw)

        def fake_make(instruction, out, **kw):
            class R:
                stages = []
                video_path = out
                total_frames = 0
            return R()

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("moviemaker.ai_provider.DiffusersProvider",
                            build), \
                    mock.patch.object(mm_main, "make_animation", fake_make):
                rc = mm_main.main(
                    argv + ["-o", os.path.join(td, "v.mp4")])
        return rc, captured

    def test_subject_person_applies_profile(self):
        rc, captured = self._run_cli(["指示の文", "--ai", "--subject", "person"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["steps"], 25)
        self.assertEqual(captured["gen_long_side"], 768)
        self.assertEqual(captured["guidance_scale"], 7.5)
        self.assertEqual(captured["negative_prompt"], PERSON_NEGATIVE)

    def test_explicit_options_override_profile(self):
        rc, captured = self._run_cli(
            ["指示の文", "--ai", "--subject", "person",
             "--steps", "9", "--negative", "ぼやけた絵"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["steps"], 9)
        self.assertEqual(captured["negative_prompt"], "ぼやけた絵")
        # 個別指定の無い項目はプロファイルのまま。
        self.assertEqual(captured["gen_long_side"], 768)
        self.assertEqual(captured["guidance_scale"], 7.5)

    def test_no_subject_keeps_existing_defaults(self):
        rc, captured = self._run_cli(["指示の文", "--ai"])
        self.assertEqual(rc, 0)
        self.assertEqual(captured["negative_prompt"], "")
        self.assertNotIn("gen_long_side", captured)
        self.assertNotIn("guidance_scale", captured)

    def test_subject_without_ai_is_an_error(self):
        with self.assertRaises(SystemExit):
            mm_main.main(["指示の文", "--subject", "person"])


if __name__ == "__main__":
    unittest.main()
