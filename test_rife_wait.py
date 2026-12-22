"""補間モデル（RIFE）を取得できない PC で、確認の待ちを繰り返さないことの試験。

時間は測らず、確認（rife_check）と配布元への問い合わせを呼んだ回数で確かめる。
"""
import hashlib
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import types
import unittest
import zlib
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker import ai_movie, key_motion
from moviemaker.ai_movie import generate, run_process
from moviemaker.generate_ai import is_network_error
from moviemaker.instruction import Request


def _png(path, w=64, h=64, gray=0x80):
    raw = b"".join(b"\x00" + bytes([gray]) * (w * 3) for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class RememberedFailureTest(unittest.TestCase):
    """取得できなかった結果を覚えておき、次の生成では確認をせずに重ね合わせへ進む。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        ai_movie.forget_rife_failure()
        self.addCleanup(ai_movie.forget_rife_failure)
        self.clock = 1000.0
        patcher = patch("moviemaker.ai_movie._now", lambda: self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.reachable = False
        self.configs, self.commands, self.stages = [], [], []

    def _fake(self, args, folder, check, stage, config=None):
        if config is None:
            self.commands.append(args)
            return run_process(args, folder, check, stage)
        self.configs.append(config)
        if config["engine"] == "rife_check":
            stage("RIFE", "補間モデルを確認しています。")  # worker の文
            if not self.reachable:
                if not config.get("optional"):
                    raise RuntimeError("補間モデル（RIFE 4.22 Lite、約 19 MB）を取得できませんでした。")
                stage("rife_missing", "")
        elif config["engine"] in ("turbo", "wan", "rife"):
            for i in range(config["count"]):
                _png(folder / f"{i:04d}.png")

    def _make(self, name, engine="turbo"):
        out = os.path.join(self.tmp.name, name + ".mp4")
        req = Request("海", None, 1, 24, out, size=(64, 64), engine=engine)
        with patch("moviemaker.ai_movie.run_process", side_effect=self._fake):
            generate(req, out, lambda: None, lambda *a: self.stages.append(a))
        return out

    def _checks(self):
        return [c for c in self.configs if c["engine"] == "rife_check"]

    def _blended(self, command):
        return "framerate=fps=24" in command[command.index("-vf") + 1]

    def test_next_generation_skips_the_check_after_a_failure(self):
        for name in ("場面 1", "場面 2", "場面 3"):
            self.assertTrue(Path(self._make(name)).is_file())
        self.assertEqual(len(self._checks()), 1, "2 本目からは、確認をせずに進みます。")
        self.assertEqual([self._blended(c) for c in self.commands], [True, True, True])
        self.assertFalse([c for c in self.configs if c["engine"] == "rife"])
        notices = [detail for _title, detail in self.stages if "重ね合わせ" in str(detail)]
        self.assertEqual(len(notices), 3, "重ね合わせで作ることは、1 本ごとに 1 回知らせます。")
        for notice in notices:
            self.assertIn("補間モデル", notice)
            self.assertIn("約 19 MB", notice)
        # 確認を省いた回は、補間で作り直すための手順（待つ時間、開き直す）が分かる文にする。
        minutes = ai_movie.RIFE_RETRY_SECONDS // 60
        for notice in notices[1:]:
            self.assertIn(f"{minutes} 分", notice)
            self.assertIn("開き直す", notice)

    def test_check_runs_again_after_the_memory_expires(self):
        self._make("前")
        self.clock += ai_movie.RIFE_RETRY_SECONDS - 1
        self._make("期限の前")
        self.assertEqual(len(self._checks()), 1)
        self.clock += 2
        self.reachable = True  # つながるようになった
        self._make("期限のあと")
        self.assertEqual(len(self._checks()), 2)
        self.assertFalse(self._blended(self.commands[-1]), "取得できるようになったら、補間で作ります。")
        self.assertEqual(len([c for c in self.configs if c["engine"] == "rife"]), 1)
        self._make("その次")
        self.assertEqual(len(self._checks()), 3, "取得できた結果は覚えず、毎回 手元の物を確かめます。")

    def test_other_engines_still_check_and_stop(self):
        self._make("SD-Turbo")
        with self.assertRaises(RuntimeError):
            self._make("Wan", engine="wan")
        self.assertEqual([bool(c.get("optional")) for c in self._checks()], [True, False])

    def test_waiting_text_says_what_happens_when_the_model_is_unavailable(self):
        self._make("SD-Turbo")
        check_at = [d for _t, d in self.stages].index(ai_movie.RIFE_CHECKING)
        fallback_at = [d for _t, d in self.stages].index(ai_movie.RIFE_FALLBACK)
        self.assertLess(check_at, fallback_at)
        self.assertIn("補間モデル（RIFE 4.22 Lite、約 19 MB）を確認しています", ai_movie.RIFE_CHECKING)
        self.assertIn("補間を使わずに続けます", ai_movie.RIFE_CHECKING)
        # 続け方を書いた文を、worker の短い文で上書きしない。
        self.assertNotIn("補間モデルを確認しています。", [d for _t, d in self.stages])

    def test_other_engines_keep_the_plain_waiting_text(self):
        self.reachable = True
        self._make("Wan", engine="wan")
        details = [d for _t, d in self.stages]
        self.assertIn("補間モデルを確認しています。", details)
        self.assertNotIn(ai_movie.RIFE_CHECKING, details, "止まる方式で「続けます」と書きません。")


class _Hub(types.ModuleType):
    """huggingface_hub の代役。問い合わせと取得を呼んだ回数を数える。"""

    class LocalEntryNotFoundError(Exception):
        pass

    def __init__(self, model, answer, probe=True):
        super().__init__("huggingface_hub")
        self.model, self.answer, self.cached = model, answer, None
        self.heads, self.local_lookups, self.downloads = [], 0, 0
        if probe:  # 問い合わせの部品を持たない版も再現できるようにする
            self.hf_hub_url, self.get_session = self._url, self._session

    def _url(self, repo, name, revision=None):
        return f"https://hub.invalid/{repo}/resolve/{revision}/{name}"

    def _session(self):
        hub = self
        class Session:
            def head(self, url, timeout=None, **kw):
                hub.heads.append((url, timeout))
                if isinstance(hub.answer, BaseException):
                    raise hub.answer
                if callable(hub.answer):
                    hub.answer()
                    return types.SimpleNamespace(status_code=200)
                return types.SimpleNamespace(status_code=hub.answer)
        return Session()

    def hf_hub_download(self, repo, name, revision=None, local_files_only=False, **kw):
        if local_files_only:
            self.local_lookups += 1
            if self.cached is None:
                raise self.LocalEntryNotFoundError("手元にありません")
            return str(self.cached)
        self.downloads += 1
        if self.model is None:
            raise self.LocalEntryNotFoundError("取得できません")
        return str(self.model)


class ModelPathTest(unittest.TestCase):
    """補間モデルの場所の決め方: 手元の物を先に使い、配布元には時間を区切って 1 回だけ問い合わせる。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "取得した物" / key_motion.FILE
        self.model.parent.mkdir()
        self.model.write_bytes(b"MODEL")
        for target, value in (("CHECKSUM", hashlib.sha256(b"MODEL").hexdigest()), ("RETRY_PAUSE", 0)):
            patcher = patch.object(key_motion, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MOVIEMAKER_RIFE", None)

    def _hub(self, model, answer, probe=True):
        hub = _Hub(model, answer, probe)
        patcher = patch.dict(sys.modules, {"huggingface_hub": hub})
        patcher.start()
        self.addCleanup(patcher.stop)
        return hub

    def test_cached_model_is_used_without_asking_the_source(self):
        hub = self._hub(None, ConnectionError("届きません"))
        hub.cached = self.model
        self.assertEqual(key_motion.model_path(), str(self.model))
        self.assertEqual((hub.heads, hub.local_lookups, hub.downloads), ([], 1, 0))

    def test_cached_model_is_still_verified(self):
        hub = self._hub(None, 200)
        hub.cached = self.root / "壊れた物.onnx"
        hub.cached.write_bytes(b"BROKEN")
        with self.assertRaisesRegex(ValueError, "一致しません"):
            key_motion.model_path()

    def test_unreachable_source_is_asked_only_once(self):
        # 500 番台は、配布元の一時的な不調かもしれないので、もう 1 回だけ問い合わせる（test_rife_retry.py）。
        for answer, asks in ((ConnectionError("拒否"), 1), (OSError("名前を引けません"), 1), (503, 2), (500, 2)):
            with self.subTest(answer=answer):
                hub = self._hub(self.model, answer)
                with self.assertRaises(ConnectionError) as caught:
                    key_motion.model_path()
                self.assertTrue(is_network_error(caught.exception))
                self.assertEqual(len(hub.heads), asks)
                self.assertEqual({timeout for _url, timeout in hub.heads}, {key_motion.PROBE_SECONDS})
                self.assertEqual(hub.downloads, 0, "届かないと分かったら、取得の繰り返しには進みません。")

    def test_no_answer_gives_up_at_the_limit(self):
        release = threading.Event()
        self.addCleanup(release.set)
        hub = self._hub(self.model, release.wait)  # 返事が来ない配布元
        with patch.object(key_motion, "PROBE_SECONDS", 0.05):
            with self.assertRaises(ConnectionError) as caught:
                key_motion.model_path()
        self.assertTrue(is_network_error(caught.exception))
        self.assertEqual(hub.downloads, 0)

    def test_reachable_source_downloads_as_before(self):
        for answer in (200, 302, 403, 407, 429):  # 4xx は、取得の部品の今までの判断に任せる
            with self.subTest(answer=answer):
                hub = self._hub(self.model, answer)
                self.assertEqual(key_motion.model_path(), str(self.model))
                self.assertEqual((len(hub.heads), hub.local_lookups, hub.downloads), (1, 1, 1))

    def test_hub_without_the_probe_tools_downloads_as_before(self):
        hub = self._hub(self.model, 200, probe=False)
        self.assertEqual(key_motion.model_path(), str(self.model))
        self.assertEqual((hub.heads, hub.downloads), ([], 1))

    def test_configured_model_wins(self):
        hub = self._hub(None, ConnectionError("届きません"))
        with patch.dict(os.environ, {"MOVIEMAKER_RIFE": str(self.model)}):
            self.assertEqual(key_motion.model_path(), str(self.model))
        self.assertEqual((hub.heads, hub.downloads), ([], 0))


class BlendedSceneTest(unittest.TestCase):
    """短編で、重ね合わせで作った SD-Turbo の場面は、補間モデルを使えるようになったら作り直す。"""

    @classmethod
    def setUpClass(cls):
        import subprocess
        from moviemaker.pipeline import find_ffmpeg
        with tempfile.TemporaryDirectory() as tmp:
            sample = Path(tmp) / "sample.mp4"
            subprocess.run([find_ffmpeg(), "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=gray:s=64x64:r=24:d=1",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(sample)], check=True)
            cls.movie = sample.read_bytes()

    def setUp(self):
        from moviemaker.story import Shot, Story
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.shot = Shot("海辺を歩く猫")
        self.story = Story("test", (self.shot,), engine="turbo")
        self.ready = False   # 補間モデルを使えるか
        self.generated, self.asked, self.progress = [], [], []

    def _generate(self, req, destination, check, stage, *args, **kw):
        blend = not self.ready
        self.generated.append("重ね合わせ" if blend else "補間")
        if blend:
            stage("補間", ai_movie.RIFE_FALLBACK_AGAIN if len(self.generated) > 1 else ai_movie.RIFE_FALLBACK)
        Path(destination).write_bytes(self.movie)

    def _rife_ready(self, folder, check, stage, optional):
        self.asked.append(optional)
        return self.ready

    def _visual(self, story=None):
        from moviemaker.story import visual
        with patch("moviemaker.story.generate", side_effect=self._generate), \
             patch("moviemaker.story.rife_ready", side_effect=self._rife_ready):
            return visual(story or self.story, self.shot, self.folder, lambda: None, self.progress.append)

    def test_blended_scene_is_kept_apart_and_reused_while_the_model_is_unavailable(self):
        from moviemaker.story import visual_path
        planned = visual_path(self.story, self.shot, self.folder)
        first = self._visual()
        self.assertNotEqual(first, planned, "重ね合わせで作った場面は、補間で作った場面と別の名前で保存します。")
        self.assertTrue(first.is_file())
        self.assertFalse(planned.exists())
        self.assertEqual(visual_path(self.story, self.shot, self.folder), first, "再生と長さの確認は、今ある映像を見ます。")
        self.assertEqual(self.asked, [], "初めて作るときは、作る側の確認だけで足ります。")
        again = self._visual()
        self.assertEqual(again, first)
        self.assertEqual(self.generated, ["重ね合わせ"], "補間モデルを使えない間は、作り直しません。")
        self.assertEqual(self.asked, [True])
        from moviemaker.story import BLEND_REUSED
        self.assertIn(BLEND_REUSED, self.progress)  # 文の中身は test_rife_retry.py で確かめる

    def test_blended_scene_is_remade_once_the_model_is_available(self):
        from moviemaker.story import visual_path
        planned = visual_path(self.story, self.shot, self.folder)
        blended = self._visual()
        self.ready = True
        remade = self._visual()
        self.assertEqual(self.generated, ["重ね合わせ", "補間"])
        self.assertEqual(remade, planned)
        self.assertTrue(remade.is_file())
        self.assertEqual(visual_path(self.story, self.shot, self.folder), planned)
        self.assertTrue(blended.is_file(), "前の映像は消しません。")
        # 補間で作った場面は、補間モデルを使えなくなっても、重ね合わせで作り直さない。
        self.ready = False
        self.asked.clear()
        self.assertEqual(self._visual(), planned)
        self.assertEqual(self.generated, ["重ね合わせ", "補間"])
        self.assertEqual(self.asked, [], "補間で作った場面があれば、確認もしません。")

    def test_scene_made_with_interpolation_keeps_its_name(self):
        from moviemaker.story import visual_path
        self.ready = True
        planned = visual_path(self.story, self.shot, self.folder)
        self.assertEqual(self._visual(), planned)
        self.assertEqual(self._visual(), planned)
        self.assertEqual((self.generated, self.asked), (["補間"], []))

    def test_remaking_falls_back_to_the_blended_scene_when_the_check_fails(self):
        blended = self._visual()
        with patch.object(self, "_rife_ready", side_effect=RuntimeError("AI の準備がまだです。")):
            self.assertEqual(self._visual(), blended)
        self.assertEqual(self.generated, ["重ね合わせ"])

    def test_blending_again_keeps_the_existing_blended_scene(self):
        # 確認では使えたのに、作るときに取得できなかった場合。同じ作り方の映像を、上書きせずに使う。
        blended = self._visual()
        with patch.object(self, "_rife_ready", return_value=True):
            self.assertEqual(self._visual(), blended)
        self.assertEqual(self.generated, ["重ね合わせ", "重ね合わせ"])
        self.assertEqual(blended.read_bytes(), self.movie)


class InbetweenMessageTest(unittest.TestCase):
    """自分の原画の間を作るとき、補間モデルを取得できなければ、足りない物が分かる文で止める。"""

    def test_inbetween_checks_the_model_first_and_names_what_is_missing(self):
        from moviemaker.generate_ai import RIFE_UNAVAILABLE
        with tempfile.TemporaryDirectory() as tmp:
            keys = [os.path.join(tmp, f"原画{i}.png") for i in range(2)]
            for path in keys:
                _png(path)
            out = os.path.join(tmp, "out.mp4")
            req = Request("", None, 1, 24, out, size=(64, 64), engine="rife")
            configs = []
            def fake(args, folder, check, stage, config=None):
                configs.append(config)
                if config["engine"] == "rife_check":
                    raise RuntimeError(RIFE_UNAVAILABLE)  # worker が、取得できないときに出す文
            ai_movie.forget_rife_failure()
            with patch("moviemaker.ai_movie.run_process", side_effect=fake):
                with self.assertRaises(RuntimeError) as caught:
                    generate(req, out, lambda: None, lambda *_: None, drawings=keys)
        self.assertEqual([(c["engine"], bool(c.get("optional"))) for c in configs], [("rife_check", False)])
        self.assertIn("補間モデル", str(caught.exception))
        self.assertIn("約 19 MB", str(caught.exception))
        self.assertNotIn("数 GB", str(caught.exception))

    def test_inbetween_runs_after_the_check_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            keys = [os.path.join(tmp, f"原画{i}.png") for i in range(2)]
            for path in keys:
                _png(path)
            out = os.path.join(tmp, "out.mp4")
            req = Request("", None, 1, 24, out, size=(64, 64), engine="rife")
            engines = []
            def fake(args, folder, check, stage, config=None):
                if config is None:
                    return run_process(args, folder, check, stage)
                engines.append(config["engine"])
                if config["engine"] == "rife":
                    for i in range(config["count"]):
                        _png(folder / f"{i:04d}.png")
            with patch("moviemaker.ai_movie.run_process", side_effect=fake):
                generate(req, out, lambda: None, lambda *_: None, drawings=keys)
            self.assertEqual(engines, ["rife_check", "rife"])
            self.assertTrue(Path(out).is_file())


if __name__ == "__main__":
    unittest.main()
