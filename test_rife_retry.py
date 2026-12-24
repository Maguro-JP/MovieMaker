"""補間モデル（RIFE）の配布元への問い合わせ: 一時的な不調での問い合わせ直しと、返事を待つ上限の試験。

時間は測らず、問い合わせた回数と、渡した上限の値で確かめる。
"""
import hashlib
from http.client import RemoteDisconnected
import os
from pathlib import Path
import ssl
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker import ai_movie, generate_ai, key_motion
from moviemaker.generate_ai import is_network_error


def _wrapped(cut):
    """切断（cut）を、取得の部品と同じように、通信の失敗に包む。"""
    failed = ConnectionError("Connection aborted.")
    failed.__cause__ = cut
    return failed


class _Hub(types.ModuleType):
    """huggingface_hub の代役。配布元の返事を順に返し、問い合わせと取得を数える。"""

    class LocalEntryNotFoundError(FileNotFoundError, ValueError):  # 本物と同じ親を持たせる
        pass

    def __init__(self, model, answers, etag_timeout=None):
        super().__init__("huggingface_hub")
        self.model, self.answers = model, list(answers)
        self.heads, self.downloads = [], 0
        if etag_timeout is not None:  # 取得の部品の上限を、設定で変えてある PC
            self.constants = types.SimpleNamespace(HF_HUB_ETAG_TIMEOUT=etag_timeout)

    def hf_hub_url(self, repo, name, revision=None):
        return f"https://hub.invalid/{repo}/resolve/{revision}/{name}"

    def get_session(self):
        hub = self
        class Session:
            def head(self, url, timeout=None, **kw):
                hub.heads.append(timeout)
                answer = hub.answers.pop(0) if len(hub.answers) > 1 else hub.answers[0]
                if isinstance(answer, BaseException):
                    raise answer
                return types.SimpleNamespace(status_code=answer)
        return Session()

    def hf_hub_download(self, repo, name, revision=None, local_files_only=False, **kw):
        if local_files_only:
            raise self.LocalEntryNotFoundError("手元にありません")
        self.downloads += 1
        return str(self.model)


class _SourceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / key_motion.FILE
        self.model.write_bytes(b"MODEL")
        self.pauses = []
        for target, value in (("CHECKSUM", hashlib.sha256(b"MODEL").hexdigest()),
                              ("time", types.SimpleNamespace(sleep=self.pauses.append))):
            patcher = patch.object(key_motion, target, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("MOVIEMAKER_RIFE", None)

    def _hub(self, *answers, **kw):
        hub = _Hub(self.model, answers, **kw)
        patcher = patch.dict(sys.modules, {"huggingface_hub": hub})
        patcher.start()
        self.addCleanup(patcher.stop)
        return hub


class BrokenCopyTest(_SourceTest):
    """共有の置き場の補間モデルが壊れているとき、その物に触れずに、アプリの置き場へ取り直して続ける。"""

    def setUp(self):
        super().setUp()
        self.shared, self.own = self.model.with_name("shared.onnx"), self.model.with_name("own.onnx")
        os.environ["HF_HUB_CACHE"] = str(self.model.parent / "hub")
        self.hub = self._hub(200)
        def download(repo, name, revision=None, local_files_only=False, cache_dir=None, force_download=False):
            path = self.own if cache_dir else self.shared
            if cache_dir:
                self.assertTrue(Path(cache_dir).is_relative_to(self.model.parent / "hub"))
            if local_files_only or not cache_dir and path.exists():
                if not path.exists():
                    raise self.hub.LocalEntryNotFoundError("手元にありません")
            else:
                self.assertTrue(cache_dir, "共有の置き場は書き換えません")
                self.hub.downloads += 1
                path.write_bytes(b"MODEL")
            return str(path)
        self.hub.hf_hub_download = download

    def test_a_broken_shared_copy_is_left_and_fetched_once(self):
        self.shared.write_bytes(b"#####")
        self.assertEqual(key_motion.model_path(), str(self.own))
        self.assertEqual(key_motion.model_path(), str(self.own))
        self.assertEqual((self.hub.downloads, self.shared.read_bytes()), (1, b"#####"))
        self.own.write_bytes(b"##")  # 取り直した物が壊れても、もう一度取り直す
        self.assertEqual(key_motion.model_path(), str(self.own))
        self.assertEqual(self.hub.downloads, 2)

    def test_offline_with_a_broken_copy_still_counts_as_a_network_failure(self):
        """つながらない PC では、壊れた物を使わず、補間なしの作り方に進める。"""
        self.shared.write_bytes(b"#####")
        self.hub.answers = [ConnectionError("拒否")]
        with self.assertRaises(ValueError) as caught:
            key_motion.model_path()
        self.assertTrue(is_network_error(caught.exception))

    def test_the_portrait_model_recovers_in_the_same_way(self):
        from moviemaker import portrait
        self.shared.write_bytes(b"#####")
        os.environ.pop("MOVIEMAKER_THA3", None)
        with patch.object(portrait, "CHECKSUM", hashlib.sha256(b"MODEL").hexdigest()):
            self.assertEqual(portrait.model_path(), str(self.own))
        self.assertEqual(self.shared.read_bytes(), b"#####")


class RetryTest(_SourceTest):
    """配布元の一時的な不調（500 番台）と、途中の切断は、少し待ってもう 1 回だけ問い合わせる。"""

    def test_one_server_error_is_asked_again_and_the_model_is_downloaded(self):
        for status in (500, 502, 503, 504):
            for patient in (False, True):
                with self.subTest(status=status, patient=patient):
                    self.pauses.clear()
                    hub = self._hub(status, 200)
                    self.assertEqual(key_motion.model_path(patient=patient), str(self.model))
                    self.assertEqual((len(hub.heads), hub.downloads), (2, 1))
                    self.assertEqual(self.pauses, [key_motion.RETRY_PAUSE], "問い合わせ直す前に、少し待ちます。")

    def test_repeated_server_errors_stop_after_the_second_ask(self):
        for patient in (False, True):
            with self.subTest(patient=patient):
                self.pauses.clear()
                hub = self._hub(503, 503, 200)
                with self.assertRaises(ConnectionError) as caught:
                    key_motion.model_path(patient=patient)
                self.assertTrue(is_network_error(caught.exception))
                self.assertEqual((len(hub.heads), hub.downloads, len(self.pauses)), (2, 0, 1))

    def test_unreachable_source_is_not_asked_again(self):
        # 届かない PC では、待ちを増やさない。
        for answer in (ConnectionError("拒否"), OSError("名前を引けません")):
            for patient in (False, True):
                with self.subTest(answer=answer, patient=patient):
                    hub = self._hub(answer, 200)
                    with self.assertRaises(ConnectionError):
                        key_motion.model_path(patient=patient)
                    self.assertEqual((len(hub.heads), hub.downloads, self.pauses), (1, 0, []))

    def test_one_dropped_connection_is_asked_again(self):
        # つながったあとで切られた 1 回。取得の部品は、切断を通信の失敗で包んで渡す。
        for cut in (ConnectionResetError("切断"), ConnectionAbortedError("中断"), RemoteDisconnected("返事なし"),
                    ssl.SSLEOFError("暗号化の途中で切断")):
            for patient in (False, True):
                with self.subTest(cut=type(cut).__name__, patient=patient):
                    self.pauses.clear()
                    hub = self._hub(_wrapped(cut), 200)
                    self.assertEqual(key_motion.model_path(patient=patient), str(self.model))
                    self.assertEqual((len(hub.heads), hub.downloads), (2, 1))
                    self.assertEqual(self.pauses, [key_motion.RETRY_PAUSE])

    def test_repeated_cuts_stop_after_the_second_ask(self):
        for patient in (False, True):
            with self.subTest(patient=patient):
                hub = self._hub(_wrapped(ConnectionResetError("切断")), _wrapped(ConnectionResetError("切断")), 200)
                with self.assertRaises(ConnectionError) as caught:
                    key_motion.model_path(patient=patient)
                self.assertTrue(is_network_error(caught.exception))
                self.assertEqual((len(hub.heads), hub.downloads), (2, 0))

    def test_source_that_drops_out_on_the_second_ask_counts_as_unreachable(self):
        hub = self._hub(503, ConnectionError("拒否"))
        with self.assertRaises(ConnectionError) as caught:
            key_motion.model_path()
        self.assertTrue(is_network_error(caught.exception))
        self.assertEqual((len(hub.heads), hub.downloads), (2, 0))

    def test_pause_is_short(self):
        self.assertLessEqual(key_motion.RETRY_PAUSE, 1, "届かない PC での待ちを、1 秒より長くは増やしません。")


class LimitTest(_SourceTest):
    """返事を待つ上限: 補間なしで続けられる呼び方は短く、止まる呼び方は取得の部品と同じ長さにする。"""

    def test_optional_check_keeps_the_short_limit(self):
        hub = self._hub(503, 200)
        key_motion.model_path()
        self.assertEqual(hub.heads, [key_motion.PROBE_SECONDS] * 2)
        self.assertEqual(key_motion.PROBE_SECONDS, 5)

    def test_patient_check_waits_as_long_as_the_downloader(self):
        hub = self._hub(503, 200)
        key_motion.model_path(patient=True)
        self.assertEqual(hub.heads, [10, 10], "取得の部品の既定の上限（10 秒）と同じにします。")

    def test_patient_check_follows_the_downloader_setting(self):
        hub = self._hub(200, etag_timeout=30)
        key_motion.model_path(patient=True)
        self.assertEqual(hub.heads, [30])
        hub = self._hub(200, etag_timeout=30)
        key_motion.model_path()
        self.assertEqual(hub.heads, [key_motion.PROBE_SECONDS], "続けられる呼び方は、設定があっても短いままです。")

    def test_worker_is_patient_only_when_the_check_must_not_fail(self):
        asked = []
        worker = types.ModuleType("key_motion")
        worker.model_path = lambda patient=False: asked.append(patient)
        with patch.dict(sys.modules, {"key_motion": worker}), patch.object(generate_ai, "stage", lambda *a: None):
            generate_ai.main(dict(engine="rife_check", optional=False))  # Wan 2.1、VACE、自分の原画の間
            generate_ai.main(dict(engine="rife_check"))
            generate_ai.main(dict(engine="rife_check", optional=True))   # SD-Turbo
        self.assertEqual(asked, [True, True, False])


class JoinLimitTest(_SourceTest):
    """問い合わせのスレッドを待つ時間を、こちらで区切っていること（返事をしない配布元で、作成を止めない）。

    返事をする配布元で動かし、join に渡した上限の値を見る。区切りを外しても、試験は止まらずに落ちる。
    """

    def setUp(self):
        super().setUp()
        self.limits = []
        joined = threading.Thread.join
        def join(thread, timeout=None):
            self.limits.append(timeout)
            return joined(thread, timeout)
        patcher = patch.object(threading.Thread, "join", join)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_wait_for_the_answer_is_limited(self):
        self._hub(200)
        key_motion.model_path()
        self.assertEqual(self.limits, [key_motion.PROBE_SECONDS])

    def test_patient_wait_is_limited_to_the_downloader_limit(self):
        self._hub(200)
        key_motion.model_path(patient=True)
        self.assertEqual(self.limits, [10])

    def test_second_ask_is_limited_too(self):
        self._hub(503, 200)
        key_motion.model_path()
        self.assertEqual(self.limits, [key_motion.PROBE_SECONDS] * 2)


class _SceneTest(unittest.TestCase):
    """短編の場面を、代役の作画（補間モデルを使えなければ重ね合わせ）で作る。"""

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
        self.fail = None     # 作画の途中で出す失敗
        self.generated, self.progress = [], []

    def _generate(self, req, destination, check, stage, *args, **kw):
        stage("AI", "生成環境を起動しています。")
        if req.engine == "turbo":
            stage("補間", ai_movie.RIFE_CHECKING)  # 作る側も、作画の前に補間モデルを確かめる
        self.generated.append("補間" if self.ready or req.engine != "turbo" else "重ね合わせ")
        if self.generated[-1] == "重ね合わせ":
            stage("補間", ai_movie.RIFE_FALLBACK)
        stage("作画", "1/3")
        if self.fail:
            raise self.fail
        Path(destination).write_bytes(self.movie)

    def _visual(self, story=None):
        from moviemaker.story import visual
        self.progress.clear()
        with patch("moviemaker.story.generate", side_effect=self._generate), \
             patch("moviemaker.story.rife_ready", side_effect=lambda *a, **kw: self.ready):
            return visual(story or self.story, self.shot, self.folder, lambda: None, self.progress.append)


class ReusedSceneTextTest(_SceneTest):
    """作成済みの場面を使うときの文: 重ね合わせの場面は、あとで作り直すことまで伝える。"""

    PLAIN = "作成済みの映像を再利用します"

    def test_blended_scene_says_it_will_be_remade(self):
        from moviemaker import story
        self._visual()
        self._visual()
        self.assertEqual(self.generated, ["重ね合わせ"])
        self.assertEqual(self.progress, [story.BLEND_REUSED], "知らせは 1 行だけ出します。")
        self.assertNotIn("\n", story.BLEND_REUSED)
        for word in ("重ね合わせ", "再利用します", "補間モデルを使えるようになると", "作り直します"):
            self.assertIn(word, story.BLEND_REUSED)
        self.assertNotIn("**", story.BLEND_REUSED)

    def test_interpolated_scene_keeps_the_plain_text(self):
        self.ready = True
        self._visual()
        self._visual()
        self.assertEqual((self.generated, self.progress), (["補間"], [self.PLAIN]))

    def test_other_engines_keep_the_plain_text(self):
        from moviemaker.story import Story
        wan = Story("test", (self.shot,), engine="wan")
        self._visual(wan)
        self._visual(wan)
        self.assertEqual((self.generated, self.progress), (["補間"], [self.PLAIN]))


class RemakeNoticeTest(_SceneTest):
    """重ね合わせの場面を作り直すときは、作画に入る前に、作り直す理由を 1 行出す。"""

    def test_reason_is_shown_before_the_drawing_starts(self):
        from moviemaker import story
        self._visual()
        self.ready = True
        self._visual()
        self.assertEqual(self.generated, ["重ね合わせ", "補間"])
        self.assertLess(self.progress.index(story.BLEND_REMAKE), self.progress.index("AI  生成環境を起動しています。"),
                        "作り直しに入る前に出します。")
        # 文は 1 行ずつ入れ替わる。作画が始まるまで（補間モデルの確認の間）は、理由の文を出しておく。
        self.assertEqual(self.progress[self.progress.index("作画  1/3") - 1], story.BLEND_REMAKE)
        self.assertNotIn(f"補間  {ai_movie.RIFE_CHECKING}", self.progress[self.progress.index(story.BLEND_REMAKE):],
                         "済んだ確認の文を、もう一度出しません。")
        self.assertNotIn("\n", story.BLEND_REMAKE)
        for word in ("補間モデルを使えるようになった", "重ね合わせで作った場面", "補間で作り直します"):
            self.assertIn(word, story.BLEND_REMAKE)

    def test_no_reason_is_shown_when_nothing_is_remade(self):
        from moviemaker import story
        self._visual()   # 初めて作る
        self.assertIn(f"補間  {ai_movie.RIFE_CHECKING}", self.progress, "初めて作るときの確認中の文は、今までどおり出します。")
        self.assertNotIn(story.BLEND_REMAKE, self.progress)
        self._visual()   # 補間モデルを使えないので、重ね合わせの場面を使う
        self.assertNotIn(story.BLEND_REMAKE, self.progress)
        self.ready = True
        self._visual()
        self._visual()   # 補間で作った場面を使う
        self.assertNotIn(story.BLEND_REMAKE, self.progress)

    def test_failed_remake_still_stops_and_keeps_the_blended_scene(self):
        from moviemaker import story
        blended = self._visual()
        self.ready, self.fail = True, RuntimeError("作画に失敗しました。")
        with self.assertRaisesRegex(RuntimeError, "作画に失敗しました。"):
            self._visual()
        self.assertIn(story.BLEND_REMAKE, self.progress)
        self.assertEqual(blended.read_bytes(), self.movie)
        self.assertEqual(sorted(p.name for p in blended.parent.iterdir()), [blended.name], "書きかけの映像を残しません。")


if __name__ == "__main__":
    unittest.main()
