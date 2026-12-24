import contextlib
import errno
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import wave

import numpy as np

from moviemaker import ai_movie, net_route, story, story_worker


class ConnectTimeout(Exception):
    pass


# 本物の story_worker.py と chat_worker.py が読む、AI 用の部品の代わり。中継サーバーを通るときだけ、配布元に届く
UNREACHABLE = """
import os
class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        if os.environ.get("HTTPS_PROXY") == "http://px01.corp.example:8080":
            raise ValueError("配布元まで届きました")
        try:
            raise ConnectionError("Max retries exceeded")
        except ConnectionError as error:
            raise OSError("We couldn't connect to the hub") from error
AutoModelForCausalLM = StoppingCriteria = StoppingCriteriaList = AutoTokenizer
"""


class UnreachableModelTest(unittest.TestCase):
    """脚本のモデルの配布元に届かないとき、本物の子の終わり方で、つなぎ方を替えられる（B-208）。"""

    def write(self, answer):
        """短編の脚本を頼む。(子を動かした回数, 失敗の文, Windows に聞いた回数, 覚えたつなぎ方) を返す。"""
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "torch.py").write_text("set_num_threads = lambda *_: None\n", encoding="utf8")
            Path(folder, "transformers.py").write_text(UNREACHABLE, encoding="utf8")
            clean = {name: value for name, value in os.environ.items()
                     if name.upper() not in (*net_route.PROXIES, *net_route.CERTIFICATES, "MOVIEMAKER_WRITER")}
            real, started = ai_movie._run_once, []

            def run(*args):
                started.append(args)
                return real(*args)
            with patch.dict(os.environ, {**clean, "PYTHONPATH": folder}, clear=True), \
                    patch.object(net_route, "WINDOWS", True), patch.object(net_route, "_kept", {}), \
                    patch.object(net_route, "ask", return_value=answer) as ask, \
                    patch.object(net_route.urllib.request, "getproxies", return_value={}), \
                    patch("moviemaker.writer_model_store.worker_folder", return_value=None), \
                    patch("moviemaker.debuglog.write"), patch.object(ai_movie, "_run_once", run), \
                    patch.object(story, "ai_python", return_value=sys.executable):
                with self.assertRaises(RuntimeError) as failed:
                    story.worker(dict(task="scenario", brief="海", count=2, output=str(Path(folder, "out.txt"))),
                                 lambda: None, lambda _message: None)
                return len(started), str(failed.exception), ask.call_count, net_route._kept

    def test_the_script_connects_through_the_proxy_that_only_windows_knows(self):
        runs, failed, asked, kept = self.write(["ROUTE http://px01.corp.example:8080/"])
        self.assertEqual((runs, failed, asked), (2, "配布元まで届きました", 1))
        self.assertEqual(kept["HTTPS_PROXY"], "http://px01.corp.example:8080")

    def test_the_script_that_no_way_helps_tells_the_same_failure_as_before(self):
        runs, failed, asked, kept = self.write(["ROUTE direct"])
        self.assertEqual((runs, asked, kept), (1, 1, {}))
        self.assertIn("モデルをダウンロードできませんでした", failed)

    def test_the_talk_ends_in_a_way_that_the_app_can_read(self):
        """相談の子は、例外のまま終わる。アプリは、標準エラーから原因を読む。"""
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "torch.py").write_text("set_num_threads = lambda *_: None\nfloat32 = None\n", encoding="utf8")
            Path(folder, "transformers.py").write_text(UNREACHABLE, encoding="utf8")
            env = {name: value for name, value in os.environ.items() if name.upper() not in net_route.PROXIES}
            done = subprocess.run([sys.executable, "-B", str(Path(story_worker.__file__).with_name("chat_worker.py"))],
                                  input=b"[]", capture_output=True, env={**env, "PYTHONPATH": folder, "PYTHONUTF8": "1"})
        self.assertEqual(net_route.cause_in(done.stderr.decode("utf8"), done.returncode), "line")


class StoryWorkerErrorTest(unittest.TestCase):
    def test_network_failure_is_japanese(self):
        self.assertIn("インターネット", story_worker.failure_text(ConnectTimeout("timed out")))

    def test_disk_full_is_japanese(self):
        self.assertIn("ディスク", story_worker.failure_text(OSError(errno.ENOSPC, "No space")))

    def test_other_errors_keep_their_text(self):
        self.assertEqual(story_worker.failure_text(ValueError("台本が空です")), "台本が空です")


def fake_tts(text, speed=1.0):
    """1 文字 0.2 秒、高さ 200 Hz の声。本物と同じく、前後に無音が付き、話速を上げても高さは同じ。"""
    rate = 48000
    if not text.strip("…。"):
        return np.zeros(0), rate
    t = np.arange(int(rate*.2*len(text)/speed))/rate
    quiet = np.zeros(int(rate*.3/speed))
    voice = 9000*np.sin(2*np.pi*200*t)
    if "ー"*20 in text:  # 本物は、伸ばす音が 20 字ほど続くと、一瞬だけけた違いに大きい値の出る波形を返す
        voice[len(voice)//2:len(voice)//2 + rate//50] *= 2000
    return np.concatenate([quiet, voice, quiet]), rate


class NarrationTest(unittest.TestCase):
    """B-032: 場面より少し長い読み上げと、読めない台詞。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def speak(self, *scenes):
        items = [dict(index=i, path=str(self.folder/f"{i}.wav"), seconds=seconds, voice=words, fx="なし")
                 for i, (words, seconds) in enumerate(scenes, 1)]
        self.out = io.StringIO()
        with patch.dict(sys.modules, pyopenjtalk=types.SimpleNamespace(tts=fake_tts)), \
                contextlib.redirect_stdout(self.out):
            story_worker.audio(dict(items=items, seconds=1, mood="なし", score=""))
        sounds = []
        for item in items:
            with wave.open(item["path"]) as f:
                sounds.append(np.frombuffer(f.readframes(f.getnframes()), "<i2")/32767)
        return sounds

    def pitch(self, sound):
        return np.argmax(np.abs(np.fft.rfft(sound)))*24000/len(sound)

    def test_slightly_long_line_keeps_its_pitch(self):
        # 11 文字は 2 秒の場面で話速を上げる長さ、10 文字は前後の無音を除けば収まる長さ
        for words in ("あ"*11, "あ"*10, "あ"*3):
            sound, = self.speak((words, 2))
            self.assertEqual(len(sound), 48000)
            self.assertAlmostEqual(self.pitch(sound), 200, delta=2, msg=words)

    def test_unreadable_line_is_silent_and_others_continue(self):
        quiet, spoken = self.speak(("……", 2), ("あああ", 2))
        self.assertEqual((len(quiet), np.max(np.abs(quiet))), (48000, 0))
        self.assertGreater(np.max(np.abs(spoken)), .5)
        messages = [json.loads(line)[1] for line in self.out.getvalue().splitlines()]
        self.assertEqual([m for m in messages if "無音" in m],
                         ["場面 1 の台詞は読み上げられないため、無音にします"])
        # 作り直さない音声でも無音にしたことを知らせられるよう、印を残す
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ["1.silent", "1.wav", "2.wav"])

    def test_broken_waveform_is_silent(self):
        """合成が壊れた波形は、場面より長くても雑音のまま通さず、読み上げられない台詞として扱う。"""
        for seconds in (2, 10):
            quiet, = self.speak(("わ" + "ー"*24, seconds))
            self.assertEqual((len(quiet), np.max(np.abs(quiet))), (24000*seconds, 0))
            self.assertEqual([json.loads(line)[1] for line in self.out.getvalue().splitlines()][-1],
                             "場面 1 の台詞は読み上げられないため、無音にします")

    def test_all_too_long_scenes_are_named(self):
        with self.assertRaisesRegex(ValueError, "場面 1、3 の読み上げが長すぎます"):
            self.speak(("あ"*30, 2), ("あああ", 2), ("あ"*30, 2))


if __name__ == "__main__":
    unittest.main()
