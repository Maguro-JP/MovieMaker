"""配布したアプリに通しの確認をさせる full_check の判定を確かめる。AI の部品は使わない。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import QSettings, Signal
from PySide6.QtMultimedia import QMediaPlayer
from moviemaker import first_setup, full_check, getting_started
from moviemaker.desktop import Editor, create_application
from moviemaker.studio import Studio
from moviemaker.pipeline import find_ffmpeg


def movie(path, source, frames=48):
    subprocess.run([find_ffmpeg(), "-y", "-loglevel", "error", "-f", "lavfi", "-i", source, "-frames:v", str(frames),
                    "-pix_fmt", "yuv420p", str(path)], check=True, timeout=60)


class FakeSetup:
    """AI の準備の手順の代わり。outcome の結果で、すぐに終わる。"""
    outcome = "ok"
    mode, fallback, cancelled = "cpu", False, False

    def __init__(self):
        self.log = ["準備の記録"]

    def run(self, *_reports):
        if self.outcome == "ok":
            self.ready.append(1)
        return self.outcome


class FullCheckTests(unittest.TestCase):
    def setUp(self):
        self.app = create_application()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # 相談のモデルの有無と空き容量を、動かす PC に任せない
        self.enterContext(patch.object(first_setup.shutil, "disk_usage", return_value=Mock(free=500 * 1024 ** 3)))
        self.writer = self.enterContext(patch.object(first_setup, "writer_ready", return_value=True))
        self.window = Editor(QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(self.window.deleteLater)

    def run_check(self, outcome="ok", source="testsrc2=size=320x180:rate=24", prepared=False, **options):
        """準備と生成だけを差し替え、指示の欄、案内の窓、作成の流れは本物を通す。"""
        ready, failing = [1] if prepared else [], getattr(self, "failing", None)

        def generate(req, *_args):
            movie(req.destination + ".tmp.mp4", source, req.seconds * req.fps)
            os.replace(req.destination + ".tmp.mp4", req.destination)

        class Job(full_check_job()):
            def run(self):
                if failing:
                    return failing(self)
                generate(self.request)
                self.outcome.emit(self.request.destination, "", False)

        FakeSetup.outcome, FakeSetup.ready = outcome, ready
        with (patch.object(getting_started, "needs_setup", lambda: not ready),
              patch.object(getting_started, "ai_state", lambda: ("cpu" if ready else "", "")),
              patch.object(first_setup, "make_setup", FakeSetup), patch.object(first_setup, "model_ready", return_value=True),
              patch.object(first_setup, "translator_ready", return_value=True), patch("moviemaker.desktop.InstructionJob", Job),
              patch.object(full_check.FullCheck, "consult", lambda _self: {"reply": "返事"}),
              patch("moviemaker.desktop.save_suggestion", lambda _settings: str(self.root / "idle-made.mp4"))):
            code = full_check.FullCheck(self.app, self.window, self.root / "out", setup_limit=10, movie_limit=30, **options).run()
        # 開いたままの再生の部品が残ると、Windows では動画を消せない
        players = [player for player in self.window.findChildren(QMediaPlayer) if not player.source().isEmpty()]
        self.assertEqual(players, [])
        return code, json.loads((self.root / "out" / "result.json").read_text(encoding="utf-8"))

    def test_setup_and_movie_pass_through_the_real_screens(self):
        code, record = self.run_check()
        self.assertEqual((code, record["ok"], record["error"]), (0, True, ""))
        self.assertEqual(record["steps"][1]["mode"], "cpu")
        self.assertEqual(record["steps"][2]["frames"], full_check.SECONDS * self.window.instructions.fps.value())
        self.assertEqual([step["name"] for step in record["steps"][3:]], ["動画編集と書き出し", "立ち絵の待機", "相談"])
        self.assertAlmostEqual(record["steps"][3]["length"], full_check.SECONDS / .75, delta=.05)  # 「スローにして」が効いた長さ
        for name in ("movie.mp4", "edited.mp4", "idle.mp4", "4-made.png", "5-idle.png", "6-edit.png"):
            self.assertTrue((self.root / "out" / name).is_file(), name)

    def test_the_movie_alone_passes_only_without_a_setup(self):
        """同梱の物だけで作れるはずの検査は、準備や取得を求められたら通さない。"""
        code, record = self.run_check(movie_only=True)
        self.assertEqual(code, 1)
        self.assertIn("取得を求める窓", record["error"])
        self.window._setup_offer.reject()
        self.window._setup_offer = None
        code, record = self.run_check(prepared=True, movie_only=True)
        self.assertEqual((code, record["error"]), (0, ""))
        self.assertEqual([step["name"] for step in record["steps"]],
                         ["指示を書いて作成を押す", "AI の準備", "動画の作成", "動画編集と書き出し"])

    def test_a_movie_that_ends_while_the_setup_window_closes_is_not_missed(self):
        agree = full_check.FullCheck.agree

        def slow(check, box, *names):
            """準備の窓を閉じる間に、作成まで終わった場合を作る。"""
            agree(check, box, *names)
            check.wait(lambda: any(self.window._instruction_result) and self.window._instruction_job is None,
                       60, "動画の作成")
        with patch.object(full_check.FullCheck, "agree", slow):
            code, record = self.run_check()
        self.assertEqual((code, record["error"]), (0, ""))

    def test_a_setup_that_stops_is_reported_with_its_message(self):
        code, record = self.run_check("torch")
        self.assertEqual(code, 1)
        self.assertIn("PyTorch（CPU 版）を入れられませんでした", record["error"])
        self.assertEqual(len(record["steps"]), 1)

    def failed_run(self):
        """1 か所だけを壊した流れを通し、止まった理由を返す。"""
        code, record = self.run_check()
        self.assertEqual((code, record["ok"]), (1, False))
        return record["error"]

    def test_a_warning_window_is_written_down_instead_of_waited_for(self):
        self.failing = lambda job: job.outcome.emit("", "モデルを取得できませんでした。", False)
        self.assertIn("モデルを取得できませんでした。", self.failed_run())

    def test_an_error_inside_a_screen_handler_does_not_pass(self):
        with patch("moviemaker.desktop.remember_video", side_effect=RuntimeError("履歴を書けない")), patch("sys.excepthook"):
            self.assertIn("履歴を書けない", self.failed_run())

    def test_edits_that_do_nothing_do_not_pass(self):
        states, reject = [], Studio.reject

        def closed(studio):
            states.append(studio.player.mediaStatus())
            reject(studio)
        with patch("moviemaker.chat.studio_command", lambda *_args: ""), patch.object(Studio, "reject", closed):
            self.assertIn("直しが動画に入っていません", self.failed_run())
        # 読み込みの途中で閉じると、裏の読み込みが動画を開いたまま残り、Windows では動画を消せない
        self.assertEqual(len(states), 1)
        self.assertNotEqual(states[0], QMediaPlayer.MediaStatus.LoadingMedia)

    def test_a_folder_with_an_old_result_is_refused_and_the_old_result_is_replaced(self):
        self.assertEqual(self.run_check()[0], 0)
        self.assertIn("前の回の動画が残っています", self.failed_run())

    def test_a_reply_that_only_tells_of_a_failure_does_not_pass(self):
        for words in ("print('こわれた返事')", "", "print('\"\"')"):
            with self.subTest(words):
                worker = self.root / "worker.py"
                worker.write_text(words, encoding="utf-8")
                check = full_check.FullCheck(self.app, self.window, self.root, movie_limit=60)
                start = self.window.conversation.process.start
                with (patch("moviemaker.chat.ai_python", lambda gpu=True: sys.executable), patch.object(getting_started, "needs_setup", lambda: False),
                      patch.object(self.window.conversation.process, "start", lambda *_args: start(sys.executable, [str(worker)])),
                      self.assertRaisesRegex(full_check.CheckFailed, "相談の返事がありません")):
                    check.consult()

    def test_a_consultation_that_ends_with_an_error_does_not_pass(self):
        stub = self.root / "stub"
        stub.mkdir()
        for name in ("torch", "transformers"):
            (stub / f"{name}.py").write_text("raise ModuleNotFoundError('No module named torch')", encoding="utf-8")
        check = full_check.FullCheck(self.app, self.window, self.root, movie_limit=60)
        with (patch("moviemaker.chat.ai_python", lambda gpu=True: sys.executable), patch.object(getting_started, "needs_setup", lambda: False), patch.dict(os.environ, PYTHONPATH=str(stub)),
              self.assertRaisesRegex(full_check.CheckFailed, "相談に使う部品が AI 環境に入っていません")):
            check.consult()

    def test_a_plain_or_still_movie_does_not_pass(self):
        for source, reason in (("color=red:size=320x180:rate=24", "ほぼ 1 色"), ("smptebars=size=320x180:rate=24", "動いていません")):
            with self.subTest(source):
                movie(self.root / "a.mp4", source)
                with self.assertRaisesRegex(full_check.CheckFailed, reason):
                    full_check.look(self.root / "a.mp4", 48)

    def test_missing_frames_and_a_broken_file_do_not_pass(self):
        movie(self.root / "a.mp4", "testsrc2=size=320x180:rate=24", 40)
        with self.assertRaisesRegex(full_check.CheckFailed, "40 枚（正しくは 48 枚）"):
            full_check.look(self.root / "a.mp4", 48)
        (self.root / "b.mp4").write_bytes(b"x")
        with self.assertRaisesRegex(full_check.CheckFailed, "読めません"):
            full_check.look(self.root / "b.mp4", 48)


def full_check_job():
    from moviemaker.instruction import InstructionJob
    return InstructionJob


if __name__ == "__main__":
    unittest.main()
