"""配布したアプリに通しの確認をさせる full_check の判定を確かめる。AI の部品は使わない。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import SIGNAL, QSettings, QThread, Signal
from PySide6.QtMultimedia import QMediaPlayer
from moviemaker import ai_movie, bundled_ai, first_setup, full_check, generate_ai, getting_started, model_download_view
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

    def run_bundled(self, launches=("bundled",), setup=False, told=(), source="testsrc2=size=320x180:rate=24", work=None, **options):
        """同梱の AI 用の Python だけで作る検査を通す。モデルの取得と Python の起動は、始めようとした事だけを残す。"""
        place = self.root / "ai-python"
        programs = {"bundled": str(bundled_ai.python_in(place)), "other": str(self.root / "他の Python" / "python.exe")}
        fetched = []

        class Transfer(model_download_view.Transfer):  # 知らせ（Signal）は本物の物を使う。書き写すと、本物に増えたときに始められなくなる
            def run(self):
                fetched.append(self.profile.title)
                self.result.emit(self.profile.file_count, "")

        class Job(full_check_job()):
            def run(self):
                while told and self.receivers(SIGNAL("stage(QString,QString)")) < 2:  # 本物は、描き終えてから知らせる
                    self.msleep(5)
                for text in told:
                    self.stage.emit("補間", text)
                if work:
                    return work(self)
                for name in launches:
                    with self_test.assertRaises(OSError):
                        subprocess.Popen([programs[name], "-u", "generate_ai.py"])
                movie(self.request.destination, source, self.request.seconds * self.request.fps)
                self.outcome.emit(self.request.destination, "", False)

        self_test, FakeSetup.outcome, FakeSetup.ready = self, "ok", []
        with (patch.object(getting_started, "needs_setup", lambda: setup), patch.object(first_setup, "make_setup", FakeSetup),
              patch.object(getting_started, "ai_state", lambda: ("" if setup else "cpu", "")),
              patch.object(getting_started, "bundle_in_use", lambda: not setup),
              patch.object(bundled_ai, "folder", lambda: place), patch.object(model_download_view, "Transfer", Transfer),
              patch.object(first_setup, "model_ready", lambda _engine: len(fetched) > 0),
              patch.object(first_setup, "translator_ready", lambda *_args: len(fetched) > 1),
              patch("moviemaker.desktop.InstructionJob", Job)):
            code = full_check.FullCheck(self.app, self.window, self.root / "out", setup_limit=10, movie_limit=30,
                                        bundled_python=True, **options).run()
            box = self.window._setup_offer
            if box.isVisible():  # 済んで閉じた窓をもう一度閉じると、続きの作成がまた始まる
                box.reject()
        return code, json.loads((self.root / "out" / "result.json").read_text(encoding="utf-8")), fetched

    def test_the_bundled_python_alone_makes_the_movie_after_the_app_fetches_the_models(self):
        code, record, fetched = self.run_bundled()
        self.assertEqual((code, record["error"]), (0, ""))
        self.assertEqual(len(fetched), 1)  # 絵を描くモデルだけ。日本語の指示は、そのまま読める
        self.assertEqual([step["name"] for step in record["steps"]],
                         ["指示を書いて作成を押す", "モデルの取得", "動画の作成", "動画編集と書き出し"])
        self.assertEqual(record["steps"][2]["ai_python_launches"], 1)
        self.assertEqual(record["steps"][2]["length"], full_check.SECONDS)

    def test_a_setup_asked_beside_the_bundled_python_does_not_pass(self):
        """同梱の物が使えないと、アプリは「AI の準備」に戻る。それで動画ができても、同梱の物は確かめられていない。"""
        code, record, _ = self.run_bundled(setup=True)
        self.assertEqual(code, 1)
        self.assertIn("「AI の準備」を求めました", record["error"])
        self.assertEqual(FakeSetup.ready, [])

    def test_another_python_on_the_pc_does_not_pass(self):
        code, record, _ = self.run_bundled(launches=("bundled", "other"))
        self.assertEqual(code, 1)
        self.assertIn("同梱の物でない Python", record["error"])
        self.assertIn("他の Python", record["error"])

    def test_a_movie_without_the_bundled_python_does_not_pass(self):
        code, record, _ = self.run_bundled(launches=())
        self.assertEqual(code, 1)
        self.assertIn("同梱の AI 用の Python が動いていません", record["error"])

    def test_a_movie_finished_with_a_substitute_does_not_pass(self):
        code, record, _ = self.run_bundled(told=("1 / 2", ai_movie.RIFE_STOPPED))
        self.assertEqual(code, 1)
        self.assertIn(ai_movie.RIFE_STOPPED, record["error"])

    def test_a_movie_that_was_only_enlarged_does_not_pass(self):
        code, record, _ = self.run_bundled(told=(generate_ai.SHARPEN_UNAVAILABLE.format(512, 288),))
        self.assertEqual(code, 1)
        self.assertIn("代わりの作り方で仕上げました", record["error"])

    def test_the_app_gives_up_by_itself_with_a_reason_and_stops_the_work(self):
        """外から止められると、理由も画面も残らず、AI 用の Python が動いたままになる。"""
        ended = []

        def stuck(job):
            while job.receivers(SIGNAL("stage(QString,QString)")) < 2:
                job.msleep(5)
            job.stage.emit("AI作画", "絵を描いています")
            job.cancelled.wait(30)
            ended.append(time.monotonic())
            job.outcome.emit("", "", True)
        code, record, _ = self.run_bundled(work=stuck, total_limit=3)
        self.assertEqual(code, 1)
        self.assertRegex(record["error"], "動画の作成の途中で、確認の全体の上限")
        self.assertIn("AI作画  絵を描いています", record["last_told"])
        self.assertEqual(len(ended), 1)
        self.assertTrue((self.root / "out" / "4-made.png").is_file())

    def test_a_preparation_that_does_not_end_is_stopped_too(self):
        stopped = []

        class Stuck(FakeSetup):
            def run(self, *_reports):
                limit = time.monotonic() + 30
                while not stopped and time.monotonic() < limit:
                    time.sleep(.01)
                return "cancelled"

            def cancel(self):
                stopped.append(1)
        with patch.object(sys.modules[__name__], "FakeSetup", Stuck):
            code, record = self.run_check(total_limit=2)
        self.assertEqual((code, stopped), (1, [1]))
        self.assertIn("AI の準備の途中で、確認の全体の上限", record["error"])
        self.assertFalse(self.window._setup_offer.running())

    def test_the_started_program_is_read_from_both_forms(self):
        """Windows では、起動する物が、引数を 1 つにつないだ文で届く。"""
        for line, name in ((r'"C:\Program Files\MovieMaker\ai-python\python.exe" -u "a b.py"', r"C:\Program Files\MovieMaker\ai-python\python.exe"),
                           (r"C:\Python312\python.exe -c x", r"C:\Python312\python.exe"), (["/a b/python3.12", "-u"], "/a b/python3.12")):
            self.assertEqual(full_check.started(None, line), name)
            self.assertTrue(full_check.PYTHON.search(name))
        self.assertFalse(full_check.PYTHON.search(r"C:\a\python\ffmpeg.exe"))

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

    def test_a_frozen_screen_ends_with_the_place_it_froze(self):
        """画面が固まると、上限の時間も効かない。外から止められるまで 1 時間待ったうえ、理由も残らない。"""
        out = self.root / "out"
        code = ("import sys, time; from unittest.mock import Mock; from pathlib import Path; from moviemaker import full_check\n"
                "full_check.STUCK = 1\n"
                "def never_ends(): time.sleep(60)\n"
                "class Check(full_check.FullCheck):\n"
                "    def run_steps(self): self.step('立ち絵の待機', never_ends)\n"
                "Check(Mock(), Mock(), Path(sys.argv[1])).run()\n")
        done = subprocess.run([sys.executable, "-c", code, str(out)], env={**os.environ, "PYTHONUTF8": "1"}, timeout=50,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(done.returncode, 1, done.stdout.decode("utf-8", "replace"))
        self.assertIn("never_ends", (out / "stuck.txt").read_text(encoding="utf-8"))
        record = json.loads((out / "result.json").read_text(encoding="utf-8"))
        self.assertFalse(record["ok"])
        self.assertIn("立ち絵の待機", record["error"])
        self.assertIn("stuck.txt", record["error"])

    def test_a_check_that_ends_leaves_no_watch_and_no_trace(self):
        code, record = self.run_check()
        self.assertEqual((code, record["error"]), (0, ""))
        self.assertFalse((self.root / "out" / "stuck.txt").exists())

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

    def test_a_black_or_frozen_part_and_a_wrong_length_do_not_pass(self):
        """最初の絵が正しく、どこかで動いていても、途中で黒くなるか固まる動画は通さない。"""
        for change, reason in (("drawbox=color=black:t=fill:enable='between(n,20,22)'", "21 枚目の絵がほぼ 1 色"),
                               ("loop=loop=30:size=1:start=10", "続けて動いていません")):
            with self.subTest(change):
                movie(self.root / "a.mp4", "testsrc2=size=320x180:rate=24," + change)
                with self.assertRaisesRegex(full_check.CheckFailed, reason):
                    full_check.look(self.root / "a.mp4", 48, seconds=2)
        movie(self.root / "a.mp4", "testsrc2=size=320x180:rate=12")
        with self.assertRaisesRegex(full_check.CheckFailed, "長さが違います: 4.00 秒（正しくは 2 秒）"):
            full_check.look(self.root / "a.mp4", 48, seconds=2)
        movie(self.root / "a.mp4", "testsrc2=size=320x180:rate=24")
        self.assertEqual(full_check.look(self.root / "a.mp4", 48, seconds=2)["length"], 2)

    def test_what_was_seen_does_not_hide_the_time_it_took(self):
        """結果の seconds は、段にかかった時間。できた動画の長さで上書きすると、遅くなっても気付けない。"""
        movie(self.root / "a.mp4", "testsrc2=size=320x180:rate=24")
        self.assertNotIn("seconds", full_check.look(self.root / "a.mp4", 48, seconds=2))

    def test_missing_frames_and_a_broken_file_do_not_pass(self):
        movie(self.root / "a.mp4", "testsrc2=size=320x180:rate=24", 40)
        with self.assertRaisesRegex(full_check.CheckFailed, "40 枚（正しくは 48 枚）"):
            full_check.look(self.root / "a.mp4", 48)
        (self.root / "b.mp4").write_bytes(b"x")
        with self.assertRaisesRegex(full_check.CheckFailed, "読めません"):
            full_check.look(self.root / "b.mp4", 48)


class WorkflowTests(unittest.TestCase):
    """検査を足しても、いつも走らせない。Windows の分数は 2 倍で数えられる。"""
    ROOT = Path(__file__).resolve().parent

    def test_the_movie_by_the_bundled_python_runs_only_before_a_release(self):
        text = (self.ROOT / ".github/workflows/ai-bundle-check.yml").read_text(encoding="utf-8")
        self.assertIn("      - 'VERSION'\n", text)
        decide, make = (next(part for part in text.split("\n      - ") if words in part)
                        for words in ("id: movie", "tools/full_check.ps1"))
        self.assertIn('-eq "workflow_dispatch"', decide)
        self.assertIn("git diff --name-only HEAD^1 HEAD -- VERSION", decide)
        self.assertIn("\n        if: steps.movie.outputs.needed == 'true'\n", make)
        self.assertIn("-Installed -BundledPython", make)
        self.assertRegex(make, r"timeout-minutes: \d+")
        self.assertRegex(text, r"(?s)path: full-check\n.*retention-days: 3\n")
        self.assertLess(text.index("smoke_installer.ps1 -ExistingInstaller"), text.index("-BundledPython"))

    def test_the_check_finds_the_app_wherever_the_installer_put_it(self):
        text = (self.ROOT / "tools/full_check.ps1").read_text(encoding="utf-8")
        self.assertNotIn("ProgramFiles", text)
        self.assertRegex(text, r'"HKCU:", "HKLM:"')
        installer = (self.ROOT / "installer/moviemaker.iss").read_text(encoding="utf-8-sig")
        pattern = re.search(r"-Pattern '([^']+)'", text).group(1)
        self.assertRegex(re.search(pattern, installer, re.M).group(1), r"^\{[0-9A-F-]{36}\}$")

    def test_the_script_hands_everything_over_and_looks_at_the_answer(self):
        """1 つでも抜けると、確かめたい道を通らないまま、検査が通る。"""
        text = (self.ROOT / "tools/full_check.ps1").read_text(encoding="utf-8")
        only = re.search(r"(?ms)^if \(\$BundledPython\) \{\n(.*?)^\}", text)[1]
        self.assertIn("\n$options = @('--full-check', \"`\"$out`\"\")\n", text)
        self.assertIn("  $options += '--bundled-python'\n", only)
        self.assertRegex(only, r'(?m)^  \$env:PATH = "(\$env:SystemRoot[^;"]*;?)+"$')
        self.assertRegex(only, r"\^\(PYTHON\|MOVIEMAKER_\|HF_.*Remove-Item")
        self.assertIn("\n$run = Start-Process -FilePath $exe -ArgumentList $options -PassThru\n", text)
        self.assertIn("\nif (-not $App) { $App = Find-InstalledApp }\n$exe = Join-Path $App \"MovieMaker.exe\"\n", text)
        self.assertRegex(text, r'(?m)^if \(-not \$ended\) \{ throw ')
        self.assertRegex(text, r'(?m)^if \(\$run\.ExitCode -ne 0\) \{ throw ')
        self.assertIn('"--bundled-python" in sys.argv', (self.ROOT / "moviemaker/desktop.py").read_text(encoding="utf-8"))

    def test_the_app_gives_up_before_the_script_does(self):
        script = (self.ROOT / "tools/full_check.ps1").read_text(encoding="utf-8")
        bundled, whole = map(int, re.search(r"\$BundledPython\) \{ (\d+) \} else \{ (\d+) \}", script).groups())
        for outside, options in ((bundled, {"bundled_python": True}), (whole, {})):
            with self.subTest(options):  # 残りの時間は、起動と、記録と、動かしている処理を止めるのに使う
                self.assertLessEqual(full_check.whole_limit(**options) + 240, outside / 1000)
        # 止めるときは、アプリが動かしている AI 用の Python も止める
        self.assertRegex(script, r"taskkill\.exe[^\n]* /T /F /PID \$run\.Id")

    @unittest.skipUnless(os.name == "posix" and shutil.which("pwsh"), "PowerShell と、実行できるスクリプトの代役が要る")
    def test_the_script_itself(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        app = root / "app"
        app.mkdir()
        exe = app / "MovieMaker.exe"
        for code in (0, 1):
            with self.subTest(code):
                exe.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > '{root}/args'\nenv > '{root}/env'\nexit {code}\n")
                exe.chmod(0o755)
                env = {**os.environ, "LOCALAPPDATA": str(root), "HF_HOME": "x", "PYTHONUTF8": "1", "SystemRoot": "/usr"}
                done = subprocess.run([shutil.which("pwsh"), "-NoProfile", "-File", str(self.ROOT / "tools/full_check.ps1"),
                                       "-App", str(app), "-BundledPython"], cwd=root, env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(done.returncode, code, done.stderr)
                self.assertEqual((root / "args").read_text().split("\n")[:3], ["--full-check", str(root / "full-check"), "--bundled-python"])
                self.assertNotRegex((root / "env").read_text(), r"(?m)^(HF_HOME|PYTHONUTF8)=")


def full_check_job():
    from moviemaker.instruction import InstructionJob
    return InstructionJob


if __name__ == "__main__":
    unittest.main()
