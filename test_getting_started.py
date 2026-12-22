"""「はじめに」画面: 初回だけ出ること、各段のボタンが準備の画面につながること、AI 用の環境の見分け。"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QDialog, QLabel

from moviemaker import ai_movie, getting_started, gpu_setup
from moviemaker.model_catalog import ENTRIES

APP = QApplication.instance() or QApplication([])


class GettingStartedTest(unittest.TestCase):
    def test_shown_only_until_opened_once(self):
        with tempfile.TemporaryDirectory() as root:
            settings = QSettings(str(Path(root) / "s.ini"), QSettings.Format.IniFormat)
            self.assertTrue(getting_started.should_show(settings))
            settings.setValue(getting_started.SETTING, True)
            self.assertFalse(getting_started.should_show(settings))

    def test_buttons_open_model_and_translator(self):
        calls = []
        view = getting_started.GettingStarted(open_models=calls.append,
                                              open_translator=lambda: calls.append("translator"))
        view.model_button.click()
        view.translator_button.click()
        self.assertEqual(calls, [getting_started.RECOMMENDED_MODEL, "translator"])

    def test_recommended_model_is_in_catalog_and_preselected(self):
        from moviemaker.model_catalog_view import ModelCatalogView
        from PySide6.QtWidgets import QWidget
        parent = QWidget()
        view = ModelCatalogView(parent, select=getting_started.RECOMMENDED_MODEL)
        self.assertEqual(ENTRIES[view.entries.currentRow()].model_id, getting_started.RECOMMENDED_MODEL)
        self.assertTrue(view.download.isEnabled())
        plain = ModelCatalogView(parent)
        self.assertTrue(plain.download.isEnabled())
        self.assertIn("アプリ内で取得できます", plain.entries.currentItem().text())

    def test_usage_names_the_mode_that_accepts_text_only(self):
        from moviemaker.desktop import Editor
        with tempfile.TemporaryDirectory() as root:
            editor = Editor(QSettings(str(Path(root) / "s.ini"), QSettings.Format.IniFormat))
            self.addCleanup(editor.deleteLater)
            label = editor.video_mode.itemText(editor.video_mode.findData("wan"))
        name = " / ".join(part.strip() for part in label.split("・")[0].split("/"))
        self.assertIn(f"「生成モデル」で「{name}」を選び", getting_started.USAGE)

    def test_setup_script_is_shipped(self):
        self.assertTrue(getting_started.setup_script().is_file())

    def test_gpu_status_explains_missing_environment(self):
        old = os.environ.pop("MOVIEMAKER_AI_PYTHON", None)
        try:
            os.environ["MOVIEMAKER_AI_PYTHON"] = str(Path(tempfile.gettempdir()) / "missing-python")
            ready, detail = getting_started.gpu_ready()
            self.assertFalse(ready)
            self.assertIn("MOVIEMAKER_AI_PYTHON", detail)
            self.assertIn("見つかりません", detail)
            self.assertIn("missing-python", detail)
        finally:
            os.environ.pop("MOVIEMAKER_AI_PYTHON", None)
            if old is not None:
                os.environ["MOVIEMAKER_AI_PYTHON"] = old

    def test_current_python_without_torch_is_not_ready(self):
        import importlib.util
        with mock.patch.dict(os.environ), \
             mock.patch("moviemaker.ai_movie.managed_python", return_value=(None, None)), \
             mock.patch("moviemaker.ai_movie.ai_python", return_value=sys.executable), \
             mock.patch.object(importlib.util, "find_spec", return_value=None):
            os.environ.pop("MOVIEMAKER_AI_PYTHON", None)
            ready, detail = getting_started.gpu_ready()
        self.assertFalse(ready)
        self.assertIn("PyTorch", detail)

    def test_first_step_is_the_ai_setup_for_any_pc(self):
        view = getting_started.GettingStarted()
        texts = [l.text() for l in view.findChildren(QLabel)]
        self.assertEqual(view.gpu_button.text(), "AI の準備を始める")
        self.assertIn("1. AI の準備", texts)
        self.assertTrue(any("無い PC では立ち絵の待機・AI 作画・相談が使えます" in t for t in texts))

    def test_cpu_environment_says_video_models_need_a_gpu(self):
        with mock.patch.object(getting_started, "ai_state", return_value=("cpu", "準備済みです（CPU 用）。")):
            view = getting_started.GettingStarted()
            self.assertIn(getting_started.CPU_MODEL_NOTE, view.model_status.text())
            view.refresh_models()
            self.assertIn(getting_started.CPU_MODEL_NOTE, view.model_status.text())
        with mock.patch.object(getting_started, "ai_state", return_value=("gpu", "準備済みです（GPU 用）。")):
            view = getting_started.GettingStarted()
            self.assertNotIn("CPU 用", view.model_status.text())

    def test_status_is_read_again_after_the_setup_screen_closes(self):
        states = iter([("", getting_started.NOT_READY)] * 2 + [("cpu", "準備済みです（CPU 用）。")] * 3)
        with mock.patch.object(getting_started, "ai_state", side_effect=lambda: next(states)), \
             mock.patch.object(gpu_setup, "GpuSetupDialog") as dialog:
            view = getting_started.GettingStarted()
            self.assertEqual(view.gpu_status.text(), getting_started.NOT_READY)
            view.run_setup()
            dialog.return_value.exec.assert_called_once()
            self.assertEqual(view.gpu_status.text(), "準備済みです（CPU 用）。")
            self.assertIn(getting_started.CPU_MODEL_NOTE, view.model_status.text())

    def test_lead_names_the_real_menu_item(self):
        from PySide6.QtWidgets import QLabel
        source = (Path(__file__).parent / "moviemaker" / "desktop.py").read_text(encoding="utf-8")
        view = getting_started.GettingStarted()  # 画面を保持してから子のラベルを読む
        texts = [l.text() for l in view.findChildren(QLabel)]
        self.assertIn('addAction("はじめに・使い方…")', source)
        self.assertTrue(any("「はじめに・使い方…」" in t for t in texts))


class AiEnvironmentTest(unittest.TestCase):
    """「AI の準備」が作った環境の見つけ方と、GPU 用・CPU 用・まだ、の見分け。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        patcher = mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.root)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("MOVIEMAKER_AI_PYTHON", None)

    def env(self, name, ready=True):
        """準備の画面が作るのと同じ形の環境（Python の実体は空のファイル）。"""
        folder = self.root / "MovieMaker" / name
        (folder / "Scripts").mkdir(parents=True)
        python = folder / "Scripts" / "python.exe"
        python.write_bytes(b"")
        if ready:
            (folder / "ready").write_text("OK\n", encoding="ascii")
        return str(python)

    def custom(self, layout, cuda):
        """自分で用意した Python の形。PyTorch は、版の印（version.py）だけを置く。"""
        base = Path(tempfile.mkdtemp(dir=self.root))
        python = base / {"windows": "Scripts/python.exe", "windows-install": "python.exe"}.get(layout, "bin/python")
        site = base / ("lib/python3.12/site-packages" if layout == "posix" else "Lib/site-packages")
        python.parent.mkdir(parents=True, exist_ok=True)
        python.write_bytes(b"")
        (site / "torch").mkdir(parents=True)
        (site / "torch" / "version.py").write_text(
            "from typing import Optional\n__version__ = '2.8.0'\ncuda: Optional[str] = " + cuda + "\n",
            encoding="utf-8")
        return str(python)

    def test_names_match_the_setup(self):
        self.assertEqual(ai_movie.AI_ENVS, (gpu_setup.ENV_NAME, gpu_setup.CPU_ENV_NAME))

    def test_source_launch_uses_the_prepared_environment(self):
        python = self.env("gpu-1.4")
        self.assertFalse(getattr(sys, "frozen", False))
        self.assertEqual(ai_movie.ai_python(), python)
        self.assertEqual(getting_started.ai_state(), ("gpu", "準備済みです（GPU 用）。"))

    def test_installed_app_uses_the_cpu_environment(self):
        python = self.env("cpu-1.4")
        with mock.patch.object(sys, "frozen", True, create=True):
            self.assertEqual(ai_movie.ai_python(), python)
            kind, detail = getting_started.ai_state()
        self.assertEqual(kind, "cpu")
        self.assertIn("CPU 用", detail)
        self.assertIn("動画モデル", detail)

    def test_gpu_environment_wins_over_the_cpu_one(self):
        self.env("cpu-1.4")
        gpu = self.env("gpu-1.4")
        self.assertEqual(ai_movie.ai_python(), gpu)

    def test_environment_without_ready_marker_is_not_used(self):
        self.env("cpu-1.4", ready=False)
        with mock.patch.object(sys, "frozen", True, create=True):
            with self.assertRaises(RuntimeError) as caught:
                ai_movie.ai_python()
            self.assertEqual(getting_started.ai_state(), ("", getting_started.NOT_READY))
        self.assertIn("AI の準備を始める", str(caught.exception))
        self.assertIn("GPU が無い PC でも準備できます", str(caught.exception))

    def test_cpu_environment_is_not_ready_for_video_models(self):
        self.env("cpu-1.4")
        ready, detail = getting_started.gpu_ready()
        self.assertFalse(ready)
        self.assertIn("CPU 用", detail)

    def test_configured_python_with_cpu_torch_is_reported_as_cpu(self):
        for layout in ("windows", "windows-install", "posix"):
            with self.subTest(layout=layout), \
                 mock.patch.dict(os.environ, {"MOVIEMAKER_AI_PYTHON": self.custom(layout, "None")}):
                self.assertEqual(getting_started.torch_build(os.environ["MOVIEMAKER_AI_PYTHON"]), "cpu")
                ready, detail = getting_started.gpu_ready()
                self.assertFalse(ready)
                self.assertIn("CPU 版", detail)
                self.assertEqual(getting_started.ai_state()[0], "cpu")

    def test_configured_python_with_cuda_torch_is_ready_for_video_models(self):
        for layout in ("windows", "windows-install", "posix"):
            with self.subTest(layout=layout), \
                 mock.patch.dict(os.environ, {"MOVIEMAKER_AI_PYTHON": self.custom(layout, "'12.8'")}):
                self.assertEqual(getting_started.torch_build(os.environ["MOVIEMAKER_AI_PYTHON"]), "cuda")
                self.assertEqual(getting_started.gpu_ready(), (True, "準備済みです。"))

    def test_configured_python_wins_over_the_prepared_environment(self):
        self.env("gpu-1.4")
        custom = self.custom("windows", "None")
        with mock.patch.dict(os.environ, {"MOVIEMAKER_AI_PYTHON": custom}):
            self.assertEqual(ai_movie.ai_python(), custom)
            self.assertEqual(getting_started.ai_state()[0], "cpu")


class SetupOfferTest(unittest.TestCase):
    """AI 用の環境が無いまま作成を頼まれたときの案内: 聞く、準備する、続きから作る。"""

    def offer(self, click, result="ok", state=("gpu", "準備済みです（GPU 用）。")):
        events = []

        self.options = options = []

        class FakeDialog(QDialog):
            def __init__(self, parent=None, **more):
                super().__init__(parent)
                options.append(more)
                self.result = result

            def open(self):
                events.append("setup")
                self.done(0)

        with mock.patch.object(gpu_setup, "GpuSetupDialog", FakeDialog), \
             mock.patch.object(getting_started, "ai_state", return_value=state):
            box = getting_started.offer_setup(None, lambda: events.append("proceed"), events.append)
            self.assertEqual(events, [])  # 聞いただけでは、準備も作成も始めない
            self.assertIn("今から準備を始めますか", box.text())
            self.informative = box.informativeText()
            next(b for b in box.buttons() if b.text() == click).click()
            APP.processEvents()
        return events

    def test_accepting_runs_the_setup_and_then_proceeds(self):
        self.assertEqual(self.offer("準備を始める"), ["setup", "proceed"])

    def test_declining_says_why_nothing_was_made(self):
        self.assertEqual(self.offer("あとで"), [getting_started.SETUP_LATER])

    def test_unfinished_setup_does_not_proceed(self):
        self.assertEqual(self.offer("準備を始める", result="cancelled"), ["setup", getting_started.SETUP_UNFINISHED])

    def test_setup_that_left_nothing_usable_does_not_proceed(self):
        self.assertEqual(self.offer("準備を始める", state=("", getting_started.NOT_READY)),
                         ["setup", getting_started.SETUP_UNFINISHED])

    def test_setup_is_offered_only_when_nothing_is_usable_and_it_can_run_here(self):
        for state, available, expected in ((("", "x"), True, True), (("cpu", "x"), True, False),
                                           (("gpu", "x"), True, False), (("", "x"), False, False)):
            with self.subTest(state=state, available=available), \
                 mock.patch.dict(os.environ), \
                 mock.patch.object(getting_started, "ai_state", return_value=state), \
                 mock.patch.object(gpu_setup, "available", return_value=available):
                os.environ.pop("MOVIEMAKER_AI_PYTHON", None)
                self.assertEqual(getting_started.needs_setup(), expected)

    def test_setup_is_not_offered_when_the_python_is_configured_by_hand(self):
        """MOVIEMAKER_AI_PYTHON が先に使われるので、準備をしても直らない。勧めずに、指定の誤りを伝える。"""
        missing = str(Path(tempfile.gettempdir()) / "missing-python")
        with mock.patch.dict(os.environ, {"MOVIEMAKER_AI_PYTHON": missing}), \
             mock.patch.object(gpu_setup, "available", return_value=True):
            self.assertFalse(getting_started.needs_setup())
            kind, detail = getting_started.ai_state()
        self.assertEqual(kind, "")
        self.assertIn("MOVIEMAKER_AI_PYTHON", detail)
        self.assertIn(missing, detail)
        self.assertIn("環境変数", detail)
        self.assertRegex(detail, "直すか、.*外して")  # 次にすることまで書く

    def test_offer_from_the_creation_flow_says_closing_the_setup_screen_continues(self):
        self.assertEqual(self.offer("準備を始める"), ["setup", "proceed"])
        self.assertEqual(self.options, [dict(done_note=getting_started.CONTINUE_NOTE)])
        self.assertIn("「閉じる」を押すと、続きから作成します。", getting_started.CONTINUE_NOTE)
        self.assertIn("準備の画面を閉じると、続きから作成します。", self.informative)
        self.assertNotIn("準備が終わると、続きから作成します", self.informative)

    def test_setup_opened_from_getting_started_has_no_continue_note(self):
        with mock.patch.object(gpu_setup, "GpuSetupDialog") as dialog:
            view = getting_started.GettingStarted()
            view.run_setup()
        dialog.assert_called_once_with(view)

    def test_escape_during_the_setup_does_not_let_a_second_setup_start(self):
        """Esc で閉じても、準備が止まり切るまでは「終わらなかった」と知らせない（次の準備と重ならない）。"""
        import threading
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        started, released = threading.Event(), threading.Event()
        self.addCleanup(released.set)
        calls, dialogs, events = [], [], []

        class Runner:
            def __call__(self, command, on_line):
                calls.append(command)
                if command[0] == "nvidia-smi":  # 最初の手順で止まったままにする
                    started.set()
                    released.wait(10)
                return 0

            def cancel(self):
                released.set()

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        real = gpu_setup.GpuSetupDialog

        def make(parent, **options):
            setup = gpu_setup.GpuSetup(temp.name, Path(temp.name) / "requirements-ai.txt", runner=Runner(),
                                       windows=True)
            dialogs.append(real(parent, setup=setup, **options))
            return dialogs[-1]
        with mock.patch.object(gpu_setup, "GpuSetupDialog", make), \
             mock.patch.object(getting_started, "ai_state", return_value=("", getting_started.NOT_READY)), \
             mock.patch("moviemaker.debuglog.write"):
            box = getting_started.offer_setup(None, lambda: events.append("proceed"),
                                              lambda text: events.append((text, dialogs[0].running())))
            next(b for b in box.buttons() if b.text() == "準備を始める").click()
            APP.processEvents()
            self.assertTrue(started.wait(10))
            QTest.keyClick(dialogs[0], Qt.Key.Key_Escape)
            self.assertEqual(events, [])
            dialogs[0].thread.wait(10000)
            APP.processEvents()
        self.assertEqual(events, [(getting_started.SETUP_UNFINISHED, False)])
        self.assertEqual(len(calls), 1)


class SetupOfferInEditorTest(unittest.TestCase):
    def setUp(self):
        from moviemaker.desktop import Editor
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.editor = Editor(QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(self.editor.deleteLater)

    def request(self, **more):
        from moviemaker.instruction import Request
        return Request("猫が歩く", None, 1, 8, str(self.root / "a.mp4"), **more)

    def test_ai_request_without_environment_asks_before_starting(self):
        asked = []
        with mock.patch.object(getting_started, "needs_setup", return_value=True), \
             mock.patch.object(getting_started, "offer_setup",
                               side_effect=lambda parent, proceed, declined: asked.append(declined)):
            self.editor.start_instruction(self.request(engine="turbo"))
        self.assertEqual(len(asked), 1)
        self.assertIsNone(self.editor._instruction_job)  # 準備が済むまで、作成は始めない
        asked[0](getting_started.SETUP_LATER)
        self.assertEqual(self.editor.conversation.entries[-1]["content"], getting_started.SETUP_LATER)

    def test_ai_request_with_environment_starts_at_once(self):
        with mock.patch.object(getting_started, "needs_setup", return_value=False), \
             mock.patch.object(getting_started, "offer_setup") as offer, \
             mock.patch("moviemaker.desktop.InstructionJob") as job:
            self.editor.start_instruction(self.request(engine="turbo"))
        offer.assert_not_called()
        job.assert_called_once()

    def test_draft_engine_never_asks(self):
        with mock.patch.object(getting_started, "needs_setup", return_value=True) as needs, \
             mock.patch.object(getting_started, "offer_setup") as offer, \
             mock.patch("moviemaker.desktop.InstructionJob") as job:
            self.editor.start_instruction(self.request())
        needs.assert_not_called()
        offer.assert_not_called()
        job.assert_called_once()


if __name__ == "__main__":
    unittest.main()
