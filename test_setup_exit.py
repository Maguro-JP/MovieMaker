"""「AI の準備」が途中で止まったままの PC でも、準備をせずに、AI 作画で最初の動画まで進めること。

残っている状態（保存された生成モデル、作りかけの環境、古い環境変数）は、その場で作る。GPU、空き、取得済みのモデルは、
動かす PC に頼らず、ここで決める。
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QPushButton

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import ai_movie, bundled_ai, desktop, first_setup, getting_started, gpu_setup, video_preflight  # noqa: E402
from moviemaker.desktop import Editor  # noqa: E402
from moviemaker.instruction import Request  # noqa: E402

ROOT = Path(__file__).resolve().parent
TEXT = "夕暮れの海岸に白い波が打ち寄せる 4秒"
DRAW = "AI 作画で作る"
GB = 10 ** 9


class Stuck:
    """いつも同じ所で止まる準備。hang なら、中止されるまで返らない（固まった準備）。"""
    rows = gpu_setup.CHECK_ROWS

    def __init__(self, hang=False):
        self.hang, self.log, self.mode, self.fallback, self.kept, self.spare = hang, ["PyTorch を取得中"], "gpu", False, False, True
        self.cancelled, self.stop = False, threading.Event()

    def cancel(self):
        self.cancelled = True
        self.stop.set()

    def run(self, step, line, progress, mode):
        line(self.log[0])
        if self.hang:
            self.stop.wait(30)
            return "cancelled"
        return "torch:network"


class Case(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / "local" / "MovieMaker"
        self.pin(mock.patch.dict(os.environ))
        for name in list(os.environ):
            if name.startswith("MOVIEMAKER_") or name in ("PYTHONPATH", "ATELIER_HOME"):
                os.environ.pop(name)
        os.environ.update(LOCALAPPDATA=str(self.root / "local"), LLM_HOME=str(self.root / "models"), APPDATA=str(self.root / "roaming"))
        self.place = self.root / "app" / "ai-python"
        self.bundle()
        self.pin(mock.patch.object(bundled_ai, "folder", return_value=self.place))
        self.pin(mock.patch.object(gpu_setup, "available", return_value=True))
        self.absent = self.pin(mock.patch.object(video_preflight, "nvidia_absent", return_value=False))
        self.blocked = self.pin(mock.patch.object(video_preflight, "known_blocked", return_value=""))
        self.pin(mock.patch.object(video_preflight, "asking", return_value=False))
        self.pin(mock.patch("moviemaker.debuglog.write"))
        self.pin(mock.patch.object(gpu_setup.GpuSetup, "run", side_effect=AssertionError("本物の準備を始めています")))
        self.pin(mock.patch.object(getting_started, "call_attention"))
        self.pin(mock.patch.object(getting_started, "_skipped", "", create=True))
        self.disk = self.pin(mock.patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=500 * GB)))
        self.job = self.pin(mock.patch("moviemaker.desktop.InstructionJob"))
        self.ready = {name: self.pin(mock.patch.object(first_setup, name, return_value=True)) for name in ("model_ready", "translator_ready")}
        bundled_ai.forget()
        self.addCleanup(bundled_ai.forget)
        self.settings = QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat)

    def pin(self, fixed):
        value = fixed.start()
        self.addCleanup(fixed.stop)
        return value

    def bundle(self):
        python = bundled_ai.python_in(self.place)
        python.parent.mkdir(parents=True)
        python.write_bytes(b"MZ")
        about = {"requirements": bundled_ai.requirements_mark(ROOT / "requirements-ai.txt"),
                 "files": {python.relative_to(self.place).as_posix(): 2}}
        (self.place / bundled_ai.MANIFEST).write_text(json.dumps(about), encoding="utf-8")

    def environment(self, name, *, ready=False, torch=True):
        site = self.data / name / "Lib" / "site-packages"
        (site / "torch" if torch else site).mkdir(parents=True)
        python = self.data / name / "Scripts" / "python.exe"
        python.parent.mkdir(parents=True)
        python.write_bytes(b"")
        if ready:
            (self.data / name / "ready").write_text("OK\n", encoding="ascii")

    def editor(self, chosen=""):
        if chosen:
            self.settings.setValue("video/nativeSelected", chosen)
        editor = Editor(self.settings)
        self.addCleanup(editor.deleteLater)
        editor.show()
        self.addCleanup(editor.hide)
        APP.processEvents()
        return editor

    def start(self, editor, text=TEXT):
        """最初の画面に文を書いて、「動画を作る」を押す。"""
        editor.start_input.setPlainText(text)
        editor.start_actions.make.click()
        APP.processEvents()

    def window(self, editor):
        found = [each for each in editor.findChildren(first_setup.FirstSetup) if each.isVisible()]
        self.assertEqual(len(found), 1)
        self.addCleanup(found[0].deleteLater)
        return found[0]

    def shown(self, widget):
        return [each.text() for each in widget.findChildren(QPushButton) if each.isVisible()]

    def press(self, widget, name):
        button = next(each for each in widget.findChildren(QPushButton) if each.isVisible() and each.text() == name)
        self.assertTrue(button.isEnabled())
        button.click()
        APP.processEvents()

    def wait(self, done):
        until = time.monotonic() + 20
        while not done():
            self.assertLess(time.monotonic(), until, "待っても進みません")
            APP.processEvents()
            time.sleep(.01)

    def made(self):
        self.job.assert_called_once()
        return self.job.call_args.args[0]


class LeftoverTest(Case):
    """前の版の準備が残した物があっても、選び直していない人は、準備なしで AI 作画になる。"""

    def test_parts_of_a_stopped_setup_do_not_ask_for_the_setup(self):
        for name in ("gpu-1.4", "cpu-1.4", bundled_ai.GPU_FOLDER):
            with self.subTest(name):
                self.job.reset_mock()
                self.environment(name)
                editor = self.editor()
                self.start(editor)
                self.assertEqual(self.made().engine, "turbo")

    def test_a_gpu_environment_without_its_torch_is_not_chosen(self):
        self.environment("gpu-1.4", ready=True, torch=False)
        editor = self.editor()
        self.assertEqual(editor.video_mode.currentData(), "turbo")
        self.assertEqual(editor.instructions.engine.currentData(), "simple")
        self.start(editor)
        self.assertEqual(self.made().engine, "turbo")

    def test_a_gpu_environment_with_its_torch_is_still_chosen(self):
        self.environment("gpu-1.4", ready=True)
        self.assertEqual(self.editor().video_mode.currentData(), "wan")

    def test_a_stale_python_setting_is_not_used_and_is_told(self):
        torchless = self.root / "Python310" / "python.exe"
        (torchless.parent / "Lib" / "site-packages").mkdir(parents=True)
        torchless.write_bytes(b"")
        for configured in (str(self.root / "消えた" / "python.exe"), str(torchless)):
            with self.subTest(configured):
                self.job.reset_mock()
                os.environ["MOVIEMAKER_AI_PYTHON"] = configured
                editor = self.editor()
                self.start(editor)
                self.assertEqual(self.made().engine, "turbo")
                self.assertEqual(ai_movie.ai_python(gpu=False), str(bundled_ai.python_in(self.place)))
                self.assertIn(configured, getting_started.ai_state()[1])

    def test_a_working_python_setting_is_kept(self):
        python = self.root / "mine" / "python.exe"
        for site in ("torch", ""):
            (python.parent / "Lib" / "site-packages" / site).mkdir(parents=True, exist_ok=True)
        python.write_bytes(b"")
        shared = self.root / "venv" / "Scripts" / "python.exe"  # 部品を、元の Python から読む環境
        shared.parent.mkdir(parents=True)
        shared.write_bytes(b"")
        (self.root / "venv" / "Lib" / "site-packages").mkdir(parents=True)
        (self.root / "venv" / "pyvenv.cfg").write_text("include-system-site-packages = true\n", encoding="utf-8")
        for configured in (str(python), str(shared)):
            os.environ["MOVIEMAKER_AI_PYTHON"] = configured
            getting_started.skip_useless_python()
            self.assertEqual(os.environ.get("MOVIEMAKER_AI_PYTHON"), configured)

    def test_a_stale_python_setting_is_still_named_when_nothing_can_replace_it(self):
        self.pin(mock.patch.object(bundled_ai, "folder", return_value=None))
        os.environ["MOVIEMAKER_AI_PYTHON"] = str(self.root / "消えた" / "python.exe")
        getting_started.skip_useless_python()
        self.assertIn("MOVIEMAKER_AI_PYTHON", getting_started.ai_state()[1])


class SavedModelTest(Case):
    """前から GPU 用の生成モデルが選ばれていて、GPU 用の準備ができていないとき。"""

    def test_one_press_makes_the_movie_without_the_setup(self):
        self.settings.setValue("video/nativeFolders", ["wan|" + str(self.root / "wan21")])
        for chosen in ("wan", "native:" + str(self.root / "wan21")):
            with self.subTest(chosen):
                self.job.reset_mock()
                editor = self.editor(chosen)
                self.start(editor)
                self.job.assert_not_called()  # 黙って替えない
                window = self.window(editor)
                self.assertIn("準備なしで作れます", window.lead.text())
                self.assertIn("文章から動画 / AI 作画", window.exit.label.text())
                self.assertTrue(window.exit.button.isDefault())
                self.press(window, DRAW)
                made = self.made()
                self.assertEqual((made.engine, made.model_path, made.seconds, made.size), ("turbo", "", 4, (1280, 720)))
                self.assertIn("白い波", made.prompt)
                self.assertTrue(any("AI 作画」で作ります" in each["content"] for each in editor.conversation.entries))
                self.assertEqual(self.settings.value("video/nativeSelected"), "turbo")  # 次からは聞かない

    def test_a_model_chosen_just_now_leads_with_the_setup(self):
        editor = self.editor()
        editor.video_mode.setCurrentIndex(editor.video_mode.findData("wan"))
        editor.video_mode.activated.emit(editor.video_mode.currentIndex())
        self.start(editor)
        window = self.window(editor)
        self.assertTrue(window.start_button.isDefault())
        self.assertIn(DRAW, self.shown(window))

    def test_the_models_are_fetched_in_the_same_window(self):
        for each in self.ready.values():
            each.return_value = False
        editor = self.editor("wan")
        self.start(editor)
        window = self.window(editor)
        self.assertIn(first_setup.size_text(first_setup.Plan("turbo").size), window.exit.label.text())
        fetched = []

        def fetch(dialog):
            fetched.append(dialog._current.profile.title)
            job = mock.MagicMock()

            def go():
                dialog._result = "ok"
                dialog._ended()
            job.start.side_effect = go
            return job
        with mock.patch.object(first_setup.FirstSetup, "_fetch", fetch), \
                mock.patch.object(first_setup, "make_setup", side_effect=AssertionError("準備を始めています")):
            self.press(window, DRAW)
        self.assertEqual(len(fetched), 2)
        self.assertEqual(self.made().engine, "turbo")

    def test_a_full_disk_for_the_gpu_parts_does_not_stop_the_drawing(self):
        self.disk.return_value = SimpleNamespace(free=GB)
        editor = self.editor("wan")
        self.start(editor)
        window = self.window(editor)
        self.assertIn(first_setup.CHECK_SPACE, self.shown(window))
        self.press(window, DRAW)
        self.assertEqual(self.made().engine, "turbo")

    def test_a_picture_model_tells_that_the_picture_is_not_used(self):
        from moviemaker.chat_video import sample
        editor = self.editor("wan22")
        editor.artwork = str(sample())
        self.start(editor)
        window = self.window(editor)
        self.assertIn("資料絵は使わず", window.exit.label.text())
        self.press(window, DRAW)
        self.assertEqual((self.made().engine, self.made().reference), ("turbo", None))
        self.assertEqual(self.settings.value("video/nativeSelected"), "wan22")

    def test_putting_the_setup_off_leaves_the_same_button(self):
        editor = self.editor("wan")
        self.start(editor)
        self.press(self.window(editor), "あとで")
        self.assertEqual((editor.text_button.isHidden(), editor.text_button.text()), (False, DRAW))
        editor.text_button.click()
        APP.processEvents()
        self.assertEqual(self.made().engine, "turbo")

    def test_an_unusable_gpu_is_told_with_the_same_button(self):
        for learn in (lambda: setattr(self.blocked, "return_value", "old_driver"),
                      lambda: setattr(self.absent, "return_value", True)):
            self.job.reset_mock()
            learn()
            editor = self.editor("wan")
            editor.chat.input.setPlainText(TEXT)
            editor.chat.send()
            self.job.assert_not_called()
            self.assertIn(DRAW, editor.conversation.entries[-1]["content"])
            editor.text_button.click()
            self.assertEqual(self.made().engine, "turbo")
            editor._instruction_job = None

    def test_a_length_only_the_drawing_can_make_is_kept(self):
        editor = self.editor("wan")
        self.start(editor, "夕暮れの海岸に白い波が打ち寄せる 10秒")
        self.assertIn(DRAW, editor.conversation.entries[-1]["content"])
        editor.text_button.click()
        self.assertEqual((self.made().engine, self.made().seconds), ("turbo", 10))

    def test_words_that_are_not_a_movie_do_not_offer_the_button(self):
        self.absent.return_value = True
        editor = self.editor("wan")
        editor._last_order = Request("海", None, 4, 16, str(self.root / "a.mp4"), engine="wan")
        editor.last_request = editor._last_order
        editor.chat.input.setPlainText("再生成")
        editor.chat.send()
        self.job.assert_not_called()
        self.assertTrue(editor.text_button.isHidden())

    def test_the_instruction_tab_has_the_same_way_out(self):
        order = Request("海", None, 4, 24, str(self.root / "a.mp4"), size=(720, 1280), engine="wan")
        editor = self.editor()
        editor.start_tab_instruction(order)
        self.press(self.window(editor), DRAW)
        self.assertEqual((self.made().engine, self.made().size, self.made().destination), ("turbo", (720, 1280), order.destination))
        editor._instruction_job = None
        self.job.reset_mock()
        self.absent.return_value = True
        editor._show_editor_tab(0)
        editor.instructions.engine.setCurrentIndex(editor.instructions.engine.findData("wan"))
        editor.start_tab_instruction(order)
        self.assertTrue(editor.tab_draw_button.isVisible())
        editor.tab_draw_button.click()
        self.assertEqual((self.made().engine, self.made().destination), ("turbo", order.destination))


class StoppedSetupTest(Case):
    """準備が止まった画面からも、同じボタンで進める。"""

    def stopped(self, hang=False):
        editor = self.editor("wan")
        self.start(editor)
        window = self.window(editor)
        self.pin(mock.patch.object(first_setup, "make_setup", return_value=Stuck(hang)))
        window.start_button.click()
        return editor, window

    def test_a_stopped_setup_shows_the_way_out_and_the_record(self):
        editor, window = self.stopped()
        self.wait(lambda: not window.running())
        self.assertEqual(self.shown(window), [DRAW, gpu_setup.COPY, "あとで", first_setup.RESUME])
        self.assertTrue(window.exit.button.isDefault())
        self.press(window, DRAW)
        self.assertEqual(self.made().engine, "turbo")

    def test_a_setup_that_hangs_can_be_left(self):
        editor, window = self.stopped(hang=True)
        self.assertTrue(window.running())
        self.assertFalse(window.exit.button.isDefault())  # 続けて Enter を押した人の準備を、止めない
        self.press(window, DRAW)
        self.wait(lambda: self.job.called)
        self.assertEqual(self.made().engine, "turbo")

    def test_the_setup_window_has_the_way_out(self):
        for hang in (False, True):
            with self.subTest(hang=hang):
                dialog = gpu_setup.GpuSetupDialog(setup=Stuck(hang), autostart=False)
                self.addCleanup(dialog.deleteLater)
                dialog.show()
                dialog.start()
                if not hang:
                    self.wait(lambda: dialog.result is not None)
                    self.assertEqual(self.shown(dialog), [DRAW, gpu_setup.COPY, "中止", "もう一度試す", "閉じる"])
                    self.assertTrue(dialog.exit.button.isDefault())
                self.press(dialog, DRAW)
                self.wait(lambda: not dialog.isVisible())
                self.assertTrue(dialog.draw)
                self.assertFalse(dialog.running())

    def test_nothing_is_offered_when_the_drawing_needs_the_setup_too(self):
        self.pin(mock.patch.object(bundled_ai, "folder", return_value=None))
        dialog = gpu_setup.GpuSetupDialog(setup=Stuck(), autostart=False)
        self.addCleanup(dialog.deleteLater)
        self.assertIsNone(dialog.exit)
        with mock.patch.object(first_setup.FirstSetup, "open"), mock.patch.object(getting_started, "needs_setup", return_value=True):
            editor = self.editor("wan")
            editor.start_instruction(Request("海", None, 4, 16, str(self.root / "a.mp4"), engine="wan"), from_chat=True)
            self.assertIsNone(editor.findChild(first_setup.FirstSetup).exit)

    def test_getting_started_goes_on_to_the_drawing(self):
        editor = self.editor("wan")

        def leave(dialog):
            dialog.draw = True
            dialog.done(0)  # 閉じないと、自動の開始で、本物の準備が動き始める

        def guided(guide):
            guide.run_setup()
        with mock.patch.object(gpu_setup.GpuSetupDialog, "exec", leave), mock.patch.object(getting_started.GettingStarted, "exec", guided):
            editor.show_guide()
        self.assertEqual(editor.video_mode.currentData(), "turbo")
        self.start(editor)
        self.assertEqual(self.made().engine, "turbo")

    def test_the_start_menu_icon_goes_on_to_the_editor(self):
        for draw in (False, True):
            with self.subTest(draw=draw), mock.patch("moviemaker.debuglog.start"), \
                    mock.patch.object(sys, "argv", ["MovieMaker.exe", "--ai-setup"]), \
                    mock.patch.object(gpu_setup, "GpuSetupDialog") as dialog, \
                    mock.patch("moviemaker.startup.open_editor", return_value=(mock.MagicMock(), "")) as opened, \
                    mock.patch("moviemaker.window_fit.keep_inside"), mock.patch.object(QApplication, "exec", return_value=0), \
                    mock.patch("moviemaker.movie_player.end", return_value=0):
                dialog.return_value.result, dialog.return_value.draw = "torch:network", draw
                self.assertEqual(desktop.main(), 0 if draw else 1)
                self.assertEqual(opened.called, draw)
                if draw:
                    opened.return_value[0]._use_drawing.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
