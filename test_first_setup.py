"""まとめて準備: 要る物を 1 回だけ見せ、同意のあとは聞かずに最後まで入れて、頼んだ動画の作成へ続くこと。

通信と AI の部品だけを差し替え、窓・取得の仕組み・作成の入口は本物を通す。
GPU の有無、AI の準備、取得済みのモデルは、動かす PC に任せずに決める。
"""
import dataclasses
import hashlib
import io
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QPushButton

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import (ai_movie, first_setup, generate_ai, getting_started, gpu_setup, key_motion,  # noqa: E402
                        translator_model_store, turbo_model_store, video_model_store, video_preflight, wan21_model_store)
from moviemaker.desktop import Editor  # noqa: E402

TEXT = "夕暮れの海岸に白い波が打ち寄せる 4秒"
GB = 10 ** 9
STORES = {"wan": wan21_model_store, "turbo": turbo_model_store, "translator": translator_model_store}


class Runner:
    """AI の準備のコマンドの代わり。gpu は nvidia-smi に GPU が出るか、cuda は PyTorch から GPU を使えるか。"""

    def __init__(self, gpu=True, cuda=True, fail=""):
        self.gpu, self.cuda, self.fail, self.calls = gpu, cuda, fail, []
        self.wait = None  # 渡すと、最初のコマンドで止まって、cancel を待つ

    def __call__(self, command, on_line):
        text = " ".join(map(str, command))
        self.calls.append(text)
        if self.wait:
            self.wait.wait(20)
        if self.fail and self.fail in text:
            return 1
        if command[0] == "nvidia-smi":
            return 0 if self.gpu else 1
        if "venv" in command:
            python = Path(command[-1]) / "Scripts" / "python.exe"
            python.parent.mkdir(parents=True, exist_ok=True)
            python.write_bytes(b"")
        if command[-1] == gpu_setup.CHECK:
            return 0 if self.cuda else 1
        return 0

    def cancel(self):
        if self.wait:
            self.wait.set()


class Case(unittest.TestCase):
    SIZE = 1000

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pin(patch.dict(os.environ))
        for name in list(os.environ):
            if name.startswith(("MOVIEMAKER_", "HF_")) or name == "ATELIER_HOME":
                os.environ.pop(name)
        os.environ.update(LLM_HOME=str(self.root / "models"), LOCALAPPDATA=str(self.root / "local"))
        self.pin(patch.object(gpu_setup, "available", return_value=True))
        self.pin(patch("moviemaker.debuglog.write"))
        self.job = self.pin(patch("moviemaker.desktop.InstructionJob",
                                  side_effect=lambda req, _: MagicMock(request=req)))
        self.fetched = []

    def pin(self, fixed):
        value = fixed.start()
        self.addCleanup(fixed.stop)
        return value

    def pc(self, *, gpu, cuda=True, fail=""):
        self.runner = Runner(gpu, cuda, fail)
        self.pin(patch.object(video_preflight, "nvidia_absent", return_value=not gpu))
        self.pin(patch.object(first_setup, "make_setup",
                              lambda: gpu_setup.GpuSetup(gpu_setup.data_root(), self.root / "req.txt",
                                                         runner=self.runner, windows=True)))

    def small(self):
        """モデルの中身を数バイトに差し替え、取得の仕組み（照合、続きから）は本物を通す。"""
        self.broken = set()
        for name, module in STORES.items():
            data = {item.path: name.encode() for item in module._FILES}
            files = tuple(dataclasses.replace(item, size=len(name), sha256=hashlib.sha256(data[item.path]).hexdigest())
                          for item in module._FILES)
            self.pin(patch.object(module, "_FILES", files))

            def opened(artifact, start=0, name=name, data=data):
                if name in self.broken:
                    raise TimeoutError()
                self.fetched.append((name, artifact.path))
                return io.BytesIO(data[artifact.path][start:])
            self.pin(patch.object(module, "_open", opened))

    def editor(self):
        editor = Editor(QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(editor.deleteLater)
        return editor

    def send(self, editor, text=TEXT):
        editor.chat.input.setPlainText(text)
        editor.chat.send()
        return editor._setup_offer

    def until(self, check, seconds=20):
        limit = time.monotonic() + seconds
        while time.monotonic() < limit:
            APP.processEvents()
            if check():
                return
            time.sleep(.005)
        self.fail("終わりませんでした")

    def finish(self, dialog):
        self.until(lambda: not dialog.running())

    def words(self, widget):
        return "\n".join(label.text() for label in widget.findChildren(QLabel)
                         if label.isVisibleTo(widget)).replace("\u200b", "")

    def buttons(self, widget):
        return [b.text() for b in widget.findChildren(QPushButton) if b.isVisibleTo(widget)]


class OneAnswerTest(Case):
    """文を送ってから作成が始まるまで、押すのは 1 回だけ。"""

    def test_gpu_pc_goes_from_the_text_to_the_movie_with_one_click(self):
        self.pc(gpu=True)
        self.small()
        editor = self.editor()
        dialog = self.send(editor)
        self.assertIsInstance(dialog, first_setup.FirstSetup)
        self.assertEqual(self.buttons(dialog), ["あとで", "まとめて準備して作る"])
        self.assertEqual((self.runner.calls, self.fetched), ([], []))  # 同意の前には、何も取りに行かない
        self.job.assert_not_called()
        with patch.object(QDialog, "exec", side_effect=AssertionError("別の窓が開きました")):
            dialog.start_button.click()
            self.until(lambda: self.job.called)
        self.assertFalse(dialog.isVisible())
        request = self.job.call_args.args[0]
        self.assertEqual((request.engine, request.prompt, request.seconds, request.size),
                         ("wan", TEXT, 4, (640, 360)))
        self.assertEqual(request.model_path, str(wan21_model_store.snapshot_root()))
        self.assertEqual(request.model_profile, "wan21-diffusers")
        self.assertEqual({name for name, _ in self.fetched}, {"wan", "translator"})

    def test_pc_without_a_gpu_fetches_only_what_the_cpu_can_use(self):
        self.pc(gpu=False)
        self.small()
        editor = self.editor()
        dialog = self.send(editor)
        dialog.start_button.click()
        self.until(lambda: self.job.called)
        request = self.job.call_args.args[0]
        self.assertEqual((request.engine, request.size), ("turbo", (1280, 720)))
        self.assertEqual({name for name, _ in self.fetched}, {"turbo", "translator"})

    def test_gpu_that_cannot_be_used_switches_to_the_cpu_way_and_goes_on(self):
        self.pc(gpu=True, cuda=False)
        self.small()
        editor = self.editor()
        dialog = self.send(editor)
        self.assertIn("SD-Turbo", self.words(dialog))  # 代わりに取る物も、同意の前に見せてある
        dialog.start_button.click()
        self.until(lambda: self.job.called)
        self.assertEqual(self.job.call_args.args[0].engine, "turbo")
        self.assertEqual({name for name, _ in self.fetched}, {"turbo", "translator"})

    def test_chosen_wan_on_a_gpu_that_cannot_be_used_is_told_and_replaced(self):
        self.pc(gpu=True, cuda=False)
        self.small()
        editor = self.editor()
        editor._settings.setValue("video/nativeSelected", "wan")
        editor._pick_default_model()
        self.send(editor).start_button.click()
        self.until(lambda: self.job.called)
        self.assertEqual(self.job.call_args.args[0].size, (1280, 720))
        self.assertEqual(editor.video_mode.currentData(), "turbo")
        told = [e["content"] for e in editor.conversation.entries]
        self.assertTrue(any("使えなかったため" in text and "AI 作画" in text for text in told), told)

    def test_chosen_model_and_long_text_keep_their_way_on_a_gpu_pc(self):
        self.pc(gpu=True)
        self.small()
        editor = self.editor()
        self.assertEqual(self.send(editor, "猫が歩く 8秒").plan.engine, "turbo")  # Wan 2.1 では作れない長さ
        editor._setup_offer.reject()
        editor._settings.setValue("video/nativeSelected", "turbo")
        self.assertEqual(self.send(editor).plan.engine, "turbo")

    def test_nothing_left_starts_at_once(self):
        self.pc(gpu=False)
        self.small()
        editor = self.editor()
        self.send(editor).start_button.click()
        self.until(lambda: self.job.called)
        editor._instruction_job = editor._setup_offer = None
        self.job.reset_mock()
        self.send(editor)
        self.assertIsNone(editor._setup_offer)
        self.job.assert_called_once()

    def test_guide_button_installs_everything_and_leads_to_the_chat(self):
        self.pc(gpu=True)
        self.small()
        editor = self.editor()
        seen = []

        def run(guide):
            seen.append(self.words(guide))
            seen.append(guide.prepare_button.text())

            def shown(dialog):
                dialog.show()
                self.until(lambda: dialog.outcome == "ok")
            with patch.object(first_setup.FirstSetup, "exec", shown):
                guide.prepare_button.click()
            self.assertEqual(guide.result(), QDialog.DialogCode.Accepted)
        with patch.object(getting_started.GettingStarted, "exec", run), patch.object(editor, "_focus_chat") as focus:
            editor.show_guide()
        self.assertEqual(seen[1], "まとめて準備する")
        self.assertIn("Wan 2.1", seen[0])
        self.assertIn("翻訳モデル", seen[0])
        focus.assert_called_once()
        self.assertEqual(first_setup.Plan(None).items, [])


class ShownBeforeTest(Case):
    """同意の前に見せる大きさ、保存先、空き容量。"""

    def free(self, size):
        self.usage = self.pin(patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=size)))

    def test_sizes_come_from_the_file_lists(self):
        self.pc(gpu=True)
        self.free(100 * GB)
        plan = first_setup.Plan(None)
        dialog = first_setup.FirstSetup(None, plan)
        words = self.words(dialog)
        torch, space = gpu_setup.torch_bytes("gpu")
        models = wan21_model_store.TOTAL_BYTES + translator_model_store.TOTAL_BYTES
        self.assertEqual(plan.size, torch + models)
        self.assertEqual(sum(need for _, need, _ in plan.space()), space + models)
        for size in (torch, wan21_model_store.TOTAL_BYTES, translator_model_store.TOTAL_BYTES, plan.size,
                     space + models, 100 * GB, key_motion.SIZE):
            self.assertIn(video_model_store.format_size(size), words)
        self.assertIn(str(self.root / "models" / "huggingface"), words)
        self.assertIn(str(self.root / "local" / "MovieMaker"), words)
        self.assertIn(f"{(plan.size * 8 / 1e8 / 60):.0f} 分", words.replace("1 時間 ", ""))

    def test_what_is_already_there_is_neither_listed_nor_counted(self):
        self.pc(gpu=False)
        self.small()
        root = turbo_model_store.snapshot_root()
        for item in turbo_model_store._FILES:
            (root / item.path).parent.mkdir(parents=True, exist_ok=True)
            (root / item.path).write_bytes(b"turbo")
        plan = first_setup.Plan(None)
        self.assertEqual([item.name for item in plan.items], ["AI を動かす部品", "日本語を読むための翻訳モデル"])
        # 作成の処理が前に取った物（Hugging Face の置き場）も、取り直さない
        hub = self.root / "models" / "huggingface"
        for repo, revision, files in (
                (translator_model_store.REPOSITORY, translator_model_store.REVISION, translator_model_store._FILES[:2]),
                ("Helsinki-NLP/opus-mt-ja-en", generate_ai.HUB_REVISIONS["Helsinki-NLP/opus-mt-ja-en"],
                 translator_model_store._VOCAB)):
            folder = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
            for item in files:
                (folder / item.path).parent.mkdir(parents=True, exist_ok=True)
                (folder / item.path).write_bytes(b"0" * item.size)
        self.assertEqual([item.name for item in first_setup.Plan(None).items], ["AI を動かす部品"])

    def test_a_partly_fetched_model_counts_only_the_rest(self):
        self.pc(gpu=False)
        self.small()
        root = turbo_model_store.snapshot_root()
        first, second = turbo_model_store._FILES[:2]
        (root / first.path).parent.mkdir(parents=True, exist_ok=True)
        (root / first.path).write_bytes(b"turbo")
        part = root / (second.path + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(b"tu")
        item = first_setup.Plan("turbo", japanese=False).items[-1]
        self.assertEqual(item.size, 5 * len(turbo_model_store._FILES) - 5 - 2)

    def test_torch_left_by_a_stopped_setup_is_not_counted_again(self):
        self.pc(gpu=False)
        site = self.root / "local" / "MovieMaker" / gpu_setup.CPU_ENV_NAME / "Lib" / "site-packages" / "torch"
        site.mkdir(parents=True)
        (site / "version.py").write_text("cuda: Optional[str] = None\n", encoding="utf-8")
        self.assertEqual(first_setup.Plan("").size, 0)

    def test_too_little_space_is_told_before_anything_starts(self):
        self.pc(gpu=True)
        self.free(10 * GB)
        editor = self.editor()
        dialog = self.send(editor)
        need = sum(need for _, need, _ in dialog.plan.space())
        self.assertIn(f"空き容量が {video_model_store.format_size(need - 10 * GB)} 足りません", self.words(dialog))
        self.assertEqual(self.buttons(dialog), ["あとで", "空き容量をもう一度調べる"])
        dialog.start_button.click()
        self.assertFalse(dialog.running())
        self.usage.return_value = SimpleNamespace(free=100 * GB)  # 空きを作った
        dialog.start_button.click()
        self.assertEqual(self.buttons(dialog), ["あとで", "まとめて準備して作る"])
        self.assertEqual(self.runner.calls, [])

    def test_unreadable_space_still_shows_the_size(self):
        self.pc(gpu=False)
        self.pin(patch.object(first_setup.shutil, "disk_usage", side_effect=OSError()))
        dialog = first_setup.FirstSetup(None, first_setup.Plan(None))
        self.assertIn("空きを読めませんでした", self.words(dialog))
        self.assertEqual(dialog.start_button.text(), "まとめて準備する")


class StoppedTest(Case):
    """途中で止まったとき。どの段かと、次に押す物を 1 つだけ示し、済んだ段はやり直さない。"""

    def test_failed_download_goes_on_from_the_same_step(self):
        self.pc(gpu=False)
        self.small()
        self.broken.add("turbo")
        editor = self.editor()
        dialog = self.send(editor)
        dialog.start_button.click()
        self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
        self.assertIn("SD-Turbo", dialog.heading.text())
        self.assertIn("通信に失敗しました", dialog.message.text())
        self.assertNotIn("ダウンロード", dialog.message.text())  # この画面に無いボタンの名前を出さない
        self.assertEqual(self.buttons(dialog), ["あとで", first_setup.RESUME])
        done = len(self.runner.calls)
        self.broken.clear()
        dialog.start_button.click()
        self.until(lambda: self.job.called)
        self.assertEqual(len(self.runner.calls), done)  # 済んだ AI の準備は、やり直さない

    def test_failed_setup_names_the_step_and_keeps_the_text(self):
        self.pc(gpu=False, fail="torch==")
        self.small()
        editor = self.editor()
        dialog = self.send(editor)
        dialog.start_button.click()
        self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
        self.assertIn("AI を動かす部品", dialog.heading.text())
        self.assertIn("PyTorch", dialog.message.text())
        dialog.later_button.click()
        self.job.assert_not_called()
        self.assertEqual(editor.chat.input.toPlainText(), TEXT)
        reply = editor.conversation.entries[-1]["content"]
        self.assertIn("止まった段: AI を動かす部品", reply)
        self.assertNotIn("簡易アニメ", reply)
        # 送り直すと、同じ窓から続けられる
        self.runner.fail = ""
        self.send(editor).start_button.click()
        self.until(lambda: self.job.called)

    def test_stop_after_the_setup_leaves_only_the_models(self):
        self.pc(gpu=False)
        self.small()
        self.broken.add("translator")
        editor = self.editor()
        dialog = self.send(editor)
        dialog.start_button.click()
        self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
        dialog.later_button.click()
        self.assertEqual(editor.chat.input.toPlainText(), TEXT)
        self.assertNotIn("「生成モデル」で", editor.conversation.entries[-1]["content"])
        again = self.send(editor)
        self.assertEqual([item.name for item in again.plan.items], ["日本語を読むための翻訳モデル"])

    def test_cancel_and_escape_wait_until_the_work_has_stopped(self):
        for way in ("中止", "Esc"):
            with self.subTest(way):
                self.pc(gpu=False)
                self.runner.wait = threading.Event()
                self.addCleanup(self.runner.wait.set)
                editor = self.editor()
                dialog = self.send(editor)
                dialog.start_button.click()
                self.until(lambda: self.runner.calls)
                QTest.keyClick(dialog, Qt.Key.Key_Return)  # 続けて押した Enter では、中止にしない
                self.assertFalse(self.runner.wait.is_set())
                self.assertEqual(self.buttons(dialog), ["中止"])
                if way == "Esc":
                    QTest.keyClick(dialog, Qt.Key.Key_Escape)
                    self.assertEqual(editor.chat.input.toPlainText(), "")  # 止まり切るまでは、終わったことにしない
                    self.until(lambda: not dialog.isVisible())
                    self.assertEqual(editor.chat.input.toPlainText(), TEXT)
                else:
                    dialog.cancel_button.click()
                    self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
                    self.assertIn("中止しました", dialog.message.text())
                    dialog.reject()
                self.assertEqual(dialog.outcome, "stopped")
                self.assertEqual(len(self.runner.calls), 1)
                self.job.assert_not_called()

    def test_setup_that_cannot_start_does_not_hang(self):
        self.pc(gpu=False)
        for broken in (lambda: None, MagicMock(side_effect=OSError("x"))):
            with patch.object(first_setup, "make_setup", broken):
                dialog = first_setup.FirstSetup(None, first_setup.Plan(""), started=True)
                dialog.open()
                self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
                self.assertIn("次にすること", dialog.message.text())
                dialog.reject()

    def test_declining_keeps_the_text_and_the_button_starts_again(self):
        self.pc(gpu=False)
        editor = self.editor()
        self.send(editor).later_button.click()
        self.assertEqual(editor.chat.input.toPlainText(), TEXT)
        self.assertFalse(editor.setup_button.isHidden())
        self.assertEqual(editor.setup_button.text(), "まとめて準備する")
        first = editor._setup_offer
        editor.setup_button.click()
        self.assertIsNot(editor._setup_offer, first)  # 戻した文のまま、続けて作れる窓が出る
        self.assertEqual(editor.chat.input.toPlainText(), "")
        editor._setup_offer.reject()
        editor.chat.input.setPlainText("書きかけの文")
        with patch.object(first_setup.FirstSetup, "open") as opened:
            editor.setup_button.click()
        opened.assert_called_once()
        self.assertEqual(editor.chat.input.toPlainText(), "書きかけの文")  # 書きかけの文を、勝手に送らない


class WorkerTest(Case):
    """作成の処理が、まとめて取得した物を使い、取りに行き直さないこと。"""

    def test_turbo_list_is_what_the_worker_reads(self):
        self.assertEqual(turbo_model_store.REPOSITORY, generate_ai.TURBO)
        self.assertEqual(turbo_model_store.REVISION, generate_ai.HUB_REVISIONS[generate_ai.TURBO])
        source = Path(generate_ai.__file__).read_text(encoding="utf-8")
        body = source[source.index("def turbo_model("):source.index("def turbo_size(")]
        import re
        wanted = re.findall(r'"([\w./]+\.(?:json|txt|safetensors))"', body)
        self.assertEqual({item.path for item in turbo_model_store._FILES}, set(wanted))

    def test_torch_size_belongs_to_the_pinned_version(self):
        for command in (gpu_setup.TORCH, gpu_setup.CPU_TORCH):
            self.assertEqual(command[0], "torch==2.8.0", "版を替えたら、TORCH_SIZES も配布元の値に直す")

    def test_fetched_files_are_given_to_the_worker(self):
        self.small()
        env = {}
        config = {"engine": "turbo", "prompt": "猫"}
        turbo_model_store.configure_worker(config, env, self.root / "models" / "huggingface")
        translator_model_store.configure_worker(config, env)
        self.assertEqual(env, {})
        turbo_model_store.download(confirmed_revision=turbo_model_store.REVISION)
        translator_model_store.download(confirmed_revision=translator_model_store.REVISION)
        turbo_model_store.configure_worker(config, env, self.root / "models" / "huggingface")
        translator_model_store.configure_worker(config, env)
        self.assertEqual(env, {"MOVIEMAKER_TURBO": str(turbo_model_store.snapshot_root()),
                               "MOVIEMAKER_TRANSLATOR": str(translator_model_store.snapshot_root())})
        for other in ({"engine": "portrait", "prompt": "猫"}, {"engine": "wan", "prompt": "猫", "model_path": "x"}):
            env = {}
            turbo_model_store.configure_worker(other, env, self.root / "models" / "huggingface")
            translator_model_store.configure_worker(other, env)
            self.assertEqual(env, {})

    def test_missing_environment_text_names_the_button_in_the_guide(self):
        self.assertIn(f"「{first_setup.START_ONLY}」", ai_movie.NO_AI_PYTHON)


class LayoutTest(Case):
    def test_no_text_is_cut_and_the_window_stays_on_the_screen(self):
        self.pc(gpu=True)
        self.small()
        editor = self.editor()
        for size in (GB, 100 * GB):
            with patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=size)):
                dialog = first_setup.FirstSetup(editor, first_setup.Plan(None), work="作成")
                dialog.show()
                APP.processEvents()
                cut = [label.text()[:20] for label in dialog.findChildren(QLabel)
                       if label.isVisible() and label.wordWrap() and label.height() < label.heightForWidth(label.width())]
                self.assertEqual(cut, [])
                dialog.reject()


if __name__ == "__main__":
    unittest.main()
