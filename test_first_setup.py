"""まとめて準備: 要る物を 1 回だけ見せ、同意のあとは聞かずに最後まで入れて、頼んだ動画の作成へ続くこと。

通信と AI の部品だけを差し替え、窓・取得の仕組み・作成の入口は本物を通す。
GPU の有無、AI の準備、取得済みのモデルは、動かす PC に任せずに決める。
"""
import dataclasses
import hashlib
import importlib
import io
import os
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QRect, QSettings, Qt
from PySide6.QtGui import QTextDocumentFragment
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QPushButton

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import (ai_movie, desktop, first_setup, generate_ai, getting_started, gpu_setup, key_motion,  # noqa: E402
                        ltx_model_store, translator_model_store, fine_model_store, vace_model_store, video_model_store,
                        video_preflight, minimax_h3, minimax_h3_model_store, wan21_model_store, wan22_model_store, wan_a14b_model_store, wan_i2v_model_store, writer_model_store)
from moviemaker.desktop import Editor  # noqa: E402
from moviemaker.instruction import Request  # noqa: E402

TEXT = "夕暮れの海岸に白い波が打ち寄せる 4秒"
GB = 10 ** 9
STORES = {"wan": wan21_model_store, "fine": fine_model_store, "wan14": wan_a14b_model_store, "wan14i": wan_i2v_model_store, "translator": translator_model_store,
          "writer": writer_model_store, "wan22": wan22_model_store, "vace": vace_model_store, "ltx": ltx_model_store}


def fetch_uv(_url, dest, on_progress, _is_cancelled):
    """uv の取得の代わり。試験では、本物を取りに行かない。"""
    with zipfile.ZipFile(dest, "w") as bundle:
        bundle.writestr("uv.exe", b"MZ")
    on_progress(99)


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
        self.root = Path(temp.name).resolve()  # Windows では、短い形（RUNNER~1）の場所が渡ることがある
        self.pin(patch.dict(os.environ))
        for name in list(os.environ):
            if name.startswith(("MOVIEMAKER_", "HF_")) or name == "ATELIER_HOME":
                os.environ.pop(name)
        os.environ.update(HF_HOME=str(self.root / "hf"), LLM_HOME=str(self.root / "models"), LOCALAPPDATA=str(self.root / "local"))
        self.pin(patch.object(gpu_setup, "available", return_value=True))
        # MiniMax H3 の動かない PC にする。動く PC では、初めの生成モデルが H3 に替わる（動かす PC の OS とメモリーに任せない）
        self.pin(patch.object(minimax_h3, "WINDOWS", False))
        # 準備の状態は、この試験の中で作った環境だけで決める（動かす PC の PyTorch や、準備の有無を見ない）
        def state():
            python, kind = ai_movie.managed_python()
            return (kind, "準備済みです。") if python else ("", getting_started.NOT_READY)
        self.pin(patch.object(getting_started, "ai_state", side_effect=state))
        self.pin(patch.object(getting_started, "needs_setup", side_effect=lambda: not getting_started.ai_state()[0]))
        self.pin(patch("moviemaker.debuglog.write"))
        # 空き容量も、動かす PC に任せない。足りない PC では、同意のボタンが「調べる」に替わる
        self.pin(patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=123_400_000_000)))
        self.job = self.pin(patch("moviemaker.desktop.InstructionJob",
                                  side_effect=lambda req, _: MagicMock(request=req)))
        self.fetched = []
        self.pin(patch.object(video_model_store, "_sleep"))  # つなぎ直しの待ち時間を、実際には眠らない

    def pin(self, fixed):
        value = fixed.start()
        self.addCleanup(fixed.stop)
        return value

    def pc(self, *, gpu, cuda=True, fail=""):
        self.runner = Runner(gpu, cuda, fail)
        self.pin(patch.object(video_preflight, "nvidia_absent", return_value=not gpu))
        self.pin(patch.object(video_preflight, "gpu_blocked", return_value=""))
        self.known = self.pin(patch.object(video_preflight, "known_blocked", return_value=""))
        self.asking = self.pin(patch.object(video_preflight, "asking", return_value=False))
        self.pin(patch.object(first_setup, "make_setup",
                              lambda: gpu_setup.GpuSetup(gpu_setup.data_root(), self.root / "req.txt",
                                                         runner=self.runner, fetch=fetch_uv, windows=True)))

    def small(self):
        """モデルの中身を数バイトに差し替え、取得の仕組み（照合、続きから）は本物を通す。"""
        self.broken = set()
        for name, module in STORES.items():
            data = {item.path: name.encode() for item in module._FILES}
            def small(items, name=name):
                return tuple(dataclasses.replace(item, size=len(name), sha256=hashlib.sha256(name.encode()).hexdigest()) for item in items)
            self.pin(patch.object(module, "_FILES", small(module._FILES)))
            if name in ("wan14", "wan14i"):
                self.pin(patch.object(module, "_FULL_FILES", small(module._FULL_FILES)))
                continue  # 2 つの作り方で、取りに行く入口は 1 つ

            def opened(artifact, start=0, name=name, data=data):
                if name in self.broken:
                    raise TimeoutError()
                self.fetched.append((name, artifact.path))
                return io.BytesIO(data[artifact.path][start:])
            self.pin(patch.object(module, "_open", opened))
        names = {hashlib.sha256(name.encode()).hexdigest(): name for name in ("wan14", "wan14i")}

        def opened_big(artifact, start=0):
            name = names[artifact.sha256]
            if name in self.broken:
                raise TimeoutError()
            self.fetched.append((name, artifact.path))
            return io.BytesIO(name.encode()[start:])
        self.pin(patch.object(wan_a14b_model_store, "_open", opened_big))

    def editor(self):
        editor = Editor(QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(editor.deleteLater)
        return editor

    def choose_wan(self, editor):
        """GPU の要る動画モデルを、利用者が自分で選んだ画面にする。選ばない人には、GPU があっても AI 作画を出す。"""
        editor._settings.setValue("video/nativeSelected", "wan14")
        editor._pick_default_model()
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

    def test_gpu_pc_starts_with_the_way_that_needs_no_gpu(self):
        """GPU があっても、最初の動画は AI 作画で作る。GPU 用の部品と動画モデルは、選んだ人にだけ入れる。"""
        self.pc(gpu=True)
        self.small()
        dialog = self.send(self.editor())
        self.assertEqual((dialog.plan.kind, dialog.plan.engine), ("cpu", "turbo"))
        self.assertEqual(dialog.plan.items[0].size, gpu_setup.torch_bytes("cpu")[0])
        self.assertNotIn("Wan", self.words(dialog))
        dialog.start_button.click()
        self.until(lambda: self.job.called)
        request = self.job.call_args.args[0]
        self.assertEqual((request.engine, request.prompt, request.size), ("turbo", TEXT, (1280, 720)))
        self.assertEqual({name for name, _ in self.fetched}, {"fine"})
        self.assertFalse([call for call in self.runner.calls if "nvidia-smi" in call or gpu_setup.ENV_NAME in call])
        self.assertEqual(ai_movie.managed_python()[1], "cpu")
        self.assertEqual(getting_started.video_model_blocked(), "")  # あとから動画モデルを選べば、GPU 用の準備を案内する
        plan = first_setup.Plan("wan14")
        self.assertEqual((plan.setup, plan.kind), (True, "gpu"))
        self.assertEqual(plan.items[0].size, gpu_setup.torch_bytes("gpu")[0])

    def test_pc_that_runs_the_best_model_starts_with_it(self):
        """MiniMax H3 の動く PC では、何も選ばずに送った 1 文が、利用条件に同意するだけで、MiniMax H3 の動画になる。"""
        self.pc(gpu=True)
        self.small()
        model, content = minimax_h3_model_store, hashlib.sha256(b"h3").hexdigest()

        def opened(artifact, start=0):
            self.fetched.append(("h3", artifact.path))
            return io.BytesIO(b"h3"[start:])
        for name in ("_FILES", "_TOOLS"):
            self.pin(patch.object(model, name, tuple(dataclasses.replace(item, size=2, sha256=content) for item in getattr(model, name))))
        self.pin(patch.object(model, "_open", opened))
        self.pin(patch.object(model, "ready_tool", return_value=self.root / "sd-cli.exe"))
        self.pin(patch.object(minimax_h3, "tool_fault", return_value=""))
        self.pin(patch.object(minimax_h3, "WINDOWS", True))
        self.pin(patch("moviemaker.fine_model_store.total_memory", return_value=32 * 2 ** 30))
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        dialog = editor._setup_offer
        self.assertEqual(dialog.plan.engine, "h3")
        self.assertIn("MiniMax H3", dialog.lead.text())
        self.assertFalse(dialog.start_button.isEnabled())  # 利用条件に同意するまで、取りに行かない
        self.assertEqual(self.fetched, [])
        dialog.consent.setChecked(True)
        with patch.object(QDialog, "exec", side_effect=AssertionError("別の窓が開きました")):
            dialog.start_button.click()
            self.until(lambda: self.job.called)
        request = self.job.call_args.args[0]
        self.assertEqual((request.engine, request.prompt, request.size), ("h3", TEXT, getting_started.MOVIE_SIZES["h3"]))
        self.assertEqual({name for name, _ in self.fetched}, {"h3", "translator"})

    def test_gpu_that_is_ready_is_used_from_the_start(self):
        self.pc(gpu=True)
        self.pin(patch.object(getting_started, "ai_state", return_value=("gpu", "")))
        for fetched, engine in ((True, "wan14"), (False, "turbo")):  # 選んでいない人を、数十 GB の取得から始めさせない
            with self.subTest(fetched=fetched), patch.object(first_setup, "model_ready", return_value=fetched):
                self.assertEqual((first_setup.Plan(None).kind, first_setup.Plan(None).engine), ("gpu", engine))

    def test_gpu_pc_goes_from_the_text_to_the_movie_with_one_click(self):
        self.pc(gpu=True)
        self.small()
        editor = self.choose_wan(self.editor())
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
                         ("wan14", TEXT, 4, (832, 480)))
        self.assertEqual(request.model_path, str(wan_a14b_model_store.snapshot_root()))
        self.assertEqual(request.model_profile, "wan22-a14b")
        self.assertEqual({name for name, _ in self.fetched}, {"wan14", "translator"})

    def test_pc_without_a_gpu_fetches_only_what_the_cpu_can_use(self):
        self.pc(gpu=False)
        self.small()
        editor = self.editor()
        dialog = self.send(editor)
        dialog.start_button.click()
        self.until(lambda: self.job.called)
        request = self.job.call_args.args[0]
        self.assertEqual((request.engine, request.size), ("turbo", (1280, 720)))
        self.assertEqual({name for name, _ in self.fetched}, {"fine"})

    def test_gpu_that_cannot_be_used_switches_to_the_cpu_way_and_goes_on(self):
        self.pc(gpu=True, cuda=False)
        self.small()
        editor = self.choose_wan(self.editor())
        dialog = self.send(editor)
        self.assertIn("きれいな絵", self.words(dialog))  # 代わりに取る物も、同意の前に見せてある
        dialog.start_button.click()
        self.until(lambda: self.job.called)
        self.assertEqual(self.job.call_args.args[0].engine, "turbo")
        self.assertEqual({name for name, _ in self.fetched}, {"fine"})

    def test_chosen_wan_on_a_gpu_that_cannot_be_used_is_told_and_replaced(self):
        self.pc(gpu=True, cuda=False)
        self.small()
        editor = self.choose_wan(self.editor())
        self.send(editor).start_button.click()
        self.until(lambda: self.job.called)
        self.assertEqual(self.job.call_args.args[0].size, (1280, 720))
        self.assertEqual(editor.video_mode.currentData(), "turbo")
        told = [e["content"] for e in editor.conversation.entries]
        self.assertTrue(any("使えなかったため" in text and "AI 作画" in text for text in told), told)

    def test_what_to_do_about_the_gpu_is_told_with_the_replacement(self):
        """まとめて準備する画面は、済むと閉じる。GPU を使うためにすることは、作り方を替えた知らせに添える。"""
        for cause, words in (("old_driver", "ドライバーを最新にして"), ("gpu_model", "この GPU の世代は")):
            with self.subTest(cause=cause):
                self.job.reset_mock()
                os.environ.update(LLM_HOME=str(self.root / cause / "models"), LOCALAPPDATA=str(self.root / cause))
                self.pc(gpu=True)
                self.pin(patch.object(video_preflight, "gpu_blocked", return_value=cause))
                self.small()
                editor = self.choose_wan(self.editor())
                self.send(editor).start_button.click()
                self.until(lambda: self.job.called)
                told = [e["content"] for e in editor.conversation.entries if words in e["content"]]
                self.assertEqual(len(told), 1)
                self.assertIn("使えなかったため、「文章から動画 / AI 作画」", told[0])

    def test_way_that_changed_is_told_and_the_way_that_stayed_is_not(self):
        """選んだ作り方を替えたら、理由と一緒に伝える。何も選んでいない人の作り方は、見せたとおりに変わらない。"""
        for chosen, words in ((False, "AI 作画"), (True, "Wan 2.2 A14B")):
            with self.subTest(chosen=chosen):
                self.job.reset_mock()
                os.environ.update(LLM_HOME=str(self.root / f"{chosen}" / "models"), LOCALAPPDATA=str(self.root / f"{chosen}"))
                self.pc(gpu=True, cuda=False)
                self.small()
                editor = self.choose_wan(self.editor()) if chosen else self.editor()
                dialog = self.send(editor)
                self.assertIn(words, dialog.lead.text())
                dialog.start_button.click()
                self.until(lambda: self.job.called)
                told = [e["content"] for e in editor.conversation.entries
                        if "使えなかったため、「文章から動画 / AI 作画」" in e["content"]]
                self.assertEqual(len(told), 1 if chosen else 0)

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

    def test_first_screen_goes_from_one_sentence_to_the_playback_with_one_click(self):
        """1 文を書いて「動画を作る」、窓で 1 回同意すると、できた動画が再生されるまで、ほかに何も聞かない。"""
        engine = "turbo"
        for gpu in (True, False):
            with self.subTest(gpu=gpu):
                self.fetched.clear()
                self.job.reset_mock()
                os.environ.update(LLM_HOME=str(self.root / str(gpu) / "models"), LOCALAPPDATA=str(self.root / str(gpu) / "local"))
                self.pc(gpu=gpu)
                self.small()
                editor = self.editor()
                editor.show()
                self.addCleanup(editor.close)
                editor.start_input.setPlainText(TEXT)
                with patch.object(QDialog, "exec", side_effect=AssertionError("別の窓が開きました")), \
                        patch.object(editor, "_show_playback", side_effect=lambda *_a, **_k: setattr(
                            editor, "_preview_dialog", MagicMock())) as play:
                    editor.start_chat.click()
                    editor._setup_offer.start_button.click()
                    self.until(lambda: self.job.called)
                    request = self.job.call_args.args[0]
                    self.assertEqual((request.engine, request.prompt), (engine, TEXT))
                    editor._instruction_result = (request.destination, "", False)
                    editor._instruction_finished()
                play.assert_called_once()
                self.assertEqual(play.call_args.args[0], request.destination)
                editor._preview_dialog = None
                editor.dirty = False
                self.assertEqual({name for name, _ in self.fetched}, {"fine"})
                self.assertEqual((editor.start_input.toPlainText(), editor.chat.input.toPlainText()), ("", ""))

    def test_prepared_pc_without_the_small_model_is_told_its_size_from_the_first_screen(self):
        self.pc(gpu=False)
        self.pin(patch.object(getting_started, "ai_state", return_value=("cpu", "")))
        editor = self.editor()
        editor.start_input.setPlainText(TEXT)
        editor.start_chat.click()
        self.job.assert_not_called()
        words = self.words(editor._setup_offer)
        self.assertIn(video_model_store.format_size(fine_model_store.TOTAL_BYTES), words)
        self.assertNotIn("部品", words)  # 部品は、もう入っている

    def test_consult_is_ready_after_the_same_window(self):
        self.pc(gpu=False)
        self.small()
        editor = self.editor()
        editor.chat.input.setPlainText("字幕を考えて")
        with patch.object(editor.conversation, "ask") as ask:
            editor.chat.consult()
            editor.chat._setup_offer.start_button.click()
            self.until(lambda: ask.called)
        self.assertEqual({name for name, _ in self.fetched}, {"writer"})
        self.assertEqual(writer_model_store.worker_folder(), str(writer_model_store.snapshot_root()))
        self.assertEqual(first_setup.Plan(writer=True).items, [])
        self.assertFalse(first_setup.Plan(writer=True).gpu_wanted)  # 相談と脚本は CPU で動く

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
        self.assertIn("きれいな絵", seen[0])
        self.assertIn("翻訳モデル", seen[0])
        focus.assert_called_once()
        self.assertEqual(first_setup.Plan(None).items, [])
        editor.show()
        self.addCleanup(editor.close)
        editor._focus_chat()
        self.assertIs(editor.focusWidget(), editor.start_input)  # 最初の画面が出ていれば、その欄から書ける
        editor.start_actions.hide()
        editor._focus_chat()
        self.assertIs(editor.focusWidget(), editor.chat.input)

    def test_guide_lists_the_small_model_and_offers_it_on_a_pc_without_a_gpu(self):
        """全部入ったあとの「はじめに」で、上の文と、1 つずつの行が食い違わない。"""
        self.pc(gpu=False)
        self.small()
        editor = self.editor()
        opened = []
        guide = getting_started.GettingStarted(editor, open_models=opened.append)
        self.assertIn("未取得", guide.model_status.text())
        guide.model_button.click()
        self.assertEqual(opened, ["fine-picture"])
        self.send(editor).start_button.click()
        self.until(lambda: self.job.called)
        guide = getting_started.GettingStarted(editor)
        self.assertIn("済んでいます", guide.lead.text())
        self.assertIn("取得済み: AI 作画の「きれいな絵」", guide.model_status.text())
        from moviemaker import model_catalog_view
        view = model_catalog_view.ModelCatalogView(editor, select="fine-picture")
        self.assertTrue(view.download.isEnabled())
        with patch.object(model_catalog_view, "ModelDownloadView") as window:
            view.download.click()
        self.assertEqual(window.call_args.kwargs["profile"].revision, fine_model_store.REVISION)


    def test_an_answer_about_the_gpu_does_not_change_a_setup_that_runs_from_the_guide(self):
        """準備の途中で入れる物を替えると、窓が進めている物を見失い、止まったときにボタンの無い画面が残る。"""
        self.pc(gpu=True)
        self.small()
        guide = getting_started.GettingStarted(self.editor())
        before, seen = list(guide.plan.items), []

        def run(dialog):
            self.known.return_value = "gpu_model"
            guide._learned_gpu()
            seen.extend(dialog.plan.items)
            dialog.outcome = "failed"
        with patch.object(first_setup.FirstSetup, "exec", run):
            guide.prepare()
        self.assertEqual(seen, before)
        self.assertEqual(guide.plan.kind, "cpu")  # 続きを始める前には、届いた答えに合わせる


class ShownBeforeTest(Case):
    """同意の前に見せる大きさ、保存先、空き容量。"""

    def free(self, size):
        self.usage = self.pin(patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=size)))

    def test_sizes_come_from_the_file_lists(self):
        self.pc(gpu=True)
        self.free(100 * GB)
        plan = first_setup.Plan("wan")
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
        root = fine_model_store.snapshot_root()
        for item in fine_model_store._FILES:
            (root / item.path).parent.mkdir(parents=True, exist_ok=True)
            (root / item.path).write_bytes(b"fine")
        self.assertEqual([item.name for item in first_setup.Plan(None).items], ["AI を動かす部品"])
        self.assertFalse(first_setup.translator_ready())
        # 作成の処理が前に取った物（Hugging Face の置き場）も、取り直さない
        hub = self.root / "models" / "huggingface"
        for repo, revision, files in (
                (translator_model_store.REPOSITORY, translator_model_store.REVISION, translator_model_store._FILES[:2]),
                ("Helsinki-NLP/opus-mt-ja-en", generate_ai.HUB_REVISIONS["Helsinki-NLP/opus-mt-ja-en"],
                 translator_model_store._SHARED_VOCAB)):  # 配布元が違い、vocab.json の大きさも違う
            folder = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
            for item in files:
                (folder / item.path).parent.mkdir(parents=True, exist_ok=True)
                (folder / item.path).write_bytes(b"0" * item.size)
        self.assertTrue(first_setup.translator_ready())

    def test_a_partly_fetched_model_counts_only_the_rest(self):
        self.pc(gpu=False)
        self.small()
        root = fine_model_store.snapshot_root()
        first, second = fine_model_store._FILES[:2]
        (root / first.path).parent.mkdir(parents=True, exist_ok=True)
        (root / first.path).write_bytes(b"fine")
        part = root / (second.path + ".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        part.write_bytes(b"tu")
        item = first_setup.Plan("turbo", japanese=False).items[-1]
        self.assertEqual(item.size, 4 * len(fine_model_store._FILES) - 4 - 2)

    def test_torch_left_by_a_stopped_setup_is_not_counted_again(self):
        self.pc(gpu=False)
        site = self.root / "local" / "MovieMaker" / gpu_setup.CPU_ENV_NAME / "Lib" / "site-packages" / "torch"
        site.mkdir(parents=True)
        (site / "version.py").write_text("cuda: Optional[str] = None\n", encoding="utf-8")
        plan = first_setup.Plan("")
        self.assertEqual(plan.size, 0)
        self.assertEqual([need for _, need, _ in plan.space()], [gpu_setup.OTHER_SPACE])  # 残りの部品にも、空きは要る

    def test_the_rest_of_a_stopped_setup_is_not_held_back_by_an_estimate(self):
        """残りの部品の大きさは目安で、入り終わっていることもある。空きが目安より少なくても、続きから始められる。"""
        self.pc(gpu=False)
        site = self.root / "local" / "MovieMaker" / gpu_setup.CPU_ENV_NAME / "Lib" / "site-packages" / "torch"
        site.mkdir(parents=True)
        (site / "version.py").write_text("cuda: Optional[str] = None\n", encoding="utf-8")
        self.free(GB)
        plan = first_setup.Plan("")
        self.assertEqual(plan.shortage(), [])
        dialog = first_setup.FirstSetup(None, plan, work="相談")
        self.assertEqual(self.buttons(dialog), ["あとで", "まとめて準備して相談する"])
        self.assertIn("途中で止まることがあります", self.words(dialog))
        self.free(GB)
        plan = first_setup.Plan("turbo")  # モデルの分は、大きさが決まっているので、今までどおり止める
        models = sum(item.space for item in plan.items if item.profile)
        self.assertEqual([lack for _, lack in plan.shortage()], [models - GB])
        self.free(100 * GB)
        self.assertNotIn("途中で止まることがあります", first_setup.space_text(first_setup.Plan("")))

    def test_a_gpu_that_cannot_work_is_shown_as_the_cpu_way(self):
        """使えないと分かっている GPU の PC に、使わない GPU 用の大きさを見せて、空きが足りないと断らない。"""
        for cause, words in (("gpu_model", "この GPU の世代は"), ("old_driver", "ドライバーを最新にして")):
            with self.subTest(cause):
                self.pc(gpu=True)
                self.known.return_value = cause
                self.free(18 * GB)
                editor = self.editor()
                dialog = self.send(editor)
                torch = gpu_setup.torch_bytes("cpu")[0]
                self.assertEqual((dialog.plan.kind, dialog.plan.engine), ("cpu", "turbo"))
                self.assertEqual(dialog.plan.size, torch + fine_model_store.TOTAL_BYTES)
                self.assertEqual(self.buttons(dialog), ["あとで", "まとめて準備して作る"])
                shown = self.words(dialog)
                self.assertIn(words, shown)
                self.assertIn("AI 作画", shown)
                self.assertNotIn("Wan", dialog.lead.text())

    def test_an_answer_that_comes_after_the_screen_opened_is_shown(self):
        self.pc(gpu=True)
        self.asking.return_value = True
        self.free(18 * GB)
        editor = self.choose_wan(self.editor())
        dialog = self.send(editor)
        self.assertEqual(dialog.plan.kind, "gpu")
        self.assertEqual(self.buttons(dialog), ["あとで", "空き容量をもう一度調べる"])
        self.known.return_value, self.asking.return_value = "gpu_model", False
        self.until(lambda: dialog.plan.kind == "cpu")
        self.assertEqual(self.buttons(dialog), ["あとで", "まとめて準備して作る"])
        self.assertIn("AI 作画", dialog.lead.text())
        self.assertIn(video_model_store.format_size(fine_model_store.TOTAL_BYTES), self.words(dialog))

    def test_an_answer_does_not_change_a_setup_that_has_started(self):
        self.pc(gpu=True)
        self.asking.return_value = True
        self.free(100 * GB)
        plan = first_setup.Plan("wan")
        dialog = first_setup.FirstSetup(None, plan)
        dialog.outcome = "stopped"  # 始めた
        items = plan.items
        self.known.return_value, self.asking.return_value = "gpu_model", False
        self.until(lambda: not dialog._gpu_watch.isActive())
        self.assertIs(plan.items, items)

    def test_the_guide_follows_a_late_answer(self):
        self.pc(gpu=True)
        self.asking.return_value = True
        guide = getting_started.GettingStarted(None)
        self.addCleanup(guide.deleteLater)
        self.assertEqual((guide.plan.kind, guide.plan.blocked), ("cpu", ""))
        self.known.return_value, self.asking.return_value = "old_driver", False
        self.until(lambda: guide.plan.blocked)
        self.assertIn("ドライバーを最新にして", self.words(guide))

    def test_too_little_space_is_told_before_anything_starts(self):
        self.pc(gpu=True)
        self.free(10 * GB)
        editor = self.choose_wan(self.editor())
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


    def test_ways_that_need_a_gpu_say_so_before_the_consent(self):
        """資料絵の作り方は、GPU を使えないと分かったら作れない。同意の前に伝える。"""
        self.pc(gpu=True)
        self.pin(patch.object(getting_started, "needs_setup", return_value=True))
        editor = self.editor()
        for engine, told in (("wan22", True), ("ltx", True), ("vace", True), ("wan", False), ("turbo", False), ("portrait", False)):
            with self.subTest(engine):
                editor.start_instruction(Request("手を振る", None, 4, 24, str(self.root / "a.mp4"), engine=engine,
                                                 reference="絵.png"), from_chat=True)
                self.assertEqual("作らずにお知らせします" in editor._setup_offer.lead.text(), told)
                editor._setup_offer.reject()

    def test_consult_counts_its_model_in_the_total(self):
        self.pc(gpu=False)
        self.free(100 * GB)
        editor = self.editor()
        editor.chat.input.setPlainText("字幕を考えて")
        editor.chat.consult()
        dialog = editor.chat._setup_offer
        torch, space = gpu_setup.torch_bytes("cpu")
        words = self.words(dialog)
        for size in (writer_model_store.TOTAL_BYTES, torch + writer_model_store.TOTAL_BYTES, space + writer_model_store.TOTAL_BYTES):
            self.assertIn(video_model_store.format_size(size), words)
        self.assertNotIn("使い始めるときに取得", words)

    def test_space_is_a_lower_bound_while_parts_are_installed(self):
        self.free(100 * GB)
        self.pc(gpu=True)
        self.assertIn("余裕を持って", first_setup.space_text(first_setup.Plan(None)))
        self.pin(patch.object(getting_started, "ai_state", return_value=("gpu", "")))
        plan = first_setup.Plan(None)
        self.assertNotIn("余裕を持って", first_setup.space_text(plan))
        self.assertNotIn("部品", first_setup.time_text(plan))

    def test_only_small_parts_left_are_told_without_a_zero(self):
        self.pc(gpu=False)
        site = self.root / "local" / "MovieMaker" / gpu_setup.CPU_ENV_NAME / "Lib" / "site-packages" / "torch"
        site.mkdir(parents=True)
        (site / "version.py").write_text("cuda: Optional[str] = None\n", encoding="utf-8")
        dialog = first_setup.FirstSetup(None, first_setup.Plan(""), work="相談")
        words = self.words(dialog)
        self.assertIn(first_setup.REST, words)
        for wrong in ("0 MB", "0 GB", "0 KB", "0 バイト", "1 分", "PyTorch"):
            self.assertNotIn(wrong, words.replace("100 MB", ""))


class HintTest(Case):
    """「指示」タブの説明の、取得の大きさ。"""

    def hint(self, engine):
        editor = self.editor()
        form = editor.instructions
        form.engine.setCurrentIndex(form.engine.findData("simple"))
        form.engine.setCurrentIndex(form.engine.findData(engine))
        return form.explanation.text()

    def test_the_hint_tells_the_whole_the_rest_or_nothing_to_fetch(self):
        self.pc(gpu=False)
        self.pin(patch.object(getting_started, "ai_state", return_value=("cpu", "")))
        self.assertIn("初回は約 7.6 GB を取得します", self.hint("turbo"))
        self.small()
        root = fine_model_store.snapshot_root()
        for item in fine_model_store._FILES[1:]:
            (root / item.path).parent.mkdir(parents=True, exist_ok=True)
            (root / item.path).write_bytes(b"fine")
        text = self.hint("turbo")
        self.assertNotIn("初回は", text)
        self.assertIn("途中まで取得済みで、残りは約", text)
        first = fine_model_store._FILES[0]
        (root / first.path).parent.mkdir(parents=True, exist_ok=True)
        (root / first.path).write_bytes(b"fine")
        self.assertNotIn("取得", self.hint("turbo"))


class StoppedTest(Case):
    """途中で止まったとき。どの段かと、次に押す物を 1 つだけ示し、済んだ段はやり直さない。"""

    def test_failed_download_goes_on_from_the_same_step(self):
        self.pc(gpu=False)
        self.small()
        self.broken.add("fine")
        editor = self.editor()
        dialog = self.send(editor)
        dialog.start_button.click()
        self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
        self.assertIn("きれいな絵", dialog.heading.text())
        self.assertIn("通信に失敗しました", dialog.message.text())
        self.assertNotIn("ダウンロード", dialog.message.text())  # この画面に無いボタンの名前を出さない
        self.assertEqual(self.buttons(dialog), [video_model_store.LOCAL, "あとで", first_setup.RESUME])
        done = len(self.runner.calls)
        self.broken.clear()
        dialog.start_button.click()
        self.until(lambda: self.job.called)
        self.assertEqual(len(self.runner.calls), done)  # 済んだ AI の準備は、やり直さない

    def test_a_stopped_download_tells_and_counts_only_the_rest(self):
        """途中まで取得して止まったら、残りの大きさを出し、続きの残り時間も、残りの分から数える。"""
        self.pc(gpu=False)
        self.small()
        opened, last = fine_model_store._open, fine_model_store._FILES[-1].path

        def cut(artifact, start=0):
            if artifact.path == last and "fine" in self.broken:
                raise TimeoutError()
            return io.BytesIO(b"fine"[start:])
        self.pin(patch.object(fine_model_store, "_open", cut))
        self.pin(patch.object(video_model_store, "format_size", lambda size: f"{size} B"))
        self.broken.add("fine")
        dialog = first_setup.FirstSetup(None, first_setup.Plan("turbo", japanese=False))
        self.addCleanup(dialog.deleteLater)
        dialog.start_button.click()
        self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
        self.assertIn("残り 4 バイト", dialog.table.rows[-1][2].text())
        self.assertEqual(dialog.plan.items[-1].size, 4)
        self.broken.clear()
        self.pin(patch.object(fine_model_store, "_open", opened))
        dialog.start_button.click()
        self.until(lambda: dialog.outcome == "ok")
        self.assertEqual(dialog._start_bytes, 4 * (len(fine_model_store._FILES) - 1))

    def test_a_person_who_is_away_is_called_back_when_it_stops_or_ends(self):
        """長い取得の間に、ほかの作業をしている人へ、止まったことと終わったことをタスクバーで知らせる。"""
        self.pc(gpu=False)
        self.small()
        for work, broken, cancelled, times in (("作成", True, False, 1), ("", False, False, 1), ("作成", False, False, 1),
                                               ("作成", True, True, 0)):
            with self.subTest(work=work, broken=broken, cancelled=cancelled):
                dialog = first_setup.FirstSetup(None, first_setup.Plan("turbo", japanese=False), work=work)
                self.addCleanup(dialog.deleteLater)
                dialog._cancelled = cancelled
                dialog._current = dialog.plan.items[-1]
                with patch.object(QApplication, "activeWindow", return_value=None), \
                        patch.object(QApplication, "alert") as alert:
                    if broken:
                        dialog._stop("止まりました")
                    else:
                        for item in dialog.plan.items:
                            item.done = True
                        dialog._next()
                    self.assertEqual(alert.call_count, times)
        dialog = first_setup.FirstSetup(None, first_setup.Plan("turbo", japanese=False))
        self.addCleanup(dialog.deleteLater)
        with patch.object(dialog, "_next"):
            dialog._begin()
        self.assertIn("ほかの作業", dialog.lead.text())
        self.assertIn("タスクバー", dialog.lead.text())
        dialog._clock.stop()

    def test_the_pc_does_not_sleep_while_a_model_is_fetched(self):
        from moviemaker import model_download_view
        for error in (None, RuntimeError("x")):
            profile = SimpleNamespace(revision="r", download=MagicMock(return_value=1, side_effect=error))
            with self.subTest(error=error), patch.object(gpu_setup, "keep_awake") as awake:
                model_download_view.Transfer(self.root, True, None, profile).run()
                self.assertEqual([call.args[0] for call in awake.call_args_list], [True, False])

    def test_a_slow_download_keeps_moving_on_the_screen(self):
        """1% 進むまでに何分もかかる回線でも、取得した量とかかった時間が進む。"""
        self.pc(gpu=False)
        dialog = first_setup.FirstSetup(None, first_setup.Plan("wan", japanese=False))
        self.addCleanup(dialog.deleteLater)
        item = dialog._current = dialog.plan.items[-1]
        dialog._began, dialog._note, dialog._step = time.monotonic(), "", ""
        dialog._seen, dialog._start_bytes = {}, None
        dialog._cancelled = False
        path = max(item.profile.files, key=lambda f: f.size).path
        shown = []
        for done in (20_000_000, 40_000_000):
            dialog._on_bytes(path, done, 0)
            shown.append(dialog.table.rows[-1][2].text())
        self.assertNotEqual(*shown)
        dialog._began -= 65
        dialog._tell_progress()
        self.assertIn("1 分 5 秒", dialog.message.text())

    def fetching(self):
        """モデルを取得している途中の準備の窓と、始めてから何秒目かの表示を返す関数。時計は、秒を渡して進める。"""
        self.pc(gpu=False)
        dialog = first_setup.FirstSetup(None, first_setup.Plan("wan", japanese=False))
        self.addCleanup(dialog.deleteLater)
        item = dialog._current = dialog.plan.items[-1]
        path = max(item.profile.files, key=lambda f: f.size).path
        dialog._note, dialog._step, dialog._seen, dialog._start_bytes, dialog._cancelled = "", "", {}, None, False
        clock = [1000.0]
        dialog._began, dialog._check = clock[0], ""
        self.pin(patch.object(first_setup.time, "monotonic", lambda: clock[0]))

        def after(second, done=None):
            """second 秒目の表示。done は、そこまでに届いた量。届いていない秒は、渡さない（画面は 1 秒ごとに書き直す）。"""
            clock[0] = 1000.0 + second
            if done is not None:
                dialog._on_bytes(path, done, 0)
            dialog._tell_progress()
            return dialog.message.text()
        return dialog, item, after

    def test_no_time_left_is_guessed_while_nothing_arrives(self):
        """配布元の返事を待つ間に、残り時間を「47778 時間」のように出さない。届き始めたら、その速さだけで見積もる。"""
        dialog, item, after = self.fetching()
        after(0, 1_000_000)
        after(1, 2_000_000)
        after(2, 2_000_860)  # 小さいファイルを取り終えた所で、配布元に待たされる
        for second in range(3, 121):
            text = after(second)
            self.assertNotIn("残り時間の目安", text, second)
            self.assertIn(f"この段を始めてから　{second // 60} 分 {second % 60} 秒", text)
        have = 2_000_860
        for second in range(121, 141):  # 1 秒に 20 MB ずつ届き始める
            have += 20_000_000
            text = after(second, have)
            if second <= 130:
                self.assertNotIn("残り時間の目安", text, second)  # 測り直している間
        left = first_setup.total(item.profile) - dialog._have
        # 止まっていた 2 分を速さに数えると、この 3 倍の長さが出る
        self.assertIn("残り時間の目安　" + first_setup.rest_text(left / 20_000_000), text)

    def test_a_line_that_delivers_in_bursts_still_gets_an_estimate(self):
        """6 秒ごとにまとまって届く回線を、止まっているとみなさない。見積もりが、いつまでも出ないままにならない。"""
        dialog, item, after = self.fetching()
        left = sum(f.size for f in item.profile.files)
        shown = [after(second, 20_000_000 * (second // 6) if second % 6 == 0 and second else None) for second in range(90)]
        self.assertTrue(all("残り時間の目安" in text for text in shown[30:]), shown[30:36])
        self.assertIn(first_setup.rest_text((left - 20_000_000 * 14) / (20_000_000 / 6)), shown[-1])

    def test_a_rest_of_weeks_is_not_told(self):
        """少ししか届いていない間の速さで割った、何千時間という長さは出さない。"""
        _dialog, _item, after = self.fetching()
        have = 1_000_000
        for second in range(40):
            have += 400
            self.assertNotIn("残り時間の目安", after(second, have), second)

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
        self.assertIn("「送信」を押すと", reply)  # 次に押す物を、画面にある名前で示す
        self.assertNotIn("簡易アニメ", reply)
        # 送り直すと、同じ窓から続けられる
        self.runner.fail = ""
        self.send(editor).start_button.click()
        self.until(lambda: self.job.called)

    def test_failed_setup_offers_a_copy_of_the_record_without_names(self):
        self.pc(gpu=False, fail="torch==")
        self.small()
        editor = self.editor()
        dialog = self.send(editor)
        self.assertNotIn(gpu_setup.COPY, self.buttons(dialog))
        dialog.start_button.click()
        self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
        self.assertEqual(self.buttons(dialog), [gpu_setup.COPY, "あとで", first_setup.RESUME])
        self.assertIn(f"「{first_setup.RESUME}」を押してください", dialog.message.text())  # この画面に無いボタンの名前を出さない
        self.assertNotIn("もう一度試してください", dialog.message.text())
        home = r"C:\Users\Hanako"
        dialog.log.append(rf"{home}\AppData\Local\x")
        with patch.dict(os.environ, {"USERNAME": "Hanako", "USERPROFILE": home}):
            dialog.copy_button.click()
        text = QApplication.clipboard().text()
        self.assertIn("torch==", text)
        self.assertIn("AI を動かす部品で止まりました", text)
        self.assertNotIn("Hanako", text)
        self.assertEqual(dialog.copy_button.text(), "コピーしました")
        self.runner.fail = ""
        dialog.start_button.click()
        self.assertNotIn("コピーしました", self.buttons(dialog))
        self.until(lambda: self.job.called)

    def test_stop_after_the_setup_leaves_only_the_models(self):
        self.pc(gpu=False)
        self.small()
        self.broken.add("fine")
        editor = self.editor()
        dialog = self.send(editor)
        dialog.start_button.click()
        self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
        dialog.later_button.click()
        self.assertEqual(editor.chat.input.toPlainText(), TEXT)
        self.assertNotIn("「生成モデル」で", editor.conversation.entries[-1]["content"])
        again = self.send(editor)
        self.assertEqual([item.name for item in again.plan.items], [dialog.plan.items[-1].name])

    def test_every_entry_names_its_own_button_to_go_on(self):
        self.pc(gpu=False, fail="torch==")
        self.small()
        editor = self.editor()

        def start():
            editor.start_input.setPlainText(TEXT)
            editor.start_chat.click()
            return editor._setup_offer

        def tab():
            editor.start_tab_instruction(Request("猫", None, 4, 24, str(self.root / "a.mp4"), engine="turbo"))
            return editor._setup_offer

        def consult():
            editor.chat.input.setPlainText("字幕を考えて")
            editor.chat.consult()
            return editor.chat._setup_offer
        for name, ask in (("「動画を作る」", start), ("「動画を作成…」", tab), ("「相談」", consult)):
            with self.subTest(name):
                dialog = ask()
                dialog.start_button.click()
                self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
                dialog.reject()
                self.assertIn(f"もう一度{name}を押すと", editor.conversation.entries[-1]["content"])
        self.assertEqual(editor.instructions.run_button.text(), "動画を作成…")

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

    def test_a_window_that_is_not_shown_never_starts_by_itself(self):
        """見えない窓が裏で準備を始めると、止める手段が無く、あとから開いた窓の取得が「別の画面で取得中」で止まる。"""
        self.pc(gpu=False)
        self.small()
        never = first_setup.FirstSetup(None, first_setup.Plan(None), started=True)
        closed = first_setup.FirstSetup(None, first_setup.Plan(None), started=True)
        closed.open()
        closed.reject()  # 始まるより先に閉じた
        limit = time.monotonic() + .3
        self.until(lambda: time.monotonic() > limit)
        self.assertEqual((self.runner.calls, self.fetched), ([], []))
        self.assertEqual((never.outcome, closed.outcome), ("later", "later"))
        self.assertFalse(never.running() or closed.running())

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

    def test_writer_list_is_what_the_worker_reads(self):
        from moviemaker import chat_worker
        self.assertEqual({item.path: item.size for item in writer_model_store._FILES}, chat_worker.DEFAULT_FILES)
        self.assertEqual((writer_model_store.REPOSITORY, writer_model_store.REVISION),
                         (chat_worker.DEFAULT_WRITER, chat_worker.DEFAULT_REVISION))

    def test_writer_fetched_by_the_worker_itself_is_used_again(self):
        name = Path("models--" + writer_model_store.REPOSITORY.replace("/", "--")) / "snapshots" / writer_model_store.REVISION
        self.small()
        for root in (self.root / "models" / "huggingface", self.root / "標準"):
            with self.subTest(root.name), patch.dict(os.environ, HF_HUB_CACHE=str(self.root / "標準")):
                self.assertEqual(writer_model_store.worker_folder(), "")
                folder = root / name
                folder.mkdir(parents=True)
                for item in writer_model_store._FILES:
                    (folder / item.path).write_bytes(b"writer")
                self.assertEqual(writer_model_store.worker_folder(), str(folder.resolve()))
                self.assertTrue(first_setup.writer_ready())
                (folder / "config.json").unlink()
                self.assertFalse(first_setup.writer_ready())  # 取りかけは、そろっていることにしない
        with patch.dict(os.environ, MOVIEMAKER_WRITER="own/model"):
            self.assertEqual(writer_model_store.worker_folder(), "")  # 自分で指定したモデルを、差し替えない
            self.assertTrue(first_setup.writer_ready())

    def test_torch_size_belongs_to_the_pinned_version(self):
        for command in (gpu_setup.TORCH, gpu_setup.CPU_TORCH):
            self.assertEqual(command[0], "torch==2.8.0", "版を替えたら、TORCH_SIZES も配布元の値に直す")

    def test_fetched_files_are_given_to_the_worker(self):
        self.small()
        env = {}
        hub = self.root / "models" / "huggingface"
        config = {"engine": "translate", "prompt": "猫"}
        self.pin(patch.object(fine_model_store, "unfit_reason", return_value=""))
        fine_model_store.configure_worker(env, hub)
        translator_model_store.configure_worker(config, env)
        self.assertEqual(env, {})
        fine_model_store.download(confirmed_revision=fine_model_store.REVISION)
        translator_model_store.download(confirmed_revision=translator_model_store.REVISION)
        fine_model_store.configure_worker(env, hub)
        translator_model_store.configure_worker(config, env)
        self.assertEqual(env, {"MOVIEMAKER_FINE": str(fine_model_store.snapshot_root()),
                               "MOVIEMAKER_TRANSLATOR": str(translator_model_store.snapshot_root())})
        for other in ({"engine": "portrait", "prompt": "猫"}, {"engine": "turbo", "prompt": "猫"}):
            env = {}
            translator_model_store.configure_worker(other, env)
            self.assertEqual(env, {})

    def test_missing_environment_text_names_the_button_in_the_guide(self):
        self.assertIn(f"「{first_setup.START_ONLY}」", ai_movie.NO_AI_PYTHON)


class RecoverCase(Case):
    """取得済みのモデルを、取得したあとで壊す試験の土台。"""

    CHILD = ("import json, sys\n"
             "sys.stdin.readline()\n"
             "print(json.dumps(['model_broken', '']), flush=True)\n"
             "print(json.dumps(['エラー', 'Error while deserializing header: invalid JSON']), flush=True)\n"
             "sys.exit(1)\n")

    def setUp(self):
        super().setUp()
        self.pc(gpu=False)
        self.small()
        self.hub = self.root / "models" / "huggingface"

    def fail_to_load(self, config, script=CHILD, check=lambda: None):
        """モデルの読み込みで止まる作成の処理を、本物の子のプロセスで動かし、画面に出る文を返す。"""
        worker, folder = self.root / "worker.py", self.root / "work"
        worker.write_text(script, encoding="utf-8")
        folder.mkdir(exist_ok=True)
        self.stages = []
        with self.assertRaises(RuntimeError) as caught:
            ai_movie.run_process([sys.executable, str(worker)], folder, check, lambda *said: self.stages.append(said), config)
        return str(caught.exception)

    def fetch(self, *names):
        for name in names:
            STORES[name].download(confirmed_revision=STORES[name].REVISION)
        self.fetched.clear()

    def hub_file(self, module, item):
        return self.hub / ("models--" + module.REPOSITORY.replace("/", "--")) / "snapshots" / module.REVISION / item.path

    def hub_model(self, module, data):
        for item in module._FILES:
            path = self.hub_file(module, item)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def set_up(self, plan):
        dialog = first_setup.FirstSetup(None, plan)
        self.addCleanup(dialog.deleteLater)
        dialog.consent.setChecked(True)  # 利用条件のあるモデルで、ボタンを押せるようにする
        dialog.start_button.click()
        self.until(lambda: not dialog.running() and dialog.outcome != "later")
        self.assertEqual(dialog.outcome, "ok", dialog.message.text())
        return dialog


class RecoverTest(RecoverCase):
    """取得済みのモデルが途中で壊れた・消えた・置き場が外れた PC で、押し直すだけで、足りない分だけを取り直して続くこと。"""

    def test_weights_broken_at_the_same_size_are_fetched_again_alone(self):
        self.fetch("fine")
        root = fine_model_store.snapshot_root()
        weights = fine_model_store._FILES[-1].path
        (root / weights).write_bytes(b"####")
        self.assertTrue(first_setup.model_ready("turbo"))  # 大きさだけでは分からない
        text = self.fail_to_load({"engine": "fine", "prompt": "a cat"})
        self.assertIn(Path(weights).name, text)
        self.assertIn("もう一度", text)
        self.assertNotIn("deserializing", text)
        self.assertFalse(first_setup.model_ready("turbo"))
        plan = first_setup.Plan("turbo", japanese=False)
        self.assertEqual(plan.items[-1].size, 4)
        self.set_up(plan)
        self.assertEqual(self.fetched, [("fine", weights)])
        self.assertTrue(first_setup.model_ready("turbo"))
        self.assertEqual([p.read_bytes() for p in root.rglob("*.broken")], [b"####"])  # 消さずに残す

    def test_a_broken_translator_is_named_and_fetched_again(self):
        self.pin(patch.object(getting_started, "ai_state", return_value=("gpu", "")))
        self.pin(patch.object(getting_started, "ai_state", return_value=("gpu", "")))
        self.fetch("wan", "translator")
        root = translator_model_store.snapshot_root()
        (root / "vocab.json").write_bytes(b"##########")
        self.assertTrue(first_setup.translator_ready())
        config = {"engine": "wan", "prompt": "猫が歩く", "model_profile": "x"}
        with self.assertRaises(video_model_store.ModelStoreError) as caught:
            translator_model_store.configure_worker(config, {})
        self.assertIn("もう一度", str(caught.exception))
        self.assertFalse(first_setup.translator_ready())
        self.set_up(first_setup.Plan("wan"))
        self.assertEqual(self.fetched, [("translator", "vocab.json")])
        env = {}
        translator_model_store.configure_worker(config, env)
        self.assertEqual(env["MOVIEMAKER_TRANSLATOR"], str(root))

    def test_a_broken_shared_file_is_left_and_only_that_one_is_fetched(self):
        """ほかのアプリと共有している置き場の物には触れず、使える物は、取り直さずに使う。"""
        self.pin(patch.object(getting_started, "ai_state", return_value=("gpu", "")))
        for name, config in (("wan", {"engine": "wan", "prompt": "a cat"}), ("writer", {"task": "scenario"})):
            with self.subTest(name):
                module = STORES[name]
                self.fetched.clear()
                self.hub_model(module, name.encode())
                self.assertEqual(first_setup.Plan("wan" if name == "wan" else "", japanese=False, writer=name == "writer").items[1:], [])
                broken = self.hub_file(module, module._FILES[-1])
                broken.write_bytes(b"#" * len(name))
                before = {p: p.read_bytes() for p in self.hub.glob("models--*/**/*") if p.is_file()}
                text = self.fail_to_load(config)
                self.assertIn(broken.name, text)
                self.assertIn("もう一度", text)
                plan = first_setup.Plan("wan" if name == "wan" else "", japanese=False, writer=name == "writer")
                self.assertEqual(plan.items[-1].size, len(name))
                self.set_up(plan)
                self.assertEqual(self.fetched, [(name, module._FILES[-1].path)])
                self.assertEqual({p: p.read_bytes() for p in self.hub.glob("models--*/**/*") if p.is_file()}, before)
                self.assertTrue(all(video_model_store._check(module.snapshot_root(), item).status == "verified" for item in module._FILES))

    def test_a_shared_file_repaired_by_its_owner_counts_again(self):
        weights = next(item for item in reversed(wan21_model_store._FILES) if item.path.endswith(".safetensors"))
        self.hub_model(wan21_model_store, b"wan")
        broken = self.hub_file(wan21_model_store, weights)
        broken.write_bytes(b"###")
        with patch.object(os, "link", side_effect=OSError("この保存先では使えません")):
            self.fail_to_load({"engine": "wan", "prompt": "a cat"})
        self.assertFalse(first_setup.model_ready("wan"))
        broken.write_bytes(b"wan")
        os.utime(broken, (1, 1))
        self.assertTrue(first_setup.model_ready("wan"))

    def test_files_that_are_whole_are_not_blamed_and_not_read_twice(self):
        self.fetch("fine")
        config = {"engine": "fine", "prompt": "a cat"}
        self.assertIn("deserializing", self.fail_to_load(config))
        from moviemaker import model_repair
        root, opened, read = fine_model_store.snapshot_root(), [], Path.open
        def record(path, *args, **kwargs):
            opened.append(path)
            return read(path, *args, **kwargs)
        def models_read():
            self.assertEqual(model_repair.repair(config, {"MOVIEMAKER_FINE": str(root)}), "")
            return [path for path in opened if path.is_relative_to(root)]  # Windows では、置き場を書いた設定のファイルも開く
        with patch.object(Path, "open", record):
            self.assertEqual(models_read(), [])
            model_repair._seen.clear()
            self.assertEqual(len(models_read()), len(fine_model_store._FILES))  # 読めば、この数え方で見つかる
        self.assertTrue(first_setup.model_ready("turbo"))

    def test_other_failures_do_not_read_the_models(self):
        self.fetch("fine")
        (fine_model_store.snapshot_root() / fine_model_store._FILES[-1].path).write_bytes(b"####")
        text = self.fail_to_load({"engine": "fine", "prompt": "a cat"}, self.CHILD.replace("'model_broken'", "'きれいな絵'"))
        self.assertIn("deserializing", text)
        self.assertTrue(first_setup.model_ready("turbo"))

    def test_a_chosen_folder_of_ones_own_is_never_touched(self):
        own = self.root / "mine"
        for item in fine_model_store._FILES:
            (own / item.path).parent.mkdir(parents=True, exist_ok=True)
            (own / item.path).write_bytes(b"other")
        with patch.dict(os.environ, MOVIEMAKER_FINE=str(own)):
            self.fail_to_load({"engine": "fine", "prompt": "a cat"})
        self.assertEqual({p.read_bytes() for p in own.rglob("*") if p.is_file()}, {b"other"})
        self.assertEqual(list(own.rglob("*.broken")), [])

    def test_the_check_after_a_failure_can_be_cancelled(self):
        self.fetch("fine")
        broken = fine_model_store.snapshot_root() / fine_model_store._FILES[-1].path
        broken.write_bytes(b"#####")
        class Stop(Exception):
            pass
        def check():
            raise Stop()
        from moviemaker import model_repair
        with self.assertRaises(Stop):
            model_repair.repair({"engine": "fine", "prompt": "a cat"},
                                {"MOVIEMAKER_FINE": str(fine_model_store.snapshot_root())}, check)
        self.assertEqual(broken.read_bytes(), b"#####")

    def test_a_short_file_does_not_stop_the_setup_every_time(self):
        """電源が切れて短くなったファイルがあっても、利用者がフォルダーを開いて移さなくてよい。"""
        self.fetch("fine")
        weights = fine_model_store.snapshot_root() / fine_model_store._FILES[-1].path
        weights.write_bytes(b"tu")
        self.set_up(first_setup.Plan("turbo", japanese=False))
        self.assertEqual(self.fetched, [("fine", fine_model_store._FILES[-1].path)])
        self.assertEqual(weights.read_bytes(), b"fine")
        weights.write_bytes(b"t")
        self.set_up(first_setup.Plan("turbo", japanese=False))
        self.assertEqual({p.read_bytes() for p in weights.parent.glob("*.broken*")}, {b"tu", b"t"})

    def test_a_short_file_in_use_tells_what_to_do(self):
        self.fetch("fine")
        weights = fine_model_store.snapshot_root() / fine_model_store._FILES[-1].path
        weights.write_bytes(b"tu")
        rename = os.rename
        def refuse(source, target):
            if Path(source).name == weights.name:
                raise PermissionError(13, "使用中", str(source))
            return rename(source, target)
        dialog = first_setup.FirstSetup(None, first_setup.Plan("turbo", japanese=False))
        self.addCleanup(dialog.deleteLater)
        with patch.object(os, "rename", refuse), patch.object(video_model_store, "_sleep"):
            dialog.start_button.click()
            self.until(lambda: dialog.start_button.text() == first_setup.RESUME)
        self.assertIn("ほかのアプリ", dialog.message.text())
        self.assertNotIn("LLM_HOME", dialog.message.text())
        self.assertEqual(weights.read_bytes(), b"tu")

    def test_a_missing_drive_is_told_instead_of_waiting_forever(self):
        asked = []
        def exists(path, **_):
            asked.append(path)
            if len(asked) > 100:
                raise AssertionError("終わらない繰り返しになりました")
            return False
        with patch.object(Path, "exists", exists), self.assertRaises(video_model_store.ModelStoreError) as caught:
            fine_model_store.download(confirmed_revision=fine_model_store.REVISION)
        self.assertIn("ドライブ", str(caught.exception))
        self.assertIn("つないで", str(caught.exception))
        self.assertEqual(self.fetched, [])

    def test_a_model_on_a_missing_drive_is_not_called_broken(self):
        with patch.object(Path, "exists", return_value=False), self.assertRaises(video_model_store.ModelStoreError) as caught:
            wan21_model_store.require_complete(wan21_model_store.snapshot_root())
        self.assertIn("つないで", str(caught.exception))
        self.assertNotIn("破損", str(caught.exception))

    def test_a_selected_official_model_is_offered_when_a_file_is_lost(self):
        """「このモデルを使う」で選んだ人にも、足りない分を、作成の前の窓でそのまま取り直せるようにする。"""
        self.fetch("wan")
        root = wan21_model_store.snapshot_root()
        request = Request("a cat", None, 1, 8, "a.mp4", engine="wan", model_path=str(root), model_profile="wan21-diffusers")
        with patch.object(getting_started, "ai_state", return_value=("gpu", "")):
            self.assertEqual(getting_started.request_plan(request).items, [])
            (root / wan21_model_store._FILES[-1].path).unlink()
            plan = getting_started.request_plan(request)
            self.assertEqual([item.size for item in plan.items], [3])
            by_hand = dataclasses.replace(request, model_profile="")  # 同じ置き場を、フォルダーとして登録した人
            self.assertEqual([item.size for item in getting_started.request_plan(by_hand).items], [3])
            self.set_up(plan)
        self.assertEqual(self.fetched, [("wan", wan21_model_store._FILES[-1].path)])

    def test_a_length_does_not_bring_the_gpu_parts_to_a_first_movie(self):
        """何も選んでいない人には、GPU があっても、書いた秒数によらず、GPU 用の部品を求めない。"""
        self.pc(gpu=True)
        with patch.object(getting_started, "ai_state", return_value=("", "")):
            self.assertTrue(getting_started.needs_setup())
            for seconds in (1, 5, 6, 10):
                with self.subTest(seconds):
                    plan = getting_started.request_plan(Request("a cat", None, seconds, 8, "a.mp4", engine="turbo"), chosen=False)
                    self.assertEqual((plan.kind, plan.engine, plan.gpu_wanted), ("cpu", "turbo", False))

    def test_the_window_never_says_zero_for_a_small_file(self):
        """壊れたのが設定の小さなファイルだけのとき、モデルが要ると言いながら 0 MB と出さない。"""
        self.fetch("fine")
        (fine_model_store.snapshot_root() / "vae/config.json").unlink()
        with patch.object(getting_started, "ai_state", return_value=("cpu", "")):
            plan = first_setup.Plan("turbo", japanese=False)
        plan.items[-1].size = plan.items[-1].space = 62_000
        with patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=2_000)):
            dialog = first_setup.FirstSetup(None, plan)
            self.addCleanup(dialog.deleteLater)
            words = self.words(dialog)
        self.assertNotRegex(words, r"(?<![\d,])0 MB")
        self.assertIn("62,000 バイト", words)
        self.assertIn("60,000 バイト 足りません", words)

    def test_consult_checks_the_model_for_the_words_the_parts_really_use(self):
        from moviemaker import chat
        for err, looked in ((b"  File \"tokenization_utils_fast.py\"\nException: expected value at line 1 column 1\n", True),
                            (b"", True), (b"MemoryError", False), (b"ModuleNotFoundError: No module named 'x'", False),
                            (b"requests.exceptions.ConnectionError: x", False)):
            with self.subTest(err):
                session = chat.Conversation(QSettings(str(self.root / "chat.ini"), QSettings.Format.IniFormat))
                self.pin(patch.object(session, "post", lambda text, role="assistant": None))
                session.process = MagicMock()
                session.process.readAllStandardOutput.return_value = b""
                session.process.readAllStandardError.return_value = err
                session.pending, session.stopped, session.asked = None, False, "相談"
                session._ways = MagicMock(hide=lambda text: text)
                with patch.object(session, "_connects_again", return_value=False), patch.object(session, "_look_for_damage") as look:
                    session.finish(1, None)
                self.assertEqual(look.called, looked)

    def test_consult_blames_the_broken_model_and_offers_it_next_time(self):
        self.fetch("writer")
        weights = writer_model_store.snapshot_root() / "model.safetensors"
        weights.write_bytes(b"######")
        from moviemaker import chat
        session = chat.Conversation(QSettings(str(self.root / "chat.ini"), QSettings.Format.IniFormat))
        said = []
        self.pin(patch.object(session, "post", lambda text, role="assistant": said.append(text)))
        session.process = MagicMock()
        session.process.readAllStandardOutput.return_value = b""
        session.process.readAllStandardError.return_value = b"safetensors_rust.SafetensorError: Error while deserializing header: invalid JSON"
        session.pending, session.stopped, session.asked = None, False, "相談"
        session._ways = MagicMock(hide=lambda text: text)
        with patch.object(session, "_connects_again", return_value=False):
            session.finish(1, None)
        self.assertIn("確かめています", said[0])
        self.until(lambda: len(said) > 1)
        self.assertIn("model.safetensors", said[-1])
        self.assertIn("もう一度", said[-1])
        self.assertFalse(first_setup.writer_ready())
        self.set_up(first_setup.Plan(writer=True))  # 次の「相談」で出る窓
        self.assertEqual(self.fetched, [("writer", "model.safetensors")])
        self.assertEqual(writer_model_store.worker_folder(), str(writer_model_store.snapshot_root()))
        self.assertEqual(weights.read_bytes(), b"writer")


class EveryModelRecoversTest(RecoverCase):
    """どの種類のモデルが、どちらの置き場で、どの大きさのファイルから壊れても、案内どおりの操作で作れるところまで戻ること。

    子は、本物と同じ場所（渡された場所か、共有の置き場）のファイルを読み、壊れた物があるときだけ失敗する。
    """
    # 生成モデル: 一覧の名前、場所を渡す環境変数、壊す小さなファイル
    KINDS = {"wan": ("wan", "MOVIEMAKER_WAN", "tokenizer/tokenizer_config.json"),
             "wan22": ("wan22", "MOVIEMAKER_WAN22", "tokenizer/tokenizer_config.json"),
             "vace": ("vace", "MOVIEMAKER_VACE", "tokenizer/tokenizer_config.json"),
             "vace_cpu": ("vace", "MOVIEMAKER_VACE", "tokenizer/tokenizer_config.json"),
             "ltx": ("ltx", "MOVIEMAKER_LTX", "tokenizer/tokenizer_config.json"),
             "wan14": ("wan14", "MOVIEMAKER_WAN14", "tokenizer/tokenizer_config.json"),
             "wan14i": ("wan14i", "MOVIEMAKER_WAN14_PICTURE", "tokenizer/tokenizer_config.json"),
             "fine": ("fine", "MOVIEMAKER_FINE", "vae/config.json"),
             "scenario": ("writer", "MOVIEMAKER_WRITER", "tokenizer_config.json")}
    ALONE = ("wan14", "wan14i", "fine")  # 配布元が分かれた物。共有の置き場には、そろった形で無い
    READER = ("import json, os, sys\n"
              "from pathlib import Path\n"
              "config = json.loads(sys.stdin.readline())\n"
              "places = [Path(os.environ.get(key) or hub) for key, hub in PLACES]\n"
              "if any(p.is_file() and b'#' in p.read_bytes() for place in places for p in place.rglob('*') if '.broken' not in p.name):\n"
              "    print(json.dumps(['model_broken', '']), flush=True)\n"
              "    print(json.dumps(['エラー', 'JSONDecodeError: Expecting value: line 1 column 1']), flush=True)\n"
              "    sys.exit(1)\n")

    def setUp(self):
        super().setUp()
        self.pin(patch.object(getting_started, "ai_state", return_value=("gpu", "")))
        # 重みの代わりに数バイトのファイルを置くので、種類の判定だけは差し替える
        self.pin(patch("moviemaker.local_video.identify", side_effect=lambda path: self.engine))
        self.engine = ""

    def config(self, kind, prompt="a cat"):
        """画面と同じ決め方の依頼。取得した物があれば、その場所を付ける。"""
        self.engine = "" if kind == "scenario" else kind
        if kind == "scenario":
            return {"task": "scenario"}
        config = {"engine": kind, "prompt": prompt}
        if kind in desktop._MANAGED_VIDEO_PROFILES and (path := desktop._downloaded_video_folder(kind)):
            config.update(model_path=path, model_profile=desktop._MANAGED_VIDEO_PROFILES[kind][0])
        return config

    def plan(self, kind, japanese=False):
        return first_setup.Plan("" if kind == "scenario" else kind, japanese=japanese, writer=kind == "scenario")

    def make(self, config, *kinds):
        """作成の処理を動かし、失敗の文を返す。作れたら空。"""
        places = []
        for kind in kinds:
            name, key, _ = self.KINDS.get(kind, ("translator", "MOVIEMAKER_TRANSLATOR", ""))
            places.append((key, str(self.hub_file(STORES[name], SimpleNamespace(path="")))))
        worker, folder = self.root / "reader.py", self.root / "work"
        worker.write_text(f"PLACES = {places!r}\n" + self.READER, encoding="utf-8")
        folder.mkdir(exist_ok=True)
        try:
            ai_movie.run_process([sys.executable, str(worker)], folder, lambda: None, lambda *_: None, config)
        except (RuntimeError, ValueError) as exc:
            return str(exc)
        return ""

    def forget(self):
        """次の場合のために、置き場を空にする。"""
        import shutil
        from moviemaker import model_repair
        shutil.rmtree(self.hub, ignore_errors=True)
        model_repair._seen.clear()
        self.fetched.clear()

    def test_the_next_try_after_a_broken_file_offers_it_and_then_works(self):
        for kind, (name, _, small) in self.KINDS.items():
            weights = next(item.path for item in STORES[name]._FILES if item.path.endswith(".safetensors"))
            for shared in (True, False)[kind in self.ALONE:]:
                for broken in (small, weights):
                    with self.subTest(kind=kind, shared=shared, broken=broken):
                        self.forget()
                        if shared:
                            self.hub_model(STORES[name], name.encode())
                            path = self.hub_file(STORES[name], SimpleNamespace(path=broken))
                        else:
                            self.fetch(name)
                            path = STORES[name].snapshot_root() / broken
                        self.assertEqual(self.make(self.config(kind), kind), "")
                        path.write_bytes(b"#" * len(name))
                        self.assertEqual(self.plan(kind).items, [])
                        text = self.make(self.config(kind), kind)
                        self.assertIn(path.name, text)
                        self.assertIn("もう一度同じ操作をすると", text)
                        plan = self.plan(kind)
                        self.assertEqual([item.size for item in plan.items], [len(name)])
                        self.set_up(plan)
                        self.assertEqual(self.fetched, [(name, broken)])
                        self.assertEqual(self.make(self.config(kind), kind), "")
                        self.assertEqual(self.plan(kind).items, [])

    def test_a_small_file_that_was_never_fetched_is_not_missing(self):
        """作成の処理は、使わない設定のファイルを取らない。無いだけで、28 GB の取得の窓を出さない。"""
        for kind in ("wan", "wan22", "vace", "ltx"):
            with self.subTest(kind):
                self.forget()
                self.hub_model(STORES[kind], kind.encode())
                self.hub_file(STORES[kind], SimpleNamespace(path="tokenizer/tokenizer_config.json")).unlink()
                self.assertEqual(self.plan(kind).items, [])

    def test_a_translator_without_a_model_profile_is_fetched_again_through_the_window(self):
        """印の無い作り方（AI 作画、短編、動画編集）でも、黙って 220 MB を取り直さない。"""
        for broken in ("vocab.json", "onnx/decoder_model_fp16.onnx"):
            with self.subTest(broken):
                self.forget()
                self.fetch("wan", "translator")
                (translator_model_store.snapshot_root() / broken).write_bytes(b"#" * len("translator"))
                config = self.config("wan", "猫が歩く")
                self.assertEqual(self.plan("wan", japanese=True).items, [])
                text = self.make(config, "wan", "translator")
                self.assertIn(Path(broken).name, text)
                self.assertIn("もう一度同じ操作をすると", text)
                self.set_up(self.plan("wan", japanese=True))
                self.assertEqual(self.fetched, [("translator", broken)])
                self.assertEqual(self.make(config, "wan", "translator"), "")

    def test_a_shared_translator_is_fetched_again_through_the_window(self):
        """作成の処理が自分で取った翻訳モデルは、重みと語彙が、別の置き場にある。"""
        name, module = "Helsinki-NLP/opus-mt-ja-en", translator_model_store
        self.pin(patch.object(module, "_VOCAB", module._FILES[2:]))
        self.pin(patch.object(module, "_SHARED_VOCAB", module._FILES[2:]))
        vocab = SimpleNamespace(REPOSITORY=name, REVISION=generate_ai.HUB_REVISIONS[name], _FILES=module._VOCAB)
        config = self.config("wan", "猫が歩く")
        for owner, item in ((vocab, module._VOCAB[0]), (module, module._FILES[1])):
            with self.subTest(item.path):
                self.forget()
                self.fetch("wan")
                self.hub_model(vocab, b"translator")
                self.hub_model(SimpleNamespace(REPOSITORY=module.REPOSITORY, REVISION=module.REVISION, _FILES=module._FILES[:2]),
                               b"translator")
                self.assertEqual(self.plan("wan", japanese=True).items, [])
                self.hub_file(owner, item).write_bytes(b"#" * len("translator"))
                self.assertIn("もう一度同じ操作をすると", self.fail_to_load(config))
                self.set_up(self.plan("wan", japanese=True))
                self.assertEqual(self.fetched, [("translator", item.path)])  # もう一方の置き場の物も、取り直さずに使う
                self.assertEqual(self.make(config, "wan", "translator"), "")

    # 読み込む部品が、同じ大きさのまま壊れたファイルで実際に出す失敗（tokenizers 0.22、transformers 4.56、sentencepiece 0.2）
    REAL = {"tokenizer/tokenizer.json": "Exception('expected value at line 1 column 1')",
            "tokenizer.json": "Exception('stream did not contain valid UTF-8')",
            "tokenizer/spiece.model": "AttributeError(\"'bool' object has no attribute '__module__'\")",
            "source.spm": "RuntimeError('INTERNAL: src/sentencepiece_processor.cc(109) [model_proto->ParseFromArray(...)] ')"}

    def make_for_real(self, config, *kinds, broken):
        """作成の処理の終わり方（generate_ai の、失敗を知らせる所）を、本物の失敗で通す。"""
        reader = self.READER
        head, _, _ = reader.partition("    print(")
        self.READER = head + (f"    sys.path.insert(0, {str(Path(generate_ai.__file__).parent)!r})\n"
                              "    import generate_ai\n"
                              f"    failure = {self.REAL[broken]}\n"
                              "    generate_ai.tell_unreachable(failure)\n"
                              "    generate_ai.tell_broken(failure)\n"
                              "    generate_ai.stage('エラー', generate_ai.friendly_error(failure) or str(failure))\n"
                              "    sys.exit(1)\n")
        try:
            return self.make(config, *kinds)
        finally:
            self.READER = reader

    def test_a_broken_tokenizer_recovers_with_the_words_the_parts_really_use(self):
        for kind, broken in (("wan", "tokenizer/tokenizer.json"), ("wan22", "tokenizer/tokenizer.json"),
                             ("vace", "tokenizer/tokenizer.json"), ("vace_cpu", "tokenizer/tokenizer.json"),
                             ("ltx", "tokenizer/spiece.model"), ("scenario", "tokenizer.json")):
            for shared in (True, False):
                with self.subTest(kind=kind, shared=shared):
                    self.forget()
                    name = self.KINDS[kind][0]
                    if shared:
                        self.hub_model(STORES[name], name.encode())
                        path = self.hub_file(STORES[name], SimpleNamespace(path=broken))
                    else:
                        self.fetch(name)
                        path = STORES[name].snapshot_root() / broken
                    path.write_bytes(b"#" * len(name))
                    text = self.make_for_real(self.config(kind), kind, broken=broken)
                    self.assertIn(path.name, text)
                    self.assertIn("もう一度同じ操作をすると", text)
                    self.set_up(self.plan(kind))
                    self.assertEqual(self.fetched, [(name, broken)])
                    self.assertEqual(self.make_for_real(self.config(kind), kind, broken=broken), "")

    def test_a_worker_that_dies_without_a_word_is_checked_too(self):
        """ディスクの傷んだ所を読むと、理由を書く間もなく落ちることがある。"""
        self.fetch("fine")
        weights = fine_model_store.snapshot_root() / fine_model_store._FILES[-1].path
        weights.write_bytes(b"####")
        self.assertLessEqual({0xC0000005, 0xC0000006, -11 & 0xFFFFFFFF}, ai_movie._CRASHED)
        with patch.object(ai_movie, "_CRASHED", {1}):  # 落ちたときの終了コードは OS で違うので、代わりの値で通す
            text = self.fail_to_load({"engine": "fine", "prompt": "a cat"}, "import sys\nsys.stdin.readline()\nsys.exit(1)\n")
        self.assertIn(weights.name, text)

    def shared_translator(self):
        """作成の処理が自分で取った翻訳モデル。重みと語彙は、別の置き場にある。語彙の置き場を返す。"""
        module, name = translator_model_store, "Helsinki-NLP/opus-mt-ja-en"
        if len({item.size for item in module._SHARED_VOCAB}) > 1:
            self.pin(patch.object(module, "_SHARED_VOCAB", module._FILES[2:]))
        self.hub_model(SimpleNamespace(REPOSITORY=module.REPOSITORY, REVISION=module.REVISION, _FILES=module._FILES[:2]), b"translator")
        vocab = SimpleNamespace(REPOSITORY=name, REVISION=generate_ai.HUB_REVISIONS[name], _FILES=module._SHARED_VOCAB)
        self.hub_model(vocab, b"translator")
        return vocab

    def test_a_whole_shared_translator_is_used_when_the_own_one_is_not_whole(self):
        """アプリの置き場の翻訳モデルが途中まででも壊れていても、共有の物がそろっていれば、窓も出さずに作れる。"""
        for half in (True, False):
            with self.subTest(half=half):
                self.forget()
                self.fetch("wan", "translator")
                self.shared_translator()
                own = translator_model_store.snapshot_root()
                if half:
                    (own / "onnx/decoder_model_fp16.onnx").unlink()
                else:
                    (own / "vocab.json").write_bytes(b"#" * len("translator"))
                for _ in range(2):
                    self.assertEqual(self.plan("wan", japanese=True).items, [])
                    self.assertEqual(self.make(self.config("wan", "猫が歩く"), "wan", "translator"), "")
                self.assertEqual(self.fetched, [])

    def test_the_old_smaller_translator_is_only_the_last_choice(self):
        """前の版が取得した量子化版は語を取り違えやすいので、量子化なしの物がどこかにそろっていれば、そちらを使う。"""
        module = translator_model_store
        self.pin(patch.object(module, "_LEGACY_FILES", tuple(
            dataclasses.replace(item, path=item.path.replace(".onnx", "_quantized.onnx")) for item in module._FILES)))
        own = module.snapshot_root()
        for item in module._LEGACY_FILES:
            (own / item.path).parent.mkdir(parents=True, exist_ok=True)
            (own / item.path).write_bytes(b"translator")
        self.assertEqual(module.find(), own)  # ほかに無ければ、取り直さずに使える
        self.shared_translator()
        self.assertEqual(module.find(), "")
        env = {}
        module.configure_worker(self.config("wan", "猫が歩く"), env)
        self.assertNotIn("MOVIEMAKER_TRANSLATOR", env)
        self.fetch("translator")
        self.assertEqual(module.find(), own)

    def test_a_shared_translator_repaired_by_its_owner_is_used_again(self):
        self.fetch("wan")
        vocab = self.shared_translator()
        broken = self.hub_file(vocab, vocab._FILES[0])
        broken.write_bytes(b"#" * len("translator"))
        self.assertIn("source.spm", self.fail_to_load(self.config("wan", "猫が歩く")))
        self.assertTrue(translator_model_store.snapshot_root().is_dir())  # 使える残りだけがある
        self.assertEqual([item.size for item in self.plan("wan", japanese=True).items], [len("translator")])
        broken.write_bytes(b"translator")
        os.utime(broken, (1, 1))
        for _ in range(2):
            self.assertEqual(self.plan("wan", japanese=True).items, [])
            self.assertEqual(self.make(self.config("wan", "猫が歩く"), "wan", "translator"), "")

    def test_the_vocabulary_of_the_other_publisher_is_counted_and_checked_as_it_is(self):
        """共有の置き場の vocab.json は、配布元が違い、大きさも書き方も違う。アプリの置き場には混ぜない。"""
        self.assertNotEqual(translator_model_store._SHARED_VOCAB[-1].size, translator_model_store._VOCAB[-1].size)
        other = dataclasses.replace(translator_model_store._SHARED_VOCAB[-1], size=5, sha256=hashlib.sha256(b"other").hexdigest())
        self.pin(patch.object(translator_model_store, "_SHARED_VOCAB", (*translator_model_store._FILES[2:4], other)))
        self.fetch("wan")
        module = translator_model_store
        self.hub_model(SimpleNamespace(REPOSITORY=module.REPOSITORY, REVISION=module.REVISION, _FILES=module._FILES[:2]), b"translator")
        name = "Helsinki-NLP/opus-mt-ja-en"
        vocab = SimpleNamespace(REPOSITORY=name, REVISION=generate_ai.HUB_REVISIONS[name], _FILES=module._SHARED_VOCAB)
        self.hub_model(vocab, b"translator")
        self.assertFalse(first_setup.translator_ready())
        self.hub_file(vocab, other).write_bytes(b"other")
        self.assertEqual(self.plan("wan", japanese=True).items, [])
        self.hub_file(vocab, other).write_bytes(b"#####")
        self.assertIn("vocab.json", self.fail_to_load(self.config("wan", "猫が歩く")))
        self.set_up(self.plan("wan", japanese=True))
        self.assertEqual(self.fetched, [("translator", "vocab.json")])
        self.assertEqual(self.make(self.config("wan", "猫が歩く"), "wan", "translator"), "")

    def test_a_translator_left_beside_the_video_model_is_the_same_for_both_sides(self):
        """前の保存先に残る翻訳モデルを、窓も作成の処理も同じに数える。壊れていたら、次は窓で取得する。"""
        old = self.root / "old"
        video = wan21_model_store.download(confirmed_revision=wan21_model_store.REVISION, cache=old)
        pack = translator_model_store.download(confirmed_revision=translator_model_store.REVISION, cache=old)
        request = Request("猫が歩く", None, 1, 8, "a.mp4", engine="wan", model_path=str(video), model_profile="wan21-diffusers")
        config = {**self.config("wan", "猫が歩く"), "model_path": str(video), "model_profile": "wan21-diffusers"}
        self.fetched.clear()
        self.assertEqual(getting_started.request_plan(request).items, [])
        self.assertEqual(self.make(config, "wan", "translator"), "")
        (pack / "vocab.json").write_bytes(b"#" * len("translator"))
        self.assertIn("もう一度同じ操作をすると", self.make(config, "wan", "translator"))
        self.set_up(getting_started.request_plan(request))
        self.assertEqual(self.fetched, [("translator", "vocab.json")])
        self.assertEqual(self.make(config, "wan", "translator"), "")

    def test_a_folder_of_ones_own_also_recovers_from_a_broken_shared_translator(self):
        """自分で選んだフォルダーで作る人にも、壊れた翻訳モデルの分だけは、窓で取得できるようにする。"""
        vocab = self.shared_translator()
        own = self.root / "mine"
        own.mkdir()
        config = {**self.config("wan", "猫が歩く"), "model_path": str(own)}
        request = Request("猫が歩く", None, 1, 8, "a.mp4", engine="wan", model_path=str(own))
        self.assertEqual(getting_started.request_plan(request).items, [])
        self.hub_file(vocab, vocab._FILES[0]).write_bytes(b"#" * len("translator"))
        self.assertIn("もう一度同じ操作をすると", self.fail_to_load(config))
        self.set_up(getting_started.request_plan(request))
        self.assertEqual(self.fetched, [("translator", "source.spm")])
        self.assertEqual(self.make(config, "translator"), "")

    def test_a_config_that_stops_the_check_before_the_start_is_fetched_again_too(self):
        """設定のファイルが壊れると、作成の処理を始める前の確かめで止まる。そこでも、取り直せる形にする。"""
        self.fetch("wan")
        config = self.config("wan")
        broken = wan21_model_store.snapshot_root() / "transformer/config.json"
        broken.write_bytes(b"###")
        with patch("moviemaker.local_video.identify", side_effect=ValueError("読めません")):
            text = self.make(config, "wan")
        self.assertIn("もう一度同じ操作をすると", text)
        self.set_up(self.plan("wan"))
        self.assertEqual(self.fetched, [("wan", "transformer/config.json")])
        self.assertEqual(self.make(self.config("wan"), "wan"), "")

    def test_a_model_selected_in_an_earlier_place_says_to_select_it_again(self):
        """いまの保存先と違う所の物は、窓で取得しても使われない。できない案内をせず、何度でも同じ直し方を出す。"""
        old = self.root / "old"
        root = wan21_model_store.download(confirmed_revision=wan21_model_store.REVISION, cache=old)
        broken = root / wan21_model_store._FILES[-1].path
        broken.write_bytes(b"###")
        config = {**self.config("wan"), "model_path": str(root), "model_profile": "wan21-diffusers"}
        for _ in range(3):
            text = self.make(config, "wan")
            self.assertIn(broken.name, text)
            self.assertIn("「モデル一覧…」", text)
            self.assertIn("「このモデルを使う」", text)
            self.assertNotIn("もう一度同じ操作をすると", text)
        self.assertEqual(broken.read_bytes(), b"###")
        # 案内した操作（モデル一覧で取得して、選び直す）で直る
        self.fetched.clear()
        self.fetch_from_the_list(wan21_model_store)
        self.assertEqual(self.make(self.config("wan"), "wan"), "")

    def fetch_from_the_list(self, module):
        module.download(confirmed_revision=module.REVISION, cache=self.hub)
        self.assertEqual(module.verified_root(self.hub), module.snapshot_root())

    def test_a_place_set_by_an_environment_variable_says_to_clear_it(self):
        for kind, (name, key, small) in self.KINDS.items():
            for hub in (False, True)[:2 - (kind in self.ALONE)]:
                with self.subTest(kind=kind, hub=hub):
                    self.forget()
                    module = STORES[name]
                    elsewhere = self.root / f"other-{kind}-{hub}"
                    if hub:
                        root = elsewhere / ("models--" + module.REPOSITORY.replace("/", "--")) / "snapshots" / module.REVISION
                        for item in module._FILES:
                            (root / item.path).parent.mkdir(parents=True, exist_ok=True)
                            (root / item.path).write_bytes(name.encode())
                    else:
                        root = module.download(confirmed_revision=module.REVISION, cache=elsewhere)
                    (root / small).write_bytes(b"#" * len(name))
                    with patch.dict(os.environ, {key: str(root)}):
                        for _ in range(2):
                            text = self.make(self.config(kind), kind)
                            self.assertIn(Path(small).name, text)
                            self.assertIn(f"環境変数 {key}", text)
                            self.assertNotIn("もう一度同じ操作をすると", text)
                        self.assertEqual(self.plan(kind).items, [])
                    self.set_up(self.plan(kind))  # 消したあとは、足りない分を窓で取得する
                    self.assertEqual(self.make(self.config(kind), kind), "")

    def test_an_environment_variable_for_the_current_place_recovers_through_the_window(self):
        for kind, (name, key, small) in self.KINDS.items():
            with self.subTest(kind):
                self.forget()
                self.fetch(name)
                root = STORES[name].snapshot_root()
                with patch.dict(os.environ, {key: str(root)}):
                    self.assertEqual(self.plan(kind).items, [])
                    (root / small).write_bytes(b"#" * len(name))
                    self.assertIn("もう一度同じ操作をすると", self.make(self.config(kind), kind))
                    self.set_up(self.plan(kind))
                    self.assertEqual(self.fetched, [(name, small)])
                    self.assertEqual(self.make(self.config(kind), kind), "")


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

    def test_the_terms_are_read_in_the_same_look_as_the_rest(self):
        """利用条件のあるモデルでも、大きさと空き容量を送らずに読める。条件の全文は、タグの字ではなく、押せるリンクで出す。"""
        self.pc(gpu=True)
        self.small()
        self.pin(patch.object(getting_started, "ai_state", return_value=("cpu", "")))
        with patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=100 * GB)), \
                patch.object(getting_started, "available_area", return_value=QRect(0, 0, 1920, 1040)):
            dialog = first_setup.FirstSetup(self.editor(), first_setup.Plan("h3"), work="作成", drawing=first_setup.Plan("turbo"))
            dialog.show()
            APP.processEvents()
            self.assertTrue(dialog.terms.isVisible() and dialog.consent.isVisible())
            self.assertFalse(dialog._scroll.verticalScrollBar().isVisible())
            shown = QTextDocumentFragment.fromHtml(dialog.terms.text()).toPlainText()
            self.assertIn("条件の全文を開く", shown)
            self.assertEqual(dialog.terms.textFormat(), Qt.TextFormat.RichText)
            dialog.reject()

    def test_low_screen_scrolls_and_keeps_the_buttons_in_sight(self):
        self.pc(gpu=True)
        editor = self.editor()
        area = QRect(0, 0, 911, 432)
        for size in (GB, 100 * GB):
            for plan in (first_setup.Plan(None), first_setup.Plan("wan", writer=True), first_setup.Plan("turbo")):
                with self.subTest(size=size, plan=plan.engine), patch.object(getting_started, "available_area", return_value=area), \
                        patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=size)):
                    dialog = first_setup.FirstSetup(editor, plan, work="作成")
                    dialog.show()
                    APP.processEvents()
                    self.assertLessEqual(dialog.height(), area.height() - getting_started.FRAME_HEIGHT)
                    short = [label.text()[:20] for label in dialog.findChildren(QLabel) if label.isVisible()
                             and label.height() < (label.heightForWidth(label.width()) if label.wordWrap() else label.sizeHint().height())]
                    self.assertEqual(short, [])
                    for button in (dialog.later_button, dialog.start_button):
                        self.assertEqual(button.visibleRegion().boundingRect(), button.rect())
                    bar = dialog._scroll.verticalScrollBar()
                    self.assertTrue(bar.isVisible())
                    bar.setValue(bar.maximum())
                    APP.processEvents()
                    last = dialog.facts.warning if size == GB else dialog.facts.links
                    self.assertEqual(last.visibleRegion().boundingRect(), last.rect())  # いちばん下の文まで読める
                    dialog.reject()


class SpaceWarningTest(Case):
    """空き容量が足りないことが、低い画面でも、開いたときから見えること。"""

    def test_the_shortage_is_in_sight_without_scrolling(self):
        self.pc(gpu=True)
        editor = self.editor()
        with patch.object(getting_started, "available_area", return_value=QRect(0, 0, 911, 472)), \
                patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=GB)):
            for plan in (first_setup.Plan(None), first_setup.Plan("wan", writer=True)):
                dialog = first_setup.FirstSetup(editor, plan, work="作成")
                dialog.show()
                APP.processEvents()
                warning = dialog.facts.warning
                self.assertEqual(dialog._scroll.verticalScrollBar().value(), 0)
                self.assertIn("足りません", warning.text())
                self.assertEqual(warning.visibleRegion().boundingRect(), warning.rect())
                self.assertGreaterEqual(warning.height(), warning.heightForWidth(warning.width()))
                before = warning.text()
                self.assertEqual(dialog.start_button.text(), first_setup.CHECK_SPACE)
                dialog.start_button.click()
                APP.processEvents()
                self.assertNotEqual(warning.text(), before)  # 押したことと、変わらなかったことが分かる
                self.assertIn("調べ直しましたが、まだ足りません", warning.text())
                self.assertEqual(warning.visibleRegion().boundingRect(), warning.rect())
                with patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=100 * GB)):
                    dialog.start_button.click()
                    APP.processEvents()
                    self.assertFalse(warning.isVisible())
                    self.assertEqual(dialog.start_button.text(), "まとめて準備して作る")
                dialog.reject()


class FetchedBeforeTest(Case):
    """作成の処理が、前に Hugging Face の置き場へ取得した物を、取り直させないこと。"""

    def test_every_model_in_the_shared_place_is_used(self):
        self.pc(gpu=True)
        self.pin(patch.object(getting_started, "ai_state", return_value=("gpu", "")))
        self.pin(patch.object(first_setup, "translator_ready", return_value=True))
        for engine, name in (("wan", "wan21_model_store"), ("wan22", "wan22_model_store"), ("vace", "vace_model_store"),
                             ("ltx", "ltx_model_store")):
            module = importlib.import_module(f"moviemaker.{name}")
            files = tuple(dataclasses.replace(item, size=5) for item in module._FILES)
            # 作成の処理が取らない設定のファイルがある
            weights = [item for item in files if item.path.endswith(".safetensors")]
            with self.subTest(engine), patch.object(module, "_FILES", files):
                self.assertTrue(first_setup.Plan(engine).items)
                root = (first_setup.hub_folder() / ("models--" + module.REPOSITORY.replace("/", "--"))
                        / "snapshots" / module.REVISION)
                for item in weights:
                    (root / item.path).parent.mkdir(parents=True, exist_ok=True)
                    (root / item.path).write_bytes(b"12345")
                self.assertEqual(first_setup.Plan(engine).items, [])
                (root / weights[-1].path).write_bytes(b"1")  # 途中までの物は、数えない
                self.assertTrue(first_setup.Plan(engine).items)


class LostDuringSetupTest(RecoverCase):
    def test_runtime_and_model_are_repaired_together_before_generation(self):
        self.pc(gpu=True)
        self.fetch('wan14')
        root = wan_a14b_model_store.snapshot_root()
        common = set(wan_a14b_model_store._FULL_FILES)
        artifact = next(item for item in wan_a14b_model_store._FILES if item in common)
        (root / artifact.path).unlink()
        self.assertTrue(getting_started.needs_setup())
        req = Request('a cat', None, 1, 8, 'a.mp4', engine='wan14', model_path=str(root), model_profile='wan22-a14b')
        editor = self.editor()
        editor.start_instruction(req)
        dialog = editor._setup_offer
        self.assertTrue(dialog.plan.setup)
        self.assertEqual(dialog.plan.engine, 'wan14')
        self.assertEqual([item.profile is not None for item in dialog.plan.items], [False, True])
        self.assertEqual(dialog.plan.items[1].profile.snapshot_root(first_setup.hub_folder()), root)
        self.assertFalse(self.job.called)
        self.assertEqual(self.fetched, [])
        dialog.consent.setChecked(True)
        dialog.start_button.click()
        self.until(lambda: self.job.called)
        got = self.job.call_args.args[0]
        self.assertEqual((got.engine, got.model_path, got.model_profile), ('wan14', str(root), 'wan22-a14b'))
        self.assertEqual(self.fetched, [('wan14', artifact.path)])
        self.assertEqual(ai_movie.managed_python()[1], 'gpu')
        self.assertTrue((root / artifact.path).is_file())
        from moviemaker import local_video
        with patch.object(local_video, 'identify', return_value='wan14'):
            env = {}
            local_video.configure(dict(engine=got.engine, model_path=got.model_path, model_profile=got.model_profile), env)
            self.assertEqual(env[local_video.ENV_KEYS['wan14']], str(root.resolve()))

    def test_complete_and_custom_paths_are_not_repaired(self):
        self.pc(gpu=True)
        self.fetch('wan14')
        root = wan_a14b_model_store.snapshot_root()
        req = Request('a cat', None, 1, 8, 'a.mp4', engine='wan14', model_path=str(root), model_profile='wan22-a14b')
        plan = getting_started.request_plan(req)
        self.assertTrue(plan.setup)
        self.assertEqual([item.profile is not None for item in plan.items], [False])
        manual = Request('a cat', None, 1, 8, 'a.mp4', engine='wan14', model_path=str(self.root / 'custom'))
        plan = getting_started.request_plan(manual)
        self.assertTrue(plan.setup)
        self.assertEqual([item.profile is not None for item in plan.items], [False])

    def test_online_h3_does_not_add_local_download(self):
        # User-selected online route. A previously registered official local path
        # is absent; the online plan must not request its huge local files.
        profile = first_setup.model_download_view.h3_profile()
        root = profile.snapshot_root(first_setup.hub_folder())
        self.assertFalse(root.exists())
        with patch.object(first_setup.minimax_cloud, 'quality', return_value='standard'), patch.object(getting_started, 'ai_state', return_value=('gpu', '')):
            plan = first_setup.Plan('h3', japanese=False, model_path=str(root))
            self.assertTrue(plan.online())
            self.assertEqual(plan.items, [])
            plan.add_lost('h3', str(root))
            self.assertEqual(plan.items, [])
            self.assertEqual(self.fetched, [])

    def test_no_setup_no_runtime_does_not_offer_model(self):
        with patch.object(getting_started, 'ai_state', return_value=('', '')), patch.object(getting_started, 'needs_setup', return_value=False), patch.object(getting_started, 'needs_gpu_setup', return_value=False):
            plan = first_setup.Plan('wan14', japanese=False, model_path=str(self.root / 'missing'))
            with patch.object(first_setup.model_download_view, 'wan_a14b_profile', side_effect=AssertionError('model requested')):
                plan.add_lost('wan14', str(self.root / 'missing'))
            self.assertEqual(plan.items, [])

if __name__ == "__main__":
    unittest.main()
