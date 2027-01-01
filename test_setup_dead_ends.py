"""「AI の準備」のまわりで、始めたあとに行き止まりにならないこと。"""
import os
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from html import unescape
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPointF, QProcess, QRect, QSettings, Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox, QPushButton

APP = QApplication.instance() or QApplication(["mm"])

from moviemaker import ai_movie, chat, first_setup, getting_started, video_preflight  # noqa: E402
from moviemaker import wan21_model_store  # noqa: E402
from moviemaker.desktop import Editor  # noqa: E402
from moviemaker.instruction import Request  # noqa: E402
from moviemaker.motion_plan import MotionPlan  # noqa: E402
from moviemaker.story import ENGINES, Shot  # noqa: E402
from moviemaker.story_view import StoryView  # noqa: E402
from moviemaker.studio import Studio  # noqa: E402

TEXT = "夕暮れの海岸に白い波が打ち寄せる 4秒"
DRAWING = "文章から動画 / AI 作画"
GB = 10 ** 9


class Case(unittest.TestCase):
    """AI の準備、GPU、取得済みのモデルの有無を、動かす PC に任せずに決める。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.pin(patch.dict(os.environ))
        for name in ("MOVIEMAKER_VIDEO_MODE", "MOVIEMAKER_AI_PYTHON", "MOVIEMAKER_WAN", "ATELIER_HOME"):
            os.environ.pop(name, None)
        os.environ["LLM_HOME"] = str(self.root / "models")
        os.environ["LOCALAPPDATA"] = str(self.root / "local")

    def pin(self, fixed):
        value = fixed.start()
        self.addCleanup(fixed.stop)
        return value

    def pc(self, kind="", needs_setup=False, no_gpu=False):
        self.state = self.pin(patch.object(getting_started, "ai_state", return_value=(kind, "")))
        self.needs = self.pin(patch.object(getting_started, "needs_setup", return_value=needs_setup))
        self.no_gpu = self.pin(patch.object(video_preflight, "nvidia_absent", return_value=no_gpu))
        self.offer = self.pin(patch.object(getting_started, "offer_setup"))
        self.job = self.pin(patch("moviemaker.desktop.InstructionJob"))
        self.models = [self.pin(patch.object(first_setup, name, return_value=True))
                       for name in ("model_ready", "translator_ready", "writer_ready")]

    def editor(self):
        editor = Editor(QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(editor.deleteLater)
        return editor

    def choose(self, editor, engine):
        editor.video_mode.setCurrentIndex(editor.video_mode.findData(engine))

    def send(self, editor, text=TEXT):
        editor.chat.input.setPlainText(text)
        editor.chat.send()
        return editor.conversation.entries[-1]["content"]

    def request(self, engine="wan", **more):
        return Request("猫が歩く", None, 1, 8, str(self.root / "a.mp4"), engine=engine, **more)


class BlockedGpuTest(Case):
    """NVIDIA の GPU はあるが、AI を動かす部品が対応しない世代か、ドライバーが古い PC。"""

    def test_what_to_do_matches_why_the_gpu_cannot_be_used(self):
        for kind, needs in (("cpu", False), ("", True)):
            for cause, told, untold in (("gpu_model", "この GPU の世代は", "やり直して"),
                                        ("old_driver", "ドライバーを最新にして", "GeForce では")):
                with self.subTest(kind=kind, cause=cause):
                    self.pc(kind, needs_setup=needs)
                    self.no_gpu.side_effect = AssertionError("画面のスレッドで、もう一度聞いています")
                    self.pin(patch.object(video_preflight, "known_blocked", return_value=cause))
                    text = getting_started.video_model_blocked()
                    self.assertIn(told, text)
                    self.assertNotIn(untold, text)
                    self.assertIn("選んだ動画モデルは使えません", text)
                    self.assertNotIn("もう一度試して", text)

    def test_a_ready_gpu_is_not_asked_about(self):
        self.pc("gpu")
        known = self.pin(patch.object(video_preflight, "known_blocked", return_value="old_driver"))
        self.assertEqual(getting_started.video_model_blocked(), "")
        known.assert_not_called()


class NoGpuTest(Case):
    """NVIDIA の GPU が無い PC で、動画モデルを選んで始めたとき（B-056）。"""

    def test_chat_tells_before_the_setup_and_the_text_can_be_sent_again(self):
        self.pc(needs_setup=True, no_gpu=True)
        editor = self.editor()
        self.choose(editor, "wan")
        reply = self.send(editor)
        self.offer.assert_not_called()
        self.job.assert_not_called()
        self.assertIn("この PC", reply)
        self.assertIn("NVIDIA の GPU", reply)
        self.assertIn(DRAWING, reply)
        self.assertEqual(editor.chat.input.toPlainText(), TEXT)
        self.assertTrue(editor.video_mode.isEnabled())
        # 案内のとおりに選び直すと、準備を聞く所へ進む
        self.choose(editor, "turbo")
        editor.chat.send()
        self.offer.assert_called_once()

    def test_every_video_model_is_told_with_a_cpu_environment(self):
        self.pc("cpu")
        editor = self.editor()
        for engine in ("wan", "wan22", "vace", "ltx"):
            with self.subTest(engine):
                editor.start_instruction(self.request(engine), from_chat=True)
                self.job.assert_not_called()
                self.assertIn(DRAWING, editor.conversation.entries[-1]["content"])
        for engine in ("turbo", "portrait"):
            with self.subTest(engine):
                editor.start_instruction(self.request(engine), from_chat=True)
                editor._instruction_job = None
        self.assertEqual(self.job.call_count, 2)

    def test_instruction_tab_tells_beside_the_choice(self):
        self.pc("cpu")
        editor = self.editor()
        editor._show_editor_tab(0)
        editor.start_tab_instruction(self.request())
        self.job.assert_not_called()
        self.assertEqual(editor.edit_tabs.currentIndex(), 0)
        self.assertIn("AI 作画", editor.instructions.explanation.text())

    def test_gpu_or_unknown_pc_goes_on_as_before(self):
        self.pc(needs_setup=True, no_gpu=False)
        editor = self.editor()
        editor.start_instruction(self.request(model_path="x"))
        self.offer.assert_called_once()
        self.needs.return_value = False
        for kind in ("gpu", ""):
            with self.subTest(kind):
                self.state.return_value = (kind, "")
                self.job.reset_mock()
                editor.start_instruction(self.request(model_path="x"))
                self.job.assert_called_once()
                editor._instruction_job = None

    def test_way_that_needs_a_gpu_does_not_promise_to_continue(self):
        """GPU があっても準備が CPU 用で終わることがある。GPU の要る作り方では、作れない場合があると先に伝える。"""
        self.pc(needs_setup=True)
        for gpu in (True, False):
            with self.subTest(gpu=gpu):
                dialog = first_setup.FirstSetup(None, first_setup.Plan(), work="作成", gpu=gpu)
                self.assertEqual("作らずにお知らせします" in dialog.lead.text(), gpu)

    def test_story_tells_before_the_setup(self):
        self.pc(needs_setup=True, no_gpu=True)
        view = StoryView(self.editor())
        self.addCleanup(lambda: (setattr(view, "saved", view.snapshot()), view.reject()))
        view.brief.setPlainText("港を船が進む")
        view.set_rows([Shot("港を船が進む")], refresh=False)
        view.reference = str(Path(self.enterContext(tempfile.TemporaryDirectory())) / "資料.png")
        Path(view.reference).write_bytes(b"png")
        for name, engine, start in (("render", "wan", view.start_render), ("render", "vace", view.start_render),
                                    ("auto", "wan", lambda: view.plan(True)), ("single_take", "vace", view.single_take)):
            with self.subTest(name, engine=engine), patch.object(view, "run") as run, \
                    patch.object(view, "choose_path", return_value=None) as where:
                view.engine.setCurrentText(ENGINES[engine])
                view.status.setText("")
                start()
                run.assert_not_called()
                where.assert_not_called()
                self.assertIn("NVIDIA の GPU", view.status.text())
                # 1 場面の置き換えは、資料絵から動かせる生成モデルでだけ使える
                self.assertIn(ENGINES["vace_cpu" if name == "single_take" else "turbo"], view.status.text())
        view.engine.setCurrentText(ENGINES["vace_cpu"])
        view.single_take()
        self.assertEqual(self.offer.call_count, 1)  # 案内のとおりに替えると、先へ進む
        self.offer.reset_mock()
        view.wan_idle()
        self.assertIn("表情・待機", view.status.text())
        self.offer.assert_not_called()
        # GPU を使わない作り方は、今までどおり準備を聞く
        for engine in ("turbo", "vace_cpu"):
            view.engine.setCurrentText(ENGINES[engine])
            view.start_render()
        view.plan()
        self.assertEqual(self.offer.call_count, 3)


    def test_refused_text_is_not_said_to_be_made(self):
        self.pc(needs_setup=True, no_gpu=True)
        editor = self.editor()
        editor.last_video = str(self.root / "前.mp4")
        self.choose(editor, "wan")
        reply = self.send(editor, "字幕を読む猫が走る 4秒")
        self.job.assert_not_called()
        self.assertIn("NVIDIA の GPU", reply)
        self.assertNotIn("新しい動画として作ります", "".join(e["content"] for e in editor.conversation.entries))


class WaitingAnswerTest(Case):
    """AI の準備を聞く窓に答えるまでの、チャットの返事と、窓の重なり。"""
    def test_nothing_is_said_to_be_made_before_the_answer(self):
        self.pc(needs_setup=True)
        editor = self.editor()
        editor.last_video = str(self.root / "前.mp4")
        self.choose(editor, "wan")
        self.send(editor, "字幕を読む猫が走る 4秒")
        self.job.assert_not_called()
        self.assertNotIn("新しい動画として作ります", "".join(e["content"] for e in editor.conversation.entries))

    def test_the_way_to_edit_is_told_when_the_making_starts(self):
        self.pc(needs_setup=True)
        editor = self.editor()
        editor.last_video = str(self.root / "前.mp4")
        self.choose(editor, "turbo")
        self.send(editor, "字幕を読む猫が走る 4秒")
        self.needs.return_value = False
        self.offer.call_args.args[1]()  # 準備が済んだ
        self.job.assert_called_once()
        told = [e["content"] for e in editor.conversation.entries]
        self.assertEqual(sum("新しい動画として作ります" in text for text in told), 1)

    def test_question_comes_in_front_of_the_story_chat(self):
        self.pc(needs_setup=True)
        editor = self.editor()
        order = []

        def asks(dialog, raw):
            box = QMessageBox(dialog)
            box.open()
            return "AI の準備がまだです。"

        def shown(dialog):
            QApplication.processEvents()
            for box in dialog.findChildren(QMessageBox):
                box.close()
        editor.last_video = str(self.root / "前.mp4")
        Path(editor.last_video).write_bytes(b"")
        Path(editor.last_video).with_suffix(".motion.json").write_text("{}", encoding="utf-8")
        editor.last_illustration = str(self.root / "絵.png")
        with patch("moviemaker.chat.story_command", asks), \
                patch.object(StoryView, "exec", shown), \
                patch.object(StoryView, "open_chat", lambda view: order.append("チャット")), \
                patch.object(QMessageBox, "raise_", lambda box: order.append("準備を聞く窓")):
            self.send(editor, "右を見て微笑む")
        self.assertEqual(order, ["チャット", "準備を聞く窓"])


class NvidiaAbsentTest(unittest.TestCase):
    def absent(self, tool, **run):
        with patch.object(video_preflight, "_driver_tool", return_value=tool), \
                patch.object(video_preflight.shutil, "which", return_value=None), \
                patch.object(video_preflight.subprocess, "run", **run):
            return video_preflight.nvidia_absent()

    def test_only_a_clear_answer_counts_as_no_gpu(self):
        self.assertTrue(self.absent(None))
        self.assertTrue(self.absent("smi", return_value=SimpleNamespace(returncode=9)))
        self.assertFalse(self.absent("smi", return_value=SimpleNamespace(returncode=0)))
        # 答えが遅い PC や、起動できなかったときは、GPU が無いと決めない
        self.assertFalse(self.absent("smi", side_effect=subprocess.TimeoutExpired("smi", 3)))
        self.assertFalse(self.absent("smi", side_effect=PermissionError()))


class WanDownloadTest(Case):
    """Wan 2.1 を取得していないときに、取得量と空き容量を伝えてから始める（B-110）。"""

    def hub(self, *whole):
        """ワーカーが Hub から取得したときと同じ場所に、ファイルを置く。whole の物だけ、大きさをそろえる。"""
        root = (self.root / "models" / "huggingface" / "models--Wan-AI--Wan2.1-T2V-1.3B-Diffusers"
                / "snapshots" / wan21_model_store.REVISION)
        for item in wan21_model_store._FILES:
            path = root / item.path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"0" * (item.size if item.path in whole else 1))

    def small(self):
        files = [wan21_model_store._Artifact(f.path, min(f.size, 2_000_000), f.sha256) for f in wan21_model_store._FILES]
        self.pin(patch.object(wan21_model_store, "_FILES", files))

    def pc(self, *args, **more):
        """「Wan 2.1 だけが無い PC」。取得済みかは、本物の見方で決める。"""
        ready = first_setup.model_ready
        super().pc(*args, **more)
        self.models[0].side_effect = ready
        self.offer.side_effect = self.real_offer

    real_offer = staticmethod(getting_started.offer_setup)

    def free(self, size):
        return self.pin(patch.object(getting_started.shutil, "disk_usage", return_value=SimpleNamespace(free=size)))

    def ask(self, editor, start):
        start()
        box = editor._setup_offer
        self.assertIsInstance(box, first_setup.FirstSetup)
        return box, "\n".join(label.text() for label in box.findChildren(QLabel)).replace("\u200b", "")

    def click(self, box, title):
        next(b for b in box.findChildren(QPushButton) if b.text() == title).click()
        APP.processEvents()

    def test_both_entries_tell_the_size_and_the_free_space_first(self):
        self.pc("gpu")
        self.free(100 * GB)
        editor = self.editor()
        for name, start in (("指示", lambda: editor.start_tab_instruction(self.request())),
                            ("チャット", lambda: self.send(editor))):
            with self.subTest(name):
                self.job.reset_mock()
                self.choose(editor, "wan")
                box, text = self.ask(editor, start)
                self.job.assert_not_called()
                self.assertIn("28.9 GB", text)
                self.assertIn("100.0 GB", text)
                self.assertIn(str(self.root / "models" / "huggingface"), text)
                with patch.object(first_setup.FirstSetup, "_next",
                                  lambda dialog: (setattr(dialog, "outcome", "ok"), dialog.accept())):  # 取得が済んだ
                    self.click(box, "取得して作る")
                self.job.assert_called_once()
                editor._instruction_job = None

    def test_declining_keeps_the_text_and_names_another_way(self):
        self.pc("gpu")
        self.free(100 * GB)
        editor = self.editor()
        self.choose(editor, "wan")
        box, _ = self.ask(editor, lambda: self.send(editor))
        self.click(box, "あとで")
        self.job.assert_not_called()
        self.assertEqual(editor.chat.input.toPlainText(), TEXT)
        self.assertIn(DRAWING, editor.conversation.entries[-1]["content"])

    def test_not_enough_space_does_not_start(self):
        self.pc("gpu")
        self.free(10 * GB)
        editor = self.editor()
        self.choose(editor, "wan")
        box, text = self.ask(editor, lambda: self.send(editor))
        self.assertIn("28.9 GB", text)
        self.assertIn("10.0 GB", text)
        self.assertIn("空き容量が 18.9 GB 足りません", text)
        self.click(box, first_setup.CHECK_SPACE)  # 足りないままでは、始めるボタンが出ない
        self.assertFalse(box.running())
        self.click(box, "あとで")
        self.job.assert_not_called()
        self.assertEqual(editor.chat.input.toPlainText(), TEXT)

    def test_unreadable_free_space_still_tells_the_size(self):
        self.pc("gpu")
        self.pin(patch.object(getting_started.shutil, "disk_usage", side_effect=OSError()))
        editor = self.editor()
        _, text = self.ask(editor, lambda: editor.start_instruction(self.request()))
        self.assertIn("28.9 GB", text)
        self.assertNotIn("None", text)

    def test_nothing_is_asked_when_no_download_follows(self):
        self.pc("gpu")
        self.free(100 * GB)
        self.small()
        editor = self.editor()
        def starts(request):
            self.job.reset_mock()
            editor.start_instruction(request)
            editor._instruction_job = None
            return self.job.called
        self.assertTrue(starts(self.request(model_path="x")))          # 取得済みか、自分で選んだフォルダー
        with patch.dict(os.environ, {"MOVIEMAKER_WAN": "/manual"}):
            self.assertTrue(starts(self.request()))
        self.hub()
        self.assertIsNotNone(getting_started.wan_download())           # 大きさの違うファイルは、取得済みと数えない
        self.hub(*(item.path for item in wan21_model_store._FILES))    # 前に作成したときに取得した物
        self.assertIsNone(getting_started.wan_download())
        self.assertTrue(starts(self.request()))

    def test_only_the_missing_part_is_counted(self):
        self.small()
        self.free(100 * GB)
        self.hub()
        whole = getting_started.wan_download().needed
        item = next(f for f in wan21_model_store._FILES if f.path.startswith("vae/diffusion"))
        self.hub(item.path)
        self.assertEqual(getting_started.wan_download().needed, whole - item.size)

    def test_instruction_tab_states_the_size_when_chosen(self):
        self.pc("gpu")
        form = self.editor().instructions
        form.engine.setCurrentIndex(form.engine.findData("wan"))
        self.assertIn("28.9 GB", form.explanation.text())


class ConsultTest(Case):
    """「相談」も、準備がまだなら、その場で準備を聞く（B-038）。"""

    def panel(self):
        session = chat.Conversation(QSettings(str(self.root / "chat.ini"), QSettings.Format.IniFormat))
        panel = chat.Chat(session, lambda text: "", lambda: "場面")
        self.addCleanup(panel.deleteLater)
        return panel

    def test_consult_offers_the_setup_and_continues(self):
        self.pc(needs_setup=True)
        panel = self.panel()
        ended = []
        panel.setup_ended.connect(ended.append)
        panel.input.setPlainText("字幕を考えて")
        with patch.object(panel.session, "ask") as ask:
            panel.consult()
            ask.assert_not_called()
            parent, proceed, declined = self.offer.call_args.args
            self.assertIs(parent, panel.window())
            kwargs = dict(self.offer.call_args.kwargs)
            plan = kwargs.pop("plan")
            self.assertEqual(kwargs, {"work": "相談", "again": "「相談」"})
            self.assertTrue(plan.setup and plan.writer)  # 相談のモデルも、同じ窓の合計に入れる
            proceed()
            ask.assert_called_once_with("場面")
            self.assertEqual(ended, [True])
            self.assertEqual([m["content"] for m in panel.session.entries], ["字幕を考えて"])
            declined(getting_started.SETUP_LATER.replace("作成", "相談"))
        self.assertEqual(ended, [True, False])
        reply = panel.session.entries[-1]["content"]
        self.assertIn("相談", reply)
        self.assertNotIn("作成", reply)
        self.assertNotIn("ヘルプメニュー", reply)  # 編集画面と短編のチャットには無い
        self.assertEqual(panel.input.toPlainText(), "字幕を考えて")

    def test_consult_starts_at_once_when_ready(self):
        self.pc("cpu")
        panel = self.panel()
        panel.input.setPlainText("字幕を考えて")
        with patch.object(panel.session, "ask") as ask:
            panel.consult()
        ask.assert_called_once_with("場面")
        self.offer.assert_not_called()

    def test_editor_keeps_the_way_to_the_setup(self):
        self.pc(needs_setup=True)
        editor = self.editor()
        editor.chat.input.setPlainText("字幕を考えて")
        editor.chat.consult()
        self.offer.call_args.args[2](getting_started.SETUP_LATER)
        self.assertFalse(editor.setup_button.isHidden())
        self.needs.return_value = False
        with patch.object(editor.conversation, "ask"):
            self.offer.call_args.args[1]()
        self.assertTrue(editor.setup_button.isHidden())

    def test_words_in_the_setup_window_match_the_work(self):
        told, shown = [], []
        self.pin(patch.object(getting_started, "needs_setup", return_value=True))
        # 動かす PC の空きが少なくても、ボタンの名前が変わらないようにする
        self.pin(patch.object(first_setup.shutil, "disk_usage", return_value=SimpleNamespace(free=500 * 1024 ** 3)))
        with patch.object(first_setup, "make_setup", return_value=None):  # 始めても、すぐに止まる
            for title in ("あとで", "まとめて準備して相談する"):
                dialog = getting_started.offer_setup(None, lambda: None, told.append, work="相談")
                shown.append(dialog.lead.text())
                self.assertIn("続けて相談を始めます", shown[-1])
                next(b for b in dialog.findChildren(QPushButton) if b.text() == title).click()
                APP.processEvents()
                if title != "あとで":  # 「あとで」は、もう閉じている
                    dialog.reject()
        self.assertEqual(len(told), 2)
        for text in told:
            self.assertNotIn("作成", text)
            self.assertIn("相談", text)
        for text in shown:
            self.assertNotIn("動画を作ります", text)


class StoryChatIdleTest(Case):
    """短編のチャットからの待機も、準備がまだなら、作り始める前に準備を聞く（B-038）。"""

    def view(self):
        editor = self.editor()
        view = StoryView(editor)
        self.addCleanup(lambda: (setattr(view, "saved", view.snapshot()), view.reject()))
        view.reference = str(self.root / "a.png")
        Path(view.reference).write_bytes(b"x")
        view.last_idle = self.root / "待機.mp4"
        return editor, view

    def test_another_take_offers_the_setup_and_continues(self):
        self.pc(needs_setup=True)
        editor, view = self.view()
        plan = MagicMock(seconds=4)
        with patch("moviemaker.motion_plan.MotionPlan.load"), patch.object(chat, "acting", return_value=plan), \
                patch.object(chat, "describe", return_value="左を見る"), patch.object(view, "run") as run:
            editor.conversation.post(chat.story_command(view, "左を見る"))
            self.offer.assert_called_once()
            run.assert_not_called()
            _, proceed, declined = self.offer.call_args.args
            declined(getting_started.SETUP_LATER)
            self.assertIn("作成していません", editor.conversation.entries[-1]["content"])
            self.needs.return_value = False
            proceed()
            run.assert_called_once()
            self.assertIn("別案を生成中", editor.conversation.entries[-1]["content"])
            self.assertEqual(chat.story_command(view, "左を見る"), "別案を生成中  左を見る")

    def test_another_take_moves_with_another_seed(self):
        """B-229: 編集画面の別案も、前と同じ間合いで動かさない。"""
        from moviemaker.motion_plan import MotionPlan
        self.pc()
        _, view = self.view()
        plan = MotionPlan(sha256(b"x").hexdigest(), (1, 1, 9, 1), 1, True, 4, seed=5)
        plan.save(self.root / "待機.motion.json")
        made = []
        with patch.object(view, "run", lambda work, done: work(MagicMock())), \
                patch.object(MotionPlan, "render", lambda plan, *_: made.append(plan.seed)):
            for _ in range(2):
                chat.story_command(view, "右を見る")
        self.assertEqual(len({5, *made}), 3, made)

    def test_declined_idle_is_answered_in_the_chat(self):
        self.pc(needs_setup=True)
        editor, view = self.view()
        view.last_idle = None
        editor.conversation.post(chat.story_command(view, "待機"))
        self.assertIn("出ている窓", editor.conversation.entries[-1]["content"])
        self.offer.call_args.args[2](getting_started.SETUP_LATER)
        self.assertEqual(editor.conversation.entries[-1]["content"], view.status.text())
        self.assertIn("作成していません", view.status.text())


class IdleWindowTest(Case):
    """立ち絵の待機は、短編の欄やチャットの窓を重ねずに、1 つの窓で進める。"""

    def setUp(self):
        super().setUp()
        self.pc()
        self.window = self.editor()
        self.art = self.root / "立ち絵.png"
        picture = QPixmap(600, 900)
        picture.fill(Qt.GlobalColor.white)
        picture.save(str(self.art))
        self.question = self.pin(patch.object(QMessageBox, "question"))
        self.addCleanup(lambda: [w.close() for w in APP.topLevelWidgets() if isinstance(w, QDialog) and w.isVisible()])

    def idle_movie(self):
        movie = self.root / "待機.mp4"
        movie.write_bytes(b"")
        MotionPlan(sha256(self.art.read_bytes()).hexdigest(), (230, 250, 370, 250), 0, False, 4).save(
            movie.with_suffix(".motion.json"))
        self.window.last_video, self.window.last_illustration = str(movie), str(self.art)
        self.choose(self.window, "portrait")
        return movie

    def test_a_change_to_an_idle_movie_opens_one_window(self):
        self.idle_movie()
        seen = []
        left = [w for w in APP.topLevelWidgets() if w.isVisible()]  # 同じプロセスで先に動いた試験が残した窓は数えない

        def shown(dialog):
            dialog.show()
            APP.processEvents()
            seen.append(([w for w in APP.topLevelWidgets() if isinstance(w, QDialog) and w.isVisible() and w not in left],
                         dialog.form.isVisible(), dialog.isAncestorOf(dialog.chat_panel), dialog.chat_panel.isVisible()))
            self.assertIs(seen[0][0][0], dialog)
            dialog.reject()
            self.assertFalse(dialog.isVisible())
        with patch.object(StoryView, "run") as run, patch.object(StoryView, "exec", shown):
            self.send(self.window, "もっと左を見て")
        run.assert_called_once()
        self.assertEqual((len(seen), len(seen[0][0]), *seen[0][1:]), (1, 1, False, True, True))
        self.question.assert_not_called()  # 短編を作っていないのに、脚本を保存するかを聞かない

    def test_a_lost_picture_is_told_without_opening_a_window(self):
        self.idle_movie()
        self.window.last_illustration = str(self.root / "移した絵.png")
        with patch.object(StoryView, "exec") as shown:
            told = self.send(self.window, "もっと左を見て")
        shown.assert_not_called()
        self.assertIn("資料絵を開けない", told)
        self.assertIn(f"「{self.window.art_button.text()}」", told)  # 案内の名前は、いま見えているボタンの名前と同じにする
        self.assertNotIn("Errno", told)

    def idle_view(self, reference="", movie=None):
        view = StoryView(self.window)
        self.addCleanup(view.deleteLater)
        view.set_reference(str(reference))
        view.only_idle, view.last_idle = True, movie
        view.show()
        view.open_chat()
        return view

    def buttons(self, view):
        return {b.text(): b for b in view.findChildren(QPushButton) if b.isVisible() and b.isEnabled()}

    def test_a_scene_asked_in_the_idle_window_is_shown_and_kept(self):
        view = self.idle_view(self.art, self.idle_movie())
        view.chat_panel.submit("字幕「おはよう」を入れて")
        told = self.window.conversation.entries[-1]["content"]
        self.assertIn("場面追加", told)
        self.assertNotIn("場面を選択", told)  # この窓には、選ぶ表が無い
        view.chat_panel.submit("場面追加 朝のあいさつ")
        self.assertTrue(view.isVisible() and view.table.isVisible())
        APP.processEvents()
        self.assertFalse(view.chat_window.isVisible())  # 場面の表に、チャットの窓を重ねない
        self.assertEqual([shot.action for shot in view.snapshot().shots], ["朝のあいさつ"])
        self.assertIn("1場面目", view.status.text())
        self.assertNotIn("資料絵を選ぶ", [n for n, b in self.buttons(view).items() if b is view.pick_button])
        self.question.return_value = QMessageBox.StandardButton.Cancel
        view.reject()
        self.question.assert_called_once()
        self.assertTrue(view.isVisible())
        self.question.return_value = QMessageBox.StandardButton.Discard
        view.reject()

    def test_a_scene_can_be_asked_before_the_first_idle_movie(self):
        view = self.idle_view(self.art)
        with patch.object(view, "portrait") as portrait:
            view.chat_panel.submit("場面追加 海辺を歩く")
            portrait.assert_not_called()
        self.assertTrue(view.table.isVisible())
        self.question.return_value = QMessageBox.StandardButton.Discard
        view.reject()

    def test_a_scene_asked_before_the_window_opens_starts_with_the_story(self):
        movie = self.idle_movie()
        view = StoryView(self.window)
        self.addCleanup(view.deleteLater)
        view.set_reference(str(self.art))
        view.only_idle, view.last_idle = True, movie
        chat.story_command(view, "場面追加 左を見る")
        view.show()
        self.assertTrue(view.table.isVisible())
        self.question.return_value = QMessageBox.StandardButton.Discard
        view.reject()

    def test_a_picture_that_cannot_be_read_can_be_replaced_on_the_spot(self):
        broken = self.root / "壊れた絵.png"
        broken.write_bytes(b"x")
        for lost in (self.root / "移した絵.png", broken):
            with self.subTest(lost.name):
                view = self.idle_view(lost)
                view.brief.setPlainText("微笑む")
                view.portrait()
                self.assertTrue(view.isVisible())
                self.assertIn("「資料絵を選ぶ」", view.status.text())
                asked = []
                with patch("moviemaker.story_view.QFileDialog.getOpenFileName", return_value=(str(self.art), "")), \
                        patch.object(QDialog, "exec", lambda dialog: asked.append(dialog.windowTitle()) or 0):
                    self.buttons(view)["資料絵を選ぶ"].click()
                self.assertEqual(view.reference, str(self.art))
                self.assertEqual(len(asked), 1)  # 送り直さなくても、目の位置を決める窓へ進む

    def test_a_picture_lost_while_the_idle_window_is_open_names_its_own_button(self):
        view = self.idle_view(self.root / "移した絵.png", self.idle_movie())
        view.chat_panel.submit("右を見て")
        self.assertIn("「資料絵を選ぶ」", self.window.conversation.entries[-1]["content"])
        self.assertIn("資料絵を選ぶ", self.buttons(view))
        with patch("moviemaker.story_view.QFileDialog.getOpenFileName", return_value=("", "")), \
                patch.object(view, "portrait") as portrait:
            view.pick_button.click()  # 選ばずに閉じたら、何も始めない
        portrait.assert_not_called()
        self.assertTrue(view.isVisible())
        view.reject()

    def test_a_made_movie_is_kept_when_another_picture_is_given_up(self):
        view = self.idle_view(self.art)
        movie = self.root / "作った.mp4"
        with patch("moviemaker.story_view.Playback") as playback:
            playback.return_value.review.return_value = 3
            view.review_idle(movie, "右を見る", 4, QPixmap())
        view.set_reference(str(self.root / "ほかの絵.png"))
        view.reject()
        self.assertEqual((view.last_idle, view.reference), (movie, str(self.art)))

    def test_giving_up_the_picture_closes_the_window(self):
        late = []
        timer = QTimer(singleShot=True, interval=5000)
        timer.timeout.connect(lambda: [late.append(w) or w.reject() for w in APP.topLevelWidgets()
                                       if isinstance(w, StoryView) and w.isVisible()])
        timer.start()
        with patch.object(StoryView, "choose_reference"):
            self.window.open_idle()
        timer.stop()
        self.assertEqual(late, [])
        self.question.assert_not_called()
        self.assertIn("作っていません", self.window.statusBar().currentMessage())

    def test_declining_the_setup_closes_the_window_and_is_told_in_the_chat(self):
        self.needs.return_value = True
        view = StoryView(self.window)
        self.addCleanup(view.deleteLater)
        view.only_idle = True
        view.show()
        view.portrait()
        self.offer.call_args.args[2](getting_started.SETUP_LATER)
        self.assertFalse(view.isVisible())
        self.assertIn("作成していません", self.window.conversation.entries[-1]["content"])

    def test_a_movie_added_to_the_scenes_brings_the_story_back(self):
        view = StoryView(self.window)
        self.addCleanup(view.deleteLater)
        view.only_idle = True
        view.show()
        self.assertFalse(view.form.isVisible())
        with patch("moviemaker.story_view.Playback") as playback, patch.object(view, "refresh_boards"):
            playback.return_value.review.return_value = 1
            view.review_idle(self.root / "待機.mp4", "右を見る", 4, QPixmap())
        self.assertTrue(view.form.isVisible())
        self.assertEqual(len(view.snapshot().shots), 1)
        view.open_chat()
        self.assertTrue(view.chat_window.isWindow() and view.chat_window.isVisible())
        self.assertTrue(view.geometry().contains(view.chat_window.geometry()))  # 画面の端ではなく、短編の画面の上に出る
        QTest.keyClick(view.chat_window, Qt.Key.Key_Escape)
        self.assertFalse(view.chat_window.isVisible())
        self.question.return_value = QMessageBox.StandardButton.Discard
        view.reject()
        self.question.assert_called_once()  # 足した場面は、確かめずに捨てない

    def test_the_status_follows_the_last_scene_asked(self):
        view = StoryView(self.window)
        self.addCleanup(view.deleteLater)
        view.only_idle = True
        view.show()
        chat.story_command(view, "場面追加 朝のあいさつ")
        self.assertIn("「チャット」を押して", view.status.text())
        chat.story_command(view, "場面追加 夜")
        self.assertIn("2場面目を更新しました。", view.status.text())
        self.assertNotIn("「チャット」を押して", view.status.text())

    def test_the_eyes_are_kept_for_the_next_try(self):
        view = StoryView(self.window)
        self.addCleanup(view.deleteLater)
        view.set_reference(str(self.art))
        view.eyes = sha256(self.art.read_bytes()).hexdigest(), [QPointF(270, 200), QPointF(330, 200)]
        seen = []

        def asked(dialog):
            seen.append(next(b for b in dialog.findChildren(QPushButton) if "候補を作成" in b.text()).isEnabled())
            return 0
        with patch.object(QDialog, "exec", asked):
            view.portrait()
            view.eyes = "ほかの絵", view.eyes[1]
            view.portrait()
        self.assertEqual(seen, [True, False])

    def test_the_window_picks_a_seed_and_keeps_the_one_in_the_opened_settings(self):
        """B-229: 新しく決めた動きには新しいシードを付け、「動作設定を開く」で開いた設定は、その数字のまま作り直す。"""
        from PySide6.QtWidgets import QFileDialog
        from moviemaker.motion_plan import MotionPlan
        view = StoryView(self.window)
        self.addCleanup(view.deleteLater)
        view.set_reference(str(self.art))
        digest = sha256(self.art.read_bytes()).hexdigest()
        view.eyes = digest, [QPointF(270, 200), QPointF(330, 200)]
        with patch.object(QDialog, "exec", return_value=1):
            new = [view.portrait(plan_only=True).seed for _ in range(2)]
        self.assertTrue(all(type(seed) is int for seed in new), new)
        self.assertNotEqual(*new)
        saved = self.root / "前.motion.json"
        MotionPlan(digest, (270, 200, 330, 200), 1, True, 4, True, seed=5).save(saved)

        def opened(dialog):
            next(b for b in dialog.findChildren(QPushButton) if "動作設定を開く" in b.text()).click()
            return 1
        with patch.object(QDialog, "exec", opened), patch.object(QFileDialog, "getOpenFileName", return_value=(str(saved), "")):
            self.assertEqual(view.portrait(plan_only=True).seed, 5)


class SmallScreenTest(Case):
    """1366 × 768 の画面から、タスクバーを除いた広さ。"""

    def setUp(self):
        super().setUp()
        self.pc()
        self.view = StoryView(self.editor())
        self.addCleanup(self.view.deleteLater)
        self.pin(patch.object(getting_started, "available_area", return_value=QRect(0, 0, 1366, 720)))
        self.limit = 720 - getting_started.FRAME_HEIGHT

    def test_the_story_window_fits(self):
        self.view.show()
        APP.processEvents()
        self.assertLessEqual(self.view.height(), self.limit)
        for part in (self.view.export_button, self.view.status):
            self.assertTrue(self.view.rect().contains(QRect(part.mapTo(self.view, part.rect().topLeft()), part.size())))
        self.view.close()

    def test_the_idle_settings_fit(self):
        art = self.root / "立ち絵.png"
        picture = QPixmap(600, 900)
        picture.fill(Qt.GlobalColor.white)
        picture.save(str(art))
        self.view.set_reference(str(art))
        heights = []
        getting_started.available_area.return_value = QRect(0, 0, 1366, 2000)
        with patch.object(QDialog, "exec", lambda dialog: heights.append(dialog.sizeHint().height()) or 0):
            self.view.portrait()
            # 文字の高さは PC ごとに違うので、絵を縮めずに要る高さから 60 だけ足りない画面にする
            getting_started.available_area.return_value = QRect(0, 0, 1366, heights[0] + getting_started.FRAME_HEIGHT - 60)
            self.view.portrait()
        self.assertLessEqual(heights[1], heights[0] - 60)


    def test_the_editing_window_fits(self):
        editor = self.editor()
        small = Studio(editor._settings, editor)
        self.addCleanup(small.deleteLater)
        # 文字の高さは PC ごとに違う。部品が要る高さより低くはならないので、入る広さの画面で比べる
        small.show()
        APP.processEvents()
        self.assertLessEqual(small.height(), max(self.limit, small.minimumHeight()))
        small.close()
        getting_started.available_area.return_value = QRect(0, 0, 1920, 1040)
        large = Studio(editor._settings, editor)
        self.addCleanup(large.deleteLater)
        self.assertEqual((large.width(), large.height()), (1130, 770))


class StoryRetryTest(Case):
    """短編を止めたあとと失敗したあとに、次にすることと、できた動画の場所が分かる。"""

    def setUp(self):
        super().setUp()
        self.pc()
        self.view = StoryView(self.editor())
        self.addCleanup(self.view.deleteLater)
        self.view.brief.setPlainText("雨の駅で猫と出会う")
        self.view.set_rows((Shot("猫が歩く"), Shot("猫が座る")), refresh=False)
        self.view.path = self.root / "短編.story.json"
        self.pin(patch.object(self.view, "save", return_value=True))

    def finished(self):
        while self.view.job:
            APP.processEvents()
        return self.view.status.text()

    def test_a_failure_names_the_scene_and_the_next_step(self):
        def fails(story, folder, check, progress, *_):
            progress("場面 2 / 2")
            raise RuntimeError("GPU のメモリーが足りません。")
        with patch("moviemaker.story_view.produce", fails):
            self.view.start_render()
            told = self.finished()
        for part in ("場面 2 / 2 で止まりました", "GPU のメモリーが足りません。", "「全場面を書き出す」で、続きから"):
            self.assertIn(part, told)

    def test_a_stop_tells_the_button_that_starts_again(self):
        def stopped(*_args, **_options):
            raise InterruptedError("作成を中止しました。")
        with patch("moviemaker.story_view.produce", stopped), patch("moviemaker.story_view.write_plan", stopped):
            self.view.start_render()
            self.assertIn("「全場面を書き出す」", self.finished())
            self.view.start_render(True)
            self.assertIn("「この場面を生成」", self.finished())
            self.view.set_rows((), refresh=False)
            self.view.plan()
            told = self.finished()
        self.assertIn("「AI で脚本を作成」", told)
        self.assertNotIn("場面", told)  # 場面はまだ 1 つも無い

    def test_the_folder_of_the_finished_movie_opens(self):
        folder = self.root / "A & B #1"
        folder.mkdir()
        movie = folder / "作品-01.mp4"
        with patch("moviemaker.story_view.produce", return_value=movie), \
                patch("moviemaker.story_view.QDesktopServices.openUrl") as opened:
            self.view.start_render()
            told = self.finished()
            self.view.status.linkActivated.emit(unescape(told.split('href="')[1].split('"')[0]))
        self.assertEqual(Path(opened.call_args.args[0].toLocalFile()), folder)
        self.view.table.item(0, 2).setText("行こう")  # 変えて、戻す
        self.assertNotIn("href", self.view.status.text())
        self.view.table.item(0, 2).setText("")
        self.assertEqual((self.view.status.text(), self.view.status.textFormat()), (told, Qt.TextFormat.RichText))
        self.view.refresh_boards(self.view.status.text())
        self.finished()
        self.view.status.setText(self.view.status.text())  # 同じ文を残し直しても、リンクのままにする
        self.assertEqual(self.view.status.textFormat(), Qt.TextFormat.RichText)
        self.view.status.setText("<b>名前.mp4")  # ほかの知らせの記号は、書式にしない
        self.assertEqual(self.view.status.textFormat(), Qt.TextFormat.PlainText)

    def test_the_reply_after_the_export_has_no_markup(self):
        folder = self.root / "作品 #1 & 日本語"
        folder.mkdir()
        movie = folder / "作品-01.mp4"
        with patch("moviemaker.story_view.produce", return_value=movie):
            self.view.start_render()
            self.finished()
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            told = chat.story_command(self.view, "脚本を作る")
        self.assertIn(str(movie), told)
        for mark in ("<a", "href", "&amp;", "保存先を開く"):
            self.assertNotIn(mark, told)


class MissingPythonTest(Case):
    """MOVIEMAKER_AI_PYTHON の場所に Python が無いとき（B-048）。"""

    def test_the_variable_and_the_place_are_named(self):
        missing = str(self.root / "無い" / "python.exe")
        os.environ["MOVIEMAKER_AI_PYTHON"] = missing
        with self.assertRaises(RuntimeError) as caught:
            ai_movie.ai_python()
        text = str(caught.exception)
        for part in ("MOVIEMAKER_AI_PYTHON", missing, "環境変数"):
            self.assertIn(part, text)
        self.assertEqual(getting_started.ai_state(), ("", text))  # 「はじめに」と同じ文

    def test_a_real_file_and_a_name_on_the_path_still_work(self):
        os.environ["MOVIEMAKER_AI_PYTHON"] = sys.executable
        self.assertEqual(ai_movie.ai_python(), sys.executable)
        tool = self.root / ("mm-python.exe" if os.name == "nt" else "mm-python")
        tool.write_bytes(b"")
        tool.chmod(0o755)
        os.environ["PATH"] = str(self.root) + os.pathsep + os.environ.get("PATH", "")
        os.environ["MOVIEMAKER_AI_PYTHON"] = "mm-python"
        self.assertEqual(ai_movie.ai_python(), "mm-python")

    def test_consult_and_edit_chat_name_the_variable(self):
        os.environ["MOVIEMAKER_AI_PYTHON"] = str(self.root / "python.exe")
        self.pin(patch.object(getting_started, "needs_setup", return_value=False))  # 指定した人には、準備を勧めない
        session = chat.Conversation(QSettings(str(self.root / "chat.ini"), QSettings.Format.IniFormat))
        panel = chat.Chat(session, lambda text: "", lambda: "場面")
        self.addCleanup(panel.deleteLater)
        panel.input.setPlainText("字幕を考えて")
        panel.consult()
        self.assertEqual(session.process.state(), QProcess.ProcessState.NotRunning)
        self.assertIn("MOVIEMAKER_AI_PYTHON", session.entries[-1]["content"])


if __name__ == "__main__":
    unittest.main()
