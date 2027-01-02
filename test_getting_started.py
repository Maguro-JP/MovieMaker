"""「はじめに」画面: 初回だけ出ること、各段のボタンが準備の画面につながること、AI 用の環境の見分け。"""
import contextlib
import os
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from moviemaker import ai_movie, first_setup, getting_started, gpu_setup, video_preflight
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
        for kind, blocked, model in (("gpu", "", "minimax-h3"), ("gpu", "使えません。", "wan22-a14b"), ("cpu", "", "fine-picture")):  # その PC で動く物から
            with self.subTest(kind):
                calls.clear()
                view.plan = mock.Mock(kind=kind)
                with mock.patch.object(view, "refresh_models"), mock.patch("moviemaker.minimax_h3.unusable_here", return_value=blocked), \
                        mock.patch.object(getting_started, "_gpu_fault", return_value=""):
                    view.model_button.click()
                    view.translator_button.click()
                self.assertEqual(calls, [model, "translator"])

    def test_recommended_model_is_in_catalog_and_preselected(self):
        from moviemaker.model_catalog_view import ModelCatalogView
        from PySide6.QtWidgets import QWidget
        parent = QWidget()
        view = ModelCatalogView(parent, select="minimax-h3")
        self.assertEqual(ENTRIES[view.entries.currentRow()].model_id, "minimax-h3")
        self.assertTrue(view.download.isEnabled())
        plain = ModelCatalogView(parent)
        self.assertTrue(plain.download.isEnabled())
        self.assertIn("アプリ内で取得できます", plain.entries.currentItem().text())

    def test_usage_names_the_mode_that_accepts_text_only(self):
        from moviemaker.desktop import Editor
        with tempfile.TemporaryDirectory() as root:
            editor = Editor(QSettings(str(Path(root) / "s.ini"), QSettings.Format.IniFormat))
            self.addCleanup(editor.deleteLater)
            label = editor.video_mode.itemText(editor.video_mode.findData("wan14"))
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
        self.assertIn("AI の準備", texts)
        self.assertTrue(any("NVIDIA の GPU が無い PC では" in t for t in texts))
        # いちばん目立つボタンは、全部をまとめて入れる 1 つだけ。1 つずつの取得は、その下に置く
        from PySide6.QtWidgets import QPushButton
        self.assertEqual([b for b in view.findChildren(QPushButton) if b.objectName() == "export"], [view.prepare_button])
        self.assertTrue(view.prepare_button.isDefault())

    def test_cpu_environment_says_video_models_need_a_gpu(self):
        with mock.patch.object(getting_started, "ai_state", return_value=("cpu", "準備済みです（CPU 用）。")), \
             mock.patch.object(getting_started, "gpu_unused_cause", return_value=""):
            view = getting_started.GettingStarted()
            self.assertIn(getting_started.CPU_MODEL_NOTE, view.model_status.text())
            view.refresh_models()
            self.assertIn(getting_started.CPU_MODEL_NOTE, view.model_status.text())
        with mock.patch.object(getting_started, "ai_state", return_value=("gpu", "準備済みです（GPU 用）。")):
            view = getting_started.GettingStarted()
            self.assertNotIn("CPU 用", view.model_status.text())

    def test_status_is_read_again_after_the_setup_screen_closes(self):
        state = [("", getting_started.NOT_READY)]
        with mock.patch.object(getting_started, "ai_state", side_effect=lambda: state[0]), \
             mock.patch.object(getting_started, "gpu_unused_cause", return_value=""), \
             mock.patch.object(gpu_setup, "GpuSetupDialog") as dialog:
            dialog.return_value.exec.side_effect = lambda: state.__setitem__(0, ("cpu", "準備済みです（CPU 用）。"))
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


class GuideLayoutTest(unittest.TestCase):
    """「はじめに」の文が、どの状態でも切れずに読めること。画面の低い PC では、スクロールして読めること。"""

    ALL_MODELS = "取得済み: " + "、".join(name for name, _ in getting_started.VIDEO_MODELS)
    TRANSLATOR = "取得済み: 日本語の指示をそのまま使えます。"
    # AI の準備の状態。準備の画面が作る環境の名前か、MOVIEMAKER_AI_PYTHON に指定する物
    AI_STATES = ("まだ", "gpu-1.4", "cpu-1.4", "GPU を使えない", "指定: CUDA 版", "指定: CPU 版", "指定: 無いファイル", "指定: PATH の上の名前")

    @classmethod
    def setUpClass(cls):
        from moviemaker.desktop import Editor
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        # アプリから開いたときと同じ見た目（文字の大きさ、ボタンの余白）で測るための親
        cls.editor = Editor(QSettings(str(Path(cls.temp.name) / "app.ini"), QSettings.Format.IniFormat))
        cls.addClassCleanup(cls.editor.deleteLater)

    @contextlib.contextmanager
    def pc(self, screen_height):
        """AI の準備がまだで、使える高さが screen_height の画面の PC。出るまでに作った物は、抜けるときに片付ける。"""
        from PySide6.QtCore import QRect
        self.root = Path(tempfile.mkdtemp(dir=self.temp.name))
        with contextlib.ExitStack() as self.stack:
            self.stack.enter_context(mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.root)}))
            os.environ.pop("MOVIEMAKER_AI_PYTHON", None)
            self.stack.enter_context(mock.patch.object(sys, "frozen", True, create=True))  # 配布版と同じ探し方にする
            self.stack.enter_context(mock.patch.object(getting_started, "available_area",
                                                       return_value=QRect(0, 0, 1366, screen_height)))
            yield

    def prepare(self, state, models=False, translator=False):
        """PC をその状態にする。モデルの取得済みは、画面に出る文だけを差し替える。"""
        if state.endswith("-1.4"):
            AiEnvironmentTest.env(self, state)
        elif state == "GPU を使えない":
            env = Path(AiEnvironmentTest.env(self, "cpu-1.4")).parent.parent
            (env / gpu_setup.GPU_UNUSED).write_text("dll", encoding="utf-8")  # いちばん長い案内の 1 つ
        elif state == "指定: 無いファイル":
            os.environ["MOVIEMAKER_AI_PYTHON"] = r"D:\tools\ai-env\Scripts\python.exe"
        elif state == "指定: PATH の上の名前":
            os.environ["MOVIEMAKER_AI_PYTHON"] = "python3"
        elif state.startswith("指定"):
            os.environ["MOVIEMAKER_AI_PYTHON"] = AiEnvironmentTest.custom(
                self, "windows", "'12.8'" if "CUDA" in state else "None")
        if models:
            self.stack.enter_context(
                mock.patch.object(getting_started, "video_model_status", return_value=self.ALL_MODELS))
        if translator:
            self.stack.enter_context(
                mock.patch.object(getting_started, "translator_status", return_value=self.TRANSLATOR))

    def open(self, parent=None):
        view = getting_started.GettingStarted(parent, cache=str(self.root / "hub"))
        self.stack.callback(view.deleteLater)
        view.show()
        return view

    def check(self, view, screen_height):
        """文が 1 つも切れていないこと、窓が画面に収まること、「閉じる」がいつも見えること。"""
        from PySide6.QtWidgets import QPushButton, QScrollArea
        APP.processEvents()
        cut = [(label.text()[:12], label.height(), label.heightForWidth(label.width()))
               for label in view.findChildren(QLabel)
               if label.wordWrap() and label.height() < label.heightForWidth(label.width())]
        self.assertEqual(cut, [])  # （文の頭, 今の高さ, 要る高さ）
        self.assertLessEqual(view.height() + getting_started.FRAME_HEIGHT, screen_height)
        scroll = view.findChild(QScrollArea)
        close = next(b for b in view.findChildren(QPushButton) if b.text() == "閉じる")
        self.assertFalse(scroll.isAncestorOf(close))  # スクロールしても動かない所に置く
        self.assertEqual(close.visibleRegion().boundingRect(), close.rect())
        return scroll.verticalScrollBar()

    def test_no_text_is_cut_in_any_state(self):
        for state in self.AI_STATES:
            for models in (False, True):
                for translator in (False, True):
                    for parent in (None, self.editor):
                        with self.subTest(state=state, models=models, translator=translator,
                                          app=parent is not None), self.pc(1040):
                            self.prepare(state, models, translator)
                            bar = self.check(self.open(parent), 1040)
                            self.assertFalse(bar.isVisible())  # 入り切るときは、スクロールバーを出さない

    def test_low_screen_scrolls_instead_of_cutting_or_leaving_the_screen(self):
        for state in self.AI_STATES:
            for parent in (None, self.editor):
                with self.subTest(state=state, app=parent is not None), self.pc(700):
                    self.prepare(state, models=True, translator=True)
                    view = self.open(parent)
                    bar = self.check(view, 700)
                    usage = next(l for l in view.findChildren(QLabel) if l.text() == getting_started.USAGE)
                    if usage.visibleRegion().boundingRect() != usage.rect():
                        self.assertTrue(bar.isVisible())  # 入り切らない分は、スクロールして読む
                        QTest.keyClick(view.focusWidget(), Qt.Key.Key_PageDown)  # キーボードでも動かせる
                        self.assertGreater(bar.value(), 0)
                        bar.setValue(bar.maximum())
                        APP.processEvents()
                        self.assertEqual(usage.visibleRegion().boundingRect(), usage.rect())

    def test_text_stays_readable_after_the_status_gets_longer(self):
        """準備やモデルの取得から戻って文が伸びたあとも、切れない。"""
        for screen_height in (1040, 700):
            for parent in (None, self.editor):
                with self.subTest(screen_height=screen_height, app=parent is not None), self.pc(screen_height):
                    view = self.open(parent)
                    self.check(view, screen_height)
                    self.prepare("cpu-1.4", models=True, translator=True)
                    with mock.patch.object(gpu_setup, "GpuSetupDialog"):
                        view.run_setup()
                    view.refresh_models()
                    self.assertIn("CPU 用", view.gpu_status.text())
                    self.assertIn(getting_started.CPU_MODEL_NOTE, view.model_status.text())
                    bar = self.check(view, screen_height)
                    if screen_height == 1040:
                        self.assertFalse(bar.isVisible())

    def test_long_place_name_wraps_instead_of_widening_the_page(self):
        """空白の無い長い語（場所の名前）が状態の文に入っても、横スクロールのバーを出さず、文も切らない。

        語の途中で折り返せないと、中身の全体が窓より広くなり、ほかの文とボタンが右へはみ出す。
        文字の幅は PC ごとに違うので、どの PC でも窓の幅に入らない長さ（600 文字の 1 語）で確かめる。
        """
        from PySide6.QtWidgets import QPushButton, QScrollArea
        place = "D:\\tools\\" + "a" * 600 + "\\Scripts\\python.exe"
        state = ("", f"MOVIEMAKER_AI_PYTHON に指定した Python が見つかりません（{place}）。")
        for screen_height in (1040, 594):
            for parent in (None, self.editor):
                for late in (False, True):
                    with self.subTest(screen_height=screen_height, app=parent is not None, late=late), \
                            self.pc(screen_height):
                        # 自分で Python を指定した PC の文なので、アプリの中の準備は勧めない
                        self.stack.enter_context(mock.patch.object(getting_started, "needs_setup", return_value=False))
                        if not late:
                            self.stack.enter_context(mock.patch.object(getting_started, "ai_state", return_value=state))
                        view = self.open(parent)
                        if late:  # 開いたあとで、準備の画面から戻って文が変わった場合
                            self.stack.enter_context(mock.patch.object(getting_started, "ai_state", return_value=state))
                            with mock.patch.object(gpu_setup, "GpuSetupDialog"):
                                view.run_setup()
                        self.check(view, screen_height)
                        self.assertIn(place, view.gpu_status.text())  # 文そのものは、変えない
                        scroll = view.findChild(QScrollArea)
                        self.assertEqual(scroll.horizontalScrollBar().maximum(), 0)
                        inside = scroll.viewport().width()
                        for widget in (*scroll.findChildren(QLabel), *scroll.findChildren(QPushButton)):
                            if widget.isHidden():  # 出していない文は、置き場所が決まっていない
                                continue
                            right = widget.mapTo(scroll.viewport(), widget.rect().topRight()).x()
                            self.assertLess(right, inside, widget.text()[:12])

    def test_ordinary_words_are_not_split(self):
        """短い語（環境変数の名前、普通の長さの場所）は、今までどおり語の切れ目で折り返す。"""
        self.assertEqual(getting_started.wrappable(getting_started.NOT_READY), getting_started.NOT_READY)
        text = "MOVIEMAKER_AI_PYTHON に指定した Python が見つかりません（python3）。"
        self.assertEqual(getting_started.wrappable(text), text)
        # 区切り（\ と /）の後ろでは折り返せる。区切りの間の普通の長さの名前は、割らない
        place = r"D:\tools\Programs\Python\Python312\envs\movie\Scripts\python.exe"
        marked = getting_started.wrappable(place)
        self.assertEqual(marked.replace("\u200b", ""), place)
        self.assertEqual(marked.split("\u200b"), ["D:\\", "tools\\", "Programs\\", "Python\\", "Python312\\", "envs\\",
                                                  "movie\\", "Scripts\\", "python.exe"])
        # 半角でない字（アクセントの付いた字など）が混ざった長い名前も、折り返せる
        name = "é" * 40
        self.assertEqual(getting_started.wrappable(name).replace("\u200b", ""), name)
        self.assertEqual(len(getting_started.wrappable(name).split("\u200b")), 40)
        # 日本語の字は、もともとどの字の間でも折り返せるので、印を入れない
        name = "とても長い名前のフォルダー" * 5
        self.assertEqual(getting_started.wrappable(name), name)

    def shrunk(self, view):
        """窓を、今の文が入り切らない高さまで縮めて、その高さを返す。

        文字の幅と高さは PC ごとに違い、Windows では、開いたときの高さに余りがある。余りがあると、文が伸びても
        窓を広げる必要が無く、広げ方を確かめられない。入り切らない所から始めれば、どの PC でも必ず広げることになる。
        """
        from PySide6.QtWidgets import QScrollArea
        APP.processEvents()
        view.resize(view.width(), view.height() // 2)
        APP.processEvents()
        self.assertTrue(view.findChild(QScrollArea).verticalScrollBar().isVisible())
        return view.height()

    def test_window_that_grows_after_it_is_shown_stays_on_the_screen(self):
        with self.pc(2000):
            view = self.open(self.editor)
            before = self.shrunk(view)
            view.move(view.x(), 2000 - before)  # 画面の下の端まで下げておく
            self.prepare("cpu-1.4")
            with mock.patch.object(gpu_setup, "GpuSetupDialog"):
                view.run_setup()
            self.check(view, 2000)
            self.assertGreater(view.height(), before)
            self.assertLessEqual(view.frameGeometry().bottom(), 1999)

    def test_window_grows_after_returning_from_the_model_list(self):
        """取得の画面から戻って、取得済みの文が伸びたときも、窓を広げる（スクロールしないと読めない形にしない）。"""
        for button in ("open_models", "open_translator"):
            with self.subTest(button=button), self.pc(2000):
                # 取得の画面で取得して戻ってきた。モデルが増えて、取得済みの文が 1 行に入らなくなった
                grown = "取得済み: " + "、".join(name for name, _ in getting_started.VIDEO_MODELS * 4)

                def fetched(*_model):
                    self.stack.enter_context(
                        mock.patch.object(getting_started, "video_model_status", return_value=grown))
                    self.stack.enter_context(
                        mock.patch.object(getting_started, "translator_status", return_value=self.TRANSLATOR))
                view = getting_started.GettingStarted(self.editor, cache=str(self.root / "hub"),
                                                      open_models=fetched, open_translator=fetched)
                self.stack.callback(view.deleteLater)
                view.show()
                self.assertTrue(view.translator_status.text().startswith("未取得"))
                before = self.shrunk(view)
                getattr(view, button)()
                self.assertEqual(view.model_status.text(), grown)
                self.assertEqual(view.translator_status.text(), self.TRANSLATOR)  # 翻訳モデルの文も、戻ったときに直す
                self.assertFalse(self.check(view, 2000).isVisible())
                self.assertGreater(view.height(), before)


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

    def test_a_gpu_that_could_not_be_used_is_told_with_what_to_do(self):
        """GPU はあるのに CPU 用へ切り替えた PC で、「GPU がある PC で使えます」とだけ伝えない。"""
        env = Path(self.env("cpu-1.4")).parent.parent
        for cause, told in (("refused", "ドライバーを最新に"), ("old_driver", "ドライバーを最新に"),
                            ("gpu_model", "GPU を替えたときは"), ("memory", "メモリーが足りず"),
                            ("ValueError: 新しい", "ValueError: 新しい")):
            with self.subTest(cause=cause), \
                    mock.patch.object(video_preflight, "known_blocked", return_value=""):
                (env / gpu_setup.GPU_UNUSED).write_text(cause, encoding="utf-8")
                kind, detail = getting_started.ai_state()
                self.assertEqual(kind, "cpu")
                for text in (detail, getting_started.video_model_blocked()):
                    self.assertIn("NVIDIA の GPU は見つかりましたが", text)
                    self.assertNotIn("GPU がある PC", text)
                self.assertIn(told, detail)
                self.assertIn("立ち絵の待機・AI 作画・相談が使えます", detail)
                view = getting_started.GettingStarted()
                self.assertEqual(view.gpu_status.text(), detail)
                self.assertIn(getting_started.GPU_UNUSED_NOTE, view.model_status.text())
                self.assertNotIn(getting_started.CPU_MODEL_NOTE, view.model_status.text())
        # 残した理由は、前に準備したときの GPU の物。替えた人が、断りの文だけを見ても、やり直せばよいと分かる
        (env / gpu_setup.GPU_UNUSED).write_text("gpu_model", encoding="utf-8")
        with mock.patch.object(video_preflight, "known_blocked", return_value=""):
            self.assertIn("GPU を替えたときは、「はじめに・使い方…」から「AI の準備」をやり直してください。", getting_started.video_model_blocked())
        with mock.patch.object(video_preflight, "known_blocked", return_value="gpu_model"):  # いまの GPU が使えない
            self.assertNotIn("やり直して", getting_started.video_model_blocked())
        # GPU 用の環境ができたら、CPU 用に残った理由は使わない
        self.env("gpu-1.4")
        self.assertEqual(getting_started.ai_state(), ("gpu", "準備済みです（GPU 用）。"))
        self.assertEqual(getting_started.gpu_unused_cause(), "")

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
        self.assertIn("まとめて準備する", str(caught.exception))
        self.assertIn("GPU が無い PC でも準備できます", str(caught.exception))

    def test_environment_whose_own_python_was_removed_is_not_ready(self):
        """前の版の準備は、PC の Python を使っていた。その Python が消えると、印があっても動かないので、準備を勧める。"""
        home = self.root / "日本 太郎" / "Python312"
        config = Path(self.env("gpu-1.4")).parent.parent / "pyvenv.cfg"
        config.write_text(f"home = {home}\nversion = 3.12.4\n", encoding="utf-8")
        with mock.patch.object(sys, "frozen", True, create=True):
            self.assertEqual(getting_started.ai_state(), ("", getting_started.NOT_READY))
            with mock.patch.object(gpu_setup, "available", return_value=True):
                self.assertTrue(getting_started.needs_setup())
            cpu = self.env("cpu-1.4")
            self.assertEqual(ai_movie.ai_python(), cpu)  # もう一方が使えるなら、そちらを使う
        home.mkdir(parents=True)  # アンインストールのあとに、フォルダーだけが残ることがある
        (home / "Lib").mkdir()
        self.assertEqual(getting_started.ai_state()[0], "cpu")
        (home / ("python.exe" if os.name == "nt" else "python3")).write_bytes(b"")
        self.assertEqual(getting_started.ai_state()[0], "gpu")

    def test_environment_whose_own_python_cannot_be_looked_at_stays_ready(self):
        """見に行けないだけ（権限、つながっていない共有フォルダー）のときは、消えたと言わない。"""
        home = self.root / "Python312"
        config = Path(self.env("gpu-1.4")).parent.parent / "pyvenv.cfg"
        config.write_text(f"home = {home}\n", encoding="utf-8")
        self.assertEqual(getting_started.ai_state()[0], "")
        unreachable = FileNotFoundError(2, "ネットワーク パスが見つかりません。")
        unreachable.winerror = 53
        real = os.stat
        for error in (PermissionError(13, "アクセスが拒否されました。"), unreachable, OSError(5, "I/O error")):
            def look(path, *args, **kwargs):
                if str(path).startswith(str(home)):
                    raise error
                return real(path, *args, **kwargs)
            with self.subTest(error=error), mock.patch.object(ai_movie.os, "stat", look):
                self.assertEqual(getting_started.ai_state()[0], "gpu")

    def test_environment_whose_settings_cannot_be_read_stays_ready(self):
        config = Path(self.env("gpu-1.4")).parent.parent / "pyvenv.cfg"
        for data in ("home = C:\\日本\n".encode("cp932"), b"", b"home =\n"):
            with self.subTest(data=data):
                config.write_bytes(data)
                self.assertEqual(getting_started.ai_state()[0], "gpu")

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
    """AI 用の環境が無いまま作成を頼まれたときの案内: 1 回聞く、準備する、窓が閉じて続きから作る。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # 空き容量も、動かす PC に任せない。足りない PC では、同意のボタンが「調べる」に替わる
        for fixed in (mock.patch("moviemaker.video_preflight.nvidia_absent", return_value=False),
                      mock.patch("moviemaker.video_preflight.gpu_blocked", return_value=""),
                      mock.patch("moviemaker.debuglog.write"),
                      mock.patch.object(first_setup.shutil, "disk_usage", return_value=mock.Mock(free=10 ** 11))):
            fixed.start()
            self.addCleanup(fixed.stop)

    def offer(self, click, result="ok", state=("gpu", "準備済みです（GPU 用）。"), **more):
        events = []

        class Setup:
            """準備の手順の代わり。決めた結果で、すぐに終わる。"""
            log, mode, fallback, cancelled = [], "gpu", False, False

            def run(self, *_reports):
                events.append("setup")
                return result

        now = [("", getting_started.NOT_READY)]
        with mock.patch.object(first_setup, "make_setup", Setup), \
             mock.patch.object(getting_started, "needs_setup", return_value=True), \
             mock.patch.object(getting_started, "ai_state", side_effect=lambda: now[0]):
            dialog = getting_started.offer_setup(None, lambda: events.append("proceed"), events.append, **more)
            self.assertEqual(events, [])  # 聞いただけでは、準備も作成も始めない
            self.informative = dialog.lead.text()
            now[0] = state
            next(b for b in dialog.findChildren(QPushButton) if b.text() == click).click()
            until = time.monotonic() + 10
            while dialog.running() and time.monotonic() < until:
                APP.processEvents()
            if dialog.isVisible():
                self.assertEqual(dialog.start_button.text(), first_setup.RESUME)
                dialog.reject()
        return events

    def test_accepting_runs_the_setup_and_then_proceeds(self):
        self.assertEqual(self.offer("まとめて準備して作る"), ["setup", "proceed"])

    def test_declining_says_why_nothing_was_made(self):
        self.assertEqual(self.offer("あとで"), [getting_started.SETUP_LATER])

    def test_unfinished_setup_does_not_proceed(self):
        self.assertEqual(self.offer("まとめて準備して作る", result="cancelled"), ["setup", self.UNFINISHED])

    def test_setup_that_left_nothing_usable_does_not_proceed(self):
        self.assertEqual(self.offer("まとめて準備して作る", state=("", getting_started.NOT_READY)),
                         ["setup", self.UNFINISHED])

    UNFINISHED = getting_started.SETUP_UNFINISHED + "\n止まった段: AI を動かす部品"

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

    def test_offer_says_that_the_work_continues_by_itself(self):
        self.assertEqual(self.offer("まとめて準備して作る"), ["setup", "proceed"])
        self.assertIn("入れ終わると、続けて動画を作ります。", self.informative)
        self.assertNotIn("閉じると", self.informative)  # 閉じる操作を求めない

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
        calls, events = [], []

        class Runner:
            def __call__(self, command, on_line):
                calls.append(command)
                if command[0] == "nvidia-smi":  # 最初の手順で止まったままにする
                    started.set()
                    released.wait(10)
                return 0

            def cancel(self):
                released.set()

        def make():
            def fetch_uv(_url, dest, on_progress, _is_cancelled):
                # 本物の uv を取りに行かない
                with zipfile.ZipFile(dest, "w") as bundle:
                    bundle.writestr("uv.exe", b"MZ")
                on_progress(99)
            return gpu_setup.GpuSetup(self.root, self.root / "requirements-ai.txt", runner=Runner(), fetch=fetch_uv,
                                      windows=True)
        with mock.patch.object(first_setup, "make_setup", make), \
             mock.patch.object(getting_started, "needs_setup", return_value=True), \
             mock.patch.object(getting_started, "ai_state", return_value=("", getting_started.NOT_READY)):
            dialog = getting_started.offer_setup(None, lambda: events.append("proceed"),
                                                 lambda text: events.append((text, dialog.running())))
            dialog.start_button.click()
            self.assertTrue(started.wait(10))
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
            self.assertEqual(events, [])
            dialog.job.wait(10000)
            APP.processEvents()
        self.assertEqual(events, [(self.UNFINISHED, False)])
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
                               side_effect=lambda parent, proceed, declined, **_: asked.append(declined)):
            self.editor.start_instruction(self.request(engine="turbo"))
        self.assertEqual(len(asked), 1)
        self.assertIsNone(self.editor._instruction_job)  # 準備が済むまで、作成は始めない
        asked[0](getting_started.SETUP_LATER)
        self.assertEqual(self.editor.conversation.entries[-1]["content"], getting_started.SETUP_LATER)

    def test_ai_request_with_environment_starts_at_once(self):
        with mock.patch.object(getting_started, "needs_setup", return_value=False), \
             mock.patch.object(first_setup, "model_ready", return_value=True), \
             mock.patch.object(first_setup, "translator_ready", return_value=True), \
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
