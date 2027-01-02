"""「きれいな絵」を、使える PC では初めから使い、使えないときと止まったときは標準の絵で必ず動画にすること。"""
import itertools
import os
import sys
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.argv = ["mm"]
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QPoint, QSettings  # noqa: E402
from PySide6.QtGui import QTextCursor  # noqa: E402

from moviemaker import ai_movie, cleanup, desktop, fine_choice, fine_model_store, first_setup, generate_ai, getting_started, pc_memory, story, video_preflight  # noqa: E402
from moviemaker.desktop import Editor, create_application  # noqa: E402
from moviemaker.instruction import Instructions, Request  # noqa: E402
from moviemaker.pngcodec import write_png  # noqa: E402


class Case(unittest.TestCase):
    """メモリーの大きさ、取得の有無、前に描いた時間を、動かす PC に任せずに決める。"""

    def setUp(self):
        self.app = create_application()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"LOCALAPPDATA": str(self.root)}))
        self.enterContext(patch.object(pc_memory, "_kept", {}))
        self.enterContext(patch.object(ai_movie, "_fine_stopped_at", None))
        self.ready = self.enterContext(patch.object(fine_choice, "ready", return_value=True))
        self.memory = self.enterContext(patch.object(fine_model_store, "total_memory", return_value=16 * 2 ** 30))
        self.cores = self.enterContext(patch.object(fine_choice.os, "cpu_count", return_value=16))


class SizeTest(Case):
    def test_every_pc_draws_the_size_that_keeps_the_body_in_shape(self):
        # 768×432 では、人や動物の体の形が崩れることがある。遅い PC でも、時間ではなく形を守る。
        for cores in (16, 4, 1):
            self.cores.return_value = cores
            for asked, drawn in (((1280, 720), (1024, 576)), ((720, 1280), (576, 1024)), ((1080, 1080), (768, 768))):
                self.assertEqual(fine_choice.drawn_size(asked), drawn)

    def test_a_pc_with_fewer_cores_is_told_a_longer_time(self):
        fast = fine_choice.seconds()
        self.cores.return_value = 4
        self.assertGreater(fine_choice.seconds(), fast)

    def test_the_time_it_really_took_is_told_from_the_next_picture(self):
        fine_choice.remember(900)
        self.assertEqual(fine_choice.minutes(), "約 15 分")
        self.assertEqual(fine_choice.drawn_size((1280, 720)), (1024, 576))

    def test_a_scene_with_the_sample_takes_the_time_of_two_pictures(self):
        """見本も一緒に計算する場面の時間を、そのまま 1 枚の目安にすると、次の動画の目安が倍になる。"""
        fine_choice.remember(1800, 2)
        self.assertEqual((fine_choice.minutes(), fine_choice.minutes(2)), ("約 15 分", "約 30 分"))
        self.assertEqual(fine_choice.time_left(0, 30, 2), 2 * fine_choice.seconds())
        self.assertAlmostEqual(fine_choice.time_left(.5, 300, 2), 300)

    def test_a_broken_record_is_ignored(self):
        guess = fine_choice.seconds()
        for found in ({"area": 3, "seconds": 5}, {"area": fine_choice.AREA, "seconds": "5"}, {"area": fine_choice.AREA, "seconds": 0}, {}):
            pc_memory.write(fine_choice.RECORD, found)
            self.assertEqual(fine_choice.seconds(), guess)

    def test_the_rest_starts_from_the_guess_and_moves_to_the_measured_pace(self):
        self.assertEqual(fine_choice.time_left(0, 30), fine_choice.seconds())
        self.assertAlmostEqual(fine_choice.time_left(.5, 300), 300)


class WaitingTest(Case):
    def test_waiting_threads_do_not_keep_the_processor_busy(self):
        # 混んだ PC で、待つだけのスレッドが計算を遅らせないように、起動するときに伝える。
        with patch.object(ai_movie, "_run_once", return_value=False) as run:
            for engine, expected in (("fine", "PASSIVE"), ("turbo", None)):
                with patch.dict(os.environ):
                    os.environ.pop("OMP_WAIT_POLICY", None)
                    ai_movie.run_process([sys.executable], self.root, lambda: None, lambda *_: None, dict(engine=engine, prompt="", cpu=True))
                self.assertEqual(run.call_args.args[2].get("OMP_WAIT_POLICY"), expected, engine)


class ActionTest(unittest.TestCase):
    def test_an_action_is_told_and_a_still_scene_is_not(self):
        for text in ("草原を走る犬 4秒", "振り向く女性", "踊る猫", "a girl running on the beach", "剣を振る騎士", "自転車に乗る少年", "女性が料理をする", "ピアノを弾く少女",
                     "少年がサッカーをする", "空を飛ぶ鳥"):
            self.assertIn("カメラだけ", fine_choice.action_note(text, False), text)
        for text in ("夕暮れの海", "歩道に落ちた葉", "おいしそうな食べ物", "アニメの少女が微笑む", "カメラが右に動く 夜の街", "踊り場の窓", "飛び石のある庭", "踊り子の絵", "飛び出す絵本",
                     "おいしそうな料理", "丘の上のピアノ"):
            self.assertEqual(fine_choice.action_note(text, True), "", text)

    def test_a_video_model_is_named_only_where_it_can_run(self):
        self.assertIn("「Wan 2.2 A14B」を選んで", fine_choice.action_note("走る犬", True))
        self.assertIn("NVIDIA の GPU が要ります", fine_choice.action_note("走る犬", False))


class ToldTest(Case):
    """標準の絵に替えたことを、作成中の知らせが流れたあとでも読めるか。"""

    def test_the_story_ends_with_the_scenes_and_the_reason(self):
        from moviemaker import story_view
        from moviemaker.pipeline import find_ffmpeg
        broken = [True]

        def generate(req, path, check, stage, *_a, **_k):
            if broken[0]:
                stage(fine_choice.NAME, fine_choice.MEMORY)
            stage("動画化", "作っています")
            width, height = req.size
            subprocess.run([find_ffmpeg(), "-v", "error", "-y", "-f", "lavfi", "-i", f"color=red:s={width}x{height}:r=24:d={req.seconds}",
                            "-pix_fmt", "yuv420p", "-f", "mp4", str(path)], check=True)

        def render():
            view.start_render()
            limit = time.monotonic() + 90
            while view.job and time.monotonic() < limit:
                self.app.processEvents()
                time.sleep(.01)
            return view.status.text()
        with patch.object(story, "generate", generate), patch.object(story_view.StoryView, "setup_offered", return_value=False):
            view = story_view.StoryView(None)
            self.addCleanup(view.deleteLater)
            view.set_rows([story.Shot("海辺の犬", seconds=2), story.Shot("森の家", seconds=2)], refresh=False)
            view.voice.setChecked(False)
            view.subtitles.setChecked(False)
            view.path = self.root / "s.json"
            told = render()
            self.assertIn("場面 1、2 では、メモリーが足りず", told)
            self.assertIn(fine_choice.MADE, told)
            self.assertIn("その場面を作り直します", told)
            broken[0] = False
            with patch.object(ai_movie, "_fine_stopped_at", ai_movie._now()), patch.object(ai_movie, "_fine_why", fine_choice.MEMORY):
                again = render()  # 案内のとおりに直した人を、休みが明けるまで待たせない
            self.assertIn("書き出しました", again)
            self.assertNotIn("標準の絵", again)

    def test_the_words_on_the_instruction_tab_follow_the_chosen_picture(self):
        from moviemaker.instruction import Instructions
        panel = Instructions()
        self.addCleanup(panel.deleteLater)
        panel.engine.setCurrentIndex(panel.engine.findData("turbo"))
        panel.refresh_pictures(True)
        panel.density.setCurrentIndex(panel.density.findData(fine_choice.FINE))
        self.assertIn("取得済み", panel.explanation.text())
        self.assertNotIn("自動英訳", panel.explanation.text())
        panel.density.setCurrentIndex(panel.density.findData(fine_choice.STANDARD))
        self.assertIn("自動英訳", panel.explanation.text())


class DrawTest(Case):
    """ai_movie.generate で、絵を描く段だけを差し替えて、本物の動画を作る。"""

    def setUp(self):
        super().setUp()
        self.movie = self.root / "out.mp4"
        self.told, self.shown, self.drawn, self.error = [], [], [], None
        self.enterContext(patch.object(ai_movie, "run_on_cpu", side_effect=self.on_cpu))
        self.enterContext(patch.object(ai_movie, "run_drawing", side_effect=self.standard))

    def picture(self, folder, size, tell):
        write_png(str(Path(folder) / "0000.png"), *size, bytes((90, 140, 200)) * (size[0] * size[1]))
        tell("preview", 0)

    def on_cpu(self, folder, check, stage, config):
        if config["engine"] != "fine":
            raise RuntimeError("この試験では、奥行きの処理を使わない")
        self.drawn.append(config)
        stage(generate_ai.FINE_PROGRESS, [.5, "絵を描いています"])
        if self.error:
            (Path(folder) / "0000.whole").write_bytes(b"half")
            raise self.error
        self.picture(folder, config["drawn"], stage)

    def standard(self, folder, check, stage, config):
        self.drawn.append(config)
        self.picture(folder, (1024, 576), stage)

    def make(self, density=fine_choice.FINE, check=lambda: None, prompt="カメラが右に動く。夕暮れの海 2秒", **rest):
        self.movie.unlink(missing_ok=True)
        req = Request(prompt, None, 1, 8, str(self.movie), size=(640, 360), engine="turbo", density=density, **rest)
        ai_movie.generate(req, self.movie, check, lambda *each: self.told.append(each), self.shown.append)
        return [config["engine"] for config in self.drawn]

    def details(self):
        return [detail for title, detail in self.told if title == fine_choice.NAME]

    def test_the_picture_is_drawn_from_the_japanese_words_and_shown_before_the_movie(self):
        self.assertEqual(self.make(), ["fine"])
        self.assertTrue(self.movie.stat().st_size)
        self.assertEqual(self.drawn[0]["words"], "夕暮れの海")
        self.assertEqual(self.drawn[0]["drawn"], (1024, 576))
        self.assertEqual(len(self.shown), 1)
        self.assertIn(fine_choice.DONE, self.details())
        self.assertTrue(any("50%　残り 約" in detail for detail in self.details()), self.details())
        self.assertIsNotNone(pc_memory.read(fine_choice.RECORD))

    def test_a_later_scene_is_drawn_beside_the_first_one(self):
        """2 場面目からは、最初の場面の絵の文とシードも渡す。時間の目安は 2 枚分で伝え、次の動画の目安には 1 枚分を覚える。"""
        fine_choice.remember(600)
        self.assertEqual(self.make(sample=("カメラが左に動く。朝の砂浜", 41)), ["fine"])
        self.assertEqual((self.drawn[0]["words"], self.drawn[0]["look_words"], self.drawn[0]["look_seed"]), ("夕暮れの海", "朝の砂浜", 41))
        self.assertTrue(any("約 20 分が目安" in detail for detail in self.details()), self.details())
        with patch.object(ai_movie, "_now", side_effect=itertools.count(0, 100).__next__):
            self.make(sample=("朝の砂浜", 41))
        spent = pc_memory.read(fine_choice.RECORD)["seconds"]
        with patch.object(ai_movie, "_now", side_effect=itertools.count(0, 100).__next__):
            self.make()
        self.assertEqual(pc_memory.read(fine_choice.RECORD)["seconds"], 2 * spent)

    def test_scenes_of_one_movie_share_the_sample(self):
        """1 本の動画の間は、見本の数値を置く場所を渡す。置いてある見本を読む場面は、1 枚分の時間で描けるので、目安も 1 枚分にする。"""
        place = self.root / "見本"
        fine_choice.remember(600)
        with ai_movie.one_sample(place):
            self.make()
            self.assertEqual(self.drawn[-1]["kept"], str(place))
            for there, guess in ((False, "約 20 分が目安"), (True, "約 10 分が目安")):
                with self.subTest(there):
                    if there:
                        place.write_bytes(b"kept")
                    self.told.clear()
                    fine_choice.remember(600)
                    self.make(sample=("朝の砂浜", 41))
                    self.assertTrue(any(guess in detail for detail in self.details()), self.details())
        self.assertFalse(place.exists(), "2 GB のファイルが残っています。")
        self.make()
        self.assertNotIn("kept", self.drawn[-1])

    def test_the_sample_file_is_removed_when_a_movie_stops(self):
        place = self.root / "見本"
        with self.assertRaises(ValueError), ai_movie.one_sample(place):
            place.write_bytes(b"kept")
            raise ValueError("止めた")
        self.assertFalse(place.exists())
        with ai_movie.one_sample(None):  # 1 枚だけ描く動画では、置かない
            self.make()
        self.assertNotIn("kept", self.drawn[-1])

    def test_the_words_say_who_looks_the_same(self):
        """位置をずらして見せるだけでは、服の色が替わることがある。見本にいる人と動物だけを、左の絵と同じだと言い、強く見せる。

        景色だけの場面を強く見せると、見本の海や暗さが、次の森の場面にも残る。"""
        for look, scene, same in (("少年が自転車で坂道を下る", "少年が砂浜に座る", "少年"), ("少女と犬が歩く", "少女が犬と走る", "少女 and 犬"),
                                  ("少女が歩く", "黒猫が眠る", ""), ("朝の砂浜", "夕暮れの海", "")):
            with self.subTest(scene):
                self.drawn = []
                self.make(prompt=scene, sample=(look, 41))
                drawn = self.drawn[0]
                self.assertNotIn("on the left", drawn["look_words"])
                self.assertEqual("on the left" in drawn["words"], bool(same))
                self.assertIn(f"{scene} (the same {same} with" if same else scene, drawn["words"])
                self.assertEqual(drawn["look_weight"], 2 if same else 1)

    def test_what_stays_the_same_depends_on_who_it_is(self):
        """着替えた場面の服を、見本の服に戻さない。動物に服を着せない。"""
        for look, scene, same in (("赤いドレスの少女が歩く", "赤いドレスの少女が走る", "face, hair and clothes"), ("少女が学校へ行く", "浴衣の少女が祭りを歩く", "face and hair"),
                                  ("少年が家にいる", "少年が制服に着替える", "face and hair"), ("少年が歩く", "少年が駅に着く", "face, hair and clothes"), ("少年が歩く", "少年が駅に到着する", "face, hair and clothes"),
                                  ("黒猫が歩く", "黒猫が眠る", "face and fur"), ("少女と犬が歩く", "少女が犬と走る", "face, hair and clothes")):
            with self.subTest(scene):
                self.assertIn(f"with the same {same} as in", fine_choice.beside(look, scene)[0])

    def test_the_first_scene_has_no_sample(self):
        self.make(seed=41, sample=("カメラが右に動く。夕暮れの海 2秒", 41))
        self.assertNotIn("look_words", self.drawn[0])

    def test_the_other_pictures_do_not_touch_the_fine_one(self):
        self.assertEqual(self.make(fine_choice.STANDARD), ["turbo"])
        self.assertEqual(self.details(), [])

    def test_every_stop_ends_in_a_movie_and_says_why(self):
        for error, said in ((RuntimeError("メモリーが足りず、AI の処理が止まりました。"), fine_choice.MEMORY),
                            (RuntimeError("AI の処理が途中で止まりました。"), fine_choice.STOPPED), (OSError("起動できない"), fine_choice.STOPPED)):
            with self.subTest(said=said):
                self.told, self.drawn, self.error = [], [], error
                self.assertEqual(self.make(), ["fine", "turbo"])
                self.assertTrue(self.movie.stat().st_size)
                self.assertIn(said, self.details())
                self.assertNotIn(fine_choice.DONE, self.details())
                self.assertTrue(ai_movie.fine_resting())

    def test_a_broken_model_is_told_with_the_way_to_fetch_it_again(self):
        self.error = RuntimeError("取得済みのモデルのファイルが壊れていました")
        self.ready.side_effect = [True, True, False]
        self.make()
        self.assertIn(fine_choice.BROKEN, self.details())

    def test_a_pc_without_the_model_uses_the_standard_picture(self):
        self.ready.return_value = False
        self.assertEqual(self.make(), ["turbo"])
        self.assertIn(fine_choice.ABSENT, self.details())
        self.memory.return_value = 4 * 2 ** 30
        self.make()
        self.assertTrue(any("8 GB 以上" in detail for detail in self.details()))

    def test_stopping_while_drawing_does_not_start_another_picture(self):
        class Stopped(Exception):
            pass
        self.error = RuntimeError("止めた")

        def check():
            if self.drawn:
                raise Stopped
        with self.assertRaises(Stopped):
            self.make(check=check)
        self.assertEqual([config["engine"] for config in self.drawn], ["fine"])


class WorkerTest(Case):
    def test_the_settings_are_removed_and_the_words_stay_in_japanese(self):
        self.assertEqual(generate_ai.fine_prompt("ラーメンから湯気が立ちのぼる 4秒"), "ラーメンから湯気が立ちのぼる")
        self.assertEqual(generate_ai.fine_prompt("白い猫と黒い犬。二匹が並ぶ"), "白い猫と黒い犬、二匹が並ぶ")
        self.assertEqual(generate_ai.fine_prompt("a cat, 4k"), "a cat, 4k")

    def test_things_are_also_told_in_english(self):
        """日本語だけで描かせると、スイカは瓜、折り鶴は三角の紙、かかしは兎の置物になる。"""
        for text, words in (("縁側でスイカを食べる少女", "wooden veranda, watermelon"), ("折り鶴", "origami crane"), ("田んぼとかかし", "rice paddy, scarecrow"),
                            ("こたつで眠る猫", "kotatsu, low table covered with a quilt"), ("柴犬がお手をする", "Shiba Inu dog, raising one front paw"),
                            ("少女が太鼓を叩く", "playing the taiko drum"), ("将棋を指す老人", "playing shogi"), ("書道家の部屋", "calligrapher"), ("雪だるまと達磨", "snowman, red daruma doll")):
            with self.subTest(text):
                self.assertEqual(generate_ai.fine_prompt(text), f"{text} ({words})")

    def test_parts_of_other_words_are_not_taken_as_things(self):
        for text in ("スリスリする猫", "クリスマスの街", "ワニスを塗る", "緑のカーテン", "山ぶどう", "スカラスペースの塔", "海辺を走る犬"):
            with self.subTest(text):
                self.assertEqual(generate_ai.fine_prompt(text), text)

    def test_actions_are_also_told_in_english(self):
        """日本語だけで描かせると、腕を組む少女は頬に手を当て、うつむく少女は横を向く。"""
        self.assertEqual(generate_ai.fine_prompt("少女が腕を組む 4秒"), "少女が腕を組む (crossing both arms)")
        self.assertEqual(generate_ai.fine_prompt("少女がうつむいて、犬がお手をする"), "少女がうつむいて、犬がお手をする (looking down, raising one front paw)")
        self.assertEqual(generate_ai.fine_prompt("落ち込んだ友達を励ます少女"), "落ち込んだ友達を励ます少女")

    def run_child(self, code, **config):
        with tempfile.TemporaryDirectory() as folder:
            told = []
            ai_movie.run_process([sys.executable, "-c", code], Path(folder), lambda: None, lambda *each: told.append(each), dict(cpu=True, **config))
            return told

    def test_only_the_fine_picture_learns_where_the_model_is(self):
        code = "import json, os; print(json.dumps(['場所', os.environ.get('MOVIEMAKER_FINE', '')]), flush=True)"
        os.environ["MOVIEMAKER_FINE"] = "here"
        self.assertEqual(self.run_child(code, engine="fine"), [("場所", "here")])
        self.assertEqual(self.run_child(code, engine="parallax"), [("場所", "")])

    def test_a_silent_worker_is_stopped(self):
        with self.assertRaisesRegex(RuntimeError, "応答がありません"):
            self.run_child("import time; time.sleep(60)", engine="fine", patience=.5)


class FormTest(Case):
    def test_the_fine_picture_is_first_when_ready_and_leaves_with_the_model(self):
        form = Instructions()
        self.addCleanup(form.deleteLater)
        form.engine.setCurrentIndex(form.engine.findData("turbo"))
        self.assertEqual(form.density.findData(fine_choice.FINE), -1)
        form.refresh_pictures(True)
        self.assertEqual(form.density.currentData(), fine_choice.FINE)
        self.assertIn("作画 1024×576 → 出力 1280×720 に拡大", form.estimate.text())
        self.assertIn("絵を描く時間の目安は約 1 分", form.estimate.text())
        fine_choice.remember(600)
        form.seconds.setValue(8)
        for text, time_told in (("少女が森を歩く", "約 10 分"), ("少女が森を歩く。少女が川で水を飲む", "約 20 分")):  # 見本の計算は、1 枚目の分で済む
            form.prompt.setPlainText(text)
            self.assertIn(f"絵を描く時間の目安は{time_told}", form.estimate.text())
        form.refresh_pictures(False)
        self.assertEqual(form.density.currentData(), fine_choice.STANDARD)
        self.assertEqual(form.density.findData(fine_choice.FINE), -1)

    def test_a_choice_is_not_overwritten(self):
        form = Instructions()
        self.addCleanup(form.deleteLater)
        form.density.setCurrentIndex(form.density.findData(fine_choice.DRAFT))
        form.density.activated.emit(0)
        form.refresh_pictures(True)
        self.assertEqual(form.density.currentData(), fine_choice.DRAFT)

    def test_reusing_a_fine_request_without_the_model_falls_to_the_standard_picture(self):
        form = Instructions()
        self.addCleanup(form.deleteLater)
        entry = dict(prompt="海", engine="turbo", density=fine_choice.FINE)
        form.density.setCurrentIndex(form.density.findData(fine_choice.DRAFT))
        form.restore_ai(entry)
        self.assertEqual(form.density.currentData(), fine_choice.STANDARD)
        form.refresh_pictures(True)
        form.restore_ai(entry)
        self.assertEqual(form.density.currentData(), fine_choice.FINE)


class EditorCase(Case):
    def setUp(self):
        super().setUp()
        for name in ("MOVIEMAKER_VIDEO_MODE", "MOVIEMAKER_AI_PYTHON", "MOVIEMAKER_WAN", "ATELIER_HOME"):
            os.environ.pop(name, None)
        for name, value in dict(gpu_ready=(False, ""), ai_state=("cpu", ""), needs_setup=False, needs_gpu_setup=False).items():
            self.enterContext(patch.object(getting_started, name, return_value=value))
        for name in ("model_ready", "translator_ready", "writer_ready"):
            self.enterContext(patch.object(first_setup, name, return_value=True))
        self.absent = self.enterContext(patch.object(video_preflight, "nvidia_absent", return_value=True))
        self.job = self.enterContext(patch("moviemaker.desktop.InstructionJob"))
        self.enterContext(patch.object(desktop, "Playback"))
        self.settings = QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat)

    def editor(self):
        editor = Editor(self.settings)
        self.addCleanup(editor.deleteLater)
        self.addCleanup(self.shut, editor)
        editor.show()
        self.app.processEvents()
        return editor

    @staticmethod
    def shut(editor):
        editor._instruction_job = None
        editor.dirty = False
        editor.close()

    def send(self, editor, text):
        self.job.reset_mock()
        editor.chat.submit(text)
        return self.job.call_args[0][0]

    def finish(self, editor, req, *stages):
        for each in stages:
            editor._instruction_stage(*each)
        movie = self.root / "made.mp4"
        movie.write_bytes(b"movie")
        editor._instruction_job.request = req
        editor._instruction_job.moved = ""
        editor._instruction_result = (str(movie), "", False)
        editor._instruction_finished()
        return editor.conversation.entries[-1]["content"]


class EditorTest(EditorCase):
    def test_the_chat_starts_with_the_fine_picture_and_keeps_the_fast_one(self):
        editor = self.editor()
        self.assertFalse(editor.picture_choice.isHidden())
        self.assertIn("約 1 分", editor.picture_choice.currentText())
        req = self.send(editor, "夕暮れの海 4秒")
        self.assertEqual((req.engine, req.density), ("turbo", fine_choice.FINE))
        self.assertIn("きれいな絵", editor.conversation.entries[-1]["content"])
        self.finish(editor, req, (fine_choice.NAME, fine_choice.DONE))
        self.assertEqual(editor._history_records[0]["picture"], "fine")
        editor.picture_choice.setCurrentIndex(1)
        editor.picture_choice.activated.emit(1)
        self.assertEqual(self.send(editor, "再生成").density, fine_choice.STANDARD)  # 欄で選び直した作り方で、作り直す
        editor._instruction_job = None
        self.assertEqual(self.editor()._picture_density(), fine_choice.STANDARD)  # 開き直しても残る

    def test_the_time_of_the_whole_movie_is_told_first(self):
        """1 枚の目安だけだと、3 場面の動画に何分掛かるのかが、始めてからしか分からない。"""
        fine_choice.remember(600)
        editor = self.editor()
        self.send(editor, "少年が歩く。少年が走る。少年が座る。12秒")
        started = next(entry["content"] for entry in reversed(editor.conversation.entries) if entry["content"].startswith("作成中"))
        self.assertIn("絵を描く時間は、全部で約 30 分が目安です。", started)
        editor._instruction_job = None
        self.send(editor, "夕暮れの海 4秒")
        self.assertNotIn("全部で", editor.conversation.entries[-1]["content"])

    def test_a_pc_without_the_model_is_not_changed(self):
        self.ready.return_value = False
        editor = self.editor()
        self.assertLess(editor.picture_choice.findData(fine_choice.FINE), 0)  # 欄は、手持ちのモデルを選ぶために、いつも出す
        self.assertEqual(editor.picture_choice.currentData(), fine_choice.STANDARD)
        self.assertEqual(self.send(editor, "夕暮れの海 4秒").density, fine_choice.STANDARD)

    def test_no_value_hides_a_method_of_the_same_name(self):
        # 覚えておく値と処理が同じ名前だと、1 本作ったあとの直しの頼みが例外で落ちて、返事が出ない。
        editor = self.editor()
        self.finish(editor, self.send(editor, "夕暮れの海 4秒"), (fine_choice.NAME, fine_choice.MEMORY))
        self.assertEqual([name for name, value in vars(editor).items() if callable(getattr(Editor, name, None)) and not callable(value)], [])
        self.assertIsInstance(editor._instead(), str)

    def test_the_fine_picture_is_offered_once_after_the_first_movie(self):
        self.ready.return_value = False
        editor = self.editor()
        self.assertTrue(editor.fine_button.isHidden())
        said = self.finish(editor, self.send(editor, "夕暮れの海 4秒"))
        for part in ("きれいな絵", "約 7.6 GB", "約 1 分", "取得しなくても"):
            self.assertIn(part, said)
        self.assertFalse(editor.fine_button.isHidden())
        req = self.send(editor, "朝の海 4秒")  # 取得しなくても、同じ操作で続けられる
        self.assertTrue(editor.fine_button.isHidden())
        self.assertNotIn("7.6 GB", self.finish(editor, req))
        self.assertTrue(editor.fine_button.isHidden())

    def test_the_result_is_read_before_the_offer(self):
        """勧めの文は長いので、終わりから見せると、できた知らせと直し方の行が、欄の外に出る。"""
        self.ready.return_value = False
        editor = self.editor()
        editor.resize(1280, 800)
        editor.show()
        editor._show_editor_tab(2)
        editor._preview_dialog = object()  # 再生の窓は、別の試験で確かめる
        self.finish(editor, self.send(editor, "夕暮れの海 4秒"))
        editor._preview_dialog = None
        for _ in range(30):
            self.app.processEvents()
        log = editor.chat.log
        top = log.cursorForPosition(QPoint(3, 3))
        top.select(QTextCursor.SelectionType.LineUnderCursor)
        self.assertIn("作成しました", top.selectedText())

    def test_a_pc_that_cannot_use_it_is_not_offered(self):
        self.ready.return_value = False
        self.memory.return_value = 4 * 2 ** 30
        editor = self.editor()
        self.assertNotIn("きれいな絵", self.finish(editor, self.send(editor, "夕暮れの海 4秒")))
        self.assertTrue(editor.fine_button.isHidden())
        self.assertFalse(self.settings.value(desktop.FINE_OFFERED, False, type=bool))

    def test_the_offer_opens_a_window_that_leaves_the_rest_usable(self):
        self.ready.return_value = False
        editor = self.editor()
        editor.open_fine_download()
        window = editor._fine_window
        self.assertTrue(window.isVisible())
        self.assertFalse(window.isModal())
        editor.open_fine_download()
        self.assertIs(editor._fine_window, window)
        self.ready.return_value = True
        window.reject()
        self.assertFalse(editor.picture_choice.isHidden())
        self.assertIn("次の動画から", editor.conversation.entries[-1]["content"])
        self.assertEqual(editor._picture_density(), fine_choice.FINE)

    def test_closing_the_app_waits_for_the_download_to_stop(self):
        self.ready.return_value = False
        editor = self.editor()
        editor.open_fine_download()
        window = editor._fine_window
        window.worker = MagicMock()
        self.assertTrue(editor.close())
        window.worker.cancel.set.assert_called_once()
        window.worker.wait.assert_called_once()
        self.assertFalse(window.isVisible())
        window.worker = None

    def test_the_change_to_the_standard_picture_stays_in_the_chat(self):
        editor = self.editor()
        req = self.send(editor, "夕暮れの海 4秒")
        self.finish(editor, req, (fine_choice.NAME, fine_choice.MEMORY))
        self.assertIn(fine_choice.MEMORY, [entry["content"] for entry in editor.conversation.entries])
        self.assertTrue(editor.conversation.entries[-1]["content"].endswith(fine_choice.told(fine_choice.MEMORY)), "欄に見える終わりの行に、理由を置きます。")
        self.assertNotIn("picture", editor._history_records[0])

    def test_what_moves_is_told_before_making(self):
        editor = self.editor()
        self.assertIn(fine_choice.CAMERA_ONLY, editor.model_note.text())
        self.assertIn(fine_choice.CAMERA_ONLY, editor.start_note.text())
        self.send(editor, "草原を走る犬 4秒")
        self.assertIn("NVIDIA の GPU が要ります", editor.conversation.entries[-1]["content"])


class MotionQuestionTest(EditorCase):
    """動作まで動かせる PC では、動作を頼む指示を AI 作画で作り始める前に、作り方を選んでもらう。"""

    def setUp(self):
        super().setUp()
        self.absent.return_value = False
        self.enterContext(patch.object(getting_started, "video_model_blocked", return_value=""))
        self.enterContext(patch.object(desktop, "_downloaded_video_folder", return_value=""))
        self.settings.setValue("video/nativeSelected", "turbo")

    def ask(self, editor, text="草原を走る犬 8秒"):
        self.job.reset_mock()
        editor.chat.submit(text)
        self.job.assert_not_called()
        return editor._motion_box

    def press(self, box, name):
        next(button for button in box.buttons() if button.text() == name).click()
        self.app.processEvents()

    def test_the_moving_model_makes_it(self):
        editor = self.editor()
        box = self.ask(editor)
        self.assertIn(fine_choice.CAMERA_ONLY, box.text())
        self.press(box, "Wan 2.2 A14B で作る")
        req = self.job.call_args[0][0]
        self.assertEqual((req.engine, req.seconds, req.size, req.prompt), ("wan14", 8, (832, 480), "草原を走る犬 8秒"))
        self.assertEqual(editor.video_mode.currentData(), "wan14")

    def test_the_camera_only_answer_is_kept(self):
        editor = self.editor()
        self.press(self.ask(editor), "カメラだけで作る")
        req = self.job.call_args[0][0]
        self.assertEqual((req.engine, req.seconds), ("turbo", 8))
        editor._instruction_job = None
        self.assertEqual(self.send(editor, "踊る猫 4秒").engine, "turbo")

    def test_stopping_returns_the_text(self):
        editor = self.editor()
        self.press(self.ask(editor), "やめる")
        self.job.assert_not_called()
        self.assertIn("草原を走る犬 8秒", (editor.chat.input.toPlainText(), editor.start_input.toPlainText()))
        self.assertEqual(editor.conversation.entries[-1]["content"], "作成していません。")

    def test_a_still_scene_and_a_pc_without_a_gpu_are_not_asked(self):
        editor = self.editor()
        self.assertEqual(self.send(editor, "夕暮れの海 4秒").engine, "turbo")
        editor._instruction_job = None
        self.absent.return_value = True
        self.assertEqual(self.send(editor, "草原を走る犬 4秒").engine, "turbo")

    def test_the_setup_window_is_not_followed_by_a_question(self):
        editor = self.editor()
        with patch.object(getting_started, "needs_setup", return_value=True), patch.object(getting_started, "offer_setup") as offer:
            editor.chat.submit("草原を走る犬 4秒")
        offer.call_args.args[1]()  # 準備が済んだ
        self.assertIsNone(editor._motion_box)
        self.assertEqual(self.job.call_args[0][0].engine, "turbo")

    def test_the_form_asks_too(self):
        editor = self.editor()
        from moviemaker.instruction import Request
        req = Request("草原を走る犬", None, 4, 24, str(self.root / "a.mp4"), size=(1280, 720), engine="turbo")
        editor.start_instruction(req)
        self.press(editor._motion_box, "Wan 2.2 A14B で作る")
        self.assertEqual(self.job.call_args[0][0].engine, "wan14")
        self.assertEqual(editor.instructions.engine.currentData(), "wan14")


class RecordTest(Case):
    def test_cleanup_learns_when_the_fine_picture_was_used(self):
        settings = QSettings(str(self.root / "app.ini"), QSettings.Format.IniFormat)
        found = cleanup.places(settings, [dict(engine="turbo", picture="fine", made=7), dict(engine="turbo", made=9)])
        self.assertEqual(found.last_used, {"turbo": 9, "fine": 7})


class StoryTest(Case):
    def setUp(self):
        super().setUp()
        self.shot = story.Shot("海", seconds=2)
        self.story = story.Story("海", (self.shot,), engine="fine")
        self.requests, self.told, self.stop = [], [], False
        self.enterContext(patch.object(story, "generate", side_effect=self.generate))
        self.enterContext(patch.object(story, "require_decodable_video"))

    def generate(self, req, path, check, stage):
        self.requests.append(req)
        Path(path).write_bytes(b"movie")
        if self.stop:
            stage(fine_choice.NAME, fine_choice.STOPPED)

    def make(self):
        return story.visual(self.story, self.shot, self.root, lambda: None, self.told.append)

    def test_a_scene_is_drawn_finely_at_the_size_of_the_movie(self):
        path = self.make()
        self.assertFalse(story.is_blended(path))
        self.assertEqual((self.requests[0].engine, self.requests[0].density, self.requests[0].size), ("turbo", fine_choice.FINE, (1280, 720)))
        self.assertEqual(self.make(), path)
        self.assertEqual(len(self.requests), 1)

    def test_a_scene_made_with_the_standard_picture_is_made_again_later(self):
        self.stop = True
        path = self.make()
        self.assertTrue(story.is_blended(path))
        self.ready.return_value = self.stop = False
        self.assertEqual(self.make(), path)  # 使えない間は、そのまま使う
        self.assertIn(story.FINE_REUSED, self.told)
        self.ready.return_value = True
        self.assertFalse(story.is_blended(self.make()))
        self.assertEqual(len(self.requests), 2)

    def test_the_next_scenes_do_not_wait_for_the_same_stop(self):
        with patch.object(story, "fine_resting", return_value=fine_choice.MEMORY):
            self.assertTrue(story.is_blended(self.make()))
        self.assertEqual(self.requests[0].density, fine_choice.STANDARD)
        self.assertIn(fine_choice.MEMORY, self.told, "試さなかった場面でも、止まったときの理由を伝えます。")

    def test_a_broken_model_is_not_told_as_a_missing_one(self):
        self.ready.return_value = False  # 壊れたファイルは片付けてあるので、無い物に見える
        with patch.object(story, "fine_resting", return_value=fine_choice.BROKEN):
            self.make()
        self.assertIn(fine_choice.BROKEN, self.told)
        self.assertNotIn(fine_choice.ABSENT, self.told)

    def test_the_screen_starts_with_the_fine_picture_when_ready(self):
        from moviemaker.story_view import StoryView
        for ready, name in ((True, "fine"), (False, "turbo")):
            self.ready.return_value = ready
            view = StoryView(None)
            self.addCleanup(view.deleteLater)
            self.assertEqual(view.engine.currentText(), story.ENGINES[name])
        self.memory.return_value = 4 * 2 ** 30
        view = StoryView(None)
        self.addCleanup(view.deleteLater)
        self.assertFalse(view.engine.model().item(view.engine.findText(story.ENGINES["fine"])).isEnabled())


if __name__ == "__main__":
    unittest.main()
