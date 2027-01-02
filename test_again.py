"""チャットの「別案」「作り直し」「同じ条件で生成」が、その言葉ではなく、前の依頼の文で作ることを確かめる。"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import shutil
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import MagicMock, patch
from PySide6.QtCore import QSettings
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QFileDialog
from moviemaker.chat_video import video_size
from moviemaker.desktop import create_application, Editor
from moviemaker.instruction import Request
from moviemaker.project import Project

PICTURE_ENGINES = ("wan14i",)
WALK = "猫が歩く"


class Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # 生成モデルの選択と、取得済みのモデルの有無を、動かす PC に頼らせない
        environment = patch.dict(os.environ, {"LLM_HOME": str(self.root / "models")})
        environment.start()
        self.addCleanup(environment.stop)
        for name in ("MOVIEMAKER_WAN", "MOVIEMAKER_WAN22", "MOVIEMAKER_VACE", "MOVIEMAKER_LTX", "MOVIEMAKER_VIDEO_MODE"):
            os.environ.pop(name, None)
        self.w = Editor(QSettings(str(self.root / "app.ini"), QSettings.IniFormat))
        self.addCleanup(self.w.deleteLater)
        self.jobs = []
        # 作成のジョブだけを差し替え、start_instruction は本物を通す（前の依頼を覚える所も確かめるため）。
        # 待ち続ける窓は、開いたら落とす。止まる試験は、原因を追いにくい
        for blocked in (
                patch("moviemaker.desktop.InstructionJob", side_effect=self._job),
                patch("moviemaker.getting_started.needs_setup", return_value=False),
                patch("moviemaker.getting_started.video_model_blocked", return_value=""),
                patch("moviemaker.first_setup.model_ready", return_value=True), patch("moviemaker.first_setup.translator_ready", return_value=True),
                patch.object(self.w, "_show_playback"),
                patch.object(self.w, "_preview_dialog", MagicMock()),
                patch.object(QFileDialog, "getOpenFileName", side_effect=AssertionError("資料絵を選ぶ窓が開きました")),
                patch.object(QFileDialog, "getSaveFileName", side_effect=AssertionError("保存先を選ぶ窓が開きました"))):
            blocked.start()
            self.addCleanup(blocked.stop)
        self.art = self._picture("art.png", 768, 512)

    def _job(self, request, _owner):
        self.jobs.append(request)
        return MagicMock(request=request)

    def _picture(self, name, width, height):
        path = self.root / name
        image = QImage(width, height, QImage.Format.Format_RGB32)
        image.fill(QColor(120, 160, 200))
        image.save(str(path))
        return str(path)

    def choose(self, engine):
        self.w.video_mode.setCurrentIndex(self.w.video_mode.findData(engine))
        self.assertEqual(self.w.video_mode.currentData(), engine)

    def send(self, text):
        """文を送り、作成に渡った依頼を返す。作成が始まらなければ None。"""
        before = len(self.jobs)
        self.w.chat.input.setPlainText(text)
        self.w.chat.send()
        self.assertLessEqual(len(self.jobs), before + 1)
        return self.jobs[-1] if len(self.jobs) > before else None

    def finish(self, error="", stopped=False):
        """始まっている作成を終える（映像は作らない）。"""
        path = "" if error or stopped else self.jobs[-1].destination
        self.w._instruction_result = (path, error, stopped)
        with patch.object(self.w, "export_error"):
            self.w._instruction_finished()

    def make(self, engine, text=WALK, art=None):
        """text で 1 本作り終えた状態にして、その依頼を返す。"""
        self.choose(engine)
        if art is not None:
            self.w.artwork = art
        request = self.send(text)
        self.assertIsNotNone(request, self.reply())
        self.finish()
        return request

    def reply(self):
        return self.w.conversation.entries[-1]["content"]


class TestVariantWithPicture(Case):
    def test_words_shown_in_the_picture_are_an_ordinary_request(self):
        self.make("wan14i", WALK, self.art)
        for text in ("別案、という文字の看板が光る", "別案 と書かれた紙を持つ人が歩く", "作り直し、と言って紙を破る", "再生成 された森が広がる"):
            with self.subTest(text):
                request = self.send(text)
                self.finish()
                self.assertEqual(request.prompt, text)

    def test_word_alone_makes_the_previous_request_with_another_seed(self):
        for engine in PICTURE_ENGINES:
            for text in ("別案", "作り直し", " 別案。", "作り直して", "作り直してください", "別案を作って", "別案お願いします", "別案をください"):
                with self.subTest(engine=engine, text=text):
                    first = self.make(engine, WALK + " 3秒", self.art)
                    again = self.send(text)
                    self.assertIsNotNone(again, self.reply())
                    self.finish()
                    self.assertEqual((again.prompt, again.seconds, again.engine, again.reference, again.size, again.fps),
                                     (first.prompt, 3, engine, self.art, first.size, first.fps))
                    self.assertEqual(again.seed, first.seed + 1)

    def test_change_is_added_to_the_previous_request(self):
        for engine in PICTURE_ENGINES:
            for text in ("別案 夜にして", "作り直し 夜にして", "再生成 夜にして", "再生成：夜にして", "別案、夜にして", "別案で 夜にして", "作り直して 夜にして"):
                with self.subTest(engine=engine, text=text):
                    first = self.make(engine, WALK, self.art)
                    again = self.send(text)
                    self.assertIsNotNone(again, self.reply())
                    self.finish()
                    self.assertEqual((again.prompt, again.seed, again.reference),
                                     (WALK + "。夜にして", first.seed + 1, self.art))

    def test_changes_and_seeds_pile_up(self):
        first = self.make("wan14i", WALK, self.art)
        for number, (text, prompt) in enumerate((("別案", WALK), ("別案 夜にして", WALK + "。夜にして"),
                                                 ("別案 雪を降らせて", WALK + "。夜にして。雪を降らせて")), 1):
            again = self.send(text)
            self.finish()
            self.assertEqual((again.prompt, again.seed), (prompt, first.seed + number))
        # 「再生成」だけの文は、いちばん新しい依頼を同じ条件で作る
        same = self.send("再生成")
        self.assertEqual((same.prompt, same.seed), (again.prompt, again.seed))

    def test_current_picture_model_rate_and_size_are_used(self):
        self.make("wan14i", WALK, self.art)
        tall = self._picture("tall.png", 1080, 1920)
        for engine in PICTURE_ENGINES:
            with self.subTest(engine=engine):
                self.choose(engine)
                self.w.artwork = tall
                self.w.output_rate.setCurrentIndex(self.w.output_rate.findData(48))
                self.w.stabilize.setChecked(True)
                again = self.send("別案")
                self.finish()
                self.assertEqual((again.prompt, again.engine, again.reference, again.size, again.fps, again.stabilize),
                                 (WALK, engine, tall, video_size(tall, engine), 48, True))

    def test_words_about_color_do_not_go_back_to_the_previous_model(self):
        # 「明るくして」は動画編集の言葉でもある。前の動画があっても、今選んでいる生成モデルで作り直す。
        self.make("wan14i", WALK, self.art)
        self.choose("wan14i")
        again = self.send("別案 明るくして")
        self.assertIsNotNone(again, self.reply())
        self.assertEqual((again.prompt, again.engine), (WALK + "。明るくして", "wan14i"))

    def test_length_and_rate_written_in_the_change_are_used(self):
        self.make("wan14i", WALK + " 3秒", self.art)
        again = self.send("別案 夜にして 5秒 30fps")
        self.finish()
        self.assertEqual((again.seconds, again.fps), (5, 30))
        self.assertIsNone(self.send("別案 夜にして 61秒"))
        self.assertIn("1〜60秒", self.reply())

    def test_rate_written_in_the_previous_request_is_kept(self):
        self.make("wan14i", WALK + " 3秒 30fps", self.art)
        for text, fps in (("別案", 30), ("別案 夜にして", 30), ("別案 24fpsで", 24)):
            with self.subTest(text):
                again = self.send(text)
                self.finish()
                self.assertEqual((again.seconds, again.fps), (3, fps))

    def test_picture_request_is_remembered_over_a_stopped_text_request(self):
        first = self.make("wan14i", "手を振る 3秒", self.art)
        self.choose("wan14")
        self.w.artwork = None
        self.assertIsNotNone(self.send("森に雨が降る"), self.reply())
        self.finish(stopped=True)
        self.choose("wan14i")
        self.w.artwork = self.art
        for text in ("別案 明るくして", "再生成 明るく"):
            with self.subTest(text):
                again = self.send(text)
                self.assertIsNotNone(again, self.reply())
                self.finish()
                self.assertTrue(again.prompt.startswith(first.prompt), again.prompt)

    def test_too_long_request_is_refused_as_in_the_same_condition(self):
        first = self.make("wan14i", WALK + " 8秒", self.art)
        self.assertEqual(first.seconds, 8)
        for engine in ("wan14i",):  # 1 回で作れるより長い依頼は、場面に分けて作る
            self.choose(engine)
            self.assertEqual(self.send("別案 夜にして").seconds, 8, engine)
            self.finish()
        self.w.last_request = self.w._last_order = self.w.video_draft = replace(self.w.last_request, seconds=61)
        for text in ("再生成", "別案", "別案 夜にして"):
            with self.subTest(text=text):
                self.assertIsNone(self.send(text))
                self.assertEqual(self.reply(), "このモデルは60秒までです。条件を維持するには別のモデルを選んでください。")
        self.assertEqual(self.send("別案 夜にして 5秒").seconds, 5)

    def test_stopped_or_failed_request_is_the_previous_one(self):
        for end in (dict(stopped=True), dict(error="メモリーが足りません。")):
            with self.subTest(end=end):
                self.make("wan14i", WALK, self.art)
                stopped = self.send("犬が走る")
                self.finish(**end)
                again = self.send("別案")
                self.finish()
                self.assertEqual((again.prompt, again.seed), ("犬が走る", stopped.seed + 1))

    def test_request_waiting_for_the_setup_is_the_previous_one(self):
        self.choose("wan14i")
        self.w.artwork = self.art
        with patch("moviemaker.getting_started.needs_setup", return_value=True), \
                patch("moviemaker.getting_started.offer_setup") as offer:
            self.assertIsNone(self.send(WALK))
            offer.assert_called_once()
        self.assertEqual(self.send("別案").prompt, WALK)

    def test_reopened_project_keeps_the_previous_request(self):
        made = self.root / "made.mp4"
        made.write_bytes(b"video")
        self.choose("wan14i")
        request = Request(WALK, None, 4, 24, str(made), size=(768, 512), engine="wan14i", reference=self.art, seed=7)
        from moviemaker.desktop import _request_record
        with patch("moviemaker.desktop.first_frame_png", return_value=b"png"):
            self.w.set_project(Project([], last_video=str(made), last_request=_request_record(request)))
        again = self.send("別案")
        self.assertIsNotNone(again, self.reply())
        self.assertEqual((again.prompt, again.seed, again.reference), (WALK, 8, self.art))

    def test_reopened_project_shows_the_request_in_the_fields(self):
        """B-148: チャットの「再生成」が使う指示と、「指示」タブの欄を、開き直したあともそろえる。"""
        from moviemaker.desktop import _request_record
        made = self.root / "made.mp4"
        made.write_bytes(b"video")
        request = Request("夜の人", None, 6, 24, str(made), size=(768, 432), subject="person")
        with patch("moviemaker.desktop.first_frame_png", return_value=b"png"):
            self.w.set_project(Project([], last_video=str(made), last_request=_request_record(request)))
        fields = self.w.instructions
        self.assertEqual((fields.engine.currentData(), fields.prompt.toPlainText(), fields.seconds.value(),
                          fields.subject.currentData(), fields._output_size()), ("simple", "夜の人", 6, "person", (768, 432)))
        self.assertFalse(self.w.dirty)

    def test_exporting_or_missing_picture_does_not_start(self):
        self.make("wan14i", WALK, self.art)
        with patch.object(self.w, "job", object()):
            self.assertIsNone(self.send("別案"))
            self.assertIn("書き出しが終わってから", self.reply())
        Path(self.art).unlink()
        self.assertIsNone(self.send("別案"))
        self.assertEqual(self.reply(), "資料絵を選び直してください。")

    def test_every_new_request_starts_from_another_seed(self):
        """同じシードのままだと、指示を変えても、同じノイズから始まる似た構図の動画になる。"""
        self.make("wan14i", WALK, self.art)
        seeds = []
        for text in ("女の人が歩く", "犬が走る", "犬が走る"):
            seeds.append(self.send(text).seed)
            self.finish()
        self.assertEqual(len(set(seeds)), 3)
        self.w.instructions.seed.setValue(77)  # 自分で入れた数字は、次の 1 回に使う
        self.assertEqual(self.send("猫が歩く").seed, 77)
        self.finish()
        self.assertNotEqual(self.send("猫が歩く").seed, 77)
        self.finish()
        with patch.object(self.w, "video_backend", return_value=("turbo", "")):  # 文章だけの依頼も同じ
            for text in ("海辺に波が寄せる 4秒", "森を鹿が歩く 4秒"):
                seeds.append(self.send(text).seed)
                self.finish()
        self.assertEqual(len(set(seeds)), 5)

    def test_a_stopped_long_movie_goes_on_with_the_same_seed(self):
        """場面の置き場はシードで決まる。替えると、「同じ文をもう一度送る」で、できた場面を使えない。"""
        from moviemaker import long_movie
        with patch.object(self.w, "video_backend", return_value=("turbo", "")):
            first = self.send("猫が歩く。猫が走る。猫が寝る。 15秒")
            self.finish(stopped=True)
            with patch.object(long_movie, "kept", return_value=1):
                self.assertEqual(self.send("猫が歩く。猫が走る。猫が寝る。 15秒").seed, first.seed)
                self.finish(stopped=True)
                self.assertNotEqual(self.send("犬が歩く。犬が走る。犬が寝る。 15秒").seed, first.seed)
                self.finish()
            self.assertNotEqual(self.send("猫が歩く。猫が走る。猫が寝る。 15秒").seed, first.seed)  # 作り終えた物は、新しい案

    def test_a_stopped_long_movie_goes_on_after_another_movie(self):
        """止めたあとに別の動画を 1 本作っても、元の文を送れば、できた場面から続ける。"""
        from moviemaker import long_movie
        cat = "猫が歩く。猫が走る。猫が寝る。 15秒"
        with patch.object(self.w, "video_backend", return_value=("turbo", "")):
            first = self.send(cat)
            self.finish(stopped=True)
            with patch.object(long_movie, "kept", side_effect=lambda req: int("猫" in req.prompt)):
                self.send("犬が走る 3秒")
                self.finish()
                self.assertEqual(self.send(cat).seed, first.seed)
                self.finish(stopped=True)

    def test_a_stopped_long_movie_with_another_rate_is_a_new_movie(self):
        """B-230: fps を替えると、できた場面は使えない。場面を作り直すなら、シードも新しくし、欄の数字とそろえる。"""
        from moviemaker import long_movie
        cat = "猫が歩く。猫が走る。猫が寝る。 15秒"
        with patch.object(self.w, "video_backend", return_value=("wan14", "")):
            rate = self.w.output_rate
            rate.setCurrentIndex(rate.findData(30))
            first = self.send(cat)
            folder = long_movie._keep(first, long_movie.parts_of(first))
            folder.mkdir(parents=True)
            self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
            (folder / "clip-01.mp4").write_bytes(b"clip")
            self.finish(stopped=True)
            self.send("犬が走る 3秒")
            self.finish()
            rate.setCurrentIndex(rate.findData(60))
            other = self.send(cat)
            self.finish(stopped=True)
            self.assertEqual((first.fps, other.fps, other.prompt), (30, 60, first.prompt))
            self.assertEqual(long_movie.kept(other), 0)
            self.assertNotEqual(other.seed, first.seed)
            self.assertEqual(other.seed, self.w.instructions.seed.value())
            rate.setCurrentIndex(rate.findData(30))
            again = self.send(cat)  # fps を戻せば、できた場面から続ける
            self.finish(stopped=True)
            self.assertEqual((again.seed, long_movie.kept(again)), (first.seed, 1))

    def test_the_tab_goes_on_too_and_a_given_seed_comes_first(self):
        from moviemaker import long_movie
        from moviemaker.instruction import Request
        order = Request("猫が歩く。猫が走る。猫が寝る。", None, 15, 24, str(self.root / "t.mp4"), size=(640, 360), engine="turbo")
        self.w.instructions.requested.emit(order)
        first = self.jobs[-1]
        self.finish(stopped=True)
        with patch.object(long_movie, "kept", return_value=1):
            self.w.instructions.requested.emit(order)
            self.assertEqual(self.jobs[-1].seed, first.seed)
            self.finish(stopped=True)
            self.w.instructions.seed.setValue(777)  # 続きでも、自分で入れた数字が先
            self.w.instructions.requested.emit(order)
            self.assertEqual(self.jobs[-1].seed, 777)
            self.finish(stopped=True)

    def _portrait(self, text):
        """「立ち絵の待機」で text を送り、作成に渡った依頼を返して、動画と動作設定ができた所まで進める。"""
        self.choose("portrait")
        made = self.send(text)
        self.assertIsNotNone(made, self.reply())
        Path(made.destination).write_bytes(b"video")
        made.plan.save(Path(made.destination).with_suffix(".motion.json"))
        self.finish()
        self.w.last_video, self.w.last_illustration = made.destination, self.w.artwork
        return made

    def test_the_portrait_gets_a_new_seed_each_time(self):
        """B-229: 「立ち絵の待機」も、新しい依頼と「再生成」で、シードを替えて作る。入れた数字は、次の 1 回に使う。"""
        from moviemaker.chat_video import sample
        self.w.artwork = self.art = str(sample())
        seeds = [self._portrait(text).seed for text in ("左を見てまばたき 4秒", "右を見て", "再生成", "別案")]
        self.assertNotIn(41, seeds)
        self.assertEqual(len(set(seeds)), 4, seeds)
        self.w.instructions.seed.setValue(777)
        self.assertEqual(self._portrait("再生成").seed, 777)

    def test_the_job_draws_the_portrait_with_the_seed_it_shows(self):
        """B-229: 作成中の行に出したシードを、描く側へ渡す。"""
        from hashlib import sha256
        from moviemaker.instruction import InstructionJob
        from moviemaker.motion_plan import MotionPlan
        plan = MotionPlan(sha256(Path(self.art).read_bytes()).hexdigest(), (300, 200, 400, 200), 1, True, 4, True)
        req = Request("待機", None, 4, 24, str(self.root / "idle.mp4"), engine="portrait", reference=self.art, plan=plan, seed=99)
        with patch("moviemaker.story.portrait_take", side_effect=OSError("ここまで")) as take:
            InstructionJob(req, None).run()
        self.assertEqual(take.call_args.kwargs["acting"].get("seed"), 99)

    def test_a_given_seed_stays_when_making_does_not_start(self):
        self.w.instructions.seed.setValue(888)
        with patch.object(self.w, "video_backend", return_value=("wan14", "")):
            with patch("moviemaker.getting_started.video_model_blocked", return_value="この PC の GPU では作れません。"):
                self.assertIsNone(self.send("海辺に波が寄せる 4秒"))
            self.assertEqual(self.send("海辺に波が寄せる 4秒").seed, 888)

    def test_a_given_or_restored_seed_is_used_once_and_survives_a_refusal(self):
        form = self.w.instructions
        self.make("wan14i", WALK, self.art)
        used = self.send("女の人が歩く").seed
        self.finish()
        form._restore({"engine": "turbo", "prompt": "海", "seed": used})  # 欄と同じ数字を戻しても、その数字で作る
        self.assertEqual(form.take_seed(), used)
        form.seed.setFocus()  # 欄に入って出ただけでは、自分で入れた扱いにしない
        form.prompt.setFocus()
        self.assertNotEqual(form.take_seed(), used)
        form.seed.setValue(777)
        self.send("手を振る 4秒 7fps")  # 断られる依頼
        self.assertEqual(self.send("ゆっくり手を振る 4秒").seed, 777)

    def test_ordinary_requests_are_still_sent_as_written(self):
        self.make("wan14i", WALK, self.art)
        for text in ("別案の衣装を着た女の人が歩く", "作り直した家の前で手を振る", "再生成された森が広がる"):
            with self.subTest(text=text):
                request = self.send(text)
                self.finish()
                self.assertEqual((request.prompt, request.seed), (text, self.w.instructions.seed.value()))


NOTHING_YET = "選択中の生成モデルで作り直せる依頼がまだ無いため、まず資料絵の動きを書いて送信してください（例: ゆっくり手を振る 4秒）。"


class TestNothingToRemake(Case):
    WORDS = ("別案", "作り直し", "別案 夜にして", "作り直し: 夜にして", "再生成", "再生成 夜にして")

    def check(self, words=WORDS, reply=NOTHING_YET):
        for engine in PICTURE_ENGINES:
            self.choose(engine)
            for text in words:
                with self.subTest(engine=engine, text=text):
                    self.assertIsNone(self.send(text))
                    self.assertEqual(self.reply(), reply)

    def test_first_message(self):
        self.w.artwork = self.art
        self.check()
        # 資料絵を選んでいなくても、選ぶ窓を開かずに伝える
        self.w.artwork = ""
        self.check()

    def test_same_condition_without_a_previous_request(self):
        self.w.artwork = self.art
        self.check(("同じ条件で生成", "同じ依頼で生成", "モデルを替えて再生成"),
                   "資料絵と依頼文を送ると、モデルを替えて同じ条件で生成できます。")

    def test_after_a_new_project(self):
        self.make("wan14i", WALK, self.art)
        self.w.set_project(Project([]))
        self.assertEqual(self.w.artwork, self.art)
        # 「再生成」だけの文は、資料絵を使った最後の依頼を作り直す今の動きのまま
        self.check(tuple(x for x in self.WORDS if x != "再生成"))

    def test_after_a_video_made_without_a_picture(self):
        self.make("wan14", "夕暮れの海岸に波が寄せる")
        self.w.artwork = self.art
        self.check()

    def test_after_a_portrait(self):
        self.make("wan14i", WALK, self.art)
        self.w.start_instruction(Request("左を見る", None, 4, 24, str(self.root / "p.mp4"),
                                         engine="portrait", reference=self.art, plan=object()))
        self.finish()
        self.check(("別案", "作り直し", "別案 夜にして"))

    def test_the_reply_tells_what_works(self):
        self.w.artwork = self.art
        self.choose("wan14i")
        self.assertEqual(self.send("ゆっくり手を振る 4秒").seconds, 4)


class TestSameConditionWithoutPicture(Case):
    WORDS = ("同じ条件で生成", "同じ依頼で生成", "モデルを替えて再生成")

    def test_previous_request_is_made_again(self):
        for text in self.WORDS:
            with self.subTest(text=text):
                first = self.make("wan14", "生成: " + WALK + "。3秒")
                again = self.send(text)
                self.assertIsNotNone(again, self.reply())
                self.finish()
                self.assertEqual((again.prompt, again.seconds, again.seed, again.engine, again.reference, again.size, again.fps),
                                 (WALK, 3, first.seed, "wan14", "", first.size, first.fps))
        # 変えた条件（シードと寸法）も持ち越し、fps は今選んでいる物を使う
        self.w.start_tab_instruction(Request("灯台", None, 5, 16, str(self.root / "t.mp4"), size=(480, 832), engine="wan14", seed=77))
        self.finish()
        self.w.output_rate.setCurrentIndex(self.w.output_rate.findData(30))
        again = self.send("同じ条件で生成")
        self.assertEqual((again.prompt, again.seconds, again.seed, again.size, again.fps), ("灯台", 5, 77, (480, 832), 30))

    def test_older_request_with_a_picture_does_not_get_in_the_way(self):
        self.make("wan14i", "手を振る", self.art)
        self.make("wan14", WALK)
        self.assertEqual(self.send("同じ条件で生成").prompt, WALK)

    def test_simple_animation_is_made_with_the_chosen_model(self):
        self.choose("wan14")
        self.w.start_tab_instruction(Request("赤いボールが右へ", self.art, 3, 30, str(self.root / "s.mp4"), seed=7, subject="person"))
        self.finish()
        again = self.send("モデルを替えて再生成")
        self.assertEqual((again.prompt, again.seconds, again.seed, again.engine, again.size, again.source, again.subject),
                         ("赤いボールが右へ", 3, 7, "wan14", (832, 480), None, None))

    def test_nothing_to_make_again(self):
        self.choose("wan14")
        for text in self.WORDS:
            with self.subTest(text=text):
                self.assertIsNone(self.send(text))
                self.assertEqual(self.reply(), "作り直す前の依頼がまだ無いため、まず作りたい動画の内容を書いて送信してください（例: 猫が歩く 4秒）。")

    def test_refusals(self):
        first = self.make("wan14i", WALK + " 8秒", self.art)
        self.choose("wan14")
        for text in self.WORDS:
            self.assertIsNone(self.send(text))
            self.assertEqual(self.reply(), "資料絵を受け取れる動画モデルを選んでください。")
        self.w.start_tab_instruction(Request(WALK, None, first.seconds, 30, str(self.root / "s.mp4")))
        self.finish()
        self.assertEqual(self.send("同じ条件で生成").seconds, 8)
        self.finish()
        with patch.object(self.w, "job", object()):
            self.assertIsNone(self.send("同じ条件で生成"))
            self.assertIn("書き出しが終わってから", self.reply())

    def test_variant_words_keep_their_way(self):
        first = self.make("wan14", WALK)
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(self.root / "alt.mp4"), "")):
            for number, (text, prompt) in enumerate((("再生成", WALK), ("別案", WALK), ("作り直し 夜にして", WALK + "。夜にして")), 1):
                again = self.send(text)
                self.finish()
                self.assertEqual((again.prompt, again.seed), (prompt, first.seed + number))

    def test_variant_of_a_long_request_keeps_its_length(self):
        old = Request(WALK, None, 8, 16, str(self.root / "old.mp4"), size=(640, 360), engine="wan14", seed=7)
        self.choose("wan14")
        for text, prompt, seconds in (("再生成", WALK, 8), ("別案 夜にして", WALK + "。夜にして", 8), ("別案 2秒後に振り向く", WALK + "。2秒後に振り向く", 8),
                                      ("再生成 5秒", WALK, 5), ("別案 夜にして。3秒", WALK + "。夜にして", 3), ("別案 10秒数える。4秒", WALK + "。10秒数える", 4)):
            with self.subTest(text=text):
                self.w.last_request = old
                again = self.send(text)
                self.assertIsNotNone(again, self.reply())
                self.finish()
                self.assertEqual((again.prompt, again.seconds, again.engine, again.seed), (prompt, seconds, "wan14", 8))
        for text, refusal in (("再生成 2.5秒", "整数"), ("再生成 0秒", "1〜180秒"), ("再生成 " + "1" * 5000 + "秒", "1〜180秒")):
            with self.subTest(text=text[:20]):
                self.w.last_request = old
                self.assertIsNone(self.send(text))
                self.assertIn(refusal, self.reply())

    def test_length_added_to_a_text_only_request_is_used(self):
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(self.root / "alt.mp4"), "")):
            for engine, seconds, wrong, limit in (("wan14", 5, 181, 180), ("turbo", 8, 181, 180)):
                self.choose(engine)
                old = Request(WALK, None, seconds, 24, str(self.root / "old.mp4"), size=(640, 360), engine=engine, seed=7)
                for text, change, length in (
                        ("再生成 3秒", "", 3), ("再生成　３秒", "", 3), ("再生成3秒", "", 3), ("別案 3秒で", "", 3), ("作り直し 3秒にして", "", 3),
                        ("作り直して 3秒", "", 3), ("別案、3秒", "", 3), ("別案を作って 3秒", "", 3), ("再生成 長さは3秒", "", 3), ("再生成 3秒でお願いします。", "", 3),
                        ("別案 夜にして 3秒", "。夜にして", 3), ("別案 夜にして  3秒", "。夜にして", 3), ("別案 3秒。夜にして", "。夜にして", 3),
                        ("別案 10秒数える 4秒", "。10秒数える", 4), ("別案 夜にして、長さは 3秒", "。夜にして", 3),
                        # 長さの指定でない秒数と、秒数の無い文は、前の依頼の長さで、文をそのまま足す
                        ("別案 2秒後に振り向く", "。2秒後に振り向く", seconds), ("別案 10秒数える", "。10秒数える", seconds), ("別案 夜にして", "。夜にして", seconds),
                        ("別案 静止する時間は 2秒", "。静止する時間は 2秒", seconds), ("別案 走り出すまで 3秒", "。走り出すまで 3秒", seconds),
                        ("別案 赤い服で 2秒、青い服で 3秒", "。赤い服で 2秒、青い服で 3秒", seconds),
                        ("別案 1秒、2秒、3秒と数える", "。1秒、2秒、3秒と数える", seconds), ("再生成", "", seconds)):
                    with self.subTest(engine=engine, text=text):
                        self.w.last_request = old
                        again = self.send(text)
                        self.assertIsNotNone(again, self.reply())
                        self.finish()
                        self.assertEqual((again.prompt, again.seconds, again.engine, again.seed), (WALK + change, length, engine, 8))
                for text in (f"再生成 {wrong}秒", "再生成 0秒", "再生成 -3秒", f"別案 夜にして {wrong}秒", "別案 夜にして 10000003秒"):
                    with self.subTest(engine=engine, text=text), \
                            patch.object(QFileDialog, "getSaveFileName", side_effect=AssertionError("保存先を選ぶ窓が開きました")):
                        self.w.last_request = old
                        self.assertIsNone(self.send(text))
                        self.assertEqual(self.reply(), f"この方式は1〜{limit}秒で指定してください。")


if __name__ == "__main__":
    unittest.main()
