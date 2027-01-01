"""文章に書いた画面の向き（縦長、正方形）のとおりの大きさで、動画を作る。"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker.chat_video import request_from_text, shape_text, shaped, shaped_size

try:
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
except ImportError:  # pragma: no cover
    QApplication = None


class ReadingTest(unittest.TestCase):
    def test_words_that_name_the_shape_are_read_and_taken_out(self):
        for text, shape, rest in (
                ("縦長で 夕暮れの海岸に白い波が打ち寄せる 4秒", "tall", "夕暮れの海岸に白い波が打ち寄せる 4秒"),
                ("縦長で夕暮れの海岸に白い波が打ち寄せる", "tall", "夕暮れの海岸に白い波が打ち寄せる"),
                ("縦長の動画で、雪が降る森 6秒", "tall", "雪が降る森 6秒"),
                ("縦型の動画にして 夜の街", "tall", "夜の街"),
                ("夕暮れの海 縦長 4秒", "tall", "夕暮れの海 4秒"),
                ("夕暮れの海を縦向きで", "tall", "夕暮れの海を"),
                ("スマホ用に縦長で 桜並木 5秒", "tall", "桜並木 5秒"),
                ("TikTok向けの縦動画で 桜並木", "tall", "桜並木"),
                ("9:16 で 夜の街 4秒", "tall", "夜の街 4秒"),
                ("９：１６の動画で 夜の街", "tall", "夜の街"),
                ("縦長の動画を作って 夕暮れの海", "tall", "夕暮れの海"),
                ("縦長で。朝の港を船が出る。嵐の海を進む", "tall", "朝の港を船が出る。嵐の海を進む"),
                ("正方形で 猫が歩く 4秒", "square", "猫が歩く 4秒"),
                ("1:1の動画で 猫が歩く", "square", "猫が歩く"),
                ("真四角の画面で 猫が歩く", "square", "猫が歩く"),
                ("横長で 猫が歩く 4秒", "wide", "猫が歩く 4秒"),
                ("16:9 で 猫が歩く", "wide", "猫が歩く"),
        ):
            with self.subTest(text=text):
                self.assertEqual(shaped(text), (shape, rest))

    def test_words_about_the_picture_are_left_alone(self):
        """絵の中身を言う言葉で、動画の向きを変えない。文からも消さない。"""
        for text in ("縦長の窓から光が差す部屋 4秒", "正方形の箱が回る", "正方形に切ったケーキ", "横向きの女性が振り返る",
                     "縦に揺れる吊り橋", "朝9:16の駅のホーム", "1対1で戦う二人の剣士", "縦長に伸びる影", "11:16 の時計",
                     "夕暮れの海岸に白い波が打ち寄せる 4秒", ""):
            with self.subTest(text=text):
                self.assertEqual(shaped(text), ("", text))

    def test_only_the_shape_leaves_nothing_to_draw(self):
        self.assertEqual(shaped("縦長の動画を作って"), ("tall", ""))
        self.assertEqual(shaped("縦長で"), ("tall", ""))

    def test_the_first_shape_wins_and_every_shape_word_is_taken_out(self):
        self.assertEqual(shaped("縦長で 猫が歩く 正方形で"), ("tall", "猫が歩く"))


class SizeTest(unittest.TestCase):
    def test_each_text_model_has_a_tall_and_a_square_size(self):
        self.assertEqual(shaped_size("turbo", "tall"), (720, 1280))
        self.assertEqual(shaped_size("turbo", "square"), (1080, 1080))
        self.assertEqual(shaped_size("wan14", "tall"), (480, 832))
        self.assertEqual(shaped_size("wan14", "square"), (624, 624))
        self.assertEqual(shaped_size("wan", "tall"), (360, 640))

    def test_wide_and_unknown_keep_the_usual_size(self):
        for engine, shape in (("turbo", "wide"), ("turbo", ""), ("simple", "tall")):
            self.assertIsNone(shaped_size(engine, shape))

    def test_the_sizes_are_ones_the_models_can_make(self):
        """Wan は、縦横とも 16 の倍数に限られる。AI 作画は、8 の倍数に縮めて描く。"""
        from moviemaker.chat_video import SHAPED
        for engine, sizes in SHAPED.items():
            for shape, (width, height) in sizes.items():
                with self.subTest(engine=engine, shape=shape):
                    self.assertEqual((width % 8, height % 8), (0, 0))
                    self.assertTrue(height > width if shape == "tall" else height == width)

    def test_a_picture_model_takes_the_size_closest_to_the_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "a.mp4"
            for text, engine, size, prompt in (
                    ("縦長で 猫が歩く 4秒", "wan14i", (480, 832), "猫が歩く 4秒"),
                    ("縦長で 猫が歩く 4秒", "h3", (480, 864), "猫が歩く 4秒"),
                    ("正方形で 猫が歩く", "wan14i", (640, 640), "猫が歩く"),
                    ("猫が歩く 4秒", "wan14i", (832, 480), "猫が歩く 4秒"),
            ):
                with self.subTest(text=text, engine=engine):
                    req = request_from_text(text, out, engine=engine)
                    self.assertEqual((req.size, req.prompt, req.seconds), (size, prompt, 4))

    def test_a_picture_model_is_not_started_with_only_the_shape(self):
        from moviemaker.chat_video import NO_PICTURE_NOTICE
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(ValueError, NO_PICTURE_NOTICE[:12]):
            request_from_text("縦長の動画を作って", Path(folder) / "a.mp4", engine="wan14i")

    def test_the_shape_is_told_only_when_it_is_not_wide(self):
        self.assertEqual(shape_text((1280, 720)), "")
        self.assertEqual(shape_text((720, 1280)), "縦 720×1280")
        self.assertEqual(shape_text((1080, 1080)), "正方形 1080×1080")


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class EditorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from moviemaker import getting_started
        from moviemaker.desktop import Editor
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for name, value in (("needs_setup", False), ("ai_state", ("gpu", "")),
                            ("video_model_blocked", ""), ("wan_download", None)):
            fixed = patch.object(getting_started, name, return_value=value)
            fixed.start()
            self.addCleanup(fixed.stop)
        for name in ("model_ready", "translator_ready"):  # 取得済みのモデルの有無を、動かす PC に任せない
            fixed = patch(f"moviemaker.first_setup.{name}", return_value=True)
            fixed.start()
            self.addCleanup(fixed.stop)
        self.editor = Editor(QSettings(str(Path(self.tmp.name) / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(self.editor.close)

    def choose(self, engine):
        self.editor.video_mode.setCurrentIndex(self.editor.video_mode.findData(engine))
        self.assertEqual(self.editor.video_mode.currentData(), engine)

    def send(self, text):
        with patch.object(self.editor, "start_instruction") as start:
            self.editor.chat.input.setPlainText(text)
            self.editor.chat.send()
        return start

    def test_a_tall_movie_is_made_when_the_text_asks_for_one(self):
        for engine, size in (("turbo", (720, 1280)), ("wan14", (480, 832))):
            with self.subTest(engine=engine):
                self.choose(engine)
                req = self.send("縦長で 夕暮れの海岸に白い波が打ち寄せる 4秒").call_args.args[0]
                self.assertEqual((req.engine, req.size, req.seconds), (engine, size, 4))
                self.assertEqual(req.prompt, "夕暮れの海岸に白い波が打ち寄せる 4秒")

    def test_a_square_movie_is_made_when_the_text_asks_for_one(self):
        self.choose("turbo")
        req = self.send("正方形で 夕暮れの海岸に白い波が打ち寄せる").call_args.args[0]
        self.assertEqual((req.size, req.prompt), ((1080, 1080), "夕暮れの海岸に白い波が打ち寄せる"))

    def test_a_movie_stays_wide_without_a_word_about_the_shape(self):
        self.choose("turbo")
        req = self.send("縦長の窓から光が差す部屋").call_args.args[0]
        self.assertEqual((req.size, req.prompt), ((1280, 720), "縦長の窓から光が差す部屋"))

    def test_the_shape_is_not_counted_as_an_event(self):
        """長さを書かない文は、出来事 1 つに 4 秒ずつ取る。向きの言葉で、長さを増やさない。"""
        self.choose("turbo")
        req = self.send("縦長で。夕暮れの海岸に白い波が打ち寄せる").call_args.args[0]
        self.assertEqual((req.size, req.seconds), ((720, 1280), 4))

    def test_a_picture_model_draws_its_first_picture_tall(self):
        self.choose("wan14i")
        req = self.send("縦長で 夕暮れの海岸に白い波が打ち寄せる 4秒").call_args.args[0]
        self.assertEqual((req.engine, req.size, req.reference), ("wan14i", (480, 832), ""))
        self.assertEqual(req.prompt, "夕暮れの海岸に白い波が打ち寄せる 4秒")

    def test_only_the_shape_is_refused_with_what_to_write(self):
        self.choose("turbo")
        start = self.send("縦長の動画を作って")
        start.assert_not_called()
        self.assertIn("何を映すかを書いてください", self.editor.conversation.entries[-1]["content"])

    def test_making_again_can_change_the_shape(self):
        """「再生成 縦長で」は、前の文のまま、向きだけを変える。向きの言葉を、絵の指示に足さない。"""
        from moviemaker.instruction import Request
        self.choose("turbo")
        editor = self.editor
        editor.last_request = Request("夕暮れの海岸に白い波が打ち寄せる", None, 4, 24, str(Path(self.tmp.name) / "a.mp4"),
                                      size=(1280, 720), engine="turbo", seed=7)
        editor.last_video = str(Path(self.tmp.name) / "a.mp4")
        Path(editor.last_video).write_bytes(b"x")
        req = self.send("再生成 縦長で").call_args.args[0]
        self.assertEqual((req.size, req.prompt, req.seed), ((720, 1280), "夕暮れの海岸に白い波が打ち寄せる", 8))

    def test_the_reply_names_the_shape(self):
        self.choose("turbo")
        editor = self.editor
        with patch("moviemaker.desktop.InstructionJob"), patch.object(editor, "_can_move", return_value=False):
            editor.chat.input.setPlainText("縦長で 夕暮れの海岸に白い波が打ち寄せる 4秒")
            editor.chat.send()
        started = [entry["content"] for entry in editor.conversation.entries if entry["content"].startswith("作成中")]
        self.assertEqual(len(started), 1, editor.conversation.entries)
        self.assertIn("4秒  縦 720×1280  シード", started[0])


class GuideTest(unittest.TestCase):
    def test_the_start_note_tells_how_to_ask_for_a_tall_movie(self):
        from moviemaker.welcome import NOTE
        self.assertIn("「縦長で」", NOTE)

    def test_the_guide_tells_to_write_the_shape(self):
        from moviemaker import chat_guide
        self.assertIn("「縦長で」", chat_guide.answer("縦の動画を作りたい") or "")


if __name__ == "__main__":
    unittest.main()
