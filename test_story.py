import os
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from moviemaker.story import (ENGINES, Story, Shot, SAMPLE, parse_plan, direction, duration, visual,
                                  visual_path, produce)
    from moviemaker.story_view import StoryView
    from moviemaker.desktop import Editor, create_application
    from PySide6.QtCore import QSettings
except ModuleNotFoundError as exc:
    if not exc.name.startswith("PySide6"):
        raise
    Story = None


@unittest.skipUnless(Story, "Needs PySide6")
class StoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_script_timing(self):
        shots = parse_plan("|猫が歩く | 雨だ。|\n2. 猫が止まる｜誰だろう。", SAMPLE, 9, 2)
        self.assertEqual([s.seconds for s in shots], [5, 4])
        self.assertEqual(shots[0].fx, "雨と足音")
        self.assertEqual(shots[1].words, "誰だろう。")
        self.assertEqual(duration("１分のアニメ"), 60)
        self.assertEqual(direction("無音で字幕なし"), dict(mood="なし", voice=False, subtitles=False))
        with self.assertRaises(ValueError):
            parse_plan("", SAMPLE, 30, 6)

    def test_unusable_rows_use_requested_scene(self):
        shots = parse_plan("朝の海 | 朝です。\n短い台詞 | 遠くへ",
                           "夕暮れの海。白い灯台が光る4秒の映像。", 4, 2)
        self.assertIn("夕暮れ",shots[0].action)
        self.assertIn("灯台",shots[1].action)
        self.assertTrue(all(s.words for s in shots))

    def test_revise_one_scene(self):
        first = Shot("東京", "朝")
        second = Shot("大阪", "夜")
        story = Story("旅", (first,second))
        written = []
        def generate(req, filename, check, stage):
            written.append(req.prompt)
            Path(filename).write_bytes(b"fixture")
        with patch("moviemaker.story.generate", generate), patch("moviemaker.story.require_decodable_video"):
            def make(s):
                return [visual(s, item, self.folder, lambda:None, lambda _:None) for item in s.shots]
            a = make(story)
            b = make(replace(story, shots=(replace(first,words="夕方"),replace(second,action="京都"))))
            self.assertEqual(len(written),3)
            self.assertEqual(a[0],b[0])
            self.assertNotEqual(a[1],b[1])
            self.assertTrue(a[1].exists())

    def test_story_roundtrip_and_invalid_duration(self):
        story = Story(SAMPLE,(Shot("夜"),))
        path = self.folder/"短編.story.json"
        story.save(path)
        self.assertEqual(story, Story.load(path))
        with self.assertRaises(ValueError):
            replace(story,shots=(Shot("朝", seconds=0),)).save(path)
        self.assertEqual(story, Story.load(path))

    def test_reference_shot(self):
        from moviemaker.ai_movie import frame_count
        self.assertEqual(frame_count("vace", 5), 81)
        ref = self.folder / "資料.png"
        shot = Shot("横を向いて微笑む")
        story = Story("test", (shot,), engine="vace", reference=str(ref))
        with self.assertRaisesRegex(ValueError, "資料絵"):
            visual(story, shot, self.folder, lambda: None, print)
        ref.write_bytes(b"first")
        path = visual_path(story, shot, self.folder)
        ref.write_bytes(b"second")
        self.assertNotEqual(path, visual_path(story, shot, self.folder))
        with patch("moviemaker.story.generate", side_effect=RuntimeError("worker")) as gen:
            with self.assertRaisesRegex(RuntimeError, "worker"):
                visual(story, shot, self.folder, lambda: None, print)
            req = gen.call_args.args[0]
            self.assertEqual((req.engine, req.reference), ("vace", str(ref.resolve())))
        dest = self.folder / "test.story.json"
        story.save(dest)
        self.assertEqual(Story.load(dest), story)

    def test_turbo_drawing_size_is_shown(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.engine.setCurrentText(ENGINES["turbo"])
        self.assertFalse(d.engine_info.isHidden())
        self.assertIn("作画 320×176 → 出力 1280×720 に拡大", d.engine_info.text())
        self.assertIn("確認用", d.engine_info.text())
        d.canvas.setCurrentText("縦 9:16")
        self.assertIn("作画 176×320 → 出力 720×1280 に拡大", d.engine_info.text())
        d.engine.setCurrentText(ENGINES["standard"])
        self.assertIn("作画 288×512 → 出力 720×1280 に拡大", d.engine_info.text())
        self.assertNotIn("確認用", d.engine_info.text())
        d.engine.setCurrentText(ENGINES["wan"])
        self.assertTrue(d.engine_info.isHidden())
        d.saved = d.snapshot()

    def test_editor_rows(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.brief.setPlainText("12秒の旅")
        self.assertEqual(d.duration.value(),12)
        d.set_rows([Shot("沖縄"),Shot("東京")])
        d.move_row(1)
        self.assertEqual(d.snapshot().shots[0].action, "東京")
        d.delete()
        d.add()
        self.assertEqual(d.summary.text(), "2 場面  /  10 秒")
        d.saved = d.snapshot()
        d.reject()
