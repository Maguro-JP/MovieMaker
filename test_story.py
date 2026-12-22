import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
import wave
from dataclasses import replace
from unittest.mock import patch
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from moviemaker.story import (ENGINES, Story, Shot, SAMPLE, anchors, parse_plan, direction, duration, visual,
                                  visual_path, produce, write_plan)
    from moviemaker.chat import story_command
    from moviemaker.story_view import StoryView
    from moviemaker.desktop import Editor, create_application
    from PySide6.QtCore import QSettings
except ModuleNotFoundError as exc:
    if not exc.name.startswith("PySide6"):
        raise
    Story = None

from moviemaker.pipeline import find_ffmpeg

try:
    FFMPEG = find_ffmpeg()
except RuntimeError:
    FFMPEG = None


def ffmpeg(*args):
    subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-y", *map(str, args)], check=True)


def silent_worker(config, check, progress):
    """音声の AI 処理の代わりに、指定の長さの無音を書く。"""
    for item in config["items"]:
        with wave.open(item["path"], "wb") as f:
            f.setnchannels(2)
            f.setsampwidth(2)
            f.setframerate(48000)
            f.writeframes(bytes(4 * 48000 * item["seconds"]))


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

    def test_duration_adds_minutes_and_seconds(self):
        for brief, seconds in (("1分30秒の動画。犬が海で遊ぶ", 90), ("１分 ３０秒の旅", 90), ("2分半のアニメ", 150),
                               ("2分の動画", 120), ("45秒", 45), ("5分後に雨が降る10秒の動画", 10),
                               ("1分30秒後に雨が降る20秒の動画", 20), ("旅", 30)):
            with self.subTest(brief):
                self.assertEqual(duration(brief), seconds)

    def test_length_words_stay_out_of_scenes(self):
        cases = {
            "1分30秒の動画。犬が海で遊ぶ": ["犬が海で遊ぶ"],
            "2分半のアニメを作ってください。犬が海で遊ぶ": ["犬が海で遊ぶ"],
            "15秒で犬が走る動画を作って": ["犬が走る動画"],
            "3分の動画 桜": ["桜"],
            "犬が10秒間走る": ["犬が走る"],
            "長さは30秒です。犬が走る": ["犬が走る"],
            "犬が走る。15秒でお願いします": ["犬が走る"],
            "海で犬が走る動画を30秒で作って": ["海で犬が走る動画"],
            "30秒はしる犬": ["はしる犬"],
            "5分後に雨が降る": ["5分後に雨が降る"],
            "30秒の動画を作って": ["動画"],
            "30秒": ["映像"],
            SAMPLE: ["雨の降る東京を舞台に", "黒猫が路地裏を歩き", "少女と出会う"],
        }
        for brief, parts in cases.items():
            with self.subTest(brief):
                self.assertEqual(anchors(brief), parts)
        for shot in parse_plan("承知しました。", "1分30秒の動画。犬が海で遊ぶ", 90, 18):
            self.assertNotRegex(shot.action + shot.words, r"秒|分|動画")
        shots = parse_plan("15秒で犬が走る | 15秒で犬が走る\n1分の動画、犬が座る | あと5分だよ",
                           "15秒で犬が走る動画を作って", 15, 2)
        self.assertEqual([(s.action, s.words) for s in shots],
                         [("犬が走る", "犬が走る"), ("犬が座る", "あと5分だよ")])

    def test_rows_without_words_are_kept(self):
        shots = parse_plan("| 犬が海で遊ぶ | |\n2. 犬が砂浜で眠る |", "犬の一日", 10, 2)
        self.assertEqual([(s.action, s.words) for s in shots], [("犬が海で遊ぶ", ""), ("犬が砂浜で眠る", "")])

    def test_revision_does_not_leak_instructions(self):
        def revise(answer, words, note="猫を白くして"):
            brief = f"この一場面のみを修正。元の映像：夜の路地を黒猫が歩く。修正内容：{note}。台詞：{words}"
            shot = parse_plan(answer, brief, 5, 1)[0]
            return shot.action, shot.words
        new = "夜の路地を白い猫が歩く"
        long = "これは五秒の場面には長すぎるけれど利用者が自分で書いた大切な台詞なので残す"
        self.assertEqual(revise(new + " |", ""), (new, ""))
        self.assertEqual(revise(new + " |", "静かな夜"), (new, "静かな夜"))
        self.assertEqual(revise(new + " |", long), (new, long))
        self.assertEqual(revise(new + " | あと5分だ", "あと5分だ"), (new, "あと5分だ"))
        self.assertEqual(revise(new + " | 修正内容：猫を白くして", "静かな夜"), (new, "静かな夜"))
        # 使える案が無いときは、依頼文をつないだ案も、元のままの案も出さない。
        for answer in ("承知しました。", "朝の路地を白い猫が歩く | おはよう",
                       "この一場面のみを修正 | 夜", "元の映像：夜の路地 | 夜"):
            with self.subTest(answer), self.assertRaisesRegex(ValueError, "修正案"):
                revise(answer, "静かな夜")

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

    def test_narration_is_checked_before_visuals(self):
        story = Story("旅", (Shot("東京", "長い台詞", 1),))
        called = []
        def worker(config, check, progress):
            called.append("音声")
            raise ValueError("場面 1 の読み上げが長すぎます。")
        with patch("moviemaker.story.worker", worker), \
                patch("moviemaker.story.visual", lambda *_: called.append("映像") or self.folder):
            with self.assertRaisesRegex(ValueError, "場面 1"):
                produce(story, self.folder, lambda: None, lambda _: None)
        self.assertEqual(called, ["音声"])

    def test_old_sped_up_narration_is_not_reused(self):
        from moviemaker.story import key
        shot = Shot("東京", "長い台詞", 1)
        (self.folder/"素材").mkdir()
        (self.folder/"素材"/f"voice-{key(shot.words, shot.fx, shot.seconds)}.wav").write_bytes(b"old")
        with patch("moviemaker.story.worker", side_effect=RuntimeError("合成")) as worker, \
                patch("moviemaker.story.visual", return_value=self.folder):
            with self.assertRaisesRegex(RuntimeError, "合成"):
                produce(Story("旅", (shot,), mood="なし"), self.folder, lambda: None, lambda _: None)
        self.assertEqual(len(worker.call_args.args[0]["items"]), 1)

    def test_story_roundtrip_and_invalid_duration(self):
        story = Story(SAMPLE,(Shot("夜"),))
        path = self.folder/"短編.story.json"
        story.save(path)
        self.assertEqual(story, Story.load(path))
        with self.assertRaises(ValueError):
            replace(story,shots=(Shot("朝", seconds=0),)).save(path)
        self.assertEqual(story, Story.load(path))

    def test_turbo_scene_made_by_blending_is_not_reused(self):
        # 前の版が絵の重ね合わせで作った SD-Turbo の場面（二重像が残る）を、使い回さない。
        from moviemaker.story import key, visual_prompt
        shot = Shot("海辺を歩く猫")
        for engine in ("turbo", "standard"):
            with self.subTest(engine=engine):
                story = Story("test", (shot,), engine=engine)
                old = key(visual_prompt(story, shot), story.engine, story.seed, shot.take, shot.seconds)
                self.assertNotEqual(visual_path(story, shot, self.folder).name, f"scene-{old}.mp4")
        # 作り方が変わっていない方式の場面は、今までの名前のまま再利用する。
        story = Story("test", (shot,), engine="wan")
        old = key(visual_prompt(story, shot), story.engine, story.seed, shot.take, shot.seconds)
        self.assertEqual(visual_path(story, shot, self.folder).name, f"scene-{old}.mp4")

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

    def test_first_download_size_of_the_script_model_comes_from_its_definition(self):
        from moviemaker import chat_worker
        from moviemaker.video_model_store import format_size
        d = StoryView(None)
        self.addCleanup(d.deleteLater)
        self.assertIn(f"AI 脚本の初回は約 {format_size(chat_worker.DEFAULT_BYTES)} を取得します。", d.status.text())
        self.assertIn("約 1.5 GB", d.status.text())
        with patch.object(chat_worker, "DEFAULT_BYTES", 2_600_000_000):
            other = StoryView(None)
            self.addCleanup(other.deleteLater)
            self.assertIn("約 2.6 GB", other.status.text())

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

    def make_source(self, name, codec, size="320x180"):
        path = self.folder/name
        ffmpeg("-f", "lavfi", "-i", f"testsrc=size={size}:rate=24:duration=0.5", *codec, path)
        return path

    @unittest.skipUnless(FFMPEG, "ffmpeg が必要")
    def test_replacement_formats_can_be_exported(self):
        # 選択画面で選べる形式は、どれも最後まで書き出せる
        cases = (
            ("vp8.webm", ("-c:v", "libvpx", "-pix_fmt", "yuv420p"), "320x180"),
            ("prores.mov", ("-c:v", "prores_ks"), "320x180"),
            ("theora.mkv", ("-c:v", "libtheora", "-pix_fmt", "yuv420p"), "320x180"),
            ("h264.mp4", ("-c:v", "libx264", "-pix_fmt", "yuv420p"), "320x180"),
            ("odd.webm", ("-c:v", "libvpx", "-pix_fmt", "yuv420p"), "321x181"),
        )
        for name, codec, size in cases:
            with self.subTest(name), patch("moviemaker.story.worker", silent_worker):
                source = self.make_source(name, codec, size)
                story = Story("test", (Shot("a", seconds=1, source=str(source)),), mood="なし", voice=False)
                output = produce(story, self.folder/source.stem, lambda: None, lambda _: None)
                # 1 秒 × 24 コマ。素材は 0.5 秒なので、繰り返しも確かめる
                raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(output), "-map", "0:v:0", "-map", "0:a:0",
                                      "-f", "framecrc", "-"], capture_output=True, text=True, check=True).stdout
                frames = [line for line in raw.splitlines() if line.startswith("0,")]
                self.assertEqual(len(frames), 24)
                self.assertIn("\n1,", raw)

    @unittest.skipUnless(FFMPEG, "ffmpeg が必要")
    def test_replacement_without_video_stops_before_generating(self):
        audio = self.folder/"音声だけ.mp4"
        ffmpeg("-f", "lavfi", "-i", "sine=duration=0.5", "-c:a", "aac", audio)
        story = Story("test", (Shot("a", seconds=1), Shot("b", seconds=1, source=str(audio))),
                      mood="なし", voice=False)
        with patch("moviemaker.story.generate", side_effect=AssertionError("生成を始めた")), \
                patch("moviemaker.story.worker", silent_worker):
            with self.assertRaisesRegex(ValueError, "音声だけ.mp4.*映像"):
                produce(story, self.folder/"out", lambda: None, lambda _: None)

    @unittest.skipUnless(FFMPEG, "ffmpeg が必要")
    def test_pick_refuses_file_without_video(self):
        audio = self.folder/"音声だけ.mp4"
        ffmpeg("-f", "lavfi", "-i", "sine=duration=0.5", "-c:a", "aac", audio)
        video = self.make_source("vp8.webm", ("-c:v", "libvpx", "-pix_fmt", "yuv420p"))
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.set_rows([Shot("沖縄")])
        with patch("moviemaker.story_view.QFileDialog.getOpenFileName", return_value=(str(audio), "")):
            d.pick()
        self.assertEqual(d.sources[0], ("", 0))
        self.assertIn("映像", d.status.text())
        with patch("moviemaker.story_view.QFileDialog.getOpenFileName", return_value=(str(video), "")):
            d.pick()
        self.assertEqual(d.sources[0], (str(video), 0))


    def test_wan_scene_over_five_seconds_is_refused_before_work(self):
        """81 コマ（16 fps で 5 秒分）を超える場面は、引き伸ばさずに断る。"""
        (self.folder/"資料.png").write_bytes(b"ref")
        shots = (Shot("歩く"), Shot("走る", seconds=6), Shot("跳ぶ", seconds=10))
        started = AssertionError("生成が始まりました")
        for engine in ("wan", "vace", "vace_cpu"):
            with self.subTest(engine=engine), patch("moviemaker.story.generate", side_effect=started) as gen:
                story = Story("旅", shots, engine=engine, reference=str(self.folder/"資料.png"))
                with self.assertRaisesRegex(ValueError, "場面 2、3 .*5 秒まで"):
                    produce(story, self.folder/"out", lambda: None, lambda _: None)
                with self.assertRaisesRegex(ValueError, "場面 2 .*5 秒まで"):
                    produce(story, self.folder/"out", lambda: None, lambda _: None, selected=1)
                gen.assert_not_called()
                # 以前に保存した長い場面の脚本は、直せるように開ける
                path = self.folder/f"{engine}.story.json"
                story.save(path)
                self.assertEqual(Story.load(path), story)

    def test_scene_length_limit_keeps_allowed_scenes(self):
        source = self.folder/"素材.mp4"
        source.write_bytes(b"fixture")
        def generate(req, filename, check, stage):
            Path(filename).write_bytes(b"fixture")
        with patch("moviemaker.story.generate", generate), patch("moviemaker.story.require_decodable_video"), \
                patch("moviemaker.story.source_codec", return_value="h264"):
            for engine, shot in (("wan", Shot("歩く")), ("turbo", Shot("歩く", seconds=10)),
                                 ("standard", Shot("歩く", seconds=10)),
                                 ("wan", Shot("歩く", seconds=10, source=str(source)))):
                with self.subTest(engine=engine, seconds=shot.seconds):
                    # 長い場面がほかにあっても、選んだ場面だけを作れる
                    story = Story("旅", (shot, Shot("走る", seconds=8)), engine=engine)
                    self.assertTrue(produce(story, self.folder, lambda: None, lambda _: None, selected=0).is_file())

    @unittest.skipUnless(FFMPEG, "ffmpeg が必要")
    def test_finished_long_scenes_can_be_exported_again(self):
        """映像が素材に残っている場面は作り直さないので、上限より長くても書き出せる。"""
        started = AssertionError("生成が始まりました")
        for engine in ("wan", "vace"):
            folder = self.folder/engine
            folder.mkdir()
            (folder/"資料.png").write_bytes(b"ref")
            story = Story("旅", (Shot("歩く", "行こう", seconds=8), Shot("走る", seconds=5)), engine=engine,
                          reference="資料.png", mood="なし", voice=False)
            made = [visual_path(story, shot, folder) for shot in story.shots]
            for shot, path in zip(story.shots, made):
                path.parent.mkdir(exist_ok=True)
                ffmpeg("-f", "lavfi", "-i", f"color=blue:s=64x64:r=24:d={shot.seconds}", "-pix_fmt", "yuv420p", path)
            with self.subTest(engine=engine), patch("moviemaker.story.generate", side_effect=started) as gen, \
                    patch("moviemaker.story.worker", silent_worker):
                # 字幕・つなぎだけを変えた書き出し直し
                for changed in (story, replace(story, subtitles=False), replace(story, join="クロスフェード")):
                    output = produce(changed, folder, lambda: None, lambda _: None)
                    self.assertTrue(output.is_file())
                # 「この場面を生成」は、作成済みの映像をそのまま返す
                self.assertEqual(produce(story, folder, lambda: None, lambda _: None, selected=0), made[0].resolve())
                # 映像がまだ無い長い場面（テイクを替えた場面）は、作り始める前に断る
                retake = replace(story, shots=(replace(story.shots[0], take=1), story.shots[1]))
                for selected in (None, 0):
                    with self.assertRaisesRegex(ValueError, "場面 1 .*5 秒まで"):
                        produce(retake, folder, lambda: None, lambda _: None, selected=selected)
                gen.assert_not_called()

    def test_plan_splits_scenes_to_fit_engine(self):
        def worker(config, check, progress):
            Path(config["output"]).write_text("港を船が進む | 朝です", encoding="utf8")
        with patch("moviemaker.story.worker", side_effect=worker) as run:
            def lengths(seconds, engine):
                return [s.seconds for s in write_plan("港を船が進む", seconds, lambda: None, lambda _: None, engine=engine)]
            for seconds in range(3, 151):
                plan = lengths(seconds, "wan")
                self.assertEqual((sum(plan), max(plan) <= 5, len(plan) <= 30), (seconds, True, True))
            self.assertEqual(lengths(12, "turbo"), [6, 6])
            run.reset_mock()
            with self.assertRaisesRegex(ValueError, "150 秒まで"):
                lengths(151, "wan")
            run.assert_not_called()

    def test_view_limits_scene_length_by_engine(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.set_rows([Shot("沖縄"), Shot("東京", seconds=8), Shot("京都", seconds=8, source="a.mp4")], refresh=False)
        def limits():
            return [d.table.cellWidget(i, 3).maximum() for i in range(3)]
        self.assertEqual(limits(), [10, 10, 10])
        d.engine.setCurrentText(ENGINES["wan"])
        # 入力済みの秒数は、黙って縮めない
        self.assertEqual(limits(), [5, 8, 10])
        self.assertEqual([s.seconds for s in d.snapshot().shots], [5, 8, 8])
        with self.assertRaisesRegex(ValueError, "1〜5"):
            story_command(d, "1場面目を6秒")
        with patch.object(d, "refresh_boards"), patch("moviemaker.story_view.source_codec", return_value="h264"), \
                patch("moviemaker.story_view.QFileDialog.getOpenFileName", return_value=("b.mp4", "")):
            d.table.setCurrentCell(0, 1)
            d.pick()
        self.assertEqual(limits(), [10, 8, 10])
        d.engine.setCurrentText(ENGINES["turbo"])
        self.assertEqual(limits(), [10, 10, 10])
        d.saved = d.snapshot()
        d.reject()


    def test_view_tells_the_scene_length_limit_when_the_engine_changes(self):
        from PySide6.QtGui import QImage
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.set_rows([Shot("沖縄"), Shot("東京", seconds=8), Shot("京都", seconds=8, source="a.mp4")], refresh=False)
        box = d.table.cellWidget(1, 3)
        self.assertEqual(box.toolTip(), "")
        d.engine.setCurrentText(ENGINES["wan"])
        # 替えたその場で、どの場面が、なぜ作れないか、次に何をすればよいかを知らせる
        self.assertRegex(d.status.text(), "場面 2 が長すぎます。Wan 2.1 動画 の場面は 5 秒までです。.*短くするか、場面を分けて")
        self.assertIn("5 秒まで", box.toolTip())
        self.assertEqual(d.table.cellWidget(2, 3).toolTip(), "")
        # 上限以下に直したら、長い秒数をまた入れられないようにする
        box.setValue(7)
        self.assertEqual(box.maximum(), 7)
        box.setValue(5)
        self.assertEqual(box.maximum(), 5)
        box.setValue(8)
        self.assertEqual(box.value(), 5)
        with self.assertRaisesRegex(ValueError, "Wan 2.1 動画 の場面は 5 秒までです。.*1〜5 秒"):
            story_command(d, "2場面目を8秒")
        self.assertEqual(story_command(d, "2場面目を4秒"), "2場面目を更新しました。")
        # 上限を超える場面が無ければ、状況の文を変えない
        d.engine.setCurrentText(ENGINES["turbo"])
        d.status.setText("前の文")
        d.engine.setCurrentText(ENGINES["wan"])
        self.assertEqual(d.status.text(), "前の文")
        # 資料絵を選んで生成方式が替わるときも知らせる
        d.engine.setCurrentText(ENGINES["turbo"])
        d.table.cellWidget(0, 3).setValue(9)
        QImage(8, 8, QImage.Format.Format_RGB32).save(str(self.folder/"資料.png"))
        d.set_reference(str(self.folder/"資料.png"))
        self.assertEqual(d.engine.currentText(), ENGINES["vace"])
        self.assertRegex(d.status.text(), "場面 1 が長すぎます。Wan VACE 資料絵 の場面は 5 秒までです。")
        d.saved = d.snapshot()
        d.reject()

    def test_opening_a_story_does_not_warn_about_the_previous_rows(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.set_rows([Shot("東京", seconds=8)], refresh=False)
        d.saved = d.snapshot()
        Story("旅", (Shot("歩く", seconds=4),), engine="wan").save(self.folder/"旅.story.json")
        d.status.setText("")
        with patch.object(d, "refresh_boards"):
            d.open_file(str(self.folder/"旅.story.json"))
        self.assertEqual(d.status.text(), "")
        d.reject()

    def test_view_refuses_a_too_long_plan_before_asking(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.set_rows([Shot("沖縄")], refresh=False)
        d.engine.setCurrentText(ENGINES["wan"])
        d.brief.setPlainText("港を船が進む")
        d.duration.setValue(160)
        with patch("moviemaker.story_view.QMessageBox.question") as ask, patch.object(d, "run") as run, \
                patch.object(d, "choose_path") as where:
            for auto in (False, True):
                d.status.setText("")
                d.plan(auto)
                self.assertIn("150 秒までです", d.status.text())
            ask.assert_not_called()
            where.assert_not_called()
            run.assert_not_called()
        d.saved = d.snapshot()
        d.reject()

    def test_view_plan_splits_scenes_for_the_selected_engine(self):
        from types import SimpleNamespace
        from PySide6.QtWidgets import QMessageBox
        def worker(config, check, progress):
            Path(config["output"]).write_text("港を船が進む | 朝です", encoding="utf8")
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        d = StoryView(w)
        d.brief.setPlainText("港を船が進む")
        d.duration.setValue(12)
        job = SimpleNamespace(check=lambda: None, message=SimpleNamespace(emit=lambda *_: None))
        with patch("moviemaker.story.worker", side_effect=worker), patch.object(d, "refresh_boards"), \
                patch.object(d, "run", side_effect=lambda fn, done: done(fn(job))), \
                patch("moviemaker.story_view.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
            for engine, expected in (("wan", [4, 4, 4]), ("vace", [4, 4, 4]), ("vace_cpu", [4, 4, 4]),
                                     ("turbo", [6, 6]), ("standard", [6, 6])):
                with self.subTest(engine=engine):
                    d.engine.setCurrentText(ENGINES[engine])
                    d.plan()
                    self.assertEqual([s.seconds for s in d.snapshot().shots], expected)
        d.saved = d.snapshot()
        d.reject()

    def short_story(self):
        """差し替え素材 1 つだけの、AI を使わずに書き出せる 1 秒の脚本。"""
        from moviemaker.pipeline import find_ffmpeg
        subprocess.run([find_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "color=blue:s=64x64:r=24:d=1",
                        "-pix_fmt", "yuv420p", str(self.folder/"元.mp4")], check=True)
        def silence(config, check, progress):
            for item in config["items"]:
                with wave.open(item["path"], "wb") as sound:
                    sound.setparams((1, 2, 48000, 0, "NONE", ""))
                    sound.writeframes(bytes(96000 * item["seconds"]))
        mock = patch("moviemaker.story.worker", silence)
        mock.start()
        self.addCleanup(mock.stop)
        return Story("青い画面", (Shot("青", seconds=1, source="元.mp4"),), mood="なし", voice=False)

    def works(self):
        return sorted(p.name for p in self.folder.glob("作品-*"))

    def test_cancelled_export_leaves_no_project_files(self):
        story = self.short_story()
        stopped = []
        def progress(text):
            if text.startswith("クリップ"):
                stopped.append(text)
        def check():
            if stopped:
                raise InterruptedError("中止")
        with self.assertRaisesRegex(InterruptedError, "中止"):
            produce(story, self.folder, check, progress)
        self.assertTrue(stopped)
        self.assertEqual(self.works(), [])
        output = produce(story, self.folder, lambda: None, lambda _: None)
        self.assertEqual(output.name, "作品-01.mp4")
        self.assertEqual(self.works(), ["作品-01.movie.json", "作品-01.mp4", "作品-01.story.json"])

    def story_window(self):
        w = Editor(settings=QSettings(str(self.folder/"ui.ini"), QSettings.Format.IniFormat))
        self.addCleanup(w.close)
        return StoryView(w)

    def wait(self, view):
        limit = time.monotonic() + 60
        while view.job and time.monotonic() < limit:
            self.app.processEvents()
            time.sleep(.01)
        self.assertIsNone(view.job)

    def open_story(self, path):
        view = self.story_window()
        view.open_file(path)
        self.wait(view)  # 絵コンテの読み込み
        return view

    def export(self, view):
        view.start_render()
        self.wait(view)

    def test_reopened_story_finds_its_latest_movie(self):
        path = self.folder/"短編.story.json"
        self.short_story().save(path)
        view = self.open_story(path)
        self.assertIsNone(view.output)
        self.export(view)
        self.export(view)
        self.assertEqual(view.output, self.folder/"作品-02.mp4", view.status.text())

        def reopen(name=path):
            other = self.open_story(name)
            self.assertEqual(other.play.isEnabled(), other.output is not None)
            self.assertEqual(other.edit.isEnabled(), other.output is not None)
            return other.output
        self.assertEqual(reopen(), self.folder/"作品-02.mp4")
        # 書き出したあとに脚本を直して保存しても、その脚本の完成動画は見つかる
        view.style.setText("水彩")
        self.assertTrue(view.save())
        self.assertEqual(reopen(), self.folder/"作品-02.mp4")
        # 同じフォルダーにある別の脚本には、ほかの脚本の動画を出さない
        other = self.folder/"別.story.json"
        replace(Story.load(path), brief="別の話").save(other)
        self.assertIsNone(reopen(other))
        # 動画が無くなっていれば、押せないままにする
        for name in ("作品-01.mp4", "作品-02.mp4"):
            (self.folder/name).unlink()
        self.assertIsNone(reopen())

    def test_reopened_story_without_record_uses_matching_copy(self):
        story = self.short_story()
        path = self.folder/"短編.story.json"
        story.save(path)
        produce(story, self.folder, lambda: None, lambda _: None)
        latest = produce(story, self.folder, lambda: None, lambda _: None)
        produce(replace(story, brief="別の話"), self.folder, lambda: None, lambda _: None)
        (self.folder/"作品-09.story.json").write_text("壊れた脚本", encoding="utf8")
        view = self.open_story(path)
        self.assertEqual(view.output, latest)
