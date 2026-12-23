"""実ファイルでカット、字幕、音声、編集の再開を検査。"""
from dataclasses import replace
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtCore import QSettings
    from moviemaker.cutting import Movie, both_sides, probe, render
    from moviemaker.desktop import create_application
    from moviemaker.studio import Studio
except ModuleNotFoundError as exc:
    if not exc.name.startswith("PySide6"):
        raise
    Studio = None


@unittest.skipUnless(Studio and shutil.which("ffmpeg"), "PySide6 and ffmpeg required")
class CuttingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "素材.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=160x90:r=30",
                        "-f", "lavfi", "-i", "sine=frequency=440", "-t", "1", str(self.source)], check=True)

    def test_mono_sound_and_music_keep_their_loudness(self):
        # 左右に分けるのを ffmpeg に任せると、モノラルの音は約 3 dB 小さくなる。
        def level(path):
            done = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                                  capture_output=True, text=True, errors="replace", check=True)
            return float(re.search(r"mean_volume: ([-\d.]+) dB", done.stderr)[1])
        stereo = self.root / "stereo.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.source), "-c:v", "copy", "-af", "pan=stereo|c0=c0|c1=c0", str(stereo)], check=True)
        # 題名や説明に書いた「mono」は、音の形として読まない
        right = self.root / "right.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.source), "-c:v", "copy", "-af", "pan=stereo|c0=0*c0|c1=c0",
                        "-metadata", "comment=Audio: aac, 48000 Hz, mono", str(right)], check=True)
        self.assertEqual(both_sides(right), "")
        named = self.root / "named.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.source), "-c", "copy", "-metadata", "comment=Audio: Book", str(named)], check=True)
        silent = self.root / "silent.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(self.source), "-c", "copy", "-an", str(silent)], check=True)
        for name, clip, music in (("mono", self.source, ""), ("named", named, ""), ("stereo", stereo, ""), ("music", silent, str(self.source))):
            with self.subTest(name):
                out = self.root / f"{name}-out.mp4"
                render(Movie((probe(clip),), music=music, level=100), out)
                self.assertAlmostEqual(level(out), level(self.source), delta=.7)

    def test_split_paste_undo_and_resume(self):
        d = Studio(QSettings(str(self.root / "test.ini"), QSettings.Format.IniFormat), None)
        self.addCleanup(d.deleteLater)
        d.add_paths([str(self.source)])
        d.slider.setValue(400)
        d.divide.click()
        self.assertEqual([(c.start, c.end) for c in d.movie.clips], [(0, 400), (400, 1000)])
        d.fields["caption"].setPlainText("見本")
        d.fields["effect"].setCurrentText("セピア")
        saved = d.movie
        d.cut.click()
        self.assertEqual(len(d.movie.clips), 1)
        d.paste.click()
        self.assertEqual(d.movie, saved)
        d.undo.click()
        self.assertEqual(len(d.movie.clips), 1)
        d.redo.click()
        path = self.root / "movie.json"
        d.movie.save(path)
        self.assertEqual(Movie.load(path), saved)
        d.saved = d.movie
        d.reject()

    def test_opened_material_is_not_an_unsaved_edit(self):
        # 素材を開いただけなら確認なしで閉じ、そのあとの編集では確認を出す（B-016）。
        from unittest.mock import patch
        from PySide6.QtWidgets import QMessageBox
        from moviemaker.desktop import Editor
        editor = Editor(QSettings(str(self.root / "open.ini"), QSettings.Format.IniFormat))
        self.addCleanup(editor.deleteLater)
        edits = {"なし": None,
                 "字幕": lambda d: d.fields["caption"].setPlainText("見本"),
                 "素材の追加": lambda d: d.add_paths([str(self.source)])}
        for name, edit in edits.items():
            seen = []

            def closed(dialog):
                dialog.show()
                self.assertEqual(len(dialog.movie.clips), 1)
                if edit:
                    edit(dialog)
                dialog.reject()
                seen.append((question.call_count, dialog.isVisible(),
                             "*" in dialog.windowTitle(), dialog.undo.isEnabled()))
                dialog.hide()

            with self.subTest(edit=name), patch.object(Studio, "exec", closed), \
                    patch.object(QMessageBox, "question",
                                 return_value=QMessageBox.StandardButton.Cancel) as question:
                editor.open_studio(paths=[str(self.source)])
                self.assertEqual(seen, [(1, True, True, True) if edit else (0, False, False, False)])

    def test_render_timed_caption_effect_speed_and_audio(self):
        a, b = probe(self.source).split(500)
        movie = Movie((replace(a, effect="モノクロ", caption="日本語"), replace(b, speed=.5)),
                      music=str(self.source))
        path = self.root / "完成.mp4"
        render(movie, path)
        result = probe(path)
        self.assertTrue(result.audio)
        self.assertAlmostEqual(result.duration, 1.5, delta=.08)
        def frame(at):
            return subprocess.check_output(["ffmpeg", "-v", "error", "-ss", str(at), "-i", str(path),
                                            "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"])
        first = frame(.2)
        self.assertEqual(len(first), 1280 * 720 * 3)
        self.assertLess(abs(first[0]-first[1]), 5)
        self.assertGreater(max(first[-1280*160*3:]), 210)
        last = frame(1.2)
        self.assertGreater(last[0]-last[1], 170)
        with self.assertRaises(FileExistsError):
            render(movie, path, preview=True)
        self.assertEqual(probe(path), result)
        with self.assertRaises(InterruptedError):
            render(movie, self.root / "stop.mp4", cancelled=lambda: True)
        self.assertFalse((self.root / "stop.mp4").exists())


@unittest.skipUnless(Studio and shutil.which("ffmpeg"), "PySide6 and ffmpeg required")
class MotionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "moving.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30",
                        "-f","lavfi","-i","sine=frequency=300","-t","3",str(self.path)],check=True)
        self.clip = probe(self.path)

    def test_motion_match_and_mix(self):
        from moviemaker.cutting import continue_movie, overlap_frames
        self.assertEqual(overlap_frames([bytes(16)]*10,[bytes(16)]*10),0)
        a,b = replace(self.clip,end=1700), replace(self.clip,start=1300,join="動作を合わせる")
        m = Movie((a,b))
        self.assertIsNone(continue_movie(m,0,self.root/"skip.mp4",True,"turn",1,"vace_cpu",
                                         lambda _:None,lambda:False,True))
        out = self.root/"match.mp4"
        render(m,out,preview=True)
        self.assertAlmostEqual(probe(out).duration,3,delta=.05)
        self.assertTrue(probe(out).audio)
        m = Movie((a,replace(b,join="クロスフェード",overlap_ms=300,caption="字幕"),a,
                   replace(b,join="クロスフェード",overlap_ms=300)), music=self.clip.path)
        out = self.root/"mix.mp4"
        render(m,out,preview=True)
        self.assertAlmostEqual(probe(out).duration,6.2,delta=.05)

    def test_compare_and_extend(self):
        from types import SimpleNamespace
        d = Studio(QSettings(str(self.root/"compare.ini"),QSettings.Format.IniFormat),None)
        self.addCleanup(d.deleteLater)
        d.add_paths([str(self.path)])
        for row in range(2):
            job = SimpleNamespace(options=(row,False),movie=d.movie,
                                  result=replace(self.clip,origin="続き",direction="笑う"))
            d.insert_motion(job)
            self.assertEqual(d.timeline.currentColumn(),row+1)
            self.assertEqual(d.other_clip,d.movie.clips[row])
            self.assertIn("続き",d.timeline.item(2,row+1).text())
        loop_job = SimpleNamespace(options=(2,True),loop=True,movie=d.movie,
                                   result=replace(self.clip,origin="つなぎ",direction="最初に戻る"))
        d.insert_motion(loop_job)
        self.assertEqual(d.movie.clips[-1].origin,"つなぎ")
        self.assertEqual(d.timeline.currentColumn(),3)
        d.undo.click()
        self.assertEqual(d.timeline.rowCount(),5)
        dest = self.root/"persist.movie.json"
        d.movie.save(dest)
        self.assertEqual(Movie.load(dest),d.movie)
        d.undo.click()
        self.assertEqual(len(d.movie.clips),2)
        d.saved=d.movie
        d.reject()


class MissingMusicMessageTest(unittest.TestCase):
    def test_names_missing_bgm_and_where_it_was_looked_for(self):
        import json
        from moviemaker.cutting import Movie
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "movie.json"
            path.write_text(json.dumps({"movie_version": 1, "clips": [], "music": "曲.mp3"}), encoding="utf8")
            with self.assertRaises(ValueError) as caught:
                Movie.load(path)
        message = str(caught.exception)
        self.assertIn("曲.mp3", message)
        self.assertIn(str(Path(tmp).resolve()), message)
        self.assertIn("選び直して", message)


class MissingClipMessageTest(unittest.TestCase):
    def test_names_missing_clip_and_where_it_was_looked_for(self):
        import json
        from dataclasses import asdict
        from moviemaker.cutting import Clip, Movie
        with tempfile.TemporaryDirectory() as tmp:
            clip = asdict(Clip(path="素材.mp4", start=0, end=1000, length=1000))
            path = Path(tmp) / "movie.json"
            path.write_text(json.dumps({"movie_version": 1, "clips": [clip]}), encoding="utf8")
            with self.assertRaises(ValueError) as caught:
                Movie.load(path)
        message = str(caught.exception)
        self.assertIn("素材.mp4", message)
        self.assertIn(str(Path(tmp).resolve()), message)
        self.assertIn("戻して", message)

    def test_lists_every_missing_clip_once(self):
        import json
        from dataclasses import asdict
        from moviemaker.cutting import Clip, Movie
        with tempfile.TemporaryDirectory() as tmp:
            clips = [asdict(Clip(path=n, start=0, end=1000, length=1000)) for n in ("一.mp4", "二.mp4", "一.mp4")]
            path = Path(tmp) / "movie.json"
            path.write_text(json.dumps({"movie_version": 1, "clips": clips}), encoding="utf8")
            with self.assertRaises(ValueError) as caught:
                Movie.load(path)
        message = str(caught.exception)
        self.assertIn("2 件", message)
        self.assertIn("「一.mp4」", message)
        self.assertIn("「二.mp4」", message)
        self.assertEqual(message.count("一.mp4"), 1)


class OutputSettingMessageTest(unittest.TestCase):
    def load_with(self, **fields):
        import json
        from moviemaker.cutting import Movie
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "movie.json"
            path.write_text(json.dumps({"movie_version": 1, "clips": [], **fields}), encoding="utf8")
            with self.assertRaises(ValueError) as caught:
                Movie.load(path)
        return str(caught.exception)

    def test_bad_fps_names_value_and_range(self):
        message = self.load_with(fps=500)
        self.assertIn("フレームレート", message)
        self.assertIn("500", message)
        self.assertIn("1〜120", message)

    def test_bad_music_level_names_value_and_range(self):
        message = self.load_with(level=150)
        self.assertIn("音量", message)
        self.assertIn("150", message)
        self.assertIn("0〜100", message)

    def test_text_music_level_is_reported_not_crashing(self):
        self.assertIn("音量", self.load_with(level="大"))
