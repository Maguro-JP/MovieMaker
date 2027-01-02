"""実ファイルでカット、字幕、音声、編集の再開を検査。"""
from dataclasses import replace
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from moviemaker import pipeline

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtCore import QPoint, QPointF, QRect, QSettings, Qt
    from PySide6.QtGui import QInputMethodEvent, QFontMetrics, QPixmap, QShortcut
    from PySide6.QtMultimedia import QMediaPlayer
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import (QFileDialog, QLabel, QMessageBox, QPushButton, QSplitter, QStyle, QStyleOptionSpinBox,
                                   QVBoxLayout, QWidget)
    from moviemaker.cutting import Clip, Movie, both_sides, probe, render
    from moviemaker.desktop import Editor, create_application
    from moviemaker.playback import Playback
    from moviemaker.studio import Encode, Studio
except ModuleNotFoundError as exc:
    if not exc.name.startswith("PySide6"):
        raise
    Studio = None


# ffmpeg が伝える maxrss には、起動した側の大きさも混ざる（Linux の fork）。試験をまとめて動かした大きなプロセスの値を拾わないように、小さいプロセスから起動する
APART = (sys.executable, "-c", "import subprocess, sys; sys.exit(subprocess.run(sys.argv[1:]).returncode)")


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

    def seconds_of(self, movie):
        """書き出した動画の（コマごとの明るさ, 音が鳴り始める秒）を返す。"""
        out = self.root / f"timing-{len(list(self.root.iterdir()))}.mp4"
        render(movie, out)
        def raw(*args):
            return subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), *args, "-"], capture_output=True, check=True).stdout
        frames = raw("-map", "0:v", "-vf", "scale=4:4,format=gray", "-f", "rawvideo")
        sound = memoryview(raw("-map", "0:a", "-ac", "1", "-ar", "8000", "-f", "s16le")).cast("h")
        heard = next((i / 8000 for i, value in enumerate(sound) if abs(value) > 3000), None)
        return [frames[i] for i in range(0, len(frames), 16)], heard

    def make(self, name, *args):
        path = self.root / name
        subprocess.run(["ffmpeg", "-v", "error", *args, str(path)], check=True)
        return probe(path)

    def test_a_cut_inside_a_long_pause_of_a_variable_rate_video_shows_the_pause(self):
        # 画面の録画のように、コマが何秒も来ない動画。1 秒から 5 秒まで黒いまま止まり、5 秒で白くなって音が鳴る。
        clip = self.make("録画 可変.mp4", "-f", "lavfi", "-i", "color=black:s=64x36:r=30:d=7,geq=lum='if(gte(T,5),235,16)':cb=128:cr=128,"
                         "select='lt(t,1)+gte(t,5)'", "-f", "lavfi", "-i", "aevalsrc='if(gte(t,5),sin(2*PI*1000*t)*.5,0)':d=7:s=48000",
                         "-fps_mode", "vfr", "-c:v", "libx264", "-c:a", "aac")
        frames, heard = self.seconds_of(Movie((replace(clip, start=3000),)))
        self.assertEqual(len(frames), 120)
        self.assertAlmostEqual(next(i for i, v in enumerate(frames) if v > 120) / 30, 2, delta=.07)
        self.assertAlmostEqual(heard, 2, delta=.07)
        # 白くなる前だけを使う区間に、区間の外の白いコマを出さない
        frames, _ = self.seconds_of(Movie((replace(clip, start=2000, end=4000),)))
        self.assertEqual((len(frames), max(frames) < 60), (60, True))
        # 2 倍速でも、映像と音がそろう
        frames, heard = self.seconds_of(Movie((replace(clip, start=3000, speed=2.0),)))
        self.assertAlmostEqual(next(i for i, v in enumerate(frames) if v > 120) / 30, 1, delta=.07)
        self.assertAlmostEqual(heard, 1, delta=.07)

    def test_sound_that_starts_late_keeps_its_place(self):
        clip = self.make("遅い音.mp4", "-f", "lavfi", "-i", "color=black:s=64x36:r=30:d=4",
                         "-f", "lavfi", "-i", "sine=1000:d=2,volume=6", "-filter_complex", "[1:a]asetpts=PTS+2/TB[a]",
                         "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-c:a", "aac")
        self.assertAlmostEqual(self.seconds_of(Movie((clip,)))[1], 2, delta=.07)
        self.assertAlmostEqual(self.seconds_of(Movie((replace(clip, start=1000),)))[1], 1, delta=.07)

    def test_a_cut_after_the_last_picture_keeps_showing_it(self):
        # 映像が 1 コマだけで、音だけが続く動画の後ろ半分。
        clip = self.make("一コマ.mp4", "-f", "lavfi", "-i", "color=white:s=64x36:r=30:d=0.034", "-f", "lavfi", "-i", "sine=1000:d=3",
                         "-c:v", "libx264", "-c:a", "aac")
        frames, _ = self.seconds_of(Movie((replace(clip, start=2000, end=3000),)))
        self.assertEqual((len(frames), min(frames) > 200), (30, True))

    def test_work_and_material_moved_together_open_again(self):
        # 素材と編集を別々のフォルダーに置き、あとで 1 つのフォルダーへまとめて移す。
        for name in ("素材", "編集", "移した先"):
            (self.root / name).mkdir()
        video, music = self.root / "素材" / "海 の動画.mp4", self.root / "素材" / "曲.wav"
        shutil.copy(self.source, video)
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine", "-t", "1", str(music)], check=True)
        movie = Movie((replace(probe(video), end=600, caption="海"),), music=str(music))
        movie.save(self.root / "編集" / "夏.movie.json")
        target = (self.root / "移した先").resolve()
        for path in (video, music, self.root / "編集" / "夏.movie.json"):
            shutil.move(path, target)
        opened = Movie.load(target / "夏.movie.json")
        self.assertEqual(opened, replace(movie, clips=(replace(movie.clips[0], path=str(target / video.name)),),
                                         music=str(target / music.name)))

    def test_another_video_of_the_same_name_is_not_used_instead(self):
        (self.root / "編集").mkdir()
        gone = self.root / "別" / self.source.name
        Movie((Clip(str(gone), 9000, 1000),)).save(self.root / "編集" / "a.json")
        shutil.copy(self.source, self.root / "編集")  # 同じ名前だが、長さが違う
        with self.assertRaisesRegex(ValueError, "見つかりません"):
            Movie.load(self.root / "編集" / "a.json")
        # 違うフォルダーの同じ名前が 2 つあると、どちらの素材か決められない
        length = probe(self.source).length
        Movie(tuple(Clip(str(self.root / name / self.source.name), length, length) for name in ("甲", "乙"))).save(
            self.root / "編集" / "b.json")
        with self.assertRaisesRegex(ValueError, "2 件"):
            Movie.load(self.root / "編集" / "b.json")

    def test_a_file_already_used_by_another_clip_is_not_used_twice(self):
        # 隣の「素材.mp4」は 1 つ目のクリップの物。別のフォルダーにあった同じ名前、同じ長さの素材の代わりにはしない。
        clip = probe(self.source)
        gone = self.root / "外した場所" / self.source.name
        Movie((clip, replace(clip, path=str(gone)))).save(self.root / "a.json")
        with self.assertRaises(ValueError) as caught:
            Movie.load(self.root / "a.json")
        self.assertIn(str(gone.parent), str(caught.exception))
        # 隣に同じ名前のファイルがあるので、「同じフォルダーに戻す」ではなく、元の場所に戻すよう伝える
        self.assertIn("探した場所に戻して", str(caught.exception))

    def studio(self):
        d = Studio(QSettings(str(self.root / "studio.ini"), QSettings.Format.IniFormat), None)
        self.addCleanup(d.deleteLater)
        return d

    def test_opening_with_a_material_found_beside_says_so_without_a_window(self):
        d = self.studio()
        moved = replace(probe(self.source), path=str(self.root / "前の場所" / self.source.name))
        Movie((moved,)).save(self.root / "移した.json")
        Movie((probe(self.source),)).save(self.root / "そのまま.json")
        with patch.object(QMessageBox, "warning") as warning, patch.object(QMessageBox, "question") as question, \
                patch("moviemaker.studio.QFileDialog.getOpenFileName") as chosen:
            chosen.return_value = (str(self.root / "移した.json"), "")
            d.load()
            self.assertIn("「素材.mp4」", d.status.text())
            self.assertIn("替えて", d.status.text())
            chosen.return_value = (str(self.root / "そのまま.json"), "")
            d.load()
            self.assertNotIn("替えて", d.status.text())  # 前に開いた編集の知らせを残さない
        warning.assert_not_called()
        question.assert_not_called()

    def test_a_broken_edit_says_why_and_what_to_do_in_japanese(self):
        import json
        from dataclasses import asdict
        good = asdict(replace(probe(self.source), path=str(self.root / "無い" / self.source.name)))
        def edit(*clips, **fields):
            return json.dumps({"movie_version": 1, "clips": list(clips), **fields})
        short = {key: value for key, value in good.items() if key != "length"}
        cases = {"空": ("", "空のファイル"), "途中まで": ('{"movie_version": 1, "cl', "読み取れません"),
                 "文字でない": (b"\xff\xfe\x00", "読み取れません"), "深い": ("[" * 200000, "読み取れません"),
                 "素材の項目が無い": ('{"movie_version": 1}', "clips"), "一覧でない": ('{"movie_version": 1, "clips": 3}', "clips"),
                 "素材が文字": (edit("a.mp4"), "1 番目の素材"), "長さが無い": (edit(short), "length"),
                 "知らない項目": (edit(good, glow=1), "glow"), "素材の知らない項目": (edit({**good, "tilt": 1}), "tilt"),
                 "場所が数": (edit({**good, "path": 5}), "path"), "BGM が数": (edit(music=5), "music"),
                 "大きさが一覧": (edit(size=[1]), "size")}
        for key, value in (("length", "abc"), ("speed", "x"), ("end", None), ("start", True), ("effect", ["a"]), ("volume", 1.5)):
            cases[f"{key} の型"] = (edit({**good, key: value}), key)
        path = self.root / "壊れた.json"
        for name, (text, said) in cases.items():
            path.write_bytes(text if isinstance(text, bytes) else text.encode())
            with self.subTest(name):
                with self.assertRaises(ValueError) as caught:
                    Movie.load(path)
                message = str(caught.exception)
                self.assertIn(said, message)
                self.assertIn("ください。", message)
                self.assertNotRegex(message, "[A-Za-z]+ [a-z]+ [a-z]+")  # 英語の文を混ぜない

    def test_one_broken_material_does_not_stop_the_others(self):
        broken = self.root / "壊れた.mp4"
        broken.write_bytes(b"x" * 100)
        d = self.studio()
        with patch.object(QMessageBox, "warning") as warning:
            d.add_paths([str(broken), str(self.source), str(self.root / "無い.mp4")])
        self.assertEqual([c.path for c in d.movie.clips], [str(self.source.resolve())])
        warning.assert_called_once()
        said = warning.call_args.args[2]
        for part in ("1 件を追加しました", "「壊れた.mp4」", "「無い.mp4」", "見つかりません"):
            self.assertIn(part, said)
        self.assertNotIn("Errno", said)
        with patch.object(QMessageBox, "warning") as warning:
            d.add_paths([str(broken)])
        self.assertEqual(len(d.movie.clips), 1)
        self.assertNotIn("追加しました", warning.call_args.args[2])

    def test_many_broken_files_fit_a_low_screen(self):
        dialog = self.studio()
        paths = []
        for number in range(12):
            paths.append(self.root / f"MovieMaker_20261224_1020{number:02d}.mp4")
            paths[-1].write_bytes(b"x")
        with patch.object(QMessageBox, "warning") as warning:
            dialog.add_paths([str(path) for path in paths])
        text = warning.call_args.args[2]
        self.assertIn(paths[0].name, text)
        self.assertIn("ほか 4 件", text)
        self.assertNotIn(str(self.root), text)
        self.assertLessEqual(len(text.splitlines()), 14)

    def test_a_ts_is_read_at_the_same_time_with_and_without_sound(self):
        from moviemaker.cutting import reading, run_ffmpeg
        clip = self.make("放送.ts", "-f", "lavfi", "-i", "color=black:s=64x36:r=30:d=6,geq=lum='16+T*30':cb=128:cr=128",
                         "-f", "lavfi", "-i", "sine=d=6", "-c:v", "libx264", "-g", "30", "-c:a", "aac")
        args, timing, _ = reading(clip, 4.1, 16, alone=True)
        out = self.root / "edge.gray"
        run_ffmpeg([*args, "-i", clip.path, "-vf", timing + ",format=gray", "-frames:v", "1", "-f", "rawvideo", str(out)], lambda: False)
        self.assertAlmostEqual(out.read_bytes()[0], (30 * 4.1) * 255 / 219, delta=8)

    def test_clues_match_the_export_when_the_sound_starts_first(self):
        from moviemaker.cutting import reading, run_ffmpeg
        picture = ("-itsoffset", "1", "-f", "lavfi", "-i", "color=black:s=64x36:r=30:d=8,geq=lum='16+T*25':cb=128:cr=128", "-f", "lavfi", "-i", "sine=d=9")
        for name, coder in (("放送.ts", "libx264"), ("放送.mpg", "mpeg2video")):
            clip = self.make(name, *picture, "-c:v", coder, "-g", "150")
            for start in (4500, 5500, 6500):
                with self.subTest(name, start=start):
                    frames, _heard = self.seconds_of(Movie((replace(clip, start=start, end=start + 1500),)))
                    args, timing, _ = reading(clip, start / 1000, 30, alone=True)
                    out = self.root / "edge.gray"
                    run_ffmpeg([*args, "-i", clip.path, "-vf", timing + ",format=gray", "-frames:v", "1", "-f", "rawvideo", str(out)], lambda: False)
                    right = (start / 1000 - 1) * 25 * 255 / 219
                    self.assertAlmostEqual(out.read_bytes()[0], right, delta=8)
                    self.assertAlmostEqual(frames[0], right, delta=8)
                    self.assertGreater(frames[12], frames[0] + 4)  # 始めが止まった絵にならない

    def test_a_title_is_not_read_as_the_beginning(self):
        from moviemaker.cutting import begins_at
        header = "    title           : Duration: 1 start: 5\n  Duration: 00:00:10.00, start: 1.400000, bitrate: 9 kb/s\n"
        self.assertEqual(begins_at(header), 1.4)

    def test_a_clip_after_its_sound_ended_is_not_read_to_the_end(self):
        # 使わない音を待つと、音が先に終わる長い動画を最後まで読み、何十秒も止まる。
        from moviemaker import cutting
        clip = self.make("音が短い.mp4", "-f", "lavfi", "-i", "color=gray:s=64x36:r=30:d=20", "-f", "lavfi", "-i", "sine=d=1",
                         "-c:v", "libx264", "-g", "30", "-c:a", "aac")
        seen = []
        run = subprocess.run
        def watch(args, **kwargs):
            seen.extend(args)
            return run(args, **kwargs)
        with patch.object(cutting.subprocess, "run", watch):
            self.assertAlmostEqual(cutting.reading_point(clip.path, 5), 5, delta=1.1)
        self.assertIn("0:v:0", seen)
        self.assertFalse([item for item in seen if str(item).startswith("0:a")])

    def test_a_place_without_sound_does_not_gather_pictures_in_memory(self):
        # 音の続きを探して先まで読むと、その間の映像のコマがメモリーに溜まる（854x480 の 30 秒で約 600 MB）。
        from moviemaker import cutting
        used = []
        def measured(args, cancelled):
            done = subprocess.run([*APART, pipeline.find_ffmpeg(), "-nostdin", "-hide_banner", "-benchmark", "-y", *args], capture_output=True)
            said = done.stderr.decode(errors="replace")
            self.assertEqual(done.returncode, 0, said[-1500:])
            used.append(int(re.search(r"maxrss=(\d+)", said)[1]) / 1024)
        picture = ("-f", "lavfi", "-i", "color=black:s=854x480:r=30:d=40,geq=lum='16+T*5':cb=128:cr=128")
        coder = ("-c:v", "libx264", "-preset", "ultrafast", "-g", "30", "-c:a", "aac")
        whole = self.make("音は 5 秒まで.mp4", *picture, "-f", "lavfi", "-i", "sine=1000:d=5,volume=6", *coder)
        copies = {"mp4": whole, "ts": self.make("音は 5 秒まで.ts", "-i", whole.path, "-c", "copy")}
        late = self.make("音は 35 秒から.mp4", "-i", whole.path, "-itsoffset", "35", "-i", whole.path,
                         "-map", "0:v", "-map", "1:a", "-c", "copy")
        # 音の無い所、音の終わりをまたぐ所、先頭から音の終わりをまたぐ所、音が始まる前
        for name, clip, start, end, sound in (*((n, c, *place) for n, c in copies.items() for place in ((8000, 10000, 0), (4000, 6000, 1), (0, 7000, 5))),
                                              ("late", late, 3000, 5000, 0)):
            with self.subTest(name, start=start):
                used.clear()
                out = self.root / f"{name}-{start}.mp4"
                with patch.object(cutting, "run_ffmpeg", measured):
                    render(Movie((replace(clip, start=start, end=end),)), out, preview=True)
                self.assertLess(max(used), 300)
                def raw(*args):
                    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), *args, "-"], capture_output=True, check=True).stdout
                frames = raw("-map", "0:v", "-vf", "extractplanes=y,crop=1:1", "-f", "rawvideo")
                self.assertEqual(len(frames), (end - start) * 30 // 1000)
                for at in (0, len(frames) - 1):  # 絵は、元の動画の同じ時刻の明るさ
                    self.assertAlmostEqual(frames[at], 16 + (start / 1000 + at / 30) * 5, delta=1.5)
                heard = memoryview(raw("-map", "0:a", "-ac", "1", "-ar", "8000", "-f", "s16le")).cast("h")
                last = next((i / 8000 for i in range(len(heard) - 1, -1, -1) if abs(heard[i]) > 3000), 0)
                self.assertAlmostEqual(last, sound, delta=.07)

    def picture_times(self, path):
        done = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path), "-map", "0:v", "-vf", "showinfo", "-fps_mode", "passthrough", "-f", "null", "-"],
                              capture_output=True, text=True, errors="replace", check=True)
        return [float(value) for value in re.findall(r"pts_time:\s*(-?[\d.]+)", done.stderr)]

    def test_a_long_still_picture_does_not_gather_copies_in_memory(self):
        # 1 コマが 40 秒続く動画。繰り返すコマをまとめて作ると、854x480 の 30 秒で約 600 MB になる。
        from moviemaker import cutting
        clip = self.make("止まる録画.mp4", "-f", "lavfi", "-i", "color=black:s=854x480:r=1/40:d=120,geq=lum='60+T':cb=128:cr=128",
                         "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast")
        used, out = [], self.root / "still.mp4"
        def measured(args, cancelled):
            done = subprocess.run([*APART, pipeline.find_ffmpeg(), "-nostdin", "-hide_banner", "-benchmark", "-y", *args], capture_output=True)
            said = done.stderr.decode(errors="replace")
            self.assertEqual(done.returncode, 0, said[-1500:])
            used.append(int(re.search(r"maxrss=(\d+)", said)[1]) / 1024)
        with patch.object(cutting, "run_ffmpeg", measured):
            render(Movie((replace(clip, start=10000, end=60000),), size="素材  854 × 480"), out)
        self.assertLess(max(used), 300)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), "-vf", "extractplanes=y,crop=1:1", "-f", "rawvideo", "-"],
                             capture_output=True, check=True).stdout
        self.assertEqual(len(raw), 1500)
        for at, value in ((0, 60), (890, 60), (910, 100), (1499, 100)):
            self.assertAlmostEqual(raw[at], value, delta=2)

    def test_pictures_after_a_long_still_place_keep_even_times(self):
        # 絵が 10 秒より長く止まると、ffmpeg が音だけを先に書き、そのあとの映像の時刻が乱れていた。
        clip = self.make("止まる録画.mp4", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=30", "-f", "lavfi", "-i", "sine=d=30",
                         "-vf", "select='lt(t,3)+gte(t,23)'", "-fps_mode", "passthrough", "-c:v", "libx264", "-c:a", "aac")
        out = self.root / "times.mp4"
        render(Movie((replace(clip, start=5000, end=29000),)), out)
        times = self.picture_times(out)
        self.assertEqual(len(times), 720)
        for i, value in enumerate(times):
            self.assertAlmostEqual(value, i / 30, delta=.002)

    def joined_ts(self, late=0):
        """4 秒と 8 秒の .ts を、バイトのままつないだ動画。前半は暗く低い音、後半は明るく高い音。映像は late 秒遅れて始まる。"""
        both = b""
        for seconds, light, pitch in ((4, 20, 440), (8, 120, 1500)):
            part = self.make(f"{late}-{pitch}.ts", "-itsoffset", str(late), "-f", "lavfi", "-i",
                             f"color=black:s=64x36:r=30:d={seconds},geq=lum='{light}+T*10':cb=128:cr=128",
                             "-f", "lavfi", "-i", f"sine={pitch}:d={seconds},volume=6", "-c:v", "libx264", "-g", "30", "-c:a", "aac")
            both += Path(part.path).read_bytes()
        path = self.root / f"つないだ {late}.ts"
        path.write_bytes(both)
        return probe(path)

    def test_a_ts_whose_time_goes_back_is_cut_across_the_joint(self):
        from moviemaker.cutting import reading, run_ffmpeg
        for late in (0, .5):  # .5 では、映像と音のつなぎ目の順が前後する
            clip = self.joined_ts(late)
            for start, end in ((0, 7000), (3000, 5000), (1500, 6500), (4700, 6000)):
                with self.subTest(late=late, start=start):
                    out = self.root / f"joint-{late}-{start}.mp4"
                    render(Movie((replace(clip, start=start, end=end),)), out)
                    def raw(*args):
                        return subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), *args, "-"], capture_output=True, check=True).stdout
                    light = raw("-vf", "extractplanes=y,crop=1:1:iw/2:ih/2", "-f", "rawvideo")
                    self.assertEqual(len(light), (end - start) * 30 // 1000)
                    def right(t):  # 書き出しの t 秒の明るさ
                        t += start / 1000 - late
                        return 20 + max(t, 0) * 10 if t < 4 else 120 + (t - 4) * 10
                    for i in range(0, len(light), 7):
                        if abs(i / 30 + start / 1000 - late - 4) > .1:
                            self.assertAlmostEqual(light[i], right(i / 30), delta=3)
                    sound = memoryview(raw("-ac", "1", "-ar", "8000", "-f", "s16le")).cast("h")
                    for i in range(800, len(sound) - 800, 800):
                        at = i / 8000 + start / 1000
                        if abs(at - 4) > .2:
                            turns = sum((a < 0) != (b < 0) for a, b in zip(sound[i:i + 400], sound[i + 1:i + 401]))
                            self.assertEqual(turns > 90, at > 4, (at, turns))  # 0.05 秒に、440 Hz は 44 回、1500 Hz は 150 回
                    # 「続き」「間」の手がかりのコマも、同じ絵にする
                    args, timing, _ = reading(clip, start / 1000, 30, alone=True)
                    edge = self.root / "edge.gray"
                    run_ffmpeg([*args, "-i", clip.path, "-vf", timing + ",extractplanes=y,crop=1:1", "-frames:v", "1", "-f", "rawvideo", str(edge)],
                               lambda: False)
                    self.assertAlmostEqual(edge.read_bytes()[0], right(0), delta=3)

    def test_only_a_ts_that_goes_back_is_read_from_its_beginning(self):
        from moviemaker.cutting import reading, times_go_back
        joined = self.joined_ts()
        self.assertTrue(times_go_back(joined.path))
        whole = Path(joined.path).with_name("0-1500.ts")
        # 時計が約 26 時間で 0 に戻るだけの録画は、ffmpeg が正しく飛べる
        turned = self.make("時計が一周.ts", "-i", whole, "-c", "copy", "-output_ts_offset", "95439")
        camera = self.make("カメラ.m2ts", "-i", whole, "-c", "copy", "-mpegts_m2ts_mode", "1")
        for path in (whole, turned.path, camera.path, self.source):
            with self.subTest(Path(path).name):
                self.assertFalse(times_go_back(path))
        self.assertTrue(reading(camera, 5, 30)[0])
        twice = self.root / "二本.m2ts"
        twice.write_bytes(Path(camera.path).read_bytes() * 2)
        self.assertTrue(times_go_back(twice))
        self.assertFalse(times_go_back(self.root / "無い.ts"))

    def test_a_cut_well_before_the_joint_is_skipped_to_and_shows_the_front_video(self):
        # 時刻が戻る動画でも、つなぎ目より十分に手前だけを使うなら、先頭から読まない（大きい録画で何倍も待つ）。
        # ただ飛ばすだけでは、同じ時刻を持つ後ろの動画の絵が出る。
        from moviemaker import cutting
        both = b""
        for light, pitch in ((20, 440), (120, 1500)):
            part = self.make(f"前後-{pitch}.ts", "-f", "lavfi", "-i", f"color=black:s=64x36:r=30:d=40,geq=lum='{light}+T*2':cb=128:cr=128",
                             "-f", "lavfi", "-i", f"sine={pitch}:d=40,volume=6", "-c:v", "libx264", "-g", "30", "-c:a", "aac")
            both += Path(part.path).read_bytes()
        path = self.root / "前, 後 ':1 [本].ts".replace(":", "" if os.name == "nt" else ":")
        path.write_bytes(both)
        clip = probe(path)
        skipped = []
        def watched(args, cancelled, run=cutting.run_ffmpeg):
            if any(str(arg).endswith(clip.path) for arg in args):
                skipped.append(float(args[args.index("-ss") + 1]) if "-ss" in args else 0)
            run(args, cancelled)
        with patch.object(cutting, "run_ffmpeg", watched):
            for start in (8000, 20000, 31000):
                with self.subTest(start=start):
                    skipped.clear()
                    out = self.root / f"front-{start}.mp4"
                    render(Movie((replace(clip, start=start, end=start + 2000),)), out)
                    self.assertTrue(skipped)
                    self.assertGreater(min(skipped), start / 1000 - 3)
                    def raw(*args):
                        return subprocess.run(["ffmpeg", "-v", "error", "-i", str(out), *args, "-"], capture_output=True, check=True).stdout
                    light = raw("-vf", "extractplanes=y,crop=1:1:iw/2:ih/2", "-f", "rawvideo")
                    self.assertEqual(len(light), 60)
                    for i in range(0, 60, 7):
                        self.assertAlmostEqual(light[i], 20 + (start / 1000 + i / 30) * 2, delta=3)
                    sound = memoryview(raw("-ac", "1", "-ar", "8000", "-f", "s16le")).cast("h")
                    turns = sum((a < 0) != (b < 0) for a, b in zip(sound[4000:8000], sound[4001:8001]))
                    self.assertAlmostEqual(turns, 440, delta=20)  # 0.5 秒に、440 Hz は 440 回、1500 Hz は 1500 回
            # 「間」の重なる動きも、同じ所から読む
            skipped.clear()
            movie = Movie((replace(clip, start=20000, end=22000), replace(clip, start=31000, end=33000)))
            cutting.same_motion(movie, 0, lambda text: None, lambda: False)
            self.assertEqual(len(skipped), 2)
            self.assertGreater(min(skipped), 17)
            # つなぎ目に近い所と、またぐ所は、今までどおり先頭から読む
            for end in (39000, 41000):
                skipped.clear()
                render(Movie((replace(clip, start=36000, end=end),)), self.root / f"near-{end}.mp4")
                self.assertEqual(set(skipped), {0})

    def test_the_place_where_the_time_goes_back_is_found_in_a_large_ts(self):
        # 64 か所の抜き取りの間にあるつなぎ目も、手前の端まで絞り込む。絵の代わりに、時計だけの包みを並べる。
        from moviemaker.cutting import times_go_back
        def packets(count):  # 1 つで 0.01 秒進む
            for i in range(count):
                clock = i * 900 << 7
                yield (b"G\x01\x00\x30\x07\x10" + (clock).to_bytes(5, "big") + b"\0").ljust(188, b"\xff")
        path = self.root / "大きい.ts"
        front = b"".join(packets(70000))
        path.write_bytes(front + b"".join(packets(110000)))
        size, seconds = times_go_back(path)
        self.assertLessEqual(size, len(front))
        self.assertGreater(size, len(front) - (1 << 18))
        self.assertAlmostEqual(seconds, size / 188 / 100, delta=.02)

    def test_an_mpg_can_be_cut_where_its_sound_reads_wrong_at_first(self):
        # 途中から読むと、音の最初の数個が壊れて読めて、モノラルがステレオに見えることがある。
        # 音の位置と中身で決まるので、小さい動画をいろいろな位置から切って、失敗する位置も通す。
        clip = self.make("放送.mpg", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=20", "-f", "lavfi", "-i", "sine=d=20",
                         "-c:v", "mpeg2video", "-g", "50", "-c:a", "mp2")
        for start in (12429, 13362, *range(9000, 14000, 700)):
            with self.subTest(start):
                frames, heard = self.seconds_of(Movie((replace(clip, start=start, end=start + 300, volume=400),)))
                self.assertEqual(len(frames), 9)
                self.assertLess(heard, .1)

    def test_an_flv_keeps_its_beginning(self):
        # 2 秒ごとにキーフレームがある flv。先頭から読むのに「-ss 0」を渡すと、次のキーフレームまで飛ぶ。
        clip = self.make("配信.flv", "-f", "lavfi", "-i", "color=black:s=64x36:r=30:d=5,geq=lum='16+T*40':cb=128:cr=128",
                         "-f", "lavfi", "-i", "sine=1000:d=5", "-c:v", "libx264", "-g", "60", "-c:a", "aac")
        for start in (0, 400, 1200):
            with self.subTest(start):
                frames, heard = self.seconds_of(Movie((replace(clip, start=start, end=start + 1500),)))
                self.assertLess(heard, .1)
                self.assertLess(abs(frames[0] - 40 * start / 1000), 20)  # 2 秒先の絵なら 90 ほど明るい
                self.assertGreater(frames[-1] - frames[0], 40)

    def test_a_lost_save_folder_is_told_before_and_during_the_export(self):
        from moviemaker import cutting
        movie = Movie((probe(self.source),))
        folder = self.root / "外したドライブ"
        with patch.object(cutting, "run_ffmpeg") as never, self.assertRaisesRegex(ValueError, "保存先のフォルダーが見つかりません"):
            render(movie, folder / "a.mp4")
        never.assert_not_called()  # 全部のクリップを処理したあとで断らない
        real = cutting.run_ffmpeg
        for last in (False, True):  # クリップの処理中と、最後の書き込みの途中
            folder.mkdir()
            def losing(args, cancelled):
                if last == ("+faststart" in args) and folder.exists():
                    shutil.rmtree(folder)
                    if last:
                        raise ValueError(f"Error opening output {args[-1]}: No such file or directory")
                return real(args, cancelled)
            with self.subTest(last), patch.object(cutting, "run_ffmpeg", losing), self.assertRaises(ValueError) as caught:
                render(movie, folder / "a.mp4")
            message = str(caught.exception)
            self.assertIn("保存先のフォルダーが見つかりません", message)
            self.assertIn("別の場所を選んで", message)
            self.assertNotRegex(message, r"\.moviemaker-|No such|Errno")

    def test_a_full_disk_is_told_in_japanese(self):
        from moviemaker import cutting
        movie = Movie((probe(self.source),))
        real = cutting.run_ffmpeg
        for last, preview, said in ((True, False, "保存先のディスクに空きがありません"), (False, False, "作業用のフォルダー"),
                                    (True, True, "作業用のフォルダー")):
            def full(args, cancelled):
                if last == ("+faststart" in args):
                    raise ValueError(f"[out#0/mp4] Error writing trailer of {args[-1]}: No space left on device")
                return real(args, cancelled)
            with self.subTest(last=last, preview=preview), patch.object(cutting, "run_ffmpeg", full), \
                    self.assertRaises(ValueError) as caught:
                render(movie, self.root / "a.mp4", preview=preview)
            message = str(caught.exception)
            self.assertIn(said, message)
            self.assertIn("空きを作", message)
            self.assertNotRegex(message, r"\.moviemaker-|No space|out#0")
        self.assertFalse(list(self.root.glob("*.moviemaker-*")) + list(self.root.glob("a.mp4")))

    def test_a_full_work_folder_is_told_even_when_nothing_could_be_written_there(self):
        # 作業用のフォルダーの空きが無いと、ffmpeg の理由の文も書き残せず、空になる。
        import errno
        import io
        from moviemaker import cutting
        class Full(io.BytesIO):
            def write(self, data):
                raise OSError(errno.ENOSPC, "No space left on device")
        class Failed:
            returncode = 1
            def __init__(self, *args, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *_): pass
            def poll(self): return 1
        for log, said in ((Full, "作業用のフォルダー.*空きがありません"), (io.BytesIO, "変換に失敗しました")):
            with self.subTest(said), patch.object(cutting.subprocess, "Popen", Failed), \
                    patch.object(cutting.tempfile, "TemporaryFile", log), self.assertRaisesRegex(ValueError, said):
                cutting.run_ffmpeg([], lambda: False)

    def test_other_failures_and_stopping_are_not_called_a_save_problem(self):
        from moviemaker.save_location import saving
        for exc in (InterruptedError("中止しました。"), ValueError("字幕が収まりません。"), FileExistsError("同名"), RuntimeError("別の失敗")):
            with self.subTest(exc), self.assertRaises(type(exc)) as caught, saving(self.root / "a.mp4", "作業用"):
                raise exc
            self.assertIs(caught.exception, exc)

    def test_saving_asks_before_replacing_the_name_with_the_added_ending(self):
        d = Studio(QSettings(str(self.root / "save.ini"), QSettings.Format.IniFormat), None)
        self.addCleanup(d.deleteLater)
        d.add_paths([str(self.source)])
        kept = self.root / "旅行.movie.json"
        kept.write_text("前の編集", encoding="utf8")
        buttons = QMessageBox.StandardButton
        with patch("moviemaker.studio.QFileDialog.getSaveFileName", return_value=(str(self.root / "旅行"), "")), \
                patch.object(QMessageBox, "question", return_value=buttons.No) as question:
            self.assertFalse(d.save())
            self.assertEqual(kept.read_text(encoding="utf8"), "前の編集")
            self.assertNotEqual(d.movie, d.saved)
            question.return_value = buttons.Yes
            self.assertTrue(d.save())
            self.assertEqual(question.call_count, 2)
        self.assertEqual(Movie.load(kept), replace(d.movie, clips=(replace(d.movie.clips[0], path=str(self.source.resolve())),)))

    def test_many_materials_are_read_side_by_side(self):
        # 1 件ずつ待つと、30 本で画面が何秒も止まる。2 件が同時に動いていなければ、待ち合わせが時間切れになる。
        from threading import Barrier
        meet = Barrier(2)
        def slow(path):
            meet.wait(20)
            return Clip(path, 1000, 1000)
        d = Studio(QSettings(str(self.root / "many.ini"), QSettings.Format.IniFormat), None)
        self.addCleanup(d.deleteLater)
        names = [str(self.root / f"{i}.png") for i in range(8)]
        with patch("moviemaker.cutting.probe", slow), patch("moviemaker.studio.probe", slow, create=True), \
                patch.object(QMessageBox, "warning") as warning:
            d.add_paths(names)
        warning.assert_not_called()
        self.assertEqual([c.path for c in d.movie.clips], names)  # 選んだ順に並べる

    def test_many_crossfades_never_wait_in_memory_together(self):
        # 全部のクリップを 1 回で重ねると、順番を待つコマがメモリーに溜まり、30 本ほどで書き出しが失敗する。
        from moviemaker import cutting
        colors = ("black", "white", "black", "white", "black")
        clips = tuple(replace(self.make(f"{i}.mp4", "-f", "lavfi", "-i", f"color={c}:s=64x36:r=30:d=1", "-f", "lavfi", "-i", "sine=1000:d=1",
                                        "-c:v", "libx264", "-c:a", "aac"),
                              join="カット" if i in (0, 3) else "クロスフェード", overlap_ms=200) for i, c in enumerate(colors))
        real, inputs = cutting.run_ffmpeg, []
        def watched(args, cancelled):
            if "libx264" in args:
                inputs.append(args.count("-i"))
            return real(args, cancelled)
        with patch.object(cutting, "run_ffmpeg", watched):
            frames, heard = self.seconds_of(Movie(clips, fps=29.97))
        self.assertLessEqual(max(inputs), 2)
        self.assertEqual(len(frames), 5 * 30 - 3 * 6)
        self.assertLess(heard, .1)
        # 重なる所だけが中間の明るさで、その並びは黒、白、黒、（切り替え）白、黒になる
        shades = "".join("黒" if v < 30 else "白" if v > 225 else "間" for v in frames)
        self.assertRegex(shades, "^黒{24,26}間{4,6}白{18,22}間{4,6}黒{24,26}白{24,26}間{4,6}黒{24,26}$")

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
        self.assertIsNone(continue_movie(m,0,self.root/"skip.mp4",True,"turn",1,"wan14i",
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

    def test_context_frames_fit_the_clip_that_will_be_made(self):
        # 渡すコマの中央（832x468、MiniMax H3 は 852x480）が、できる動画に重なる。比の違う映像も、その中に収める。
        from PIL import Image
        from moviemaker.cutting import continue_movie
        for name, shape, engine, drawn, seen in (
                ("4x3", "320x240", "wan14i", (832, 480), (624, 468)), ("16x9", "320x180", "wan14i", (832, 480), (832, 468)),
                ("4x3", "320x240", "h3", (864, 480), (640, 480)), ("16x9", "320x180", "h3", (864, 480), (852, 480))):
            path = self.root / f"{name}.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=white:s={shape}:r=30:d=1", str(path)],
                           check=True)
            found = []
            def stop(req, dest, check, stage, ending=""):
                for edge in (req.reference, ending):
                    with Image.open(edge) as frame:
                        found.append((frame.size, frame.convert("L").point(lambda v: 255 * (v > 127)).getbbox()))
                raise InterruptedError
            clip = probe(path)
            with self.subTest(name, engine=engine), patch("moviemaker.ai_movie.generate", side_effect=stop):
                with self.assertRaises(InterruptedError):
                    continue_movie(Movie((clip, clip)), 0, self.root / "new.mp4", True, "歩く", 1, engine,
                                   lambda _: None, lambda: False)
                left, top = (drawn[0] - seen[0]) // 2, (drawn[1] - seen[1]) // 2
                self.assertEqual(found, [(drawn, (left, top, left + seen[0], top + seen[1]))] * 2)

    def test_context_frames_are_the_ones_at_the_ends_of_the_clips(self):
        # 3 秒から 8 秒までコマが来ない動画。前の区間は 6 秒で終わるので、終わりの絵は 3 秒目の物になる。
        from PIL import Image
        from moviemaker.cutting import continue_movie
        path = self.root / "録画.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x36:r=30:d=11,"
                        "geq=lum='if(gte(T,8),235,if(gte(T,1),90,16))':cb=128:cr=128,select='lt(t,3)+gte(t,8)'",
                        "-fps_mode", "vfr", "-c:v", "libx264", str(path)], check=True)
        clip = probe(path)
        shades = []
        def stop(req, dest, check, stage, ending=""):
            for name in (req.reference, ending):
                with Image.open(name) as frame:
                    shades.append(frame.convert("L").getpixel((416, 240)))
            raise InterruptedError
        for speed in (1, 2):
            shades.clear()
            with self.subTest(speed), patch("moviemaker.ai_movie.generate", side_effect=stop):
                with self.assertRaises(InterruptedError):
                    continue_movie(Movie((replace(clip, end=6000, speed=speed), replace(clip, start=6000, speed=speed))), 0,
                                   self.root / "new.mp4", True, "歩く", 1, "wan14i", lambda _: None, lambda: False)
                self.assertEqual(len(shades), 2)
                self.assertTrue(all(50 < v < 130 for v in shades), shades)

    def test_the_same_motion_check_reads_the_ends_of_the_clips(self):
        # 終わりの 1 秒が止まった絵の区間は、その先（区間の外）の動きを、次のクリップと比べない。
        from moviemaker.cutting import same_motion
        path = self.root / "止まる.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=7,select='lt(t,1)+gte(t,5)'",
                        "-fps_mode", "vfr", "-c:v", "libx264", str(path)], check=True)
        clip = probe(path)
        movie = Movie((replace(clip, end=4900), replace(clip, start=5000)))
        self.assertFalse(same_motion(movie, 0, lambda _: None, lambda: False))
        self.assertTrue(same_motion(Movie((replace(clip, end=6000), replace(clip, start=5500))), 0, lambda _: None, lambda: False))

    def test_a_lost_save_folder_is_told_before_making_the_joining_video(self):
        from moviemaker.cutting import continue_movie
        with patch("moviemaker.ai_movie.generate") as generate, self.assertRaisesRegex(ValueError, "保存先のフォルダーが見つかりません"):
            continue_movie(Movie((self.clip, self.clip)), 0, self.root / "無い" / "new.mp4", True, "歩く", 1, "wan14i",
                           lambda _: None, lambda: False)
        generate.assert_not_called()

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


@unittest.skipUnless(Studio, "PySide6 required")
class FirstTimeEditingTest(unittest.TestCase):
    """初めて動画編集を開いた人が、名前と見た目だけで、次にすることを選べるか。"""

    @classmethod
    def setUpClass(cls):
        cls.app = create_application()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # 開いたときの幅と名前の長さは、画面の広さで変わる。動かす PC の画面に頼らず、広い画面で測る
        screen = patch("moviemaker.getting_started.available_area", return_value=QRect(0, 0, 1920, 1040))
        screen.start()
        self.addCleanup(screen.stop)
        self.d = Studio(QSettings(str(self.root / "ease.ini"), QSettings.Format.IniFormat), None)
        self.addCleanup(self.d.deleteLater)
        self.d.resize(1280, 800)
        self.d.show()
        self.addCleanup(self.d.hide)
        self.app.processEvents()

    def clips(self, *origins, **fields):
        """静止画の区間を並べる。静止画は、再生の準備を待たずに位置を動かせる。"""
        picture = self.root / "絵.png"
        if not picture.exists():
            pixmap = QPixmap(64, 36)
            pixmap.fill("red")
            pixmap.save(str(picture))
        clips = tuple(Clip(str(picture), 3000, 3000, audio=True, origin=origin) for origin in origins)
        self.d.commit(Movie(clips, **fields), 0)
        self.app.processEvents()

    def button(self, text):
        found = [b for b in self.d.findChildren(QPushButton) if b.text() == text]
        self.assertEqual(len(found), 1, text)
        return found[0]

    def shown(self, widget):
        """欄を下へ送らなくても、全体が見えているか。"""
        self.app.processEvents()
        return widget.isVisible() and widget.visibleRegion().boundingRect().size() == widget.size()

    def test_caption_and_music_are_named_on_the_first_screen(self):
        bar = self.d.tabs.tabBar()
        names = [bar.tabText(i) for i in range(bar.count())]
        for name in ("字幕", "BGM"):
            self.assertIn(name, names)
        for width, height in ((1130, 770), (1280, 800), (1366, 768)):
            self.d.resize(width, height)
            self.app.processEvents()
            # タブが入り切らないと、送る矢印の先に名前が隠れる
            self.assertGreaterEqual(bar.width(), bar.sizeHint().width())
            self.d.tabs.setCurrentIndex(names.index("字幕"))
            self.assertTrue(self.shown(self.d.fields["caption"]), (width, height))
            self.d.tabs.setCurrentIndex(names.index("BGM"))
            self.assertTrue(self.shown(self.button("音楽を選ぶ…")), (width, height))

    def test_every_setting_is_still_reachable(self):
        self.clips("元動画", "元動画", music="曲.wav")
        reached = set()
        for i in range(self.d.tabs.count()):
            self.d.tabs.setCurrentIndex(i)
            self.app.processEvents()
            reached |= {name for name, widget in self.d.fields.items() if widget.isVisible()}
            reached |= {b.text() for b in self.d.findChildren(QPushButton) if b.isVisible()}
        self.assertLessEqual({*self.d.fields, "次との間を生成", "続きを生成", "末尾から先頭へ戻る動画を生成",
                              "つなぎ方を全区間に適用", "効果・速度・音量を全区間に適用", "音楽を選ぶ…", "外す"}, reached)

    def test_saving_the_work_and_making_the_video_are_told_apart(self):
        self.assertIn("動画はできません", self.button("編集の途中を保存").toolTip())
        self.assertTrue(self.button("保存した編集を開く").toolTip())
        self.assertIn("MP4", self.button("動画（MP4）を書き出す").toolTip())
        self.clips("元動画")
        with patch("moviemaker.studio.QFileDialog.getSaveFileName", return_value=(str(self.root / "途中"), "")):
            self.assertTrue(self.d.save())
        self.assertIn("「動画（MP4）を書き出す」", self.d.status.text())

    def test_cutting_buttons_say_which_side_goes_and_stop_at_the_ends(self):
        self.clips("元動画")
        front, back, half = map(self.button, ("ここより前を削る", "ここより後を削る", "ここで2つに分ける"))
        self.button("区間を切り取り")
        # 先頭と末尾、残りが 0.05 秒より短くなる位置では、押しても何も変わらないので、押せなくする
        for at, expected in ((0, (False, False, False)), (20, (True, False, False)), (1500, (True, True, True)),
                             (2980, (False, True, False)), (3000, (False, False, False))):
            with self.subTest(at):
                self.d.slider.setValue(at)
                self.assertEqual((front.isEnabled(), back.isEnabled(), half.isEnabled()), expected)
                for control in (front, back, half):
                    self.assertEqual("先に" in control.toolTip(), not control.isEnabled())
        self.d.slider.setValue(1000)
        front.click()
        self.assertEqual((self.d.movie.clips[0].start, front.isEnabled()), (1000, False))
        self.d.slider.setValue(2000)
        back.click()
        self.assertEqual(self.d.movie.clips[0].end, 2000)

    def test_dividing_with_the_keyboard_at_an_end_says_why_nothing_happened(self):
        self.clips("元動画")
        shortcut = next(k for k in self.d.findChildren(QShortcut) if k.key().toString() == "Ctrl+B")
        shortcut.activated.emit()
        self.assertEqual(len(self.d.movie.clips), 1)
        self.assertIn("0.05 秒以上", self.d.status.text())
        self.d.slider.setValue(1500)
        shortcut.activated.emit()
        self.assertEqual(len(self.d.movie.clips), 2)

    def test_the_note_about_the_plain_preview_stays(self):
        self.clips("元動画")
        self.d.status.setText("ほかの操作の文")
        note = next(l for l in self.d.findChildren(QLabel) if "元の映像" in l.text())
        self.assertTrue(self.shown(note))
        self.assertIn("「完成プレビュー」", note.text())
        play, whole = self.button("この区間を再生"), self.button("完成プレビュー")
        self.assertIs(play.parent(), whole.parent())
        self.assertEqual(play.y(), whole.y())
        self.d.player.playbackStateChanged.emit(QMediaPlayer.PlaybackState.PausedState)
        self.assertEqual(self.d.play.text(), "この区間を再生")

    def test_buttons_that_need_material_wait_for_it(self):
        generate = [self.button(t) for t in ("次との間を生成", "続きを生成", "末尾から先頭へ戻る動画を生成")]
        everywhere = [self.button(t) for t in ("つなぎ方を全区間に適用", "効果・速度・音量を全区間に適用")]
        remove = self.button("外す")
        for control in (*generate, *everywhere, remove):
            self.assertFalse(control.isEnabled(), control.text())
        self.assertNotEqual(generate[1].objectName(), "export")
        self.clips("元動画", "元動画")
        for control in (*generate, *everywhere):
            self.assertTrue(control.isEnabled(), control.text())
        self.d.timeline.setCurrentCell(0, 1)
        self.assertEqual([b.isEnabled() for b in generate], [False, True, True])
        self.clips("元動画", music="曲.wav")
        self.assertTrue(remove.isEnabled())
        remove.click()
        self.assertEqual((self.d.movie.music, remove.isEnabled()), ("", False))

    def exported(self):
        """書き出しの終わりだけを起こす。"""
        path = self.root / "完成.mp4"
        path.write_bytes(b"0")
        self.d.job = SimpleNamespace(deleteLater=lambda: None, error="", preview=False, path=str(path), movie=self.d.movie)
        self.d.finished_export()
        return str(path)

    def test_the_finished_video_can_be_played_and_found_at_once(self):
        self.clips("元動画")
        play, folder = self.button("書き出した動画を再生"), self.button("フォルダーを開く")
        self.assertFalse(play.isVisible() or folder.isVisible())
        path = self.exported()
        self.assertTrue(play.isVisible() and folder.isVisible())
        with patch("moviemaker.studio.Playback") as playback:
            play.click()
        self.assertEqual(playback.call_args.args[0], path)
        with patch("moviemaker.studio.QDesktopServices.openUrl", return_value=True) as opened:
            folder.click()
        self.assertEqual(Path(opened.call_args.args[0].toLocalFile()), self.root)
        Path(path).unlink()
        with patch("moviemaker.studio.Playback") as playback:
            play.click()
        playback.assert_not_called()
        self.assertIn("見つかりません", self.d.status.text())

    def test_the_timeline_leads_to_the_caption_and_the_music(self):
        """字幕と BGM の行を押すと、その欄が開く。何も無い字幕の行なら、続けて字幕を打てる。"""
        self.clips("元動画", "元動画")
        captions, sounds = ([self.d.timeline.item(lane, i).text() for i in range(2)] for lane in (3, 4))
        self.assertEqual(captions, ["＋ 字幕"] * 2)
        self.assertTrue(all("＋ BGM" in text for text in sounds), sounds)

        def press(lane, column):
            table = self.d.timeline
            place = table.visualItemRect(table.item(lane, column)).center()
            QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=place)
            self.app.processEvents()
            return self.d.tabs.tabText(self.d.tabs.currentIndex())
        self.assertEqual(press(3, 1), "字幕")
        self.assertIs(self.d.focusWidget(), self.d.fields["caption"])
        QTest.keyClicks(self.d.focusWidget(), "wave")
        self.assertEqual([clip.caption for clip in self.d.movie.clips], ["", "wave"])
        self.assertEqual(self.d.timeline.item(3, 1).text(), "wave")
        self.assertEqual(press(4, 0), "BGM")
        # 字幕のある行と映像の行では、区間を選ぶだけにし、開いている欄を替えない
        self.assertEqual(press(3, 1), "BGM")
        self.assertEqual(self.d.timeline.currentColumn(), 1)
        self.assertEqual(press(0, 0), "BGM")
        panel = QWidget()
        QVBoxLayout(panel)
        self.d.chat_window = self.d.place_chat(panel)
        self.d.tabs.setCurrentWidget(self.d.chat_window)
        for place in ((3, 0), (4, 0)):  # チャットを開いて区間を選ぶ人から、書きかけの文を隠さない
            self.assertEqual(press(*place), "チャット")
        self.clips("元動画", music="曲.wav")
        self.assertNotIn("＋", self.d.timeline.item(4, 0).text())

    def test_the_empty_caption_leaves_the_keys_to_the_timeline(self):
        """「＋ 字幕」を押しただけの人の Delete・矢印・Ctrl+V を、字幕の欄に取らせない。"""
        self.clips("元動画", "元動画", "元動画")
        table, box = self.d.timeline, self.d.fields["caption"]

        def press(column):
            QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                             pos=table.visualItemRect(table.item(3, column)).center())
            self.assertIs(self.d.focusWidget(), box)
        press(0)
        QTest.keyClick(box, Qt.Key.Key_Right)
        self.assertEqual(table.currentColumn(), 1)
        press(0)
        QTest.keyClick(box, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        self.app.clipboard().setText("メモ")
        press(1)
        QTest.keyClick(box, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual([clip.caption for clip in self.d.movie.clips], [""] * 4)
        press(2)
        QTest.keyClick(box, Qt.Key.Key_Delete)
        self.assertEqual(len(self.d.movie.clips), 3)
        press(0)
        QTest.keyClick(box, Qt.Key.Key_End)
        self.assertEqual(table.currentColumn(), 2)
        # 打ち始めた人が全部消したあとのキーは、字幕の欄が受ける。区間を消さない
        japanese = QInputMethodEvent()
        japanese.setCommitString("波")
        for begin in (lambda: QTest.keyClicks(box, "abc"), lambda: self.app.sendEvent(box, japanese)):
            press(1)
            begin()
            self.assertTrue(self.d.current().caption)
            QTest.keyClick(box, Qt.Key.Key_Home)
            for _ in range(6):
                QTest.keyClick(box, Qt.Key.Key_Delete)
            QTest.keyClick(box, Qt.Key.Key_Left)
            self.assertEqual((len(self.d.movie.clips), table.currentColumn(), self.d.current().caption), (3, 1, ""))
            self.assertIs(self.d.focusWidget(), box)
            table.setFocus()
        # 欄を自分で押した人の Ctrl+V は、字幕に貼る
        QTest.mouseClick(box.viewport(), Qt.MouseButton.LeftButton)
        QTest.keyClick(box, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
        self.assertEqual(self.d.current().caption, "メモ")
        self.assertEqual(len(self.d.movie.clips), 3)

    def test_a_broken_movie_does_not_lead_on(self):
        view = Playback("none.mp4", self.d, following="動画編集で開く")
        view._error(None, "壊れています")
        self.assertFalse(view.following.isEnabled())

    def test_the_finished_movie_plays_without_a_second_press(self):
        self.clips("元動画")
        self.exported()
        with patch("moviemaker.studio.Playback") as playback:
            self.d.play_result.click()
        playback.return_value.player.play.assert_called_once_with()

    def previewed(self, answer):
        """完成プレビューの終わりだけを起こし、窓を answer で閉じる。"""
        self.d.job = SimpleNamespace(deleteLater=lambda: None, error="", preview=True, path="preview.mp4", movie=self.d.movie)
        with patch.object(Playback, "exec", return_value=answer) as shown, \
                patch.object(QMediaPlayer, "play") as play, patch.object(self.d, "export") as export:
            self.d.finished_export()
        shown.assert_called_once_with()
        return play, export

    def test_the_preview_plays_at_once_and_leads_to_the_export(self):
        self.clips("元動画")
        play, export = self.previewed(Playback.NEXT)
        play.assert_called_once_with()
        export.assert_called_once_with(False)
        self.assertFalse(self.previewed(0)[1].called)
        view = Playback("none.mp4", self.d, following="動画（MP4）を書き出す")
        view.following.click()
        self.assertEqual(view.result(), Playback.NEXT)
        self.assertIsNone(Playback("none.mp4", self.d).following)

    def test_files_are_looked_for_where_they_are(self):
        """素材は動画の保存先、BGM はミュージックから探し始める。次からは、前に選んだ場所から始める。"""
        movies, tunes, other = (self.root / name for name in ("動画", "音楽", "別"))
        for folder in (movies, tunes, other):
            folder.mkdir()
        self.d.settings.setValue("video/default-folder", str(movies))
        picked = other / "曲.wav"
        picked.write_bytes(b"0")

        def started(name, press, answer):
            with patch.object(QFileDialog, name, return_value=answer) as asked:
                press()
            return Path(asked.call_args.args[2])
        with patch("moviemaker.save_location.QStandardPaths.writableLocation", return_value=str(tunes)):
            self.assertEqual(started("getOpenFileNames", self.d.choose, ([], "")), movies)
            self.assertEqual(started("getOpenFileName", self.d.music, ("", "")), tunes)
            self.assertEqual(started("getOpenFileName", self.d.music, (str(picked), "")), tunes)
            self.assertEqual(started("getOpenFileName", self.d.music, ("", "")), other)
            self.assertEqual(started("getOpenFileNames", self.d.choose, ([], "")), movies)
            with patch.object(self.d, "add_paths"):
                started("getOpenFileNames", self.d.choose, ([str(picked)], ""))
            self.assertEqual(started("getOpenFileNames", self.d.choose, ([], "")), other)
            picked.unlink()
            other.rmdir()  # 前の場所が無くなったら、始めの場所に戻す
            self.assertEqual(started("getOpenFileNames", self.d.choose, ([], "")), movies)

    def test_closing_while_making_a_video_says_why_and_how(self):
        for press in (self.d.close, lambda: QTest.keyClick(self.d, Qt.Key.Key_Escape)):
            job = Encode(self.d.movie, str(self.root / "a.mp4"), False, self.d)
            with patch.object(job, "start"):  # 書き出しは始めず、進み具合だけを送る
                self.d.start_job(job)
            job.stage.emit("クリップ 1 / 2 を処理中")
            self.assertEqual(self.d.status.text(), "クリップ 1 / 2 を処理中")
            press()
            self.app.processEvents()
            self.assertTrue(self.d.isVisible())
            for stage in ("クリップ 1 / 2 を処理中", "クリップ 2 / 2 を処理中"):  # 進み具合が替わっても残る
                self.assertEqual(self.d.status.text(), f"{stage}\n作成中です。閉じるには、先に「中止」を押してください。")
                job.stage.emit("クリップ 2 / 2 を処理中")
            job.error = "書き出しを中止しました。"
            self.d.finished_export()
            self.assertEqual(self.d.status.text(), "書き出しを中止しました。")

    def test_closing_after_the_export_says_the_video_is_done(self):
        self.clips("元動画")
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as question:
            self.d.reject()
            self.assertNotIn("書き出し済み", question.call_args.args[2])
            self.exported()
            # 編集の続きを動画の隣に残せないときは、黙って捨てずに聞く
            with patch.object(Movie, "save", side_effect=PermissionError()):
                self.d.reject()
            self.assertIn("書き出し済み", question.call_args.args[2])
            self.assertTrue(self.d.isVisible())
            self.d.fields["caption"].setPlainText("書き出しの後に足した字幕")
            self.d.reject()
            self.assertNotIn("書き出し済み", question.call_args.args[2])

    def test_a_number_left_in_the_field_is_asked_about_when_closing(self):
        """書き出したあとに打っただけの数字を、黙って捨てて閉じない。"""
        for press in (self.d.close, lambda: QTest.keyClick(self.d, Qt.Key.Key_Escape)):
            self.clips("元動画")
            self.exported()
            field = self.d.fields["volume"]
            field.setFocus()
            field.lineEdit().selectAll()
            QTest.keyClicks(field.lineEdit(), "50")
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as question:
                press()
            question.assert_called_once()
            self.assertTrue(self.d.isVisible())
            self.assertEqual(self.d.movie.clips[0].volume, 50)

    def test_closing_after_the_export_keeps_the_edit_beside_the_video(self):
        """書き出した人に、もう 1 つの質問をせずに閉じ、続きから編集できる物を残す。"""
        self.clips("元動画", "元動画")
        self.d.fields["caption"].setPlainText("夕暮れの海")
        taken = self.root / "完成.movie.json"
        taken.write_text("別の編集", encoding="utf8")
        self.exported()
        self.assertIn("続きから編集", self.d.status.text())
        with patch.object(QMessageBox, "question") as question:
            self.d.close()
        question.assert_not_called()
        self.assertFalse(self.d.isVisible())
        self.assertEqual(taken.read_text(encoding="utf8"), "別の編集")
        kept = self.root / "完成_02.movie.json"
        self.assertEqual([clip.caption for clip in Movie.load(kept).clips], ["夕暮れの海", ""])
        # 「保存した編集を開く」は、その動画と編集のある所から始まる
        again = Studio(self.d.settings, None)
        self.addCleanup(again.deleteLater)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(kept), "")) as chosen:
            again.load()
        self.assertEqual(Path(chosen.call_args.args[2]), self.root)
        self.assertEqual(again.movie, Movie.load(kept))

    def test_an_edit_that_was_not_exported_or_has_its_own_file_is_still_asked_about(self):
        buttons = QMessageBox.StandardButton
        self.clips("元動画")
        path = Path(self.exported())
        path.unlink()  # 動画を片付けたあとの場所には、何も作らない
        with patch.object(QMessageBox, "question", return_value=buttons.Cancel) as question:
            self.d.reject()
            self.assertEqual((question.call_count, self.d.isVisible()), (1, True))
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(self.root / "旅行"), "")) as named:
                self.d.save()
            self.assertEqual(Path(named.call_args.args[2]).parent, self.root)
            # 自分で付けた名前の編集がある人には、直した分をどうするかを聞く。別の名前に残すと、開いた編集が古いままになる
            self.d.fields["caption"].setPlainText("直した分")
            self.exported()
            self.assertNotIn("続きから編集", self.d.status.text())
            self.d.reject()
            self.assertEqual((question.call_count, self.d.isVisible()), (2, True))
        self.assertEqual([f.name for f in self.root.glob("*.movie.json")], ["旅行.movie.json"])

    def test_typing_is_undone_at_once_and_does_not_push_the_cuts_out(self):
        """字幕を 1 文字ずつ戻させない。長い字幕を打っても、前に切った所まで戻れる。"""
        self.clips("元動画", "元動画")
        self.d.slider.setValue(1000)
        self.d.trim_in.click()
        box = self.d.fields["caption"]
        self.d.tabs.setCurrentIndex(1)
        self.d.activateWindow()
        box.setFocus()
        QTest.keyClicks(box, "a" * 150)
        self.d.undo.click()
        self.assertEqual((self.d.current().caption, self.d.current().start), ("", 1000))
        self.d.redo.click()
        self.assertEqual(self.d.current().caption, "a" * 150)
        self.d.undo.click()
        self.d.undo.click()
        self.assertEqual(self.d.current().start, 0)
        # 1 文字ずつ消しても、消す前の字幕に戻せる。打った分と消した分で 2 回
        steps = len(self.d.undo_stack)
        box.setFocus()
        QTest.keyClicks(box, "ab")
        QTest.keyClick(box, Qt.Key.Key_Backspace)
        QTest.keyClick(box, Qt.Key.Key_Backspace)
        self.assertEqual(len(self.d.undo_stack), steps + 2)
        self.d.undo.click()
        self.assertEqual(self.d.current().caption, "ab")

    def caption_box(self):
        """切ったあとに、字幕の欄へ入ったところ。"""
        self.clips("元動画", "元動画")
        self.d.slider.setValue(1000)
        self.d.trim_in.click()
        self.d.tabs.setCurrentIndex(1)
        self.d.activateWindow()
        box = self.d.fields["caption"]
        box.setFocus()
        return box

    def test_a_caption_cleared_by_mistake_comes_back(self):
        box = self.caption_box()
        QTest.keyClicks(box, "hello world caption")
        box.selectAll()
        QTest.keyClick(box, Qt.Key.Key_Delete)
        self.assertEqual(self.d.current().caption, "")
        QTest.mouseClick(self.d.undo, Qt.MouseButton.LeftButton)
        self.assertEqual((self.d.current().caption, self.d.current().start), ("hello world caption", 1000))
        self.d.redo.click()
        self.assertEqual(self.d.current().caption, "")
        self.d.undo.click()
        self.d.undo.click()
        self.assertEqual((self.d.current().caption, self.d.current().start), ("", 1000))

    def test_replaced_and_pasted_text_is_its_own_undo(self):
        box = self.caption_box()
        QTest.keyClicks(box, "first text")
        box.selectAll()
        QTest.keyClicks(box, "XYZ")  # 打ち替えた 1 文字目と、続きの文字は 1 回
        box.insertPlainText("貼った文")  # 貼り付け。クリップボードは、動かす PC の中身を変えないよう使わない
        QTest.keyClicks(box, "ab")
        seen = [self.d.current().caption]
        for _ in range(4):
            self.d.undo.click()
            seen.append(self.d.current().caption)
        self.assertEqual(seen, ["XYZ貼った文ab", "XYZ貼った文", "XYZ", "first text", ""])
        self.assertEqual(self.d.current().start, 1000)

    def test_words_from_the_input_method_are_undone_together(self):
        """日本語入力は、変換を決めるたびに何文字も入る。貼り付けと同じに数えると、長い字幕で切った所まで戻れない。"""
        box = self.caption_box()
        steps = len(self.d.undo_stack)
        for word in ("夕暮れの", "海を", "歩く"):
            for preedit, commit in (("かな", ""), ("", word)):
                event = QInputMethodEvent(preedit, [])
                event.setCommitString(commit)
                self.app.sendEvent(box, event)
        self.assertEqual((self.d.current().caption, len(self.d.undo_stack)), ("夕暮れの海を歩く", steps + 1))

    def test_a_typed_number_is_its_own_undo(self):
        """打って決めた値へは、欄を離れても、Enter で決めても、1 つずつ戻れる。"""
        self.clips("元動画", "元動画")
        self.d.activateWindow()
        level = self.d.level

        def typed(field, text, leave):
            field.setFocus()
            field.selectAll()
            QTest.keyClicks(field, text)
            if leave:
                self.d.slider.setFocus()
            else:
                QTest.keyClick(field, Qt.Key.Key_Return)
        for field, page, first, second, read in (
                (self.d.fields["volume"], 0, 50, 150, lambda: self.d.current().volume),
                (self.d.fields["start"], 0, 1, 2, lambda: self.d.current().start / 1000),
                (level, 2, 50, 70, lambda: self.d.movie.level)):
            self.d.tabs.setCurrentIndex(page)
            before, step = read(), field.singleStep()
            for leave in (True, False):
                with self.subTest(field=field.accessibleName(), leave=leave):
                    steps = len(self.d.undo_stack)
                    typed(field, str(first), leave)
                    field.setFocus()
                    QTest.keyClick(field, Qt.Key.Key_Up)
                    QTest.keyClick(field, Qt.Key.Key_Up)
                    typed(field, str(second), leave)
                    self.assertEqual(len(self.d.undo_stack), steps + 3)
                    seen = [read()]
                    for _ in range(3):
                        self.d.undo.click()
                        seen.append(read())
                    self.assertEqual([round(value, 3) for value in seen],
                                     [second, round(first + 2 * step, 3), first, before])

    def test_a_number_typed_just_before_the_arrows_is_its_own_undo(self):
        """Enter を押さず、欄も離れずに矢印キーや上下のボタンへ移っても、打った値へ戻れる。"""
        self.clips("元動画", "元動画")
        self.d.activateWindow()

        def key(field):
            QTest.keyClick(field, Qt.Key.Key_Up)

        def button(field):
            option = QStyleOptionSpinBox()
            field.initStyleOption(option)
            place = field.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option,
                                                 QStyle.SubControl.SC_SpinBoxUp, field)
            QTest.mouseClick(field, Qt.MouseButton.LeftButton, pos=place.center())
        for field, page, number, read in (
                (self.d.fields["volume"], 0, 50, lambda: self.d.current().volume),
                (self.d.fields["start"], 0, 2, lambda: self.d.current().start / 1000),
                (self.d.level, 2, 60, lambda: self.d.movie.level)):
            self.d.tabs.setCurrentIndex(page)
            before, step = read(), field.singleStep()
            for up in (key, button):
                for first in (0, 3):  # 打つ前にも矢印キーを使ったとき
                    with self.subTest(field=field.accessibleName(), up=up.__name__, first=first):
                        self.app.processEvents()
                        steps = len(self.d.undo_stack)
                        field.setFocus()
                        for _ in range(first):
                            up(field)
                        field.selectAll()
                        QTest.keyClicks(field, str(number))
                        for _ in range(3):
                            up(field)
                        wanted = [number + 3 * step, number] + [before + first * step] * bool(first) + [before]
                        wanted = [round(value, 3) for value in wanted]
                        self.assertEqual(len(self.d.undo_stack), steps + len(wanted) - 1)
                        seen = [read()]
                        for _ in wanted[1:]:
                            self.d.undo.click()
                            seen.append(read())
                        self.assertEqual([round(value, 3) for value in seen], wanted)
                        for value in reversed(wanted[:-1]):
                            self.d.redo.click()
                            self.assertEqual(round(read(), 3), value)
                        for _ in wanted[1:]:
                            self.d.undo.click()

    def test_space_plays_and_stops_except_where_it_already_has_a_job(self):
        self.clips("元動画")
        self.d.activateWindow()
        self.d.play.setEnabled(True)  # 静止画では押せない。動画の読み込みに頼らず、キーの行き先だけを見る
        player, space = self.d.player, Qt.Key.Key_Space
        with patch.object(player, "play") as play, patch.object(player, "pause") as pause:
            for place in (self.d.timeline, self.d.slider, self.d.tabs.tabBar()):
                with self.subTest(place=type(place).__name__):
                    play.reset_mock()
                    pause.reset_mock()
                    place.setFocus()
                    QTest.keyClick(place, space)
                    self.assertEqual((play.call_count, pause.call_count), (1, 0))
                    with patch.object(player, "isPlaying", return_value=True):
                        QTest.keyClick(place, space)
                    self.assertEqual((play.call_count, pause.call_count), (1, 1))
            play.reset_mock()
            self.d.tabs.setCurrentIndex(1)
            box = self.d.fields["caption"]
            box.setFocus()
            QTest.keyClicks(box, "a b")
            self.assertEqual(self.d.current().caption, "a b")
            self.d.tabs.setCurrentIndex(3)
            fade = self.d.fields["fade"]
            fade.setFocus()
            QTest.keyClick(fade, space)
            self.assertTrue(self.d.current().fade)
            for field, page in ((self.d.fields["volume"], 0), (self.d.level, 2), (self.d.fields["effect"], 3)):
                self.d.tabs.setCurrentIndex(page)
                field.setFocus()
                QTest.keyClick(field, space)
                if page == 3:
                    field.hidePopup()
            count = len(self.d.movie.clips)
            self.d.duplicate.setFocus()
            QTest.keyClick(self.d.duplicate, space)
            self.assertEqual(len(self.d.movie.clips), count + 1)
            play.assert_not_called()
            self.d.play.setEnabled(True)
            self.d.play.setFocus()
            QTest.keyClick(self.d.play, space)
            play.assert_called_once()  # ボタンを押した分だけ。二重に動かして、すぐ止めない

    def test_space_plays_the_video_window_from_the_start(self):
        view = Playback("none.mp4", self.d)
        self.addCleanup(view.deleteLater)
        view.player.blockSignals(True)  # 動画のファイルは作らない。読めない知らせで、ボタンを止めさせない
        view.show()
        view.activateWindow()
        view.play_button.setEnabled(True)
        with patch.object(view.player, "isSeekable", return_value=True), \
                patch.object(view.player, "duration", return_value=3000), patch.object(view.player, "play") as play:
            view._duration(3000)
            self.assertIs(view.focusWidget(), view.seek)
            QTest.keyClick(view.seek, Qt.Key.Key_Space)
            play.assert_called_once()
            view.play_button.setFocus()
            view._duration(3000)  # あとから届いた知らせで、選んだボタンから動かさない
            QTest.keyClick(view.focusWidget(), Qt.Key.Key_Space)
            self.assertEqual(play.call_count, 2)
            self.assertIs(view.focusWidget(), view.play_button)
            view.dismiss.setFocus()
            QTest.keyClick(view.dismiss, Qt.Key.Key_Space)
        self.assertFalse(view.isVisible())
        self.assertEqual(play.call_count, 2)

    def test_each_visit_to_a_field_is_its_own_undo(self):
        self.clips("元動画", "元動画")
        steps = len(self.d.undo_stack)
        speed, volume, level = self.d.fields["speed"], self.d.fields["volume"], self.d.level
        self.d.activateWindow()

        def turn(field, page, times=3):
            self.d.tabs.setCurrentIndex(page)
            field.setFocus()
            for _ in range(times):
                QTest.keyClick(field, Qt.Key.Key_Down)
        turn(speed, 0)
        turn(volume, 0)
        turn(speed, 0)  # 一度離れてから直した分は、前の分と別に戻せる
        turn(level, 2)
        self.assertEqual(len(self.d.undo_stack), steps + 4)
        self.d.timeline.setCurrentCell(0, 1)
        turn(level, 2, 1)
        self.d.fields["fade"].click()
        self.d.fields["fade"].click()  # 1 回ごとに決まる欄は、まとめない
        self.assertEqual(len(self.d.undo_stack), steps + 7)
        for _ in range(7):
            self.d.undo.click()
        self.assertEqual((self.d.movie.clips[0].speed, self.d.movie.clips[0].volume, self.d.movie.level), (1, 100, 25))

    def test_pressing_the_bar_goes_there_and_the_keys_move_a_useful_step(self):
        """横の線を押した人を、押した所へ移す。10 ミリ秒しか動かないと、つまみを引きずる方法に気付くまで切れない。"""
        self.clips("元動画", fps=25.0)
        view = Playback("none.mp4", self.d)
        self.addCleanup(view.deleteLater)
        view.player.blockSignals(True)  # 無い動画なので、読めない知らせが途中で届くと、つまみが止まる
        view._duration(3000)
        view.seek.setEnabled(True)
        view.show()
        self.app.processEvents()
        for bar in (self.d.slider, view.seek):
            for part in (.5, .25, .75):
                QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=QPoint(round(bar.width() * part), bar.height() // 2))
                self.assertAlmostEqual(bar.sliderPosition(), 3000 * part, delta=60)
            place = [QPoint(round(bar.width() * part), bar.height() // 2) for part in (.2, .5)]
            QTest.mousePress(bar, Qt.MouseButton.LeftButton, pos=place[0])  # 押したまま引くと、続けて動く
            QTest.mouseMove(bar, place[1])
            QTest.mouseRelease(bar, Qt.MouseButton.LeftButton, pos=place[1])
            self.assertAlmostEqual(bar.sliderPosition(), 1500, delta=60)
        slider = self.d.slider
        slider.setValue(1000)
        QTest.keyClick(slider, Qt.Key.Key_Right)
        self.assertEqual(slider.value(), 1040)  # 25 fps の 1 コマ
        QTest.keyClick(slider, Qt.Key.Key_PageUp)
        self.assertEqual(slider.value(), 2040)
        with patch.object(view.player, "setPosition") as moved:
            QTest.mouseClick(view.seek, Qt.MouseButton.LeftButton, pos=place[0])
        self.assertAlmostEqual(moved.call_args.args[0], 600, delta=60)
        view.reject()

    def test_the_wheel_scrolls_instead_of_changing_a_value_not_chosen(self):
        self.clips("元動画")
        self.d.activateWindow()

        def wheel(widget):
            # 窓に届けると、受け取らない欄からスクロールの欄へ渡る、実際のマウスと同じ経路を通る
            self.app.processEvents()
            QTest.wheelEvent(self.d.windowHandle(), QPointF(widget.mapTo(self.d, widget.rect().center())), QPoint(0, -120))
            self.app.processEvents()
        self.d.resize(1130, 620)
        for i in range(self.d.tabs.count()):  # 文字の小さい PC でも、下へ送れる長さにする
            self.d.tabs.widget(i).widget().setMinimumHeight(900)
        for name in ("speed", "volume", "effect", "font", "brightness"):
            with self.subTest(name):
                field = self.d.fields[name]
                page = next(i for i in range(self.d.tabs.count()) if self.d.tabs.widget(i).isAncestorOf(field))
                self.d.tabs.setCurrentIndex(page)
                self.d.tabs.widget(page).verticalScrollBar().setValue(0)  # 欄がタブの見出しの下に隠れない位置にする
                self.d.timeline.setFocus()
                before = self.d.movie
                wheel(field)
                self.assertEqual(self.d.movie, before)
                self.assertFalse(field.hasFocus())
                self.assertEqual(self.d.tabs.currentIndex(), page)
        bar = self.d.tabs.widget(page).verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        self.assertGreater(bar.value(), 0)
        bar.setValue(0)
        self.d.fields["brightness"].setFocus()
        wheel(self.d.fields["brightness"])
        self.assertNotEqual(self.d.movie, before)

    def test_fields_wider_than_the_tab_names_are_not_cut(self):
        """文字の幅は PC で違う。欄がタブの名前の並びより広い PC でも、欄の右の端を横へ送った先に隠さない。"""
        for name in ("speed", "font", "effect", "brightness"):
            with self.subTest(name):
                field = self.d.fields[name]
                before = field.minimumWidth()
                field.setMinimumWidth(330)
                self.d.fit_names()
                self.d.resize(1, 620)
                for i in range(self.d.tabs.count()):
                    self.d.tabs.setCurrentIndex(i)
                    self.app.processEvents()
                    page = self.d.tabs.widget(i)
                    self.assertEqual(page.horizontalScrollBar().maximum(), 0, self.d.tabs.tabText(i))
                field.setMinimumWidth(before)

    def test_the_window_shrinks_as_far_as_before_with_every_part_usable(self):
        # 配色で部品の幅が変わるので、利用者と同じく、入口の画面から開いた形で測る
        editor = Editor(self.d.settings)
        self.addCleanup(editor.deleteLater)
        self.d = Studio(self.d.settings, editor)
        self.d.show()
        for _ in range(5):  # 人が素材を足すのは、画面が落ち着いたあと
            self.app.processEvents()
        self.clips("元動画", "生成", "続き", music="曲.wav")
        for control in (self.d.stop, self.d.play_result, self.d.open_result):
            control.show()
        wide = {b.text() for b in self.d.findChildren(QPushButton)}
        self.d.resize(1, 1)
        self.app.processEvents()
        for _ in range(5):
            self.app.processEvents()
        # 部品が要る幅より、広いままにしない。前に出していた長い名前の幅が残ると、ここで分かる
        smallest = self.d.width()
        rows = [(split.widget(0).minimumSizeHint().width(), split.widget(1).minimumWidth())
                for split in self.d.findChildren(QSplitter)]
        self.assertEqual(self.d.tabs.tabText(3), "効果")
        needed = self.d.show_names(True).width()
        self.assertLessEqual(smallest, needed, rows)
        # 前の版の下限は 820。文字の幅は PC で違うので、測ったときと同じ幅の文字のときだけ比べる
        metrics = QFontMetrics(self.d.play.font())
        if [metrics.horizontalAdvance(text) for text in ("動画編集の区間を再生", "0123456789 MP4 fps")] == [130, 122]:
            self.assertLessEqual(smallest, 820)
        bar = self.d.tabs.tabBar()
        self.assertGreaterEqual(bar.width(), bar.sizeHint().width())
        for i in range(self.d.tabs.count()):
            self.d.tabs.setCurrentIndex(i)
            self.app.processEvents()
            self.assertEqual(self.d.tabs.widget(i).horizontalScrollBar().maximum(), 0, bar.tabText(i))
            for control in self.d.findChildren(QWidget):
                if not control.isVisible() or not isinstance(control, (QPushButton, type(self.d.rate))):
                    continue
                name = control.text() if isinstance(control, QPushButton) else control.accessibleName()
                if control is not self.d.compare_box:  # 前の版から、長い素材の名前は末尾を省く
                    self.assertGreaterEqual(control.width(), control.minimumSizeHint().width(), name)
                left = control.mapTo(self.d, QPoint(0, 0)).x()
                self.assertGreaterEqual(left, 0, name)
                self.assertLessEqual(left + control.width(), self.d.width(), name)
        self.d.player.playbackStateChanged.emit(QMediaPlayer.PlaybackState.PausedState)
        self.assertEqual(self.d.play.text(), "区間を再生")
        # 広げると、元の名前に戻る
        self.d.resize(1280, 800)
        self.app.processEvents()
        self.assertEqual({b.text() for b in self.d.findChildren(QPushButton)}, wide)
        self.assertIn("効果・つなぎ", [bar.tabText(i) for i in range(bar.count())])

    def test_names_are_never_cut_at_any_width_after_the_list_changes(self):
        editor = Editor(self.d.settings)
        self.addCleanup(editor.deleteLater)
        self.d = Studio(self.d.settings, editor)
        self.d.show()
        for clips in ((), ("元動画",), ("元動画", "生成")):
            self.clips(*clips)
            for width in (820, 900, 960, 990, 1000, 1010, 1130):
                self.d.resize(width, 700)
                for _ in range(5):
                    self.app.processEvents()
                self.d.refresh(0)
                self.app.processEvents()
                with self.subTest(clips=len(clips), width=width):
                    cut = [b.text() for b in self.d.findChildren(QPushButton)
                           if b.isVisible() and b.width() < b.minimumSizeHint().width()]
                    self.assertEqual(cut, [])

    def test_opening_another_edit_forgets_the_exported_video(self):
        self.clips("元動画")
        self.exported()
        other = self.root / "別.movie.json"
        self.d.movie.save(str(other))
        with patch("moviemaker.studio.QFileDialog.getOpenFileName", return_value=(str(other), "")):
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel):
                self.d.load()
            self.assertTrue(self.d.play_result.isVisible())  # 開くのをやめたら、そのまま
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard):
                self.d.load()
        self.assertFalse(self.d.play_result.isVisible() or self.d.open_result.isVisible())
        self.assertIsNone(self.d.exported)

    def test_coming_back_to_a_tab_does_not_choose_the_field_again(self):
        self.clips("元動画")
        self.d.activateWindow()
        field, tabs = self.d.fields["brightness"], self.d.tabs
        page = next(i for i in range(tabs.count()) if tabs.widget(i).isAncestorOf(field))
        tabs.setCurrentIndex(page)
        self.app.processEvents()
        QTest.mouseClick(field, Qt.MouseButton.LeftButton)
        self.assertTrue(field.hasFocus())
        for i in (0, page):
            QTest.mouseClick(tabs.tabBar(), Qt.MouseButton.LeftButton, pos=tabs.tabBar().tabRect(i).center())
            self.app.processEvents()
        self.assertEqual(tabs.currentIndex(), page)
        self.assertFalse(field.hasFocus())
        before = self.d.movie
        QTest.wheelEvent(self.d.windowHandle(), QPointF(field.mapTo(self.d, field.rect().center())), QPoint(0, -120))
        self.assertEqual(self.d.movie, before)

    def test_the_production_chat_starts_ai_drawing_like_wan(self):
        started = []
        owner = QWidget()
        self.addCleanup(owner.deleteLater)
        owner.video_backend = lambda: ("turbo", "")
        owner._video_fps = lambda: 24
        owner.can_generate_from_studio = lambda: True
        owner.chat_command = lambda raw: started.append(raw) or ""
        for text, refusal in (("生成: 猫が歩く 181秒", "1〜180秒"), ("生成: 猫が歩く 25fps", "fpsから"), ("生成: 4秒", "絵の内容"),
                              ("生成: 猫が歩く 10秒", "")):
            with self.subTest(text):
                studio = Studio(self.d.settings, owner)
                studio.show()
                if refusal:
                    with self.assertRaisesRegex(ValueError, refusal):
                        studio.generate_from_chat(text)
                    self.assertEqual((studio.isVisible(), started), (True, []))
                    studio.hide()
                else:
                    studio.generate_from_chat(text)
                    self.assertEqual((studio.isVisible(), started), (False, [text]))

    def test_only_the_rows_and_boxes_in_use_are_shown(self):
        def rows():
            return [not self.d.timeline.isRowHidden(i) for i in range(5)]
        self.assertEqual((rows(), self.d.compare_box.isVisible()), ([True, False, False, True, True], False))
        self.clips("元動画")
        self.assertFalse(self.d.compare_box.isVisible())
        self.clips("元動画", "生成")
        self.assertEqual((rows(), self.d.compare_box.isVisible()), ([True, True, False, True, True], True))
        self.clips("元動画", "続き")
        self.assertEqual(rows(), [True, False, True, True, True])
        self.d.undo.click()
        self.assertEqual(rows(), [True, True, False, True, True])

    def test_the_frame_rate_reads_whole_and_keeps_its_exact_value(self):
        self.clips("元動画", fps=24.0)
        self.assertEqual(self.d.rate.currentText(), "24 fps")
        self.assertGreaterEqual(self.d.rate.width(), self.d.rate.sizeHint().width())
        exact = 30000 / 1001
        self.clips("元動画", fps=exact)
        self.assertEqual(self.d.rate.currentText(), "29.97 fps")
        self.d.size_box.setCurrentIndex((self.d.size_box.currentIndex() + 1) % self.d.size_box.count())
        self.assertEqual(self.d.movie.fps, exact)
        self.d.rate.setCurrentIndex(self.d.rate.findText("60 fps"))
        self.assertEqual(self.d.movie.fps, 60)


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
