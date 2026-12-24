"""ffmpeg を、PC の設定や一時的な失敗に左右されずに起動できることの試験。"""
import ast
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from moviemaker import media_check, pipeline
from moviemaker.frames import Frame

REAL = pipeline.find_ffmpeg() if shutil.which("ffmpeg") or pipeline._packaged_ffmpeg() else None
SOURCES = Path(pipeline.__file__).parent
# AI 用の Python で単体のスクリプトとして動き、moviemaker の部品を読めない。アプリからは、ffmpeg を使う道を通らない。
ALONE = {"reference_video.py"}


def picture(shade=90):
    return Frame(32, 16, bytes([shade, 40, 20]) * (32 * 16))


class Place(unittest.TestCase):
    """配布版の置き場（_MEIPASS）を模したフォルダーを作る。"""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.binaries = self.root / "imageio_ffmpeg" / "binaries"
        self.binaries.mkdir(parents=True)
        (self.binaries / "__init__.py").write_text("")
        (self.binaries / "README.md").write_text("")
        self.enterContext(mock.patch.object(sys, "_MEIPASS", str(self.root), create=True))
        self.enterContext(mock.patch.object(pipeline, "_refused_at", None))

    def packaged(self, data=b"program"):
        path = self.binaries / ("ffmpeg-win-x86_64-v7.1.exe" if os.name == "nt" else "ffmpeg-linux-x86_64-v7.0.2")
        path.write_bytes(data)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path


class FindTest(Place):
    def test_the_packaged_one_wins_over_the_environment(self):
        """ほかのソフトが残した IMAGEIO_FFMPEG_EXE が、何を指していても、同梱の物を使う。"""
        packaged = self.packaged()
        other = self.root / "other-ffmpeg"
        other.write_bytes(b"old")
        for value in (str(self.root / "gone" / "ffmpeg.exe"), str(other)):
            with self.subTest(value), mock.patch.dict(os.environ, {"IMAGEIO_FFMPEG_EXE": value, "PATH": ""}):
                self.assertEqual(pipeline.find_ffmpeg(), str(packaged))

    def test_looking_for_it_starts_nothing(self):
        """画面の側からも呼ぶので、起動の検査を待たせない。"""
        self.packaged()
        with mock.patch.object(subprocess, "Popen", side_effect=AssertionError("起動した")):
            pipeline.find_ffmpeg()

    @unittest.skipUnless(REAL, "ffmpeg の無い環境")
    def test_a_movie_is_written_with_a_broken_environment(self):
        # 本物を同梱の場所に置く。Windows でも動くように、リンクではなく写す。
        packaged = self.packaged(Path(REAL).resolve().read_bytes())
        out = self.root / "out.mp4"
        used = []
        real = subprocess.run

        def run(command, *args, **how):
            used.append(command[0])
            return real(command, *args, **how)
        with mock.patch.dict(os.environ, {"IMAGEIO_FFMPEG_EXE": str(self.root / "gone.exe"), "PATH": ""}), \
                mock.patch.object(subprocess, "run", run):
            pipeline._encode([picture(), picture(200)], 24, str(out), str(self.root))
            media_check.require_decodable_video(out)
        self.assertEqual(set(used), {str(packaged)})


class LaunchTest(Place):
    def setUp(self):
        super().setUp()
        self.first, self.second = str(self.packaged()), str(self.root / "second")
        Path(self.second).write_bytes(b"x")
        self.enterContext(mock.patch.object(pipeline, "_ffmpeg_places", lambda: iter([self.first, self.second])))
        self.slept = []
        self.enterContext(mock.patch.object(pipeline.time, "sleep", self.slept.append))
        self.asked = []

    def launch(self, answer, **how):
        def run(command, **_how):
            self.asked.append(command[0])
            return answer(command[0], len(self.asked))
        with mock.patch.object(subprocess, "run", run):
            return pipeline.ffmpeg_run(["-version"], **how)

    def test_a_refusal_that_passes_is_tried_again(self):
        def answer(_place, count):
            if count < 3:
                raise PermissionError(13, "検査中")
            return "動いた"
        self.assertEqual(self.launch(answer), "動いた")
        self.assertEqual(self.asked, [self.first] * 3)
        self.assertGreater(sum(self.slept), 0)

    def test_a_broken_file_gives_way_to_the_next_place(self):
        def answer(place, _count):
            if place == self.first:
                raise OSError(8, "Exec format error")
            return "動いた"
        self.assertEqual(self.launch(answer), "動いた")
        self.assertEqual(self.asked, [self.first, self.second])

    def test_a_refusal_is_told_in_japanese_and_not_remembered(self):
        def refuse(_place, _count):
            raise PermissionError(13, "Access is denied")
        with self.assertRaises(pipeline.FfmpegRefused) as caught:
            self.launch(refuse)
        self.assertIn("ffmpeg", str(caught.exception))
        self.assertIn("セキュリティーソフト", str(caught.exception))
        self.assertIn(self.first, str(caught.exception))
        self.assertNotIn("見つかりません", str(caught.exception))
        self.assertEqual(self.launch(lambda *_: "動いた"), "動いた")

    def test_repeated_refusals_do_not_keep_the_screen_waiting(self):
        def refuse(_place, _count):
            raise PermissionError(13, "Access is denied")
        for _ in range(2):
            with self.assertRaises(pipeline.FfmpegRefused):
                self.launch(refuse)
            waited, self.slept[:] = sum(self.slept), []
        self.assertEqual(waited, 0)

    def test_a_writing_in_the_background_still_waits(self):
        """履歴の絵などが断られた直後でも、裏の書き出しは、短い拒否が終わるのを待ってやり直す。"""
        def refuse(_place, _count):
            raise PermissionError(13, "Access is denied")
        with self.assertRaises(pipeline.FfmpegRefused):
            self.launch(refuse)
        self.asked[:], self.slept[:], done = [], [], []

        def passing(_place, count):
            if count < 3:
                raise PermissionError(13, "検査中")
            return "動いた"
        writing = threading.Thread(target=lambda: done.append(self.launch(passing)))
        writing.start()
        writing.join(10)
        self.assertEqual((done, self.asked), (["動いた"], [self.first] * 3))
        self.assertGreater(sum(self.slept), 0)

    def test_another_kind_of_failure_is_not_called_a_refusal(self):
        def answer(_place, _count):
            raise MemoryError()
        with self.assertRaises(MemoryError):
            self.launch(answer)
        too_long = OSError(7, "Argument list too long")

        def long(_place, _count):
            raise too_long
        with self.assertRaises(OSError) as caught:
            self.launch(long)
        self.assertIs(caught.exception, too_long)
        self.assertEqual(len(self.asked), 2)

    def test_no_console_window_is_shown(self):
        """黒い窓が出ると、利用者が閉じて、作成ごと止めてしまう。"""
        seen = []
        with mock.patch.object(pipeline, "NO_WINDOW", 1234), \
                mock.patch.object(subprocess, "run", lambda command, **how: seen.append(how)), \
                mock.patch.object(subprocess, "Popen", lambda command, **how: seen.append(how)):
            pipeline.ffmpeg_run(["-version"])
            pipeline.ffmpeg_start(["-version"])
        self.assertEqual([how["creationflags"] for how in seen], [1234, 1234])


# ffmpeg の場所を知る手段。場所を変数に入れてから起動しても見つけられるように、場所を聞くこと自体を数える
PLACES = {"find_ffmpeg", "_packaged_ffmpeg", "_ffmpeg_places", "imageio_ffmpeg", "get_ffmpeg_exe", "IMAGEIO_FFMPEG_EXE"}
# 場所を聞いてよい所。desktop.py は、あるかどうかを見るだけ。smoke_checks.py は、アプリからは通らない検査
ASKING = {"desktop.py": 1, "smoke_checks.py": 3}


def own_starts(source):
    """共通の関数を通らずに ffmpeg を起動している、または、その場所を聞いている行の番号。"""
    found = set()
    for node in ast.walk(ast.parse(source)):
        name = (node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else
                node.value if isinstance(node, ast.Constant) and node.value in ("IMAGEIO_FFMPEG_EXE", "imageio_ffmpeg") else "")
        if name in PLACES:
            found.add(node.lineno)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [(each.name, each.asname) for each in node.names]
            if (getattr(node, "module", "") or "").startswith("imageio_ffmpeg") or any(
                    name.split(".")[0] == "imageio_ffmpeg" or name in PLACES and other for name, other in names):
                found.add(node.lineno)
        elif isinstance(node, (ast.List, ast.Tuple)) and node.elts:
            head = node.elts[0]
            if isinstance(head, ast.Constant) and head.value in ("ffmpeg", "ffmpeg.exe"):
                found.add(node.lineno)
        elif isinstance(node, ast.Call):
            called, words = ast.unparse(node.func), [part.value for part in node.args if isinstance(part, ast.Constant)]
            if (called.rsplit(".", 1)[-1] == "which" and any(str(word).startswith("ffmpeg") for word in words)
                    or called.startswith(("subprocess.", "os.")) and any("ffmpeg" in ast.unparse(part) for part in node.args)):
                found.add(node.lineno)
    return sorted(found)


class OneWayTest(unittest.TestCase):
    def test_every_call_goes_through_the_common_start(self):
        """場所を自分で調べて起動すると、黒い窓と、やり直しの無い失敗が戻ってくる。"""
        for path in sorted(SOURCES.glob("*.py")):
            if path.name in ALONE or path.name == "pipeline.py":
                continue
            lines = own_starts(path.read_text(encoding="utf-8"))
            with self.subTest(path.name):
                self.assertLessEqual(len(lines), ASKING.get(path.name, 0),
                                     f"{lines} 行。pipeline.ffmpeg_run か ffmpeg_start を通してください")

    def test_roundabout_starts_are_found(self):
        """遠回りに書いても、見逃さない。"""
        for code in ('exe = find_ffmpeg()\nsubprocess.run([exe, "-version"])',
                     'from .pipeline import find_ffmpeg as where\nsubprocess.run([where(), "-version"])',
                     'from . import pipeline\nexe = pipeline.find_ffmpeg()\nrun([exe])',
                     'look = pipeline.find_ffmpeg\nsubprocess.Popen([look()])',
                     'exe = shutil.which("ffmpeg")\nsubprocess.run([exe])',
                     'import imageio_ffmpeg as tool\nsubprocess.run([tool.get_ffmpeg_exe()])',
                     'from imageio_ffmpeg import get_ffmpeg_exe as where\nsubprocess.run([where()])',
                     'exe = os.environ["IMAGEIO_FFMPEG_EXE"]\nsubprocess.run([exe])',
                     'command = ["ffmpeg", "-version"]\nsubprocess.run(command)',
                     'subprocess.run("ffmpeg -version", shell=True)',
                     'os.system("ffmpeg -version")'):
            with self.subTest(code):
                self.assertTrue(own_starts(code))
        for code in ('ffmpeg_run(["-version"])', 'from .pipeline import ffmpeg_run\nffmpeg_run(args, timeout=5)',
                     'print("ffmpeg が見つかりません")'):
            with self.subTest(code):
                self.assertEqual(own_starts(code), [])

    def test_the_common_file_starts_it_in_one_place(self):
        source = ast.parse((SOURCES / "pipeline.py").read_text(encoding="utf-8"))
        starts = {node.name for node in ast.walk(source) if isinstance(node, ast.FunctionDef)
                  for inner in ast.walk(node) if isinstance(inner, ast.Attribute)
                  and ast.unparse(inner) in ("subprocess.run", "subprocess.Popen")
                  and inner is not node.returns}
        self.assertEqual(sorted(starts), ["ffmpeg_run", "ffmpeg_start"])


if __name__ == "__main__":
    unittest.main()
