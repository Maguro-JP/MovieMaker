"""ffmpeg を、PC の設定や一時的な失敗に左右されずに起動できることの試験。"""
import ast
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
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


class OneWayTest(unittest.TestCase):
    def test_every_call_goes_through_the_common_start(self):
        """場所を自分で調べて起動すると、黒い窓と、やり直しの無い失敗が戻ってくる。"""
        found = []
        for path in sorted(SOURCES.glob("*.py")):
            if path.name in ALONE or path.name == "pipeline.py":
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, (ast.List, ast.Tuple)) and node.elts:
                    head = node.elts[0]
                    if (isinstance(head, ast.Call) and "find_ffmpeg" in ast.unparse(head.func)
                            or isinstance(head, ast.Constant) and head.value == "ffmpeg"):
                        found.append(f"{path.name}:{node.lineno}")
                elif isinstance(node, ast.Call) and ast.unparse(node.func).startswith("subprocess.") \
                        and any("ffmpeg" in ast.unparse(part) for part in node.args):
                    found.append(f"{path.name}:{node.lineno}")
        self.assertEqual(found, [], "pipeline.ffmpeg_run か ffmpeg_start を通してください")

    def test_the_common_file_starts_it_in_one_place(self):
        source = ast.parse((SOURCES / "pipeline.py").read_text(encoding="utf-8"))
        starts = {node.name for node in ast.walk(source) if isinstance(node, ast.FunctionDef)
                  for inner in ast.walk(node) if isinstance(inner, ast.Attribute)
                  and ast.unparse(inner) in ("subprocess.run", "subprocess.Popen")
                  and inner is not node.returns}
        self.assertEqual(sorted(starts), ["ffmpeg_run", "ffmpeg_start"])


if __name__ == "__main__":
    unittest.main()
