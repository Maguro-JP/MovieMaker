"""5 秒より長い動画と、続けて起きる場面のある指示を、場面に分けて作って 1 本につなぐこと。"""
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from moviemaker import long_movie
from moviemaker.instruction import InstructionJob, Request
from moviemaker.pipeline import ffmpeg_run


class SplitTest(unittest.TestCase):
    def parts(self, text, engine="wan14", seconds=None):
        told, prompt = long_movie.read(text)
        return [part for part, _ in long_movie.split(prompt, seconds or told, engine)]

    def test_events_become_scenes_in_the_written_order(self):
        for text, scenes in (
                ("黒猫が路地裏を歩き、最後に少女と出会う", ["黒猫が路地裏を歩き", "黒猫が少女と出会う"]),
                ("侍が刀を抜いて、敵に斬りかかり、最後に夕日を見つめる、実写風", ["侍が刀を抜いて、実写風", "侍が敵に斬りかかり、実写風", "侍が夕日を見つめる、実写風"]),
                ("ロボットが目を覚ます。立ち上がって歩き出す。街を見下ろす", ["ロボットが目を覚ます", "ロボットが立ち上がって歩き出す", "ロボットが街を見下ろす"]),
                ("猫がジャンプする。その後、犬が吠える", ["猫がジャンプする", "犬が吠える"]),
                ("a girl opens the door, then walks into the garden", ["a girl opens the door", "a girl walks into the garden"])):
            for engine in ("wan14", "turbo"):
                with self.subTest(text, engine=engine):
                    self.assertEqual(self.parts(text, engine), scenes)

    def test_one_event_stays_whole(self):
        for text in ("猫が歩く 4秒", "犬が走り、鳥が飛ぶ", "雨の街を歩きながら、傘を差す女性", "少女が笑う、髪が風になびく、背景は桜", "赤い車 5秒"):
            with self.subTest(text):
                self.assertEqual(len(self.parts(text)), 1)

    def test_a_long_movie_of_one_event_changes_the_view(self):
        seconds, prompt = long_movie.read("海に波が打ち寄せる 23秒")
        parts = long_movie.split(prompt, seconds, "wan14")
        self.assertEqual(sum(length for _, length in parts), 23)
        self.assertLessEqual(max(length for _, length in parts), 5)
        self.assertEqual(len({text for text, _ in parts}), 5)  # 同じ映像を繰り返さない
        self.assertTrue(all(text.startswith("海に波が打ち寄せる") for text, _ in parts))

    def test_lengths(self):
        for seconds in range(1, long_movie.LONGEST + 1):
            for text in ("猫が歩く", "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく"):
                for engine in long_movie.TEXT:
                    parts = long_movie.split(text, seconds, engine)
                    self.assertEqual(sum(length for _, length in parts), seconds)
                    self.assertTrue(all(length >= 1 for _, length in parts))
                    self.assertLessEqual(max(length for _, length in parts), 10 if engine == "turbo" else 5)

    def test_a_picture_goes_on_without_changing_the_view(self):
        self.assertEqual(long_movie.split("手を振る。最後に笑う", 8, "wan22"), [("手を振る", 4), ("笑う", 4)])
        self.assertEqual(long_movie.split("手を振る", 10, "wan22"), [("手を振る", 5)] * 2)
        self.assertEqual(long_movie.split("手を振る", 10, "ltx"), [("手を振る", 10)])

    def test_a_change_added_to_the_request_is_not_an_event(self):
        for change in ("夜にして", "もっと明るくして"):
            parts = long_movie.split("猫が歩く。" + change, 8, "wan14")
            self.assertTrue(all("猫が歩く" in text and change in text for text, _ in parts), parts)
        self.assertEqual(self.parts("hold for 2 seconds, then blink"), ["hold for 2 seconds, then blink"])

    def test_no_event_is_dropped_from_a_short_movie(self):
        parts = long_movie.split("男が起きて、顔を洗い、着替えて、家を出る", 6, "wan")
        self.assertEqual(len(parts), 3)
        self.assertIn("家を出る", parts[-1][0])
        self.assertIn("着替え", parts[-1][0])


class MakeTest(unittest.TestCase):
    TEXT = "侍が歩く。敵が現れて戦う。最後に夕日へ歩いていく"

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(long_movie, "system_temp", return_value=str(self.root)))
        self.made, self.references, self.fail_at = [], [], None

        def generate(req, destination, check, stage, preview=None):
            if self.fail_at == len(self.made) + 1:
                self.fail_at = None
                raise RuntimeError("GPU のメモリーが足りません。")
            self.made.append((req.prompt, req.seconds))
            self.references.append(req.reference and Path(req.reference).name)
            stage("描画", "1 / 4")
            color = ("red", "green", "blue", "white")[len(self.made) % 4]
            ffmpeg_run(["-v", "error", "-y", "-f", "lavfi", "-i", f"color={color}:s=64x36:r={req.fps}", "-t", str(req.seconds),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-f", "mp4", str(destination)], capture_output=True, timeout=60, check=True)
            return SimpleNamespace(data=bytes(64 * 36 * 3), width=64, height=36)
        self.enterContext(patch.object(long_movie, "generate", generate))
        self.request = Request(self.TEXT, None, 12, 16, str(self.root / "out.mp4"), engine="wan14")
        self.stages = []

    def run_job(self, request=None):
        job, ended = InstructionJob(request or self.request, None), []
        job.stage.connect(lambda title, detail: self.stages.append((title, detail)))
        job.outcome.connect(lambda *result: ended.append(result))
        job.run()
        return ended[0]

    def test_the_scenes_are_joined(self):
        path, error, stopped = self.run_job()
        self.assertEqual((error, stopped), ("", False))
        self.assertEqual([seconds for _, seconds in self.made], [4, 4, 4])
        done = ffmpeg_run(["-nostdin", "-i", path, "-map", "0:v", "-f", "null", "-"], capture_output=True, timeout=60)
        self.assertEqual(int(re.findall(rb"frame=\s*(\d+)", done.stderr)[-1]), 12 * 16)
        self.assertTrue(any(title.startswith("場面 2 / 3") for title, _ in self.stages))
        self.assertEqual([item.name for item in self.root.iterdir()], ["out.mp4"])  # 作業用の物を残さない

    def test_the_next_scene_starts_from_the_last_frame(self):
        from dataclasses import replace
        art = self.root / "art.png"
        art.write_bytes(b"")
        self.assertEqual(self.run_job(replace(self.request, engine="wan22", reference=str(art)))[1], "")
        self.assertEqual(self.references, ["art.png", "last-01.png", "last-02.png"])
        self.references.clear()
        self.run_job(replace(self.request, engine="wan22", reference=str(art), anchor=True, destination=str(self.root / "b.mp4")))
        self.assertEqual(self.references, ["art.png"] * 3)  # 待機は、毎回、元の姿勢から始めて戻る

    def test_a_failure_goes_on_from_the_scene_that_failed(self):
        self.fail_at = 3
        _, error, _ = self.run_job()
        self.assertIn("メモリー", error)
        self.assertIn("2 場面目まで", error)
        path, error, _ = self.run_job()
        self.assertEqual(error, "")
        self.assertEqual(len(self.made), 3)  # できていた 2 つは、作り直さない
        self.assertTrue(Path(path).is_file())


if __name__ == "__main__":
    unittest.main()
