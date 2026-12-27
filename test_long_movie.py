"""5 秒より長い動画と、続けて起きる場面のある指示を、場面に分けて作って 1 本につなぐこと。"""
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from moviemaker import long_movie, own_picture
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

    def test_words_that_look_like_events(self):
        for text, scenes in (
                # 台詞の中の句点では分けない
                ("女の子が「おはよう。今日もいい天気だね。」と言って、手を振る 8秒", ["女の子が「おはよう。今日もいい天気だね。」と言って、手を振る 8秒", "女の子が「おはよう。今日もいい天気だね。」と言って、手を振る 8秒。クローズアップ"]),
                ("男が「待て。止まれ。」と叫ぶ。走り出す。10秒", ["男が「待て。止まれ。」と叫ぶ", "男が走り出す"]),
                # 空白で区切った秒数は、最後の出来事の一部ではない
                ("女の子が目を覚ます。立ち上がる。窓を開ける 12秒", ["女の子が目を覚ます", "女の子が立ち上がる", "女の子が窓を開ける"]),
                ("女の子が目を覚ます。窓を開ける。8秒 30fps", ["女の子が目を覚ます", "女の子が窓を開ける"]),
                # 天気や体の一部は、次の出来事の主役にならない
                ("車が走る。その後、雨が降り始める。最後に止まる。15秒", ["車が走る", "雨が降り始める、車", "車が止まる"]),
                ("夜の街を車が走る。最後に朝になる", ["夜の街を車が走る", "朝になる、夜の街で車"]),
                ("ロボットが起動する。目が光る。歩き出す", ["ロボットが起動する", "目が光る、ロボット", "ロボットが歩き出す"]),
                ("A cat walks in the garden, then it jumps on a fence. 10 seconds", ["A cat walks in the garden", "A cat jumps on a fence"]),
                # 物の名前で終わる文も、主役を決める。物の名前（夕焼け）は、出来事ではない
                ("走る少女。夕焼け。転ぶ。8秒", ["走る少女、夕焼け", "少女が転ぶ、夕焼け"]),
                ("コーヒーを淹れるバリスタ。湯気が立ち上る。カップを差し出す", ["コーヒーを淹れるバリスタ", "湯気が立ち上る、バリスタ", "バリスタがカップを差し出す"]),
                ("探偵が振り返る。誰もいない", ["探偵が振り返る", "誰もいない、探偵"]),
                ("彼女が笑う。彼が手を差し出す", ["彼女が笑う", "彼が手を差し出す"]),
                ("1. 侍が歩く 2. 敵が現れる 3. 戦う", ["侍が歩く", "敵が現れる", "敵が戦う"]),
                # カメラ、背景、変え方は、全部の場面に掛かる
                ("女の子が踊る。カメラを引く。背景は夜の街。最後に笑う", ["女の子が踊る、カメラを引く、背景は夜の街", "女の子が笑う、カメラを引く、背景は夜の街"]),
                # どの文にも主語がある物と、箇条書き
                ("電車が駅に着く。ドアが開く。人々が降りる。 9秒", ["電車が駅に着く", "ドアが開く、電車", "人々が降りる"]),
                ("・犬が起きる\n・散歩に行く\n・水を飲む", ["犬が起きる", "犬が散歩に行く", "犬が水を飲む"]),
                ("宇宙飛行士が月面を歩き、旗を立て、地球を見上げる", ["宇宙飛行士が月面を歩き", "宇宙飛行士が旗を立て", "宇宙飛行士が地球を見上げる"])):
            with self.subTest(text):
                self.assertEqual(self.parts(text), scenes)
        for text in ("猫が歩く。もっと明るく", "猫が歩く。雨を降らせて", "猫が歩く。背景を海にする", "少女が髪をなびかせて、走る"):
            with self.subTest(text):
                self.assertEqual(len(long_movie.scenes(text)), 1)

    def test_letters_of_an_icon_font_are_kept(self):
        for letter in ("\ue000", "\U000f0000"):
            self.assertEqual(long_movie.scenes(letter + "が歩く。走る"), [letter + "が歩く", letter + "が走る"])

    def test_a_very_long_text_is_read_in_time(self):
        import time
        for piece in ("\n", " ", "　", "1", "1 ", "1. ", "「", "・", "、", "a ", "秒", "歩く。", "猫が歩く、", "走る", "a cat walks. "):
            with self.subTest(piece):
                started = time.process_time()
                long_movie.scenes(piece * 10000)
                self.assertLess(time.process_time() - started, 1.5)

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
        self.enterContext(patch.object(long_movie, "ready_work_folder", return_value=str(self.root)))
        self.made, self.references, self.seeds, self.fail_at = [], [], [], None

        def generate(req, destination, check, stage, preview=None):
            if self.fail_at == len(self.made) + 1:
                self.fail_at = None
                raise RuntimeError("GPU のメモリーが足りません。")
            self.made.append((req.prompt, req.seconds))
            self.seeds.append(req.seed)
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

    def test_a_long_movie_tells_how_long_the_rest_takes(self):
        """何十分も掛かる動画で、今の場面だけでなく、最後までの目安が分かる。"""
        now = [0.0]
        generate = long_movie.generate

        def slow(*args):
            now[0] += 300
            return generate(*args)
        with patch.object(long_movie, "generate", slow), patch.object(long_movie.time, "monotonic", lambda: now[0]):
            self.run_job()
        heads = [next(title for title, _ in self.stages if title.startswith(f"場面 {at} / 3")) for at in (1, 2, 3)]
        self.assertNotIn("ここから", heads[0])
        self.assertIn("10 分", heads[1])
        self.assertIn("5 分", heads[2])

    def test_the_next_scene_starts_from_the_last_frame(self):
        from dataclasses import replace
        art = self.root / "art.png"
        art.write_bytes(b"")
        self.assertEqual(self.run_job(replace(self.request, engine="wan22", reference=str(art)))[1], "")
        self.assertEqual(self.references, ["art.png", "last-01.png", "last-02.png"])
        self.references.clear()
        self.run_job(replace(self.request, engine="wan22", reference=str(art), anchor=True, destination=str(self.root / "b.mp4")))
        self.assertEqual(self.references, ["art.png"] * 3)  # 待機は、毎回、元の姿勢から始めて戻る

    def test_the_same_words_are_not_the_same_picture(self):
        from dataclasses import replace
        self.run_job(replace(self.request, prompt="猫が歩く", seconds=60, seed=7))
        self.assertEqual(len(self.made), 12)
        self.assertEqual(len({(text, seed) for (text, _), seed in zip(self.made, self.seeds)}), 12)

    def test_scenes_of_another_model_or_picture_are_not_mixed_in(self):
        from dataclasses import replace
        art = self.root / "art.png"
        art.write_bytes(b"1")
        request = replace(self.request, engine="wan22", reference=str(art))
        self.fail_at = 3
        self.run_job(request)
        art.write_bytes(b"2")
        self.run_job(request)
        self.assertEqual(len(self.made), 5)
        self.made.clear()
        request = replace(self.request, engine="turbo", density=own_picture.OWN, destination=str(self.root / "b.mp4"))
        for name in ("a", "b"):
            model = self.root / name
            model.write_bytes(b"x")
            self.fail_at = 3 if name == "a" else None
            with patch.object(own_picture, "chosen", return_value=str(model)):
                self.run_job(request)
        self.assertEqual(len(self.made), 5)

    def test_a_failed_save_keeps_the_scenes(self):
        with patch.object(InstructionJob, "_commit", side_effect=PermissionError("保存できません")):
            self.assertIn("保存", self.run_job()[1])
        self.assertEqual(self.run_job()[1], "")
        self.assertEqual(len(self.made), 3)
        self.assertEqual([item.name for item in self.root.iterdir()], ["out.mp4"])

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
