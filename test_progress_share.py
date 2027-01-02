"""作成の全体の進み（何 % まで来たか）を、段の知らせから出す。"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker import own_picture
from moviemaker.instruction import Request
from moviemaker.progress_share import Share

try:
    from PySide6.QtWidgets import QApplication
except ImportError:  # pragma: no cover
    QApplication = None


class ShareTest(unittest.TestCase):
    def test_nothing_told_is_the_start(self):
        self.assertEqual(Share().percent, 0)

    def test_scenes_split_the_whole(self):
        share = Share()
        share.tell("場面 2 / 4　AI作画", "下絵を描いています")
        self.assertGreaterEqual(share.percent, 25)
        self.assertLess(share.percent, 50)

    def test_a_scene_with_more_work_takes_more_of_the_whole(self):
        share = Share([1, 2, 2])
        share.tell("場面 1 / 3　生成", "10 / 10 ステップ")
        self.assertLess(share.percent, 20)
        share.tell("場面 2 / 3　準備", "始めています")
        self.assertIn(share.percent, range(20, 25))
        share.tell("場面 3 / 3　準備", "始めています")
        self.assertIn(share.percent, range(60, 65))

    def test_the_work_of_another_number_of_scenes_is_not_used(self):
        share = Share([1, 2, 2])
        share.tell("場面 2 / 2　準備", "始めています")
        self.assertIn(share.percent, range(50, 55))

    def test_counted_steps_move_within_the_scene(self):
        share = Share()
        share.tell("場面 1 / 2　生成", "1 / 10 ステップ")
        low = share.percent
        share.tell("場面 1 / 2　生成", "9 / 10 ステップ")
        self.assertGreater(share.percent, low + 20)
        self.assertLess(share.percent, 50)

    def test_one_movie_without_scenes_uses_the_whole_bar(self):
        share = Share()
        share.tell("生成", "15 / 30 ステップ")
        self.assertGreaterEqual(share.percent, 40)
        self.assertLess(share.percent, 100)

    def test_the_rest_of_the_time_in_the_title_is_not_in_the_way(self):
        """2 場面目からは、見出しに残り時間が付く。読めないと、1 場面の動画として数えて、9 割まで跳ぶ。"""
        share = Share()
        share.tell("場面 2 / 4（ここから全部で 約 12 分）", "始めています")
        share.tell("場面 2 / 4（ここから全部で 約 12 分）　AI", "30 / 30 ステップ")
        self.assertIn(share.percent, range(45, 50))

    def test_steps_told_without_the_scene_belong_to_the_scene_being_made(self):
        """「きれいな絵」の進みや「要確認」は、場面の番号なしで届く。"""
        share = Share()
        share.tell("場面 1 / 4　準備", "始めています")
        share.tell("きれいな絵", "30 / 30 ステップ")
        self.assertIn(share.percent, range(20, 25))
        share.tell("場面 2 / 4（ここから全部で 約 12 分）　準備", "始めています")
        share.tell("きれいな絵", "15 / 30 ステップ")
        self.assertIn(share.percent, range(35, 40))
        share.tell("要確認", "縮めて作りました")
        share.tell("場面 2 / 4（ここから全部で 約 12 分）　動画化", "保存しています")
        self.assertIn(share.percent, range(35, 50))

    def test_every_title_a_long_movie_tells_is_read(self):
        """作る側の見出しの形が変わったら、ここで気付く。"""
        import moviemaker.long_movie as long_movie
        from moviemaker.progress_share import _SCENE
        now, told = [0.0], []

        def generate(req, destination, check, stage, preview=None):
            now[0] += 300
            stage("AI", "30 / 30 ステップ")
            Path(destination).write_bytes(b"x")
        folder = self.enterContext(tempfile.TemporaryDirectory())
        request = Request("少年が海へ行く。少年が山へ行く。少年が家へ帰る", None, 15, 12, str(Path(folder) / "a.mp4"), engine="turbo")
        for name, new in (("generate", generate), ("run_ffmpeg", lambda *_: None), ("require_decodable_video", lambda *_: None), ("_first", lambda *_: None),
                          ("system_temp", lambda: folder), ("ready_work_folder", lambda *_: folder)):
            self.enterContext(patch.object(long_movie, name, new))
        self.enterContext(patch.object(long_movie.time, "monotonic", lambda: now[0]))
        long_movie.make(request, request.destination, lambda: None, lambda *words: told.append(words))
        titles = [title for title, _ in told if title.startswith("場面")]
        self.assertTrue([title for title in titles if "ここから" in title])
        self.assertEqual([title for title in titles if not _SCENE.match(title)], [])
        share = Share(long_movie.work(request))
        seen = [share.tell(title, detail) for title, detail in told]
        self.assertLess(max(b - a for a, b in zip(seen, seen[1:])), 50, seen)

    def test_it_never_goes_back(self):
        """数える段が 2 つ続く（ステップのあとにコマ）と、2 つ目の始めで戻って見えた。"""
        share = Share()
        share.tell("生成", "28 / 30 ステップ")
        high = share.percent
        share.tell("補間", "1 / 96 枚")
        self.assertGreaterEqual(share.percent, high)
        share.tell("準備", "モデルを読み込んでいます")
        self.assertGreaterEqual(share.percent, high)

    def test_new_stages_without_numbers_still_move_a_little(self):
        share = Share()
        seen = []
        for title in ("SD-Turbo", "AI作画", "動画化", "確認"):
            share.tell("場面 1 / 3　" + title, "作業しています")
            seen.append(share.percent)
        self.assertEqual(seen, sorted(seen))
        self.assertGreater(seen[-1], seen[0])
        self.assertLess(seen[-1], 34)

    def test_it_is_not_finished_until_told(self):
        share = Share()
        share.tell("場面 3 / 3　確認", "96 / 96 枚")
        self.assertLess(share.percent, 100)
        share.finish()
        self.assertEqual(share.percent, 100)


@unittest.skipIf(QApplication is None, "Desktop UI requires PySide6")
class ScreenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from PySide6.QtCore import QSettings
        from moviemaker import getting_started
        from moviemaker.desktop import Editor
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        fixed = patch.object(getting_started, "needs_setup", return_value=False)
        fixed.start()
        self.addCleanup(fixed.stop)
        self.editor = Editor(QSettings(str(Path(self.tmp.name) / "app.ini"), QSettings.Format.IniFormat))
        self.addCleanup(self.editor.close)

    def test_the_bar_and_the_words_show_how_far_the_whole_is(self):
        editor = self.editor
        editor._progress_begin()
        self.assertEqual((editor.work_bar.minimum(), editor.work_bar.maximum(), editor.work_bar.value()), (0, 100, 0))
        editor._instruction_stage("場面 2 / 4　生成", "5 / 10 ステップ")
        self.assertGreaterEqual(editor.work_bar.value(), 25)
        self.assertLess(editor.work_bar.value(), 50)
        self.assertIn(f"全体 {editor.work_bar.value()}%", editor.work_stage.text())
        self.assertIn(f"{editor.work_bar.value()}%", editor.chat_stop.text())
        self.assertTrue(editor.work_bar.isTextVisible())

    def test_a_scene_that_takes_twice_as_long_counts_twice(self):
        """2 場面目からは、見本も計算するので倍かかる。同じ幅で数えると、始めだけ速く進んで見える。"""
        self.editor._progress_begin(Request("侍が歩く。敵が現れる。侍が戦う", None, 12, 24, "movie.mp4", engine="turbo", density=own_picture.OWN))
        self.editor._instruction_stage("場面 2 / 3　準備", "始めています")
        self.assertIn(self.editor.work_bar.value(), range(20, 25))

    def test_the_stop_button_gets_its_name_back(self):
        editor = self.editor
        editor._progress_begin()
        editor._instruction_stage("生成", "5 / 10 ステップ")
        editor._progress_end()
        self.assertEqual(editor.chat_stop.text(), "動画作成を停止")


if __name__ == "__main__":
    unittest.main()
