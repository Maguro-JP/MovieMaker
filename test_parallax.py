"""1 枚の絵を、奥行きに合わせたカメラの動きで動画にする処理の試験。

絵を動かす計算は torch が要るので、無い所では飛ばす（同梱の AI 用の Python では動く）。
計算が動かない PC での落とし方と、カメラの位置の決め方は、どこでも確かめる。
"""
import errno
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from moviemaker import ai_movie, parallax
from moviemaker.camera import FREE, MOVES, path as camera_path, wanted

try:
    import numpy
    import torch
    from PIL import Image
    READY = hasattr(torch, "from_numpy")
except ImportError:
    READY = False


class PathTest(unittest.TestCase):
    NAMES = (*MOVES, FREE)

    def test_the_words_decide_the_move_and_nothing_written_means_free(self):
        self.assertEqual(wanted("夕焼けの海")[0], FREE)
        self.assertEqual(wanted("夕焼けの海。カメラが右に動く")[0], "right")
        self.assertEqual(wanted("夕焼けの海。固定カメラ")[0], "still")
        self.assertNotIn("カメラ", wanted("夕焼けの海。カメラが右に動く")[1])

    def test_every_length_has_one_place_for_every_frame_and_never_stops(self):
        for name in self.NAMES:
            for seconds in (1, 3, 10, 60):
                with self.subTest(name=name, seconds=seconds):
                    places = camera_path(name, seconds * 24, 24)
                    self.assertEqual(len(places), seconds * 24)
                    steps = [max(abs(a - b) for a, b in zip(one, two)) for one, two in zip(places, places[12:])]
                    self.assertGreater(min(steps), 0, "止まった区間があります。")
                    # 1 コマの間に跳ばない（1920 の幅で 6 画素まで）
                    jumps = [max(abs(a - b) for a, b in zip(one, two)) for one, two in zip(places, places[1:])]
                    self.assertLess(max(jumps), .15 if seconds == 1 else .0032 * 3)

    def test_the_asked_direction_is_kept_to_the_end(self):
        for name, axis, way in (("right", 0, 1), ("left", 0, -1), ("down", 1, 1), ("up", 1, -1), ("in", 2, 1), ("out", 2, -1)):
            for seconds in (3, 60):
                values = [place[axis] * way for place in camera_path(name, seconds * 24, 24)]
                self.assertEqual(values, sorted(values), name)

    def test_a_fixed_camera_keeps_the_far_side_still(self):
        for x, y, forward, still in camera_path("still", 240, 24):
            self.assertEqual((forward, still), (0, parallax.FAR))
            self.assertLess(max(abs(x), abs(y)), .01)

    def test_the_amount_scales_the_move(self):
        small, large = ([max(abs(v) for v in place[:3]) for place in camera_path(FREE, 96, 24, amount)] for amount in (.45, 2))
        self.assertGreater(max(large), max(small) * 3)


@unittest.skipUnless(READY, "torch と Pillow が要る")
class RenderTest(unittest.TestCase):
    """左右に分かれた絵（中央に近い物の四角、ほかは遠い背景）を動かす。"""

    def setUp(self):
        import numpy as np
        torch.set_num_threads(2)
        self.depth = np.zeros((180, 320), np.float32)
        self.depth[60:120, 130:190] = 1
        pixels = np.zeros((360, 640, 3), np.uint8)
        pixels[..., 2] = np.linspace(40, 200, 640, dtype=np.uint8)  # 背景は横にだけ変わる青
        pixels[120:240, 260:380] = (230, 30, 30)
        self.picture = Image.fromarray(pixels)

    def frames(self, path, depth="own", size=(640, 360)):
        return [frame.astype(int) for frame in parallax.render(self.picture, self.depth if depth == "own" else depth, size, path)]

    @staticmethod
    def box(frame):
        """赤い四角の、左、右、上、下。"""
        red = (frame[..., 0] - frame[..., 2]) > 60
        columns, rows = red.any(0).nonzero()[0], red.any(1).nonzero()[0]
        return columns[0], columns[-1], rows[0], rows[-1]

    def test_near_things_move_more_than_the_background_and_keep_their_shape(self):
        first, last = self.frames([(-.03, 0, 0, 0), (.03, 0, 0, 0)])
        before, after = self.box(first), self.box(last)
        near = before[0] - after[0]  # カメラが右へ動くと、物は左へ動く
        # 背景の動きは、左端の青の値の変化から読む（1 画素で 160/639 だけ変わる）
        far = (last[20, 40, 2] - first[20, 40, 2]) / (160 / 639)
        self.assertAlmostEqual(near, .06 * 640, delta=4)
        self.assertGreater(near, far * 2)
        self.assertGreater(far, 2, "背景が止まっていると、貼り紙に見えます。")
        self.assertAlmostEqual(after[1] - after[0], before[1] - before[0], delta=2)
        self.assertAlmostEqual(after[3] - after[2], before[3] - before[2], delta=2)
        # 四角の縁がまっすぐなまま残る
        red = (last[..., 0] - last[..., 2]) > 60
        left = [row.nonzero()[0][0] for row in red[after[2] + 4:after[3] - 4]]
        self.assertLessEqual(max(left) - min(left), 1)

    def test_no_move_shows_the_edge_of_the_picture(self):
        """絵の外は鏡写しで埋まるので、背景の青が折り返さず、右へ増え続けることを見る。"""
        for name in (*MOVES, FREE):
            for amount in (.45, 2):
                places = camera_path(name, 96, 24, amount)[::19]
                for frame in self.frames(places):
                    row = frame[10, :, 2]
                    self.assertGreaterEqual((row[8:] - row[:-8]).min(), 0, (name, amount))

    def test_every_shape_comes_out_at_the_asked_size(self):
        for size in ((1280, 720), (360, 640), (400, 400), (320, 176)):
            for depth in ("own", None):
                frame, = self.frames([(.02, .01, .1, .6)], depth, size)
                self.assertEqual(frame.shape, (size[1], size[0], 3))

    def test_the_background_slopes_away_from_a_near_thing(self):
        raw = torch.from_numpy(self.depth)[None, None]
        surface = parallax.settle(raw, .02)[0, 0]
        self.assertTrue(bool((surface[62:118, 132:188] > .999).all()), "近い物の奥行きは変えません。")
        self.assertLess(float((surface[:, 1:] - surface[:, :-1]).abs().max()), .021)
        self.assertLess(float(surface[0, 0]), .001)

    def draw(self, **faults):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "元" / "絵.png"
            source.parent.mkdir()
            self.picture.save(source)
            notes = []
            with patch.object(parallax, "measure", **faults):
                parallax.draw(dict(picture=str(source), size=[320, 180], path=camera_path(FREE, 6, 24), folder=tmp),
                              lambda *note: notes.append(note))
            self.assertEqual(sorted(p.name for p in Path(tmp).glob("*.png")), [f"{i:04d}.png" for i in range(6)])
        return notes

    def test_a_picture_becomes_frames_with_progress(self):
        notes = self.draw(return_value=self.depth)
        self.assertEqual(notes[-1], ("動き", "6 / 6"))
        self.assertNotIn(("動き", parallax.FLAT), notes)

    def test_without_the_depth_the_same_frames_are_made_and_the_reason_is_logged(self):
        notes = self.draw(side_effect=OSError("offline"))
        self.assertIn(("動き", parallax.FLAT), notes)
        reason, = [detail for title, detail in notes if title == "logged"]
        self.assertIn("offline", reason)

    def test_a_flat_picture_is_not_split_into_near_and_far(self):
        class Session:
            def __init__(self, *_, **__): pass
            def get_inputs(self): return [types.SimpleNamespace(name="pixel_values")]
            def run(self, _names, feeds):
                height, width = feeds["pixel_values"].shape[2:]
                return [numpy.random.default_rng(1).normal(5, .01, (1, height, width)).astype(numpy.float32)]
        fake = types.SimpleNamespace(SessionOptions=types.SimpleNamespace, InferenceSession=Session)
        with patch.dict(sys.modules, {"onnxruntime": fake}), patch.object(parallax, "model_path", return_value="x"), \
                self.assertRaisesRegex(ValueError, "奥行きの差"):
            parallax.measure(self.picture)


class ModelTest(unittest.TestCase):
    """奥行きのモデルは、同梱の物を通信なしで使う。壊れた物は使わず、取得は待ち続けない。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for one in (patch.dict(os.environ), patch.object(parallax, "__file__", str(self.root / "parallax.py")),
                    patch.object(parallax, "CHECKSUM", "2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae")):  # "foo"
            one.start()
            self.addCleanup(one.stop)
        os.environ.pop("MOVIEMAKER_DEPTH", None)
        self.asked = []

    def hub(self, answer):
        def download(_repo, _name, revision=None, local_files_only=False):
            self.asked.append(local_files_only)
            if local_files_only:
                raise FileNotFoundError("手元にありません")
            return answer()
        return patch.dict(sys.modules, {"huggingface_hub": types.SimpleNamespace(hf_hub_download=download)})

    def test_the_bundled_model_is_used_without_asking_anyone(self):
        (self.root / parallax.NAME).write_bytes(b"foo")
        with self.hub(self.fail):
            self.assertEqual(parallax.model_path(), str(self.root / parallax.NAME))
        self.assertEqual(self.asked, [])

    def test_a_broken_bundled_model_is_fetched_instead(self):
        (self.root / parallax.NAME).write_bytes(b"fo")
        (self.root / "fetched").write_bytes(b"foo")
        with self.hub(lambda: self.root / "fetched"):
            self.assertEqual(parallax.model_path(), str(self.root / "fetched"))
        (self.root / "fetched").write_bytes(b"other")
        with self.hub(lambda: self.root / "fetched"), self.assertRaisesRegex(ValueError, "一致しません"):
            parallax.model_path()

    def test_a_source_that_never_answers_is_given_up(self):
        release = threading.Event()
        self.addCleanup(release.set)
        with self.hub(release.wait), patch.object(parallax, "FETCH_SECONDS", .05), self.assertRaises(TimeoutError):
            parallax.model_path()


class KeepGoingTest(unittest.TestCase):
    """描き直しや、動きを付ける処理が止まっても、描けた絵で動画を最後まで作る。"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.notes, self.logged = [], []
        for one in (patch("moviemaker.debuglog.write", side_effect=lambda *line: self.logged.append(line)),
                    patch.object(ai_movie, "_full", return_value=False)):
            one.start()
            self.addCleanup(one.stop)

    def paint(self, name="0000.png", size=(64, 36)):
        """左が暗く右が明るい絵。"""
        from moviemaker.pngcodec import write_png
        write_png(str(self.folder / name), *size, bytes(v for _ in range(size[1]) for x in range(size[0]) for v in [x * 255 // (size[0] - 1)] * 3))

    def note(self, *note):
        self.notes.append(note)

    def draw(self, fault):
        with patch.object(ai_movie, "run_drawing", side_effect=fault):
            ai_movie.draw_picture(self.folder, lambda: None, self.note, {})

    def move(self, fault, camera="right", size=(128, 72)):
        self.paint()
        with patch.object(ai_movie, "run_on_cpu", side_effect=fault):
            ai_movie.move_picture(self.folder, lambda: None, self.note, dict(size=list(size), motion=.55, seed=41), camera, 24, 24)

    def test_the_picture_drawn_so_far_is_used_when_redrawing_dies(self):
        def dies(*_):
            self.paint()
            raise RuntimeError("メモリーが足りません")
        self.draw(dies)
        self.assertEqual(self.notes, [("AI作画", ai_movie.PICTURE_KEPT)])
        self.assertIn("メモリーが足りません", self.logged[0][1])

    def test_without_any_picture_the_reason_is_told(self):
        with self.assertRaisesRegex(RuntimeError, "AI の準備"):
            self.draw(RuntimeError("AI の準備がまだです。"))
        (self.folder / "0000.png").write_bytes("途中まで".encode())
        with self.assertRaisesRegex(RuntimeError, "AI の準備"):
            self.draw(RuntimeError("AI の準備がまだです。"))

    def test_stopping_still_stops(self):
        self.paint()
        with self.assertRaises(InterruptedError):
            self.draw(InterruptedError("中止"))
        with self.assertRaises(InterruptedError):
            self.move(InterruptedError("中止"))

    def test_any_failure_of_the_move_ends_with_the_same_picture_moving(self):
        from moviemaker.pngcodec import read_png

        def half(folder, *_):
            for i in range(9):
                (Path(folder) / f"{i:04d}.png").write_bytes("途中まで".encode())
        faults = (RuntimeError("torch を読み込めません"), OSError(errno.EIO, "I/O error"), half)
        for fault, camera, size in zip((*faults, faults[0], faults[0]), ("right", FREE, "still", "out", "up"),
                                       ((128, 72), (128, 72), (72, 128), (96, 96), (128, 72))):
            with self.subTest(camera=camera):
                self.notes.clear()
                self.move(fault, camera, size)
                self.assertEqual(self.notes, [("動き", ai_movie.MOVE_FLAT)])
                made = sorted(self.folder.glob("*.png"))
                self.assertEqual([p.name for p in made], [f"{i:04d}.png" for i in range(24)])
                self.assertEqual({read_png(str(p))[:2] for p in made}, {size})
                if camera == "right":  # 右が明るい絵の中を右へ進むと、だんだん明るくなる
                    light = [sum(read_png(str(p))[2]) for p in made]
                    self.assertEqual(light, sorted(light))
                    self.assertGreater(light[-1], light[0] * 1.02)
                import shutil
                shutil.rmtree(self.folder / "picture")
                for left in made:
                    left.unlink()
        self.assertTrue(self.logged)

    def test_the_plain_notices_fail_the_check_of_the_installed_app(self):
        self.assertTrue({ai_movie.PICTURE_KEPT, ai_movie.MOVE_FLAT, parallax.FLAT} <= set(ai_movie.PLAINER_NOTICES))


class BundleTest(unittest.TestCase):
    """配布する物に、奥行きのモデルと、その許諾の表示が入ること。"""

    def test_every_build_puts_the_model_in_before_making_the_exe(self):
        root = Path(__file__).parent
        spec = (root / "MovieMaker.spec").read_text(encoding="utf-8")
        for part in (f"moviemaker/{parallax.NAME}", "licenses/Depth-Anything-V2.txt"):
            self.assertIn(part, spec)
        words = (root / "licenses/Depth-Anything-V2.txt").read_text(encoding="utf-8")
        self.assertIn("Apache License", words)
        self.assertIn(parallax.REVISION, words)
        for name in ("release-windows.yml", "ai-bundle-check.yml", "full-check.yml"):
            with self.subTest(name):
                text = (root / ".github/workflows" / name).read_text(encoding="utf-8")
                self.assertLess(text.index("tools/build_models.py depth"), text.index("PyInstaller --noconfirm"))
                self.assertIn(parallax.CHECKSUM[:8], text, "モデルを替えたら、引き継ぐ物の名前も替えます。")


if __name__ == "__main__":
    unittest.main()
