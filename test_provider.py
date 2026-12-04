import os
import tempfile
import unittest
from unittest import mock

from moviemaker import provider as provider_mod
from moviemaker.frames import color_centroid, solid
from moviemaker.pngcodec import write_png
from moviemaker.provider import FileProvider, ProceduralProvider, source_keyframes

RED = (220, 40, 40)


class ProceduralProviderTest(unittest.TestCase):
    def setUp(self):
        self.provider = ProceduralProvider()

    def test_thumbnail_without_source_is_first_scene(self):
        thumb = self.provider.thumbnail("赤いボールが転がる", 96, 64, None)
        self.assertEqual((thumb.width, thumb.height), (96, 64))
        self.assertIsNotNone(color_centroid(thumb, RED))

    def test_keyframes_move_the_subject(self):
        keys = self.provider.keyframes("赤いボールが左から右へ転がる", 3, 96, 64, None)
        self.assertEqual(len(keys), 3)
        xs = [color_centroid(k, RED)[0] for k in keys]
        self.assertLess(xs[0], xs[1])
        self.assertLess(xs[1], xs[2])

    def test_right_to_left(self):
        keys = self.provider.keyframes("赤いボールが右から左へ転がる", 2, 96, 64, None)
        xs = [color_centroid(k, RED)[0] for k in keys]
        self.assertGreater(xs[0], xs[1])

    def test_source_keyframes_end_exactly_on_source(self):
        source = solid(96, 64, (200, 210, 220))
        source.set_pixel(10, 10, (1, 2, 3))
        thumb = self.provider.thumbnail("寄っていく", 96, 64, source)
        self.assertEqual(bytes(thumb.data), bytes(source.data))
        keys = self.provider.keyframes("寄っていく", 3, 96, 64, source)
        self.assertEqual(bytes(keys[-1].data), bytes(source.data))
        self.assertNotEqual(bytes(keys[0].data), bytes(source.data))

    def test_keyframes_need_two(self):
        with self.assertRaises(ValueError):
            self.provider.keyframes("x", 1, 96, 64, None)


class SourceKeyframesValidationTest(unittest.TestCase):
    """source_keyframes 単体でも、枚数 1 はゼロ除算・0 は IndexError にせず
    ValueError で理由を言う（プロバイダ経由の事前チェックに頼らない）。"""

    def setUp(self):
        self.source = solid(32, 24, (200, 210, 220))

    def test_count_one(self):
        with self.assertRaises(ValueError):
            source_keyframes(self.source, 1)

    def test_count_zero(self):
        with self.assertRaises(ValueError):
            source_keyframes(self.source, 0)


class FileProviderLoadCacheTest(unittest.TestCase):
    """thumbnail() と keyframes() で同じファイルを読み直さない。

    pipeline は thumbnail → keyframes の順に呼ぶため、読み直しがあると
    全ファイルが最低 2 回ずつ読まれていた。読みは (幅, 高さ) ごとに
    一度だけにする。
    """

    def _write_files(self, td, n=3):
        paths = []
        for i in range(n):
            p = os.path.join(td, f"k{i}.png")
            fr = solid(32, 24, (10 * i, 20, 30))
            write_png(p, fr.width, fr.height, bytes(fr.data))
            paths.append(p)
        return paths

    def test_files_loaded_once_for_thumbnail_and_keyframes(self):
        with tempfile.TemporaryDirectory() as td:
            paths = self._write_files(td)
            provider = FileProvider(paths)
            calls = []
            real = provider_mod.load_source

            def counting(path, w, h):
                calls.append(path)
                return real(path, w, h)

            with mock.patch.object(provider_mod, "load_source", counting):
                provider.thumbnail("x", 32, 24, None)
                keys = provider.keyframes("x", 3, 32, 24, None)
            self.assertEqual(len(keys), 3)
            self.assertEqual(len(calls), len(paths))


if __name__ == "__main__":
    unittest.main()
