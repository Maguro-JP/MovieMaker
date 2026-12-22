from hashlib import md5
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

    def test_later_change_overrides_the_original_words(self):
        base = "夕焼けの空で赤いボールが右へ進む"
        def look(text):
            return [md5(k.data).hexdigest() for k in self.provider.keyframes(text, 3, 96, 64, None)]
        for changes, same_as in (
                (("ボールを青に",), "夕方、青いボール"),
                (("赤を青に",), "夕方、青いボール"),
                (("青に", "左へ"), "夕方、青いボールが右から左へ"),
                (("左へ", "左から右へ"), "夕方、赤いボール"),
                (("向きを逆に",), "夕方、赤いボールが右から左へ"),
                (("海にして",), "海、赤いボール"),
                (("青空にして",), "昼、赤いボール"),
                (("背景を雪に", "海を夕暮れに"), "夕方、赤いボール"),
                (("四角にして",), "夕方、赤い四角"),
                (("四角にして", "四角をボールに"), "夕方、赤いボール"),
                (("もっと面白く",), base)):
            with self.subTest(changes=changes):
                self.assertEqual(look("。変更：".join((base,) + changes)), look(same_as))

    def test_words_in_one_instruction_keep_their_meaning(self):
        def look(text):
            return [md5(k.data).hexdigest() for k in self.provider.keyframes(text, 3, 96, 64, None)]
        self.assertEqual(look("赤いボールが青空の下を進む"), look("赤いボール"))
        self.assertEqual(look("夕焼けの海で緑のボール"), look("夕方、緑のボール"))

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


class Test_SourceFit(unittest.TestCase):
    def test_fixed_canvas_does_not_stretch_crop_or_enlarge(self):
        from moviemaker.frames import contain, solid
        cases = ((40, 96, 30, 72), (160, 48, 120, 36), (30, 16, 30, 16))
        for w, h, want_w, want_h in cases:
            with self.subTest(source=(w, h)):
                rgb = (245, 30, 100)
                source = solid(w, h, rgb)
                frame = contain(source, 120, 72)
                self.assertEqual((frame.width, frame.height), (120, 72))
                left, top = (120 - want_w) // 2, (72 - want_h) // 2
                for y in range(72):
                    for x in range(120):
                        inside = left <= x < left + want_w and top <= y < top + want_h
                        self.assertEqual(frame.pixel(x, y), rgb if inside else (0, 0, 0))
                self.assertEqual(source.data, bytes(rgb) * (w * h))
