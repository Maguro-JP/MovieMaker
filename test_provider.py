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

    def test_change_sentences_are_read_as_written(self):
        """「再生成 <変更>」の文から読み取る (背景, 色, 右から左か, 四角か)。"""
        ball = "夕焼けの空で赤いボールが右へ進む"   # 夕・赤・左から右・ボール
        box = "夜、青い四角が右から左へ進む"         # 夜・青・右から左・四角
        snow = "雪の中の赤いボール"                  # 雪・赤・左から右・ボール
        for base, change, expected in (
                # 「<形>を」は、後ろに別の形が続くときだけ、変える前の言葉
                (ball, "黒い四角を左向きに", ("夕", "黒", True, True)),
                (box, "紫の丸を右向きに", ("夜", "紫", False, False)),
                (box, "四角を青に", ("夜", "青", True, True)),
                (ball, "ボールを青に", ("夕", "青", False, False)),
                (box, "四角をボールに", ("夜", "青", True, False)),
                (ball, "丸を四角に", ("夕", "赤", False, True)),
                (ball, "ボールを四角に", ("夕", "赤", False, True)),
                (box, "四角を丸く", ("夜", "青", True, False)),
                (box, "四角をやめて丸に", ("夜", "青", True, False)),
                (box, "四角をやめて", ("夜", "青", True, True)),
                (box, "四角ではなくボール", ("夜", "青", True, False)),
                (box, "四角からボールに", ("夜", "青", True, False)),
                (ball, "ボールはやめて四角に", ("夕", "赤", False, True)),
                (ball, "四角にして", ("夕", "赤", False, True)),
                (ball, "左向きの緑の四角", ("夕", "緑", True, True)),
                # 「<背景>を」は、後ろに別の背景が続くときだけ、変える前の言葉
                (ball, "海を背景に青いボール", ("海", "青", False, False)),
                (ball, "雪を降らせて", ("雪", "赤", False, False)),
                (ball, "夜を舞台に", ("夜", "赤", False, False)),
                (ball, "海をバックに緑の四角", ("海", "緑", False, True)),
                (ball, "雪を背景に白いボール", ("雪", "白", False, False)),
                (ball, "白い雪を降らせて", ("雪", "赤", False, False)),
                (ball, "海を進む緑のボール", ("海", "緑", False, False)),
                (ball, "夜を背景に、雪を降らせて", ("夜", "赤", False, False)),
                (ball, "夜を背景に海を進む", ("夜", "赤", False, False)),
                (box, "夜を昼に", ("昼", "青", True, True)),
                (box, "夜を海に", ("海", "青", True, True)),
                (box, "夜から夕方に", ("夕", "青", True, True)),
                (box, "夜をやめて海に", ("海", "青", True, True)),
                (box, "夜ではなく雪に", ("雪", "青", True, True)),
                (snow, "雪をやめて", ("雪", "赤", False, False)),
                (snow, "雪を夕暮れに", ("夕", "赤", False, False)),
                (ball, "青空にして", ("昼", "赤", False, False)),
                (ball, "青い海にして", ("海", "赤", False, False)),
                (box, "空を赤く", ("夜", "青", True, True)),
                (ball, "黄色い四角を雪の中で左側へ", ("雪", "黄", True, True)),
                (box, "オレンジのボールを海で右方向へ", ("海", "オレンジ", False, False)),
                # 向き
                (ball, "左側へ", ("夕", "赤", True, False)),
                (ball, "左方向に進ませて", ("夕", "赤", True, False)),
                (ball, "左へ", ("夕", "赤", True, False)),
                (ball, "左向きに", ("夕", "赤", True, False)),
                (ball, "右から左へ", ("夕", "赤", True, False)),
                (ball, "右側から", ("夕", "赤", True, False)),
                (ball, "右側から左側へ", ("夕", "赤", True, False)),
                (ball, "右方向から左方向へ", ("夕", "赤", True, False)),
                (ball, "向きを逆に", ("夕", "赤", True, False)),
                (box, "右側へ", ("夜", "青", False, True)),
                (box, "右方向に進ませて", ("夜", "青", False, True)),
                (box, "右へ", ("夜", "青", False, True)),
                (box, "左から右へ", ("夜", "青", False, True)),
                (box, "左側から", ("夜", "青", False, True)),
                (box, "左側から右側へ", ("夜", "青", False, True)),
                (box, "反対向きに", ("夜", "青", False, True)),
                (box, "左向きをやめて右向きに", ("夜", "青", False, True)),
                (ball, "右向きではなく左向きに", ("夕", "赤", True, False)),
                (box, "右側の雲を消して", ("夜", "青", True, True)),
                (box, "左右に揺らして", ("夜", "青", True, True)),
                (box, "左右逆に", ("夜", "青", False, True)),
                # 色
                (ball, "赤を青に", ("夕", "青", False, False)),
                (ball, "赤から緑に", ("夕", "緑", False, False)),
                (ball, "赤ではなく黄色に", ("夕", "黄", False, False)),
                (ball, "ピンクに", ("夕", "ピンク", False, False)),
                (ball, "もっと面白く", ("夕", "赤", False, False))):
            with self.subTest(base=base, change=change):
                backdrop, color, right_to_left, square = expected
                self.assertEqual(
                    provider_mod.read_scene(provider_mod.apply_change(base, change)),
                    (backdrop, provider_mod._COLORS[color], right_to_left, square))

    def check_changes(self, *cases):
        for base, change, expected in cases:
            with self.subTest(base=base, change=change):
                backdrop, color, right_to_left, square = expected
                self.assertEqual(
                    provider_mod.read_scene(provider_mod.apply_change(base, change)),
                    (backdrop, provider_mod._COLORS[color], right_to_left, square))

    def test_refused_changes_are_not_applied(self):
        """B-043: 「青にしないで」は、青にする頼み方ではない。"""
        ball = "夕焼けの空で赤いボールが右へ進む"   # 夕・赤・左から右・ボール
        box = "夜、青い四角が右から左へ進む"         # 夜・青・右から左・四角
        self.check_changes(
            (ball, "青にしないで", ("夕", "赤", False, False)),
            (ball, "青くしないで", ("夕", "赤", False, False)),
            (ball, "青色にはしないでください", ("夕", "赤", False, False)),
            (ball, "青にしなくていい", ("夕", "赤", False, False)),
            (ball, "青にせず、緑に", ("夕", "緑", False, False)),
            (ball, "緑にして、青にしないで", ("夕", "緑", False, False)),
            (ball, "夜にしないで", ("夕", "赤", False, False)),
            (ball, "夜にはしないで、海にして", ("海", "赤", False, False)),
            (ball, "昼にしないで", ("夕", "赤", False, False)),
            (ball, "青空にしないで", ("夕", "赤", False, False)),
            (ball, "四角にしないで", ("夕", "赤", False, False)),
            (box, "丸くしないで", ("夜", "青", True, True)),
            (ball, "左へ行かないで", ("夕", "赤", False, False)),
            (ball, "左向きにしないで", ("夕", "赤", False, False)),
            (ball, "左に進まないで", ("夕", "赤", False, False)),
            (ball, "向きを逆にしないで", ("夕", "赤", False, False)),
            (ball, "青に変えないで", ("夕", "赤", False, False)),
            (ball, "青にするな", ("夕", "赤", False, False)),
            (ball, "夜に変えないで", ("夕", "赤", False, False)),
            (ball, "雪を降らせないで", ("夕", "赤", False, False)),
            (ball, "雪なしで", ("夕", "赤", False, False)),
            (ball, "雪はいらない", ("夕", "赤", False, False)),
            (ball, "四角に変えないで", ("夕", "赤", False, False)),
            (ball, "左へ移動しないで", ("夕", "赤", False, False)),
            (ball, "左向きはやめて", ("夕", "赤", False, False)),
            (ball, "逆方向に行かないで", ("夕", "赤", False, False)),
            (ball, "右から左にしないで", ("夕", "赤", False, False)),
            # 「しないと」「しなくちゃ」「しない?」は、そうする頼み方
            (ball, "青にしないといけない", ("夕", "青", False, False)),
            (ball, "夜にしなくちゃいけない", ("夜", "赤", False, False)),
            (ball, "左へ行かないと困る", ("夕", "赤", True, False)),
            (ball, "青にしない?", ("夕", "青", False, False)),
            (ball, "青にするなら、夜にして", ("夜", "青", False, False)),
            (ball, "青にしないの？", ("夕", "青", False, False)),
            (ball, "青にしないんですか", ("夕", "青", False, False)),
            (ball, "夜にしなくっちゃ", ("夜", "赤", False, False)),
            (ball, "左に行かないの？", ("夕", "赤", True, False)),
            *((ball, change, ("雪", "赤", False, False)) for change in (
                "雪を降らせなきゃ", "雪を降らせない？", "雪を降らせなさい", "雪を降らせなくちゃ",
                "雪を降らせないと寂しい", "雪を降らせないかな")),
            (ball, "雪を降らせなくていい", ("夕", "赤", False, False)),
            # 思ったとおりにならなかった訴えは、そうしたい頼み
            (ball, "夜にならないんだけど", ("夜", "赤", False, False)),
            (ball, "青にならない", ("夕", "青", False, False)),
            (ball, "左へ動かないよ", ("夕", "赤", True, False)),
            (ball, "青にならないので直して", ("夕", "青", False, False)),
            (ball, "夜にならないんだけど直して", ("夜", "赤", False, False)),
            (ball, "左に動かないので直して", ("夕", "赤", True, False)),
            (ball, "夜にならない。昼になってしまう", ("夜", "赤", False, False)),
            (ball, "夜にならず困っています", ("夜", "赤", False, False)),
            (ball, "青にならないで困っています", ("夕", "青", False, False)),
            (ball, "青にならないようなので直して", ("夕", "青", False, False)),
            (ball, "四角にならなかった", ("夕", "赤", False, True)),
            (ball, "夜にならないので昼にして", ("昼", "赤", False, False)),
            (ball, "青にしないのはなぜ", ("夕", "青", False, False)),
            *((ball, change, ("夕", "青", False, False)) for change in (
                "青にしなくて困る", "青にしなくて困っています", "青にしなくなったので直して", "青にしなくなった",
                "青にしなくなってしまったので直して", "青にしないで困っている", "青にしないので直して", "青に変えなくて困る")),
            (ball, "夜にしなくて困ります", ("夜", "赤", False, False)),
            (ball, "雪を降らせなくなったので直して", ("雪", "赤", False, False)),
            (ball, "左に行かなくなったので直して", ("夕", "赤", True, False)),
            # 「しない」でよいと言う文は、打ち消しのまま
            *((ball, change, ("夕", "赤", False, False)) for change in (
                "青にしなくてもいい", "青にしなくて大丈夫", "青にしなくて結構です", "青にしなくなってほしい",
                "青にしないで、困るから", "青にしないで困るから", "青にしなくて困らない", "青にしなくて困りません", "青にしないで困ることはない",
                "青にしないで困っていない", "青にしないので困らない", "青にしなくなって良かった", "青にしなくなってよかった",
                "青にしなくなって助かる", "青にしなくなったのは良い", "青にしなくなったので安心", "青にしなくなって困らない",
                "青にしなくて済むようにして", "青にしないので大丈夫", "青にしないでいいよ", "青にしないでほしい", "夜にしなくていいです")),
            (ball, "夜にしないで、困るので", ("夕", "赤", False, False)),
            (ball, "雪を降らせないで、困るから", ("夕", "赤", False, False)),
            (ball, "青にしなくて、困るので直して", ("夕", "青", False, False)),
            ("昼の赤いボール", "雪を消さないで", ("雪", "赤", False, False)),
            (ball, "青にならなくていい", ("夕", "赤", False, False)),
            (ball, "左へ行かなくていい", ("夕", "赤", False, False)),
            (ball, "青にならないで", ("夕", "赤", False, False)),
            (ball, "青にならないようにして", ("夕", "赤", False, False)),
            (ball, "左に移動させないで", ("夕", "赤", False, False)),
            (ball, "雪を積もらせないで", ("夕", "赤", False, False)),
            (ball, "左へ動かないようにして", ("夕", "赤", False, False)),
            # 打ち消しの語があっても、その項目の打ち消しでなければ、書いたとおりに読む
            (ball, "青にしなさい", ("夕", "青", False, False)),
            (ball, "左向きにしなさい", ("夕", "赤", True, False)),
            (ball, "左へ止まらないで進む", ("夕", "赤", True, False)),
            (ball, "青にして、夜にしないで", ("夕", "青", False, False)),
            (box, "赤にして、向きは変えないで", ("夜", "赤", True, True)))

    def test_words_about_the_backdrop_do_not_change_the_subject(self):
        """B-053: 背景を消す頼み方と、太陽の位置と形、海の色は、主役や別の背景への指示ではない。"""
        box = "夜の街を青い四角が右から左へ進む"     # 夜・青・右から左・四角
        ball = "夕焼けの空で赤いボールが右へ進む"   # 夕・赤・左から右・ボール
        snow = "雪の中の赤いボール"                  # 雪・赤・左から右・ボール
        self.check_changes(
            (box, "雪を消して", ("夜", "青", True, True)),
            (box, "雪をなくして", ("夜", "青", True, True)),
            (box, "雪を消して、海にして", ("海", "青", True, True)),
            (snow, "雪を消して", ("雪", "赤", False, False)),
            (box, "太陽を右側に", ("夜", "青", True, True)),
            (box, "太陽をもっと右へ", ("夜", "青", True, True)),
            (ball, "雲は左へ", ("夕", "赤", False, False)),
            (ball, "太陽を右側に、ボールを左へ", ("夕", "赤", True, False)),
            (ball, "海をもっと青く", ("海", "赤", False, False)),
            (ball, "空を少し赤く、ボールを緑に", ("夕", "緑", False, False)),
            (box, "四角を右へ、丸い太陽を大きく", ("夜", "青", False, True)),
            (box, "丸い月の下で、ボールにして", ("夜", "青", True, False)))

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
