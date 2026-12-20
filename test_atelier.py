"""AtelIer のキーフレーム一式の取り込み（moviemaker/atelier.py）。

一式の検査（形式・工程の数・絵の有無・final の一致）、工程の順が
そのままキーフレームになること、最後のキーフレームが完成した絵
そのものになることを確かめる。
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest

from moviemaker.atelier import AtelierProvider, read_package
from moviemaker.frames import solid
from moviemaker.pipeline import make_animation
from moviemaker.pngcodec import write_png

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def write_package(folder: str, colors=((200, 30, 30), (30, 200, 30), (30, 30, 200)),
                  names=("サムネイル", "線画", "仕上げ"), size=(64, 48)) -> dict:
    os.makedirs(folder, exist_ok=True)
    stages = []
    for i, (name, color) in enumerate(zip(names, colors)):
        fname = f"{i + 1:02d}-{name}.png"
        fr = solid(size[0], size[1], color)
        write_png(os.path.join(folder, fname), fr.width, fr.height, bytes(fr.data))
        entry = {"name": name, "file": fname}
        if i == len(names) - 1:
            entry["final"] = True
        stages.append(entry)
    manifest = {"format": "atelier.keyframes.v1", "request": "赤いマフラーの子",
                "size": [size[0], size[1]], "source": "final.png",
                "stages": stages, "final": stages[-1]["file"]}
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False)
    return manifest


class ReadPackageTest(unittest.TestCase):
    def test_order_and_final(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "drawing-movie")
            write_package(pkg_dir)
            pkg = read_package(pkg_dir)
            self.assertEqual([n for n, _p in pkg.stages], ["サムネイル", "線画", "仕上げ"])
            self.assertEqual(pkg.request, "赤いマフラーの子")
            self.assertEqual(pkg.size, (64, 48))
            self.assertTrue(pkg.paths()[-1].endswith("03-仕上げ.png"))
            self.assertEqual(pkg.final_file, "03-仕上げ.png")

    def test_missing_folder_and_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                read_package(os.path.join(td, "none"))
            empty = os.path.join(td, "empty")
            os.makedirs(empty)
            with self.assertRaises(ValueError):
                read_package(empty)

    def test_wrong_format_and_too_few_stages(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            manifest = write_package(pkg_dir)
            manifest["format"] = "something.else"
            with open(os.path.join(pkg_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f)
            with self.assertRaises(ValueError):
                read_package(pkg_dir)
            manifest["format"] = "atelier.keyframes.v1"
            manifest["stages"] = manifest["stages"][:1]
            manifest["final"] = manifest["stages"][0]["file"]
            with open(os.path.join(pkg_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f)
            with self.assertRaises(ValueError):
                read_package(pkg_dir)

    def test_missing_stage_file_and_final_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            manifest = write_package(pkg_dir)
            os.remove(os.path.join(pkg_dir, "02-線画.png"))
            with self.assertRaises(ValueError):
                read_package(pkg_dir)
            write_package(pkg_dir)
            manifest["final"] = "01-サムネイル.png"
            with open(os.path.join(pkg_dir, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(manifest, f)
            with self.assertRaises(ValueError):
                read_package(pkg_dir)


class BlankStartPackageTest(unittest.TestCase):
    """白紙から始まり、アタリが途中の絵に分かれた一式（AtelIer の見せ方の並び）。

    先頭が白紙であること、アタリの名前が複数回続いても順番どおりに
    キーフレームになることを確かめる"""

    def test_blank_first_and_repeated_atari_names(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            write_package(
                pkg_dir,
                colors=((255, 255, 255), (200, 220, 200), (30, 175, 85),
                        (30, 200, 30), (30, 30, 200)),
                names=("白紙", "アタリ", "アタリ", "線画", "仕上げ"))
            pkg = read_package(pkg_dir)
            self.assertEqual([n for n, _p in pkg.stages],
                             ["白紙", "アタリ", "アタリ", "線画", "仕上げ"])
            provider = AtelierProvider(pkg_dir)
            thumb = provider.thumbnail("指示", 64, 48, None)
            self.assertEqual(thumb.pixel(0, 0), (255, 255, 255))   # 描き始めは白紙
            keys = provider.keyframes("指示", 5, 64, 48, None)
            self.assertEqual(len(keys), 5)
            self.assertEqual(keys[-1].pixel(0, 0), (30, 30, 200))


def _rewrite_manifest(pkg_dir: str, manifest: dict) -> None:
    with open(os.path.join(pkg_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False)


class SizeValidationTest(unittest.TestCase):
    """manifest の size は [幅, 高さ] の整数の組だけを受ける。

    文字列や dict が来たら、黙って誤った大きさにせず ValueError にする。
    """

    def test_size_as_string_is_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            manifest = write_package(pkg_dir)
            manifest["size"] = "640480"
            _rewrite_manifest(pkg_dir, manifest)
            with self.assertRaises(ValueError):
                read_package(pkg_dir)

    def test_size_as_dict_is_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            manifest = write_package(pkg_dir)
            manifest["size"] = {"width": 64, "height": 48}
            _rewrite_manifest(pkg_dir, manifest)
            with self.assertRaises(ValueError):
                read_package(pkg_dir)

    def test_size_as_string_numbers_is_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            manifest = write_package(pkg_dir)
            manifest["size"] = ["64", "48"]
            _rewrite_manifest(pkg_dir, manifest)
            with self.assertRaises(ValueError):
                read_package(pkg_dir)

    def test_missing_size_falls_back_to_final_image(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            manifest = write_package(pkg_dir)
            del manifest["size"]
            _rewrite_manifest(pkg_dir, manifest)
            pkg = read_package(pkg_dir)
            self.assertEqual(pkg.size, (64, 48))


class StagePathSafetyTest(unittest.TestCase):
    """工程の絵の置き場所は一式のフォルダの中だけ。

    絶対パスや ../ で外を指す記録は弾く。逆に "./03-….png" のような
    等価な表記は、正規化して同じ絵だと分かるようにする。
    """

    def test_parent_reference_is_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            manifest = write_package(pkg_dir)
            outside = os.path.join(td, "outside.png")
            fr = solid(64, 48, (1, 2, 3))
            write_png(outside, fr.width, fr.height, bytes(fr.data))
            manifest["stages"][0]["file"] = "../outside.png"
            _rewrite_manifest(pkg_dir, manifest)
            with self.assertRaises(ValueError):
                read_package(pkg_dir)

    def test_absolute_path_is_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            manifest = write_package(pkg_dir)
            manifest["stages"][0]["file"] = os.path.join(pkg_dir, "01-サムネイル.png")
            _rewrite_manifest(pkg_dir, manifest)
            with self.assertRaises(ValueError):
                read_package(pkg_dir)

    def test_dot_slash_final_is_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            manifest = write_package(pkg_dir)
            manifest["final"] = "./03-仕上げ.png"
            _rewrite_manifest(pkg_dir, manifest)
            pkg = read_package(pkg_dir)
            self.assertEqual(pkg.final_file, "03-仕上げ.png")
            self.assertTrue(pkg.paths()[-1].endswith("03-仕上げ.png"))

    def test_dot_slash_stage_file_is_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            manifest = write_package(pkg_dir)
            manifest["stages"][1]["file"] = "./02-線画.png"
            _rewrite_manifest(pkg_dir, manifest)
            pkg = read_package(pkg_dir)
            self.assertTrue(pkg.paths()[1].endswith("02-線画.png"))


class ProviderTest(unittest.TestCase):
    def test_keyframes_are_the_stage_images_in_order(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            write_package(pkg_dir)
            provider = AtelierProvider(pkg_dir)
            keys = provider.keyframes("指示", 3, 64, 48, None)
            self.assertEqual(len(keys), 3)
            self.assertEqual(keys[0].pixel(0, 0), (200, 30, 30))
            self.assertEqual(keys[1].pixel(0, 0), (30, 200, 30))
            self.assertEqual(keys[2].pixel(0, 0), (30, 30, 200))
            thumb = provider.thumbnail("指示", 64, 48, None)
            self.assertEqual(thumb.pixel(0, 0), (200, 30, 30))
            with self.assertRaises(ValueError):
                provider.keyframes("指示", 2, 64, 48, None)


class ProviderLoadCacheTest(unittest.TestCase):
    """thumbnail() と keyframes() で工程の絵を読み直さない。

    pipeline は thumbnail → keyframes の順に呼ぶため、読み直しがあると
    一式の全工程が 2 回ずつ読まれていた。読みは (幅, 高さ) ごとに一度だけ。
    """

    def test_stages_loaded_once_for_thumbnail_and_keyframes(self):
        from unittest import mock

        from moviemaker import atelier as atelier_mod
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            write_package(pkg_dir)
            provider = AtelierProvider(pkg_dir)
            calls = []
            real = atelier_mod.load_source

            def counting(path, w, h):
                calls.append(path)
                return real(path, w, h)

            with mock.patch.object(atelier_mod, "load_source", counting):
                provider.thumbnail("指示", 64, 48, None)
                keys = provider.keyframes("指示", 3, 64, 48, None)
            self.assertEqual(len(keys), 3)
            self.assertEqual(len(calls), 3)


@unittest.skipUnless(FFMPEG and FFPROBE, "ffmpeg/ffprobe が必要")
class EndToEndTest(unittest.TestCase):
    def test_package_becomes_video_landing_on_final(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            write_package(pkg_dir)
            provider = AtelierProvider(pkg_dir)
            out = os.path.join(td, "process.mp4")
            result = make_animation("描く過程", out, seconds=1.0, fps=10,
                                    width=64, height=48, keyframe_count=3,
                                    provider=provider, block=8)
            self.assertTrue(os.path.isfile(out))
            self.assertEqual(result.total_frames, 10)
            self.assertEqual(len(result.keyframes), 3)
            # 最後のキーフレームは完成した絵そのもの（青）
            self.assertEqual(result.keyframes[-1].pixel(0, 0), (30, 30, 200))
            probe = subprocess.run(
                [FFPROBE, "-v", "error", "-count_frames",
                 "-show_entries", "stream=nb_read_frames",
                 "-of", "csv=p=0", out], capture_output=True, text=True)
            self.assertIn("10", probe.stdout)


class ReadPackageMessageTest(unittest.TestCase):
    def test_folder_without_manifest_explains_which_folder_to_pick(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError) as cm:
                read_package(d)
        message = str(cm.exception)
        self.assertIn("manifest.json がありません", message)
        self.assertIn("選び直してください", message)

    def test_broken_manifest_names_position_without_english(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as fh:
                fh.write('{"format": ')
            with self.assertRaises(ValueError) as cm:
                read_package(d)
        message = str(cm.exception)
        self.assertIn("1 行目", message)
        self.assertIn("書き出し直して", message)
        self.assertNotIn("Expecting", message)


if __name__ == "__main__":
    unittest.main()
