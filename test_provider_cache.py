"""プロバイダの再読込の無駄（バグ報告 MovieMaker #14）の回帰試験。

thumbnail() と keyframes() は pipeline から同じ大きさで続けて呼ばれる。
そのたびに全工程・全ファイルを読み直すのは無駄なので、同じ大きさの
読み込みは 1 回だけにし、大きさが変わったときだけ読み直すことを確かめる。
"""
import json
import os
import tempfile
import unittest
from unittest import mock

import moviemaker.atelier as atelier_mod
import moviemaker.provider as provider_mod
from moviemaker.atelier import AtelierProvider
from moviemaker.frames import solid
from moviemaker.pngcodec import write_png
from moviemaker.provider import FileProvider


def _write_png(path, color, size=(64, 48)):
    fr = solid(size[0], size[1], color)
    write_png(path, fr.width, fr.height, bytes(fr.data))


def _write_package(folder):
    os.makedirs(folder, exist_ok=True)
    stages = []
    for i, color in enumerate(((255, 255, 255), (30, 200, 30), (30, 30, 200))):
        fname = f"{i + 1:02d}-stage.png"
        _write_png(os.path.join(folder, fname), color)
        stages.append({"name": fname, "file": fname})
    manifest = {"format": "atelier.keyframes.v1", "request": "x",
                "size": [64, 48], "stages": stages, "final": stages[-1]["file"]}
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f)


class FileProviderCacheTest(unittest.TestCase):
    def test_thumbnail_and_keyframes_load_each_file_once(self):
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for i, color in enumerate(((200, 0, 0), (0, 200, 0), (0, 0, 200))):
                p = os.path.join(td, f"k{i}.png")
                _write_png(p, color)
                paths.append(p)
            provider = FileProvider(paths)
            with mock.patch.object(provider_mod, "load_source",
                                   wraps=provider_mod.load_source) as load:
                thumb = provider.thumbnail("指示", 64, 48, None)
                keys = provider.keyframes("指示", 3, 64, 48, None)
                self.assertEqual(load.call_count, 3)  # 3 枚 × 1 回だけ
                self.assertEqual(thumb.pixel(0, 0), keys[0].pixel(0, 0))
                # 同じ大きさで呼び直しても読み直さない
                provider.keyframes("指示", 3, 64, 48, None)
                self.assertEqual(load.call_count, 3)
                # 大きさが変われば読み直す（古い大きさの絵を返さない）
                keys2 = provider.keyframes("指示", 3, 32, 24, None)
                self.assertEqual(load.call_count, 6)
                self.assertEqual((keys2[0].width, keys2[0].height), (32, 24))


class AtelierProviderCacheTest(unittest.TestCase):
    def test_thumbnail_and_keyframes_load_each_stage_once(self):
        with tempfile.TemporaryDirectory() as td:
            pkg_dir = os.path.join(td, "pkg")
            _write_package(pkg_dir)
            provider = AtelierProvider(pkg_dir)
            with mock.patch.object(atelier_mod, "load_source",
                                   wraps=atelier_mod.load_source) as load:
                thumb = provider.thumbnail("指示", 64, 48, None)
                keys = provider.keyframes("指示", 3, 64, 48, None)
                self.assertEqual(load.call_count, 3)  # 3 工程 × 1 回だけ
                self.assertEqual(thumb.pixel(0, 0), (255, 255, 255))
                self.assertEqual(keys[-1].pixel(0, 0), (30, 30, 200))
                provider.thumbnail("指示", 64, 48, None)
                self.assertEqual(load.call_count, 3)


if __name__ == "__main__":
    unittest.main()
