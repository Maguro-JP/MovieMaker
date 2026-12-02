"""AtelIer のキーフレーム一式（atelier.keyframes.v1）を読む。

絵は AtelIer が描き、MovieMaker はその絵を動画にする、という分担の
受け口。AtelIer が書き出した一式（フォルダ）には manifest.json があり、
工程の絵（サムネイル・アタリ・線画・…・仕上げ）が工程の順に並んでいる。
最後のキーフレームは完成した絵そのもの（manifest の final が指す絵）。

ここは一式の検査と読み込みだけをする。動画の組み立て（補完と書き出し）は
pipeline.make_animation が担い、キーフレームの出どころとして
AtelierProvider を差す。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from .frames import Frame
from .provider import load_source

FORMAT = "atelier.keyframes.v1"


@dataclass
class Package:
    """検査済みの一式。stages は (工程の名前, 画像のパス) の順番どおりの並び。"""
    folder: str
    request: str
    size: tuple[int, int]
    stages: list[tuple[str, str]]
    final_file: str

    def paths(self) -> list[str]:
        return [p for _name, p in self.stages]


def read_package(folder: str) -> Package:
    """一式のフォルダを読み、形が合わなければ ValueError で理由を言う。"""
    if not folder or not os.path.isdir(folder):
        raise ValueError(f"一式のフォルダが見つかりません: {folder}")
    mpath = os.path.join(folder, "manifest.json")
    if not os.path.isfile(mpath):
        raise ValueError(f"一式に manifest.json がありません: {folder}")
    try:
        with open(mpath, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError) as exc:
        raise ValueError(f"manifest.json が読めません: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError(f"形式が違います（{FORMAT} ではありません）")
    raw = manifest.get("stages")
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError("一式の工程が 2 つ未満です。動画にはキーフレームが 2 枚以上必要です")
    stages: list[tuple[str, str]] = []
    for entry in raw:
        if not isinstance(entry, dict) or not entry.get("file"):
            raise ValueError("manifest の工程の記録が壊れています（file がありません）")
        path = os.path.join(folder, str(entry["file"]))
        if not os.path.isfile(path):
            raise ValueError(f"一式の工程の絵が見つかりません: {entry['file']}")
        stages.append((str(entry.get("name") or entry["file"]), path))
    final_file = str(manifest.get("final") or "")
    if not final_file or stages[-1][1] != os.path.join(folder, final_file):
        raise ValueError("manifest の final が最後の工程の絵と合いません")
    size = manifest.get("size") or [0, 0]
    try:
        w, h = int(size[0]), int(size[1])
    except (TypeError, ValueError, IndexError):
        w, h = 0, 0
    if w <= 0 or h <= 0:
        # 大きさの記録が無い・壊れている一式は、完成した絵そのものから読む
        from .pngcodec import read_png
        w, h, _rgb = read_png(stages[-1][1])
    return Package(folder=folder, request=str(manifest.get("request") or ""),
                   size=(w, h), stages=stages, final_file=final_file)


class AtelierProvider:
    """AtelIer の一式をキーフレームにするプロバイダ。

    工程の絵をそのまま節目に使う（並べ替えも間引きもしない）。
    一式の先頭は白紙で、アタリは筆の順に分けた途中の絵が複数枚続く
    （AtelIer 側の見せ方の並び）。最後のキーフレームは完成した絵そのもの。
    """

    name = "atelier"

    def __init__(self, folder: str):
        self.package = read_package(folder)

    def _load(self, width: int, height: int) -> list[Frame]:
        return [load_source(p, width, height) for p in self.package.paths()]

    def thumbnail(self, instruction: str, width: int, height: int,
                  source: Frame | None) -> Frame:
        return self._load(width, height)[0]

    def keyframes(self, instruction: str, count: int, width: int, height: int,
                  source: Frame | None) -> list[Frame]:
        frames = self._load(width, height)
        if count != len(frames):
            raise ValueError("一式の工程の数とキーフレーム数が合いません")
        return frames
