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

from .frames import Frame, pad_original
from .provider import load_source, native_canvas, read_original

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


def _stage_path(folder: str, file: object) -> tuple[str, str]:
    """工程の絵の名前を、一式のフォルダ内のパスに直す。

    絶対パスと、../ でフォルダの外を指す名前は弾く。"./03-….png" の
    ような等価な表記は正規化し、(フォルダ内の相対名, 実パス) を返す。
    """
    if not isinstance(file, str) or not file:
        raise ValueError("manifest の工程の記録が壊れています（file がありません）")
    if os.path.isabs(file):
        raise ValueError(f"一式の工程の絵はフォルダの中の名前で指定してください: {file}")
    rel = os.path.normpath(file)
    if rel == ".." or rel.startswith(".." + os.sep):
        raise ValueError(f"一式の工程の絵がフォルダの外を指しています: {file}")
    return rel, os.path.join(folder, rel)


def _package_size(manifest: dict, final_path: str) -> tuple[int, int]:
    """manifest の size を読む。[幅, 高さ] の整数の組だけを受ける。

    記録が無い（または正でない）ときは完成した絵そのものから読むが、
    文字列・dict・文字列の数など形が違う記録は、黙って誤った大きさに
    せず ValueError にする。
    """
    size = manifest.get("size")
    if size:
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or any(not isinstance(v, int) or isinstance(v, bool) for v in size)):
            raise ValueError("manifest の size は [幅, 高さ] の整数で指定してください")
        w, h = size
        if w > 0 and h > 0:
            return w, h
    from .pngcodec import read_png
    w, h, _rgb = read_png(final_path)
    return w, h


def read_package(folder: str) -> Package:
    """一式のフォルダを読み、形が合わなければ ValueError で理由を言う。"""
    if not folder or not os.path.isdir(folder):
        raise ValueError(f"一式のフォルダが見つかりません: {folder}")
    mpath = os.path.join(folder, "manifest.json")
    if not os.path.isfile(mpath):
        # 一段上や中身の画像フォルダーを選んだ間違いが多いので、選び直し方を添える。
        raise ValueError(
            f"選んだフォルダーに manifest.json がありません: {folder}\n"
            "AtelIer がキーフレーム一式を書き出したフォルダー（manifest.json と工程の PNG が並んでいる所）を選び直してください。")
    try:
        with open(mpath, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError) as exc:
        detail = (f"{exc.lineno} 行目 {exc.colno} 文字目のあたりが壊れています"
                  if isinstance(exc, json.JSONDecodeError) else "ファイルを開けません")
        raise ValueError(
            f"manifest.json を読めません（{detail}）。\n"
            "AtelIer からキーフレーム一式を書き出し直してから、もう一度開いてください。") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError(f"形式が違います（{FORMAT} ではありません）")
    raw = manifest.get("stages")
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError("一式の工程が 2 つ未満です。動画にはキーフレームが 2 枚以上必要です")
    stages: list[tuple[str, str]] = []
    for entry in raw:
        if not isinstance(entry, dict) or not entry.get("file"):
            raise ValueError("manifest の工程の記録が壊れています（file がありません）")
        _rel, path = _stage_path(folder, entry["file"])
        if not os.path.isfile(path):
            raise ValueError(f"一式の工程の絵が見つかりません: {entry['file']}")
        stages.append((str(entry.get("name") or entry["file"]), path))
    final_rel, final_path = _stage_path(folder, manifest.get("final"))
    if stages[-1][1] != final_path:
        raise ValueError("manifest の final が最後の工程の絵と合いません")
    w, h = _package_size(manifest, stages[-1][1])
    return Package(folder=folder, request=str(manifest.get("request") or ""),
                   size=(w, h), stages=stages, final_file=final_rel)


class AtelierProvider:
    """AtelIer の一式をキーフレームにするプロバイダ。

    工程の絵をそのまま節目に使う（並べ替えも間引きもしない）。
    一式の先頭は白紙で、アタリは筆の順に分けた途中の絵が複数枚続く
    （AtelIer 側の見せ方の並び）。最後のキーフレームは完成した絵そのもの。
    """

    name = "atelier"

    def __init__(self, folder: str, *, preserve_originals=False):
        self.package = read_package(folder)
        self._originals = None
        if preserve_originals:
            self._originals = [read_original(p) for p in self.package.paths()]
            actual = (self._originals[-1].width, self._originals[-1].height)
            if actual != self.package.size or any(
                    (fr.width, fr.height) != actual for fr in self._originals):
                raise ValueError("AtelIer の工程・完成画像・manifest の元寸が一致しません")

        self._loaded: dict[tuple[int, int], list[Frame]] = {}

    def canvas(self, width=None, height=None):
        return native_canvas((self.package.size,), width, height)

    def _load(self, width: int, height: int) -> list[Frame]:
        # thumbnail() と keyframes() の両方から呼ばれるため、同じ大きさの
        # 読み直しはしない（一度読んだ絵を使い回す）。
        key = (width, height)
        if key not in self._loaded:
            if self._originals is not None:
                self._loaded[key] = [pad_original(fr, width, height, edge=True)
                                     for fr in self._originals]
            else:
                self._loaded[key] = [load_source(p, width, height)
                                     for p in self.package.paths()]
        return self._loaded[key]

    def thumbnail(self, instruction: str, width: int, height: int,
                  source: Frame | None) -> Frame:
        return self._load(width, height)[0]

    def keyframes(self, instruction: str, count: int, width: int, height: int,
                  source: Frame | None) -> list[Frame]:
        frames = self._load(width, height)
        if count != len(frames):
            raise ValueError("一式の工程の数とキーフレーム数が合いません")
        return frames
