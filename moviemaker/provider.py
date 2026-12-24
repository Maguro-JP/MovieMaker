"""キーフレームの出どころ。指示からサムネイルとキーフレームを作る。

入口は 2 つ（AtelIer の作法と同じ）:
- 元絵がある: その絵がサムネイルそのものになり、キーフレームは
  元絵に寄せて作る。最後のキーフレームは元絵と完全一致する
  （動画は「その絵が動く」形に組み立てる）。
- 元絵が無い: まず指示からサムネイル（基準の 1 枚）を作り、
  キーフレームはそのサムネイルの場面を進めたものにする。

内蔵の ProceduralProvider は標準ライブラリだけで場面を描く簡易な物で、
本物の画像生成モデルではない。差し替え口は KeyframeProvider の形
（thumbnail / keyframes）で、実モデルを繋ぐときはここを実装する。
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from typing import Protocol

from .frames import (Frame, contain, pad_original, fill_circle, fill_rect, solid,
                     vertical_gradient, zoom_crop, zoom_crop_fast)
from .pngcodec import read_png

_COLORS = {
    "赤": (220, 40, 40), "青": (40, 90, 220), "緑": (40, 180, 70),
    "黄": (240, 200, 40), "ピンク": (240, 130, 180),
    "オレンジ": (240, 140, 40), "紫": (150, 80, 200),
    "黒": (40, 40, 40), "白": (245, 245, 245),
}


class KeyframeProvider(Protocol):
    def thumbnail(self, instruction: str, width: int, height: int,
                  source: Frame | None) -> Frame: ...

    def keyframes(self, instruction: str, count: int, width: int, height: int,
                  source: Frame | None) -> list[Frame]: ...


def load_source(path: str, width: int, height: int) -> Frame:
    """元絵を読み、縦横比を保って指定の動画キャンバスへ収める。"""
    w, h, rgb = read_png(path)
    return contain(Frame(w, h, rgb), width, height)


def native_canvas(sizes, width=None, height=None):
    """Grow each axis to contain all sources, then align for MP4."""
    from .pipeline import MAX_WIDTH, MAX_HEIGHT
    dimensions = tuple(sizes)
    if not dimensions:
        raise ValueError("元画像がありません")
    if any(type(v) is not int or v <= 0 for v in (width, height) if v is not None):
        raise ValueError("出力の幅と高さは正の整数で指定してください")
    def align(size):
        return max(16, size + size % 2)
    width = align(max(width or 0, *(w for w, _h in dimensions)))
    height = align(max(height or 0, *(h for _w, h in dimensions)))
    if width > MAX_WIDTH or height > MAX_HEIGHT:
        raise ValueError(f"元画像を縮めず書き出せる大きさは {MAX_WIDTH}×{MAX_HEIGHT} までです")
    return width, height


def read_original(path):
    w, h, pixels = read_png(path)
    return Frame(w, h, pixels)


def load_original_frames(paths, width=None, height=None):
    """Opaque RGB originals plus exterior only; never resample the source."""
    frames = [read_original(p) for p in paths]
    canvas = native_canvas(((fr.width, fr.height) for fr in frames), width, height)
    return [pad_original(fr, *canvas, edge=True) for fr in frames]


def _pick_color(instruction: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    for word, color in _COLORS.items():
        if word in instruction:
            return color
    return default


# 作り直しの指示は「元の指示。変更：変更の文」の形で重ねる。
# 後ろの変更の文に書いた項目だけを上書きし、書いていない項目は元のまま残す。
_CHANGE = "。変更："
_COLOR_WORD = "(?:" + "|".join(_COLORS) + ")"
# 「赤を青に」「夜から夕方に」の「赤」「夜」は、変える前の言葉なので読まない。
# 「青にしないで」「夜にせず」も、その色や背景にする指示ではないので読まない。
# 「青にしないと」「青にしなくちゃ」「青にしない?」は、青にする頼み方。
# 「青にしなくて困る」「青にしなくなったので直して」は、青にならなくなった訴えで、青にする頼み方。
_NOT = (r"な[いく](?!と|のは(?:なぜ|何|どう|だめ|ダメ)|っ?ちゃ|て?は|か|の?[?？]|のか|んです?か|んだろう|の\s*$"
        # 「しないで、困るから」「しなくて困らない」「しなくなって良かった」は、しないでほしい頼みか、しないことへの満足なので、打ち消しのまま。
        r"|(?<=く)て、?困(?!ら|りませ|ることは)|で困って(?!い?(?:な|ませ))|(?:ので|から|んで)、?(?:困(?!ら|りませ|ることは)|直し)"
        r"|なっ(?!て(?:も|い[いた]|ほし|欲し|大丈夫)|(?:て|た(?:の[はが]|ので|から)?)、?(?:いい|良|よかっ|助か|嬉し|うれし|安心|ありがた|困(?:ら|りませ))))")
# 「青にならない」「左へ動かないので直して」は、思ったとおりにならなかった訴えで、そうしたい頼み。頼む形だけを打ち消しと読む。
_STAY = "な(?:いで(?!す|困|い?る|.*(?:なっ|なる|まま|止ま))|いよう(?!だ|で|な)|い(?:ほう|方)|くて(?:い|も|良|大丈夫))"
_REFUSED = f"(?:に|く)は?(?:しちゃ(?:だめ|ダメ|駄目)|するな(?!ら)|(?:し|変え){_NOT}|なら{_STAY}|せず|変えず)"
_OLD_WORD = rf"(?:色|い)?(?:%s|から|(?:では?|じゃ)なく|は?やめ|{_REFUSED})"
_OLD_COLOR = _COLOR_WORD + _OLD_WORD % "を"
# 形と背景の「を」は、後ろに変えた先の言葉が続くとき（「四角をボールに」「夜を昼に」）と
# 「をやめ」だけが、変える前の言葉。「黒い四角を左向きに」「雪を降らせて」は、その形と背景にする指示。
_SHAPE = "(?:四角|しかく|ボール|丸)"
_OLD_SHAPE = _SHAPE + _OLD_WORD % f"を(?=やめ|.*{_SHAPE})"
_SCENE = "(?:夜|夕(?:方|暮れ|焼け|日)?|雪|海|昼)"
# 「海を背景に」「夜を舞台に」「雪を降らせて」は、後ろに別の背景の言葉があっても、その背景にする指示。
# 「雪を消して」は、雪の無い場面でも、雪にする指示ではない。
_OLD_SCENE = (_SCENE + _OLD_WORD % (f"を(?!背景|舞台|バック|降ら|積も)(?=やめ|.*(?:{_SCENE}|青空|晴れ))"
                                    "|[をは](?:消(?:[しす]|さ(?!な))|[な無](?:く(?!さな)|し))|[な無]し|は(?:いら|要ら)な|を(?:降ら|積もら?)[せさ]" + _NOT)
              + f"|(?:青空|晴れ){_REFUSED}|{_SCENE}に(?:は|も)?ならな(?=.*(?:{_SCENE}|青空|晴れ)に(?!な[っりるら]|見え))")
# 向きの言葉。「から」が付くと出発する側、それ以外は進む先。
# 「右側の雲」は場所、「左右に」は両方向なので、向きとして読まない。
_TURN = "(?<![右左])([右左])(?:(?:側|方向)?(から)|向き|側(?!の)|方向|[へに])"
# 「左へ行かないで」「逆にしないで」は、向きを変える指示ではない。
_REFUSED_TURN = (f"(?:[右左]から)?(?:{_TURN}|逆|反対)(?:向き|方向)?[へに]?は?"
                 f"(?:やめ|するな(?!ら)|行くな|(?:し|変え|移動させ|(?:行か|いか|進ま|動か|向か|走ら)[させ]){_NOT}|(?:流れ|移動し|行か|いか|進ま|動か|向か|走ら){_STAY})")
# 「太陽を右側に」「丸い月」は空にある物の位置と形で、主役の向きと形ではない。
_IN_SKY = "(?:太陽|月|星|雲)"
_SKY_PLACE = f"{_IN_SKY}[をはがも](?:もっと|もう少し|少し)?[右左](?:側|方向|向き)?[へに]"
# 「青空」「白い雪」「空を赤く」の色は背景の色で、主役の色ではない。
_BACKDROP = "(?:空|海|雪|雲|夜|夕|背景|地面)"
_BACKDROP_COLOR = (f"{_COLOR_WORD}(?:色の|い|の)?{_BACKDROP}"
                   f"|{_BACKDROP}(?:の色)?[をはも](?:もっと|もう少し|少し)?{_COLOR_WORD}|面白")


def apply_change(instruction: str, change: str) -> str:
    """元の指示に、変更の文を上書きとして重ねた指示を返す。"""
    return instruction + _CHANGE + change


def read_scene(instruction: str) -> tuple:
    """指示から読み取れた (背景, 主役の色, 右から左か, 四角か)。

    同じ値になる指示は、内蔵の簡易アニメでは同じ内容の動画になる。
    """
    base, *changes = instruction.split(_CHANGE)
    backdrop = next((w for w in ("夜", "夕", "雪", "海") if w in base), "昼")
    color = _pick_color(base, _COLORS["赤"])
    right_to_left = "右から左" in base
    square = "四角" in base or "しかく" in base
    for change in changes:
        words = re.sub(_OLD_SCENE, "", change, flags=re.S)
        backdrop = next((w for w in ("夜", "夕", "雪", "海") if w in words),
                        "昼" if re.search("昼|青空|晴れ", words) else backdrop)
        words = re.sub(_BACKDROP_COLOR, "", change)
        words = re.sub(_OLD_COLOR, "", words)
        named = re.findall(_COLOR_WORD, words)
        if named:
            color = _COLORS[named[-1]]
        words = re.sub(f"{_SKY_PLACE}|{_REFUSED_TURN}", "", change)
        turns = re.findall(_TURN, words)
        if turns:
            side, leaving = turns[-1]
            right_to_left = (side == "右") == bool(leaving)
        elif re.search("逆|反対", words):
            right_to_left = not right_to_left
        words = re.sub(f"{_OLD_SHAPE}|丸い{_IN_SKY}", "", change, flags=re.S)
        if "四角" in words or "しかく" in words:
            square = True
        elif "ボール" in words or "丸" in words:
            square = False
    return backdrop, color, right_to_left, square


def _shade_ellipse(frame: Frame, cx: float, cy: float, rx: float, ry: float,
                   darkest: float) -> None:
    """Darken an ellipse, strongest at the centre (darkest = kept brightness)."""
    for y in range(max(0, int(cy - ry)), min(frame.height, int(cy + ry) + 1)):
        for x in range(max(0, int(cx - rx)), min(frame.width, int(cx + rx) + 1)):
            d = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
            if d < 1:
                keep = darkest + (1 - darkest) * d
                r, g, b = frame.pixel(x, y)
                frame.set_pixel(x, y, (int(r * keep), int(g * keep), int(b * keep)))


def _scene(instruction: str, width: int, height: int, phase: float) -> Frame:
    """指示の言葉から場面を描く。phase は 0→1 の進行度。"""
    frame = solid(width, height, (255, 255, 255))
    ground_top = int(height * 0.75)
    backdrop, color, right_to_left, square = read_scene(instruction)
    night = backdrop == "夜"
    sunset = backdrop == "夕"
    if night:
        vertical_gradient(frame, (8, 10, 45), (45, 45, 95), 0, ground_top)
        seed = int(hashlib.md5(instruction.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed)
        for _ in range(40):
            x = rng.randrange(width)
            y = rng.randrange(max(1, ground_top - 4))
            frame.set_pixel(x, y, (255, 255, 220))
        vertical_gradient(frame, (30, 55, 35), (18, 35, 22), ground_top, height)
    elif sunset:
        vertical_gradient(frame, (95, 60, 145), (255, 165, 80), 0, ground_top)
        vertical_gradient(frame, (120, 85, 55), (80, 58, 40), ground_top, height)
    elif backdrop == "雪":
        vertical_gradient(frame, (150, 190, 235), (225, 240, 250), 0, ground_top)
        vertical_gradient(frame, (250, 250, 252), (215, 225, 235), ground_top, height)
    else:
        vertical_gradient(frame, (90, 160, 240), (205, 232, 255), 0, ground_top)
        if backdrop == "海":
            vertical_gradient(frame, (30, 110, 190), (25, 80, 160), ground_top, height)
        else:
            vertical_gradient(frame, (95, 185, 95), (58, 138, 58), ground_top, height)
    # 太陽（夕方は進行とともに沈む）
    if not night:
        sun_r = max(6, height // 9)
        sun_y = height * 0.2 + (height * 0.4 * phase if sunset else 0)
        fill_circle(frame, width * 0.82, sun_y, sun_r, (255, 215, 60))
    # 雲（少しずつ流れる）
    if not night:
        cloud_y = height * 0.16
        drift = (phase - 0.5) * width * 0.06
        # Cloud puffs were sized in pixels for a 180-pixel-tall canvas; scale
        # them with the canvas so they stay in proportion at 720p and 1080p.
        k = height / 180
        for cx, cy, s in ((0.25, cloud_y, k), (0.6, cloud_y * 0.6, 0.7 * k)):
            for ox, oy, r in ((-14, 0, 10), (0, -5, 13), (14, 0, 10)):
                fill_circle(frame, width * cx + drift + ox * s, cy + oy * s,
                            max(3, int(r * s)), (255, 255, 255))
    # 主役: 四角かボール。色は指示の色の言葉、無ければ赤。
    start, end = (0.88, 0.12) if right_to_left else (0.12, 0.88)
    cx = width * (start + (end - start) * phase)
    if square:
        half = max(5, height // 12)
        cy = ground_top - half
        fill_rect(frame, int(cx - half), int(cy - half),
                  int(cx + half), int(cy + half), color)
    else:
        r = max(5, height // 11)
        bounce = abs(math.sin(phase * math.pi * 2)) * height * 0.18
        cy = ground_top - r - bounce
        # A soft contact shadow ties the ball to the ground; it shrinks and
        # fades as the ball rises.
        lift = bounce / max(1.0, height * 0.18)
        _shade_ellipse(frame, cx, ground_top + max(1, r * 0.12), r * (1.0 - 0.4 * lift),
                       max(1.0, r * 0.22 * (1.0 - 0.4 * lift)), 0.55 + 0.3 * lift)
        fill_circle(frame, cx, cy, r, color)
        fill_circle(frame, cx - r * 0.3, cy - r * 0.3, max(2, int(r * 0.35)),
                    (255, 255, 255))
    return frame


class ProceduralProvider:
    """標準ライブラリだけで描く内蔵プロバイダ（実モデルではない）。"""

    name = "procedural"
    scene = staticmethod(_scene)

    def thumbnail(self, instruction: str, width: int, height: int,
                  source: Frame | None) -> Frame:
        if source is not None:
            return source.copy()
        return _scene(instruction, width, height, 0.0)

    def keyframes(self, instruction: str, count: int, width: int, height: int,
                  source: Frame | None) -> list[Frame]:
        if count < 2:
            raise ValueError("キーフレームは 2 枚以上必要です")
        if source is not None:
            return source_keyframes(source, count)
        return [_scene(instruction, width, height, i / (count - 1))
                for i in range(count)]


def _camera_pose(p: float) -> tuple[float, float, float]:
    """カメラの進み具合 p（0→1）に対する (倍率, 中心 x の割合, 中心 y の割合)。

    寄った位置（1.28 倍、やや左上）から始めて、元の絵全体（1.0 倍、
    中心）に滑らかに着地する。source_keyframes と
    source_camera_frames で同じ進み方を使う。
    """
    ease = 1 - (1 - p) ** 2
    return 1.28 - 0.28 * ease, 0.40 + 0.10 * ease, 0.42 + 0.08 * ease


def source_keyframes(source: Frame, count: int) -> list[Frame]:
    """元絵からキーフレームを作る。寄りのパンから始めて元絵に着地する。

    最後のキーフレームは元絵とバイト単位で一致する。
    """
    if count < 2:
        raise ValueError("キーフレームは 2 枚以上必要です")
    w, h = source.width, source.height
    frames: list[Frame] = []
    for i in range(count):
        scale, cxf, cyf = _camera_pose(i / (count - 1))
        frames.append(zoom_crop(source, scale, w * cxf, h * cyf))
    frames[-1] = source.copy()
    return frames


def source_camera_frame(source: Frame, index: int, count: int) -> Frame:
    """source_camera_frames の index 枚目（0 始まり）だけを作る。"""
    if count < 1:
        raise ValueError("フレーム数は 1 以上で指定してください")
    if not 0 <= index < count:
        raise ValueError("フレームの番号が範囲外です")
    if index == count - 1:
        return source.copy()
    p = index / (count - 1)
    scale, cxf, cyf = _camera_pose(p)
    return zoom_crop_fast(source, scale,
                          source.width * cxf, source.height * cyf)


def source_camera_frames(source: Frame, count: int) -> list[Frame]:
    """元絵 1 枚から、全フレームをカメラワークだけで作る（Ken Burns 式）。

    各フレームは元絵の切り抜き＋拡大だけで作る。キーフレーム間を
    動き補完でつなぐと、拡大の動きをブロックの平行移動で表せず
    絵が千切れる（実証 source-route.mp4 の中間フレームで確認）。
    こちらは補完を一切使わないため、絵そのものは壊れない。
    最後のフレームは元絵とバイト単位で一致する。

    動くのはカメラだけで、描かれた被写体そのものは動かない。
    """
    if count < 1:
        raise ValueError("フレーム数は 1 以上で指定してください")
    return [source_camera_frame(source, i, count) for i in range(count)]


class FileProvider:
    """手持ちの画像ファイルをキーフレームにするプロバイダ。"""

    name = "files"

    def __init__(self, paths: list[str]):
        if len(paths) < 2:
            raise ValueError("キーフレームのファイルは 2 枚以上必要です")
        self.paths = list(paths)
        self._loaded: dict[tuple[int, int], list[Frame]] = {}

    def _load(self, width: int, height: int) -> list[Frame]:
        # thumbnail() と keyframes() の両方から呼ばれるため、同じ大きさの
        # 読み直しはしない（一度読んだ絵を使い回す）。
        key = (width, height)
        if key not in self._loaded:
            self._loaded[key] = [load_source(p, width, height) for p in self.paths]
        return self._loaded[key]

    def thumbnail(self, instruction: str, width: int, height: int,
                  source: Frame | None) -> Frame:
        return self._load(width, height)[0]

    def keyframes(self, instruction: str, count: int, width: int, height: int,
                  source: Frame | None) -> list[Frame]:
        frames = self._load(width, height)
        if count != len(frames):
            raise ValueError("ファイルの枚数とキーフレーム数が合いません")
        return frames
