"""AI 作画のカメラの動き。指示の言葉から動きを決め、コマごとの切り取る枠を計算する。"""
import re

# 名前: 始まりと終わりの（倍率、横の寄り、縦の寄り）。寄りは -1（左・上）〜 1（右・下）。
MOVES = {
    "still": ((1, 0, 0), (1, 0, 0)),
    "in": ((1, 0, 0), (1.12, 0, 0)),
    "out": ((1.12, 0, 0), (1, 0, 0)),
    "right": ((1.12, -1, 0), (1.12, 1, 0)),
    "left": ((1.12, 1, 0), (1.12, -1, 0)),
    "up": ((1.12, 0, 1), (1.12, 0, -1)),
    "down": ((1.12, 0, -1), (1.12, 0, 1)),
}
# 言葉が無いときの動き。形の変化だけの映像は、止め絵が崩れていくように見えるため、ゆっくり寄る。
DEFAULT = "in"

_WAY = {"右": "right", "左": "left", "上": "up", "下": "down"}
_VERB = "(?:パン|動|移動|振|向|流)[^、。\n]*"
_PHRASES = [(re.compile(pattern), name) for pattern, name in (
    ("(?:カメラ(?:は|を|の位置は)?(?:動かさ[^、。\n]*|固定(?:して|した(?:まま)?|で)?)|固定カメラ(?:で|の)?|カメラワーク(?:は)?(?:なし|無し)[^、。\n]*)", "still"),
    ("(?:カメラ(?:が|は|を)?[^、。\n]{0,8})?ズームアウト(?:しながら|して(?:いく)?|する|で)?", "out"),
    ("(?:カメラ(?:が|は|を)?[^、。\n]{0,8})?ズーム(?:イン|アップ)(?:しながら|して(?:いく)?|する|で)?|カメラ(?:が|は|を)?[^、。\n]{0,8}(?:寄|近づ)[^、。\n]*", "in"),
)]
_ASIDE = re.compile(f"カメラ(?:が|は|を)?[^、。\n右左上下]{{0,6}}([右左上下])(?:側|方向)?(?:に|へ)?{_VERB}|([右左上下])(?:に|へ)?(?:ゆっくり)?パン[^、。\n]*")
_AWAY = re.compile("カメラ[^、。\n]*(?:引|遠ざか|離れ)[^、。\n]*")


def plan(text):
    """指示の文から、カメラの動きの名前と、カメラの言葉を除いた文を返す。

    カメラの言葉を残すと、絵の中にカメラが描かれることがある。残りが空になるときは、元の文を返す。
    """
    found = None
    for pattern, name in _PHRASES + [(_ASIDE, None), (_AWAY, "out")]:
        # 「カメラから遠ざかる少女」は被写体の動きなので、カメラの言葉として読まない。
        for match in pattern.finditer(text):
            if re.match("カメラ(?:から|に向|目線)", match.group()):
                continue
            found = name or _WAY[match.group(1) or match.group(2)]
            rest = re.sub("[、。\\s]*[、。](?=[、。])|^[、。\\s]+", "", text[:match.start()] + text[match.end():])
            return found, rest.strip(" 　、") if re.search(r"\w", rest) else text
    return DEFAULT, text


def boxes(name, size, count):
    """コマごとの切り取る枠（左、上、右、下）。小数のまま返し、動きが 1 画素単位でがたつかないようにする。"""
    width, height = size
    (scale0, x0, y0), (scale1, x1, y1) = MOVES[name]
    for i in range(count):
        t = i / max(1, count - 1)
        scale = scale0 * (scale1 / scale0) ** t
        w, h = width / scale, height / scale
        left = (width - w) / 2 * (1 + x0 + (x1 - x0) * t)
        top = (height - h) / 2 * (1 + y0 + (y1 - y0) * t)
        yield left, top, left + w, top + h
