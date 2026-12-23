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

_WAYS = {"右": "right", "左": "left", "上": "up", "下": "down"}
# 読むのは、下の決まった言い方だけにする。広く読むと「木の上にパンダ」や「カメラがくじらに寄る」の
# 被写体まで消してしまう。読めない文は、絵の指示を 1 字も変えずに DEFAULT で動かす。
_ADVERB = "(?:ゆっくりと?|少しずつ|徐々に|静かに|滑らかに|水平に|大きく|少し|とても|だんだん){0,3}"
_CAMERA = "カメラ(?:の?位置|の向き|ワーク)?(?:が|は|を)?"
_TOWARD = "(?:[左右上下]から)?(?P<way>[左右上下])(?:側|方向|の方)?(?:に|へ)"


def _verbs(*forms):
    """「動く/動いて/動き」の 3 つの形から、文を結ぶ形、「て」の形、「ながら」の形を作る。"""
    ends, joins = [], []
    for form in forms:
        plain, te, stem = form.split("/")
        ends += [plain, te + "(?:いく|いき|いって|ください|ほしい|(?:静かに)?止まる)?", stem + "(?:ます)?"]
        joins += [te + "(?:いくと|いって)?", stem + "(?:ながら|つつ)", plain + "と"]
    return "(?:" + "|".join(ends) + ")", "(?:" + "|".join(joins) + ")"


_SURU = "する/して/し"
_SHIFT = _verbs("動く/動いて/動き", "動かす/動かして/動かし", "移動する/移動して/移動し", "移動させる/移動させて/移動させ", "振る/振って/振り",
                "流れる/流れて/流れ", "進む/進んで/進み", "スライドする/スライドして/スライドし", "パンする/パンして/パンし")
_PAN = _verbs("パンする/パンして/パンし")
_IN = _verbs("寄る/寄って/寄り", "近づく/近づいて/近づき", "前に進む/前に進んで/前に進み")
_OUT = _verbs("引く/引いて/引き", "遠ざかる/遠ざかって/遠ざかり", "離れる/離れて/離れ", "後ろに下がる/後ろに下がって/後ろに下がり")
_UP = _verbs("上昇する/上昇して/上昇し", "(?:上に)?上がる/(?:上に)?上がって/(?:上に)?上がり", "上に上げる/上に上げて/上に上げ")
_DOWN = _verbs("下降する/下降して/下降し", "(?:下に)?下がる/(?:下に)?下がって/(?:下に)?下がり",
               "(?:下に)?降りる/(?:下に)?降りて/(?:下に)?降り", "下に下げる/下に下げて/下に下げ")
_ZOOMS = [(name, _verbs("/".join(word + end for end in _SURU.split("/")))) for name, word in
          (("in", "ズーム(?:イン|アップ)?"), ("out", "ズームアウト"), ("up", "ティルトアップ"), ("down", "ティルトダウン"))]
# 断る言い方。「〜したいな」「動いてもぶれない」のような文と分けるため、動きの語のすぐ後ろだけを見る。
_REFUSED = ("(?:(?:動か|動かさ|振ら|寄ら|引か|離れ|近づか|移動し|パンし|進ま|流さ|上げ|下げ)(?:ない(?:で(?:ください)?)?|ずに?)"
            "|(?:移動|パン)せずに?|(?:動く|動かす|振る|寄る|引く|離れる|近づく|移動する|パンする)な)")
_STILL = (f"(?:{_CAMERA}(?:固定|静止)(?:する|して(?:ください|ほしい)?|し|で|のまま|したまま|にして)?|(?:固定(?:した)?|定点)カメラ(?:で)?"
          "|カメラ(?:ワーク|の動き)(?:は|が)?(?:なし|無し)|" + _CAMERA + "(?:動か(?:さ)?(?:ない(?:で)?|ずに?)|止め(?:る|て)|止まっている))")
_STILL_HEAD = (f"(?:{_CAMERA}固定して|{_CAMERA}動かさ(?:ずに|ないで)|(?:固定(?:した)?|定点)カメラ(?:で|から見た))")


def _phrases(part):
    """part は 0 なら区切りの全部、1 なら文の前半（「カメラが右に動いて」まで）。"""
    moves = [(None, f"{_ADVERB}{_CAMERA}{_ADVERB}{_TOWARD}{_ADVERB}{_SHIFT[part]}"),
             (None, f"{_ADVERB}{_TOWARD}{_ADVERB}{_PAN[part]}"),
             (None, f"{_TOWARD}カメラを{_ADVERB}{_SHIFT[part]}"),
             ("still", _STILL_HEAD if part else _STILL)]
    moves += [(name, f"{_ADVERB}{_CAMERA}{_ADVERB}{verbs[part]}") for name, verbs in
              (("in", _IN), ("out", _OUT), ("up", _UP), ("down", _DOWN))]
    for name, verbs in _ZOOMS:
        word = "(?:" + verbs[part] + ("" if part else "|" + {"in": "ズーム(?:イン|アップ)?", "out": "ズームアウト", "up": "ティルトアップ", "down": "ティルトダウン"}[name]) + ")"
        moves.append((name, f"{_ADVERB}(?:{_CAMERA})?{_ADVERB}{word}"))
    return [(name, re.compile(pattern + ("(?=[^ぁ-ん])" if part else ""))) for name, pattern in moves]


_WHOLE, _HEADS = _phrases(0), _phrases(1)
_BARE = re.compile(f"{_ADVERB}{_CAMERA}{_ADVERB}{_TOWARD}{_ADVERB}(?:パン|移動)")
# カメラを持つ人の文（カメラを固定して笑う写真家）と分けるため、「カメラを〜て」のあとは、映す文だけを読む。
_FILMING = re.compile("(?:映|写|撮|見せ|見え|追|捉)[ぁ-ん]{0,4}$")
_NO_MOVE = re.compile(f"{_ADVERB}{_CAMERA}{_ADVERB}(?:{_TOWARD})?{_ADVERB}{_REFUSED}|[左右上下](?:側|方向|の方)?(?:に|へ)パン(?:しない(?:で(?:ください)?)?|せずに?|するな)"
                      "|(?:ズーム(?:イン|アウト|アップ)?も?){1,2}(?:は|を)?(?:しない(?:で(?:ください)?)?|せずに?|するな|なし|無し)")

# 断った向きと逆の動き。「カメラを引かず、少女に寄る」は、カメラが寄る。
_OPPOSITE = (("in", re.compile(f"{_CAMERA}{_ADVERB}(?:引か|離れ)(?:ないで|ずに?)"), re.compile(f"[^がはも]+(?:に|へ){_ADVERB}{_IN[0]}")),
             ("out", re.compile(f"{_CAMERA}{_ADVERB}(?:寄ら|近づか)(?:ないで|ずに?)"), re.compile(f"[^がはも]+から{_ADVERB}{_OUT[0]}")))


def _instead(clauses):
    """文の区切りの並び（最後が次の区切り）から、断った代わりに頼んだ動きの名前を返す。無ければ None。

    寄る人や物が書かれた文（猫が少女に寄る）は、カメラではなく、その人や物の動き。"""
    *before, refusal, wish = clauses
    if any(re.search("[がはも]", clause) for clause in before):
        return None
    return next((name for name, refused, asked in _OPPOSITE if refused.fullmatch(refusal) and asked.fullmatch(wish)), None)


def _carried(before, clause, after):
    """「記者が、カメラを引いて、走り出す」のように、書かれた人が持つカメラの区切りか。

    読点の無い「カメラを引いて走り出す」と同じに、映す文も、別の人や物が動く文も続かなければ、カメラの動きではない。"""
    if not re.search(r"[^ぁ-ん\s]が$", before) or not after or "が" in after or _FILMING.search(after):
        return False
    return any(name != "still" and (match := pattern.match(clause + "、")) and match.end() == len(clause) and "カメラを" in clause
               for name, pattern in _HEADS)


def _read(clause):
    """区切り 1 つから（動きの名前、残す文）を返す。読めなければ None。"""
    for name, pattern in _WHOLE:
        if match := pattern.fullmatch(clause):
            return name or _WAYS[match["way"]], ""
    if match := _BARE.fullmatch(clause):
        return _WAYS[match["way"]], ""
    if _NO_MOVE.fullmatch(clause):
        return "stop", ""
    for name, pattern in _HEADS:
        if match := pattern.match(clause):
            rest = clause[match.end():]
            if "カメラを" not in match.group() or _FILMING.search(rest):
                return name or _WAYS[match["way"]], rest
    if clause.endswith("ズームアウト"):
        return "out", clause
    return None


def plan(text):
    """指示の文から、カメラの動きの名前と、カメラの言葉を除いた文を返す。

    カメラの言葉を残すと、絵の中にカメラが描かれることがある。残りに絵の内容が無いときは、元の文を返す。
    """
    pieces = re.split("([、。，,！!\n])", text)
    found, kept = [], []
    sentence = 0  # いまの文が始まる所
    for i in range(0, len(pieces), 2):
        clause, mark = pieces[i], "".join(pieces[i + 1:i + 2])
        read = _read(clause.strip())
        comma = mark in ("、", "，", ",")
        after = pieces[i + 2].strip() if comma else ""
        if read and i > sentence and _carried(pieces[i - 2].strip(), clause.strip(), after):
            read = None
        elif read == ("stop", "") and after:
            read = _instead([piece.strip() for piece in pieces[sentence:i + 3:2]]) or "stop", ""
        if not comma:
            sentence = i + 2
        if read is None:
            kept.append(clause + mark)
            continue
        found.append(read[0])
        if read[1]:
            kept.append(read[1] + mark)
    if not found:
        return DEFAULT, text
    move = next((name for name in found if name != "stop"), "still")
    rest = "".join(kept).strip(" 　、，,\n")
    # 秒数だけが残ると、絵の内容が無い指示になる。
    return move, rest if re.search(r"\w", re.sub(r"[\d.０-９]+\s*(?:秒|分|コマ|fps|FPS)(?:間)?", "", rest)) else text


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
