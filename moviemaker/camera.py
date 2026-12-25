"""AI 作画のカメラの動き。指示の言葉から動きを決め、コマごとのカメラの位置を計算する。"""
import math
import re

from .generate_ai import _BOUND, _QUOTING, strip_settings, without_request

# 奥行きを使えないときの、切り取る枠の動き。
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
# 言葉が無いときの動き。止まった絵に見えないように、ゆっくり寄る。
DEFAULT = "in"
# path だけが知る動き。DEFAULT のうち、カメラの言葉が書かれていないとき。寄りながら横へ回り込み、長い動画では、寄る・離れるを繰り返す。
FREE = "free"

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
_IN = _verbs("寄る/寄って/寄り", "寄せる/寄せて/寄せ", "近づく/近づいて/近づき", "前に進む/前に進んで/前に進み")
_OUT = _verbs("引く/引いて/引き", "遠ざかる/遠ざかって/遠ざかり", "離れる/離れて/離れ", "後ろに下がる/後ろに下がって/後ろに下がり")
_UP = _verbs("上昇する/上昇して/上昇し", "(?:上に)?上がる/(?:上に)?上がって/(?:上に)?上がり", "上に上げる/上に上げて/上に上げ")
_DOWN = _verbs("下降する/下降して/下降し", "(?:下に)?下がる/(?:下に)?下がって/(?:下に)?下がり",
               "(?:下に)?降りる/(?:下に)?降りて/(?:下に)?降り", "下に下げる/下に下げて/下に下げ")
_ZOOMS = [(name, _verbs("/".join(word + end for end in _SURU.split("/")))) for name, word in
          (("in", "ズーム(?:イン|アップ)?"), ("out", "ズームアウト"), ("up", "ティルトアップ"), ("down", "ティルトダウン"))]
# 断る言い方。「〜したいな」「動いてもぶれない」のような文と分けるため、動きの語のすぐ後ろだけを見る。
_NOT = "(?:ない(?:で(?:ください)?|ように(?:して(?:ください)?|する)?)?|なくて(?:いい|良い|よい)(?:です)?|ずに?)"
_NONE = "(?:なし|無し|不要|(?:いら|要ら)ない|(?:いり|要り)ません)(?:で|です)?"
_REFUSED = (f"(?:(?:動か|動かさ|揺ら|揺らさ|ぶれ|ぶらさ|振ら|寄ら|寄せ|引か|離れ|近づか|近づけ|遠ざか|遠ざけ|移動し|パンし|進ま|流さ|上げ|下げ){_NOT}"
            "|(?:移動|パン)せずに?|(?:動く|動かす|揺らす|振る|寄る|引く|離れる|近づく|近づける|移動する|パンする)な)")
_STILL = (f"(?:{_CAMERA}(?:固定|静止)(?:する|して(?:ください|ほしい)?|し|で|のまま|したまま|にして)?|(?:固定(?:した)?|定点)カメラ(?:で)?"
          f"|カメラ(?:ワーク|の動き)(?:は|が)?{_NONE}|" + _CAMERA + f"(?:動か(?:さ)?{_NOT}|止め(?:る|て|たままで?)|止まっている))")
_STILL_HEAD = (f"(?:{_CAMERA}固定(?:して|で)|{_CAMERA}動かさ(?:ずに|ないで)|(?:固定(?:した)?|定点)カメラ(?:で|から見た))")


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
_NO_MOVE = re.compile(f"{_ADVERB}{_CAMERA}{_ADVERB}(?:{_TOWARD})?{_ADVERB}{_REFUSED}|(?:[左右上下](?:側|方向|の方)?(?:に|へ))?パン(?:し{_NOT}|せずに?|するな)"
                      f"|(?:ズーム(?:イン|アウト|アップ)?も?){{1,2}}(?:は|を)?(?:し{_NOT}|せずに?|するな|{_NONE})")

# 断った向きと逆の動き。「カメラを引かず、少女に寄る」は、カメラが寄る。
_OPPOSITE = (("in", re.compile(f"{_CAMERA}{_ADVERB}(?:引か|離れ)(?:ないで|ずに?)"), re.compile(f"[^がはも]+(?:に|へ){_ADVERB}{_IN[0]}")),
             ("out", re.compile(f"{_CAMERA}{_ADVERB}(?:寄ら|近づか)(?:ないで|ずに?)"), re.compile(f"[^がはも]+から{_ADVERB}{_OUT[0]}")))


def _instead(refusal, wish):
    """断った区切り refusal のすぐあとの wish が、逆の動きを頼む区切りなら、その動きの名前を返す。無ければ None。"""
    return next((name for name, refused, asked in _OPPOSITE if asked.fullmatch(wish) and refused.fullmatch(refusal)), None)


# 断った向きと逆の動きを、読点をはさまずに頼む言い方（カメラは引かずに寄って）
_TURNED = (("in", re.compile(f"{_CAMERA}{_ADVERB}(?:引か|離れ)(?:ないで|ずに?){_ADVERB}{_IN[0]}")),
           ("out", re.compile(f"{_CAMERA}{_ADVERB}(?:寄ら|近づか)(?:ないで|ずに?){_ADVERB}{_OUT[0]}")))
_CAMERA_WORD = re.compile("カメラ|ズーム|ティルト")


# 終わりの「少女が カメラを引いて」と「看板に カメラ固定」。「街を カメラが右に移動」「海の上に カメラを引いて」は、撮り方の指示として読む
_TAKEN = re.compile("が$|(?:看板|掲示板|案内板|黒板|ボード|ポスター|貼り紙|張り紙|紙|メモ|札|壁|画面|字幕|表紙|本|ノート|シャツ|旗|幕|標識)に$")
_JOINED = re.compile(_TAKEN.pattern + "|[はもの]$")  # あとにも語が続くとき


def _set_apart(words, index):
    """空白で分けた語のうち index 番目が、前後の文から切り離して書いた、撮り方の指示か。

    「少女が カメラを引いて 歩く」「少女と カメラ固定 と書かれた紙」は、前後の語が文としてつながるので、絵の内容。"""
    before, after = words[index - 1] if index else "", words[index + 1] if index + 1 < len(words) else ""
    if (_JOINED if after else _TAKEN).search(before) and not _CAMERA_WORD.search(before) or _BOUND.match(after) or after.startswith((*_QUOTING, "の")):
        return False
    return not (before and after and words[index].endswith(("て", "ながら", "つつ")) and re.search("[うくぐすつぬぶむる]$", after) and not re.search("[がは]", after))


def _read_asked(clause):
    """頼む言い方、設定の語、空白で並べた絵の内容が付いた区切り（海辺の灯台 カメラ固定 5秒）も読む。"""
    if (read := _read(clause)) or len(clause) > 200 or not _CAMERA_WORD.search(clause):
        return read
    bare = without_request(strip_settings(clause))
    if bare != clause and (read := _read(bare)) and not read[1]:
        return read
    words = bare.split()
    if len(words) > 1:
        reads = [_read(without_request(word)) if _CAMERA_WORD.search(word) and _set_apart(words, index) else None for index, word in enumerate(words)]
        moves = [read[0] for read in reads if read and not read[1]]
        if moves:
            rest = " ".join(word for word, read in zip(words, reads) if not read or read[1])
            return next((name for name in moves if name != "stop"), "stop"), rest
    return None


def _read(clause):
    """区切り 1 つから（動きの名前、残す文）を返す。読めなければ None。"""
    for name, pattern in _WHOLE:
        if match := pattern.fullmatch(clause):
            return name or _WAYS[match["way"]], ""
    if match := _BARE.fullmatch(clause):
        return _WAYS[match["way"]], ""
    for name, pattern in _TURNED:
        if pattern.fullmatch(clause):
            return name, ""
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
    subject = False  # いまの文に、人や物の主語がもう書かれているか
    seen = {}  # 同じ区切りの読み方は変わらないので、繰り返しの多い長い文では読み直さない
    for i in range(0, len(pieces), 2):
        clause, mark = pieces[i], "".join(pieces[i + 1:i + 2])
        words = clause.strip()
        if words not in seen:
            seen[words] = _read_asked(words)
        read = seen[words]
        comma = mark in ("、", "，", ",")
        # 寄る人や物が書かれた文（猫が歩く、カメラを引かず、少女に寄る）は、カメラではなく、その人や物の動き。
        if comma and not subject and read == ("stop", "") and pieces[i + 2].strip():
            read = _instead(words, pieces[i + 2].strip()) or "stop", ""
        subject = comma and (subject or bool(re.search("[がはも]", clause)))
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


def wanted(text):
    """plan と同じ物を返す。カメラの言葉が書かれていなければ、動きの名前は FREE にする。"""
    move, rest = plan(text)
    return (FREE if move == DEFAULT and rest == text else move), rest


def path(name, count, fps, amount=1., side=1):
    """コマごとのカメラの位置（横、縦、前、動かない遠さ）。moviemaker/parallax.py の render に渡す。

    横は絵の幅、縦は絵の高さに対する割合で、右と下が正。前は、いちばん近い物が大きくなる割合。
    amount は動きの大きさ（1 が標準）。side は、言葉の無い動きが回り込む向き（1 か -1）。
    """
    seconds = max(1, count - 1) / fps
    # 頼まれた向きへは、最初から最後まで進み続ける。長い動画ほど、進む距離を少し伸ばす（伸ばしすぎると絵が粗くなる）。
    far = amount * min(1.6, max(1., math.sqrt(seconds / 4)))
    legs = max(1, round(seconds / 8))  # 言葉の無い動きで、寄る・離れるを切り替える回数
    places = []
    for index in range(count):
        time = index / fps
        done = time / seconds
        done = .4 * done + .6 * done * done * (3 - 2 * done)  # 始めと終わりはゆっくりだが、止まらない
        # 真ん中のコマで正面を通る、ゆっくりした横の振れ。寄る動きと周期をずらし、同じ形を繰り返さない。
        around = side * math.sin(2 * math.pi * (time - seconds / 2) / 13)
        lift = math.sin(2 * math.pi * time / 17)
        if name == "still":
            # カメラは動かさない。いちばん遠い所は止めたまま、手前の物だけが、息をするくらいに揺れる。
            places.append((.004 * amount * math.sin(2 * math.pi * time / 5.3), .006 * amount * math.sin(2 * math.pi * time / 3.7), 0., .45))
        elif name in ("right", "left"):
            way = 1 if name == "right" else -1
            places.append((way * .055 * far * (2 * done - 1), .004 * amount * lift, .04 * amount * done, 0.))
        elif name in ("up", "down"):
            way = 1 if name == "down" else -1
            places.append((.006 * amount * around, way * .055 * far * (2 * done - 1), .04 * amount * done, 0.))
        elif name in ("in", "out"):
            places.append((.012 * amount * around, .006 * amount * lift, .15 * far * (done if name == "in" else 1 - done), .6))
        else:
            push = done if legs == 1 else .5 - .5 * math.cos(math.pi * legs * time / seconds)
            places.append((.022 * amount * around, .008 * amount * lift, (.13 if legs == 1 else .18) * amount * push, .6))
    return places
