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

_WAYS = {"右": "right", "左": "left", "上": "up", "下": "down", "前": "in", "後ろ": "out", "後方": "out"}
_NAMES = "カメラワーク|カメラ|ズーム(?:イン|アウト|アップ)?|ティルト(?:アップ|ダウン)?|パン"
# カメラの言葉だけでできた区切りを見分けるための語。ここに無い語があれば、被写体が書かれているとみなす。
_WORDS = (f"(?:{_NAMES}|後ろ|後方|上昇|下降|移動|固定|静止|位置|方向|遠ざ|近づ|徐々|滑らか|無[しい]"
          "|[左右上下前側方動振向寄引離降進止少静大速早]|[いうえかがきくけげこさしすせただちっつてでとながにのはへほまもゆよらりるれをんずじ])")
_ONLY = re.compile(_WORDS + "+")
# 「カメラが右に動いて夕焼けが見える」の「〜て」までのように、カメラの言葉から始まる区切りの前半。
_HEAD = re.compile(f"((?:{_WORDS})+(?:て|ながら|つつ|ずに|ないで|と)|固定(?:した)?カメラ(?:で|から見た))(?=[^ぁ-ん])")
# 被写体から見たカメラ（カメラに近づく）と、物としてのカメラ（カメラの前）。
_THING = re.compile("カメラ(?:に|から|と|の(?!位置|動き|向き))")
_PAN = re.compile("[左右上下](?:側|方向|の方)?(?:に|へ)(?:ゆっくり)?と?パン(?:$|し|す|させ|で$)")


def _move(words):
    """カメラの言葉だけの文から、動きの名前を読む。打ち消しだけなら "stop"、カメラの頼みでなければ None。"""
    if _THING.search(words) or "左右" in words or "上下" in words:
        return None
    if not re.search("カメラ|ズーム|ティルト", words) and not _PAN.search(words):
        return None
    if "なく" in words:  # 「A ではなく B」は B を読む
        words = re.split("(?:では|じゃ)?なく(?:て)?", words)[-1]
        if not words:
            return "stop"
    stopped = False
    for part in re.split("(?<=ないで)|(?<=[かさせらけ]ずに)|(?<=[かさせらけ]ず)(?!に)", words):
        if re.search("ない|なし|無[しい]|[かさせらけ]ず|ません", part):
            stopped = stopped or "固定" not in part
            continue
        if re.search("固定|静止|止", part):
            return "still"
        if "ズーム" in part:
            return "out" if "アウト" in part else "in"
        if "ティルト" in part:
            return "down" if "ダウン" in part else "up"
        toward = re.findall("(後ろ|後方|[左右上下前])(?:側|方向|の方)?(?:に|へ)", part)
        if toward and re.search("動|振|向|パン|進|寄|上|下|降", part):
            return _WAYS[toward[-1]]
        if re.search("引|遠ざ|離", part):
            return "out"
        if re.search("寄|近づ|進", part):
            return "in"
        if re.search("上昇|上が|上げ", part):
            return "up"
        if re.search("下降|下が|下げ|降", part):
            return "down"
    return "stop" if stopped else None


def plan(text):
    """指示の文から、カメラの動きの名前と、カメラの言葉を除いた文を返す。

    カメラの言葉を残すと、絵の中にカメラが描かれることがある。ただし被写体を消すほうが困るので、
    カメラの言葉だけでできた区切りと、「〜て」「〜ながら」までの前半だけを除く。迷う文には触らない。
    """
    pieces = re.split("([、。，,！!\n])", text)
    found, kept = [], []
    for i in range(0, len(pieces), 2):
        clause, mark = pieces[i], "".join(pieces[i + 1:i + 2])
        words = clause.strip()
        move = _move(words) if _ONLY.fullmatch(words) else None
        # 「左にパン、右にコーヒー」は、物の置き場所を並べた文。
        if move and words.endswith("パン") and "カメラ" not in words and re.match(r"\s*[左右中手奥].{0,3}に", "".join(pieces[i + 2:i + 3])):
            move = None
        if move:
            found.append(move)
            continue
        head = _HEAD.match(words)
        move = "still" if head and head.group().startswith("固定") else head and _move(head.group())
        if move:
            clause = words[head.end():]
        elif re.search("ズームアウト(?:する|して(?:いく)?)?$", words):
            move = "out"
        if move:
            found.append(move)
        kept.append(clause + mark)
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
