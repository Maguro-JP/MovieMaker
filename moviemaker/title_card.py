"""黒い画面だけの場面（題名、終わりの文字、間の暗い画面）を、編集のチャットの頼みから足す。

黒い画面は 1 枚の画像として編集に入れる。ふつうの素材と同じに、長さ・字幕・並びを画面でもチャットでも直せるようにするため。
知らない語が 1 つでも残る文は読まない。「黒い画面から猫が現れる」のような、情景の文を編集の頼みとして受けないため。
"""
from dataclasses import dataclass, replace
from pathlib import Path
import re
import tempfile
import unicodedata

from PySide6.QtGui import QImage

from .atomic_output import atomic_output
from .cutting import BLACK_NAME, Clip

WORDS_SECONDS, EMPTY_SECONDS = 3, 1
_LIMIT = 200  # これより長い文は、情景の説明として読む
_CLOSING = re.compile("(?:お(?:わ|し)り|終わり|おしまい|終|完|つづく|続く|to be continued|(?:the)?end|fin)[。.!…]*", re.I)

_HEAD = "(?:動画|映像)?の?(?:一番)?(?:最初|冒頭|先頭|始め|はじめ|頭)"
_TAIL = "(?:動画|映像)?の?(?:一番)?(?:最後|末尾|終わり|おわり|ラスト)"
_SCENE = "(?:場面|クリップ|シーン|カット)"
_TOKENS = [(kind, re.compile(pattern)) for kind, pattern in (
    ("words", "「」"),
    ("ends", f"{_HEAD}と{_TAIL}(?:の(?:両方|ところ))?"),
    ("between", rf"(\d{{1,3}})番目?(?:の{_SCENE})?と(\d{{1,3}})番目?(?:の{_SCENE})?の(?:間|あいだ)"),
    ("each", f"{_SCENE}(?:と{_SCENE}|同士|ごと)?の(?:間|あいだ|つなぎ目)"),
    ("before", rf"(\d{{1,3}})番目?(?:の{_SCENE})?の(?:手前|前)"),
    ("after", rf"(\d{{1,3}})番目?(?:の{_SCENE})?の(?:後ろ|後|あと|次)"),
    ("seconds", r"(\d{1,3}(?:\.\d{1,2})?)秒(?:間)?(?:くらい|ぐらい|ほど|だけ)?"),
    ("roll", "エンド(?:ロール|クレジット|カード)|スタッフロール|クレジット|(?:エンディング|エンド|終わり|おわり)の?(?:画面|カード|場面)"),
    ("opening", "(?:タイトル|題名|オープニング)の?(?:画面|カード|場面|映像)"),
    ("title", "タイトル|題名"), ("start", "オープニング"), ("finish", "エンディング"),
    ("black", "(?:真っ黒|まっ黒|黒|ブラック)(?:い|な|の)?(?:だけの)?(?:画面|映像|場面|背景)"),
    ("head", _HEAD), ("tail", _TAIL),
    ("make", "作(?:って|る|りたい)"),
    ("verb", "(?:入れ|いれ|付け|つけ|足し|追加し|出し|表示し|流し|挿入し|加え)(?:て|たい)|(?:挟|はさ)(?:んで|みたい)|追加"),
    ("joint", "と(?:書(?:いた|かれた)|いう|だけ)|って(?:いう)?|(?:の)?(?:文字|言葉)(?:だけ)?|[にをのでとへ]"),
    ("polite", "(?:ください|下さい|ほしい|欲しい|くれ|もらえ(?:る|ますか)|お願い(?:します)?|です|ね|よ|[。!])"),
)]


@dataclass(frozen=True)
class Card:
    """足す場面 1 つ。place は head / tail / ends / each / between / before / after、at はそこに書いた番号。"""
    place: str
    at: tuple = ()
    words: str = ""
    seconds: float = 0


NO_WORDS = Card("ask")


def _card(text, words):
    found, at = {}, 0
    while at < len(text):
        for kind, pattern in _TOKENS:
            if m := pattern.match(text, at):
                break
        else:
            return None
        if kind in found and kind not in ("joint", "polite"):
            return None
        found[kind], at = m, m.end()
    if not {"verb", "make", "words"} & found.keys() or "make" in found and not words:
        return None
    subject = {"black", "roll", "opening", "title", "start", "finish"} & found.keys()
    place = next((kind for kind in ("ends", "between", "each", "before", "after", "head", "tail") if kind in found), "")
    if not subject and not (place == "tail" and _CLOSING.fullmatch(words.replace(" ", ""))):
        return None
    if subject == {"title"} and not words:
        return None  # 「タイトルを入れて」だけでは、絵に重ねる字幕の話かもしれない
    if not words and subject & {"opening", "start", "title"}:
        return NO_WORDS
    if not words and subject & {"roll", "finish"}:
        words = "おわり"
    place = place or ("head" if subject & {"opening", "start", "title"} else "tail")
    numbers = tuple(map(int, found[place].groups())) if place in ("between", "before", "after") else ()
    return Card(place, numbers, words, float(found["seconds"][1]) if "seconds" in found else 0)


def read(text):
    """足す場面（Card）の組を返す。黒い画面を足す頼みでなければ、空の組。"""
    text = unicodedata.normalize("NFKC", text).strip()
    if len(text) > _LIMIT:
        return ()
    quotes = [a or b or c for a, b, c in re.findall('「([^」]*)」|『([^』]*)』|"([^"]*)"', text)]
    text = re.sub(r"\s+", "", re.sub('「[^」]*」|『[^』]*』|"[^"]*"', "「」", text))
    text = re.sub("(?<=[にで])、", "", text)
    cards = []
    for clause in filter(None, re.split("[、。,]", text)):
        words = [quotes.pop(0).strip() for _ in range(clause.count("「」"))]
        card = _card(clause, words[0] if words else "") if len(words) < 2 else None
        if card is None:
            return ()
        cards.append(card)
    return tuple(cards)


def split(text):
    """ほかの直しと並べて書いた頼みを、（ほかの直しの文, 足す場面の組）に分ける。並んでいなければ None。

    番号で書いた場所は、前の直しで番号が動くことがあるので分けない。"""
    if len(text) > _LIMIT:
        return None
    parts = [part for part in re.split("[、。,\n]+(?![^「」]*」)", text) if part.strip()]
    if len(parts) < 2:
        return None
    found, others, at = (), [], 0
    while at < len(parts):
        for size in (2, 1):  # 「最後に、黒い画面を入れて」のように、場所のあとで区切った書き方もある
            if cards := read("、".join(parts[at:at + size])) if at + size <= len(parts) else ():
                found, at = found + cards, at + size
                break
        else:
            others.append(parts[at])
            at += 1
    if not found or not others or any(card.at or card == NO_WORDS for card in found):
        return None
    return "、".join(others), found


_CHANGE = re.compile(
    "(?:さっきの|この|今の)?(?:(?P<front>(?:最初の)?(?:タイトル|題名|オープニング))|(?P<back>(?:最後の)?(?:おわり|終わり|エンドロール|エンディング|エンドカード|クレジット))|(?P<any>黒い|真っ黒な))"
    "(?:の)?(?:画面|場面|カード|映像)?(?:の(?:文字|字|長さ|時間))?(?:を|は|も)?"
    r"(?:(?P<drop>消し|削除し|外し|なくし|取っ)|(?P<seconds>\d{1,2}(?:\.\d{1,2})?)秒(?:間)?に(?:し|変え)|「」に(?P<words>し|変え|直し)|(?P<size>(?:もっと|もう少し|少し)?(?:大き|小さ)く)し?)"
    "(?:て|たい)?(?:ください|下さい|ほしい|お願い(?:します)?)?[。!]*")


def read_change(text):
    """足した黒い画面の直しの頼みを、（どれ, 何を, 値）で返す。そうでなければ None。"""
    text = unicodedata.normalize("NFKC", text).strip()
    if len(text) > _LIMIT:
        return None
    quotes = re.findall("「([^」]*)」", text)
    found = _CHANGE.fullmatch(re.sub(r"\s+", "", re.sub("「[^」]*」", "「」", text))) if len(quotes) < 2 else None
    if not found or bool(found["words"]) != bool(quotes) or quotes and not quotes[0].strip():
        return None
    which = "front" if found["front"] else "back" if found["back"] else "any"
    if found["drop"]:
        return which, "drop", None
    if found["seconds"]:
        return which, "seconds", float(found["seconds"])
    return (which, "words", quotes[0].strip()) if quotes else (which, "size", 1.25 if "大き" in found["size"] else .8)


def change(movie, row, asked):
    """直した動画、選んでおく番号、返事を返す。当てはまる黒い画面が無ければ None。"""
    which, what, value = asked
    cards = [i for i, clip in enumerate(movie.clips) if Path(clip.path).name == BLACK_NAME and (which == "any" or clip.caption)]
    if not cards or which == "front" and cards[0] != 0 or which == "back" and cards[-1] != len(movie.clips) - 1:
        return None
    if which == "any" and len(cards) > 1:
        raise ValueError(f"黒い画面が {len(cards)} つあります。「{cards[0]+1}番を消して」のように、番号で送ってください。何も変更していません。")
    at, clips = cards[0] if which == "front" else cards[-1], list(movie.clips)
    if what == "drop":
        del clips[at]
        return replace(movie, clips=tuple(clips)), max(0, row - (row > at or row == len(clips))), f"{at+1}番の黒い画面を消しました。"
    if what == "seconds":
        if not .5 <= value <= 60:
            raise ValueError("黒い画面の長さは、0.5〜60 秒で書いてください。何も変更していません。")
        clips[at] = replace(clips[at], start=0, end=round(value * 1000), speed=1)
        told = f"長さ {value:g} 秒"
    elif what == "words":
        clips[at] = replace(clips[at], caption=value)
        told = f"文字 {value}"
    else:
        clips[at] = replace(clips[at], font=max(16, min(96, round(clips[at].font * value))))
        told = f"文字の大きさ {clips[at].font}"
    return replace(movie, clips=tuple(clips)), row, f"{at+1}番  黒い画面の{told}"


def black_picture():
    """黒い画像の場所。無ければ作る。"""
    from .gpu_setup import data_root
    for folder in filter(None, (data_root(), Path(tempfile.gettempdir()) / "MovieMaker")):
        path = folder / BLACK_NAME
        try:
            if not QImage(str(path)).isNull():
                return str(path)
            folder.mkdir(parents=True, exist_ok=True)
            picture = QImage(320, 320, QImage.Format.Format_RGB32)
            picture.fill(0xFF000000)

            def write(tmp):
                if not picture.save(str(tmp), "PNG"):
                    raise OSError("黒い画面を保存できません。")
            atomic_output(path, write, ".png")
            return str(path)
        except OSError:
            continue
    raise ValueError("黒い画面の画像を保存できませんでした。ディスクの空きを確かめて、もう一度送ってください。")


def _clip(card):
    seconds = card.seconds or (WORDS_SECONDS if card.words else EMPTY_SECONDS)
    if not .5 <= seconds <= 60:
        raise ValueError("黒い画面の長さは、0.5〜60 秒で書いてください。")
    return Clip(black_picture(), 600000, round(seconds * 1000), fade=bool(card.words), caption=card.words, position="中央",
                font=72 if len(card.words) <= 16 else 48)


def add(movie, row, cards):
    """cards を足した動画、選んでおく番号、足した場面の番号の並びを返す。番号は、足す前の並びで数える。"""
    count = len(movie.clips)
    if NO_WORDS in cards:
        raise ValueError("画面に出す言葉を「」に入れて送ってください。例:「最初にタイトル画面「夏の思い出」を付けて」")
    before = {}
    for card in cards:
        if any(not 1 <= n <= count for n in card.at) or card.place == "between" and abs(card.at[0] - card.at[1]) != 1:
            raise ValueError(f"置く場所を読み取れません。いまのクリップは {count} つです。隣り合う番号で「1番と2番の間に黒い画面を入れて」のように送ってください。")
        if card.place == "each" and count < 2:
            raise ValueError("クリップが 1 つなので、間がありません。先に「5秒で分割して」のように分けるか、「最後に黒い画面を入れて」と送ってください。")
        places = {"head": (0,), "tail": (count,), "ends": (0, count), "each": range(1, count),
                  "between": (max(card.at, default=0) - 1,), "before": (card.at[0] - 1,) if card.at else (),
                  "after": (card.at[0],) if card.at else ()}[card.place]
        for place in places:
            before.setdefault(place, []).append(_clip(card))
    clips, added, chosen = [], [], row
    for i in range(count + 1):
        for clip in before.get(i, ()):
            clips.append(clip)
            added.append(len(clips))
        if i < count:
            if i == row:
                chosen = len(clips)
            # 黒い画面との境目に重なりのあるつなぎを残すと、文字の出ている時間が削られる
            clips.append(replace(movie.clips[i], join="カット") if i in before else movie.clips[i])
    return replace(movie, clips=tuple(clips)), chosen, added


def answer(movie, added):
    """足した場面を、直し方と一緒に伝える。"""
    first = movie.clips[added[0] - 1]
    lines = [f"{n}番  黒い画面 {movie.clips[n-1].duration:g} 秒" + (f"  「{movie.clips[n-1].caption}」" if movie.clips[n-1].caption else "")
             for n in added[:6]] + ([f"ほか {len(added) - 6} つ"] if len(added) > 6 else [])
    ways = [f"「{added[0]}番の字幕を「…」に変えて」"] if first.caption else []
    return "\n".join([*lines, f"黒い画面を足しました。直すときは{''.join(ways)}「{added[0]}番を消して」のように送ってください。"])
