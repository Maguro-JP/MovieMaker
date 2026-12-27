"""1 つの文に書いた、場面ごとの別々の字幕を読んで付ける（1番に「春」、2番に「夏」）。

1 件ずつの読み方に渡すと、最後の 1 件だけが付き、残りは黙って落ちる。文の全体が場面と字幕の並びになっているときだけ読む。
"""
from dataclasses import replace
import re
import unicodedata

_LIMIT = 400  # これより長い文は、情景の説明として読む
_SCENE = "(?:場面|クリップ|シーン|カット)"
_KIND = "(?:字幕|テロップ|文字|キャプション)"
_JOINT = "(?:[、。,・]|と|を|って|という|の)*"
_WHERE = (rf"(?:(?P<number>\d{{1,3}})(?:番目?|つ目|個目|{_SCENE}目)(?:の{_SCENE})?|(?P<head>(?:一番)?(?:最初|冒頭)(?:の{_SCENE})?)|(?P<tail>(?:一番)?(?:最後|ラスト)(?:の{_SCENE})?)"
          rf"|(?P<next>(?:その)?次(?:の{_SCENE})?))")
_ITEM = re.compile(rf"{_JOINT}{_WHERE}(?:には|に|は|の)?{_KIND}?(?:には|に|は|を|で|:)?「」")
_ASK = (rf"(?:という|って|と|の)?{_KIND}?(?:を|で)?(?:(?:入れ|いれ|付け|つけ|出し|表示し|載せ|のせ|追加し|書い|し)て)?"
        "(?:ください|下さい|ほしい|欲しい|お願い(?:します)?)?[。!]*")
_EACH = f"(?:順番に|順に|それぞれ|{_SCENE}ごとに|各{_SCENE}に|(?:全部|全て|すべて)の{_SCENE}に)"
_LIST = re.compile(rf"(?:{_KIND}(?:を|は|に)?{_EACH}|{_EACH}{_KIND}(?:を|は|に)?|{_KIND}(?:を|は|に)?)(?P<words>「」(?:[、・,]?(?:と)?「」)+)(?:を|の)?(?P<late>{_EACH})?(?:の?順(?:番)?(?:に|で))?{_ASK}")


def read(text):
    """（場所, 字幕）の並び。場所は 1 からの番号か、終わりを表す -1。場面ごとの字幕の頼みでなければ、空の組。"""
    text = unicodedata.normalize("NFKC", text).strip()
    if len(text) > _LIMIT:
        return ()
    quotes = [(a or b).strip() for a, b in re.findall("「([^」]*)」|『([^』]*)』", text)]
    if len(quotes) < 2 or not all(quotes):
        return ()
    plain = re.sub(r"\s+", "", re.sub("「[^」]*」|『[^』]*』", "「」", text))
    if (listed := _LIST.fullmatch(plain)) and (re.search(_EACH, plain) or re.search("順", plain)):
        return tuple(enumerate(quotes, 1))
    places, at = [], 0
    while item := _ITEM.match(plain, at):
        if item["next"] and (not places or places[-1] == -1):
            return ()
        places.append(int(item["number"]) if item["number"] else 1 if item["head"] else -1 if item["tail"] else places[-1] + 1)
        at = item.end()
    if len(places) != len(quotes) or not re.fullmatch(_ASK, plain[at:]) or not re.search(_KIND, plain):
        return ()
    return tuple(zip(places, quotes))


def put(movie, words):
    """場面ごとの字幕を付けた動画と、付けた物を並べた返事を返す。"""
    count = len(movie.clips)
    places = [count if place == -1 else place for place, _ in words]
    if any(not 1 <= place <= count for place in places):
        raise ValueError(f"字幕を付ける場面が足りません。いまのクリップは {count} つで、{max(places)} 番目はありません。"
                         "「5秒で分割して」のように分けてから、もう一度送ってください。何も変更していません。")
    if len(set(places)) < len(places):
        raise ValueError("同じ場面に、字幕が 2 つ書かれています。1 つの場面に付けられる字幕は 1 つです。何も変更していません。")
    clips = list(movie.clips)
    for place, (_, caption) in zip(places, words):
        clips[place-1] = replace(clips[place-1], caption=caption)
    return replace(movie, clips=tuple(clips)), "\n".join(f"{place}番  字幕 {caption}" for place, (_, caption) in sorted(zip(places, words)))
