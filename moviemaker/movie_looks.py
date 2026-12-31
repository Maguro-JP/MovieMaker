"""字幕の見せ方（黒い下地、黒い縁取り）と、映画のような上下の黒い帯を、チャットの文から読んで変える。"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace

from .cutting import LETTERS

_NOTHING = "何も変更していません。"
_PLEASE = "(?:て|で)(?:おいて)?(?:ほしい|欲しい|みて)?(?:(?:くだ|下)さい|お願い(?:します)?|ね)?[。!]*"
_WHOSE = r"(?:(?P<clip>\d{1,3})番目?(?:の(?:場面|クリップ|シーン|カット|動画))?の|(?P<all>全部の|すべての|全ての|全体の))?(?:字幕|テロップ)(?:の(?:文字|字))?"
_EDGE = "(?:縁取り|縁どり|ふち取り|ふちどり|フチ取り|フチどり|フチドリ|縁|ふち|フチ|輪郭|アウトライン|袋文字)"
_PLATE = "(?:背景|下地|座布団|帯|下敷き|背景色)"
_TINT = "(?P<tint>黒|白|赤|青|黄色?|緑|オレンジ|水色|ピンク|紫|灰色|グレー)"
_ON = "(?:付け|つけ|入れ|足し|し|敷い|しい|置い|出し)"
_OFF = "(?:消し|外し|はずし|無くし|なくし|取っ|とっ|無しにし|なしにし|やめ|止め)"
_OUTLINE = re.compile(f"{_WHOSE}(?:"
                      f"(?:を|に|は|の)*(?:{_TINT}(?:い|く|色)?(?:の|で|に)?)?{_EDGE}(?:を|に|が|の)*(?:{_TINT.replace('tint', 'tint2')}(?:く|色に|に))?{_ON}"
                      f"|の?(?:黒い|後ろの(?:黒い)?|うしろの(?:黒い)?)?{_PLATE}(?:を|は)?{_OFF})" + _PLEASE)
_BACKED = re.compile(f"{_WHOSE}(?:"
                     f"(?:に|の(?:後ろに|うしろに|下に)?|は)*(?:半透明の)?(?:{_TINT}(?:い|色の|の)?)?(?:半透明の)?{_PLATE}(?:を|に|が|は)*(?:半透明の)?(?:{_TINT.replace('tint', 'tint2')}(?:く|色に|に))?{_ON}"
                     f"|の?(?:黒い)?{_EDGE}(?:を|は)?{_OFF})" + _PLEASE)
_FILM = "(?:映画|シネマ)(?:っぽく|みたいに|のように|風に|みたいな|のような|風の|っぽい)"
_BAND = "(?:黒い?|黒の)?(?:帯|オビ)"
_BARS = re.compile(f"(?:動画に|画面に|全体に)?(?:{_FILM})?(?:"
                   f"(?:(?:画面の)?上(?:と)?下(?:に|の))(?:{_FILM})?{_BAND}(?:を|が)?(?P<on>{_ON}|{_OFF})"
                   f"|黒い?(?:の)?(?:帯|オビ)(?:を|が)?(?:上下に)?(?P<on2>{_ON}|{_OFF})"
                   f"|(?:シネスコ|シネマスコープ|レターボックス)(?:サイズ|比率|風)?(?:に|を)(?P<on3>し|{_OFF})"
                   f"|横長に(?P<on4>し))" + _PLEASE)


@dataclass(frozen=True)
class Look:
    """kind が letters なら字幕の見せ方で、number は場面の番号（0 は全部）。bars なら上下の帯で、value は付けるか。"""
    kind: str
    value: object
    number: int = 0
    tint: str = ""


def read(text):
    """見せ方の頼みなら Look、そうでなければ None。"""
    if len(text) > 60:
        return None
    plain = re.sub(r"[\s、,]", "", unicodedata.normalize("NFKC", text))
    for ask, value in ((_OUTLINE, LETTERS[1]), (_BACKED, LETTERS[0])):
        if m := ask.fullmatch(plain):
            tint = m["tint"] or m["tint2"] or ""
            return Look("letters", value, int(m["clip"] or 0) or (-1 if m["clip"] else 0), "" if tint == "黒" else tint)
    if m := _BARS.fullmatch(plain):
        if m["on4"] and not re.search(_FILM, plain):
            return None  # 「横長にして」は、画面の大きさの頼み
        asked = m["on"] or m["on2"] or m["on3"] or m["on4"]
        return Look("bars", not re.fullmatch(_OFF, asked))
    return None


def put(movie, look):
    """movie に look を入れた物と、返事を返す。この動画では別の頼みとして読む物は (None, "")。"""
    if look.kind == "bars":
        if not look.value and not movie.bars:
            return None, ""  # 付けた帯が無いときの「黒い帯を消して」は、余白を無くす頼み
        told = ("映画のように、画面の上と下に黒い帯を付けました。全部の場面に付きます。映像の上と下は、帯に隠れます。外すときは「上下の帯を外して」と送ってください。"
                if look.value else "上と下の黒い帯を外しました。")
        return replace(movie, bars=look.value), told
    if look.tint:
        raise ValueError(f"字幕の縁取りと下地に使える色は、黒だけです。{_NOTHING}「字幕を黒で縁取りして」のように送ってください。字の色は「字幕を黄色にして」で変えられます。")
    if look.number > len(movie.clips) or look.number < 0:
        raise ValueError(f"{max(0, look.number)}番の場面はありません。{_NOTHING}")
    chosen = range(len(movie.clips)) if not look.number else (look.number - 1,)
    if not any(movie.clips[at].caption.strip() for at in chosen):
        raise ValueError(f"{f'{look.number}番に' if look.number else 'まだ'}字幕がありません。{_NOTHING}先に「字幕「こんにちは」を入れて」のように送ってください。")
    clips = tuple(replace(clip, letters=look.value) if at in chosen else clip for at, clip in enumerate(movie.clips))
    whose = f"{look.number}番の字幕" if look.number else "全部の字幕"
    told = (f"{whose}を、黒い下地を外して、黒い縁取りの文字にしました。戻すときは「字幕に黒い背景を付けて」と送ってください。" if look.value == LETTERS[1]
            else f"{whose}に、黒い下地を付けました。")
    return replace(movie, clips=clips), told
