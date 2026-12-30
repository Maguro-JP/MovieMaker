"""動画全体の長さを決める頼み（全体を30秒に収めて、もっと短くして、2回繰り返して）を、編集のチャットから掛ける。

どの場面も残すために、終わりをまとめて切らず、場面ごとに同じ割合で短くする。
決まった形の短い文だけを読む。「2回繰り返して跳ぶ」のような、情景の文を編集の頼みとして受けないため。
"""
from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
import unicodedata

from .chat_commands import Halves
from .cutting import BLACK_NAME

_LIMIT = 60  # これより長い文は、情景の説明として読む
_SHORTEST = .5  # 場面がこれより短くなると、何が映っているか分からない
_MOST = 200  # 繰り返したあとのクリップの数の上限。これより多いと、画面の並びが重くなる
_NOTHING = "何も変更していません。"
_REMAKE = "動きを増やして長くするときは、編集画面を閉じて、作りたい動画の文の終わりに長さ（例: 30秒）を書いて送ると、新しく作れます。"

_ALL = "(?:(?:この|今の)?(?:動画|映像|作品|ムービー)(?:の)?(?:全体|全部)?|全体|全部|すべて|合計|トータル|尺)(?:の?(?:長さ|時間|尺))?(?:を|は|で|が)?"
_ONE = r"(?:(?P<number>\d{1,3})番目?(?:の?(?:クリップ|場面|シーン))?(?:だけ)?(?:を|は|の)?)"
_TIME = r"(?:(?P<minutes>\d{1,2})分)?(?:(?P<seconds>\d{1,4}(?:\.\d{1,2})?)秒)?(?P<half>半)?(?:間)?(?:くらい|ぐらい|ほど)?"
_POLITE = "(?:て|たい)?(?:ください|下さい|ほしい|欲しい|もらえますか|くれますか|お願い(?:します)?|です)?[。!]*"
_CENTER = "(?:真ん中|まんなか|中央|中間|中ほど)(?:あたり|辺り)?"
_HEAD, _TAIL = "(?:最初|冒頭|先頭|始め|はじめ)", "(?:最後|終わり|ラスト|末尾)"
_FIRST = rf"{_HEAD}の?(?:場面|シーン|クリップ|カット)"
_AGAIN = "(?:もう(?:一度|1度|一回|1回))"
_FORMS = [(kind, re.compile(pattern + _POLITE)) for kind, pattern in (
    ("fit", f"(?P<all>{_ALL})?{_TIME}(?:以内|以下)?(?:に|で)(?:収ま(?:るように(?:し|直し)?|らせ)|(?:収め|納め|おさめ|まとめ))"),
    ("fit", f"(?P<all>{_ALL})?{_TIME}(?:以内|以下)に(?:し|短くし|縮め)"),
    ("fit", f"(?P<all>{_ALL}){_TIME}に(?:縮め|ちぢめ|短くし|短縮し)"),
    ("set", f"(?P<all>{_ALL})?{_TIME}に(?:し)"),
    ("stretch", f"(?P<all>{_ALL})?{_TIME}(?:に|まで)(?:伸ばし|延ばし|のばし|長くし)"),
    ("half", f"(?P<all>{_ALL})?(?:長さを)?半分(?:の(?:長さ|時間|尺)|くらい|ぐらい)に(?:し|縮め|短くし)"),
    ("half", f"(?P<all>{_ALL})(?:長さを)?半分に(?:縮め|短くし)"),
    ("shorter", f"(?:(?P<all>{_ALL})|{_ONE})?(?P<more>もっと|もう少し|もうちょっと|少し|ちょっと|かなり|だいぶ|すごく)?(?:だけ)?(?:短く(?:し)?|短めに(?:し)?|縮め)"),
    ("middle", rf"{_ONE}?{_CENTER}の?{_TIME}(?:だけ|のみ)?(?:を|に)?(?:使っ|残し|切り出し|抜き出し|取り出し|し)"),
    ("hole", rf"{_ONE}?{_CENTER}の?{_TIME}(?:だけ|のみ)?(?:を|は)?(?:切り取っ|切っ|カットし|消し|削っ|削除し|取り除い|飛ばし)"),
    ("repeat", rf"(?:(?P<all>{_ALL})|{_ONE})?(?P<times>\d{{1,3}})回(?:分)?(?:だけ)?(?:繰り返し|くり返し|くりかえし|ループ(?:さ?せ|し)|リピート(?:さ?せ|し)|続けて流し|流し|再生し)"),
    ("return", f"{_TAIL}(?:に|は|で)(?:もう(?:一度|1度|一回|1回))?{_FIRST}(?:を|に|へ)(?:もう(?:一度|1度|一回|1回))?(?:入れ|付け|足し|戻し|戻っ|流し|出し)"),
    ("return", rf"{_ONE}(?:{_TAIL}に(?:も)?{_AGAIN}|{_AGAIN}{_TAIL}に)(?:入れ|付け|足し|流し|出し)"),
    ("return", f"{_FIRST}(?:を|に|へ)(?:{_TAIL}に)?(?:も|(?:もう(?:一度|1度|一回|1回)))?(?:(?:入れ|付け|足し)|戻っ(?:て終わ(?:るように(?:し)?|らせ|っ)))"),
)]


@dataclass(frozen=True)
class Length:
    """長さの頼み 1 つ。number はクリップの番号（1 から）、value は秒か、割合か、回数。whole は、全体と書いたか。"""
    kind: str
    value: float = 0
    number: int = 0
    whole: bool = False


def read(text):
    """長さの頼みを返す。そうでなければ None。"""
    text = re.sub(r"\s+|[、,]", "", unicodedata.normalize("NFKC", text[:_LIMIT * 2]))
    if len(text) > _LIMIT:
        return None
    text = re.sub("([一二三四五])(?=回|番)", lambda m: str("一二三四五".index(m[1]) + 1), text)
    for kind, pattern in _FORMS:
        if not (m := pattern.fullmatch(text)):
            continue
        said = m.groupdict()
        number, whole = int(said.get("number") or 0), bool(said.get("all"))
        if "minutes" in said:
            if not said["minutes"] and not said["seconds"] or said["half"] and not said["minutes"]:
                continue
            return Length(kind, int(said["minutes"] or 0) * 60 + float(said["seconds"] or (30 if said["half"] else 0)), number, whole)
        if kind == "shorter":
            if not (said["more"] or whole or number):
                continue  # 「短くして」だけでは、字幕や間の話かもしれない
            value = {"かなり": .5, "だいぶ": .5, "すごく": .5}.get(said["more"], .9 if said["more"] and said["more"] != "もっと" else .75)
            return Length(kind, value, number, whole)
        if kind == "return" and not re.search(f"{_TAIL}|も(?:う|入|付|足)|終わ", text):
            continue
        return Length(kind, .5 if kind == "half" else int(said.get("times") or 0), number, whole)
    return None


def split(text, known=read):
    """known で読める頼みとほかの頼みを並べた文を、書いた順に分ける。並んでいなければ None。"""
    if len(text) > _LIMIT * 2 or known(text):
        return None
    marks = [0, *(m.end() for m in re.finditer("ずに[、,]?|て[、。,\\s]*|[、。,\n]+", text) if m.end() < len(text)), len(text)]
    if not 2 < len(marks) <= 12:
        return None
    spans = sorted(((a, b) for i, a in enumerate(marks) for b in marks[i + 1:]), key=lambda span: span[0] - span[1])
    for a, b in spans[1:]:
        parts = [part for part in (part.strip("、。, \n") for part in (text[:a], text[a:b], text[b:])) if part]
        if len(parts) > 1 and all(part.count("「") == part.count("」") for part in parts) and known(text[a:b].strip("、。, \n")):
            return parts
    return None


def _overlap(movie):
    """クロスフェードで重なって、短くなる秒数。"""
    return sum(min(a.duration / 3, b.duration / 3, b.overlap_ms / 1000) for a, b in zip(movie.clips, movie.clips[1:]) if b.join == "クロスフェード")


def seconds_of(movie):
    """書き出したときの長さ（秒）。「動作を合わせる」で重なる分は、書き出すまで決まらないので引かない。"""
    return sum(clip.duration for clip in movie.clips) - _overlap(movie)


def _to(movie, target, change):
    """重なる分は場面の長さで変わるので、合わせて target 秒になるまで、change に渡す長さを寄せる。"""
    lost = _overlap(movie)
    for _ in range(6):
        result = change(movie, target + lost, lost)
        if abs(_overlap(result) - lost) < .005:
            break
        lost = _overlap(result)
    return result


def _fades(movie, clips):
    """つながっていた場面の間を切っても、切れ目では暗くならないように、フェードを全体の始めと終わりだけに残す。"""
    through = [movie.fades_through(i) for i in range(len(movie.clips))] + [False]
    for i, clip in enumerate(clips):
        before, after = through[i], through[i + 1]
        if not clip.fade or not (before or after):
            continue
        side = "" if before and after else "in" if after else "out"
        on = bool(side) and clip.fade_side in ("", side)
        clips[i] = replace(clip, fade=on, fade_side=side if on else "", fade_through=False)
    return clips


def _shorten(movie, target, lost=0, rows=None):
    """場面の長さを同じ割合で切り、重なる lost 秒も含めて target 秒にする。始まりは変えない。文字だけの黒い画面は、読めるように短くしない。"""
    rows = range(len(movie.clips)) if rows is None else rows
    kept = [i for i in rows if Path(movie.clips[i].path).name == BLACK_NAME]
    rows = [i for i in rows if i not in kept]
    units, i = [], 0
    while i < len(rows):  # 前半と後半に分けた 1 本の動画は、間が抜けないように、まとめて終わりから切る
        pair = rows[i] + 1 in rows and Halves.read(movie, rows[i]) is not None
        units.append(rows[i:i + 1 + pair])
        i += 1 + pair
    brief = [unit for unit in units if sum(movie.clips[i].duration for i in unit) <= _SHORTEST]
    units = [unit for unit in units if unit not in brief]  # もとから短い場面は、そのまま残す
    kept += [i for unit in brief for i in unit]
    if not units:
        raise ValueError(f"これより短くできる場面がありません。{_NOTHING}「2番を消して」のように、場面を減らすことはできます。")
    now, left = sum(movie.clips[i].duration for unit in units for i in unit), target - sum(movie.clips[i].duration for i in kept)
    share = left / now if now else 0
    if any(sum(movie.clips[i].duration for i in unit) * share < _SHORTEST for unit in units):
        low = sum(movie.clips[i].duration for i in kept) + max((_SHORTEST * now / sum(movie.clips[i].duration for i in unit) for unit in units), default=0)
        raise ValueError(f"{target - lost:g} 秒では、短い場面が {_SHORTEST:g} 秒より短くなります。{_NOTHING}"
                         f"{math.ceil((low - lost) * 10 - .001) / 10:.1f} 秒以上にするか、「2番を消して」のように場面を減らしてから送ってください。")
    clips, gone = list(movie.clips), set()
    for unit in units:
        room = sum(movie.clips[i].duration for i in unit) * share
        for i in unit:
            clip = clips[i]
            if room < .05:
                gone.add(i)
                continue
            end = min(clip.end, clip.start + round(room * clip.speed * 1000))
            clips[i] = replace(clip, end=max(end, clip.start + 50))
            room -= clip.duration
    left = [i for i in range(len(clips)) if i not in gone]
    return replace(movie, clips=tuple(_fades(replace(movie, clips=tuple(movie.clips[i] for i in left)), [clips[i] for i in left])))


def _stretch(movie, target, lost=0):
    now = sum(clip.duration for clip in movie.clips)
    slow = now / target
    if any(clip.speed * slow < .5 for clip in movie.clips):
        most = now * min(clip.speed for clip in movie.clips) / .5 - lost
        raise ValueError(f"ゆっくりにして伸ばせるのは、合わせて {most:.1f} 秒までです。{_NOTHING}"
                         "もっと長くするときは、「2回繰り返して」と送るか、「＋ 素材を追加」で場面を足してください。"+_REMAKE)
    return replace(movie, clips=tuple(replace(clip, speed=round(clip.speed * slow, 3)) for clip in movie.clips))


def apply(movie, row, asked):
    """掛けた動画、選んでおくクリップ（0 から）、返事を返す。今までの読み方に任せる頼みなら None。"""
    clips, now = movie.clips, seconds_of(movie)
    if asked.number > len(clips):
        raise ValueError(f"{asked.number}番のクリップはありません。いまは {len(clips)} 番までです。{_NOTHING}")
    at = asked.number - 1 if asked.number else row
    if asked.kind == "set" and len(clips) == 1:
        return None
    if asked.kind == "return":
        if len(clips) < 2:
            raise ValueError(f"場面が 1 つなので、戻る先がありません。{_NOTHING}もう一度流すときは「2回繰り返して」と送ってください。")
        result = replace(movie, clips=(*clips, replace(clips[max(0, asked.number - 1)], join="カット", halves="", fade_through=False)))
        return result, row, f"{f'{asked.number}番' if asked.number else '最初の場面'}を、終わりにもう一度入れました。合わせて {seconds_of(result):.1f} 秒です。"
    if asked.kind == "repeat":
        times = int(asked.value)
        some = clips[at:at + 1] if asked.number else clips
        if not 2 <= times or len(clips) + len(some) * (times - 1) > _MOST:
            raise ValueError(f"繰り返せるのは 2 回から、クリップが合わせて {_MOST} つになるまでです。{_NOTHING}")
        again = (replace(some[0], join="カット", fade_through=False), *some[1:])
        end = at + 1 if asked.number else len(clips)
        result = replace(movie, clips=(*clips[:end], *again * (times - 1), *clips[end:]))
        return result, at, f"{f'{asked.number}番' if asked.number else '全体'}を {times} 回続けて流すようにしました。合わせて {seconds_of(result):.1f} 秒です。"
    if asked.kind in ("middle", "hole"):
        clip = clips[at]
        if asked.value >= clip.duration or asked.value < .05:
            raise ValueError(f"{at+1}番の長さは {clip.duration:.2f} 秒なので、真ん中の {asked.value:g} 秒だけを残せません。{_NOTHING}")
        size = round(asked.value * clip.speed * 1000)
        start = clip.start + (clip.end - clip.start - size) // 2
        if asked.kind == "hole":
            if start - clip.start < 50 or size < 50:
                raise ValueError(f"切り取ったあとに残る所が短すぎます（{at+1}番の長さは {clip.duration:.2f} 秒です）。{_NOTHING}")
            ends = (replace(clip, end=start, halves="", fade=clip.fade and clip.fade_side != "out", fade_side="in" if clip.fade and clip.fade_side != "out" else ""),
                    replace(clip, start=start + size, join="カット", halves="", fade_through=False,
                            fade=clip.fade and clip.fade_side != "in", fade_side="out" if clip.fade and clip.fade_side != "in" else ""))
            return replace(movie, clips=(*clips[:at], *ends, *clips[at + 1:])), at, f"{at+1}番の真ん中の {asked.value:g} 秒を切り取りました。残りは前と後ろの 2 つのクリップになります。"
        if size < 50:
            raise ValueError(f"残す所が短すぎます。{_NOTHING}")
        kept = replace(clip, start=start, end=start + size, halves="", fade_through=False)
        return replace(movie, clips=(*clips[:at], kept, *clips[at + 1:])), at, f"{at+1}番の真ん中の {asked.value:g} 秒だけを残しました。"
    if asked.number:  # 「2番をもっと短くして」
        result = _shorten(movie, clips[at].duration * asked.value, rows=[at])
        return result, at, f"{at+1}番を {clips[at].duration:.1f} 秒から {result.clips[at].duration:.1f} 秒に短くしました。"
    target = now * asked.value if asked.kind in ("half", "shorter") else asked.value
    if target <= 0:
        raise ValueError(f"0 秒にはできません。{_NOTHING}")
    if asked.kind == "fit" and target >= now:
        raise ValueError(f"いまの長さは合わせて {now:.1f} 秒で、もう {target:g} 秒に収まっています。{_NOTHING}")
    if asked.kind == "stretch" and target <= now:
        raise ValueError(f"いまの長さは合わせて {now:.1f} 秒なので、{target:g} 秒には伸ばせません。{_NOTHING}縮めるときは「{target:g}秒に収めて」と送ってください。")
    if target == now:
        return movie, row, ""
    if target > now:
        result = _to(movie, target, _stretch)
        return result, row, f"全体をゆっくりにして、合わせて {now:.1f} 秒から {seconds_of(result):.1f} 秒に伸ばしました。{_REMAKE}"
    result = _to(movie, target, _shorten)
    how = "それぞれの場面の終わりを切って、" if len(clips) > 1 else "終わりを切って、"
    return result, min(row, len(result.clips) - 1), f"{how}合わせて {now:.1f} 秒から {seconds_of(result):.1f} 秒に短くしました。"
