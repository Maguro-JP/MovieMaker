"""「2番から4番まで」「2番以外」「最後の2つ」「1つおきに」のように、まとめて指したクリップを、番号の並びに直す。

番号に直しておくと、消す、色を変える、残すなどの、番号で受ける直しがどれもそのまま使える。
"""
import re
import unicodedata

_LIMIT = 200  # これより長い文は、情景の説明として読む
_SCENE = "(?:の?(?:クリップ|場面|シーン|カット)(?:目)?)"
_N = rf"(\d{{1,3}})(?:番目?|つ目|本目){_SCENE}?"
_LIST = rf"(\d{{1,3}}(?:番目?|つ目|本目){_SCENE}?(?:[と、・]\d{{1,3}}(?:番目?|つ目|本目){_SCENE}?)*)"
_COUNT = r"(\d{1,3}|[二三四五六七八九])"
_FORMS = [(kind, re.compile(pattern)) for kind, pattern in (
    ("between", rf"{_N}(?:から{_N}(?:まで|(?=[をのは]))|[〜~～\-ー]{_N}(?:まで)?)(?:の?(?:全部|すべて|全て))?"),
    ("except", rf"{_LIST}以外(?:の{_SCENE[4:-1]}|の?(?:全部|すべて|全て))?"),
    ("after", rf"{_N}(以降|より(?:後ろ|後|あと))(?:の?(?:クリップ|場面|シーン|カット|全部|すべて|全て))?"),
    ("before", rf"{_N}(より(?:前|手前)|以前)(?:の?(?:クリップ|場面|シーン|カット|全部|すべて|全て))?"),
    ("edge", rf"(最初|先頭|始め|はじめ|最後|末尾|後ろ|うしろ|終わり)の{_COUNT}(?:つ|個|本|クリップ|場面|シーン|カット){_SCENE}?"),
    ("turns", rf"(奇数|偶数)(?:番目?)?{_SCENE}?"),
    ("every", r"(?:(?:クリップ|場面|シーン|カット)(?:を|は|の)?)?(?:1|一|ひと)つ(?:おき|置き|とばし|飛ばし)(?:に|の(?:クリップ|場面|シーン|カット)を?|で)?"),
)]


_LEFT = re.compile(rf"^{_LIST}(?:だけ)?は(?:そのまま(?:で|に(?:して)?)?|変えず(?:に)?|変えないで|除いて|以外)、?(?:全部|全体|すべて|全て|ほか|他|残り)(?:の{_SCENE[4:-1]})?(?:を|は|も)?")
_NEXT = re.compile(rf"次の{_SCENE[4:-1]}(?:を|だけ)")


def _chosen(kind, m, count):
    told = [int(n) for n in re.findall(r"\d+", m.group())]
    if kind == "between":
        low, high = sorted(told[:2])
        return range(low, high + 1), max(told)
    if kind == "except":
        return [n for n in range(1, count + 1) if n not in told], max(told)
    if kind == "after":
        return range(told[0] + (m[2] != "以降"), count + 1), told[0]
    if kind == "before":
        return range(1, told[0] + (m[2] == "以前")), told[0]
    if kind == "edge":
        size = int(m[2]) if m[2].isdigit() else "二三四五六七八九".index(m[2]) + 2
        return (range(1, size + 1) if m[1] in ("最初", "先頭", "始め", "はじめ") else range(max(1, count - size + 1), count + 1)), size
    return range(1 + (kind == "turns" and m[1] == "偶数"), count + 1, 2), 1


def expand(text, count):
    """text のうち、まとめて指した所を番号の並びに直して返す。count はクリップの数。
    「全部」や「そのまま」と並んだ文は、どちらに掛けるかが決まらないので直さない。指した所が無ければ、text のまま返す。"""
    if len(text) > _LIMIT:
        return text
    parts = re.split("(「[^」]*」|『[^』]*』|\"[^\"]*\")", text)
    for i in range(0, len(parts), 2):  # 字幕の文の中は、そのまま残す
        plain = unicodedata.normalize("NFKC", parts[i]).replace(" ", "")
        if _NEXT.search(plain):
            raise ValueError("「次の場面」がどれかが決まりません。「3番を明るくして」のように、番号で送ってください。何も変更していません。")
        if i == 0:  # 「2番はそのままで、全部明るくして」は、2番以外への頼み
            plain = _LEFT.sub(lambda m: m[1] + "以外を", plain)
        for kind, pattern in _FORMS:
            def put(m):
                found, most = _chosen(kind, m, count)
                if most > count:
                    raise ValueError(f"いまのクリップは {count} 番までなので、「{m.group()}」が決まりません。何も変更していません。")
                if not found:
                    raise ValueError(f"「{m.group()}」に当たるクリップがありません（いまは {count} 番までです）。何も変更していません。")
                return "と".join(f"{n}番" for n in found) + ("を" if kind == "every" else "")
            rest = pattern.sub("", plain)
            if rest != plain and not re.search("そのまま|変え(?:ず|な)|元のまま|除い|全部|全体|すべて|全て", rest):
                parts[i] = plain = pattern.sub(put, plain)
    return "".join(parts)
