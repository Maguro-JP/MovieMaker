"""「2番から4番まで」「2番以外」「最後の2つ」「1つおきに」のように、まとめて指したクリップを、番号の並びに直す。

番号に直しておくと、消す、色を変える、残すなどの、番号で受ける直しがどれもそのまま使える。
"""
import re
import unicodedata

_LIMIT = 200  # これより長い文は、情景の説明として読む
_SCENE = "(?:の?(?:クリップ|場面|シーン|カット)(?:目)?)"
_N = rf"(\d{{1,3}})(?:番目?|つ目|本目){_SCENE}?"
_LIST = rf"(\d{{1,3}}(?:番目?|つ目|本目){_SCENE}?(?:[と、・]\d{{1,3}}(?:番目?|つ目|本目){_SCENE}?)*)"
_COUNT = r"(\d{1,3}|[一二三四五六七八九])"
_EVERY = "(?:全部|すべて|全て|全体的に|全体)"
_KINDS = "(?:クリップ|場面|シーン|カット)"
_FORMS = [(kind, re.compile(pattern + rf"(?P<tail>(?P<near>[をはもがの])?{_EVERY}(?P<far>[をはのも])?)?")) for kind, pattern in (
    ("between", rf"{_N}(?:から{_N}(?:まで|(?=[をのは]))|[〜~～\-ー]{_N}(?:まで)?)"),
    ("between", rf"(?<!\d)(\d{{1,3}})[〜~～\-]{_N}(?:まで)?"),
    ("after", rf"{_N}から(?:最後|終わり|ラスト)まで"),
    ("except", rf"{_LIST}以外(?:の{_KINDS})?"),
    ("after", rf"{_N}(以降|より(?:後ろ|後|あと))(?:の?{_KINDS})?"),
    ("before", rf"{_N}(より(?:前|手前)|以前)(?:の?{_KINDS})?"),
    ("back", rf"(?:最後|後ろ|うしろ|終わり|末尾)から{_COUNT}(?:番目?|つ目|本目){_SCENE}?"),
    ("edge", rf"(最初|先頭|始め|はじめ|最後|末尾|後ろ|うしろ|終わり)の{_COUNT}(?:つ|個|本|クリップ|場面|シーン|カット)(?!目){_SCENE}?"),
    ("turns", rf"(奇数|偶数)(?:番目?)?{_SCENE}?"),
    ("every", rf"(?:{_KINDS}(?:を|は|の)?)?{_COUNT}つ(?:おき|置き|とばし|飛ばし)(?:に|の{_KINDS}を?|で)?"),
)]
_LEFT = re.compile(rf"^{_LIST}(?:だけ)?は(?:そのまま(?:で|に(?:して)?)?|変えず(?:に)?|変えないで|除いて)、?(?:{_EVERY}|ほか|他|残り)(?:の{_KINDS})?(?:を|は|も)?")
# 文の終わりで、まとめて指した中から除く番号（2番から4番を明るくして、3番はそのままで）
_SPARED = re.compile(rf"[、。,]?{_LIST}(?:だけ)?(?:は|を)(?:[^、。,]{{0,12}}しないで|そのまま(?:で|に(?:して)?)?|変えないで|除いて)(?:ください|下さい|ね)?[。!]*$")
_REST = re.compile(rf"(?:それ以外|その他|残り|残った(?:の|{_KINDS}|やつ)|ほか|他)(?:の{_KINDS})?(?:を|は|も)(?:{_EVERY}(?:を|は)?)?")
_NEXT = re.compile(rf"次の{_KINDS}(?:を|だけ)")


def _number(word):
    return int(word) if word.isdigit() else "一二三四五六七八九".index(word) + 1


def _chosen(kind, m, count):
    said = m.string[m.start():m.start("tail") if m["tail"] else m.end()]
    told = [int(n) for n in re.findall(r"\d+", said)]
    if kind == "between":
        low, high = sorted(told[:2])
        return range(low, high + 1), high
    if kind == "except":
        return [n for n in range(1, count + 1) if n not in told], max(told)
    if kind == "after":
        return range(told[0] + ("より" in said), count + 1), told[0]
    if kind == "before":
        return range(1, told[0] + ("以前" in said)), told[0]
    if kind == "back":
        return range(count - _number(m[1]) + 1, count - _number(m[1]) + 2), _number(m[1])
    if kind == "edge":
        size = _number(m[2])
        return (range(1, size + 1) if m[1] in ("最初", "先頭", "始め", "はじめ") else range(max(1, count - size + 1), count + 1)), size
    return range(1 + (kind == "turns" and m[1] == "偶数"), count + 1, 2 if kind == "turns" else _number(m[1]) + 1), 1


def expand(text, count):
    """text のうち、まとめて指した所を番号の並びに直して返す。count はクリップの数。
    「全部」や「そのまま」と並んだ文は、どちらに掛けるかが決まらないので直さない。指した所が無ければ、text のまま返す。"""
    if len(text) > _LIMIT:
        return text
    parts = re.split("(「[^」]*」|『[^』]*』|\"[^\"]*\")", text)
    spared = set()
    for i in range(0, len(parts), 2):  # 字幕の文の中は、そのまま残す
        plain = unicodedata.normalize("NFKC", parts[i]).replace(" ", "")
        was = plain
        plain = re.sub("ひとつ|ふたつ", lambda m: "2つ" if m.group() == "ふたつ" else "1つ", plain)
        if _NEXT.search(plain):
            raise ValueError("「次の場面」がどれかが決まりません。「3番を明るくして」のように、番号で送ってください。何も変更していません。")
        if i == 0:  # 「2番はそのままで、全部明るくして」は、2番以外への頼み
            plain = _LEFT.sub(lambda m: m[1] + "以外を", plain)
        if len(parts) == 1 and (m := _SPARED.search(plain)) and any(pattern.search(plain[:m.start()]) for _, pattern in _FORMS):
            spared, plain = {int(n) for n in re.findall(r"\d+", m[1])}, plain[:m.start()]
        for kind, pattern in _FORMS:
            def put(m):
                found, most = _chosen(kind, m, count)
                found = [n for n in found if n not in spared]
                name = m.string[m.start():m.start("tail") if m["tail"] else m.end()]
                if most > count:
                    raise ValueError(f"いまのクリップは {count} 番までなので、「{name}」が決まりません。何も変更していません。")
                if not found:
                    raise ValueError(f"「{name}」に当たるクリップがありません（いまは {count} 番までです）。何も変更していません。")
                return "と".join(f"{n}番" for n in found) + (m["far"] or m["near"] or "を" if m["tail"] else "を" if kind == "every" else "")
            rest = pattern.sub("", plain)
            if rest != plain and not re.search(f"そのまま|変え(?:ず|な)|元のまま|除い|{_EVERY}", rest):
                plain = pattern.sub(put, plain)
        if (m := _REST.search(plain)) and (named := {int(n) for n in re.findall(r"(\d{1,3})番", plain[:m.start()])}):
            left = [n for n in range(1, count + 1) if n not in named]
            if not left:
                raise ValueError("残りのクリップがありません。何も変更していません。")
            plain = plain[:m.start()] + "と".join(f"{n}番" for n in left) + "を" + plain[m.end():]
        if plain != was:
            parts[i] = plain
    return "".join(parts)
