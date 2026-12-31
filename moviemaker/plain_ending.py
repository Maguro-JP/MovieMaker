"""「料理人が野菜を切って」を「料理人が野菜を切る」にする。

場面に分けた文は「て」で終わることが多く、そのまま訳すと The cook cut the vegetables（切り終えた）になる。
生成モデルには、済んだことではなく、いま起きていることとして伝える。"""
import re

# 「って」と「んで」は、元の形が 3 通りある。多い形（る、む）でない語を並べる
_U = "笑|買|使|歌|会|合|洗|拾|戦|言|追|誓|願|祈|舞|吸|払|習|扱|救|狙|襲|争|競|迷|酔|縫|飼|思|向か|漂|味わ|手伝|振る舞|出会|出合|見失|失|奪|覆|揃|従|伴|違|貰|もら|しま|向き合|笑い合|抱き合|見つめ合|助け合|話し合|似合|這|は(?=い)"
_TU = "持|待|立|打|勝|撃|経|放|保|育|発|絶|断|建|満|旅立|飛び立|目立|泡立|逆立"
_BU = "飛|跳|遊|選|運|並|転|呼|喜|叫|結|浮か|学|及|滅|尊|ころ|とびまわ"
_ONE_SURU = "愛|恋|接|熱|達|関|発|属|決|制|察|訳|略|適|面|対|損|課|託|脱|帰"


def _verb(text):
    """て・で で終わる text の、言い切りの形。決められないときは None。"""
    if found := re.search("(て|で)(き|来)て$", text):
        return text[:found.start(2)] + ("くる" if found[2] == "き" else "来る")
    if re.search("[てで]いって$", text):
        return text[:-2] + "く"
    if re.search("[行い]って$", text) and re.search("(?:行|(?:^|[にへ])い)って$", text):
        return text[:-2] + "く"
    if text.endswith("って"):
        stem = text[:-2]
        return stem + ("う" if re.search(f"(?:{_U})$", stem) else "つ" if re.search(f"(?:{_TU})$", stem) else "る")
    if text.endswith("んで"):
        stem = text[:-2]
        if not re.search("[一-龥かこすぶりたふつ]$", stem):
            return None
        return stem + ("ぬ" if stem.endswith("死") else "ぶ" if re.search(f"(?:{_BU})$", stem) else "む")
    if re.search("[^ぁ-んァ-ヶー、。]いで$|(?:さわ|しゃ|騒|泳|急|脱|漕|こ|ぬ|注|そそ|稼|防|仰)いで$", text):
        return text[:-2] + "ぐ"
    if not text.endswith("て") or re.search("(?:く|に|と|も|っ|ん)て$", text):
        return None
    if re.search("(?:が|は|も|に|で|と|て)いて$", text):  # 猫がいて
        return text[:-1] + "る"
    if text.endswith("いて"):
        return text[:-2] + ("いる" if re.search("(?:用|率|強|報|老)いて$", text) else "く")
    if text.endswith("して"):
        stem = text[:-2]
        if re.search("[ァ-ヶーをとにくA-Za-z]$|[一-龥々]{2}$", stem) or re.search(f"(?:^|[^一-龥])(?:{_ONE_SURU})$", stem) or re.search("(?:びっくり|ゆっくり|うとうと|にっこり|はっと|[ぁ-ん]{2}[りっ]?[ぁ-ん]?り)$", stem):
            return stem + "する"
        return stem + "す"
    return text[:-1] + "る"


def now(text):
    """だれが動くかの書いてある文（が、は のある文）が て・で で終わるときだけ、言い切りの形にする。"""
    if not re.search("[がはも]", text) or not re.search("[てで]$", text) or re.search("(?:だけ|みんな|全員|人|ながら|まで|そこ|ここ)で$", text):
        return text
    return _verb(text) or text


_LOOK = re.compile("(?<![^、。\n])([^、。\n]{1,40}[がは][^、。\n]{1,60}[てで])(?=(?:、[^、。\nがをは]{0,20}[^ぁ-ん、。\n])+(?:[。\n]|$))")


def before_a_look(text):
    """「子供が走って、夕方の公園」の「て」を言い切りにする。続くのが雰囲気や場所の名前だけなら、2 つめの動きは無い。

    「て」のままだと、つながった 1 つの文と読まれ、played high school や feel young のような、無い動きができる。"""
    return text if len(text) > 2000 else _LOOK.sub(lambda found: now(found[1]), text)
