"""長い動画の場面に、前の場面で書かれた人や動物の見た目を書き足す。

場面は別々に作るので、「赤いドレスの女性が海辺を歩く。女性が貝殻を拾う」の 2 つ目に見た目を書かないと、別の服の別の人が映る。
どちらの人のことか決められない文では、足さない。
"""
import re

_COLOR = ("真っ[赤白黒青]な|(?:白|黒|赤|青|黄色|茶色)い|(?:銀|金|緑|紫|茶|桃|灰|水|虹|オレンジ|ピンク|グレー|ベージュ|紺)色?の|白黒の|三毛の|若い|年老いた|幼い|太った|痩せた|やせた"
          "|(?:小さ|大き|巨大)な|(?:背|体)の(?:高い|低い|大きな|小さな|大きい|小さい)|(?:ふわふわ|もふもふ)の|魔法使いの")
# 物の様子（真っ赤な、花柄の、大きな）。動きの語（歩く、舞う）は含めない。含めると、していたことまで次の場面に付く
_HOW = r"(?:(?:真っ[赤白黒青]な|大きな|小さな|ふわふわの|ボロボロの|ぼろぼろの|きれいな|[一-龥ァ-ヶー]{1,6}(?:しい|い|な|(?:色|柄|模様|製|付き|つき|入り)の)?))"
_WORN = rf"{_HOW}{{1,3}}を(?:着て?いる|着た|まとった|身につけた|かぶった|かぶっている|被った|被っている|かけた|かけている|つけた|つけている|履いた|履いている|はいた|巻いた|巻いている|背負った|背負っている)"
_THING = ("髪|目|瞳|毛|毛並み|ひげ|髭|耳|羽|翼|角|鱗|たてがみ|肌|コート|ドレス|服|洋服|帽子|スーツ|着物|浴衣|制服|マフラー|眼鏡|メガネ|サングラス|ワンピース|シャツ|Tシャツ|セーター|パーカー|ジャケット|スカート|マント|鎧|甲冑|ローブ|白衣"
          "|リボン|スカーフ|首輪|仮面|ヘルメット|レインコート|袴|ポニーテール|ツインテール|三つ編み|ショートカット|ロングヘア")
_OF = rf"(?:{_HOW}{{0,2}}(?:{_THING})|[黒金銀白茶赤青長短]髪|スーツ姿|着物姿|浴衣姿|制服姿|ドレス姿)(?:の|で、?)"
WORDS = rf"(?:(?:{_WORN}|{_OF}|{_COLOR})){{1,4}}"
_LOOK = re.compile(rf"{WORDS}$")
# 同じ並びの名前は、同じ相手の言い方。「白い子猫」のあとの「猫」は、その子猫を指す
_NAMES = (("女性", "女の人", "女"), ("男性", "男の人", "男"), ("少女", "女の子"), ("少年", "男の子"), ("青年", "若者"), ("老人", "おじいさん"), ("老婆", "おばあさん"),
          ("子猫", "仔猫", "猫", "ネコ"), ("子犬", "仔犬", "犬"), ("馬",), ("熊", "クマ"), ("狼",), ("狐", "キツネ"), ("うさぎ", "ウサギ"), ("鳥", "小鳥"), ("虎",), ("ライオン",), ("ドラゴン", "竜", "龍"),
          ("ロボット",), ("騎士",), ("侍",), ("剣士",), ("兵士",), ("戦士",), ("忍者",), ("魔女",), ("魔法使い",), ("姫", "お姫様"), ("王子", "王子様"), ("花嫁",), ("妖精",), ("怪獣",), ("赤ちゃん",),
          ("スポーツカー", "車"), ("バス",), ("バイク",), ("自転車",), ("電車",), ("船",), ("気球",), ("風船",))
_WHICH = {name: names[0] for names in _NAMES for name in names}
_ANY = "|".join(sorted(_WHICH, key=len, reverse=True))
_NAMED = re.compile(rf"(?:{_ANY})(?=[がはをにともへで、]|の(?!子|人)|$)")
_BARE = re.compile(rf"(?:^|(?<=[、。でにとがはをへも]))(?:その|この)?({_ANY})(?=[がはをにともへ、]|の(?!子|人)|$)")
_MANY = re.compile(rf"(?:もう(?:一人|1人|一匹|1匹|一頭|一台)|別|他|ほか|(?:[二三四五六七八九十数]|[2-9２-９]|大勢|たくさん|何)(?:人|匹|頭|羽|台|体)?)の?[^、。がはを]{{0,8}}?({_ANY})|({_ANY})(?:たち|達|同士|の群れ)")
_CHANGES = re.compile("変身|着替え|着がえ|脱[いぐ]|染め|姿を変え|に変わる|に変わって|生まれ変わ|大人にな|年後")


_PUT_ON = "着|まと|身につけ|かぶ|被|かけ|つけ|履い|はい|巻い|背負"
_SAID = rf"(?:(?:{_HOW}{{1,3}}を(?:{_PUT_ON})っ?て(?:いて|おり|いる|います)?|{_HOW}{{0,2}}(?:{_THING})(?:で|です|だ)?)[、]?)"
# 「少女は青い髪で、白い服を着ている。」見た目だけを言う文。出来事ではないので、場面にしない
_INTRODUCED = re.compile(rf"(?:^|(?<=[。\n]))\s?({_ANY})[はが]、?({_SAID}{{1,4}})(?:[。\n]+)")


_NAME = "[ァ-ヶー]{2,8}|[ぁ-んー]{2,4}|[一-龥]{1,3}(?:太郎|次郎|子|美|郎|之|斗|菜|香|奈)"
_SOMEONE = rf"[^、。\nをがはに]{{0,20}}?(?:{_ANY}|[一-龥]{{0,2}}(?:人|子|生|者|師|員|家|王|士|手)|キツネ|タヌキ|パンダ|ペンギン|クマ)"
_HERO = re.compile(rf"(?:^|(?<=[。\n]))\s?(?:主人公|主役)[はが]、?((?:[^、。\nがは]{{1,14}}を[^、。\nをがは]{{1,8}}[たる])?{_SOMEONE})(?:(?:の|、)(?!{_ANY})({_NAME}|[一-龥]{{2,4}}))?(?:です|だ|である)?[。\n]+")
_CALLED = re.compile(rf"(?:^|(?<=[。、\n]))({_NAME}|[一-龥]{{1,4}})(?:という|って)(?:名前の|名の)?({_SOMEONE})(?=[がはをにともへの、。])")

_PET = re.compile(rf"([^、。\nをがはに]{{0,20}}?(?:猫|ネコ|犬|イヌ|鳥|馬|熊|クマ|うさぎ|ウサギ|兎|虎|狐|キツネ|狼|ハムスター|パンダ|ペンギン|ライオン))の(シロ|クロ|タマ|ポチ|ハチ|モモ|ミケ|トラ|チビ|コロ|レオ|ソラ)(?=[がはと])")


def call(text):
    """「主人公は黒猫のクロ。」「クロという黒猫が」の名前と「主人公」を、何なのかが分かる言い方（黒猫）に替える。

    生成モデルは、名前だけでは何を描くのかを決められない。英訳でも、クロは clo のような無い語になる。"""
    if len(text) > 4000:
        return text
    used = set()
    for _ in range(4):  # 名前の付いた人や動物が、何人かいることもある
        told, who = _called(text)
        if told == text or who in used:  # クロという猫とシロという猫。どちらも「猫」にすると、見分けられなくなる
            break
        used.add(who)
        text = told
    return re.sub(f"({_ANY})と、", r"\1と", text)  # 猫と、犬が遊ぶ。一緒にいるので、分けない


def _called(text):
    """名前を 1 つ替えた文と、替えた先の言い方。替える所が無ければ、書かれたままの文を返す。"""
    if found := _HERO.search(text):
        who, name = found[1], found[2]
        rest = text[:found.start()] + text[found.end():]
        if not rest.strip("。\n 　"):
            return text, ""
    elif found := _CALLED.search(text) or _PET.search(text):
        who, name = (found[1], found[2]) if found.re is _PET else (found[2], found[1])
        rest = text[:found.start()] + who + text[found.end():]
    else:
        return text, ""
    start = r"(?:^|(?<=[^ァ-ヶー一-龥])|(?<=[。、\n]))"
    names = "|".join(re.escape(one) for one in ("主人公", name) if one)
    end = r"(?:ちゃん|くん|君|さん)?(?=[がはをにともへで、。]|の(?!子)|$)"
    told = re.sub(rf"{start}(?:{names}){end}", lambda _: who, rest)
    if told == rest and found.re is _HERO:  # 主人公は少年。朝起きる
        if re.match(r"\s?[^。\nがは]{2,}(?:。|\n|$)", rest):
            return f"{who}が{rest.lstrip()}", who
        for kind in (f"(?:{_ANY})$", "[一-龥ァ-ヶー]{2,}$"):  # 主人公は赤い帽子の少年。少年が森を歩く
            if (last := re.search(kind, who)) and (first := re.search(rf"(?:^|(?<=[、。\nでにとがはをへも]))(?:その|この)?{last[0]}(?=[がはをにともへ、])", rest)):
                return rest[:first.start()] + who + rest[first.end():], who
        return text, ""
    return told, who


def settle(text):
    """見た目だけを言う文を外し、そのあとで初めて出てくる所の名前に付ける。付ける所が無ければ、書かれたまま返す。"""
    def looks(said):
        said = re.sub(rf"を({_PUT_ON})(っ?)て(?:いて|おり|いる|います)?、?", lambda found: f"を{found[1]}{found[2]}た", said)
        return re.sub(rf"({_THING})(?:で|です|だ)?(?:、|$|(?=[^のをぁ-ん]))", r"\1の", said)
    while len(text) < 4000 and (found := _INTRODUCED.search(text)):  # とても長い文では、画面を待たせないために読まない
        words = looks(found[2])
        rest = text[found.end():]
        first = re.search(rf"(?:^|(?<=[、。\nでにとがはをへも]))(?:その|この)?{found[1]}(?=[がはをにともへ、])", rest)
        if not _LOOK.match(words):
            return text
        if not first and re.match(r"\s?[^。\nがは]{2,}(?:。|\n|$)", rest):  # 女性は赤いドレスを着ている。海辺を歩く
            text = f"{text[:found.start()]}{words}{found[1]}が{rest.lstrip()}"
            continue
        if not first:
            return text
        text = text[:found.start()] + rest[:first.start()] + words + found[1] + rest[first.end():]
    return text


def _described(event):
    """event に書かれた、見た目の付いた相手。(名前の種類, 見た目と名前) の並び。"""
    for found in _NAMED.finditer(event):
        start = max(found.start() - 60, *(event.rfind(mark, 0, found.start()) + 1 for mark in "、。"), 0)
        before = event[start:found.start()]
        for at in range(len(before)):  # 「夜の海辺を歩く赤い帽子の」から、見た目の所だけを取る
            if (at == 0 or not re.match("[ァ-ヶー]", before[at]) or not re.match("[ァ-ヶー]", before[at - 1])) and _LOOK.match(before, at):
                yield _WHICH[found[0]], before[at:] + found[0]
                break


def carry(events):
    """見た目の書かれていない相手に、前の出来事で書かれた見た目を足す。"""
    text = "。".join(events)
    many = {_WHICH[found[1] or found[2]] for found in _MANY.finditer(text)}
    looks = {}
    for event in events:
        for which, look in _described(event):
            looks.setdefault(which, set()).add(look)
    sure = {which for which, said in looks.items() if len(said) == 1 and which not in many}
    if not sure:
        return list(events)
    told, known = [], {}
    for event in events:
        here = dict(_described(event))
        used = set()

        def dressed(found):
            which = _WHICH[found[1]]
            if which not in known or which in here or which in used:
                return found[0]
            used.add(which)
            return known[which]
        told.append(_BARE.sub(dressed, event) if known else event)
        known.update((which, look) for which, look in here.items() if which in sure)
        if _CHANGES.search(event):
            known.clear()  # 変身や着替えのあとは、前の見た目を足さない
    return told
