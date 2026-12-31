"""場面に省かれた相手（猫と出会う。一緒に遊ぶ）を足す。場面は別々に作るので、書かないと、相手が映らない。"""
import re

from . import scene_split

_WHO = re.compile("^([^、。をがは]{1,16})([がは])(?=[^、。])")
_NAMED = re.compile("(?:^|[をにでへ、])([^、。をがはにでへと]{1,14})(?:(?:と|に)(?:出会|知り合|会[いうっ]|再会|話しかけ|ぶつか|(?:友達|仲良し|仲間|恋人)にな)|を(?:見つけ|拾|助け|捕まえ|追いかけ|追う|飼|抱|探|連れ|なで|撫で))")
_OTHERS = re.compile("(?:泥棒|賊|鬼|蝶|魚|虫|友達|恋人|[官士師員手]|ママ|パパ)$")
_WITH = re.compile("一緒に")
_OBJECT = re.compile("(?:追いかけ(?!っこ)|捕まえ|連れて|連れ帰|助け(?:る|て|た|出|起)|抱きしめ|抱っこ|抱き上げ|抱きかかえ|撫で(?!られ)|(?<!みん)なで(?!られ)|追い詰め|(?<=[にへ])放[すし]|探[すし])(?!られ|合)")
_PART_FROM = re.compile("別れ(?:る|て|た|を告げ)|再会(?:する|し)|仲良く(?:なる|なって)")
_NIGHT = re.compile("^(明け方|早朝|朝|昼|夕暮れ|夕方|真夜中|深夜|夜)(?:になり|になって)、?(?=.)")
_EACH_HOLDS = re.compile("([^、。がは]{1,10})は([^、。をがは]{1,10})を、([^、。がは]{1,10}は[^、。をがは]{1,10}を)([^、。をがはにで]{1,5}[てで])(?=[^、。]{2})")
_EACH_GOES = re.compile("([^、。がは]{1,10})は([^、。をがは]{1,10}[へに][^、。をがは]{1,10}に)、([^、。がは]{1,10}は[^、。をがは]{1,10}[へに][^、。をがは]{1,10}に)(行|出かけ|向か)([^、。]{0,6})")
_EACH_DOES = re.compile("([^、。がは]{1,10}は[^、。をがは]{1,10}を)、([^、。がは]{1,10}は[^、。をがは]{1,10}を)([^、。をがはにで]{0,6}(?:する|べる|[くすつむぶ]))(?=$|[。\\n])")
_ROW = dict(zip("くすつむぶ", "きしちみび"))
_HANDS = re.compile("(?:手)?渡[すし]|あげる|プレゼントする|差し出|(?:呪い|魔法|毛布|布団|ブランケット|上着|コート|マフラー|タオル)をかけ|をくれ(?=る|た)")
_GOES = {"行": "行く", "出かけ": "出かける", "向か": "向かう"}


def _alive(word):
    return bool(scene_split._ALIVE.search(word) or _OTHERS.search(word))


def spell_out(text):
    """「少年は剣を、少女は杖を持って」「おじいさんは山へ芝刈りに、おばあさんは川へ洗濯に行く」の、省かれた動詞を書く。"""
    text = _EACH_DOES.sub(lambda found: f"{found[1]}{re.sub('する$', 'し', found[3]) if found[3].endswith('する') else found[3][:-1] + _ROW.get(found[3][-1], '')}、{found[2]}{found[3]}", text)
    text = _EACH_HOLDS.sub(r"\1は\2を\4、\3\4", text)
    return _EACH_GOES.sub(lambda found: f"{found[1]}は{found[2]}{_GOES[found[4]]}。{found[3]}{_GOES[found[4]]}", text)


def add(events):
    """主語を足し終えた出来事の並びに、前の出来事で一緒にいた相手を足す。"""
    told, last, partner, named = [], "", "", False
    thing = ""  # 追いかける物は、人や動物に限らない（ボールを見つける。追いかける）
    for event in events:
        if not (found := _WHO.match(event)):
            told.append(event)
            continue
        who = re.sub("^.+で(?=.)", "", found[1])
        if not _alive(who) and not scene_split._EVERYONE.search(who) or "と" in who:
            told.append(event)
            continue
        if last and who != last:
            partner, named, thing = last, False, ""
        last = who
        said = event[found.end():]
        other = _NAMED.search(said)
        if other and _alive(other[1]):
            partner, named, thing = other[1], True, ""
        elif other:
            thing = other[1]
        elif thing or partner and partner != who:
            if partner and (night := _NIGHT.match(said)) and _PART_FROM.search(said):
                said = f"{night[1]}に{said[night.end():]}"  # 夜になり別れる
                event = f"{found[0]}{said}"
            head = event[:len(event) - len(said)]
            if partner and (hands := _HANDS.search(said)) and ("を" in said[:hands.end()]) and "に" not in said[:hands.start()]:
                said = re.sub("をくれ(る|た)$", lambda kind: "を渡" + ("す" if kind[1] == "る" else "した"), said)
                event = f"{head}{partner}に{said}"  # 孫が来る。おばあちゃんがマフラーを渡す
                said = event[len(head):]
            if thing and (inside := re.match("(?:その)?中(?=[にへ]入)", said)):
                event = f"{head}{thing}の{said[inside.end() - 1:]}"  # 沈没船を見つける。中に入る
                said = event[len(head):]
            if partner and (together := _WITH.search(said)) and "と" not in said[:together.start()] and (named or not scene_split._EVERYONE.search(who)):
                event = f"{head}{said[:together.start()]}{partner}と{said[together.start():]}"
                said = event[len(head):]
            if partner and not scene_split._HUMAN.search(partner) and (back := re.match("(?:その)?(?=背中に(?:乗|また|飛び乗))", said)):
                event = f"{head}{partner}の{said[back.end():]}"  # ドラゴンと仲良くなって、背中に乗る
                said = event[len(head):]
            if (verb := _OBJECT.search(said)) and "を" not in said[:verb.start()]:
                event = f"{head}{said[:verb.start()]}{thing or partner}を{said[verb.start():]}"
            elif partner and (verb := _PART_FROM.search(said)) and "と" not in said[:verb.start()]:
                event = f"{head}{said[:verb.start()]}{partner}と{said[verb.start():]}"
        told.append(event)
    return told
