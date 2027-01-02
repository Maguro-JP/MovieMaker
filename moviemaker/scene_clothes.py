"""いくつかの場面に出る人の服が書かれていないとき、どの場面にも同じ服を書き足す。

場面は別々に描くので、服が書かれていないと、場面が替わるたびに、同じ人が別の服になり、別の人に見える。
画面に出す場面の文は変えず、生成モデルに渡す文だけに足す。決められないときは、足さない。
"""
import re

from .scene_look import _MANY, _NAMED, _THING, _WHICH, _described

_DRESSES = ("白いワンピース", "赤いワンピース", "青いワンピース", "黄色いワンピース")
_SHIRTS = ("赤いシャツ", "青いシャツ", "黄色いシャツ", "緑のシャツ")
_JACKETS = ("青いシャツ", "黒いジャケット", "茶色いジャケット", "白いシャツ")
_COATS = ("赤いコート", "青いコート", "黄色いコート", "緑のコート")
_CLOTHES = {"少女": _DRESSES, "女性": ("赤いワンピース", "白いシャツ", "青いワンピース", "緑のセーター"), "少年": _SHIRTS, "男性": _JACKETS, "青年": _JACKETS,
            "老人": ("茶色いセーター", "青いシャツ", "緑のセーター", "黒いジャケット"), "老婆": ("赤いセーター", "青いセーター", "緑のセーター", "黄色いセーター")}
_ENGLISH = {"girl": ("white dress", "red dress", "blue dress", "yellow dress"), "woman": ("red dress", "white shirt", "blue dress", "green sweater"),
            "boy": ("red shirt", "blue shirt", "yellow shirt", "green shirt"), "man": ("blue shirt", "black jacket", "brown jacket", "white shirt")}
_ENGLISH_COATS = ("red coat", "blue coat", "yellow coat", "green coat")
_COLD = re.compile(r"雪(?!だるま|見)|吹雪|真冬|冬の|\b(?:snow\w*|blizzard|winter)\b", re.IGNORECASE)
_BODY = ("髪", "目", "瞳", "毛", "毛並み", "ひげ", "髭", "耳", "羽", "翼", "角", "鱗", "たてがみ", "肌", "ポニーテール", "ツインテール", "三つ編み", "ショートカット", "ロングヘア")
# 服が書かれている文、服を着ていない場面、いまの服が合わない時代や仕事、姿の変わる話では足さない
_NOT = re.compile("|".join(name for name in _THING.split("|") if name not in _BODY) +
                  r"|着て|着た|まとっ|姿の|姿で|履い|かぶっ|ジャージ|ユニフォーム|鎧|甲冑|白衣|エプロン|パジャマ|水着|ビキニ|裸|上半身|ふんどし"
                  "|泳|海水浴|プール|風呂|温泉|銭湯|シャワー|サウナ|サーフィン|ダイビング|スキー|スノーボード|剣道|柔道|相撲|空手|バレエ|結婚|葬"
                  "|江戸|戦国|平安|明治|大正|時代|中世|古代|原始|宇宙|魔法|王国|異世界|変身|着替え|着がえ|脱[いぐ]|年後|大人にな|成長"
                  r"|\b(?:wear\w*|dressed|dress\w*|shirts?|coats?|jackets?|suits?|uniforms?|kimono|skirts?|sweaters?|hood\w*|hats?|robes?|armou?r|naked|nude|swim\w*|bath\w*|shower\w*"
                  r"|bikini|medieval|ancient|astronaut|knight|wedding|bride|transforms?|years later|grows? up)\b", re.IGNORECASE)
_ROLE = re.compile("(?:[士員手者師官医生長家人]の|[一-龥ァ-ヶー])$")  # 消防士の男性、魔法少女。仕事や役の服がある
_ENGLISH_PERSON = re.compile(r"\b(a|the)( (?:young|old|little|small|happy|sad|lonely|tall))? (girl|woman|boy|man)\b(?! (?:in|with) )", re.IGNORECASE)
_ENGLISH_MANY = re.compile(r"\b(?:another|other|second|two|three|several|many|both)\b(?: \w+)? (?:girl|woman|boy|man|men|women|boys|girls)\b|\b(?:girls|women|boys|men|twins)\b", re.IGNORECASE)


def chosen(events, seed):
    """書き足す服。人の言い方（女性、girl）ごとの、服の名前。足さないときは空。"""
    text = "。".join(events)
    if len(text) > 4000 or len(set(events)) < 2 or _NOT.search(text):
        return {}
    cold = _COLD.search(text)
    if re.search("[ぁ-んァ-ヶ一-龥]", text):
        many = {_WHICH[found[1] or found[2]] for found in _MANY.finditer(text)}
        many |= {_WHICH[found[0]] for event in events for found in _NAMED.finditer(event) if _ROLE.search(event[:found.start()])}
        looks = {look for event in events for look in _described(event)}
        many |= {which for which, _ in looks if sum(which == one for one, _ in looks) > 1}  # 若い女性と、年老いた女性
        people = [{_WHICH[found[0]] for found in _people(event)} for event in events]
        clothes, coats = _CLOTHES, _COATS
    else:
        clothes = _ENGLISH
        many = set(clothes) if _ENGLISH_MANY.search(text) else set()
        people = [{found[3].lower() for found in _ENGLISH_PERSON.finditer(event)} for event in events]
        coats = _ENGLISH_COATS
    worn = {}
    for which, kinds in clothes.items():
        if which not in many and sum(which in here for here in people) > 1:
            kinds = coats if cold else kinds
            # 2 人目からは、前の人と違う服にする
            worn[which] = next(one for one in (kinds[(seed + step) % len(kinds)] for step in range(len(kinds))) if one not in worn.values())
    return worn


def _people(event):
    """event の中の、服を足してよい人の呼び名。"""
    return (found for found in _NAMED.finditer(event) if _WHICH[found[0]] in _CLOTHES and not _ROLE.search(event[:found.start()]))


def dress(event, worn):
    """event の人に、worn の服を書き足す。1 人に 1 回だけ。"""
    used = set()

    def english(found):
        which = found[3].lower()
        if which not in worn or which in used:
            return found[0]
        used.add(which)
        return f"{found[0]} in a {worn[which]}"
    if not worn:
        return event
    if not re.search("[ぁ-んァ-ヶ一-龥]", event):
        return _ENGLISH_PERSON.sub(english, event)
    told, end, looks = "", 0, dict(_described(event))
    for found in _people(event):
        which = _WHICH[found[0]]
        if which in worn and which not in used:
            used.add(which)
            # 若い女性は「赤いワンピースの若い女性」にする。「若い赤いワンピースの女性」は、若いのが服のことになる
            start = found.end() - len(looks.get(which, found[0]))
            told += f"{event[end:start]}{worn[which]}の"
            end = start
    return told + event[end:]
