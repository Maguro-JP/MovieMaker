"""長い動画の場面に、前の場面から続いている場所を書き足す。

場面は別々に作るので、「少女が森を歩く。逃げ出す」の 2 つ目に場所を書かないと、関係の無い所が映る。
移ったと読める文では、前の場所を足さない。間違った場所を足すくらいなら、書かれたままにする。
"""
import re

_TIMES = "明け方|夜明け|早朝|朝|昼間|昼|夕暮れ|夕方|真夜中|深夜|夜"
_SPOTS = (r"森林|森|林|ジャングル|砂漠|草原|花畑|野原|雪原|荒野|高原|牧場|畑|田んぼ|山|山頂|頂上|谷|丘|崖|洞窟|洞穴|滝|川|川辺|河原|湖|湖畔|池|海|海辺|海岸|海底|海中|水中|砂浜|浜辺|ビーチ|港|島"
          r"|街|街角|町|町並み|街並み|都市|都会|村|通り|大通り|裏通り|路地|路地裏|商店街|交差点|道|道路|夜道|山道|並木道|歩道|橋|広場|公園|庭|庭園|遊園地|動物園|水族館|駐車場|戦場|市場|球場|競技場|スタジアム|会場|劇場|舞台|ステージ"
          r"|駅|駅前|ホーム|空港|学校|教室|校庭|体育館|図書館|美術館|博物館|病院|工場|オフィス|会社|ビル|屋上|本屋|花屋|パン屋|カフェ|喫茶店|レストラン|酒場|バー|店|市街地|ホテル|家|部屋|室内|寝室|台所|キッチン|リビング|居間|風呂場|廊下|階段|縁側|地下室"
          r"|城|城下町|神社|境内|寺|教会|神殿|宮殿|遺跡|廃墟|塔|道場|研究所|校門|校舎|玄関|ベランダ|バルコニー|バス停|停留所|食堂|温泉|露天風呂|プール|スキー場|キャンプ場|美容院|銀行|郵便局|コンビニ|スーパー|デパート|倉庫|ガレージ|車内|船上|甲板|山小屋|小屋|旅館|屋敷|洋館|テント|保健室|音楽室|職員室|書斎|屋根|月面|火星|宇宙|宇宙船|雲の上")
_DEEP = "(?:の(?:中|上|奥|前|そば|ほとり|真ん中|片隅|隅))?"
_ADJECTIVE = r"(?:(?![毎今昨翌])[一-龥ァ-ヶー]{1,6}(?:しい|かな|きな|さな|るい|[のいな])){0,2}"
_PLACE = rf"({_ADJECTIVE}(?:(?![毎今昨翌])[一-龥ァ-ヶー]{{1,4}}?)?(?:{_SPOTS}){_DEEP}|(?:雨|雪|嵐|霧|吹雪|暗闇|車|電車|バス|人混み)の中)"
_STARTS = r"(?:^|(?<=[^一-龥ァ-ヶー]))"
_MOVES = r"[^、。]{0,8}?(?:歩|走|散歩|進|駆|さまよ|泳|漂|旅|飛|渡|登|巡|滑|ドライブ|探検|見回)"
_ARRIVES = r"(?:着|到着|入|帰|戻|たどり|辿り|立|座|住|い[るた]|飛び込|潜|来|やって来|降り立|出[るてたま]|[^、。を]{1,12}が)"
_HERE = re.compile(rf"{_STARTS}{_PLACE}(?:で(?!き)|を(?={_MOVES}|[^、。を]{{1,12}}が)|[にへ](?={_ARRIVES}))")
_ONLY = re.compile(rf"^{_PLACE}$")  # 「カット1: 朝の街」
_GONE = re.compile(r"を(?:降り|抜け|通り抜け|出[るてた]|離れ|飛び出|去)|から(?:出[るてた]|飛び出|離れ|抜け出)|外[へに]|[へに](?:向か|旅立|出かけ|出発)|(?:電車|列車|新幹線|地下鉄|車|バス|タクシー|飛行機|船|ロケット|宇宙船|ヘリコプター|気球|エレベーター)に(?:乗|飛び乗)"
                   r"|空[へに](?:飛|舞|上|昇)|飛び立|打ち上が|場面が変わ|目的地|(?:抱え|抱い|連れ|背負っ|持っ|救っ)て(?:出て|飛び出|戻)|連れて帰|持って帰|翌日|次の日|年後|日後|数時間後|その頃|一方")
_BARE = re.compile(rf"(?:{_SPOTS})$")

_ENGLISH = re.compile(r"\b(in|inside|on|at|through|along|across|by|into|down|around)\s+((?:the|an?)\s+(?:(?!and\b|of\b|with\b)[a-z-]+\s+){0,2}?(?:forest|woods|jungle|desert|meadow|field|park|garden|city|town|village|street|road|alley|beach|seaside|shore|sea|ocean|lake|river|mountains?|cave|castle|temple|church|room|kitchen|bedroom|house|office|library|classroom|school|station|cafe|restaurant|bar|shop|market|stage|stadium|battlefield|snow|rain|fog|moon|ruins))\b(?!\s+[a-z]+(?:s|ed)\b)", re.I)
_ENGLISH_GONE = re.compile(r"\b(?:leaves?|left|exits?|goes? out|outside|gets? (?:in|into|on)|boards?|heads? (?:to|for|toward)|flies|flew|takes? off|arrives?|enters?|reaches|returns?|next day|later|meanwhile)\b", re.I)
_ENGLISH_IN = {"through": "in", "into": "in", "around": "in", "down": "on", "along": "on", "across": "on"}


def is_place(name):
    """街、学校の屋上のような、場所の名前か。"""
    return bool(_ONLY.match(name))


def without(subject):
    """「夜の街を車」「学校で少年」を「車」「少年」にする。場所は、移るまでの間だけ carry が足す。"""
    return re.sub(rf"^{_PLACE}[をでにへ](?=[^をにでへ]+$)", "", subject)


def _english(events):
    told, place = [], ""
    for event in events:
        if found := _ENGLISH.search(event):
            place = f"{_ENGLISH_IN.get(found[1].lower(), found[1].lower())} {found[2]}"
        elif _ENGLISH_GONE.search(event):
            place = ""
        elif place:
            event = f"{event}, {place}"
        told.append(event)
    return told


def carry(events, whole=(), english=False):
    """場所の書かれていない出来事に、前の出来事の場所を足す。whole は、どの場面にも付く指示。"""
    if english:
        return list(events) if any(_ENGLISH.search(text) for text in whole) else _english(events)
    if any(re.search(rf"(?:{_SPOTS})", text) for text in whole):  # 背景は夜の街。もう、全部の場面に付いている
        return list(events)
    told, place = [], ""
    for event in events:
        found = list(_HERE.finditer(event)) or list(filter(None, [_ONLY.match(event)]))
        if found:
            place = found[-1][1]  # 家を出て、駅で待つ。今いるのは、後の方
            if look := re.match(rf"[^、がは]{{1,8}}が[^、がは]{{0,6}}[うくぐすつぬぶむるた](?={re.escape(place)}[でをに][^、がは]{{0,12}}[がは])", event):
                place = look[0] + place  # 雪が降る街を男が歩く。後の場面でも、雪は降っている
            if (gone := list(_GONE.finditer(event))) and gone[-1].start() >= found[-1].end() - 1:
                place = ""
        elif _GONE.search(event):
            place = ""
        elif place:
            if re.search(_TIMES, event):  # 朝の台所。夜になる
                place = re.sub(rf"(?:{_TIMES})の", "", place)
            # 「竹林で敵が現れる」は、竹林が敵を連れてくる英文に訳される。現れる物は、場所を後ろに書く
            if (there := re.search("(?<!あ)そこ(?=[にへで])", event)):
                event, place_said = event[:there.start()] + place + event[there.end():], True  # そこに女が入ってくる
            else:
                place_said = False
            bare = _BARE.search(re.sub(f"{_DEEP}$", "", place))
            if not place_said and (bare[0] if bare else place) not in event:
                if "が" not in event:
                    event = re.sub(r"^([^、。をにでと]{1,14}(?:と[^、。をにでと]{1,14})?)は(?=[^、。]{2})", r"\1が", event)  # 二人は見つめ合う
                event = f"{place}で{event}" if "が" in event and "現れ" not in event else f"{event}、{place}"
        told.append(event)
    return told
