"""Typed, reversible changes. No model-generated code or shell commands."""
from dataclasses import dataclass, replace
import re
import unicodedata
from .cutting import EFFECTS, TURNS, UPRIGHT, turned


def match(pattern, text):
    m = re.search(pattern, text)
    return m.group(1) if m else None


def bounded(value, low, high, label):
    if not low <= value <= high:
        raise ValueError(f"{label}は {low}〜{high} で指定してください。")
    return value


def acting(plan, text):
    change = {}
    for word, direction in (("左",1), ("右",-1), ("正面",0)):
        if word in text:
            change["direction"] = direction
    if re.search("微笑|笑顔|笑って|にっこり", text):
        change["smile"] = True
    if re.search("まばたき|瞬き|笑顔なし|笑わない", text):
        change["smile"] = False
    if re.search("うなず|頷|会釈", text):
        change["nod"] = not re.search("なし|しない|やめ|かない", text)
    # 数は 6 桁までで区切って読む。区切らないと、数字の長い並びでチャットが止まり、数に直すところで英語の例外の文が出る。
    for title, key, lo, hi in (("風","breeze",0,100),("動き","strength",25,140)):
        value = match(title+r"[^、。\d]{0,5}(\d{1,6})",text.replace("秒","秒、"))
        if value and not re.search(title+r"[^、。\d]{0,5}\d+秒",text):
            change[key] = bounded(int(value),lo,hi,title)
        elif title in text:
            if re.search(title+"[^、。]{0,5}(なし|止め|オフ|消し)",text):
                change[key] = lo
            elif m := match(title+"[^、。]{0,5}(弱|強|控えめ|小さ|大き)",text):
                change[key] = min(hi,max(lo,getattr(plan,key)+(15 if m in ("強","大き") else -15)))
    if change.get("breeze"):
        change.update(full=True,hd=False)
    if n := match(r"(\d{1,6})秒",text):
        change["seconds"] = bounded(int(n),3,6,"待機時間")
    if not change:
        raise ValueError("例：視線を右に、風を弱く、動き80%、5秒、微笑んで")
    return replace(plan,**change)


def describe(plan):
    return "・".join([{-1:"右",0:"正面",1:"左"}[plan.direction],
                     "微笑み" if plan.smile else "まばたき",
                     "うなずきあり" if plan.nod else "うなずきなし",
                     f"{plan.seconds}秒",f"風{plan.breeze}%",f"動き{plan.strength}%"])


# 上げ下げの語。数が付けばその分だけ、付かなければ決まった幅で動かす。
_RAISE = ("上げ","強く","大きく","高く","増やし")
# 動かす語に続いて、頼みではないことを示す語（大きくしなくていい、下げずに、上げたら割れた、大きくしたのに）。
# ふつうの頼み（上げなくちゃ、上げないと、上げたい、上げた感じにして、上げる必要がある、上げたら明るくして）を
# 黙って捨てると気付けないので、打ち消しと経緯だと分かる形だけを当てる。
_NEEDLESS = "必要(?:は|が|も)?(?:な[いく]|無[いく]|ありません)"
_DENIED = ("(?<=く)て(?!も?(?:いい|良い)(?!感じ|雰囲気|ところ|所)|[^、。,]{0,10}(?:感じ|雰囲気)に(?!な))|し?な(?:い(?!と)|く(?!ちゃ|ては))|(?:し|くし)?たくな|せ?ず|する(?:"+_NEEDLESS+"|前|方法|か(?!わり|ら))|る(?:"+_NEEDLESS+"|前|方法)"
           "|し?て(?:ほし|欲し)くな|な(?:った(?!ら|感じ|状態|雰囲気)|って(?!ほし|欲し|もら|くれ|くだ|下さ)|りすぎ|り過ぎ)")
_TOLD_DONE = ("し?た(?:(?=$|[、。,!]|の|けど|が|から|せい|ため|ん[だで])"
              "|ら(?:どう|$|(?=[^、。]{0,20}(?:た|すぎる|過ぎる)(?:ので|から|けど|ん[だで]|[、。]|$))))")
_NOT_ASKED = "(?!"+_DENIED+"|"+_TOLD_DONE+")"
_MOVE_WORD = "("+"|".join(_RAISE+("下げ","弱く","小さく","低く","減らし"))+")"
_MOVE = _MOVE_WORD+_NOT_ASKED
# 項目の語のあとに続いて、その項目が要らないことを言う語（フェードはいらない、モノクロはやめて、字幕を外して）。
# 「消さずに」は消さない頼み、「消音」は音への頼みなので入れない。
_UNWANTED = "(?:だけ|のみ)?(?:は|を|も|が)?(?:いら(?:ない|ん)|要ら(?:ない|ん)|不要|やめ|止め|なし|無し|外し|外す|オフ|解除|削除|消(?!さ|音))"
# 効果を外す頼みには、「取って」「なくして」のような言い方も使う（ぼかしを取って、ぼかし、やめて）。
# 読点をまたぐのは、外す言葉で句が終わるときだけにする（「モノクロ、止め絵っぽく」は、モノクロを掛ける頼み）。
# 「取っておいて」は、残す頼み。
_LOOK_OFF = ("(?:の?(?:効果|エフェクト))?(?:"+_UNWANTED+"|(?:だけ|のみ)?(?:は|を|も)?(?:取っ(?!てお|とい|とく)|取り除|取り消|取り払|なくし|無くし|抜い)"
             "|(?:だけ|のみ)?(?:は|を|も|が)?[、,](?:(?:やめ|止め|外し|消し|取っ(?!てお|とい|とく)|取り除い|取り消し|取り払っ|なくし|無くし|抜い)て"
             "|(?:なし|無し|オフ|解除|削除|不要|(?:いら|要ら)(?:ない|ん))(?:(?:に|で|です)?(?:して|お願い|ください|下さい|[。、,!]|$))))")
_WAYS = ("左右反転","上下反転","右回転","左回転","半回転")
# 効果の名前はあるが、付ける頼みではない文（嫌がる、弱める、字幕や音が相手）
_EFFECT_NAMES = "(?:"+"|".join(name for name in (*EFFECTS,*_WAYS) if name not in ("なし","明るく"))+")"
_NOT_THE_PICTURE = re.compile(_EFFECT_NAMES+"(?:な|だ)?(?:の|感じ)?(?:は|が|を|も)?(?:嫌|いや(?!し)|きらい|好きじゃ|好きでは|気に(?:な|入ら)|弱|薄|控え)"
                              "|"+_EFFECT_NAMES+"の(?:字幕|文字|テロップ|BGM|音)|(?:字幕|文字|テロップ|BGM|音楽|音量|音声?)(?:だけ)?(?:を|は|も)"+_EFFECT_NAMES,re.I)
_MORE = "(?:(?:もっと|もう少し|もうちょっと|少し|すこし|ちょっと)(?:だけ)?)"
# 続く項目は 3 つまで（項目は 4 つしか無い）。数を限らないと、項目の名前を並べた長い文で、読む時間が文字数の 2 乗で増える。
_SHARED_MOVE = ("(?:も|と|、|,|・|や)(?:(?:明るさ|彩度|コントラスト|音量)(?:も|と|、|,|・|や|を|は|だけ)*){1,3}"
                +_MORE+r"?(?:[+-]?(\d+)%?(?:だけ|ほど|くらい|ぐらい)?)?"+_MOVE+"(?!すぎ|過ぎ)")
# 数に続いて、その分だけ動かす語（20上げて、20%増やして、10ポイント減らして）
_STEP_RAISE = _RAISE
_STEP_MOVE = "("+"|".join(_STEP_RAISE+("下げ","弱く","小さく","低く","減らし"))+")"+_NOT_ASKED
# 「2倍の速さ」「半分のスピード」「2倍の再生速度」は再生速度の言い方なので、音量などの倍率として読まない。
_OF_SPEED = "の(?:再生)?(?:速|早|はや|スピード|テンポ|倍速)"
_TIMES = r"(?:\d+(?:\.\d+)?倍(?!速)|半分)(?!"+_OF_SPEED+")"
_TIMES_FIRST = re.compile("("+_TIMES+")の(音量|彩度|コントラスト)(?:に|へ)?")
# 「足音」「雑音」の「音」は、ほかの語の一部なので、音量として読まない。
_VOLUME_ALIAS = re.compile("(?:(?<![一-鿿])音|ボリューム)(?:を|は|も|だけ)*(?=(?:今の|いまの|現在の)?"+_TIMES+"|"+_MORE+r"?(?:\d+(?:%|パーセント|ポイント)(?:だけ|ほど|くらい|ぐらい)?)?"+_MOVE+")")
# 「音の大きさ」「BGMの大きさ」は音量の言い換え。「声の大きさ」「足音の大きさ」は、分けて変えられない音なので直さない。
_LOUDNESS = re.compile("(?:(?<![一-鿿])音|(BGM|音楽)(?:の音)?)の(?:大きさ|ボリューム)",re.I)
# 上げ下げや消す頼みの付いた、音の呼び名。動画の音のほかに、足音や声への頼みもある文は、片方だけを掛けると、残りが黙って消える。
# 理由や「そのまま」の相手として書いた音（声が小さいので音を大きく）は、数えない。
_SOUND = re.compile("(?:([一-鿿ァ-ヶー]{1,12})の?)?(?:音声|音(?!楽)|ボリューム)|(声|BGM|音楽)",re.I)
_SOUND_ASKED = re.compile("(?:を|は|も|だけ)*(?:"+_MORE+"?"+_MOVE+"(?!し?(?:すぎ|過ぎ)|し?(?:たい|てほしい|て欲しい)(?:ん|の|から)(?!だ?けど))|(?:今の|いまの|現在の)?"+_TIMES+"|(?:消[しす]|なくし|無くし)(?!た))")
_WHOLE_SOUND = re.compile("(?:.*(?:番目?|本目|つ目|個目|カット目|動画|映像|クリップ|素材|全体|全部|今|現在|大|小|最大|最小))?")
APART_SOUNDS = ("動画の中の音（足音、声など）は、1 つずつ分けて変えられません。何も変更していません。"
                "動画の音の全体と BGM は、「音を大きくして、BGMを下げて」のように変えられます。")
# 再生速度を下げる頼みの「スロー」「ゆっくり」。様子（スローに見える）、迷い（スローにするか迷う）、
# 名指し（スロー再生のところ）、打ち消し（スロー再生をやめて）では、速さを変えない。
_SLOW_OFF = "[、,]?"+_UNWANTED
_SEEN = "も?見え(?!るよう)|聞こえ(?!るよう)|感じ(?=る(?!よう)|た|ま)"
# 「スローにした動画にして」は、仕上がりを言う頼み
_AS_A = "(?:映像|動画|クリップ|バージョン)(?:に(?:し|変)|が(?:いい|良い))"
_SLOW_TOLD = ("(?!"+_SEEN+"|フェード|飽き|違和感|な(?!るよう|ってほし|って欲し)|する(?:か(?!わり|ら)|前|方法|な(?![るら])|"+_NEEDLESS+")"
              "|し(?:すぎ|過ぎ|な(?:い(?!と)|く(?!ちゃ|ては))|たくな|て(?:ほし|欲し)くな"
              "|た(?!い|ら|感じ|状態|雰囲気|"+_AS_A+"|方|ほう|あと|後|上で|り)|"+_TOLD_DONE.removeprefix("し?")+")"
              "|[^、。,て]{0,8}?(?:なくて(?!は)|せず|[えけれ]ず|(?:変え|変更し|切り替え|入れ|追加し|かけ|掛け|付け|つけ)た(?!い|ら|感じ|"+_AS_A+")))")
_SLOWLY = ("(?:スロー(?:モーション)?|ゆっくり[め目]?)(?:再生)?(?!"+_SLOW_OFF+")(?:(?=$|[、。,!・]|お願い|ください|がいい|が良い|の(?:方|ほう)が(?:いい|良い)|希望|させて|モードに|っぽく)"
           "|(?="+_SLOW_TOLD+"(?:し|する))|(?=に"+_SLOW_TOLD+")|(?=で(?:$|[、。,!]|お願い|再生|して|流(?!れ(?!るように))))"
           "|(?=を"+_SLOW_TOLD+"(?:お願い|頼|かけ|掛け|追加|入れ|付け|つけ|して|したい)))")
_NOT_SLOWLY = re.compile("(?:スロー(?:モーション)?|ゆっくり)(?:再生)?"+_SLOW_OFF)
# フェードや切り替えの速さは、クリップの再生速度ではない。
_OTHER_PACE = re.compile("(?:フェード(?:イン|アウト)?|切り替え|ズーム|つなぎ)(?:を|は|も)*"+_MORE+"?$")
# 「上げすぎた」のあとに続く、同じ項目への頼み（…ので下げて、…から10下げて）。ほかの項目の語が間に入る文
# （音量を上げすぎたので彩度を下げて）は、その項目への頼みなので当てない。
_AFTER_OVERDONE = re.compile("(?:(?!明るさ|彩度|コントラスト|音量|字幕|速度|スピード|速さ|明るく|暗く|BGM|音楽).)*?"
                             r"(?:[+-]?(\d+)%?(?:だけ|ほど|くらい|ぐらい)?)?"+_MOVE+"(?!すぎ|過ぎ)",re.I)
_KANJI_DIGIT = {c:i for i,c in enumerate("一二三四五六七八九",1)}
_ORDINAL = re.compile("([一二三四五六七八九]?十[一二三四五六七八九]?|[一二三四五六七八九])(?=番目|本目|つ目|個目|カット目)")
_ROW = r"(\d+)(?:番|本目|カット目|つ目|個目)"
_CUT_VERB = "(?:カット|削除|切り取|切っ|切る|削っ|削る)"
# 字幕の文を名指しして、その字幕が要らないと言う頼み（字幕の「朝」を消して、「朝」の字幕はいらない）。
# 字幕にする文としては読まない。字幕はクリップごとに 1 つなので、名指しした文は、消す字幕を探す手がかりに使う。
# 引用の中に「 を許さないので、「 を何千個も並べた文でも、文字数に比例する時間で終わる。
_NAMED_CAPTION = re.compile('(?:「([^「」]*)」|"([^"]*)")(?:(?:の|という)(?:字幕|テロップ))?'+_UNWANTED)
# 今の字幕と新しい字幕を並べた頼み（「朝」を「夜」に変えて、「朝」じゃなくて「夜」にして）。はじめの引用は、変える前の字幕。
_SWAPPED = re.compile('(?:「([^「」]*)」|"([^"]*)")(?:(?:の|という)?(?:字幕|テロップ|文字|部分|ところ))?'
                      '(?:を|から|は|(では|じゃ)な(?:くて?|い)|(でなく))、?(?:「([^「」]*)」|"([^"]*)")(?:に|へ)')
# 名指しした字幕をやめて、別の文にする頼みの続き（「朝」をやめて「夜」にして）。消さずに、その文に書き換える。
_RENAMED = re.compile('(?:して|て|で)?[、,。]?(?:(?:字幕|テロップ)(?:を|は)?)?(?:「([^」]*)」|"([^"]*)")(?:に|へ)')
# 番号を並べるつなぎ（1番と2番、1番、3番）と、番号の範囲のつなぎ（1番から3番）
_ROW_LIST = re.compile("(?:と|、|,|・|や|も|および|及び)*")
_ROW_SPAN = re.compile("から|〜|~|～|-")
# 比べる相手として書いた番号（2番より、2番と同じくらい）に続く語。その番号は、頼みの対象ではない。
_COMPARED = "(?:より|と同じ|と一緒|みたい|のよう|くらい|ぐらい|に合わせ)"
# 変えないと書いた番号（2番はそのまま、2番はいい感じ）に続く語。その番号には、何も掛けない。
_KEPT = re.compile("(?:は|も|が|だけ)*(?:今のまま|このまま|そのまま|いい感じ|ちょうどいい|大丈夫|問題ない|OK|ok|いい|良い)"
                   "(?:です|だ|で)?(?:いい|OK|大丈夫)?(?:です)?[よね]?[、。,!]*")
# 変えないと書いた番号のあと（2番はそのまま、3番のクリップだけはそのままに、2番以外）。この番号しか無い文では、どれを変えるのか決められない。
_LEFT_ALONE = re.compile("目?(?:の?(?:クリップ|カット|場面|シーン|動画|映像|やつ))?(?:だけ|は|も|を|、|,)*(?:"
                         "(?:今|こ|そ)のまま(?:で|に(?:して|しといて|しておいて)?)?(?:[、。,!\\s]+|$)|"
                         "(?:いい感じ|ちょうどいい|大丈夫|問題ない)(?:です|だ|で)?(?:から|ので)?(?:[、。,!\\s]+|$)|除|のぞい|以外|抜き)")
_RANGE = r"(\d+(?:\.\d+)?)(?:秒目?)?(?:から|〜|~|～|-)(\d+(?:\.\d+)?)秒目?"


class _LeftAlone(ValueError):
    """変えないと書いた番号しか無く、変えるクリップを決められない。BGM の頼みと同じ文でも、一部だけを変えずに断る。"""

    def __init__(self):
        super().__init__("変更できませんでした。変えないクリップの番号だけが書かれています。変えるクリップの番号も書いてください。")


def _ordinals(text):
    """漢数字で書いた順番（二番目、三つ目）を数字に直す。「一番明るく」の「一番」は、程度の語なので直さない。"""
    def number(m):
        tens,_,ones = m.group(1).rpartition("十")
        if "十" not in m.group(1):
            return str(_KANJI_DIGIT[ones])
        return str(_KANJI_DIGIT.get(tens,1)*10+_KANJI_DIGIT.get(ones,0))
    return _ORDINAL.sub(number,text)


def closed_quotes(text):
    """最後の 」 よりあとの、閉じていない「 を 1 つに減らす。どれも字幕にはならず、並んだ数の 2 乗で読む時間が増えるため。"""
    end = text.rfind("」")+1
    if text.count("「",end) < 2:
        return text
    first = text.index("「",end)+1
    return text[:first]+text[first:].replace("「","")


def _short_numbers(text):
    """字幕の外の長い数字の並びを、7 桁の数に縮める。小数点のあとは、8 桁目から先を落とす。

    どの項目でも範囲の外になる大きさは変わらないので、返事は、大きすぎる数を書いたときの断りの文になる。
    縮めないと、数に直すところで英語の例外の文が出て、数字の並びを読む時間が文字数の 2 乗で増える。
    """
    def shorten(m):
        if m.string[max(m.start()-1,0):m.start()] == ".":
            return m.group()[:7]
        digits = m.group().lstrip("0") or "0"
        return digits if len(digits) <= 7 else "9"*7
    if not re.search(r"\d{8}",text):
        return text
    return "".join(part if i%2 else re.sub(r"\d{8,}",shorten,part)
                   for i,part in enumerate(re.split('(「[^」]*」|"[^"]*")',text)))


# 漢数字で書いた量（二倍、音量を二十上げて）。「数十%」「二、三倍」「二点五倍」は、1 つの数に決まらないので読まない。
_KANJI_AMOUNT = re.compile("((?:明るさ|彩度|コントラスト|音量|ボリューム|BGM|音楽)(?:の(?:音量|音))?(?:を|は|も|に)?)?"
                           "(?<![一二三四五六七八九十百千万数何幾点・、,.0-9])([一二三四五六七八九十百]+)"
                           "(?:(?=倍|割(?![りっれるろ引])|%|パーセント|ポイント)|(?=(だけ|ほど|くらい|ぐらい)?"+_MOVE_WORD+"|に(?!つ))|(?=明るく|暗く))",re.I)
_KANJI_VALUE = re.compile("(?:([二三四五六七八九]?)(百))?(?:([二三四五六七八九]?)(十))?([一二三四五六七八九]?)")
# 項目より前に書いた量（20%音量を上げて）。前の項目の値（彩度80%、音量を上げて）は当てない。
_AMOUNT_FIRST = re.compile(r"(?<![\d.~〜-])(\d+(?:%|パーセント|ポイント))(?:分|だけ|ほど|くらい|ぐらい)?(明るさ|彩度|コントラスト|音量|(?<![一-鿿])音(?![声楽])|ボリューム)(?:を|も)(?="+_MOVE+")")
# 割合の別の書き方（2割、20%増しで、20%アップ）。「上げて」「下げて」と、%の数にそろえる。
_TENTHS = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d)?)割(?:(\d)分)?(?![りっれるろ引])")
_GAIN = re.compile(r"(?<![\d.])(\d+(?:%|パーセント|ポイント)?)(?:(増(?:し|加)?(?![やえ])|アップ|UP)|減少?(?![らっり衰速点])|ダウン|DOWN)"
                   "(?:[でに]?(?=明るく|暗く)|[でに](?=明るさ|彩度|コントラスト|音|ボリューム|BGM)|(?:に|で)?(?:する|(?:し|させ)(?=[てた]))?)",re.I)
_AFTER_ITEM = re.compile("(?:明るさ|彩度|コントラスト|音量?|ボリューム|BGM|音楽)(?:の音量)?(?:を|は|も|に)?$",re.I)


def _written_numbers(text):
    """量の書き方を、数字が項目のあとに来る形にそろえる。字幕の文は変えない。"""
    def digits(m):
        value = _KANJI_VALUE.fullmatch(m[2])
        after = m.string[m.end():m.end()+5]
        # 「音量を」が無い「二に」「三上げて」は、量かどうかが分からない。
        if not value or not (m[1] or re.match("倍|割|%|パーセント|ポイント",after) or "十" in m[2] and re.match("明るく|暗く",after)):
            return m.group()
        hundred,ten = (_KANJI_DIGIT.get(value[i],1) if value[i+1] else 0 for i in (1,3))
        return (m[1] or "")+str(hundred*100+ten*10+_KANJI_DIGIT.get(value[5],0))
    def amount(m):
        return m.group() if re.search("(?:明るさ|彩度|コントラスト|音量|BGM|音楽)(?:を|は|も|に)?$",m.string[max(0,m.start()-8):m.start()],re.I) else m[2]+"を"+m[1]
    def tenths(m):
        return f"{round(float(m[1])*10)+int(m[2] or 0)}%"
    def gain(m):
        after = m.string[m.end():m.end()+6]
        if (re.search("(?:増[し加]?|アップ|UP|減少?|ダウン|DOWN)[でに]?$",m.group(),re.I) and not _AFTER_ITEM.search(m.string[max(0,m.start()-10):m.start()])
                and re.match("明るく|暗く|明るさ|彩度|コントラスト|音|ボリューム|BGM",after,re.I)):
            return m[1]  # 「20%増しで明るく」は、20%明るく
        return m[1]+("上げ" if m[2] else "下げ")+("" if after[:1] in ("て","た") else "て")
    parts = re.split('(「[^」]*」|"[^"]*")',text)
    for i in range(0,len(parts),2):
        parts[i] = _GAIN.sub(gain,_TENTHS.sub(tenths,_KANJI_AMOUNT.sub(digits,_LOUDNESS.sub(lambda m:(m[1]+"の" if m[1] else "")+"音量",parts[i]))))
        parts[i] = _AMOUNT_FIRST.sub(amount,re.sub(r"(?<![\d.])(\d+)倍半",r"\1.5倍",parts[i]))
    return "".join(parts)


# 項目を並べて、同じ値にする・同じだけ掛ける・まとめて消す頼み（明るさと彩度を10に、音と字幕を消して）
# 「2倍の速度、音量を50に」の速度は、前の倍率の頼みの続きなので、並びには入れない。
_SPEED = "(?<!倍)(?<!倍の)(?<!半分の)(?<!再生)(?:再生)?(?:速度|スピード|速さ)"
_LEVELS = "(?:"+_SPEED+"|明るさ|彩度|コントラスト|音量|ボリューム|(?<![一-鿿])音(?![声楽])|(?:BGM|音楽)(?:の?(?:音量|音))?)"
_THINGS = "(?:(?<![一-鿿])音声?(?![楽量])|(?<![声音]の)音量|ボリューム|(?:BGM|音楽)(?:の?(?:音量|音))?|字幕)"
_LOOKS = "(?:"+_THINGS+"|フェード(?:イン|アウト)?|モノクロ|白黒|セピア|ぼかし|シャープ|効果|ノイズ(?:軽減|除去|補正)?)"
_LISTED = "(?:(?:も|と|や|は|、|,|・|および)+"
_ALL_OF = "(?:を|も|は|に|の|両方|どちらも|とも|全部)*"
_SAME_VALUE = re.compile("("+_LEVELS+_LISTED+_LEVELS+"){1,4})"+_ALL_OF+
                         r"((?:今の|いまの|現在の)?(?:[+-]?\d+(?:\.\d+)?(?:%|パーセント|ポイント)?(?:に|へ|で|まで|$|(?=[、。,]))|(?:\d+(?:\.\d+)?)?倍(?!速|"+_OF_SPEED+")|半分(?!"+_OF_SPEED+")))",re.I)
_SAME_MOVE = re.compile("("+_LEVELS+_LISTED+_LEVELS+"){1,4})"+_ALL_OF+"("+_MORE+r"?(?:\d+(?:%|パーセント|ポイント)?(?:だけ|ほど|くらい|ぐらい)?)?"+_MOVE+")(?!し?(?:すぎ|過ぎ))",re.I)
_SAME_PACE = re.compile("((?:"+_LEVELS+"(?:と|も|や)+"+_SPEED+"|"+_SPEED+"(?:と|も|や)+"+_LEVELS+")(?:を|も|は|に|両方|とも)*"+r"(?:\d+(?:\.\d+)?)?倍)速",re.I)
SPEED_AMOUNT = "再生速度は、「1.2倍速」のように倍で送ってください。何も変更していません。"
_AND = _LISTED.replace("|、|,","")
_ALL_OFF = [re.compile("("+thing+_AND+thing+"){1,3})"+_ALL_OF+"("+off+")",re.I) for thing,off in (
    (_LOOKS,"消し|消す|外し|外す|なくし|無くし|やめ|いらない|要らない|不要|オフ|解除|削除"),(_THINGS,"なし|無し"))]


def spread(text):
    """並べた項目の 1 つずつに、同じ頼みを付け直す。最後の項目だけを読むと、残りが黙って消える。字幕の文は変えない。"""
    def names(m,pattern):
        return list(dict.fromkeys(n.group() for n in re.finditer(pattern,m[1],re.I)))
    def level(m):
        items = names(m,_LEVELS)
        asks = []
        for item in items:
            value = m[2]
            if re.fullmatch(_SPEED,item):
                value = re.sub("^"+_MORE,"",value)
                if not re.search("倍|半分|^(?:上げ|下げ)$",value):
                    raise ValueError(SPEED_AMOUNT)
                value = re.sub("^倍","2倍",value)
            asks.append(("音量" if item in ("音","ボリューム") else item)+"を"+value)
        return "、".join(asks)
    def move(m):
        # BGM と速度が混ざらない並びは、edit_clip がまとめて読む。
        return level(m) if _MUSIC_WORD.search(m[1]) or re.search(_SPEED,m[1]) else m.group()
    def off(m):
        sounds = ("音","音声","音量","ボリューム")
        return "、".join("音を消して" if item in sounds else item+("を消し" if _MUSIC_WORD.search(item) or item == "字幕" else "を外し")
                        for item in names(m,_LOOKS))+("、" if m[1].endswith(sounds) else "")
    parts = re.split('(「[^」]*」|"[^"]*")',text)
    for i in range(0,len(parts),2):
        part = _SAME_MOVE.sub(move,_SAME_VALUE.sub(level,_SAME_PACE.sub(r"\1",parts[i])))
        for pattern in _ALL_OFF:
            part = pattern.sub(off,part)
        parts[i] = part
    return "".join(parts)


# 「N倍」のすぐ前に書いた相手（足音を2倍に）と、すぐあとの語（2倍明るく、2倍の大きさに）。再生の速さの話でなければ、速度として読まない。
_TIMES_OF = re.compile("(?:[一-鿿ァ-ヶー]+の)?([一-鿿ァ-ヶーA-Za-z]+さ?|[一-鿿ァ-ヶー]*[ぁ-ん]{0,3}さ)(?:(?:を|は|も|が|だけ)+|(?<=さ)|(?<=サイズ))(?:今の|いまの|現在の|もう|あと)?$")
# 倍にすると言っても、再生の速さのことではない物。ここに無い物（授業を2倍に）は、その動画の速さの頼みとして読む。
# 1 文字の語は、ほかの語の一部（撮影、景色、算数、録音）を当てないように、前に漢字が無いときだけ読む。
_NOT_SPEED_WORD = ("(?:(?<![一-鿿])(?:音|声|歌|色|影|光|数|量|幅|尺|縦|横)|[足雑騒物水風]音|歌声|話し声|音声|BGM|ボリューム|音圧|ピッチ|エコー|ナレーション|セリフ|台詞|拍手|マイク"
                   "|字幕|テロップ|文字|タイトル|キャプション|テキスト|見出し|フォント|ロゴ|スタンプ|写真|画像|画面|長さ|時間|高さ|大きさ|太さ|サイズ|面積|余白|間隔|距離|角度"
                   "|ズーム|拡大率|倍率|ぼかし|ボケ|モザイク|ノイズ|シャープネス|明るさ|暗さ|濃さ|鮮やかさ|明度|輝度|露出|濃度|透明度|彩度|色味|色温度|コントラスト|効果|エフェクト|フェード"
                   "|枚数|本数|人数|回数|音量|分量|解像度|画質|fps|フレームレート|ビットレート)")
_NOT_SPEED = re.compile(_NOT_SPEED_WORD+"$",re.I)
_NOT_PLAYED = re.compile("に?(?:明るく|暗く|遅く|ゆっくり|スロー|長く|短く|伸ば|延ば|引き伸|引き延|拡大|縮小|ズーム|大きく|小さく|太く|細く|広く|狭く|濃く|薄く|鮮やか|高く|低く|強く|弱く|静か|うるさ|増や|減ら|ぼか)"
                         "|の(?:明る|暗|遅|長|短|大き|小さ|濃|薄|高(?!速)|低|"+_NOT_SPEED_WORD+")",re.I)
_LOOKED = re.compile("(?:明るく|暗く|大きく|小さく|長く|短く|太く|濃く|薄く)$")  # 「明るく2倍」
_PACE_WORD = re.compile("(?:速度|スピード|速さ|テンポ)$")
# ファイル名の数字（IMG_0012だけ明るく）は、量ではない。
_FAR = re.compile("(?:すごく|かなり|だいぶ|めっちゃ|めちゃくちゃ|とても|ぐっと|ずっと|思いっきり|思い切り|大幅に)(?=明るく|暗く)")
_TONE_STEP = re.compile(r"(?<![\dA-Za-z_.])(?<![A-Za-z]-)(?!0\d)(\d+(?:\.\d+)?)(?:%|パーセント|ポイント)?分?(?:だけ|ほど|くらい|ぐらい)?(?:明るく|暗く)")
_UNREAD_TONE = re.compile(r"\d(?:%|パーセント|ポイント)?(?:くらい|ぐらい|ほど)?まで(?:明るく|暗く)|\d(?:%|パーセント|ポイント)に(?:明るく|暗く)"
                          r"|(?:(?<![A-Za-z])[-−]|マイナス)\d+(?:%|パーセント|ポイント)?分?(?:だけ|ほど|くらい|ぐらい)?(?:明るく|暗く)"
                          r"|\d+(?:%|秒|番)?[~〜]\d+(?:\.\d+)?(?:%|パーセント|ポイント)?分?(?:だけ|ほど|くらい|ぐらい)?(?:明るく|暗く)|(?:明るく|暗く)\d+(?:%|パーセント|ポイント)")


def _unread_times(phrase):
    return (f"「{phrase}」は読み取れませんでした。何も変更していません。倍で変えられるのは、再生速度、音量、彩度、コントラストです。"
            "例：2倍速、音量を2倍、明るさを10上げて")


def _check_amounts(text):
    """書いた数のとおりに変えられない頼みは、近い値や別の項目に掛けずに断る。"""
    if m := re.search(r"(明るさ|彩度|コントラスト|音量)(?:を|は|も|:|に|だけ)*(?:今の|いまの|現在の)?\d+(?:\.\d+)?倍(?:速|"+_OF_SPEED+")",text):
        raise ValueError(f"「{m.group()}」は、{m[1]}と再生速度のどちらの頼みかを決められません。何も変更していません。"
                         f"再生速度は「2倍速」、{m[1]}は「{m[1]}を50に」のように送ってください。")
    if m := (re.search(r"(明るさ|彩度|コントラスト|音量)(?:を|は|も|:|に|だけ)*[+-]?\d+\.\d+(?![\d.]|倍)",text)
             or re.search(r"\d+\.\d+(?:%|パーセント|ポイント)?分?(?:だけ|ほど|くらい|ぐらい)?(明る|暗)く",text)):
        label = m[1] if len(m[1]) > 1 and m[1] != "明る" else "明るさ"
        raise ValueError(f"「{m.group()}」は読み取れませんでした。{label}は、整数で指定してください。何も変更していません。例：{label}を10上げて")
    if m := _UNREAD_TONE.search(text):
        raise ValueError(f"「{m.group()}」は読み取れませんでした。何も変更していません。「明るさを20上げて」か「明るさを20に」のように送ってください。")
    if m := re.search(r"(明るさ|彩度|コントラスト|音量)(?:を|は|も|:|に|だけ)*[-−]\d+(?:%|パーセント|ポイント)?分?(?:だけ|ほど|くらい|ぐらい)?(?:"+"|".join(_RAISE)+")",text):
        raise ValueError(f"「{m.group()}」は、上げるのか下げるのかを決められません。何も変更していません。「{m[1]}を20下げて」のように送ってください。")
    if m := re.search("(?:ぼかし|シャープ|セピア|モノクロ|フェード|ノイズ)(?:を|は|も)+(?:"+_TIMES+")",text):
        raise ValueError(_unread_times(m.group()))
    if m := re.search(r"\d+(?:\.\d+)?(?:%|パーセント|ポイント)(?:だけ|ほど|くらい|ぐらい)?(?:速|早|遅)く",text):
        raise ValueError(f"「{m.group()}」は読み取れませんでした。何も変更していません。再生速度は「1.2倍速」のように、倍で送ってください。")


def edit_clip(c, text):
    changes = {}
    if swapped := _swapped_caption(text):
        old,new = _named(swapped),swapped.group(5) or swapped.group(6) or ""
        if old and old in c.caption:
            changes["caption"] = c.caption.replace(old,new)
        elif swapped.group(3) or swapped.group(4):
            changes["caption"] = new  # 「朝」じゃなくて「夜」に、は、新しい字幕だけを決める頼み
        else:
            raise ValueError(_no_caption_to_change(old))
        text = text[:swapped.start()]+text[swapped.end():]
    elif named := _named_caption(text):
        if _named(named) not in c.caption:
            raise ValueError(_no_caption(_named(named)))
        renamed = _RENAMED.match(text,named.end())
        changes["caption"] = _named(renamed) if renamed else ""
        text = text[:named.start()]+text[(renamed or named).end():]
    elif (bare := _bare_swap(text)) and (bare[4] or (bare[1] or bare[2]) and (bare[1] or bare[2]) in c.caption):
        old = bare[1] or bare[2] or ""
        raise ValueError(f"新しい字幕の文を決められません。何も変更していません。「{old}」を「{bare[3]}」に変えて、のように、新しい文も「」で囲んで送ってください。")
    elif caption := re.search('「([^」]*)」|"([^"]*)"',text):
        changes["caption"] = caption.group(1) or caption.group(2) or ""
        text = text[:caption.start()]+text[caption.end():]
    elif re.search("字幕"+_UNWANTED,text):
        changes["caption"] = ""
    if "caption" in changes and re.search('「[^」]+」|"[^"]+"',text):
        raise ValueError("「」で書いた文が 2 つ以上あり、どれを字幕にするか決められません。何も変更していません。字幕「こんにちは」のように、1 つだけ書いてください。")
    if "字幕" in text:
        if pos := match("字幕[^、。]{0,5}(上|下|中央)",text):
            changes["position"] = pos
        if color := match("字幕[^、。]{0,5}(白|黄|水色|桃)",text):
            changes["color"] = color
    if "補正をリセット" in text:
        changes.update(brightness=0,contrast=100,saturation=100,denoise=False)
    # 倍率を先に言う形（2倍の音量にして）と、音量の別の言い方（音を2倍に、ボリュームを半分）は、「音量を2倍」と同じに読む。
    text = _TIMES_FIRST.sub(r"\2を\1",text)
    sounds = {m.group(2) or ("" if _WHOLE_SOUND.fullmatch(m.group(1) or "") else m.group(1))
              for m in _SOUND.finditer(text) if _SOUND_ASKED.match(text,m.end())}
    if len(sounds) > 1:
        raise ValueError(APART_SOUNDS)
    text = _VOLUME_ALIAS.sub("音量を",text)
    _check_amounts(text)
    for label,key,lo,hi in (("明るさ","brightness",-100,100),("彩度","saturation",0,200),
                            ("コントラスト","contrast",0,200),("音量","volume",0,200)):
        head = label+"(?:を|は|も|:|に|だけ)*"
        # 項目の語に続く「N倍」「半分」は、今の値に掛ける。速度の「N倍」として読まないよう、読んだ所は文から外す。
        if times := re.search(head+r"(?:今の|いまの|現在の)?(?:(\d+(?:\.\d+)?)?倍(?!速)|半分)",text):
            if key == "brightness":
                raise ValueError("明るさは、倍ではなく数で指定してください。例：明るさを10上げて")
            factor = .5 if times.group().endswith("半分") else float(times.group(1) or 2)
            changes[key] = bounded(round(getattr(c,key)*factor),lo,hi,label)
            text = text[:times.start()]+"、"+text[times.end():]
        # A number directly followed by an up/down word is an amount to move by, not a value to set.
        elif step := re.search(head+r"[+-]?(\d+)(?:(?:%|パーセント|ポイント)分?)?(?:だけ|ほど|くらい|ぐらい)?"+_STEP_MOVE,text):
            amount = int(step.group(1)) if step.group(2) in _STEP_RAISE else -int(step.group(1))
            changes[key] = bounded(getattr(c,key)+amount,lo,hi,label)
        elif raw := match(head+r"([+-]?\d+)(?!\d|番|本目|つ目|個目|カット目|秒|倍|(?:%|パーセント|ポイント)?分?(?:だけ|ほど|くらい|ぐらい)?"+_MOVE_WORD+")",text):
            changes[key] = bounded(int(raw),lo,hi,label)
        # 項目を並べた頼み（明るさも彩度も上げて、明るさと彩度を5下げて）は、あとに続く上げ下げを、並べた項目の全部に掛ける。
        elif shared := re.search(label+_SHARED_MOVE,text):
            amount = int(shared.group(1) or 10)
            changes[key] = bounded(getattr(c,key)+(amount if shared.group(2) in _RAISE else -amount),lo,hi,label)
        elif m := re.search(label+"(?:を|は|も|だけ)*"+_MORE+"?"+_MOVE+"(し?(?:すぎ|過ぎ))?",text):
            amount = 10 if m.group(1) in _RAISE else -10
            # 「上げすぎた」は今の状態を言う理由で、頼みではない。「戻して」が続くときだけ、逆の向きに 1 段戻す。
            if not m.group(2):
                changes[key] = bounded(getattr(c,key)+amount,lo,hi,label)
            elif "戻" in text:
                changes[key] = bounded(getattr(c,key)-amount,lo,hi,label)
            # 「上げすぎたので下げて」のように、同じ項目への上げ下げが続くときは、その頼みを読む。
            elif asked := _AFTER_OVERDONE.match(text,m.end()):
                amount = int(asked.group(1) or 10)
                changes[key] = bounded(getattr(c,key)+(amount if asked.group(2) in _RAISE else -amount),lo,hi,label)
    # 「明るくしすぎた」も理由なので、向きを決める語から外す。「明るくではなく」も、頼んでいない向きなので外す。
    overdone = re.compile("(明るく|暗く)(?:(?:し|なり)?(?:すぎ|過ぎ)|(?:では|じゃ)な[くい]|"+_DENIED+")")
    if tone := re.findall("明るく|暗く",overdone.sub("",text)):
        amount = (15 if _FAR.search(text) else 5)*(1 if "明るく" in tone else -1)
        steps = list(_TONE_STEP.finditer(overdone.sub("",text)))
        valued = "brightness" in changes and re.search(r"明るさ(?:を|は|も|:|に|だけ)*[+-]?\d+(?!\d|(?:%|パーセント|ポイント)?分?(?:だけ|ほど|くらい|ぐらい)?(?:明るく|暗く))",text)
        same = len(set(tone)) == 1 and (changes.get("brightness",0)-c.brightness)*amount >= 0
        if steps and (len(steps) > 1 or len(set(tone)) > 1) or valued and (steps or not same):
            raise ValueError("明るさへの頼みが 2 つ以上あり、どれだけ変えるかを決められません。何も変更していません。「明るさを10上げて」のように、1 つにまとめて送ってください。")
        if steps:
            amount = int(steps[0][1])*(1 if amount > 0 else -1)
        if re.search("(?:明るく|暗く)した(?:の|分)?(?:を|は)?(?:元に)?戻",text):
            amount = -amount
        if not valued:  # 「明るさを20上げて明るくして」の量は、書いた数で決まる
            changes["brightness"] = bounded(c.brightness+amount,-100,100,"明るさ")
    elif (over := re.search("(明るく|暗く)(?:し|なり)?(?:すぎ|過ぎ)",text)) and "戻" in text:
        changes["brightness"] = bounded(c.brightness+(-5 if over.group(1) == "明るく" else 5),-100,100,"明るさ")
    if "ノイズ" in text:
        # 「ノイズなし」「ノイズを消して」は、ノイズを減らす頼みなので、オンにする。
        changes["denoise"] = not re.search("ノイズ(?:軽減|除去|補正)"+_UNWANTED,text)
    from .silence import MIXED
    if MIXED.search(text):  # 音の無い所を切り取る頼みで、全部の音を消さない
        raise ValueError("音の無い所を切り取るときは、「無音のところを切り取って」だけで送ってください。何も変更していません。")
    # 「雑音を消して」「足音を消して」の「音」は、ほかの語の一部なので、音を消す頼みとして読まない。
    if "無音" in text or "ミュート" in text or re.search("(?<![一-鿿])(?:音|音声)[をも]?(?:消し|消す|なくし|無くし|なくす|無くす)",text):
        changes["volume"] = 100 if "解除" in text else 0
    if "volume" in changes and not c.audio:
        raise ValueError("音声のない素材です。音量の指定を外してください。")
    if speed := re.search(r"(\d+(?:\.\d+)?)倍",text):
        about = _TIMES_OF.search(text[max(0,speed.start()-24):speed.start()])
        told = _NOT_PLAYED.match(text,speed.end())
        if told and float(speed[1]) < 1 and re.match("に?(?:遅く|ゆっくり|スロー)",told.group()):
            told = None  # 「0.5倍スローに」は、遅くする頼みとして数と向きが合う
        before = text[:speed.start()]
        # 速さだと書いてある頼み（2倍速、2倍の速さ、2倍で再生、速度を2倍）は、ほかの語が並んでいても速度として読む。
        paced = re.match("速|の高速|で(?:再生|流し)|"+_OF_SPEED,text[speed.end():]) or about and _PACE_WORD.search(about[1])
        if not paced and (told or _LOOKED.search(before) or _NOT_SPEED.search(about[1] if about else before)):
            end = re.match("[^、。,!「\"]{0,12}",text[speed.end():]).end()
            raise ValueError(_unread_times((about.group() if about else "")+text[speed.start():speed.end()+end]))
        changes["speed"] = bounded(float(speed[1]),.5,2,"速度")
    elif re.search("(?:速度|スピード|速さ)(?:を|は)?半分|半分"+_OF_SPEED,text):
        changes["speed"] = .5
    # 「速くて…」「遅くなった」「速くしすぎた」は、今の様子を言う文なので、頼みとして読まない（速くなるように、は頼み）。
    # 「速く書き出して」「速く保存して」は、作業を急ぐ言い方なので、再生速度の頼みとして読まない。
    # 「ゆっくり」は、ほかの頼みの添え言葉（ゆっくりフェードアウトして）や感想（ゆっくりでいいよ）にも使うので、
    # 速さを頼む形（ゆっくりに、ゆっくりして、ゆっくりで、文や句の終わり）のときだけ読む。
    elif pace := re.search("(?:速度|スピード|速さ)(?:を|は|も|だけ)*(上げ|下げ|落とし)(?!すぎ|過ぎ)"
                           "|(速く|遅く)(?!て|に?な(?!るよう)|し?(?:すぎ|過ぎ)|書き出|保存|エクスポート|出力|"+_SEEN+"|"+_DENIED+")"
                           "|"+_SLOWLY,text):
        if pace.group(1) or pace.group(2) or not _OTHER_PACE.search(text[:pace.start()]):
            faster = (pace.group(1) or pace.group(2)) in ("上げ","速く")
            changes["speed"] = bounded(round(c.speed+(.25 if faster else -.25),2),.5,2,"速度")
    elif _NOT_SLOWLY.search(text) and not _OTHER_PACE.search(text[:_NOT_SLOWLY.search(text).start()]):
        changes["speed"] = max(c.speed,1.0)  # 遅くするのをやめる頼みは、元の速さに戻す
    # 効果は、要らないと書かれた物を外し、付けると書かれた物を付ける。掛かっていない効果を「やめて」と
    # 言われたときは、ほかの効果を残す（何も変えない）。
    look = text.replace("白黒","モノクロ")
    if _NOT_THE_PICTURE.search(look):
        raise ValueError("変更できませんでした。映像の色や向きをどう変えるかが決まりません。「暖かい色にして」「暖かい色をやめて」のように送ってください。")
    for effect in EFFECTS:
        if effect not in ("なし","明るく") and effect in look:
            if not re.search(effect+_LOOK_OFF,look):
                changes["effect"] = effect
            elif changes.setdefault("effect",c.effect) == effect:
                changes["effect"] = "なし"
    way = c.turn
    for name in sorted((name for name in _WAYS if name in look),key=look.index):
        if not re.search(name+_LOOK_OFF,look):
            way = turned(way,name)
        elif way == name:
            way = UPRIGHT
        elif name == "左右反転" and way.endswith("と左右反転"):
            way = way.split("と")[0]
    if re.search("(?<![右左半])回転"+_LOOK_OFF,text):  # どちらに回したかを言わない
        way = "左右反転" if way.endswith("と左右反転") else UPRIGHT if way.endswith("回転") else way
    if way != c.turn:
        changes["turn"] = way
    if re.search("(?:効果|エフェクト)"+_UNWANTED,text):
        changes["effect"] = "なし"
    if "クロスフェード" in text:
        changes["join"] = "クロスフェード"
    elif "フェード" in text:
        on = changes["fade"] = "なし" not in text and not re.search("フェード(?:イン|アウト)?"+_UNWANTED,text)
        # 「フェードアウト」だけの頼みで、始めまで暗くしない。反対側にもう付いているときは、両方にする。
        asked = "in" if "フェードアウト" not in text and "フェードイン" in text else "out" if "フェードアウト" in text and "フェードイン" not in text else ""
        changes["fade_side"] = asked if on and not (c.fade and c.fade_side != asked) else ""
    for label,key,sign in (("冒頭|最初|先頭","start",1),("末尾|最後","end",-1)):
        if n := match(r"(?:"+label+r")(?:の|を|も|んとこ|のとこ|のところ)?(\d+(?:\.\d+)?)秒",text):
            changes[key] = getattr(c,key)+sign*round(float(n)*1000*c.speed)  # 秒数は、画面に出る再生の長さで数える
    if half := match("(前半|後半)(?:を|は|だけ)*"+_CUT_VERB,text):
        changes["start" if half == "前半" else "end"] = (c.start+c.end)//2
    revised = replace(c,**changes)
    if revised.end-revised.start < 50:
        raise ValueError("カット後に0.05秒以上残してください。")
    if point := match(r"(\d+(?:\.\d+)?)秒で分割",text):
        return revised.split(revised.start+round(float(point)*1000))
    if not changes:
        raise ValueError("変更できませんでした。例：冒頭1秒カット、少し明るく、字幕「こんにちは」")
    return (revised,)


def _named_caption(text):
    """消す字幕を名指しした所を探す。閉じた引用が無い文では探さない（閉じていない「 が並ぶ長い文で、時間を使わないため）。"""
    if "」" not in text and text.count('"') < 2:
        return None
    return _NAMED_CAPTION.search(text)


def _swapped_caption(text):
    """字幕の書き換えを頼む所を探す。"""
    if text.count("」") < 2 and text.count('"') < 2:
        return None
    return _SWAPPED.search(text)


# 新しい字幕を「」で囲まずに書いた、字幕の書き換え（「朝」を夜に変えて）。色や位置の頼み（「朝」を黄色に）は当てない。
_BARE_SWAP = re.compile('(?:「([^「」]*)」|"([^"]*)")(?:(?:の|という)?(?:字幕|テロップ|部分|ところ))?(?:を|から|は)、?([^、。,!「」"]{1,20}?)(?:に|へ)'
                        '(?:((?:書き|差し)?[変替換]え|変更|直し)|し(?=[てた])|(?=$|[、。,]))')
_NOT_WORDS = re.compile("字|テロップ|タイトル|見出し|フォント|上|下|左|右|中央|真ん中|色|[白黄桃赤青緑黒紫]$|ピンク|大き|小さ|太|細|明る|暗|表示|番|最初|最後|冒頭|末尾|前半|後半|全|元|[0-9]")


def _bare_swap(text):
    if "」" not in text and text.count('"') < 2:
        return None
    m = _BARE_SWAP.search(text)
    return m if m and not _NOT_WORDS.search(m[3]) else None


def _named(m):
    return m.group(1) or m.group(2) or ""


def _no_caption(words):
    return f"「{words}」という字幕は見つかりませんでした。何も変更していません。今の字幕を消すときは、「字幕を消して」と送ってください。"


def _no_caption_to_change(words):
    return f"「{words}」という字幕は見つかりませんでした。何も変更していません。字幕を決めるときは、字幕「こんにちは」のように送ってください。"


def _numbered(text):
    """番号つきの頼みが 2 つ以上ある文（1番を明るくして2番を暗く）を、(行, その番号への頼みの文) の並びに分ける。

    番号が 1 つ以下の文は None。番号を並べただけの所（1番と2番を、1番から3番を）は、あとに続く頼みを分け合う。
    頼みが無いまま終わる番号（…2番も）は、前の番号と同じ頼みにする。
    比べる相手の番号（1番を2番より明るく）と、変えないと書いた番号（2番はそのまま）は、頼みの対象から外す。
    """
    text = "".join(part if i%2 else _ordinals(part) for i,part in enumerate(re.split('(「[^」]*」|"[^"]*")',text)))
    marks = [m for m in re.finditer('「[^」]*」|"[^"]*"|'+_ROW,text)
             if m.group(1) and not re.match("目?"+_COMPARED,text[m.end():m.end()+6])]
    if len(marks) < 2:
        # 残った番号が 1 つなら、文の全部をその番号への頼みとして読む。
        return (int(marks[0].group(1))-1,[(int(marks[0].group(1))-1,text)]) if marks else None
    ends = [m.start() for m in marks[1:]]+[len(text)]
    rows = [int(m.group(1))-1 for m in marks]
    # 最初の番号の前に書いた語（まず、）は、最初の頼みに付ける。
    asks = [text[0 if i == 0 else m.start():end] for i,(m,end) in enumerate(zip(marks,ends))]
    rest = [text[m.end():end].removeprefix("目") for m,end in zip(marks,ends)]
    # 自分の頼みを持つ番号。持たない番号は、あとに続く頼みを使い、あとに無ければ前の頼みを使う。
    kept = [bool(_KEPT.fullmatch(words)) for words in rest]
    # 並べて書いた番号（1番と2番はそのまま）は、最後の番号と同じ扱いにする。
    for i in range(len(rest)-2,-1,-1):
        if kept[i+1] and (_ROW_LIST.fullmatch(rest[i]) or _ROW_SPAN.fullmatch(rest[i])):
            kept[i] = True
    own = [i for i,words in enumerate(rest)
           if not kept[i] and not _ROW_LIST.fullmatch(words) and not _ROW_SPAN.fullmatch(words)]
    # 変えないと書いた番号のすぐあとに頼みが続くとき（2番と3番はそのまま、明るくして）は、どれへの頼みか決められない。
    if any(kept) and not own or any(not kept[i] and _LEFT_ALONE.match(words+" ") for i,words in enumerate(rest)):
        raise _LeftAlone
    if not own:
        return None
    plan = []
    for i,row in enumerate(rows):
        if kept[i]:
            continue
        ask = asks[next((j for j in own if j >= i),own[-1])]
        plan.append((row,ask))
        if i+1 < len(rows) and _ROW_SPAN.fullmatch(rest[i]):
            plan += [(between,ask) for between in range(min(row,rows[i+1])+1,max(row,rows[i+1]))]
    return plan[0][0],plan


def _edit_numbered(movie, first, plan):
    """番号ごとの頼みを全部掛ける。1 つでも掛けられないときは、何も変えずに、どの番号かを伝える。"""
    asks = {}
    for row,ask in plan:
        if not 0 <= row < len(movie.clips):
            raise ValueError(f"{row+1}番のクリップはありません。何も変更していません。")
        if ask not in asks.setdefault(row,[]):
            asks[row].append(ask)
    edited,unread = {},[]
    for row in sorted(asks):
        try:
            edited[row] = edit_clip(movie.clips[row],"、".join(asks[row]))
        except ValueError as exc:
            if not str(exc).startswith("変更できませんでした"):
                raise
            unread.append((row,exc))
    if len(unread) == len(asks):
        raise unread[0][1]
    if unread:
        # 片方だけを掛けると、もう片方が捨てられたことに気付けない。
        raise ValueError("・".join(f"{row+1}番" for row,_ in unread)+"への指示を読み取れなかったため、何も変更していません。"
                         "番号ごとの指示は、「1番を明るく、2番を暗く」のように送ってください。")
    clips = tuple(c for i,clip in enumerate(movie.clips) for c in edited.get(i,(clip,)))
    return replace(movie,clips=clips),first


# BGM は、クリップではなく動画全体の設定。編集画面の「BGM」の「外す」と「BGM 音量」と同じ物を変える。
# クリップの音量として読むと、頼まれていない動画の音が変わるので、BGM の語に続く頼みはここで読み切る。
_MUSIC = re.compile('「[^」]*」|"[^"]*"|((?:BGM|音楽)(?:の?(?:音量|音|ボリューム))?(?:を|は|も(?!う|っと)|が|:|に|だけ)*)',re.I)
_MUSIC_OFF = ("(?:いら(?:ない|ん)|要ら(?:ない|ん)|不要|やめ|止め|とめ|なし|無し|外し|外す|オフ|off|解除|削除|消(?!さ)"
              "|ミュート|無音|なくし|無くし|なくす|無くす)")
_MUSIC_PICK = "(?:入れ|いれ|追加|付け|つけ|足し|選|変え|変更|替え|差し替え|かけ|あり|オン)"
_MUSIC_RAISE = _RAISE+("大きめ",)
# 「BGMが大きくて声が小さいので」「控えめなので」は、今の様子なので、頼みとして読まない。
_MUSIC_MOVE = "("+"|".join(_MUSIC_RAISE+("下げ","弱く","小さく","低く","小さめ","控えめ","絞っ","落とし","抑え"))+")(?!すぎ|過ぎ|(?<=く)て|(?<=め)(?:なの|なん|だ))"+_NOT_ASKED
_SOFTLY = "(?:もっと|もう少し|もうちょっと|少し|すこし|ちょっと|ちょい|かなり|さらに|だいぶ|ぐっと)?(?:だけ)?"
_MUSIC_WORD = re.compile("BGM|音楽",re.I)
NO_MUSIC = "BGM は入っていません。何も変更していません。動画そのものの音を変えるときは、「音量を下げて」「音を消して」と送ってください。"
PICK_MUSIC = "BGM の音楽は、編集画面の右にある「BGM」の「音楽を選ぶ…」から選んでください。"
MUSIC_SPEED = ("BGM だけの速さは変えられません。何も変更していません。"
               "クリップの速さを変えるときは、「2倍の速さにして」と送ってください。")


def edit_music(movie, text):
    """BGM への頼み（BGMを消して、BGMを下げて、BGMの音量を半分に）を読み、(変えた Movie, その頼みを外した文) を返す。

    BGM への頼みが無い文は None。BGM が入っていない動画では、何も変えずに、動画そのものの音の変え方を伝える。
    頼みが並んでいれば、あるだけ読み切る。読んだ所から先だけを探すので、何千も並べた文でも、時間は文字数に比例する。
    """
    read,start = None,0
    while found := _music_request(movie,text,start):
        movie,text,start = found
        read = movie,text
    return read


def _music_request(movie, text, start):
    """start から先の最初の BGM への頼みを読み、(変えた Movie, その頼みを外した文, 続きを探す位置) を返す。無ければ None。"""
    if not _MUSIC_WORD.search(text,start):
        return None
    m = next((m for m in _MUSIC.finditer(text,start) if m.group(1)),None)
    if not m:
        return None
    tail = text[m.end():]
    level = None
    if act := re.match(_MUSIC_OFF,tail,re.I):
        pass
    elif re.match(r"(?:今の|いまの|現在の)?(?:\d+(?:\.\d+)?倍|半分)(?:速|"+_OF_SPEED+")",tail):
        raise ValueError(MUSIC_SPEED)
    elif re.match(_SOFTLY+"(?:スロー|ゆっくり|速く|遅く)(?!.{0,2}フェード)",tail):
        raise ValueError(MUSIC_SPEED)
    elif act := re.match(r"(?:(\d+(?:\.\d+)?)?倍(?!速)|半分)",tail):
        level = round(movie.level*(.5 if act.group().endswith("半分") else float(act.group(1) or 2)))
    elif act := re.match(r"[+-]?(\d+)%?(?:だけ|ほど|くらい|ぐらい)?"+_MUSIC_MOVE,tail):
        level = movie.level+(int(act.group(1)) if act.group(2) in _MUSIC_RAISE else -int(act.group(1)))
    # 秒や番号の付いた数（BGMを3秒から、BGMを2番に）は、音量ではない。BGM の始まりや場所は、ここでは変えられない。
    elif act := re.match(r"([+-]?\d+)(?![\d.]|秒|番|本目|つ目|個|曲|倍速|カット目|分|フレーム|回)%?",tail):
        level = int(act.group(1))
    elif act := re.match(_SOFTLY+_MUSIC_MOVE,tail):
        level = movie.level+(10 if act.group(1) in _MUSIC_RAISE else -10)
    elif re.match(_SOFTLY+_MUSIC_PICK,tail):
        raise ValueError(PICK_MUSIC)
    else:
        return None
    if not movie.music:
        raise ValueError(NO_MUSIC)
    changed = replace(movie,music="") if level is None else replace(movie,level=bounded(level,0,100,"BGM の音量"))
    return changed,text[:m.start()]+"、"+tail[act.end():],m.start()+1


# BGM と動画の音を並べた頼み（BGMと音を小さくして、音もBGMも下げて）
_BOTH_NAMES = ("(?<![一-鿿の])(?:(BGM|音楽)(?:の?(?:音量|音))?(?:と|も|や|、)+(?:動画の)?(?:音量|音(?![声楽])|ボリューム)"
               "|(?:動画の)?(?:音量|音(?![声楽])|ボリューム)(?:と|も|や|、)+(BGM|音楽)(?:の?(?:音量|音))?)"
               "(?:を|も|は|の|両方|とも)*")
_BOTH_SOUNDS = re.compile(_BOTH_NAMES+"("+_MORE+"?"+_MOVE+"(?!し?(?:すぎ|過ぎ)))",re.I)
# 「上げたのを戻して」は、逆の向きに同じだけ動かす頼み。
_MOVED_BACK = re.compile(_MOVE_WORD+"し?た(?:の|分)?(?:を|は)?(?:元に)?戻")
# 理由や経緯の句の終わり（小さいので、上げたけど、聞こえないから、上げたのに）。「2秒から」の「から」は当てない。
_STORY_END = re.compile("(?:ので|のに|んで(?!す)|(?<=[いただるすん])から|けれど|けど)(?:も(?!っと|う|と))?[、,]?")
# 句の中にあると、頼みとして読み違える語
_STORY_WORD = re.compile(_MOVE_WORD+"|明る|暗|速|遅|スロー|ゆっくり|音|声|BGM|彩度|コントラスト|倍",re.I)
# 句の終わりが、済んだこと（上げた）か、今の様子（小さい、見える、派手な）のときだけ、理由や経緯として外す。
# 「したいんだ」「20でいい」「いらない」「するから」のように、句そのものが頼みのものは残す。
_STORY_TOLD = re.compile("(?:た|(?<!い)い|(?:すぎ|過ぎ|見え|感じ|聞こえ|割れ|て|ってい|てい)る|(?<!必要)(?<!不要)(?<!そう)(?<!無音)(?<!なし)(?<!オフ)な|(?:動画|映像|クリップ)(?:だ|の))(?:ん|の)?(?:です)?$")
_STORY_ASKS = re.compile("たい|ほし[いか]|欲し[いか]|くださ|下さい|お願い|頼|十分|大丈夫|かま[わい]な|構わな|問題な|理想|好み|好き|希望|予定|つもり|適切|(?:す|する)方向|(?:方|ほう)が(?:いい|良|きれい|見やす|聞きやす|合)|(?:い|要)らな|(?:ないと|なくては|なくちゃ|なければ)(?:いけな|ならな|だめ)|なきゃ|でき(?!な)|嬉し|うれし|(?:て|で)(?:も)?(?:いい|良い|よい)|(?:が|は)(?:いい|良い)な?$"
                         "|(?:し|上げ|下げ|消し|入れ|付け|かけ)て(?!い|しま|から|も|は|る|た)"
                         "|字幕|秒|前半|後半|冒頭|最初|最後|末尾|フェード|モノクロ|セピア|「|\"")
# 項目を引き継ぐときの、句の中の切れ目（音は良いけどBGMが、音が小さくてBGMが）
_STORY_CUT = re.compile("(?:ので|のに|けれど|けど)も?[、,]?|くて[、,]?|ままで|(?<=[いただる])から[、,]?|[、,]")
_STORY_ROW = re.compile("(?:[0-9一二三四五六七八九十]+(?:番目?|本目|カット目|つ目|個目)|全部|全体|すべて|全クリップ)")
_STORY_ITEM = re.compile("明るさ|彩度|コントラスト|音量|BGM(?:の?音量?)?|音楽|(?<![一-鿿の])音(?![楽声])|(?<=番の)音|ボリューム|(?:速度|スピード|速さ)",re.I)
_BARE_VALUE = r"\d+(?:\.\d+)?(?:%|パーセント|ポイント|倍)?(?:に(?:し|戻|変|設定)|まで|で(?:お願い|$))"
_BARE_ASK = re.compile("(?:さらに|もう(?:一段|1段)|あと少し|もうちょい|また)?("+_MORE+r"?)(?:(?:[+-]?\d+%?(?:だけ|ほど|くらい|ぐらい)?)?"+_MOVE+"|(?:もとに|元に)?(戻)|(消し|消す)|("+_BARE_VALUE+"))")
_ANY_ASK = re.compile(_MOVE_WORD+"|明るく|暗く|速く|遅く|スロー|ゆっくり|戻|消|[0-9]|字幕|カット|モノクロ|セピア|フェード|ノイズ")


def _story_items(told):
    """理由の句で、最後に話している項目を返す。声や足音のように分けられない音の話なら、項目は無いとする。"""
    for part in reversed(_STORY_CUT.split(told)):
        part = re.sub("(?:"+_STORY_ITEM.pattern+")より","",part,flags=re.I)  # 比べる相手（BGMより）は、頼みの項目ではない
        if items := list(dict.fromkeys(m.group() for m in _STORY_ITEM.finditer(part))):
            return part,items
        if re.search("速|遅|スロー|ゆっくり|暗|明る|動き|映像",part) or re.search("声|音",part) and "聞こえな" not in part:
            break
    return "",[]


def without_story(text):
    """理由や経緯の句（声が小さいので、20上げたけど）を外し、あとに続く頼みだけを残す。字幕の文は変えない。

    句の中の「上げた」「小さくて」「スローに見える」を頼みとして読むと、頼みと逆の向きに動く。
    あとの頼みに項目が無いとき（…小さいので上げて）は、句の中の項目と番号を引き継ぐ。
    """
    parts = re.split('(「[^」]*」|"[^"]*")',text)
    for i in range(0,len(parts),2):
        clauses = re.split("(?<=[、。,!])",parts[i])
        for j,clause in enumerate(clauses):
            ends = list(_STORY_END.finditer(clause)) if i == 0 or j else []
            if not ends:
                continue
            told,ask = clause[:ends[-1].start()],clause[ends[-1].end():]
            following = ask or (clauses[j+1] if j+1 < len(clauses) else "")
            rows = _STORY_ROW.findall(told)
            bare = _BARE_ASK.match(following)
            # 「彩度を上げたいので20上げて」は、あとの数が頼みの中身
            wished = bare and re.match(r"\d",following) and re.search(_MOVE_WORD+"(?:し?たい(?:ん)?|てと(?:言|い)われた|ないといけない)$",told)
            if (not _STORY_WORD.search(told) or len(rows) > 1 or not _ANY_ASK.search(ask+"".join(clauses[j+1:]))
                    or not wished and (_STORY_ASKS.search(told) or not _STORY_TOLD.search(told))):
                continue
            head = rows[0]+"の" if rows and not _STORY_ROW.search(following) else ""
            if bare:
                part,items = _story_items(told)
                moves = re.findall(r"(\d*)(?:%|パーセント|ポイント)?分?"+_MOVE_WORD,part)
                paced = bare[5] and "倍" in bare[5] and not items and re.search("速|遅|スロー|ゆっくり",told)
                # 「音がないので2倍にして」の倍は、再生の速さ。量の大小を言っている句だけ、その項目の倍として読む。
                sized = not (bare[5] and "倍" in bare[5]) or re.search("小さ|大き|低|高|うるさ|弱|強|薄|濃|足り",part)
                if not (items and sized) and not paced or bare[3] and not moves:
                    continue
                if items:
                    head += "と".join("音量" if bare[5] and item == "音" else item for item in items)+"を"
                if bare[3]:
                    following = moves[0][0]+("下げ" if moves[0][1] in _RAISE else "上げ")+following[bare.end():]
                elif items:
                    following = following[bare.start(1):]
            if ask:
                clauses[j] = head+following
            else:
                clauses[j],clauses[j+1] = "",head+following
        parts[i] = _MOVED_BACK.sub(lambda m:"下げ" if m[1] in _RAISE else "上げ","".join(clauses))
    return "".join(parts)


def _split_sounds(text):
    """BGM と動画の音を並べた頼みを、2 つの頼みに書き直す。片方だけを読むと、もう片方が黙って消える。字幕の文は変えない。"""
    return "".join(part if i%2 else _BOTH_SOUNDS.sub(lambda m:f"{m[1] or m[2]}を{m[3]}、音量を{m[3]}",part)
                   for i,part in enumerate(re.split('(「[^」]*」|"[^"]*")',text)))


_HALF = re.compile("(前半|後半)(?:部分?|分)?")
_CUT_HALF = re.compile("(前半|後半)(?:部分?|分)?(?:を|は|だけ)*"+_CUT_VERB+"(?:し(?=て))?(?:て)?")
_BOTH_HALVES = re.compile("(?:前半|後半)(?:も|と|、|,|・|や)+(?:前半|後半)")
# 選んでいるクリップだけを名指しする言い方。「この動画」「このシーン」は、前半と後半に分ける前の全体を指すので含めない。
_CHOSEN_WORDS = ("(?:(?:この|その|今の|いまの|現在の)(?:クリップ|カット)"
                 "|(?:選んだ|選んでいる|選んでる|選択中の?|選択した|選択している|選択してる|選択されている|選択された|選択)(?:クリップ|カット|動画|映像|シーン|場面|素材)?)")
_CHOSEN_CLIP = re.compile(_CHOSEN_WORDS+"(?:の|は|を|で|、|,)*(?:うち)?$")
_BEFORE_REASON = re.compile(".*(?:ので|から|ため|けど|けれど|のに)(?:、|,)?")
# クリップを丸ごと切り取る頼み（2番をカット）
_CUT_CLIP = re.compile(r"(\d{1,4})番目?(?:のクリップ)?(?:を|は)?(?:丸ごと|まるごと|全部)?"+_CUT_VERB+"(?:し|て|って)?(?:て|たい|といて|ておいて)?(?:ください|下さい|ほしい|欲しい|くれ|ね|もらえますか|お願い|お願いします)?(?:です)?[。!?]*")
_CUT_CLIP_ALONG = re.compile(r"(?:^|[、。,]|(?<=て))\d{1,4}番目?(?:のクリップ)?(?:を|は|も)?(?:丸ごと|まるごと|全部)?(?:カット|削除)(?:して|[、。,]|$)")
_OTHER_HALF = re.compile("^(?:残り(?:の(?:半分|部分|ほう|方))?|もう半分|もう片方|もう一方|反対側)(?=[をはもにの])(?!の(?:BGM|音楽))",re.I)
# 触らない側を書いた句（後半はそのままで明るくして）。書いた側だけを変えると、頼みと逆になる。「前半をそのまま2倍速に」は当てない。
_KEPT_HALF = re.compile("(前半|後半)(?:の?(?:部分?|分|ほう|方|ところ|所|クリップ|シーン|動画|映像|パート|箇所)|側)?(?:だけ|のみ)?(?:については|には|[はもを])?、?"
                        "(?:何も|一切|全く|まったく|やっぱり|やはり|もう|特に|ちょうど|十分|これで|このままで)*(?:今の|いまの|元の|もとの|現状の|この|その)?"
                        "(?:まま(?=[でに残が、。]|$)(?:で(?:いい|良い|よい|OK|大丈夫)|にして(?:おいて)?|残して|でお願いします|で|に)?|(?:触ら|さわら|いじら|変え)(?:ずに?|ないで|な(?:くて|い)(?:で)?(?:いい|良い|よい|OK)?(?=ので|から|けど|です|、|。|$))|(?:キープ|(?:現状)?維持)(?:して|で)|(?:いい|良い|よい|OK|オーケー|大丈夫|問題ない|問題無い|問題ありません)(?:です|な)?(?=ので|から|けど|、|。|$))"
                        "(?:です)?(?:ので|から|けど)?[、。]?",re.I)
# 前半・後半が、理由の句にだけある文（後半が長いので最後の1秒をカット）
_HALF_REASON = re.compile("^(?:(?!して|くて)[^、。])*(?:前半|後半)(?:(?!して|くて)[^、。])*(?:ので|ため|けど|けれど|のに)、?")
_ALL = "全部|全体|すべて|全て|全クリップ"
_SPLIT_ALL = re.compile(r"(?:"+_ALL+r")(?:のクリップ)?(?:を|は)?[\d.]+秒(?:で|に)?分割(?:して|したい)?(?:です|ください|下さい|ほしい|欲しい|ほしいです|お願いします)?[。!]*")
_END_HALF = re.compile(r"(?:一番|1番|いちばん)?(最初|先頭|最後|末尾|最終|ラスト)の(?:クリップ|動画|映像|素材|カット)の?(?=前半|後半|[\d.]+秒)")
# 端の秒を切るだけの文。「だけにして」「以外をカット」のように、残す側を頼む文は当てない。
_OUTER_CUT = re.compile(r"(?:(?:この|その)?(?:動画|映像)の?)?(?:最初|冒頭|先頭|始め|はじめ|頭|出だし|最後|終わり|おわり|ラスト|末尾|お尻)(?:の|を|から)?[\d.一二三四五六七八九十]+秒(?:間|ぶん|分)?"
                        "(?:の?(?:部分|ところ))?(?:を|は|だけ)*"+_CUT_VERB+"(?:し|て|って)?(?:て|たい|といて)?(?:ください|下さい|ほしい|欲しい|お願いします)?[。!]*")
_WHICH_PIECE = ("前半（{a}番）と後半（{b}番）に分けてあるため、どこを変えるかを決められません。何も変更していません。"
                "「{b}番をカット」「{b}番の最後の1秒をカット」のように、番号で送ってください。秒は、その番号のクリップの始まりから数えます。")
# 選んでいるクリップとは別の物や、2 つ以上を指す言い方。ほかの語（動画が長いので）は、どのクリップかを変えない。
_NAMES_CLIP = re.compile(r"(?:最後|最初|最終|先頭|末尾|次|前|後ろ|隣|となり|もう(?:一|1|ひと)つ|\d+(?:つ|本)|[二三四五]つ)の(?:クリップ|動画|映像|素材|カット|シーン|場面)"
                         r"|両(?:方|者|クリップ|動画)|いずれ|どれ|各々|おのおの|(?:一|1|ひと)(?:つ|本)ずつ|(?:つ|本)とも|全員|毎回|[A-Za-z0-9]\.[A-Za-z0-9]{2,4}の")
# 後半の最後、前半の最初は、クリップの終わりと始めの頼みと同じ
_HALF_SECONDS = re.compile(r"(?:前半|後半)(?:部分?|分)?の?(?=(?:最後|終わり|おわり|ラスト|末尾|お尻|冒頭|最初|先頭|始め|はじめ|頭|出だし)(?:の|を)?[\d.一二三四五六七八九十]+秒|[\d.]+秒(?:目|間)?(?:から|まで|以降|以前|より|[~〜]))")
_HALF_EDGE = re.compile(r"後半の?(?:最後|終わり|おわり|ラスト|末尾)(?:の|を)?\d|前半の?(?:冒頭|最初|先頭|始め|はじめ|頭)(?:の|を)?\d")
_WHICH_CLIP = "どのクリップの前半と後半かを決められません。何も変更していません。「2番の後半を暗くして」のように、番号で 1 つずつ送ってください。"
# どのクリップの前半と後半かを、選んでいる 1 つに決められない言い方。「前半も後半もそれぞれ」のように、半分を受ける物は当てない。
_EACH = re.compile("各(?=[一-鿿ァ-ヶー])|それぞれの?(?=クリップ|動画|映像|素材|カット|シーン|場面|区間|ビデオ|ムービー|前半|後半)|(?:クリップ|動画|映像|素材|カット|シーン|場面|区間|ビデオ|ムービー)(?:ごと|毎)|全ての?(?=クリップ|動画|映像|素材|カット|シーン|場面|区間|ビデオ|ムービー|前半|後半)"
                   "|(?:両方|他|ほか|別|残り)の(?=クリップ|動画|映像|素材|カット|シーン|場面|区間|ビデオ|ムービー|前半|後半)|(?:どれ|どちら)も(?=前半|後半)|どの[^、。]{1,6}も|みんな")
_HALF_ONLY = "前半だけ、後半だけの頼みは、ほかの頼みや、秒、「全部」の指定と一緒には読み取れません。何も変更していません。「前半だけ暗くして」のように、1 つずつ送ってください。"


@dataclass
class Halves:
    """前半と後半に分けたクリップの組。続けて送った「後半だけ明るく」で、分けた物をさらに半分にしないために使う。

    組の印（Clip.halves）には、分けたときの始まり、分かれ目、終わり、速度と、「1番の前半」のように番号を書いて分けたかを書く。
    2 つが並んでいて、どちらも印の範囲の中にあるときだけ組とする（端を切ったあとも組のまま）。手で分けた、範囲を広げた、間に入れたあとは使われない。
    """
    place: str = ""      # 返事に書く、どこに掛けたかの文

    @staticmethod
    def mark(first, second, named):
        """分けたばかりの 2 つに、組の印を付ける。"""
        text = f"{first.start}|{first.end}|{second.end}|{first.speed}|{int(named)}"
        return replace(first,halves=text),replace(second,halves=text)

    @staticmethod
    def read(movie, front):
        """front 番目（0 から）と次が組なら、(番号を書いて分けたか, 分ける前の速度, 始まり, 分かれ目, 終わり)。違えば None。"""
        if not 0 <= front < len(movie.clips)-1:
            return None
        a,b = movie.clips[front:front+2]
        found = re.fullmatch(r"(\d+)\|(\d+)\|(\d+)\|(\d(?:\.\d+)?)\|([01])",a.halves)
        if not found or a.halves != b.halves or a.path != b.path or not .5 <= float(found[4]) <= 2:
            return None
        start,middle,end = (int(found[i]) for i in (1,2,3))
        if not (start <= a.start < a.end <= middle <= b.start < b.end <= end):
            return None
        return found[5] == "1",float(found[4]),start,middle,end

    def named(self, movie, front):
        return (self.read(movie,front) or (False,))[0]

    def find(self, movie, row):
        """選んでいるクリップ row を含む組の、前半の番号（0 から）。無ければ None。"""
        return next((front for front in (row,row-1) if self.read(movie,front)),None)

    def tell(self, movie, front, sides, again, done="に掛けました。"):
        """sides（0 が前半、1 が後半）に掛けたことを、番号と、分ける前のクリップでの秒の範囲で書く。"""
        _,speed,start,middle,end = self.read(movie,front)
        a,b = (middle-start)/speed/1000,(end-middle)/speed/1000
        spans = ((0,a),(a,a+b))
        self.place = ("先に分けた" if again else "")+"と".join(
            f"{'前後'[side]}半（{front+side+1}番、分ける前のクリップの {spans[side][0]:.2f}〜{spans[side][1]:.2f} 秒）" for side in sides)+done


def halves_notice(movie, row, text, halves=None):
    """前半と後半への頼みを 1 つの文に書いたときの断り。例の向きは、頼まれた向き（text）に合わせる。"""
    asked = [re.search(side+"[^、。前後]{0,8}(明る|暗)",text) for side in ("前半","後半")]
    first,second = (m[1]+"く" if m else "" for m in asked)
    first = first or ("暗く" if second != "暗く" else "明るく")
    second = second or ("明るく" if first == "暗く" else "暗く")
    rows = re.findall(_ROW,_ordinals(text))
    if len(set(rows)) > 1:
        return _WHICH_CLIP
    number = f"{rows[0]}番の" if len(set(rows)) == 1 else ""
    if halves and halves.find(movie,row) is not None:
        return "前半と後半は、1 つずつ送ってください。何も変更していません。"\
               f"「{number}前半だけ{first}して」のあとに「{number}後半だけ{second}して」のように送れます。"
    return HALVES_NOTICE.format(number=number,first=first,second=second)


def _cut_split_half(movie, front, text, clean, halves):
    """先に分けた前半か後半の、片方のクリップを切り取る。"""
    sides = {m[1] for m in _CUT_HALF.finditer(clean)}
    rest = re.sub("(?:前半|後半)(?:を|は|だけ)*残し","",_CUT_HALF.sub("",clean))
    if len(sides) > 1:
        raise ValueError("前半と後半の両方を切り取ると、クリップが残りません。何も変更していません。")
    if _HALF.search(rest) or re.search(r"全部|全体|すべて|全クリップ|\d秒",rest) or re.search('[「"]',text) or _reads(movie.clips[front],rest):
        raise ValueError(_HALF_ONLY)
    side = int(sides == {"後半"})
    halves.tell(movie,front,(side,),True,"を切り取りました。")
    left = movie.clips[front+1-side]
    if not side:  # 残る後半は、前のクリップとのつなぎ方を引き継ぐ
        left = replace(left,join=movie.clips[front].join,overlap_ms=movie.clips[front].overlap_ms)
    return replace(movie,clips=movie.clips[:front]+(left,)+movie.clips[front+2:]),front


def _set_pair_fade(movie, front, faded, halves):
    """分けたあとも、フェードは分ける前のクリップの始めと終わりに掛ける。"""
    first,second = movie.clips[front:front+2]
    halves.tell(movie,front,(0,1),True)
    fade = dict(fade=faded.fade,fade_side=faded.fade_side)
    pieces = replace(first,**fade),replace(second,**fade,fade_through=True)
    return replace(movie,clips=movie.clips[:front]+pieces+movie.clips[front+2:])


def _edit_in_half(movie, row, text, halves):
    """先に分けた組への「後半の最後の1秒をカット」を、その側のクリップの中の秒として掛ける。当てはまらない文は None。"""
    clean = _ordinals(re.sub('「[^」]*」|"[^"]*"',"",text))
    front = halves.find(movie,row)
    sides = _HALF.findall(clean)
    if front is None or len(sides) != 1 or re.search(_ROW,clean) or not (found := _HALF_SECONDS.search(_QUOTED.sub(lambda m:"「"*len(m[0]),text))):
        return None
    told = _BEFORE_REASON.sub("",clean[:clean.index(sides[0])])
    if not re.fullmatch("(?:(?:この|その)?(?:動画|映像|シーン|場面|素材|ビデオ|ムービー|クリップ)の?)?",told) or re.search("全部|全体|すべて|全て|全クリップ",clean) or _EACH.search(clean):
        return None
    return _edit_whole(movie,front+int(sides[0] == "後半"),text[:found.start()]+text[found.end():])


def _pair_notice(front):
    return _WHICH_PIECE.format(a=front+1,b=front+2)


def _keep_pair(before, result, row, text, halves):
    """先に分けた組を選んだままの頼み（result）で、動画の途中が切れたり暗くなったりしないようにする。

    分けたことを忘れて送った頼み（最後の1秒をカット、3秒から4秒を暗く）は、分ける前の動画の秒のつもりかもしれない。
    番号も前半・後半も書かずに組の範囲を変える頼みは断り、フェードは組の両方に掛ける。
    """
    movie,chosen = result
    clean = _ordinals(_QUOTED.sub("",text))
    front = halves.find(before,row)
    if front is None and re.search(_ALL,clean) and not _SPLIT_ALL.fullmatch(clean) and movie != before:
        # 全部のクリップの端を切ると、組のつなぎ目の側も切れて、元は 1 本の動画の途中が抜ける。
        for at in range(len(before.clips)-1):
            old = [(c.path,c.start,c.end) for c in before.clips[at:at+2]]
            if halves.read(before,at) and not any([(c.path,c.start,c.end) for c in movie.clips[i:i+2]] == old for i in range(len(movie.clips)-1)):
                raise ValueError(_pair_notice(at))
    if front is None or movie == before or re.search(_ROW+"(?!目?(?:最初|冒頭|先頭|始め|はじめ|頭|出だし|最後|終わり|おわり|ラスト|末尾|お尻))",clean):  # 「1番最後の1秒」は、一番最後の変換違いかもしれない
        return result
    old = before.clips[front:front+2]
    spans = lambda clips:[(c.path,c.start,c.end) for c in clips]
    # 後ろのクリップだけを切った、分けた頼みは、組に関わらない。前のクリップの数が変わったときは、その分ずらして比べる。
    places = [i for i in range(len(movie.clips)-1) if spans(movie.clips[i:i+2]) == spans(old)]
    if not places:
        side = row-front
        new = movie.clips[front:front+2]
        outer = (len(movie.clips) == len(before.clips) and _OUTER_CUT.fullmatch(_BEFORE_REASON.sub("",clean))
                 and spans(new)[1-side] == spans(old)[1-side]
                 and (new[0].end == old[0].end if side == 0 else new[1].start == old[1].start))
        if not outer:
            raise ValueError(_pair_notice(front))
        return result
    if re.search(_CHOSEN_WORDS+"|全部|全体|すべて|全て|全クリップ",clean):
        return result
    at = places[0]
    fade = movie.clips[at+row-front].fade
    if "フェード" in clean and fade != before.clips[row].fade and fade != movie.clips[at+front+1-row].fade:
        return _set_pair_fade(movie,at,movie.clips[at+row-front],halves),chosen
    if movie.clips[at+row-front] != before.clips[row] and movie.clips[at+front+1-row] == before.clips[2*front+1-row]:
        halves.tell(movie,at,(row-front,),True)
    return result


def _edit_half(movie, row, text, halves):
    """「前半だけ暗く」のように、クリップの前半か後半だけへの頼みを掛ける。前半と後半の頼みが無い文は None。

    全体に掛けると、頼んでいない側まで変わる。どちらか片方だと決められない文は、何も変えずに断る。
    分けたばかりの 2 つのクリップがあれば、分け直さずに、その前と後ろに掛ける。
    """
    clean = _ordinals(re.sub('「[^」]*」|"[^"]*"',"",text))
    found = list(_HALF.finditer(clean))
    if not found:
        return None
    rows = re.findall(_ROW,clean)
    if chosen := rows[0] if len(rows) == 1 and re.search(_ROW,clean[:found[0].start()]) else None:
        row = int(chosen)-1
    if chosen:
        front = row if halves.named(movie,row) else None
    else:
        front = None if rows else halves.find(movie,row)
        if front is not None and _CHOSEN_CLIP.search(clean[:found[0].start()]) and _reads(movie.clips[row],text):
            # 選んでいる片方をさらに半分にするのか、分ける前のクリップの半分なのかを決められない。
            raise ValueError(_pair_notice(front))
    told = _BEFORE_REASON.sub("",clean[:found[0].start()])  # 理由の句（次の動画につなげたいので）の語は、どのクリップかを変えない
    if len(movie.clips) > 1 and 0 <= row < len(movie.clips) and _reads(movie.clips[row],text):
        if _EACH.search(told+clean[found[0].start():]):
            raise ValueError(_WHICH_CLIP)
        # 「全部のクリップの後半をカット」は、edit_clip の側が全部に掛ける。
        if not (chosen or rows or _CHOSEN_CLIP.search(told) or re.search("全部|全体|すべて|全クリップ",told)) and _NAMES_CLIP.search(told):
            raise ValueError(_WHICH_CLIP)
    if front is None and _HALF_EDGE.search(clean):
        return None
    if (reason := _HALF_REASON.match(clean)) and re.search(r"\d秒",clean[reason.end():]) and not _HALF.search(clean[reason.end():]):
        return None
    if _CUT_HALF.search(clean) and (re.search("BGM|音楽",clean,re.I) or re.search(_ALL,clean) and re.search(r"\d秒",clean)):
        raise ValueError(_HALF_ONLY)  # 半分のカットを読むと、BGM と秒への頼みが掛からない
    if _CUT_HALF.search(clean) and re.search(_ALL,clean[found[0].end():]):
        if len(movie.clips) == 1:
            return None  # クリップが 1 つなら、「全部」がどこに掛かっても同じになる
        raise ValueError(_HALF_ONLY)  # 「全部明るく」の全部が、カットにも掛かってしまう
    if front is None and 0 <= row < len(movie.clips) and len(found) == 1 and _HALF_SECONDS.search(_QUOTED.sub("",text)):
        try:
            _edit_whole(movie,row,text)
        except ValueError as exc:
            if str(exc).startswith("変更できませんでした"):
                return None
        long = movie.clips[row].duration
        span = re.search(_RANGE,clean)
        if found[0][1] == "前半" and span and float(span[2]) <= long/2:
            return _edit_whole(movie,row,_HALF_SECONDS.sub("",text,count=1))  # 前半の秒は、クリップの始まりから数えた秒と同じ
        raise ValueError(f"半分の中の秒は、そのままでは読み取れません。何も変更していません。{row+1}番の前半は 0〜{long/2:.2f} 秒、後半は {long/2:.2f}〜{long:.2f} 秒です。"
                         f"「{row+1}番の0.5秒から1.5秒をカット」のように、クリップの始まりから数えた秒で送ってください。")
    if _CUT_HALF.search(clean):
        # 分けていないクリップの前半か後半を切る頼みは、edit_clip が読む。
        return None if front is None else _cut_split_half(movie,front,text,clean,halves)
    if not 0 <= row < len(movie.clips):
        raise ValueError("対象のクリップを選択してください。")
    # 分けた組があるときは、頼まれた側のクリップで読む。前半の値（音量 0 など）で、後半への頼みを断らない。
    clip = movie.clips[row if front is None else front+all(m[1] == "後半" for m in found)]
    if edit_music(movie,text):
        raise ValueError("BGM は、前半だけ、後半だけのように分けて変えられません。BGM の頼みは、別に送ってください。何も変更していません。")
    if not _reads(clip,text):
        return None  # 情景の文（前半は晴れ、後半は雨）は、読めない文として扱う
    both = len({m[1] for m in found}) > 1
    if both:
        if not _BOTH_HALVES.search(clean):
            raise ValueError(halves_notice(movie,row,clean,halves if front is not None else None))
        if front is None:
            return None  # 前半も後半も、は、クリップの全体への頼み
    places = [m for m in re.finditer('「[^」]*」|"[^"]*"|(前半|後半)(?:部分?|分)?',text) if m[1]]
    place = places[0]
    if both:
        text = text[:place.start()]+text[places[-1].start():]
        place = _HALF.search(text,place.start())
    before,action = text[:place.start()],text[place.end():]
    changed = edit_clip(clip,spread(action))  # 読めない頼みは、ここで断る
    if re.match("(?:だけ|のみ)?(?:と(?:同じ|一緒)|より|みたい|のよう|くらい|ぐらい|に(?:合わせ|向|かけ)|から|まで|以外|(?:で|じゃ)(?:は)?な)",action):
        raise ValueError("前半と後半のどちらを変えるかを決められません。何も変更していません。「前半だけ暗くして」のように送ってください。")
    if front is not None and re.search(r"\d秒",clean) and not rows:
        raise ValueError(_pair_notice(front))
    if len(rows) > bool(chosen) or re.search(r"全部|全体|すべて|全クリップ|\d秒",clean):
        raise ValueError(_HALF_ONLY)
    if "フェード" in clean and len(changed) == 1 and replace(changed[0],fade=clip.fade,fade_side=clip.fade_side,join=clip.join) == clip:
        if front is None or "クロス" in clean:
            return None  # フェードはクリップの端に掛かるので、区間に分けない
        return _set_pair_fade(movie,front,changed[0],halves),row
    wanted = re.sub("^(?:を|は|も|だけ|の)*","",action)
    # 2 つ目の頼みがある文（前半を暗くして音を消して）は、2 つ目も同じ側だけなのか、全体なのかを決められない。
    several = sum(_reads(clip,ask) for ask in re.split("[、。,]|(?<=て)",wanted)) > 1
    if "フェード" in clean or len(changed) > 1 or _TRIM.match(wanted) or re.match("残し",wanted) or several or _reads(clip,before):
        raise ValueError(_HALF_ONLY)
    again = front is not None
    front = front if again else row
    pieces = list(movie.clips[front:front+2] if again
                  else Halves.mark(*split_through(clip,(clip.start+clip.end)//2),bool(chosen)))
    old,sides = tuple(pieces),(0,1) if both else (int(place[1] == "後半"),)
    for side in sides:
        pieces[side] = edit_clip(pieces[side],spread(action))[0]
    if tuple(pieces) == old:
        return movie,front+sides[0] if again else row  # 値が同じなら、分けただけの変更を残さない
    split = replace(movie,clips=movie.clips[:front]+old+movie.clips[front+1+again:])
    halves.tell(split,front,sides,again)
    return replace(split,clips=split.clips[:front]+tuple(pieces)+split.clips[front+2:]),front+sides[0]


def split_through(clip, point):
    """clip を分ける。フェードは、あとから付けたときも、分ける前の始めと終わりにだけ掛かるようにする。"""
    first,second = clip.split(point)
    return first,replace(second,fade_through=True)


def _reads(clip, ask):
    """ask だけを送ったときに、クリップへの頼みとして読めるか。値が範囲の外でも、読めたと数える。"""
    try:
        edit_clip(clip,ask)
    except ValueError as exc:
        return not str(exc).startswith("変更できませんでした")
    return True


def plain_words(text):
    """数と理由の句、BGM と音の並びの書き方を、edit_clip と edit_music が読む形にそろえる。"""
    text = "".join(part if i%2 else re.sub("(前|後ろ)の?半分(?!の?(?:音|明|彩|コン|速))",lambda m:"前半" if m[1] == "前" else "後半",part)
                   for i,part in enumerate(re.split('(「[^」]*」|"[^"]*")',closed_quotes(text))))
    return _split_sounds(without_story(_written_numbers(_plain_seconds(_short_numbers(text)))))


# 最初か最後のクリップへの頼み 1 つ（最初の動画の音を消して、ラストのクリップを明るく）。
# 句の全体がこの形に合うときだけ、名指しを変えるクリップとして読む。見本、理由、済んだこと、変えないクリップとして
# 書いた名前は、言い方に切りが無いので、除く語を並べずに、合わない文は選んでいるクリップへの頼みのまま渡す。
_END_REQUEST = ("(?:じゃあ|では|まず|次に|次は|あと|すみません|すいません)?、?"
                "(?P<end>(?:最初|先頭|最後|末尾|ラスト)の(?:クリップ|動画))(?:"
                "(?:だけ)?[をは](?:もう少し|もっと|少し|ちょっと)?(?:明る|暗)く(?:して)?"
                "|(?:だけ)?[をは]モノクロに(?:して)?"
                "|の明るさを(?:上げて|下げて)"
                "|の音を(?:消して|(?:小さく|大きく)(?:して)?)"
                "|の音量を(?:上げて|下げて)"
                "|に字幕「[^」]*」を(?:入れて|付けて|つけて)"
                r"|(?:の(?:最初|最後)の\d+(?:\.\d+)?秒)?を(?:カット|削除)(?:して)?)")
_REQUEST_END = "(?:(?<=て)(?:ください|下さい|ほしい|欲しい))?"
_END_REQUESTS = re.compile(_END_REQUEST+_REQUEST_END+"(?:[、。!]?"+_END_REQUEST.replace("<end>","<second>")+_REQUEST_END+")?[。!]?")


def name_ends(movie, text):
    """「最初の動画の音を消して」の「最初の動画」を、「1番」に直す。直さないと、選んでいるクリップに掛かる。

    文の全体が、最初か最後のクリップへの頼み 1 つか 2 つの形に合うときだけ直す。合わない文は、そのまま返す。
    クリップが 1 つなら、どう呼んでも同じなので、そのまま返す。
    """
    if len(movie.clips) < 2 or not (m := _END_REQUESTS.fullmatch(text)):
        return text
    read,start = "",0
    for name in ("end","second"):
        if m[name]:
            place = 0 if m[name].startswith(("最初","先頭")) else len(movie.clips)-1
            # 前半と後半に分けた組の片方は、分ける前の動画のことかもしれないので、番号で聞き直す。
            if (front := Halves().find(movie,place)) is not None:
                raise ValueError(_pair_notice(front))
            read += text[start:m.start(name)]+f"{place+1}番"
            start = m.end(name)
    return read+text[start:]


def edit_movie(movie, row, text, halves=None):
    """text の頼みを掛けた (Movie, 選ぶクリップ) を返す。halves には、前半と後半に分けた組と、掛けた所を書き込む。"""
    text = plain_words(text)
    halves = halves or Halves()
    if whole := _CUT_CLIP.fullmatch(text):
        place = int(whole[1])-1
        if not 0 <= place < len(movie.clips):
            raise ValueError(f"{whole[1]}番のクリップはありません。いまは {len(movie.clips)} 番までです。何も変更していません。")
        if len(movie.clips) == 1:
            raise ValueError("クリップは 1 つだけなので、切り取ると動画が残りません。何も変更していません。")
        halves.place = f"{whole[1]}番のクリップを切り取りました。"
        left = movie.clips[:place]+movie.clips[place+1:]
        if row == place:  # 選んでいたクリップを切り取ったときは、同じ動画の残りを選ぶ
            same = [i for i in (place-1,place) if 0 <= i < len(left) and left[i].path == movie.clips[place].path]
            return replace(movie,clips=left),same[0] if same else min(place,len(left)-1)
        return replace(movie,clips=left),row-(row > place)
    if _CUT_CLIP_ALONG.search(_ordinals(_QUOTED.sub("",text))):
        raise ValueError("番号のクリップの切り取りと、ほかの頼みは、1 つずつ送ってください。何も変更していません。「2番をカット」とだけ送ると、2番を切り取ります。")
    if (front := halves.find(movie,row)) is not None:
        # 分けたあとの「残りを明るく」は、選んでいない側のこと
        text = _OTHER_HALF.sub("後半" if row == front else "前半",text)
    bare = _ordinals(_QUOTED.sub("",text))
    kept = _KEPT_HALF.search(bare)
    if kept:  # 触らない側が書いてある
        rest = text.replace(kept[0],"",1)
        if kept[0] in text and not _BOTH_HALVES.search(bare) and {m[1] for m in _HALF.finditer(_QUOTED.sub("",rest))} == {"前半" if kept[1] == "後半" else "後半"}:
            return edit_movie(movie,row,rest.strip("、。"),halves)  # 前半はそのままで後半をカット
        raise ValueError("「そのまま」の付いた頼みは読み取れません。何も変更していません。変えたい側だけを「前半だけ明るくして」のように送ってください。")
    if keeps := re.search(_RANGE+"(?:の?(?:部分|ところ|区間|間|あいだ))?だけ(?:を|は)?残",bare):
        if not _KEEPS_RANGE.search(bare) or not _BEFORE_KEEPS.fullmatch(bare[:keeps.start()]) or _QUOTED.search(text) or len(movie.clips) > 1 and re.search(_ALL,bare):
            raise ValueError("区間だけを残す頼みは、ほかの頼みと分けて「1秒から2秒だけ残して」のように 1 つずつ送ってください。何も変更していません。")
    if re.search(_RANGE+"(?:の?(?:間|区間|部分|ところ))?以外",bare) and not re.search(_CUT_VERB+"|消して|いら|要ら|不要",re.sub("[音字色].{0,4}消して","",bare)):
        raise ValueError("「以外」の付いた秒の頼みは読み取れません。何も変更していません。変えたい区間を「0秒から1秒を暗く」のように、1 つずつ送ってください。")
    if re.search(_RANGE+"(?:の?(?:間|区間|部分|ところ))?(?:以外|(?:を|は|だけ)*残し.{0,4}"+_CUT_VERB+")",bare):
        raise ValueError("「以外」の付いた秒の頼みは読み取れません。何も変更していません。残したい区間を「1秒から2秒だけ残して」のように送ってください。")
    # 「最後のクリップの後半」は、1 つに決まるので、そのクリップへの頼みとして読む。先に分けた組の片方のときは、番号で聞き直す。
    end = _END_HALF.match(text)
    if end and len(movie.clips) > 1:
        rest = _QUOTED.sub("",text[end.end():])
        if len(_HALF.findall(rest)) > 1 or "クリップ" in rest or re.search(_ROW,rest):
            raise ValueError(_WHICH_CLIP)
        place = 0 if end[1] in ("最初","先頭") else len(movie.clips)-1
        if (front := halves.find(movie,place)) is not None:
            raise ValueError(_pair_notice(front))
        return edit_movie(movie,place,text[end.end():],halves)
    if half := _edit_in_half(movie,row,text,halves) or _edit_half(movie,row,text,halves):
        return half
    try:
        result = _edit_whole(movie,row,text)
    except ValueError as exc:
        front = halves.find(movie,row)
        if front is not None and re.search("範囲を確認|秒数を確認|秒以上残して",str(exc)) and not re.search(_ROW,_ordinals(_QUOTED.sub("",text))):
            raise ValueError(_pair_notice(front)) from None
        raise
    return _keep_pair(movie,result,row,text,halves)


def _edit_whole(movie, row, text):
    """前半だけ、後半だけではない頼みを掛けた (Movie, 選ぶクリップ) を返す。"""
    text = spread(text)
    if m := re.search(_RANGE+"(?:の(?:間の?)?|は)?(?:BGM|音楽)",_QUOTED.sub("",text),re.I):
        raise ValueError("BGM は、秒の範囲を決めて変えられません。BGM と秒の指定は、別々に送ってください。何も変更していません。")
    text = _edge_range(movie,row,_open_range(movie,row,text))
    # BGM への頼みは、先に読み切る（1 つ読むたびに自分を呼び直すと、頼みを何百も並べた文で、呼び出しの深さの上限に当たる）。
    if music := edit_music(movie,text):
        # 同じ文のほかの頼み（BGMを消して明るく）も掛ける。ほかに頼みが無ければ、BGM だけを変える。
        try:
            return _edit_clips(music[0],row,music[1])
        except _LeftAlone:
            raise
        except ValueError as exc:
            if not str(exc).startswith("変更できませんでした"):
                raise
            return music[0],row
    return _edit_clips(movie,row,text)


# 最初や最後の秒数（冒頭1秒、最後の2秒間）
_EDGE = re.compile(r"(冒頭|最初|先頭|末尾|最後)(?:の|を|も|んとこ|のとこ|のところ)?(\d+(?:\.\d+)?)秒(?:間|ぶん|分(?!割))?")
_KANJI_EDGE = re.compile("((?:冒頭|最初|先頭|末尾|最後)の?)([一二三四五六七八九十])(?=秒)")
# 区間を切り取る言い方。音や字幕が相手のとき（音を消して、字幕を外して）は、切り取りではない。
_TRIM = re.compile("("+_CUT_VERB+")|[消省][しくいす]|捨て|いら|要ら|不要|飛ば|とばし|スキップ|取り除|除い|抜[いく]|外[しす]|なく[しす]|無く[しす]|詰め|縮め|短く|落と|トリム|トリミング|取って|取っ払|取り去|除去|消去|切除|デリート|cut|けし[てた]|消え|きって|きり(?:とっ|取っ)て|けずっ|とって|はぶい|すてて|使わな|必要な|[な無]し[でに]|いりま|要りま|消そ|取り払|(?<!区)(?<!横)切[りろれ](?!替|かえ)|削[りろれ]|省略|どけて|どかし|のけて|破棄|没に|なかったこと|不必要|排除|[バば]っ?[サさ][リり]|から(?:始|スタート)",re.I)
_OTHER_CLIP = re.compile("(?:最後|最初|先頭|末尾|冒頭|次|前|後ろ|真ん中|それぞれ|各|ほか|他)の?(?:クリップ(?=[のをはも、最冒末先])|カット(?=の))")
_TRIM_OBJECT = re.compile("(?:(音|音声)|字幕|テロップ|声|BGM|音楽|ノイズ|効果|"
                          +"|".join(name for name in (*EFFECTS,*TURNS,"白黒") if name not in ("なし","明るく",UPRIGHT))+"|フェード(?:アウト|イン)?|色)(?:を|は|が|も|だけ|全部|全て|すべて)*$",re.I)
_KEEP = re.compile("(?:の?(?:部分|ところ|区間))?(?:だけ(?:を|に)?(?:残|し|使|切り出|抜き出)|(?:を|は)(?:残|切り出|抜き出))")
# 同じ意味の言い方を、上の読み方にそろえる。
_EDGE_WORDS = [(re.compile(pattern),new) for pattern,new in (
    ("(?:ラスト|終わり|おわり|お尻)の?(?=[\\d一二三四五六七八九十][\\d.]*秒)","最後の"),
    ("(?:始め|はじめ|出だし|(?<!先)(?<!冒)頭)の?(?=[\\d一二三四五六七八九十][\\d.]*秒)","最初の"),
    ("(冒頭|最初|先頭)と(末尾|最後)の?((?:[\\d.]+|[一二三四五六七八九十])秒)",r"\1の\3と\2の\3"),
    ("(?:映像|画面|動画)(?:も|と|や)音声?(?:も|を)?(?="+_CUT_VERB+"|消)",""),
    ("(?:(?<=て)|(?<=ください))[、。]?音(?:声)?も(?=消)","、音を"),
    ("クリップ([0-9]+)(?=[のはを、])",r"\1番"))]
_END_CLIP = re.compile("(?:(最初|先頭)|最後|末尾)のクリップ")
_SILENCE = re.compile("(?<![一-鿿])(?:音声?)(?:を|は|も|が|だけ|全部|全て|すべて)*(?:消(?!音)|カット|いら(?:ない|ん)|要らない|なくし|無くし)[しくす]?(?:て)?|消音(?:に?して)?|静かにして")


def _same_words(text):
    for pattern,new in _EDGE_WORDS:
        text = pattern.sub(new,text)
    return text


def _trims(text):
    """区間を切り取る頼みがあるか。すぐ前に書いた相手（音を、字幕だけ）を見て、その相手を消す頼みと分ける。"""
    for verb in _TRIM.finditer(text):
        about = _TRIM_OBJECT.search(text[max(0,verb.start()-20):verb.start()])
        if not about or verb[1] and not about[1]:
            return True
    return False


def _digit_edges(text):
    """「最後の一秒」の漢数字を、算用数字に直す。"""
    return _KANJI_EDGE.sub(lambda m:m[1]+str("一二三四五六七八九十".index(m[2])+1),text)


def _edge_range(movie, row, text):
    """最後の2秒の音や明るさへの頼みを、同じ区間を「3秒から5秒」と書いた文に直す。切り取る頼みは、そのまま返す。

    最初や最後の秒数は切り取る長さとしても読むので、直さずに渡すと、音を消す頼みで動画が短くなる。
    切り取る言葉も、読める頼みも無いときは、切り取らずに断る。
    """
    parts = re.split('(「[^」]*」|"[^"]*")',text)
    asked = text
    text = "".join(part if i%2 else _END_CLIP.sub(lambda m:f"{1 if m[1] else len(movie.clips)}番",_digit_edges(_same_words(part))) for i,part in enumerate(parts))
    clean = _ordinals(re.sub('「[^」]*」|"[^"]*"',"",text))
    clean = re.sub("(?:ほか|他)のクリップ(?:は|を)?(?:その|この|元の)まま(?:で|にして)?、?","",clean)
    edges = list(_EDGE.finditer(clean))
    if not edges or re.search(_RANGE,clean):
        return asked
    if len(edges) > 1:
        ends = [edge.start() for edge in edges[1:]]+[len(clean)]
        asks = [clean[edge.end():end] for edge,end in zip(edges,ends)]
        if all(re.fullmatch("[と、,・やの]*",re.sub("(?:"+_ROW+")目?","",ask)) or _trims(ask) for ask in asks):
            return text
        raise ValueError("最初や最後の秒の指定は、1 つずつ送ってください。何も変更していません。")
    edge = edges[0]
    if _OTHER_CLIP.search(clean) or len(re.findall(_ROW,clean)) == 1 and not re.search(_ROW,clean[:edge.start()]) and not re.search("(?:"+_ROW+")から",clean):
        # 番号の無い呼び方は選んでいるクリップと、後ろの番号は秒数の頼みと、取り違える。
        raise ValueError(_WHICH_SECONDS_CLIP)
    at_end = edge[1] in ("末尾","最後")
    after = "以外|以降|以後|(?:の|より)?(?:後|あと)" if not at_end else "以外|以前|より(?:前|まえ)"
    apart = re.match("(?:"+after+")ろ?(?:から|を|は|の|も|全部|全て|すべて)*",clean[edge.end():])
    if apart and not _trims(clean[edge.end()+apart.end():]):
        raise ValueError("「以外」や「以降」の頼みは読めません。「0秒から3秒の音を消して」のように、変える区間を送ってください。何も変更していません。")
    if re.match("以外|以降|以後|以前|より|の?(?:後|あと|前|まえ)|を?過ぎ",clean[edge.end():]) and not apart:
        raise ValueError("どこからどこまでかを決められません。「0秒から3秒の音を消して」のように、変える区間を送ってください。何も変更していません。")
    if re.match("[とや]",clean[edge.end():]) and _TRIM.search(clean[edge.end():]):
        return text  # 「冒頭1秒と音を消して」は、区間と音の両方を消す頼み
    every = "全部|全体|すべて|全クリップ"
    if re.search("て、?[^て]*(?:"+every+")",clean[edge.end():]) and not re.search(every,clean[:edge.start()]):
        raise ValueError("最初や最後の秒の指定と、全部のクリップへの頼みは、1 つずつ送ってください。何も変更していません。")
    wanted = without_story(text.replace(edge.group(),"",1))
    plain = _ordinals(re.sub('「[^」]*」|"[^"]*"',"",wanted))
    keeps = apart or _KEEP.match(clean[edge.end():]) and not _TRIM_OBJECT.search(clean[:edge.start()])
    if not keeps and (not re.sub("(?:"+_ROW+")|[をはのだけ、。]","",plain) or _trims(plain) or re.search("音声?(?:が|も)?(?:(?:入って|出て|鳴って)い?|聞こえ)?[無な]い(?:ので|から|んで)",clean) and _trims(clean)):
        # 「最後の2秒は暗くなるので消して」の理由の句は、残りへの頼みではない。
        reason = re.compile("("+re.escape(edge.group())+")(?:は|が)[^、。「」]*?(?:ので|から|んで)、?(?="+_TRIM.pattern+")",re.I)
        return reason.sub(r"\1を",text)
    if re.search("BGM|音楽",plain,re.I):
        raise ValueError("BGM は、秒の範囲を決めて変えられません。BGM と秒の指定は、別々に送ってください。何も変更していません。")
    if chosen := match(_ROW,clean):
        row = int(chosen)-1
    if not 0 <= row < len(movie.clips):
        raise ValueError("対象のクリップを選択してください。")
    clip = movie.clips[row]
    long,seconds = clip.duration,float(edge[2])
    if not 0 < seconds <= long:
        raise ValueError(f"選択したクリップは {long:.3f} 秒です。秒数を確認してください。何も変更していません。")
    wanted = _SILENCE.sub("音を消して",wanted)
    if re.search("全部|全体|すべて|全クリップ",re.sub('「[^」]*」|"[^"]*"',"",wanted)):
        raise ValueError("最初や最後の秒の指定は、クリップを 1 つずつ送ってください。何も変更していません。")
    if keeps:
        rest = f"{'冒頭' if at_end else '末尾'}{long-seconds:.3f}秒カット"
        try:
            edit_clip(clip,wanted)
        except ValueError:
            pass
        else:
            raise ValueError("残す秒の指定と、ほかの頼みは、1 つずつ送ってください。何も変更していません。")
        return (f"{chosen}番の" if chosen else "")+rest if seconds < long else text.replace(edge.group(),"",1)
    changed = edit_clip(clip,wanted)[0]  # 読めない頼みは、ここで断る
    if "フェード" in clean and replace(changed,fade=clip.fade,fade_side=clip.fade_side,join=clip.join) != clip:
        raise ValueError("フェードと、ほかの頼みは、1 つずつ送ってください。何も変更していません。")
    try:
        edit_clip(clip,clean[:edge.start()])
    except ValueError:
        pass
    else:
        raise ValueError("最初や最後の秒の指定と、ほかの頼みは、1 つずつ送ってください。何も変更していません。")
    if "フェード" in clean or seconds == long:
        return wanted  # フェードはクリップの端に掛かるので、区間に分けない
    first,last = (long-seconds,long) if at_end else (0,seconds)
    return f"{first:.3f}秒から{last:.3f}秒"+wanted


# 始まりか終わりだけを秒で書いた範囲（3秒まで、2秒以降、3秒から最後まで、最初から3秒）。
_AT = "(?P<{0}>[0-9.一二三四五六七八九十]{{1,12}})秒(?:目|後|くらい|ぐらい|頃|ごろ|あたり|辺り|付近|の?(?:ところ|所|地点|時点))?"
_CLIP_START = "(?:最初|冒頭|先頭|初め|はじめ|始め|始まり|頭|出だし|開始|スタート)"
_CLIP_END = "(?:最後|終わり|おわり|ラスト|末尾|お尻)"
OPEN_RANGE = re.compile(
    "(?:"+_CLIP_START+"(?:から|[~〜～]))?"+_AT.format("until")+"(?:(?:に?なる)?まで(?!に)|以前|よりも?(?:前|まえ))(?:の(?:間|あいだ|部分|ところ|区間))?"
    "|(?:"+_CLIP_START+"(?:から|[~〜～])|^[~〜～])(?P<first>[0-9.一二三四五六七八九十]{1,12})秒間?"
    "|"+_AT.format("since")+"(?:から(?![0-9.一二三四五六七八九十]+秒)|以降|以後|よりも?(?:後ろ?|あと)|を?(?:過ぎ|すぎ)(?:から|たら|て)?|(?:たっ|経っ)た(?:ら|あと|後)|(?<=後)に|[~〜～](?![0-9]))"
    "(?:(?:を|は|の)?"+_CLIP_END+"まで|以降|ずっと|先|後ろ)*")
_BEFORE_EDGE = re.compile("(?:"+_CLIP_START+"|"+_CLIP_END+"|残り)(?:の|から|を)?$")
# 残り2秒、最後から2秒、終わる2秒前からは、「最後の2秒」のこと
_LEFT_SECONDS = re.compile("(?:残り|"+_CLIP_END+"から)の?(?P<left>[0-9.]+秒)(?!前)|(?:終わる|おわる|終了の?|"+_CLIP_END+"(?:の|から)?)(?P<before>[0-9.]+秒)前から")
# 再生位置と同じ「分:秒」。縦横の比（16:9）や時刻と分けるため、範囲を書く語が付いた物だけを読む。
_CLOCK = r"(?<![\d:.])\d{1,3}:[0-5]\d(?:\.\d+)?(?![\d:])"
_CLOCK_RANGE = re.compile(_CLOCK+"(?:(?:から|[~〜～-])"+_CLOCK+"|(?=から(?!撮)|以降|以後|以前|まで(?!に)|より|[~〜～]))")
# 変えないと書いた範囲（3秒まではそのままで、2秒以降は普通で）の、範囲のあとの部分
_KEPT_SIDE = re.compile("(?:(?:の?(?:間|あいだ|部分|ところ|区間))?(?:だけ)?[はをもが]?、?)(?:(?:その|この|元の|今の)まま(?:で(?!す)、?|に(?:して(?:おいて)?)?)?|(?:普通|通常|等速)(?:の(?:まま|速さ|速度|スピード|明るさ|音量?))?(?:で|に(?:して(?:おいて)?)?)?)"
                   "(?:(?<=で)|(?<=で、)|(?=[、。,!]|$|あと|それ|そこ|残り|ほか|他))")
# 書いた範囲の反対側を変える頼みに付く語（3秒まで標準の速さで、あとはゆっくり）。後ろが「そのまま」なら、書いた範囲を変える頼み。
_OTHER_SIDE = re.compile("(?:あとは|残りは?|残りを|(?:それ|そこ)(?:以降|から|より)|その(?:あと|後))(?!は?(?:その|元の)まま|普通|通常|変え)")
_WAITS = re.compile("(?:待っ|見せ|流し|進め)て")
# 長さの目標（3秒になるまで速くして、10秒まで伸ばして）
_LENGTH_GOAL = re.compile("[0-9.]+秒(?:くらい|ぐらい|ほど)?(?:(?P<becomes>[にと]?なるまで)|まで(?:に)?(?:長く|短く|伸[ばび]|延[ばび]|のば|縮[めむま]|収[まめ]|減ら|圧縮)[^、。,!]*?(?:して|て|ように|たいの?で|ために?|(?=[、。,!]|$)))")
_KANJI_SECONDS = re.compile("(?<![数0-9一二三四五六七八九十百])([二三四五六七八九]?十[一二三四五六七八九]?|[一二三四五六七八九])(?=秒)")
_WHICH_SECONDS = "どこからどこまでかを決められません。「0秒から3秒の音を消して」のように、変える区間を送ってください。何も変更していません。"
_WHICH_SECONDS_CLIP = "どのクリップの秒数かを決められません。「3番の最後の2秒を消して」のように、番号を先に書いてください。何も変更していません。"
_WHICH_SIDE = "変えない所の秒だけでは、どこを変えるかを決められません。「3秒から5秒を暗く」のように、変える区間を送ってください。何も変更していません。"
_NO_LENGTH_GOAL = "長さに合わせて速さを決めることはできません。「全体を1.5倍速にして」のように、速さを送ってください。何も変更していません。"
_WHY_SECONDS = "秒の書いてある所だけを変えるのか、全体を変えるのかを決められません。「0秒から3秒を明るく」か「全体を明るく」のように送ってください。何も変更していません。"
_ONE_AT_A_TIME = "秒の範囲の指定と、ほかの頼みは、1 つずつ送ってください。何も変更していません。"


def _plain_seconds(text):
    """秒の範囲を書いた文の「一秒」「1分10秒」「1:10」「2秒半」を、「1秒」「70秒」「2.5秒」に直す。範囲の無い文と、字幕の文は変えない。"""
    def digits(m):
        tens,ten,ones = m[1].rpartition("十")
        return str((_KANJI_DIGIT.get(tens,1)*10 if ten else 0)+_KANJI_DIGIT.get(ones,0))
    parts = re.split('(「[^」]*」|"[^"]*")',text)
    for i in range(0,len(parts),2):
        part = _KANJI_SECONDS.sub(digits,parts[i])
        part = _CLOCK_RANGE.sub(lambda m:re.sub(r"(\d+):([\d.]+)",lambda t:f"{int(t[1])*60+float(t[2]):g}秒",m[0]),part)
        part = re.sub(r"(?<![\d.])(\d{1,4})分(\d+(?:\.\d+)?)秒",lambda m:f"{int(m[1])*60+float(m[2]):g}秒",part)
        part = re.sub(r"(?<![\d.])(\d+)秒半(?!分)",r"\1.5秒",part)
        part = re.sub(r"(?<![\d.])(\d{1,4})分(?=から|以降|以後|まで(?!に))",lambda m:f"{int(m[1])*60}秒",part)
        if re.search(_RANGE,part) or OPEN_RANGE.search(part) or _LEFT_SECONDS.search(part):
            parts[i] = part
    return "".join(parts)


def _length_goal(clip, text, clean):
    """「3秒になるまで速くして」のように、長さの目標を書いた頼みを断る。「3秒になるまで明るく」は、3 秒までの範囲として読む。"""
    if not (goal := _LENGTH_GOAL.search(clean)) or _trims(clean[:goal.start()]+clean[goal.end():]):
        return
    ask = text[:goal.start()]+text[goal.end():]
    try:
        speed = edit_clip(replace(clip,speed=1),ask)[0].speed
    except ValueError:
        return
    if speed != 1 or not goal["becomes"]:
        raise ValueError(_NO_LENGTH_GOAL)


def _without_kept(clip, text, clean):
    """変えないと書いた秒の範囲（3秒まではそのままで）を外した文を返す。変える側の秒が無ければ、どこを変えるかが決まらないので断る。"""
    for span in re.finditer("(?:"+_CLIP_START+"の?|"+_CLIP_END+"の?)?(?:"+_RANGE+"|"+OPEN_RANGE.pattern+")|(?:"+_CLIP_START+"|"+_CLIP_END+")の?[0-9.]+秒間?",clean):
        if not (kept := _KEPT_SIDE.match(clean,span.end())):
            continue
        ask,rest = text[:span.start()]+text[kept.end():],clean[:span.start()]+clean[kept.end():]
        if re.search(_RANGE,rest) or OPEN_RANGE.search(rest) or _EDGE.search(rest):
            return ask.strip("、,")
        if not _reads(clip,ask):
            # BGM は、秒の範囲に関係なく動画の全体に掛かる
            return ask if _MUSIC_WORD.search(rest) else text
        changed = edit_clip(clip,ask)
        if not ("フェード" in rest and len(changed) == 1 and replace(changed[0],fade=clip.fade,fade_side=clip.fade_side,join=clip.join) == clip):
            raise ValueError(_WHICH_SIDE)  # フェードだけは、クリップの端に掛かるので、そのまま読む
    return text


def _open_range(movie, row, text):
    """「3秒までゆっくり」「2秒以降の音を消して」を、クリップの始まりか終わりまで書いた「0秒から3秒」の形に直す。

    直さずに読むと、頼んでいない所まで変わる。切り取る頼みと、読めない頼みは、そのまま返す。
    1 つの範囲に決まらない頼み（3秒まで明るく、それ以降は暗く）は、ここで断る。
    """
    def without_captions(text):
        return _QUOTED.sub(lambda m:"「"+" "*(len(m[0])-2)+"」",text)
    clean = without_captions(text)
    if "秒" not in clean or not 0 <= row < len(movie.clips):
        return text
    _length_goal(movie.clips[row],text,clean)
    if _trims(clean):
        return text
    text = _without_kept(movie.clips[row],text,clean)
    clean = without_captions(text)
    if (left := _LEFT_SECONDS.search(clean)) and not re.search(_RANGE,clean):
        text = text[:left.start()]+"最後の"+(left["left"] or left["before"])+text[left.end():]
        clean = without_captions(text)
    found,told_why = [],False
    for m in OPEN_RANGE.finditer(re.sub(_RANGE+"(?:まで)?",lambda m:" "*len(m[0]),clean)):
        told = re.split("[、。,!]",clean[m.end():])[0]
        reason = _STORY_END.search(told)
        # 「3秒から暗くなるので明るくして」の秒は、理由の中の秒。「3秒からスタート」は、始める位置の話。
        if not (reason and not _STORY_ASKS.search(told[:reason.end()])) and not re.match("[をは]?(?:始|はじ|スタート|開始)",told):
            found.append(m)
        elif reason and re.match("[がはもの]",told):
            told_why = True  # 3秒以降が暗いので明るくして、は、そこだけか全体かが分からない
    if not found:
        if told_why and not re.search(_ALL,clean) and not re.search(_RANGE+"|フェード",clean) and not _EDGE.search(clean) and _reads(movie.clips[row],text):
            raise ValueError(_WHY_SECONDS)
        # 3秒前まで、は、何の 3 秒前かが分からない
        if re.search("[0-9]秒前(?:から|まで(?!に))",clean) and not _STORY_END.search(clean) and _reads(movie.clips[row],text) and not _EDGE.search(clean):
            raise ValueError(_WHICH_SECONDS)
        return text
    m = found[0]
    if re.match("(?:だけ|を|は|の)*(?:残|切り出|抜き出|使)",clean[m.end():]):
        return text
    if re.match("(?:の?(?:間|部分|ところ|区間))?以外",clean[m.end():]):
        raise ValueError("「以外」の付いた秒の頼みは読み取れません。何も変更していません。変えたい区間を「0秒から1秒を暗く」のように、1 つずつ送ってください。")
    if numbered := match(_ROW,_ordinals(clean)):
        row = int(numbered)-1
        if not 0 <= row < len(movie.clips):
            return text
    clip = movie.clips[row]
    action = text[:m.start()]+text[m.end():]
    try:
        music = _MUSIC_WORD.search(clean) and (edit_music(movie,text) or edit_music(movie,action))
    except ValueError:
        return text  # BGM を入れる頼みなどの断りは、秒を付けたまま、あとの読み方に任せる
    if music:
        raise ValueError("BGM は、秒の範囲を決めて変えられません。BGM と秒の指定は、別々に送ってください。何も変更していません。")
    if not _reads(clip,action):
        return text
    if len(movie.clips) > 1 and not numbered and _NAMES_CLIP.search(clean[:m.start()]):
        raise ValueError(_WHICH_SECONDS_CLIP)
    after = clean[m.end():]
    if not re.search(_RANGE,clean) and len(found) == 1 and (_OTHER_SIDE.search(after) or (m["until"] or m["first"]) and _WAITS.match(after)):
        raise ValueError(_WHICH_SIDE)
    start = m.start()
    if edge := _BEFORE_EDGE.search(clean[:start]):
        if not re.match(_CLIP_START,edge[0]):
            return text  # 最後の2秒から、は、_edge_range が読む
        if m["since"]:
            raise ValueError(_WHICH_SECONDS)
        start = edge.start()  # 最初の3秒まで
    action,rest = text[:start]+text[m.end():],clean[:start]+clean[m.end():]
    ends = [0]+[cut.end() for cut in re.finditer("[、。,!]|(?<=て)",rest)]+[len(rest)]
    several = sum(_reads(clip,action[a:b]) for a,b in zip(ends,ends[1:]) if a < b) > 1
    if "フェード" in clean and not several:
        return text  # フェードはクリップの端に掛かるので、区間に分けない
    if (several or len(found) > 1 or re.search(_RANGE,clean) or _EDGE.search(rest) or len(edit_clip(clip,action)) > 1
            or len(movie.clips) > 1 and re.search(_ALL,clean)):
        raise ValueError(_ONE_AT_A_TIME)
    until = m["until"] or m["first"]
    if not re.fullmatch(r"\d+(?:\.\d+)?",until or m["since"]):
        raise ValueError(_WHICH_SECONDS)  # 二三秒から、1.2.3秒まで
    first,last = (0,float(until)) if until else (float(m["since"]),clip.duration)
    span = "秒から".join(f"{second:.6f}".rstrip("0").rstrip(".") for second in (first,last))+"秒"
    return text[:start]+span+text[m.end():]


def _edit_clips(movie, row, text):
    """BGM への頼みを外したあとの文を、クリップへの頼みとして読む。"""
    command = _ordinals(re.sub('「[^」]*」|"[^"]*"',"",text))
    all_clips = bool(re.search("全部|全体|すべて|全クリップ",command))
    # 番号が 2 つ以上ある文だけを、番号ごとに分ける。
    rows = list(re.finditer(_ROW,command))
    alone = [m for row in rows if (m := _LEFT_ALONE.match(command,row.end()))]
    # 「2番はそのままで、明るさだけ上げて」は、2 番の 1 つの項目への頼み。
    if alone and (all_clips or len(rows) == 1 and "だけ" not in command[alone[0].end():]):
        raise _LeftAlone
    numbered = None if all_clips or len(rows) < 2 else _numbered(text)
    if numbered and re.search(_RANGE,command):
        raise ValueError("秒の範囲の指定と、番号ごとの指示は、1 つずつ送ってください。何も変更していません。")
    ranged = edit_range(movie,row,text)
    if ranged is not None:
        return ranged
    if numbered:
        return _edit_numbered(movie,*numbered)
    chosen = match(_ROW,command)
    if chosen:
        row = int(chosen)-1
        if not 0 <= row < len(movie.clips):
            raise ValueError(f"{chosen}番のクリップはありません。いまは {len(movie.clips)} 番までです。何も変更していません。")
    if not 0 <= row < len(movie.clips):
        raise ValueError("対象のクリップを選択してください。")
    targets = set(range(len(movie.clips))) if all_clips else {row}
    if named := _swapped_caption(text) or _named_caption(text):
        # 番号も「全部」も書いていないときは、選んでいるクリップにその字幕が無ければ、その字幕のあるクリップから消す。
        # 同じ文の字幕があれば、その字幕だけを対象にする（「朝」で「朝の散歩」まで消さない）。無ければ、その文を含む字幕を探す。
        name,scope = _named(named),(targets if chosen or all_clips else range(len(movie.clips)))
        holders = ({i for i in scope if name and movie.clips[i].caption == name}
                   or {i for i in scope if name in movie.clips[i].caption})
        targets = holders if chosen or all_clips or row not in holders else {row}
        if not targets and named.re is _SWAPPED:
            if not (named.group(3) or named.group(4)):
                raise ValueError(_no_caption_to_change(name))
            targets = {row}
        if not targets:
            raise ValueError(_no_caption(_named(named)))
        if row not in targets:
            row = min(targets)
    result = []
    for i,clip in enumerate(movie.clips):
        if i in targets:
            result.extend(edit_clip(clip,text))
        else:
            result.append(clip)
    return replace(movie,clips=tuple(result)),row


# 書いた区間を、そのまま切り取る頼み（3秒から5秒をカットして…）
_CUTS_RANGE = re.compile(_RANGE+"(?:の?(?:部分|ところ|区間|間|あいだ))?(?:を|は|も|だけ)*"+_CUT_VERB)

# 書いた区間だけを残す頼み（1秒から2秒だけ残して）
_KEEPS_RANGE = re.compile(_RANGE+"(?:の?(?:部分|ところ|区間|間|あいだ))?だけ(?:を|は)?残(?:し|す)(?:て|といて|ておいて|たい)?(?:ください|下さい|ほしい|欲しい|くれ|くれる|くれますか|もらえますか|もらえる|ね|くださいね|下さいね|お願いします)?(?:です)?[。!?]*$")
# 残す区間の前に書いてよい物。前置き、「長いので」、どのクリップか。
# ほかの理由の句は、ほかのクリップの話（前のカットは長いので）と区別できず、違うクリップを切ってしまうので断る。
_BEFORE_KEEPS = re.compile(r"(?:(?:すみません|すいません|ごめん(?:なさい)?|お願いします|えっと|あの|では|じゃあ|やっぱり|やっぱ|まず(?:は)?|とりあえず)、?)?"
                           r"(?:(?:この|その)?(?:動画|映像|クリップ)?[がは]?(?:ちょっと|少し)?長(?:い(?:ので|から|ため)|くて|すぎて|過ぎて|すぎるので|過ぎるので)、?)?"
                           r"(?:\d+番目?の?|"+_CHOSEN_WORDS+"|"+_ALL+r"|(?:この|その)?(?:動画|映像|クリップ|シーン))?(?:のクリップ)?(?:(?:の?(?:前半|後半)(?:部分?|分)?の)|[のはを]?、?)")


def edit_range(movie,row,command):
    """Apply an edit only between two playback times within one clip."""
    clean = re.sub('「[^」]*」|"[^"]*"',"",command)
    m = re.search(_RANGE,clean)
    if not m:
        return None
    if re.search(_RANGE,clean[m.end():]):
        raise ValueError("秒の範囲の指定は、1 つずつ送ってください。何も変更していません。")
    if n := match(_ROW,_ordinals(clean)):
        row = int(n)-1
    if not 0 <= row < len(movie.clips):
        raise ValueError("対象のクリップを選択してください。")
    c = movie.clips[row]
    a,b = (c.start+round(float(v)*1000*c.speed) for v in m.groups())
    if not c.start<=a<b<=c.end or b-a<50:
        raise ValueError(f"選択した区間は {c.duration:.3f} 秒です。範囲を確認してください。")
    prefix = suffix = ()
    if a>c.start:
        left,c = split_through(c,a)
        prefix = (left,)
    if b<c.end:
        c,right = split_through(c,b)
        suffix = (right,)
    if _KEEPS_RANGE.search(clean):
        return replace(movie,clips=movie.clips[:row]+(c,)+movie.clips[row+1:]),row
    action = command.replace(m.group(), "",1)
    if re.search("カット|削除|切り取",re.sub('「[^」]*」|"[^"]*"',"",action)) and "字幕" not in action or _CUTS_RANGE.search(clean):
        middle = ()
        if not prefix and not suffix:
            raise ValueError("クリップ全体を削除する範囲です。")
    else:
        middle = edit_clip(c,action)
        if middle == (c,):
            return movie,row  # 値が同じなら、分けただけの変更を残さない
    clips = movie.clips[:row]+prefix+middle+suffix+movie.clips[row+1:]
    return replace(movie,clips=clips),min(row+len(prefix),len(clips)-1)


# 編集か生成かは、2 つの読み方で決める。どちらかに当たれば、前の動画の編集にする。
# 1. 編集の言葉を全部取り除いたら、何も残らない文（少し明るく、字幕を消して）。
# 2. 一覧に無い語（この動画、猫を、もう一度）が前や途中に残っていても、編集の言葉を使った頼む形で終わる文。
# 編集は一瞬で終わり「元に戻す」で戻せるが、生成は数分かかる。だから、迷う文は編集に倒す。
# 名詞で終わる情景（暗い森を歩く猫）と、変化の説明で終わる文（部屋が暗くなる）は、新しい動画の生成にする。
# 回り先を間違えたときのために、入口のチャットは下の 2 つの案内を出す。
NEW_VIDEO_NOTICE = "新しい動画として作ります。前の動画を直すときは、「編集」と送ってから指示してください。"
LOOSE_EDIT_NOTICE = "新しい動画を作るときは、「生成: 」に続けて指示を送ってください。"
# 「生成: 」は、新しい動画と決めて送る印。絵の内容ではないので、作成に渡す文からは外す（残すと、英訳に混ざる）
GENERATE_MARK = re.compile(r"^\s*生成\s*[:：]\s*")
# 編集画面の「制作チャット」に印の付いた文が届いたのに、編集画面を閉じて作成に渡せないときの案内。
STUDIO_GENERATE_NOTICE = "新しい動画を作るときは、編集画面を閉じてから、チャットに「生成: 」に続けて指示を送ってください。"
UNSAVED_EDIT_NOTICE = "保存していない編集があるため、編集画面は開いたままにしています。"
# 印だけの文に返す案内。例文は、そのまま送ると、選んでいる生成モデルで作成が始まる文にする。
EMPTY_GENERATE_NOTICE = "「生成: 」に続けて、作りたい動画の内容を書いてください。例: 生成: 夕暮れの海岸に白い波が打ち寄せる"
# 立ち絵の待機は、情景の文では作れない。資料絵の動きの頼み方を例にする。
EMPTY_PORTRAIT_NOTICE = "「生成: 」に続けて、立ち絵の動きを書いてください。例: 生成: 微笑んで右を見る"


def without_generate_mark(text, engine=""):
    """文の頭の「生成: 」を外して返す。印だけで内容が無いときは、何を書けばよいかを伝える。

    engine は選んでいる生成モデル。案内の例文を選ぶのに使う。"""
    content, marked = GENERATE_MARK.subn("", text, count=1)
    if marked and not content.strip():
        raise ValueError(EMPTY_PORTRAIT_NOTICE if engine == "portrait" else EMPTY_GENERATE_NOTICE)
    return content


# 編集の指示の核になる語。1 つも無い文は編集にしない（助詞や数字だけでできた文を、編集にしないため）。
_EDIT_CORE = (
    "明るく","明るさ","明るめ","明るすぎ","暗く","暗め","暗すぎ","彩度","コントラスト","音量","字幕",
    "カット","削除","切り取り","切り取って","切り取る","切って","切る","削って","削る","分割","補正","ノイズ",
    "モノクロ","セピア","鮮やか","ぼかし","反転","シャープ","効果","エフェクト","クロスフェード","フェード",
    "無音","ミュート","速度","スピード","倍速","倍","書き出し","書き出して","書き出す","続き","つなぎ","間を生成",
    # 編集の画面が読める日常の言い方。「消して」だけでは絵の中の物（火を消して）と区別できないので、「音を」と組で持つ。
    "音を消し","音声を消し","音をなくし","音を無くし","白黒","速く","遅く","速すぎ","遅すぎ",
    "スローに","スローで","スローモーション","スロー再生","速さを","ボリューム","音を大きく","音を小さく","音を上げ","音を下げ",
    "音が大きすぎ","音が小さすぎ",
)
# 何を・どこを変えるか
_EDIT_TARGET = (
    "全体","全部","すべて","全て","全クリップ","動画","映像","画面","クリップ","素材","背景","顔","BGM","音声","音","声",
    "番目","番","本目","カット目","冒頭","先頭","最初","始め","はじめ","頭","末尾","最後","終わり","後ろ","お尻","ラスト",
    "前後","真ん中","前","今","さっき","この","ここ","これ","それ","あれ","へん","あたり","ところ","所","地点","部分","間",
    "以外","以降","シーン","場面","ファイル","MP4","mp4","前半","後半","つ目","個目","んとこ","とこ",
)
# 値の単位と、字幕の位置・色（数字と記号は、_EDIT_WORD が 1 文字ずつ取り除く）
_EDIT_VALUE = (
    "秒","秒間","秒目","パーセント","半分","最大","最小","ゼロ","元","上","下","中央","白","白く","黄","黄色","黄色く","水色",
    "桃","桃色","ピンク","色","色味","位置","文字","左右","イン","アウト","オン","オフ","アップ","ダウン","なし","無し","あり",
    "プラス","マイナス","ON","OFF","UP","DOWN","on","off","up","down",
)
# 程度
_EDIT_DEGREE = (
    "もっと","もう","あと","まだ","少し","すこし","ちょっと","ちょい","ほんの","ごく","わずか","若干","気持ち","かなり","やや",
    "さらに","とても","とっても","すごく","めっちゃ","超","ぐっと","一気","だいぶ","全体的","やっぱり","やはり","すぎ","しすぎ",
    "だけ","まで","ずつ","強く","弱く","高く","低く","大きく","小さく","強め","弱め","高め","低め","大きめ","小さめ","速く","遅く",
    "調","っぽく","くらい","ぐらい","ゆっくり","控えめ",
)
# 動詞と文末。「暗くなる」「暗くなって」は絵の中の変化の説明にも使うので、頼む形（なるように、ならない?）だけを入れる
_EDIT_VERB = (
    "する","して","した","したい","します","しました","しましょう","しよう","しない","したら","すれば","しといて","させ",
    "上げ","下げ","あげ","さげ","入れ","付け","つけ","かけ","消し","消す","消さ","外し","外す","変え","変えず","戻し","戻す",
    "やめ","止め","落とし","抑え","絞って","絞る","動かし","なくし","取って","取り除い","減らし","足し","伸ばし","見せ","教え",
    "増やし","移動","変更","追加","表示","非表示","再生","生成","作成","作って","作る","つくって","つくる","保存","やり直し",
    "リセット","解除","軽減","除去","消去","取り消し","つなぐ","つないで","つなげ","でき","られ",
    "なるよう","ならない","なります","なりません","なりすぎ","なってほしい","なって欲しい",
    "おいて","みて","やる","お願い","ください","下さい","ほしい","欲しい","くれ","もらえ","いらない","いらん","不要",
    "です","ですか","ます","ますか","ました","ません","ない","ないで","たい","よう","んです","んですが","んだけど","のですが","けど",
    "って","そのまま","どう","何","何も","いい","仕方","て","た","る",
)
# 助詞、理由のつなぎ、今の見え方・聞こえ方を言う語
_EDIT_PARTICLE = (
    "を","に","の","は","が","も","と","で","へ","から","ので","という",
    "明るい","暗い","大きい","小さい","大きすぎ","小さすぎ","多い","少ない","気になる","見える","見えない","見えなく","見えません",
    "見づらい","見づらく","見にくい","見にくく","見やすい","見やすく","見たい","読めない","よく",
)
# 長い語から先に試す（「カット目」を「カット」と「目」に分けない）。文末に付く「ね・よ・か・な・ー」などは、
# 句の終わりにあるときだけ取り除く（文の途中の「かに」「なか」を、助詞の並びとして消さない）。
_EDIT_WORD = re.compile("|".join(map(re.escape,sorted(
    _EDIT_CORE+_EDIT_TARGET+_EDIT_VALUE+_EDIT_DEGREE+_EDIT_VERB+_EDIT_PARTICLE+("bgm","音楽"),key=len,reverse=True)))
    + r"|[\W_]|\d(?:つ(?!目))?|[ねよかなわーw](?=[ねよかなわーw]*(?:\W|$))")
# 対象の名詞で終わる句（「分割した画面」「モノクロの映像」）は、絵の説明であって、指示ではない。
_EDIT_SUBJECT = ("動画","映像","画面","背景","顔","クリップ","素材")
# 字幕の文。中に「を許さないので、閉じていない「が何万個あっても、文字数に比例する時間で終わる。
_CAPTION = re.compile('「[^「」]*」|『[^『』]*』|"[^"]*"')
# These open the inbetween generator, which reads the rest of the text as its prompt.
_JOIN = re.compile(r"続き(?=$|[\s\d、。:]|を(?:生成|作|\d))|(?:(?:前|今|さっき|この)の?)?動画の続きを(?:生成|作)|"
                   r"間を生成|つなぎ(?=$|[\s\d、。:]|を(?:生成|作|\d))")

# ここから下は、2 の読み方（頼む形で終わるか）で使う。
# 文末の丁寧な言い方と終助詞。後ろから取り除いて、残りの終わり方を見る。
_ASK_POLITE = (
    "ください","下さい","くださいませ","くださ","くだされ","ちょうだい","頂戴","ほしい","欲しい","お願い","おねがい",
    "します","いたします","致します","いただけ","頂け","いただける","頂ける","いただき","頂き","いただきたい","頂きたい",
    "いただけない","頂けない","もらえ","もらえる","もらえない","もらって","もろて","もらう","こと","ことって",
    "くれ","くれる","くれない","くんない","くれん","くれたら","くれれば",
    "でき","できる","できない","ます","ません","です","でしょう","いい","良い","よい","大丈夫","助かり","助かる",
    "嬉しい","うれしい","ありがたい","よろしく","頼む","頼み","たのむ","希望","でいこう","の方がいい","のほうがいい","がいい",
    "か","ね","よ","な","わ","や","っす","笑","w","plz","pls","please","Please","thx","thanks","ありがとう",
)
# 逆順の文の先頭から当てる。くり返しのあとに何も続かないので、どんな入力でも文字数に比例する時間で終わる。
_ASK_TAIL = re.compile("(?:"+"|".join(re.escape(w[::-1]) for w in sorted(_ASK_POLITE,key=len,reverse=True))
                       + r"|も(?=て)|と(?=る)|い[ー~]+さだく|\)[^()]{0,12}\(|[^\w「」])*")
# 調整の言い方（明るく、暗めに、ゆっくり）
_ASK_ADJUST = frozenset((
    "明るく","暗く","明るめ","暗め","強く","弱く","高く","低く","大きく","小さく","強め","弱め","高め","低め","大きめ","小さめ",
    "速く","遅く","白く","黄色く","っぽく","ゆっくり","控えめ"))
# 単独で値になる語（字幕オフ、音量最大）と、「に・で」が付いて値になる語（上に、白で、30くらいに）
_ASK_VALUE = frozenset(("パーセント","倍","倍速","オン","オフ","アップ","ダウン","なし","無し","最大","最小","半分","ゼロ",
                        "ON","OFF","UP","DOWN","on","off","up","down"))
_ASK_VALUE_TO = frozenset(("元","上","下","中央","白","黄","黄色","水色","桃","桃色","ピンク","色","くらい","ぐらい"))
# 編集の命令の名詞止め（冒頭1秒カット、字幕を非表示）
_ASK_COMMAND = frozenset(("カット","分割","削除","切り取り","消去","ミュート","無音","リセット","解除","非表示","書き出し",
                          "取り消し","やり直し","移動","変更","追加","軽減","除去"))
# 編集の動詞の頼む形（〜して、入れて、消さないで）
_ASK_STEM = "(?:"+"|".join(sorted((
    "し","入れ","いれ","付け","つけ","かけ","消し","外し","変え","戻し","上げ","下げ","あげ","さげ","落とし","抑え","絞っ",
    "切っ","削っ","取っ","切り取っ","取り除い","なくし","減らし","増やし","足し","伸ばし","動かし","見せ","教え","作っ","つくっ",
    "書き出し","つなげ","やめ","止め","させ","出し","直し","取り消し"),key=len,reverse=True))+")"
_ASK_VERB = re.compile("(?:(?P<stem>"+_ASK_STEM+")(?:て|たい|といて|ちゃって)|つないで|しろ|し?ないで|し?なくて)$")
# 絵の中の物を切る・絵の調子を言う文（森をカット、夜の街をモノクロで）は、対象が一覧に無い語なら情景として読む。
_CUT = frozenset(("カット","削除","切り取り","切り取って","切り取る","切って","切る","削って","削る","分割"))
_LOOK = frozenset(("モノクロ","白黒","セピア","鮮やか","ぼかし","反転","シャープ","効果","エフェクト","クロスフェード","フェード",
                   "ノイズ","補正"))
# 名詞止めで頼む形になる効果の名前（全体をモノクロ、最後はフェードアウト）
_ASK_LOOK = frozenset(("モノクロ","白黒","セピア","ぼかし","反転","シャープ","クロスフェード","フェード"))
# 値を持つ項目。あとに一覧に無い短い値（右上、赤、太く）が続いてもよい。
_SETTING = frozenset(("明るさ","彩度","コントラスト","音量","字幕","速度","スピード"))
# BGM への頼み（BGMを消して、BGMを下げて）も、前の動画の編集として読む。情景の文（BGMが流れるカフェ）に
# 前の動画の直し方の案内を出さないよう、has_edit_word が探す語（_CORE_WORD）には入れない。
_MUSIC_WORDS = ("BGM","bgm","音楽")
_CORE = frozenset(_EDIT_CORE+_MUSIC_WORDS)
_CORE_WORD = re.compile("|".join(map(re.escape,_EDIT_CORE)))
_VERB = frozenset(_EDIT_VERB)
# 一覧に無い短い値のあとに続いてよい語（右「上に」、青「色に」、30「くらいに」）
_VALUE_WORDS = frozenset(_EDIT_VALUE+_EDIT_DEGREE+("に","へ","で"))
_DEGREE = frozenset(_EDIT_DEGREE)
_CASE = frozenset("がをはも")
_REASON = frozenset(("ので","から","けど","んだけど","んですが","のですが"))
# 変化の説明で終わる文（スピードが上がる、色が反転する、字幕が上から下へ）。困りごと（音量が大きすぎる）は入れない。
_DESCRIBED = re.compile("(?<!すぎ)(?<!られ)(?<!でき)(?<!見え)(?<!気にな)る$|反転$|モノクロ$|へ$")
# 絵の移り変わりの説明（最初はモノクロ、最後は鮮やか／前半は晴れ、後半は雨／モノクロから鮮やかに）
_SHIFT = re.compile("最初は.*最後は|前半は.*後半は|^(?:モノクロ|白黒|セピア|鮮やか|白|黒|カラー)(?:色)?から")
def _halves(t):
    """前半と後半に、別々の頼みを書いた文か（前半は…後半は…）。長い文でも、文字数に比例する時間で終わる探し方にする。"""
    a,b = t.find("前半は"),t.rfind("後半は")
    return 0 <= a < b-3 and b+3 < len(t)


HALVES_NOTICE = ("「前半は…、後半は…」の形では、前半と後半を分けて変更できません。何も変更していません。"
                 "「{number}前半だけ{first}して」と送り、続けて「{number}後半だけ{second}して」と送ってください。")
# 時間をかけた変化（夜明け、だんだん明るく）は、絵の中の変化の説明として読む。編集では、動画の途中から少しずつ変えられない。
_GRADUAL = re.compile("(?:だんだん|徐々に|次第に|じわじわ)と?[^、。]{0,6}$")
# 判定する文の長さの上限。長い文は情景の説明として扱う。判定の時間は、文字数に比例する。
_EDIT_LIMIT = 400


def _words(t):
    """編集の言葉を前から順に拾い、その並び（始まり・終わり・語）と、どの文字が拾われたかの印を返す。"""
    found = [(m.start(),m.end(),m.group()) for m in _EDIT_WORD.finditer(t)]
    known = bytearray(len(t))
    for a,b,_ in found:
        known[a:b] = b"\1"*(b-a)
    return found,known


def _gives_reason(s, word):
    """理由のつなぎか。「上から下へ」「2秒から4秒」の「から」は起点なので、理由にしない。"""
    a,_,w = word
    return w in _REASON and (w != "から" or s[a-1:a] in ("い","た","る","だ","す"))


def _subject_is_told(s, found, start=0):
    """最後の格助詞が「が」で、理由のつなぎ（ので・から）が続かないか。主語の様子を言う文の形。"""
    case = None
    for word in found:
        if word[0] < start:
            continue
        if word[2] in _CASE:
            case = word[2]
        elif _gives_reason(s,word):
            case = None
    return case == "が"


def _asked(s, found, known):
    """文の終わりの頼む形の種類と、その動詞の始まりを返す。頼む形でなければ種類は None。"""
    if m := _ASK_VERB.search(s):
        i = m.start()
        # 「照らして」「取り入れて」のように、一覧に無い語の一部になっている動詞は、編集の動詞として読まない。
        # 「太くして」「赤にして」と、漢字やカタカナの語に付く「して」（調整して、隠して）は、頼む形として読む。
        if m["stem"] and i and not known[i-1] and not (m["stem"] == "し" and (s[i-1] in "くに" or not "ぁ" <= s[i-1] <= "ゟ")):
            return None,i
        known[i:] = b"\1"*(len(s)-i)
        return "verb",i
    marked = bool(found) and found[-1][1] == len(s) and found[-1][2] in ("に","へ","で")
    if marked:
        found = found[:-1]
    end = found[-1][1] if found else 0
    if end < len(s)-marked:
        # 「に・へ・で」の前が、一覧に無い値（字幕を赤に）
        return ("open" if marked else None),len(s)
    last = found[-1][2] if found else ""
    if last == "」":
        kind = "caption"
    elif last in _ASK_ADJUST:
        kind = "adjust"
    elif last.isdigit() or last == "%" or last in _ASK_VALUE or (marked and last in _ASK_VALUE_TO):
        kind = "value"
    elif (last in _ASK_LOOK or (marked and last == "鮮やか")
            or (last in ("調","イン","アウト") and len(found) > 1 and found[-2][2] in _ASK_LOOK)):
        kind = "look" if marked else "command"
    else:
        kind = "command" if last in _ASK_COMMAND else None
    return kind,len(s)


def _short_value_follows(found, known, i, stop):
    """値を持つ項目 found[i] のあとに、一覧に無い短い値が 1 つだけ続くか（字幕を右上に、字幕を太くして）。"""
    b = found[i][1]
    first,last = known.find(0,b),known.rfind(0)
    # 項目にじかに付く語（字幕付き）、3 文字以上の語、2 か所に分かれた語は、値として読まない。
    if first == b or last-first > 1 or known.find(1,first,last) >= 0:
        return False
    between = {w for _,e,w in found[i+1:] if e <= first}
    after = {w for a,_,w in found if last < a < stop}
    return not _VERB & between and after <= _VALUE_WORDS


def _asks(t):
    """編集の言葉を使った頼む形で終わるか。頼む形でなければ 0、一覧に無い語が残らなければ 1、残れば 2。"""
    s = t[:len(t)-_ASK_TAIL.match(t[::-1]).end()]
    found,known = _words(s)
    kind,stop = _asked(s,found,known)
    cores = [i for i,word in enumerate(found) if word[2] in _CORE]
    if not kind or not cores:
        return 0
    last_unknown = known.rfind(0)
    i = cores[-1]
    # 頼む形に核の語がつながっているか。核の語のあとが編集の言葉だけなら、つながっている。
    near = found[i][0] > last_unknown
    # 理由を言ってから頼む文（字幕が読みにくいので白にして）は、理由の中に核の語があればよい。
    if not near and not any(word[0] > last_unknown and _gives_reason(s,word) for word in found):
        i = next((i for i in reversed(cores) if found[i][2] in _SETTING),None)
        if i is None or not _short_value_follows(found,known,i,stop):
            return 0
    # 主語の様子を言う形（森が暗く、大きさが2倍）は、頼む形ではない。関係節の主語（猫が振り向くところで分割）は見ない。
    if kind != "verb" and _subject_is_told(s,found,max(s.rfind("、"),s.rfind("。"),last_unknown)+1):
        return 0
    if kind == "adjust" and _GRADUAL.search(s):
        return 0
    w = found[i][2]
    if near and (kind == "command" or w in _CUT or w in _LOOK):
        # 核の語のすぐ前の語。程度の語（少し）は飛ばす。切る命令は、句の切れ目（海、カット）も飛ばして前の句を見る。
        j = i
        while j and found[j-1][1] == found[j][0] and (found[j-1][2] in _DEGREE or w in _CUT and found[j-1][2] in "、。"):
            j -= 1
        before = found[j-1] if j and found[j-1][1] == found[j][0] else None
        # 名詞の一部（ヘアカット、特殊効果）と、「の」で受ける名詞（次のカット、小説の書き出し）は、命令ではない。
        if kind == "command" and (before[2] == "の" if before else found[j][0]):
            return 0
        # 絵の移り変わり（鮮やかな色からモノクロに）
        if before and before[2] == "から" and w in _LOOK and not _gives_reason(s,before):
            return 0
        # 絵の中の物を切る文（森をカット、木を切って）と、絵の調子を言う文（夜の街をモノクロで）は、情景として読む。
        # 「猫を鮮やかに」「猫をぼかして」は、変える先や動詞がはっきりした頼みなので、編集として読む。
        told = _CASE if w in _CUT else "を" if kind != "verb" and not s.endswith("に") else ""
        if before and before[2] in told and before[0] and not known[before[0]-1]:
            return 0
    return 2 if known.count(0) else 1


_SOFT_SOUND = re.compile("音[をもは]"+_MORE+"?(?=大きく|小さく|上げ|下げ)")
# 編集の画面が読んで掛けられるのに、核の語（_EDIT_CORE）では拾えない、短い決まった言い方。
# 「ゆっくり」「いらない」「テロップ」は情景の文（ゆっくり歩く少女、傘はいらない晴れの日）にも使うので核の語に入れず、
# 文の全体がこの形のときだけ編集として読む。編集の画面が掛けられない言い方（短くして、テロップを消して）は、
# 回しても何も変わらないので足さない。
_SHORT_TARGET = r"(?:(?:(?:この|今の|前の|さっきの)?(?:動画|映像|クリップ)|全体|全部|\d+番目?)[をはも]?)?"
# 頼む形（〜して）のあとに付く、丁寧な言い方。
_SHORT_POLITE = "(?:(?:ください|下さい|[ほ欲]しい(?:です)?|くれる|くれますか|もらえる|もらえますか|いただけますか)?[ねよ]?)?"
_SHORT_MORE = "(?:"+_MORE+"|もうちょい)"
_SHORT_SLOW = (_SHORT_TARGET+"(?:"+_SHORT_MORE+"?(?:ゆっくりめ?に?|ゆっくり再生)して"+_SHORT_POLITE+"|"+_SHORT_MORE+"?ゆっくり(?:めに|に|で)|"
               +_SHORT_MORE+"ゆっくり|"+_SHORT_MORE+"?ゆっくり(?:めに|に|で)?お願い(?:します)?)")
_SHORT_EDGE = (r"(?:(?:この|今の|前の|さっきの)?(?:動画|映像)の)?(?:最初|冒頭|先頭|頭|最後|末尾|ラスト)の?\d+(?:\.\d+)?秒(?:間)?[をはがも]?"
               "(?:(?:いらない|要らない|不要)(?:です)?[ねよ]?|いらん|(?:飛ばし|捨て|消し|省い)て"+_SHORT_POLITE+")")
_SHORT_SOUND = ("音量?[がは]?"+_MORE+"?(?:(?:でか|大き|うるさ)い(?:ので|から|んで)、?(?:音を)?"+_MORE+"?(?:下げ|小さくし)"
                "|小さい(?:ので|から|んで)、?(?:音を)?"+_MORE+"?(?:上げ|大きくし))て"+_SHORT_POLITE+"|音を?半分に(?:して"+_SHORT_POLITE+")?|音声?を?消して"+_SHORT_POLITE)
_SHORT_CAPTION = ("(?:テロップ[をはに]?「」[をにと]?(?:入れ|付け|つけ|し|変え)|「」(?:という|と|の)テロップを?(?:入れ|付け|つけ))て"+_SHORT_POLITE)
_SHORT_EDIT = re.compile("|".join((_SHORT_SLOW,_SHORT_EDGE,_SHORT_SOUND,_SHORT_CAPTION)))
# 編集の画面が、同じ意味の頼みに直してから読む言い方（short_request）
_SHORT_SILENT = re.compile("(?P<target>"+_SHORT_TARGET+")音声?[をは]?(?:なし|無し)(?:にして"+_SHORT_POLITE+"|で)")
_SHORT_TONE = re.compile("(?P<target>"+_SHORT_TARGET+")(?P<more>"+_SHORT_MORE+"?)(?P<tone>あかるく|くらく)して"+_SHORT_POLITE)
_SHORT_DARK = re.compile("(?:なんか|ちょっと|少し|全体的に|やっぱり?)*(?:(?:顔|画面|映像|動画)が)?(?:なんか|ちょっと|少し|全体的に)*暗い(?:(?:ん|の)?です(?:けど|が)?|んだけど|かも|かな)?[ねよな]?")
_SHORT_SHRINK = re.compile("(?P<target>"+_SHORT_TARGET+r")(?:長さを)?(?P<seconds>\d+(?:\.\d+)?)秒(?:間)?に(?:縮め|ちぢめ)て"+_SHORT_POLITE)
_SHORT_NO_WORDS = re.compile("(?:(?:(?:この|今の|前の|さっきの)?(?:動画|映像)|全体|全部)[にへ])?テロップを?(?:入れ|付け|つけ)て"+_SHORT_POLITE)
NO_WORDS_NOTICE = ("入れる文が書かれていないため、何も変更していません。"
                   "文を「」で囲んで送ってください（例: テロップ「夏の海」を入れて）。")


def _short(text):
    """決まった短い形と比べるために、空白、番号の書き方、文の終わりの記号をそろえる。"""
    return re.sub("[。.!?〜~ー]+$","",_ordinals(re.sub(r"\s+","",unicodedata.normalize("NFKC",text))))


def says_dark(text):
    """暗いことだけを伝える文か（暗い、顔が暗い）。編集の画面は、少し明るくする頼みとして読む。

    聞いているだけの文（暗い？）では、何も変えない。
    """
    return not text.rstrip().endswith(("?","？")) and bool(_SHORT_DARK.fullmatch(_short(text)))


def asks_shrink(text):
    """長さを決めた秒数に縮める頼みか（3秒に縮めて）。"""
    return bool(_SHORT_SHRINK.fullmatch(_short(text)))


def lacks_words(text):
    """入れる文を書かずに、テロップを入れることだけを頼む文か。"""
    return bool(_SHORT_NO_WORDS.fullmatch(_short(text)))


def short_request(text):
    """決まった短い言い方（音なしにして、あかるくして、顔が暗い）を、edit_movie が読む頼みに直す。ほかの文はそのまま返す。"""
    t = _short(text)
    if m := _SHORT_SILENT.fullmatch(t):
        return re.sub("^(全部|全体)[をはも]?$",r"\1の",m["target"])+"音を消して"
    if m := _SHORT_TONE.fullmatch(t):
        return m["target"]+m["more"]+("明るく" if m["tone"] == "あかるく" else "暗く")+"して"
    return "少し明るく" if says_dark(text) else text


def shrink(movie, row, text):
    """「3秒に縮めて」を掛けた (Movie, 選ぶクリップ) を返す。始まりは変えず、終わりを切る。この形の頼みでなければ None。"""
    m = _SHORT_SHRINK.fullmatch(_short(text))
    if not m:
        return None
    target = m["target"]
    if number := match(r"(\d+)番",target):
        row = int(number)-1
        if not 0 <= row < len(movie.clips):
            raise ValueError(f"{number}番のクリップはありません。いまは {len(movie.clips)} 番までです。何も変更していません。")
    elif len(movie.clips) > 1 and re.search("動画|映像|全体|全部",target):
        raise ValueError("クリップが 2 つ以上あるときは、全体の長さを決めて縮められません。何も変更していません。"
                         "「2番を3秒に縮めて」のように、クリップの番号を書いて送ってください。")
    if not 0 <= row < len(movie.clips):
        raise ValueError("対象のクリップを選択してください。")
    front = Halves().find(movie,row)
    if front is not None and not number:
        raise ValueError(_pair_notice(front))  # 前半だけを切ると、元は 1 本の動画の途中が抜ける
    clip,seconds = movie.clips[row],float(m["seconds"])
    end = clip.start+round(seconds*1000*clip.speed)  # 秒数は、画面に出る再生の長さで数える
    if end >= clip.end:
        raise ValueError(f"いまの長さは {clip.duration:.2f} 秒なので、{m['seconds']} 秒には縮められません。何も変更していません。")
    if end-clip.start < 50:
        raise ValueError("0.05 秒より短くはできません。何も変更していません。")
    return replace(movie,clips=movie.clips[:row]+(replace(clip,end=end),)+movie.clips[row+1:]),row


def _told_only(text):
    """手元の動画の様子だけを伝えた文か（色が派手すぎる、音がうるさい）。編集の画面が、直し方を提案する。"""
    from .chat_guide import reading
    from .cutting import Clip
    return bool(reading(text,Clip("",1000,1000,True)))


def edit_reading(text):
    """Classify the text: "" for a new video, "exact" for an edit made only of edit words,
    "loose" for an edit that still has other words but ends by asking for an edit."""
    from .edit_targets import expand
    text = unicodedata.normalize("NFKC",text).strip()
    try:
        # 何番まであるかは編集の画面が確かめるので、書いた番号より 1 つ多くあることにして読む
        text = expand(text,max([4,*map(int,re.findall(r"\d{1,3}",text[:200]))])+1)
    except ValueError:
        pass
    t = _ordinals(re.sub(r"\s+","",text))
    if t in ("編集","動画編集") or asks_preview(text) or _JOIN.match(text):
        return "exact"
    from .chat_orders import newer, read
    # 決まった言い方の読み取りで足りない文は、語に分ける読み方と、様子だけを伝えた文の読み方でも確かめる。
    from .scene_words import read as reads_words
    from .edit_length import read as reads_length, split as split_length
    from .title_card import read as reads_card, read_change, split
    from .freeze import read as reads_hold
    from .backward import read as reads_backward
    from .loudness import asks as asks_loudness
    from .movie_looks import read as reads_look
    from .scene_tone import asks as asks_tone
    from .edit_advice import meant
    from .silence import asks
    if reads_words(text) or asks(text) or asks_loudness(text) or asks_tone(text) or reads_hold(text) or reads_backward(text) or reads_look(text) or meant(text) != text:
        return "exact"
    if apart := split(text):
        return edit_reading(apart[0])  # 残りが情景の文なら、新しい動画の頼みとして読む
    if apart := split_length(text) or (None if _edit_reading(text,t) else split_length(text,newer)):
        return "exact" if all(edit_reading(part) for part in apart) else ""
    return _edit_reading(text,t) or ("exact" if read(text) or reads_card(text) or read_change(text) or reads_length(text) or _told_only(text) else "")


def _edit_reading(text, t):
    """決まった言い方の一覧だけで、edit_reading の答えを出す。t は、空白を外した text。"""
    # 字幕の文は自由な文なので、中身を判定に使わない。
    t = _CAPTION.sub("「」",t)
    if len(t) > _EDIT_LIMIT:
        return ""
    # 書き出しだけを頼む文（書き出しを開始）も、編集の画面が受ける。
    if (_SHORT_EDIT.fullmatch(_short(t)) or short_request(t) != t or asks_shrink(t) or lacks_words(t)
            or asks_export(t)):
        return "exact"
    # 「音を少し大きくして」は、「音を大きくして」と同じに読む。
    t = _SOFT_SOUND.sub("音を",t)
    found,known = _words(t)
    if not _CORE.intersection(w for _,_,w in found):
        return ""
    # 絵の移り変わりの説明は、新しい動画にする。「前半は暗く、後半は明るく」のように編集の語だけでできた文は、
    # 前の動画への頼みとして編集に回す（編集の画面が、区間で指定する言い方を返す）。
    halves = _halves(t)
    if _SHIFT.search(t) and not (halves and sum(known) == len(t)):
        return ""
    if sum(known) == len(t) and not any(clause.endswith(_EDIT_SUBJECT+_MUSIC_WORDS) for clause in re.split("[、。,!?]",t)):
        clause = max(t.rfind("、"),t.rfind("。"))+1
        if not (_subject_is_told(t,found,clause) and _DESCRIBED.search(re.sub(r"\W+$","",t))):
            return "exact"
        return ""
    return "" if halves else ("","exact","loose")[_asks(t)]


# 書き出しだけを頼む文（MP4で書き出して、この動画を書き出してください）。ほかの頼みが混ざる文は、編集の指示として読む。
# 書き出しを急ぐ「速く・早く」（速く書き出して）は、再生速度の頼みではないので、書き出しの文に含める。
_HURRY = "(?:(?:もっと)?(?:速く|早く))?"
_EXPORT = re.compile(r"(?:じゃあ?|では|それでは|よし|ok|オーケー)?、?"+_HURRY+r"(?:(?:この|今の|前の|さっきの)?(?:動画|映像)|これ|それ)?(?:を|は)?"
                     r"(?:(?:mp4|動画|ファイル)(?:形式|ファイル)?(?:で|に|として))?(?:(?:動画|映像)を)?"+_HURRY+
                     r"(?:書き出(?:し(?:を(?:開始|実行)?|して)?|す|して|したい|しましょう|そう)?"
                     r"|(?:保存|出力|エクスポート|ダウンロード)(?:を|する|して(?:おいて)?|したい|しましょう)?"
                     r"|mp4(?:に|へ)(?:して|変換して|する))",re.I)
# 仕上がったことを先に言う、書き出しの頼み（完成したので出力して、これでいいから保存して）
_FINISHED = re.compile("^(?:(?:これで)?(?:完成|完了|終わり|終了)(?:し(?:た|ました)|です|だ)?|(?:これで|もう)?(?:できた|できました|いい|いいです|OK|オーケー|大丈夫)(?:です|だ)?|これで)(?:ので|から|んで)?[、。]?",re.I)
_PREVIEW = re.compile("(?:(?:この|今の|編集した)?(?:動画|映像)?(?:を|は)?)?(?:もう一度|もう一回|一度|一回|ちょっと|試しに)?(?:(?:試写|再生|プレビュー)(?:を?見せて|を?見たい|を|する|して(?:みて|見せて)?|したい|しましょう)?|流してみて|(?<=[をは画像])見せて)")


def asks_preview(text):
    """仕上がりを再生して見るだけの頼みか（再生して、プレビューしてください）。"""
    t = re.sub(r"\s+","",unicodedata.normalize("NFKC",text))
    return bool(_PREVIEW.fullmatch(t[:len(t)-_ASK_TAIL.match(t[::-1]).end()]))


def asks_export(text):
    """Whether the text only asks to export the movie, however politely it is worded."""
    t = re.sub(r"\s+","",unicodedata.normalize("NFKC",text))
    t = _FINISHED.sub("",t)
    # 「書き出しできる?」は、できるかどうかの質問なので、書き出しを始めない。
    return "でき" not in t and bool(_EXPORT.fullmatch(t[:len(t)-_ASK_TAIL.match(t[::-1]).end()]))


# 今の様子を言う語。あとに理由のつなぎ（ので、から）と頼みが続く文は、頼みの部分だけを読む。
_TOLD = "(?:すぎる|過ぎる|暗くて|明るくて|見えない|見づらい)"
_REASON_END = re.compile(_TOLD+"(?:ので|から|んで|ため|し)[、,]?")
# 理由の句の前にあって、頼みではなく、様子や経緯を言う句の終わり（暗くて、／明るくしたけど、／上げたら、）。理由と一緒に外す。
_CONTEXT_END = re.compile("(?:くて|たら|けど|けれど|のに|ても)[、,]$")
# 理由の中で名指しした対象（3番が、1番と2番が、全部）。頼みの側に対象が無ければ、頼みの対象として引き継ぐ。
_ROW_NAME = r"\d+(?:番目?|本目|カット目|つ目|個目)"
_ALL_CLIPS = "全部|全体|すべて|全クリップ"
_REASON_TARGET = re.compile("(?:"+_ROW_NAME+"(?:(?:と|や|・|から|〜|~|～|-)"+_ROW_NAME+")*|"+_ALL_CLIPS+")")
_OWN_TARGET = re.compile(_ROW_NAME+"(?!目|"+_COMPARED+")|"+_ALL_CLIPS)
# 頼みの側に書いたように見える番号のあとが、まだ理由の続き（2番が暗すぎるし3番もうるさいので）のとき。
_ANOTHER_REASON = re.compile("[いるた](?:ので|から|んで|ため)|[いた]し")
# 理由の句の中の、クリップを名指ししているのに、番号として読めない呼び方（最後のクリップ、三番、3枚目、3番以外、残り）。
# 「一番暗い」は程度の語、「前の動画より」「最初に」は名指しではないので、当てない。
_CLIP_WORD = "(?:クリップ|カット|場面|シーン)"
_TWO_OR_MORE = "(?:[二三四五六七八九]?十[一二三四五六七八九]?|[二三四五六七八九])"
_UNREAD_NAME = re.compile(
    "(?:最後|最初|先頭|末尾|ラスト|真ん中|まんなか)(?!に)|"
    "(?:次|前|後ろ|うしろ|隣|となり|他|ほか|別|残り|どの|各)の?(?:"+_CLIP_WORD+r"|\d+(?:つ|本|個))|(?:他|ほか|残り)[がはも]|"
    r"みんな|全て|両方|どちらも|どっちも|どれも|いずれも|それぞれ|(?:\d+|"+_TWO_OR_MORE+")(?:つ|本|個)とも|"
    +_ROW_NAME+r"(?:以外|以降|以前|以後|の(?:次|前|後|隣|あと|となり))|(?<!から)(?<!\d)\d+番まで|"
    r"(?:\d+|[一二三四五六七八九十]+)枚目|"+_TWO_OR_MORE+"番(?!目)|一番[がはも]|"
    +_CLIP_WORD+r"\d+|(?:[#＃]|[Nn][Oo]\.?)\d+|\d+(?:と|や|・|〜|~|～|-)\d+(?:番|[がはも])|^\d+[がはも]")
# 番号の無い理由の句は、主語がここにある語（画面、音、背景、選んでいるクリップ）か、主語が無いときだけ、選んでいるクリップの話として読む。
# クリップの呼び方は並べ切れない（右のクリップ、夜のクリップ、ふたつ目）ので、知らない主語は、頼みとして読まない。
# 語は前から 1 つずつ読む。1 つの正規表現の繰り返しにすると、同じ語を並べた文で、時間が字数の指数で延びる。
_TOLD_THING = ("(?:画面|映像|動画|画|絵|全体的?|背景|人物?|顔|色|文字|字幕|音量?|声|明るさ|彩度|コントラスト|"
          "再生速度|速度|速さ|スピード|動き|テンポ|長さ)")
_TOLD_SUBJECT = re.compile("(?:(?:この|今の|いまの|選んだ|選択中の)(?:"+_CLIP_WORD+"|動画|映像|の)?|"+_TOLD_THING+r"|\d+(?:\.\d+)?(?:秒|倍|%|人)?)"
                      "(?:の(?!"+_CLIP_WORD+")|[がはもにで]|だと)*",re.I)
_TOLD_THAN = re.compile("(?:前|元|もと|さっき|思った|思ってた|思っていた|周り|まわり)(?:の(?:動画|映像|画面|もの|やつ))?より(?:も)?[、,]?")
_TOLD_DEGREE = re.compile("(?:ちょっと|少し|かなり|とても|すごく|まだ|やや|だいぶ|さすがに|なんか|一番|暗|明る|うるさ|大き|小さ|速|早|遅|長|短|薄|濃|"
                     "まぶし|派手|地味|強|弱|高|低|重|く|て|い|し|[、,])+")
# BGM の音量への頼みの始まり（音量を下げて、少し下げて、20にして）。
_MUSIC_ASK = re.compile("音|ボリューム|(?:もう少し|少し|ちょっと|もっと)?(?:下げ|上げ|小さく|大きく|弱く|強く|控えめ|消し|止め|半分(?!の))|"
                        r"\d+%?(?:に|だけ|ほど|くらい|ぐらい)?(?:し|下げ|上げ|絞|落と)")
# 「すぎる」の無い理由（BGMがうるさいので）。
_PLAIN_MUSIC = re.compile("(?:この|今の|いまの)?(?:BGM|音楽)(?:の(?:音量|音|ボリューム))?(?:って|[がはも、,])*(?:ちょっと|少し|かなり|とても|すごく|まだ)?"
                          "(?:うるさい|大きい|でかい|小さい|控えめな)(?:ので|から|んで)[、,]?",re.I)
# 名指しした番号のすぐあとに来てよい語。ほか（2番じゃないほう、2番の手前、2番に続く）は、別のクリップの話かもしれないので読まない。
_NAMED_AS_IS = re.compile("(?:まで|め)?(?:(?:の?"+_CLIP_WORD+")?(?:の"+_TOLD_THING+")*(?:だけ|だと|って|[がはも、,])|には|にしては|的?に(?="+_TOLD_DEGREE.pattern+"|"+_TOLD+")|"+_TOLD_DEGREE.pattern+"|"+_TOLD+")",re.I)
# BGM が主語の理由の句（BGMがうるさすぎるので）。頼みは、クリップの音ではなく BGM に掛ける。
_TOLD_MUSIC = re.compile("(?:この|今の|いまの)?(?:BGM|音楽)(?:の(?:音量|音|ボリューム))?(?:だけ|って|[がはも、,])*(?:"+_TOLD_DEGREE.pattern+")?"+_TOLD,re.I)
# 頼みの側の番号のあとが、ほかの番号と一緒の頼み（3番と一緒に明るくして）のとき。
_TOGETHER = re.compile(_ROW_NAME+"と(?:一緒|いっしょ|同時|共|とも)")
# 番号より前にある頼み（明るくして3番の音を消して）。
_ASKED_BEFORE = re.compile("[しくけげめ]て|[んい]で|たいし")
# 番号より前にあっても、頼みではない語（もう少し3番を明るくして）。
_NO_REQUEST = re.compile("(?:もう少し|もうちょっと|もっと|少し|ちょっと|代わりに|かわりに|まず|先に|次に|やっぱり?|できれば|ぜひ)*")
# できるかを聞く形の頼み（明るくできますか、暗くしてもらうことってできますか）の、聞く部分。
_CAN_YOU = re.compile("(?:(?:もらう|いただく|頂く|くれる)?こと(?:って|は|が|も)?)?"
                      "でき(?:ますか|ませんか|ますでしょうか|る|ない|ないですか|ないでしょうか)[?？]*$")
# 頼む形のあとの「?」（明るくして?、明るくしてくれる?）。「これでいい?」のような質問の「?」は外さない。
_ASKED_MARK = re.compile("((?:て|で)(?:(?:もらえ|くれ|いただけ|頂け)(?:ますか|ませんか|る|ない|ん)|ください|下さい)?|お願い(?:します)?)[?？]+$")


def _about_chosen(told):
    """番号の無い理由の句が、選んでいるクリップの話か（画面が前より暗すぎるので）。"""
    pos,end = 0,_REASON_END.search(told).start()
    for words in (_TOLD_SUBJECT,_TOLD_THAN,_TOLD_SUBJECT,_TOLD_DEGREE):
        while m := words.match(told,pos,end):
            pos = m.end()
    return pos == end


def _to_music(ask):
    return ("BGMの" if re.match("音|ボリューム",ask) else "BGMを")+ask


def _without_reasons(head, reasons):
    """理由の句（3番が暗すぎるので）を外し、句の中で名指しした対象と項目を、すぐあとの頼みに引き継ぐ。

    理由の句は、読点で区切った 1 つの句だけ。句の前に書いた頼み（音を消して、暗すぎるので明るくして）は残す。
    残さないと、頼みが知らせなしで消える。対象を引き継がないと、選んでいるクリップが代わりに変わる。
    どのクリップの話かを決められない理由（2番より3番が、最後のクリップが）は、句を外さずに文をそのまま返す。
    """
    spans,floor = [],0
    for m in reasons:
        start = clause = max(max(head.rfind(mark,floor,m.start()) for mark in "、。,")+1,floor)
        while _CONTEXT_END.search(head[max(floor,start-4):start]):
            start = max(max(head.rfind(mark,floor,start-1) for mark in "、。,")+1,floor)
        spans.append((start,clause,m.end()))
        floor = m.end()
    parts,told,chosen = [head[:spans[0][0]]],"",False
    for i,(_,clause,end) in enumerate(spans):
        told += _ordinals(head[clause:end])
        ask = head[end:spans[i+1][0]] if i+1 < len(spans) else head[end:]
        if not ask and i+1 < len(spans):
            continue
        # 理由の中で名指しした項目（音量が大きすぎるから下げて）は、頼みの対象として引き継ぐ。
        item = match("(明るさ|彩度|コントラスト|音量)(?:が|は)",told)
        if item and not re.search("明るさ|彩度|コントラスト|音量",ask):
            ask = item+"を"+ask
        # 「音が大きすぎるので下げて」の「音」も、音量の話として引き継ぐ。
        elif not item and re.search("(?<![一-鿿])音(?:が|は)",told) and re.match(_MORE+"?(?:"+_MOVE+"|消し)",ask):
            ask = "音を"+ask
        # 番号と「全部」も引き継ぐ。頼みの側に自分の対象（1番を、全部）があるときは、そちらに従う。
        first = _ordinals(re.split("[、。,]",ask,maxsplit=1)[0])
        if _MUSIC_WORD.search(told) and not _MUSIC_WORD.search(first):
            if not _TOLD_MUSIC.match(told) or not _MUSIC_ASK.match(first) or _OWN_TARGET.search(first):
                return head
            parts.append(_to_music(ask))
            told = ""
            continue
        if _TOGETHER.search(first):
            return head
        if own := _OWN_TARGET.search(first):
            if _ANOTHER_REASON.search(first,own.end()):
                return head
        before = first[:own.start()] if own else ""
        # 頼みの側の番号が 2 つ目の頼みの物（2番が暗すぎるので明るくして3番の音を消して）なら、1 つ目の頼みには理由の番号を付ける。
        if not own or not _NO_REQUEST.fullmatch(before):
            targets = list(_REASON_TARGET.finditer(told))
            if len(targets) > 1 or _UNREAD_NAME.search(told) or before and not (targets and _ASKED_BEFORE.search(before)):
                return head
            if targets:
                if not _NAMED_AS_IS.match(told,targets[0].end()):
                    return head
                ask = targets[0].group()+"を"+ask
            elif not _about_chosen(told):
                return head
            else:
                chosen = True
        parts.append(ask)
        told = ""
    # 選んでいるクリップへの頼みのあとに番号がある文（暗すぎるので明るくして、3番を暗くして）は、全部がその番号に掛かるので読まない。
    if chosen and _OWN_TARGET.search(_ordinals("".join(parts[1:]))):
        return head
    return "".join(parts)


def request_part(command):
    """理由や、できるかを聞く言い方を添えた頼み（速すぎるからゆっくりにして、明るくできますか）から、頼みの部分を返す。

    頼みの部分が無い文（暗すぎる、どうすれば明るくなりますか）は、そのまま返す。字幕の文の中は見ない。
    """
    if re.search("どうすれば|どうしたら|どうやって|なぜ|なんで",re.sub('「[^」]*」|"[^"]*"',"",command)):
        return command
    quote = re.search('[「"]',command)
    head,tail = (command[:quote.start()],command[quote.start():]) if quote else (command,"")
    if plain := _PLAIN_MUSIC.match(head):
        first = _ordinals(re.split("[、。,]",head[plain.end():],maxsplit=1)[0])
        if _MUSIC_ASK.match(first) and not _MUSIC_WORD.search(first) and not _OWN_TARGET.search(first):
            head = _to_music(head[plain.end():])
            command = head+tail
    reasons = list(_REASON_END.finditer(head))
    if reasons and reasons[-1].end() < len(command):
        command = _without_reasons(head,reasons)+tail
    command = _ASKED_MARK.sub(r"\1",command)
    return _CAN_YOU.sub("",command) or command


# 打ち消しの語（消さないで、上げるのはやめて、暗くするな）。「つないで」と、丁寧に頼む「〜ていただけないでしょうか」
# 「〜できないですか」は、打ち消しではない。「モノクロはやめて」のように項目を外す頼みは、編集として読む。
_KEEP_WORD = ("(?:(?<!つ)ないで(?!しょう|す)(?:も?(?:いい|良い|よい)(?:から|ので|けど)?|ください|下さい|ほしい(?:です)?|欲しい(?:です)?|ね|よ)?"
              "|(?:の|こと)(?:(?:は|を|も)?やめ|(?:は|を|も)止め)(?:て(?:ください|下さい|ほしい|欲しい)?)?"
              "|(?:する|上げる|下げる|消す|入れる|付ける|つける|かける|切る|変える|外す)な(?:よ|って)?(?=$|[、。!]))")
# 打ち消しの句は、句の頭（文の頭か、読点のあと）から打ち消しの語まで。打ち消した項目が残りの頼みに混ざらないよう、句ごと外す。
_KEEP_PART = re.compile("(?:^|(?<=[、。,]))[^、。,]*"+_KEEP_WORD+"[、。,!]*")
_KEEP_FOUND = re.compile(_KEEP_WORD)
_QUOTED = re.compile('「[^」]*」|"[^"]*"')


# 読点の無い「明るくして字幕は消さないで」の、頼みと打ち消しの境目。打ち消しは、前の頼みにも掛かって読めることがある
# （消してしまわないで、音を消して字幕も消さないで）。「項目は」で話が変わる所だけを、境目にする。
_KEEP_STARTS = re.compile(_ASK_STEM+"て(?=(?:字幕|テロップ|音量?|音声|ボリューム|BGM|音楽|明るさ|彩度|"
                          "コントラスト|色|速度|速さ|スピード|長さ|フェード|モノクロ|セピア|効果|ノイズ|映像|動画|画面)(?:の(?:音量?|色|位置|大きさ|長さ|速さ|明るさ))?(?:だけ)?は)")


def _asked_before_kept(part):
    """打ち消しの句 part のうち、打ち消しの前に書いた頼み（明るくして）を返す。無ければ空の文。"""
    asked,start = "",0
    for kept in _KEEP_FOUND.finditer(part):
        words = part[start:kept.start()]
        if ends := [m.end() for m in _KEEP_STARTS.finditer(words)]:
            asked += words[:ends[-1]]+"、"
        start = kept.end()
    return asked


def without_kept(command):
    """打ち消しの句（字幕は消さないで、暗くするな）を外した、残りの頼みを返す。打ち消しの句が無ければ、そのまま返す。

    打ち消しだけの文は、空の文になる。字幕の文の中は見ない。
    """
    if not _KEEP_FOUND.search(command) or "\ue000" in command:
        return command
    # 字幕の文を印に置き換えてから句を外し、残った印を字幕の文に戻す。
    held = _QUOTED.findall(command) if "」" in command or command.count('"') > 1 else []
    order = iter(range(len(held)))
    marked = _QUOTED.sub(lambda m:f"\ue000{next(order)}\ue001",command) if held else command
    rest = _KEEP_PART.sub(lambda m:_asked_before_kept(m.group()),marked)
    if rest == marked:
        return command
    rest = re.sub("\ue000(\\d+)\ue001",lambda m:held[int(m.group(1))],rest)
    return rest.strip("、。,!")


# 直前の変更を取り消す言い方（今のやめて、さっきのを取り消して、やっぱりやめて）。
# 「フェードはやめて」「今のフェードはやめて」のように項目を名指しした文は、その項目を外す頼みなので、当てない。
_TAKE_BACK = re.compile("(?P<lead>(?:(?:やっぱり?|やはり)、?)?(?:(?:今|いま|さっき|さきほど|先ほど|先程|直前)の(?:変更|編集|操作|指示|やつ)?(?:は|を|も)?)?)"
                        "(?:やめ|止め|なし|無し|取り消し?|取消し?|キャンセル|元に戻|戻)"
                        "(?:て|で|に|し|す|る|と|い|お|く)*(?:ください|下さい|ほしい|欲しい|お願い(?:します)?)?[。!]*")


# 何をやめるのかを書かない、取り消しの言い方。「止めて」は再生や作成を止める頼みにも使うので、当てない。
# 「元に戻す」「戻す」は、提案が出ているときも履歴を戻す操作の名前なので、ここでは読まない。
_TAKE_BACK_ALONE = re.compile("(?:1つ|一つ|ひとつ|1個|一個)?(?:前に|前の状態に|元に)?(?:戻して|戻したい|戻せる?)"
                              "(?:ください|下さい|ほしい|欲しい|くれ)?[。!]*"
                              "|(?:やめ|辞め|取り消し|取消し)て(?:ください|下さい|ほしい|欲しい|くれ|おいて)?[。!]*"
                              "|(?:やめる|やめます|取り消す|取り消し|取消し?|キャンセル(?:して(?:ください|下さい)?|で|する|します|したい)?)[。!]*")


# 取り消しや停止の頼みに添える言葉（ごめん、戻して／もうやめてよ…）。意味は変わらないので、外してから読む。
_ASIDE = re.compile("(?:ごめん(?:なさい|ね)?|すみません|すいません|ちょっと待って|待って|もう(?!一))[、,。!]*")
_ASIDE_END = re.compile("(?:(?:もらえ|くれ|いただけ)ますか|もらえる|くれる|お願い(?:します)?|(?<=て)[ねよ])?[。.!?・〜~ー]*$")
# 止める物を名指しした頼みと、「止めて」の別の言い方
_STOP = re.compile("(?:(?:今の|いまの)?(?:作成|生成|制作|処理|書き出し|プレビュー)(?:を|は)?)?"
                   "(?:(?:停止|中止|ストップ|キャンセル|中断)(?:して|したい|する|します)?|(?:止め|とめ|やめ)て|やめる|止める)"
                   "(?:ください|下さい|ほしい|欲しい|くれ)?")


def _plain(text):
    """取り消しや停止の頼みから、空白と、添える言葉を外す。"""
    t = re.sub(r"\s+","",unicodedata.normalize("NFKC",text))
    if len(t) > 40:
        return t
    return _ASIDE_END.sub("",_ASIDE.sub("",t,count=1) if _ASIDE.match(t) else t,count=1).replace("もとに戻","元に戻")


def takes_back(text):
    """直前の変更を取り消す頼みか。"""
    t = _plain(text)
    m = _TAKE_BACK.fullmatch(t)
    return bool(m and m["lead"] or _TAKE_BACK_ALONE.fullmatch(t))


_BACK = "(?:戻(?:して|す|したい)|取り消(?:して|す|したい)|なかったことにして)"
_TAKE_BACK_ALL = re.compile("(?:(?:編集|変更|今まで|これまで)(?:を|は|の(?:変更|編集)を?)?)?(?:全部|ぜんぶ|すべて|全て)(?:の(?:変更|編集))?(?:を|の)?(?:(?:元|最初|始め)の?(?:状態)?に)?"+_BACK
                            +"|(?:一番)?(?:最初|初め|はじめ|編集前|編集する前|元)の(?:状態|動画)に(?:全部)?"+_BACK+"|(?:全部|編集を)?リセット(?:して|する)?")


def takes_back_all(text):
    """これまでの変更を全部取り消す頼みか（全部元に戻して、最初の状態に戻して）。"""
    return bool(_TAKE_BACK_ALL.fullmatch(re.sub("(?:ください|下さい|ほしい|欲しい)$","",_plain(text))))


def takes_forward(text):
    """取り消した変更を、もう一度掛ける頼みか（やり直して）。"""
    return bool(re.fullmatch("(?:やっぱり?)?やり直(?:し|す|して)(?:ください|下さい|ほしい|欲しい)?",_plain(text)))


def asks_stop(text):
    """作成や書き出しの途中で送られた文が、それを止める頼みか。「元に戻して」は、止める頼みとしては読まない。"""
    t = _plain(text)
    return bool(_STOP.fullmatch(t)) or (takes_back(t) and "戻" not in t)


def halves_apart(text):
    """前半と後半に別々の頼みを書いた、編集の文か（前半は暗く、後半は明るく）。

    編集の画面は、1 つの文で前半と後半を分けて変えられない。前半か後半を切る頼み（前半はカット、後半は残して）は、
    そのまま読めるので当てない。編集の語が無い文も当てない。
    """
    if not _halves(text):
        return False
    t = _QUOTED.sub("",text)
    return bool(_halves(t) and _CORE_WORD.search(t) and not re.search("(?:前半|後半)(?:を|は|だけ)*"+_CUT_VERB,t))


def is_edit_request(text):
    """Whether the text asks to edit the last video, not to generate a new one."""
    return bool(edit_reading(text))


def has_edit_word(text):
    """Whether the text uses a word that names an edit (明るく、字幕、カット), outside a caption."""
    # 長さの上限を置かないので、文字数に比例する時間で終わる探し方にする（_EDIT_WORD は、文末の助詞の先読みが長い文で遅い）。
    return bool(_CORE_WORD.search(_CAPTION.sub("",re.sub(r"\s+","",unicodedata.normalize("NFKC",text)))))


# 手元の動画への直しと、新しい動画の内容を、文の終わり方で見分けるための語。
# 直しは「…して」「…く」「…に」のように頼む形で終わり、新しい動画は「…猫」「…が走る」のように、映る物か様子で終わる。
_CHANGE_LIMIT = 200  # これより長い文は、情景の説明として読む
_MOVIE_PART = "(?:動き|視線|表情|顔|目|口|手|髪|風|背景|画面|映像|動画|色|音|声|文字|字幕|人物|キャラ|雰囲気|明るさ|テンポ|スピード|速さ|向き|全体|最初|最後|冒頭)"
_POINTS_AT_MOVIE = re.compile(r"もっと|もう少し|もうちょっと|もう(?:一|1)(?:度|回)|やり直|やりなお|さっき|今の動画|前の動画"
                              r"|^(?:この(?:動画|映像|クリップ|場面|シーン|カット|部分|あたり|辺|へん|人|子|絵|まま)|ここ|これ|それ|そこ|今の|前の|(?:最初|最後)の\d|\d+(?:番目?|秒))")
_NEW_MOVIE = re.compile("^(?:動画生成|動画を(?:作|生成)|新しい(?:動画|映像)|生成して)")
_MAKES_PICTURE = re.compile("(?:作|撮)って$|(?:作成|生成)して$|(?:描い|映し|見せ)て$|(?:作り|撮り|描き|映し|見|作成し|生成し)たい$")
_IDLE_ORDER = re.compile("^待機(?:モーション|アニメ(?:ーション)?|の?動画)?(?:を?(?:作って|作成|生成)(?:して)?)?$")
_CHANGE_FEEDBACK = re.compile("^(?:ありがと(?:う(?:ございます)?)?|いいね?|いい感じ|すごい|ok|はい|いいえ|うん|了解|なるほど|こんにちは)(?:です)?$", re.I)
_CHANGE_QUESTION = re.compile(r"\?$|(?:です|ます)か$|どうやって|どうすれ|どうした|なぜ|なんで|使い方|やり方")
_CHANGE_COMPLAINT = re.compile("(?:(?<![がをはもに、])(?<!通り)(?:すぎ|過ぎ)(?:る|た|だ|です|ます)?|(?:合|揃|そろ)って(?:い)?ない|(?:最後|最初|途中)[がで](?:急に)?(?:終わる|止まる|切れる)|不自然|見づらい|見にくい|見え(?:ない|にくい)|おかしい|気になる"
                        "|いまいち|イマイチ|違う|変だ?|だめ|ダメ|微妙|[よ良]かった|じゃない|ではない|足りない|つまらない|いい|ぼやけて(?:い?る)?|(?:カクカク|ガタガタ|チカチカ)(?:する|して(?:い?る)?)?|いらない|不要|なし|無し"
                        "|"+_MOVIE_PART+"(?:[がは]|的に)[^、。]{0,8}い)$")
_POLITE_END = re.compile("(?:(?:ください|下さい|[ほ欲]しい|お願い(?:します)?|もらえますか|もらえる|くれますか|くれる|くれ)(?:です|の)?)?[ねよー~!。.、,]*$")
_CHANGE_END = re.compile(
    "(?:[てでにへ%]|だけ|から|(?:強|弱|早|速|遅|高|低|大き|小さ|長|短|明る|暗|赤|青|白|黒|黄色|濃|薄|軽|重|近|遠|細|太|広|狭|深|浅|良|よ|かわい|可愛|怖|丸"
    "|多|少な|温か|暖か|冷た|柔らか|やわらか|し)く|(?:強|弱|早|速|遅|濃い?|薄い?|大き|小さ|長|短|高|低|明る|暗|多|少な)め"
    "|ゆっくり|はっきり|しっかり|なめらか|滑らか|そのまま|ゆっくりと"
    "|たい"
    "|(?:を|の)(?:変える|換える|替える|直す|戻す|消す|足す|加える|減らす|増やす|止める|外す|入れる|除く|伸ばす|縮める|追加|変更|修正|調整|削除|交換)(?:する)?)$")
_PART_ORDER = re.compile("^"+_MOVIE_PART+"(?:[はも][^、。]*|(?:を|の|だけ).*[うくぐすつぬぶむる])$")
# 映る物が無い、直しか操作の名前だけの文。題材になる語（海、猫）は入れない。
_CHANGE_NAME = re.compile(
    "(?:左|右|上|下|左右反転|上下反転|編集|再生|正面|横|笑顔|真顔|無表情|スロー(?:モーション|再生)?|早送り|倍速|逆再生|巻き戻し|回転|反転|ズーム(?:イン|アウト)?|拡大|縮小|トリミング|カット|分割|結合"
    "|フェード(?:イン|アウト)?|モザイク|ぼかし|白黒|モノクロ|セピア|無音|ミュート|暗い|明るい|遅い|速い|早い|長い|短い|小さい|大きい|うるさい|怖い|もう一回|待機|ヘルプ"
    "|うーん|(?:とても|すごく)?気に入(?:った|りました|ってい?る|ってい?ます)|最高|完璧|まぶしい|\\d+(?:\\.\\d+)?fps|違う|ちがう|やめて|undo|redo|slower|faster|mute|unmute|reverse|brighter|darker|louder|quieter|shorter|longer|save|export|help|stop"
    "|(?:mp4|gif|webm|mov|動画|ファイル)?(?:で|に|を|として)?(?:保存|書き出し?|出力)(?:する|す)?"
    "|(?:テロップ|字幕|キャプション|タイトル|bgm|音楽|効果音|音声|曲)(?:[「『\"].*[」』\"])?(?:[をの](?:差し替え|切り替え|入れ替え|変え|付け|つけ|消|足)(?:る|す)?)?"
    "|(?:画質|音質|テンポ|動き|顔|手|足|指|目|口|髪|背景|色|音|絵|映像|画面)(?:[がは])?(?:悪い|不自然|(?:歪|ゆが)(?:んで(?:い?る|ます)|む)|溶けて(?:い?る|ます)|変わって(?:い?る|しまう|しまった)|崩れ(?:てい?る|た|る)?|変|ひどい|汚い|ずれ(?:てい?る|た|る)?|乱れ(?:てい?る|た|る)?|荒い|粗い|飛(?:んでい?る|ぶ))"
    "|(?:首|頭|体|身体)を(?:かしげ|傾け|振|下げ|揺ら)(?:る|す)?)", re.I)
_CHANGE_POSE = re.compile("左|右|正面|視線|微笑|笑|まばたき|瞬き|うなず|頷|会釈|風|動き")
_CHANGE_REASON = re.compile("[ないるただ](?:ので|から|けど|んで)")
_CHANGE_SUBJECT = re.compile("([^、。をにでへとは]{1,12})が")
_ENGLISH_CHANGE = re.compile(r"^\s*(?:please\s+)?(?:(?:make|turn|play|speed|slow|crop|flip|rotate|mute)\s+(?:it|this|the)\b|(?:save|export)\s+(?:it|this)\b|too\s+\w+\s*$|(?:louder|quieter|faster|slower|brighter|darker)\b|i\s+(?:don't\s+|do\s+not\s+)?(?:like|love|hate)\s+(?:it|this|that)\b|remove|delete|cut|trim|speed\s+up|slow\s+down|change|add)\b", re.I)


def asks_change(text):
    """手元の動画への直し・感想・質問か。新しい動画の内容を書いた文なら False を返す。

    どちらとも読める文は、直しとして読む。編集画面はすぐ閉じられるが、作成は始まると何分も掛かるため。"""
    text = unicodedata.normalize("NFKC",text).strip()
    t = re.sub(r"\s+","",text)
    if not t or len(t) > _CHANGE_LIMIT or GENERATE_MARK.match(text) or _NEW_MOVIE.match(t):
        return False
    if t.startswith(("再生成","別案","作り直し")) or _POINTS_AT_MOVIE.search(t) or _IDLE_ORDER.match(t) or _ENGLISH_CHANGE.match(text):
        return True
    if _CHANGE_QUESTION.search(t):
        return True
    body = re.sub(r"[、。,.]?\d{1,6}秒(?:間)?[。.!]*$","",t)  # 終わりに添えた長さ
    timed = body != t
    body = _POLITE_END.sub("",body,count=1)
    if not body or _CHANGE_NAME.fullmatch(body) or _CHANGE_NAME.fullmatch(t.removesuffix("です")) or _CHANGE_FEEDBACK.match(body) or _CHANGE_COMPLAINT.search(body) or body.endswith(("ように","ようにして")):
        return True
    if _MAKES_PICTURE.search(body):
        return False
    subject = any(not re.search(_MOVIE_PART+"$",name) for name in _CHANGE_SUBJECT.findall(body))
    if subject and not _CHANGE_REASON.search(body):
        return False
    # 「左を見る」のように、誰の動きかを書かない短い文は、手元の動画の人への頼みとして読む。
    if len(body) <= 20 and _CHANGE_POSE.search(body) and re.search("[うくぐすつぬぶむるてでにへ]$",body):
        return True
    if _PART_ORDER.match(body):
        return True
    # 「海辺を歩いて 4秒」のように長さを添えた文は、作る動画の頼み方なので、新しい動画として読む。
    return not timed and bool(_CHANGE_END.search(body))


_FIX_END = re.compile("(?:[てでにくへ]|だけ|たい|すぎ[るた]?|ない|長い|短い|いい|変|だめ|ダメ|いまいち|微妙|いらない|不要|不自然|おかしい|(?:切れ|ずれ|こもっ|途切れ|になっ|残っ|消え)て?い?る)$")
# 文の始めに来る、できた動画の中身や形を指す語。海辺を歩いて、水彩画で、のように、これが無い文は新しい動画の頼みとして読む。
_FIX_TOPIC = re.compile(r"(?:やっぱり?|なんか|ちょっと|少し|一番|いちばん|全体的?[にを]?|全部の?|さっきの|今の|いまの|前の|この|その|\d+(?:番目?|つ目)の?|(?:最初|最後|途中)の)*"
                        r"(?:もっと|もう少し|もうちょっと|もうちょい|\d+番目?(?:[をはがと、]|だけ)|これ[をはが]|ここ[をはが]|(?:場面|シーン|カット|クリップ|動画|映像|画面|画質|音質|色味|色合い|手[ブぶ][レれ]|手振れ|テロップ|字幕|キャプション|タイトル|文字|音楽|音量|効果音|BGM|曲"
                        r"|ナレーション|つなぎ目?|ロゴ|エンドロール|クレジット|透かし|ファイル|テンポ|順番)(?:[をがはもにとの]|上げ|下げ|消|直|だ|でか)|[字音声][がをはも]|声だけ|短くまとめ|(?:人物|背景)だけ残|TikTok|YouTube|インスタ|間延び|ループする|静止画に|余分|いらない(?:ところ|とこ|所|部分)"
                        r"|(?:最初|最後|途中|真ん中|前半|後半|終わり|頭(?!を)|後ろ(?!を))(?:の(?:ところ|とこ|方|ほう|順番|\d)|へん|[がはをにで])|盛り上がる(?:ところ|とこ)|モザイク|サイズ|縦横|顔を隠)", re.I)
# 語はあっても、映す物の動きを書いた文（曲に合わせて踊って、文字を書いて、映像を見て）
_FIX_NOT = re.compile("(?:に合わせて.|作って$|順番を待|声を出|(?:字|文字|曲|歌|タイトル)を(?:書|弾|歌|演奏)|(?:映像|動画|画面|字幕|音楽|曲)を(?:見|観|聴|聞|撮|眺)|の動画(?:を|が|に|で)?(?:作|撮|見|欲|ほ|$))")

# 直す物の名前が無くても、できた動画への頼みだと分かる文
_FIX_WHOLE = re.compile("(?:もっと|もう少し)?(?:見やす|みやす)く(?:し|な|$)|(?:もっと|もう少し)(?:きれい|綺麗|キレイ)に(?:し|$)|サムネ|(?:動きが)?(?:カクカク|かくかく|ガクガク)(?:し(?:て(?:い)?る|た)|する)?(?:の|ところ)?(?:を|は|が|から|ので)?(?:直|なめらか|滑らか|なくし|$)"
                        "|(?:冒頭|始め|はじめ|先頭)に?(?:タイトル|題名)")

def asks_fix(text):
    """作り方を自分で選んだ人の文が、手元の動画への直しか（文字がでかすぎる、2番と3番の間に別の動画を入れて）。

    asks_change は、どちらとも読める短い動き（ゆっくりうなずく、笑顔で手を振って）も直しと読む。作り方を選んだ人は
    次の動画を続けて作ることが多いので、できた動画の中身や形を指す語があり、頼む形か感想で終わる 1 文だけを直しと読む。
    """
    t = re.sub(r"\s+","",unicodedata.normalize("NFKC",text))
    body = _POLITE_END.sub("",t.rstrip("。.!！"),count=1)
    if not body or len(t) > 40 or "。" in t.rstrip("。") or GENERATE_MARK.match(text) or _NEW_MOVIE.match(t) or re.search(r"\d秒(?:間)?[。]?$|^\d+秒(?:間|で|の)",t):
        return False
    if _CHANGE_FEEDBACK.fullmatch(body) or _CHANGE_QUESTION.search(t):
        return True
    if _FIX_WHOLE.match(t):
        return True
    if _CHANGE_POSE.search(body) and not _CORE_WORD.search(body) and re.match("(?:もっと|もう少し|もうちょっと|もうちょい)",t):
        return False  # もっと左を見て。新しく作る動画の、人の動き
    return bool(_FIX_END.search(body) and _FIX_TOPIC.match(t) and not _FIX_NOT.search(t))
