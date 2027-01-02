"""1 回では作れない長さや、続けて起きる場面のある動画を、場面に分けて作り、1 本につなぐ。

動画モデルが 1 回で作れるのは 5 秒のひと続きの映像で、それより長く頼むと動きが遅くなり、続く出来事は出ないか混ざる。
場面ごとに作ってつなげば、頼んだ長さになり、書いた順に起きる。場面は、AI に考えさせず、書かれた文から決まった形で分ける。
"""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import time

from . import fine_choice, first_setup, own_picture
from .ai_movie import generate, going_on, one_sample
from .atomic_output import atomic_output, publish_new_file
from .cutting import probe, run_ffmpeg
from .pipeline import BT709_TAGS
from .disposal import own_work
from .first_setup import rest_text
from .generate_ai import moving_things
from .media_check import require_decodable_video
from .save_location import ready_work_folder, system_temp
from . import scene_clothes
from .scene_split import scenes

TEXT = ("turbo", "wan14", "wan")  # 文章だけで作れる生成モデル
GOES_ON = ("wan14i", "h3", "wan22", "ltx")  # 資料絵を最初のコマにする生成モデル。前の場面の最後のコマを渡せば、続きになる
# 文章から作る生成モデルのうち、2 場面目からを、絵から作る生成モデルで、前の場面の最後のコマから続ける物。
# 場面ごとに文章から作ると、場面が替わるたびに、人と場所が別の物になる
FOLLOWERS = {"wan14": "wan14i"}
# どの場面の絵も、最初の場面の絵を見本にして描く生成モデル。文章だけから描くと、場面が替わるたびに、人と場所と画風が替わる。
# 前の場面の最後のコマを元に描くと、構図が残って、書いた出来事が絵に出ない
SAME_LOOK = ("turbo",)
_FOLLOWER_NAMES = {"wan14i": "画像から動画 / Wan 2.2 A14B"}  # 生成モデルの一覧に出ている名前
NO_FOLLOWER = ("5 秒を超える動画は、2 場面目からを、前の場面の終わりから続けて作ります。それに使う「{name}」のモデルが、この PC にありません。\n"
               "ヘルプメニューの「モデル一覧…」で取得してから、もう一度送ってください。5 秒までの動画は、このモデルなしで作れます。")
GOES = "2 場面目からは、前の場面の終わりから続けて作ります。"
SAME = "人と服と画風がそろうように、どの場面の絵も、最初の場面の絵を見本にして描きます。"
CLOTHES = "服が書かれていないので、{clothes}にそろえます。「黒いスーツの女性」のように書くと変わります。"
EACH = ("場面ごとに文章から作るので、場面が替わると、人や場所が替わることがあります。"
        "同じ絵のまま続けるときは、生成モデルを「文章から動画 / Wan 2.2 A14B」に替えます。")
ENGINES = (*TEXT, *GOES_ON, "vace")
LONGEST = 180   # 頼める長さ（秒）
LONGEST_FROM_PICTURE = 60  # 資料絵から続けて作る長さ。続けるほど、元の絵から少しずつ離れる
CLIP = 5        # 1 場面の長さの上限（秒）
STOPPED = "できている場面は残っています。同じ文をもう一度送ると、続きから作ります。"
LOOK = "画風が書かれていないので、実写風にそろえます。「アニメ風」のように書くと変わります。"
_REDO = 1009    # 場面を作り直すたびに、シードをずらす数
SHORTEST = 2    # これより短い場面は、何が起きたかが見えない
WHOLE = {"turbo": 10, "ltx": 10}  # 出来事が 1 つなら、ここまでは分けずに作れる生成モデル（AI 作画は、1 枚の絵の中でカメラを動かす）
# 同じ出来事を続けて映すときの、カメラの置き方。映画と同じに、広く見せてから寄る
VIEWS = ("", "クローズアップ", "遠景", "横からの構図", "俯瞰", "正面")


def longest(engine):
    return LONGEST if engine in (*TEXT, "h3") else LONGEST_FROM_PICTURE


_MINUTES = re.compile(r"[\s　。、]{1,3}(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}分(?:半|間)?(?:\s{0,3}(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}秒間?)?[\s　。、]{0,3}$")
_SPAN = re.compile(r"(?:^|(?<=[\n。、/／]))[ 　]{0,8}(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}秒?\s{0,3}[-〜~～ー–－]\s{0,3}((?<![0-9０-９])[0-9０-９]{1,6})\s{0,3}秒?(?:\s{0,3}[:：、]\s{0,3}|[ 　]+)")


_TURN = re.compile(r"(?:最初|はじめ|始め|次|つぎ|続く|最後)の\s{0,3}((?<![0-9０-９])[0-9０-９]{1,6})\s{0,3}秒間?(?:は|で|に|、)\s{0,3}")


def _timed(text):
    """「0〜5秒：猫が起きる」のように時刻で書いた文を、出来事の並びと、全部の長さにする。"""
    if len(turns := [int(length) for length in _TURN.findall(text)]) > 1:  # 最初の5秒は猫が寝る。次の5秒で走る
        return _TURN.sub("", text).strip() + f"\n{sum(turns)}秒"
    ends = [int(end) for end in _SPAN.findall(text)]
    if len(ends) < 2 or ends != sorted(set(ends)):
        return text
    return re.sub(r"[/／。、]?\n+", "\n", _SPAN.sub("\n", text)).strip() + f"\n{ends[-1]}秒"


# 朝の街、昼の公園をそれぞれ5秒ずつ。書かれているのは、全体ではなく、場面 1 つの長さ
_EACH = re.compile(r"(?P<list>を|の順で)?\s?(?:(?:それぞれ|各々|各(?:場面|シーン|カット)?|(?:1|１|一)(?:場面|シーン|カット)(?:につき)?)を?\s?(?<![0-9０-９])(?P<n>[0-9０-９]{1,3})\s?秒(?:間)?(?:ずつ)?|(?<![0-9０-９])(?P<m>[0-9０-９]{1,3})\s?秒(?:間)?ずつ)(?:で|に|の|、)?(?:映して|見せて|して)?")


def whole_length(text):
    """場面 1 つの長さが書かれていれば、全体の長さに直した文にする。"""
    found = _EACH.search(text)
    if not found or not (length := int(found["n"] or found["m"])):
        return text
    rest = (text[:found.start()] + ("の順で" if found["list"] else "") + text[found.end():]).strip(" 　、。")
    return f"{rest}。{length * len(scenes(rest))}秒"


_COUNT = "(?<![0-9０-９一二三四五六七八九十])(?P<m>[0-9０-９]{1,3}|[一二三四五六七八九十])"
_ABOUT = "(?:間|くらい|ぐらい|ほど|程度|弱|強|以上|以内|前後|尺|\\s)*"
_MIN = rf"(?:長さは?|尺は?|約|およそ|だいたい|大体)?\s?{_COUNT}\s?分(?!の[0-9０-９一二三四五六七八九])(?P<half>半)?(?:\s?(?P<s>[0-9０-９]{{1,2}})\s?秒)?{_ABOUT}"
_WORK = "(?:動画|映像|ムービー|ビデオ|物語|ストーリー|アニメ|お?話|CM|ＣＭ|作品|ドラマ|映画|MV|PV|短編)"
# 動画の長さとして書かれた分。「カップ麺を3分待つ男」「5分の休憩をする人」のような、出来事の時間は読まない
_LONG = tuple(re.compile(form, re.I) for form in (
    rf"{_MIN}の(?:、|(?=[^。、\nをがはに]{{0,20}}{_WORK}))",
    rf"{_MIN}で、?(?=[^。\n]{{0,60}}(?:作って|作成し|生成し|まとめ|描いて|お願い))",
    rf"(?:合わせて|あわせて|全体で|全部で|合計で?|トータルで?|長さは|尺は|約|およそ|だいたい)\s?{_MIN}(?:で|です)?(?=$|[。、\n])",
    rf"(?:(?<=[。、\n\s])|^){_MIN}(?:で|です|の動画)?(?=$|[。\n])",
    r"\b(?:an?\s+)?(?P<m>[0-9]{1,3}|one|two|three|four|five|ten)[- ]minutes?(?:[- ]long)?(?=\s+(?:[a-z]+\s+)?(?:video|movie|clip|film|animation|story)\b|[.\s]*$)"))
_ENGLISH_COUNT = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10}
# 数の無い長さ。1 つの出来事に 4 秒では、頼まれた長さにならない
_LONGEST = re.compile(r"(?:(?:できるだけ|出来るだけ|なるべく|可能な限り)長(?:く|い動画で?に?)|最長(?:で|に|の動画で?))(?:して|作って|お願い(?:します)?)?")
_LONGER = re.compile(r"(?:(?:もっと|もう少し|少し|ちょっと)?長い(?:動画|映像)(?:で|に(?:して)?|を作って|がいい|が(?:欲|ほ)しい)|(?<![はがをもの])(?:もっと|もう少し|少し|ちょっと)?長めの?(?:動画|映像)?(?:で|に)?(?:して|作って|お願い(?:します)?)?(?=$|[。、\n\s]))")
LONGER = 30


def in_seconds(text, engine):
    """分や「長めに」で書かれた長さを外し、終わりに秒数で書いた文にする。長さと読める物が無ければ、そのまま返す。

    秒数と、読み慣れた書き方の分は、先に video_prompt が読む。ここで読むのは、残りの書き方だけ。"""
    if len(text) > 5000:
        return text
    for form in _LONG:
        if found := form.search(text):
            part = found.groupdict()
            count = part["m"].lower()
            minutes = _ENGLISH_COUNT.get(count) or ("一二三四五六七八九十".index(count) + 1 if count in "一二三四五六七八九十" else int(count))
            seconds = minutes * 60 + (30 if part.get("half") else 0) + int(part.get("s") or 0)
            break
    else:
        found = _LONGEST.search(text) or _LONGER.search(text)
        if not found:
            return text
        seconds = longest(engine) if _LONGEST.match(found[0]) else min(LONGER, longest(engine))
    before, after = text[:found.start()], text[found.end():]
    if not before.strip() or before[-1:] in "。、\n 　":
        after = after.lstrip(" 　、")
    rest = (before + after).strip(" 　、。.,")
    return f"{rest}。{seconds}秒" if seconds and re.search(r"\w", rest) else text


_LENGTH = r"(?<![0-9０-９])(?:[0-9０-９]{1,4}\s?分(?:半|間)?(?:\s?[0-9０-９]{1,4}\s?秒間?)?|[0-9０-９]{1,4}\s?秒間?)(?:くらい|ぐらい|ほど|程度)?"
_FILM = "(?:動画|映像|ムービー|ビデオ|CM|ＣＭ|コマーシャル|PR|ＰＲ|PV|MV|予告編?)"
_LENGTH_AFTER = re.compile(f"({_FILM})(?:を|は|が|、|,|\\s)?{_LENGTH}(?:で|の長さで)(?=$|[。\n]|(?:作|生成|つく|お願い))")
_LENGTH_BEFORE = re.compile(f"(^|[。\n]){_LENGTH}で、?(?=[^。\n]{{1,30}}{_FILM}(?:$|[。\n]|(?:を|お願い)))")


def _length_told(prompt):
    """「カフェの紹介動画を1分で。外観、店内」の「を1分で」を外す。長さはもう読んであり、残すと、どの場面にも「紹介動画を1分で」が付く。"""
    prompt = _LENGTH_AFTER.sub(lambda found: found[1] + ("" if found.end() == len(prompt) or prompt[found.end()] in "。\n" else "を"), prompt)
    return _LENGTH_BEFORE.sub(r"\1", prompt)


def read(text, engine="turbo", fit=False):
    """依頼の文から（秒数, 指示）を読む。長さが書かれていなければ、出来事 1 つに 4 秒ずつ取る。fit は chat_video.video_prompt と同じ。"""
    from .chat_video import video_prompt
    text = whole_length(text)
    seconds, prompt = video_prompt(_timed(text), longest(engine), None, fit)
    if seconds is None and (written := _MINUTES.search(prompt)):  # 猫が走る。寝る。3分
        seconds, _rest = video_prompt("猫が走る " + written[0].strip(" 　、。"), longest(engine), None, fit)
        prompt = prompt[:written.start()].rstrip(" 　、。") if seconds else prompt
    if seconds is None and (said := in_seconds(text, engine)) != text:
        seconds, prompt = video_prompt(said, longest(engine), None, fit)
    prompt = _length_told(prompt) if seconds else prompt
    limit = longest(engine)
    return seconds or min(limit, 4 * len(scenes(prompt, -(-limit // 4)))), prompt


def split(prompt, seconds, engine):
    """（指示, 秒数）の並び。1 回で作れる物は 1 つだけになる。"""
    events = scenes(prompt)
    # AI 作画は 1 枚の絵から作るので、2 つの出来事を 1 つの文で渡すと、同じ人が 2 人描かれる。短くても、出来事が 1 つずつ入るなら分ける。
    # 入りきらない短さでは、いままでどおり 1 枚にして、短編を勧める（one_cut.note）
    several_most = 0 if engine == "turbo" and len(events) * SHORTEST <= seconds else CLIP
    if engine not in ENGINES or seconds <= (WHOLE.get(engine, CLIP) if len(events) == 1 else several_most):
        return [(prompt, seconds)]
    return _share(events, seconds, engine)


def _share(events, seconds, engine):
    """出来事の並びを、seconds 秒の場面の（指示, 秒数）にする。"""
    count = max(-(-seconds // CLIP), min(len(events), seconds // SHORTEST))
    if len(events) > count:  # 書かれた出来事を捨てずに、短い動画に収める
        step = len(events) / count
        events = ["。".join(events[int(at * step):int((at + 1) * step)]) for at in range(count)]
    shares = [count // len(events) + (at < count % len(events)) for at in range(len(events))]
    # 前の場面から続ける所では、カメラを切り替えると、つながらない。AI 作画は、構図を替えると、絵を描き直して別の絵になる
    views = VIEWS if engine in TEXT and engine != "turbo" and engine not in FOLLOWERS else ("",)
    parts = ["。".join(filter(None, (event, views[at % len(views)]))) for event, share in zip(events, shares) for at in range(share)]
    return [(part, seconds // count + (at < seconds % count)) for at, part in enumerate(parts)]


_STYLED = re.compile(r"風(?=$|[、。，,．.\s　]|[のにで])(?<!の風)(?<![春秋北南和洋京]風)(?<!中華風)|っぽ[いく]|ジブリ|ピクサー|ディズニー|キャラ|折り紙|ゲーム|ミニチュア|レゴ|人形劇|[^、。]調(?=$|[、。のに])|アニメ|実写|写真|イラスト|水彩|油絵|油彩|ドット絵|漫画|マンガ|映画|シネマ|リアル|スケッチ|浮世絵|水墨|墨絵|版画|切り絵|粘土|クレイ|絵本|CG|３D|3D"
                     r"|anime|photo|cinematic|film|illustration|style|render|painting|cartoon|drawing|sketch|realistic|pixel|watercolor", re.I)


def style(req):
    """画風が書かれていないときに、どの場面にも足す画風。足さないと、場面ごとに、写真と絵が入れ替わる。"""
    if req.engine not in TEXT or req.engine in FOLLOWERS or req.density == own_picture.OWN or _STYLED.search(req.prompt):
        return ""  # 資料絵と手持ちのモデルには、もともとの画風がある。前の場面から続ける動画は、最初の場面の画風のまま続く
    return "、実写風" if re.search("[ぁ-んァ-ヶ一-龥]", req.prompt) else ", photorealistic"


def parts_of(req):
    """req の場面の（指示, 秒数）の並び。"""
    return [tuple(part) for part in req.parts] or split(req.prompt, req.seconds, req.engine)


def goes_on(req):
    """場面が、前の場面の最後のコマから続くか。続くときは、1 つを替えると、その後ろも合わなくなる。"""
    return (req.engine in GOES_ON or req.engine in FOLLOWERS) and not req.anchor


def worn(req):
    """服の書かれていない人に、どの場面でも着せる服（scene_clothes.chosen）。前の場面の終わりから続ける動画では、服も続くので空。"""
    if req.engine not in TEXT or req.engine in FOLLOWERS or req.reference:
        return {}
    # 場面を作り直す依頼は、シードを _REDO ずつずらしてある。余りで選べば、そのまま使うほかの場面と同じ服になる
    clothes = scene_clothes.chosen([text for text, _ in parts_of(req)], req.seed % _REDO)
    if req.redo and req.sample and not any(one in req.sample[0] for one in clothes.values()):
        return {}  # 服を決めずに作った動画。ほかの場面に合わせて、足さない
    return clothes


def sample_of(req):
    """場面の絵の見本にする、最初の場面の（文, シード）。見本を使わない生成モデルでは空。"""
    if req.engine not in SAME_LOOK:
        return ()
    return req.sample or (scene_clothes.dress(parts_of(req)[0][0], worn(req)) + style(req), req.seed)


def several(parts):
    """場面の並び parts に、出来事が 2 つ以上あるか。1 つなら、同じ絵のまま続くので、見本が要らない。"""
    return len({text for text, _ in parts}) > 1


def pictures(parts):
    """場面の並び parts に描く絵の数。同じ文が続く場面は、1 枚で足りる。"""
    return sum(at == 0 or text != parts[at - 1][0] for at, (text, _) in enumerate(parts))


def _once(req):
    """見本の計算が、1 本の動画で 1 回で済むか。作り直しでは、前の動画の見本の数値が残っていない。"""
    return req.engine == "turbo" and req.density != own_picture.OWN and not req.redo


def remade(req, parts):
    """req.redo の場面を作り直すときに、一緒に作り直す場面の番号。"""
    last = len(parts) if goes_on(req) else req.redo
    while last < len(parts) and _same_picture(req, parts, last + 1):  # 同じ絵を折り返して続ける場面は、元の絵と一緒に替える
        last += 1
    return range(req.redo, last + 1)


def follower(req):
    """req の 2 場面目からを作る、絵から作る生成モデル。1 場面の動画と、場面ごとに作る生成モデルでは空。"""
    return FOLLOWERS.get(req.engine, "") if len(parts_of(req)) > 1 else ""


def follower_ready(engine):
    """続きの場面を作る生成モデル engine のモデルが、この PC にあるか。"""
    return first_setup.model_ready(engine)


def redo(req, movie, at, text="", again=0):
    """movie（req で作った動画）の at 番目の場面だけを作り直す依頼。text は、書き直した内容。again は、同じ動画の同じ場面を、もう作り直した回数。"""
    parts = parts_of(req)
    if not 1 <= at <= len(parts):
        raise ValueError(f"この動画の場面は 1〜{len(parts)} です。作り直す場面を、その番号で書いてください。")
    if text:
        parts[at - 1] = (text, parts[at - 1][1])
    # 同じ文の場面には、1 つずつずらしたシードを使ってある。それと重ならない所まで動かす。
    # 見本は、ここで覚える。シードと一緒に替えると、そのまま使うほかの場面と、人と場所が合わなくなる
    return replace(req, parts=tuple(parts) if text else req.parts, redo=at, made_from=str(movie), seed=(req.seed + _REDO * (again + 1)) % 2 ** 31,
                   sample=sample_of(req))


def settled(req):
    """作り終えた依頼を、全部を作る依頼に戻す。次の「再生成」が、同じ場面だけを作らないように。"""
    return replace(req, redo=0, made_from="") if req.redo else req


def of_length(req, seconds):
    """長さを変えた依頼。書き直した場面の内容を残して、時間を割り当て直す。"""
    if not req.parts or seconds == req.seconds:
        return replace(req, seconds=seconds)
    events = []
    for text, _ in req.parts:
        if (event := _VIEW.sub("", text)) not in events[-1:]:
            events.append(event)
    parts = tuple(_share(events, seconds, req.engine))
    if len(parts) == 1:
        return replace(req, seconds=seconds, prompt=parts[0][0], parts=())
    return replace(req, seconds=seconds, parts=parts)


def changed_whole(req, change):
    """全部の場面に change を足した、場面の並び。書き直した場面の無い動画では、空のまま。"""
    return tuple((f"{text.rstrip('。')}。{change}", seconds) for text, seconds in req.parts)


def plan_note(req):
    """作り始めるときに伝える、場面の分け方。1 回で作るときは空。"""
    parts = parts_of(req)
    if len(parts) == 1:
        return ""
    if req.redo:
        text, seconds = parts[req.redo - 1]
        last = remade(req, parts)[-1]
        which = (f"{req.redo} 場面目だけ" if last == req.redo else f"{req.redo} 場面目から後ろ" if last == len(parts) else
                 f"{req.redo}〜{last} 場面目")
        return f"{len(parts)} 場面のうち、{which}を作り直します。前の動画は残ります。\n{req.redo}. {_shown(text)}（{seconds}秒）"
    rows = [f"{at}. {_shown(text)}（{seconds}秒）" for at, (text, seconds) in enumerate(parts, 1)]
    how = (GOES if goes_on(req) else EACH if req.engine in TEXT and req.engine not in SAME_LOOK else
           SAME if req.engine in SAME_LOOK and several(parts) else "")
    if clothes := worn(req):
        how += CLOTHES.format(clothes="、".join(f"{who}は「{what}」" for who, what in clothes.items()))
    return f"{len(parts)} 場面に分けて作り、1 本の動画につなぎます。{how}{LOOK if style(req) else ''}\n" + "\n".join(rows)


_VIEW = re.compile("。(?:" + "|".join(filter(None, VIEWS)) + ")$")


def _shown(text):
    """画面に出す場面の文。全部の長さは、場面の長さと並ぶと読み違えるので外す（作るときも、英訳の前に外れる）。"""
    return re.sub(r"[\s　]{1,3}(?<![0-9０-９])[0-9０-９]{1,6}\s{0,3}秒間?(?=。|$)", "", text) or text


def foretold(text, engine):
    """作る前に見せる、長さと場面の分け方。長さを読めないときは空。

    作り始めてから初めて見えると、思った場面にならない指示で、何分も待たせる。"""
    if engine not in ENGINES or len(text) > 2000 or not re.sub(r"[\d\s０-９。、]|秒|分", "", text):  # 書いている間に何度も読むので、とても長い文は読まない
        return ""
    try:
        seconds, prompt = read(text, engine, fit=True)
    except ValueError:  # 書きかけ
        return ""
    parts = split(prompt, seconds, engine)
    if len(parts) == 1:
        return f"{seconds} 秒の動画になります。長さは、文の終わりに「30秒」のように書いて変えられます（{longest(engine)} 秒まで）。"
    names = list(dict.fromkeys(_shown(_VIEW.sub("", text)) for text, _ in parts))
    if len(names) == 1:
        return f"{seconds} 秒の動画を、{len(parts)} 場面に分けて作ります。\n出来事を続けて書くと、書いた順に、別々の場面になります。"
    names = [name if len(name) <= 16 else name[:15] + "…" for name in names]
    shown = 4 if len(names) == 4 else 3
    rest = f"　ほか {len(names) - shown} つ" if len(names) > shown else ""
    return f"{seconds} 秒の動画を、{len(parts)} 場面に分けて作ります。\n" + "　".join(f"{at}. {name}" for at, name in enumerate(names[:shown], 1)) + rest


def _keep(req, parts):
    """できた場面を置く所。途中で止めても、同じ依頼なら続きから作れるように、依頼の中身から名前を決める。"""
    # 使っていない項目は数えない。版が替わっても、途中で止めた動画の続きから作れるように
    marks = {name: value for name, value in vars(req).items() if name != "destination" and (value or name not in ("parts", "redo", "made_from", "sample"))}
    marks["look"] = style(req)
    if clothes := worn(req):  # 服を決めずに作っていた版の場面と、混ぜない
        marks["worn"] = clothes
    if req.engine in FOLLOWERS:  # 場面ごとに文章から作っていた版の場面を、続きの場面と混ぜない（そこで絵が替わる）
        marks["follows"] = FOLLOWERS[req.engine]
    if req.engine in SAME_LOOK:  # 文章だけから描いた版と、前の絵に描き継いだ版（drawn_on）の場面も、混ぜない。出来事が 1 つなら、作り方は同じ
        marks["same_look" if several(parts) else "drawn_on"] = True
    # 同じ名前のまま中身が替わった絵やモデルで作った場面を、混ぜない
    if req.reference:
        marks["reference"] = sha256(Path(req.reference).read_bytes()).hexdigest()
    if req.engine == "turbo" and req.density == own_picture.OWN and os.path.isfile(model := own_picture.chosen()):
        marks["model"] = [model, os.path.getsize(model), os.path.getmtime(model)]
    name = sha256(json.dumps([marks, parts], ensure_ascii=False, default=str, sort_keys=True).encode()).hexdigest()[:8]
    # 空きの無いドライブでは、作成と同じ、替えた先に置く
    return Path(ready_work_folder(req.destination) or system_temp()) / f"moviemaker-long-{name}"


def _cleaned_later(folder):
    """folder が「片付け」の見る所にあるか。ユーザーの動画のディレクトリに逃がしたときは、見ない。"""
    return folder.parent in (Path(system_temp()), Path(os.environ.get("LOCALAPPDATA") or ".", "MovieMaker", "work"))


_joined = {}  # つなぎ終えた動画の、場面を置いた所。保存を待っている


def kept(req):
    """途中で止めた依頼の、残っている場面の数。"""
    try:
        return len(list(_keep(req, parts_of(req)).glob("clip-*.mp4")))
    except OSError:  # 資料絵が消えている
        return 0


def forget(req):
    """動画を保存し終えたあとに、場面を消す。保存に失敗したときに、もう一度つなぐだけで済むように、それまでは残す。"""
    if folder := _joined.pop((req.destination, req.prompt), None):
        shutil.rmtree(folder, ignore_errors=True)


def make(req, destination, check, stage, preview=None):
    folder = _keep(req, parts_of(req))
    try:
        with own_picture.kept(), one_sample(folder / "sample" if _once(req) and several(parts_of(req)) else None):  # 作っている間に「絵」の欄を替えても、この動画は、同じモデルで描き終える
            poster = _make(req, destination, check, stage, preview, folder)
            _joined[req.destination, req.prompt] = folder
            return poster
    except BaseException:
        if not _cleaned_later(folder):
            shutil.rmtree(folder, ignore_errors=True)
        raise


def _make(req, destination, check, stage, preview, folder):
    """req の動画を destination に作り、表紙の絵を返す。"""
    parts = parts_of(req)
    if len(parts) == 1:
        return generate(req, destination, check, stage, preview)
    follow = follower(req)
    if follow and not follower_ready(follow):  # 最初の場面を何分も掛けて作ってから、止まらないように
        raise ValueError(NO_FOLLOWER.format(name=_FOLLOWER_NAMES[follow]))
    folder.mkdir(parents=True, exist_ok=True)
    look, clothes = style(req), worn(req)
    sample = sample_of(req) if req.sample or several(parts) else ()
    own_work(folder)
    if req.redo:
        stage("準備", "前の動画から、そのまま使う場面を取り出しています。")
        _take_out(req, parts, folder, check)
    poster, files = None, []
    spent, done = 0, []  # この回に作った場面の、かかった時間と、それぞれの手間
    for at, (prompt, seconds) in enumerate(parts, 1):
        check()
        file = folder / f"clip-{at:02d}.mp4"
        scene, reference = req, req.reference
        # 同じ指示が続く所は、シードを変える。同じままだと、同じ映像が繰り返される
        seed = (req.seed + sum(text == prompt for text, _ in parts[:at - 1])) % 2 ** 31
        if files and goes_on(req):
            reference = str(_last(files[-1], folder / f"last-{at - 1:02d}.png"))
            if follow:  # 続きのモデルは、アプリの置き場の物を、作成の処理が探す
                scene = replace(req, engine=follow, model_path="", model_profile="")
        head = f"場面 {at} / {len(parts)}"
        if done and spent > 10 * len(done):  # すぐに終わる物では、目安を出さない
            left = sum(_work(req, parts, later) for later in range(at, len(parts) + 1)
                       if not (folder / f"clip-{later:02d}.mp4").exists())
            if left:
                head += f"（ここから全部で 約 {rest_text(spent / sum(done) * left)}）"
        if _usable(file):
            stage(head, "前の動画の場面を、そのまま使います。" if req.redo else "前に作った場面を使います。")
        elif files and at != req.redo and _same_picture(req, parts, at) and _enough(files[-1], seconds, req.fps):
            # 描き直すと、別の絵になる。前の場面の終わりのコマから、同じ絵のまま逆向きに進めて続ける。
            # 作り直すように頼まれた場面は、折り返さない（同じ映像がもう一度できる）
            stage(head, "前の場面と同じ絵のまま、カメラを折り返して続けます。")
            began = time.monotonic()
            if _moved_on(replace(req, prompt=scene_clothes.dress(prompt, clothes) + look, seconds=seconds, reference=reference, seed=seed, sample=sample), file, at, check,
                             lambda title, detail: stage(f"{head}　{title}", detail), preview):
                spent += time.monotonic() - began
                done.append(_work(req, parts, at) or 1)
            else:
                atomic_output(file, lambda tmp: _turned(files[-1], tmp, seconds, req, check), ".mp4", publish=publish_new_file)
        else:
            def one(tmp):
                nonlocal poster
                with going_on(None, _note(file, at) if at < len(parts) and _same_picture(req, parts, at + 1) else None):
                    made = generate(replace(scene, prompt=scene_clothes.dress(prompt, clothes) + look, seconds=seconds, reference=reference, seed=seed, sample=sample), tmp, check,
                                    lambda title, detail: stage(title if title in _KEPT_TITLES else f"{head}　{title}", detail), preview)
                poster = made if at == 1 else poster
            began = time.monotonic()
            try:
                file.unlink(missing_ok=True)
                _note(file, at).unlink(missing_ok=True)  # 前に途中で止まった回の絵で、次の場面を続けない
                atomic_output(file, one, ".mp4", publish=publish_new_file)
                spent += time.monotonic() - began
                done.append(_work(req, parts, at) or 1)
            except Exception as exc:
                if at > 1 and type(exc).__name__ != "Stopped" and _cleaned_later(folder):  # ほかの所に作った場面は、このあと消える
                    raise RuntimeError(f"{exc}\n{at - 1} 場面目までは残っています。同じ文をもう一度送ると、続きから作ります。") from exc
                raise
        files.append(file)
    check()
    stage("つなぎ", f"{len(files)} 場面を 1 本にしています。")
    listing = folder / "clips.txt"
    listing.write_text("".join(f"file '{file.name}'\n" for file in files), encoding="utf-8")
    # どの場面も、同じ大きさ、同じ形式で作ってあるので、画質を落とさずにつなげる
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(destination)],
               lambda: check() or False)
    require_decodable_video(destination)
    if poster is None:
        poster = _first(files[0])
    return poster


def _note(file, at):
    """at 番目の場面の絵と動きの控えを置く所。"""
    return file.parent / "moving" / f"{at:02d}.json"


def _moved_on(scene, file, at, check, stage, preview):
    """前の場面の絵の控えがあれば、時間を先へ進めて、カメラだけを戻した場面を file に作る。作れなければ False。"""
    before = _note(file, at - 1)
    if not before.is_file():
        return False
    from . import debuglog
    try:
        with going_on(before, _note(file, at)):
            atomic_output(file, lambda tmp: generate(scene, tmp, check, stage, preview), ".mp4", publish=publish_new_file)
        return True
    except (OSError, RuntimeError, ValueError) as exc:
        check()
        if isinstance(exc, InterruptedError):
            raise
        debuglog.write("前の場面の動画を折り返して続けます", f"{type(exc).__name__}: {exc}")
        _note(file, at).unlink(missing_ok=True)  # 折り返した場面の次を、作れなかった場面の続きにしない
        return False


def _same_picture(req, parts, at):
    """at 番目の場面が、前の場面と同じ 1 枚の絵の続きか。AI 作画で、同じ指示が続く所。"""
    return req.engine == "turbo" and at > 1 and parts[at - 1][0] == parts[at - 2][0]


def _work(req, parts, at):
    """at 番目の場面を作る手間。ほかの場面との比にだけ使う。"""
    if req.engine not in SAME_LOOK:
        return parts[at - 1][1]  # 動画モデルは、長さに応じて時間がかかる
    if at != req.redo and _same_picture(req, parts, at):
        # 動く物があれば、絵は描かずに、コマだけを作り直す。無ければ、前の場面の映像を折り返すだけで、すぐ終わる
        return (.5 if req.density == own_picture.OWN else .2) if moving_things(req.prompt) else 0
    return 2 if at > 1 and several(parts) and not _once(req) else 1  # 2 場面目からは、見本も計算する


def made_lengths(req):
    """req で新しく作る場面の、秒数の並び。"""
    parts = parts_of(req)
    return [parts[at - 1][1] for at in (remade(req, parts) if req.redo else range(1, len(parts) + 1))]


def work(req):
    """場面ごとの手間の並び。進みの割合を、かかる時間に近づける。すぐ終わる場面も、少しは進むようにする。"""
    parts = parts_of(req)
    made = remade(req, parts) if req.redo else range(1, len(parts) + 1)
    return [max(.1, _work(req, parts, at) if at in made else 0) for at in range(1, len(parts) + 1)]


def _enough(file, seconds, fps):
    """file に、seconds 秒の場面を折り返して作れるだけのコマがあるか。"""
    try:
        return probe(file).duration * fps >= seconds * fps - 1
    except (OSError, RuntimeError, ValueError):
        return False


def _turned(before, destination, seconds, req, check):
    """before を終わりのコマから逆向きに再生した、seconds 秒の場面を destination に作る。ほかの場面と同じ形式にして、つなげるようにする。"""
    run_ffmpeg(["-i", str(before), "-an", "-vf", "reverse", "-frames:v", str(seconds * req.fps), "-c:v", "libx264", "-crf", str(req.crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", *BT709_TAGS, str(destination)], lambda: check() or False)


def _take_out(req, parts, folder, check):
    """前の動画を場面の切れ目で分け、そのまま使う場面を folder に置く。画質は落とさない。"""
    kept = [at for at in range(1, len(parts) + 1) if at not in remade(req, parts)]
    if all(_usable(folder / f"clip-{at:02d}.mp4") for at in kept):
        return  # 途中で止めたあとの続き
    if not os.path.isfile(req.made_from):
        raise ValueError(f"前の動画が見つからないので、場面だけを作り直せません: {Path(req.made_from).name}\n動画を元の場所に戻すか、全部を作り直してください。")
    ends = [sum(seconds for _, seconds in parts[:at]) for at in range(1, len(parts))]
    # 場面の始まりは、必ず絵が丸ごと入ったコマ（キーフレーム）になっている。丸めの誤差で次のコマに送られないよう、半コマ手前で切る
    run_ffmpeg(["-i", req.made_from, "-map", "0:v:0", "-c", "copy", "-f", "segment", "-reset_timestamps", "1", "-segment_start_number", "1",
                "-segment_times", ",".join(f"{end - .5 / req.fps:.4f}" for end in ends), str(folder / "was-%02d.mp4")], lambda: check() or False)
    made = sorted(folder.glob("was-*.mp4"))
    try:
        fits = len(made) == len(parts) and all(abs(probe(file).duration - seconds) < .1 for file, (_, seconds) in zip(made, parts))
    except ValueError:
        fits = False
    if not fits:
        raise ValueError("この動画は、作ったときの場面の切れ目が見つからないので、場面だけを作り直せません。「再生成」と送ると、全部を作り直します。")
    for at in kept:
        os.replace(made[at - 1], folder / f"clip-{at:02d}.mp4")


_KEPT_TITLES = ("要確認", "縮めて作成", fine_choice.NAME)  # 画面が、段の名前で見分けて、チャットに残す物


def _usable(file):
    try:
        if not os.path.getsize(file):
            return False
        require_decodable_video(file)
        return True
    except Exception:
        return False


def _last(file, picture):
    """file の最後のコマを picture に書く。"""
    # 終わりの 1 秒を読み、同じファイルに書き重ねる。残るのが最後のコマになる
    run_ffmpeg(["-sseof", "-1", "-i", str(file), "-update", "1", str(picture)], lambda: False)
    return picture


def _first(file):
    from types import SimpleNamespace

    from .instruction import QImage, first_picture
    image = first_picture(file).convertToFormat(QImage.Format.Format_RGB888)
    data, width, height, line = bytes(image.constBits()), image.width(), image.height(), image.bytesPerLine()
    return SimpleNamespace(data=b"".join(data[row * line:row * line + width * 3] for row in range(height)), width=width, height=height)
