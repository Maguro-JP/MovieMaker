"""Prepare local image-to-video requests from the active illustration."""
from pathlib import Path
from hashlib import sha256
from dataclasses import replace
import re
from .instruction import Request
from .motion_plan import MotionPlan
from .chat_commands import acting,describe


def sample():
    return Path(__file__).resolve().parents[1]/"examples"/"idle"/"03-fox.png"


# 数は 6 桁まで、区切りのあとの空白は 20 文字までで区切って読む。区切らないと、数字や改行の長い並びに、
# 文字数の 2 乗の時間が掛かり、チャットが止まる。
_DIGITS = r"\d{1,6}"
_FPS = re.compile(r"(" + _DIGITS + r"(?:\." + _DIGITS + r")?)\s*(?:fps|コマ毎秒)", re.I)

_FPS_FIRST = re.compile(r"fps ?[:：=] ?(" + _DIGITS + r")(?!\d|\s*秒)", re.I)  # fps:60
_MINUTES = re.compile(r"(?<![\d時])(\d{1,4})[ \t]?分[ \t]?$")  # 「1分30秒」の、秒の前


def _cut_number(text, match):
    """6 桁を超える数の、後ろの桁だけを読んだか。その数は、どの上限も超えているので通さない。"""
    start = match.start(1)
    return start > 0 and text[start].isdigit() and text[start-1].isdigit()


def output_fps(text, default=60):
    text = _FPS_FIRST.sub(r"\1fps ", text)
    rates = list(_FPS.finditer(text))
    if not rates:
        return default
    rate = float(rates[-1][1])
    if rate not in (24,30,48,60,120) or _cut_number(text, rates[-1]):
        raise ValueError("出力は24、30、48、60、120 fpsから指定してください。")
    return int(rate)


# Strip only a standalone duration at an edge, not prose such as "hold for 2 seconds".
# 「4-5秒」の横線は、負の印ではなく範囲の印。
_DURATION = r"((?:(?<!\d)[-−－]\s*)?" + _DIGITS + r"(?:[.．]" + _DIGITS + r")?)"
_CONTROL = _DURATION + r"[ \t]*(?:秒|secs?\b|seconds?\b)"
_SEPARATOR = r"[。．.!！:：,、，;；\n]"
_DURATION_FIRST = re.compile(r"^\s*" + _CONTROL + r"[ \t]*" + _SEPARATOR + r"\s*", re.I)
_DURATION_LAST = re.compile(r"(?<!\d)" + _SEPARATOR + r"\s{0,20}" + _CONTROL + r"[ \t]*[。.!！]?\s*$", re.I)
_DURATION_ANYWHERE = re.compile(_DURATION + r"\s*秒")
# 「10秒数える子供 4秒」のように、動作に掛かる秒数のあとに、空白で区切って終わりに書いた秒数は、長さの設定として先に使う。
# どちらとも読める文（8秒の動画 最後 2秒）は、今までどおり、先に書いた秒数を使う。
_COUNTED = re.compile(r"(?:間)?(?:数え|かぞえ|待[たちつっ]|歩[いかきくけ]|走[っらりる]|止ま|踊[っらりる]|眠[っらりる]|見つめ)")
_SET_APART = re.compile(r"(?<!最初)(?<!最後)(?<!残り)(?<!途中)(?<!あと)(?<!前半)(?<!後半)(?<=[^\s、。])[ \u3000]" + _DURATION + r"\s*秒\s*$")


def video_prompt(text, limit, default=4, fit=False):
    """文から秒数を読み、（秒数, 依頼の文）を返す。秒数が書かれていなければ default を使う。

    fit は、使えない秒数を断らずに、作れる中でいちばん近い秒数にするか。"""
    edge = _DURATION_FIRST.match(text) or _DURATION_LAST.search(text)
    # 「残り3秒、選手がシュートを放つ」は、試合の残り時間で、動画の長さではない。「残り10秒のカウントダウン」は、その長さの動画になる
    legacy = next((found for found in _DURATION_ANYWHERE.finditer(text) if not re.search(r"(?:残り|のこり|あと)\s{0,3}$", text[max(0, found.start()-8):found.start()]) or text[found.end():found.end()+1] == "の"), None)
    if edge and legacy and legacy.start(1) < edge.start(1):
        edge = None
    amount = edge or legacy
    from .generate_ai import _JAPANESE, ends_with_label, written_seconds
    if amount and (minutes := _MINUTES.search(text[max(0, amount.start(1)-8):amount.start(1)])):
        seconds = written_seconds(text)
        if seconds is None and _COUNTED.match(text, amount.end()):  # 猫が1分30秒歩く
            seconds = int(minutes[1])*60 + float(amount[1].replace("．", "."))
        # 「1分1秒を争うレース」の数は、長さではない。文は変えない。長さは、英訳の前に分ごと外れる
        return (default if seconds is None else _fit(seconds, limit, fit)), text
    # 5 seconds、五秒、1分。英語だけの文（hold for 2 seconds, then blink）は、訳さずに渡すので、長さとしても読まない
    if not amount and _JAPANESE.search(text) and (seconds := written_seconds(text)):
        return _fit(seconds, limit, fit), text
    if edge and ends_with_label(text[:edge.start()]):
        edge = None  # 「長さ：5秒」は、見出しの語と一緒に英訳の前に外れる
    if amount and not edge and _COUNTED.match(text, amount.end()):
        amount = _SET_APART.search(text) or amount  # 文は変えない。終わりの秒数は、英訳の前に外れる
    if not amount:
        return default, text
    value = amount[1]
    prompt = (text[:edge.start()] + text[edge.end():]).strip() if edge else text
    if fit:
        number = float(re.sub(r"\s", "", value).translate(str.maketrans("−－．", "--.")))
        return limit if _cut_number(text, amount) else min(limit, max(1, round(number))), prompt or text
    return _whole_seconds(value, limit, cut=_cut_number(text, amount)), prompt or text


def _fit(seconds, limit, fit):
    """読めた秒数を、fit なら作れる中でいちばん近い整数にし、そうでなければ作れない秒数を断って返す。"""
    return min(limit, max(1, round(min(seconds, 999999)))) if fit else _whole_seconds(f"{seconds:g}" if seconds < 1e6 else "999999", limit)


def _whole_seconds(value, limit, cut=False):
    """書かれた秒数を整数で返す。作れない秒数は断る。cut は、桁が多すぎて、後ろの桁だけを読んだか。"""
    if cut:
        raise ValueError(f"この方式は1〜{limit}秒で指定してください。")
    if "." in value or "．" in value:
        raise ValueError("秒数は整数で指定してください。")
    if value.startswith(("-", "−", "－")) or not 1 <= int(value) <= limit:
        raise ValueError(f"この方式は1〜{limit}秒で指定してください。")
    return int(value)


_LENGTH_ONLY = re.compile(r"\s*(?:長さ[はを]?[ \u3000]?)?" + _CONTROL + r"\s*[。.!！]?\s*", re.I)
_LENGTH_TAIL = re.compile(r"(?:(?<=秒)|(?<=\d分))(?:間)?(?:で|に(?:して)?)?(?:作って|お願い(?:します)?)?(?:ください)?[。.!！]?$")
# このあとの秒数は、動画の一部（最後の 2秒）か、数え上げ（1秒、2秒）。
_PART_OR_COUNT = re.compile(r"(?:(?:最初|最後|残り|途中|あと|前半|後半)[のはに]?|秒)[、,，]?\s*$")

# 空白のあとの秒数は、助詞のすぐあとなら、出来事の秒数（静止する時間は 2秒、赤い服で 3秒）。「長さは 3秒」は長さ。
_OF_AN_EVENT = re.compile(_PART_OR_COUNT.pattern + r"|(?<!長さ)(?:は|を|が|の|で|まで)$")


def _in_seconds(body):
    """終わりに分けて書いた「1分」「五秒」「5 seconds」を「60秒」の形にそろえる。初めの依頼と同じ決まりで読む。

    「お湯を入れて 3分」の「3分」は出来事の時間かもしれないので、分は、初めの依頼で長さと読む形と、
    変え方（もっと明るく、夜にして）のあとだけを読む。"""
    from .generate_ai import _LENGTH, _MINUTES_WORD, _SENTENCE, written_seconds
    if (first := re.match(rf"(?:{_LENGTH})(?=[。\n])", body[:60], re.I)) and not re.fullmatch(_DURATION + r"\s*秒間?", first[0]):
        seconds = written_seconds(first[0])  # 五秒。夜にして
        return body if seconds is None else f"{min(seconds, 999999):g}秒{body[first.end():]}"
    match = re.search(rf"(?:^|(?<=[\s、。,，]))(?:{_LENGTH})$", body.rstrip("。.!！")[-60:], re.I)
    if not match or re.fullmatch(_DURATION + r"\s*秒間?", match[0]):
        return body
    start = max(0, len(body.rstrip("。.!！")) - 60) + match.start()
    head = body[:start].rstrip()
    if re.search("[一二三四五六七八九十]\\s*[、,，]$", head):
        return body  # 「二、三秒」は、おおよその長さ。「三秒」だけを切り取ると、「二」が変える内容として残る
    said = head.rstrip("、,，。\n ")
    if _MINUTES_WORD.search(match[0]) and said and not re.search("く$|[くに]して$", said) and not _SENTENCE.search(said[-200:]):
        return body
    seconds = written_seconds(match[0])
    return body if seconds is None else f"{body[:start]}{min(seconds, 999999):g}秒"


def added_length(text, limit):
    """作り直しに足す文から（秒数, 残りの文）を返す。長さとして書かれた秒数が無ければ（None, 元の文）を返す。

    長さと読むのは、句として分けて書いた秒数（3秒、夜にして 3秒、3秒。夜にして）だけ。前の動画に長さがあるので、
    出来事の秒数（2秒後に振り向く、10秒数える）を長さと読むと、頼んでいない長さに変わる。"""
    body = _LENGTH_TAIL.sub("", text.strip())
    # 桁の多すぎる数も、作れない長さとして断れるように、読める桁数にそろえる
    body = re.sub(r"(?<!\d)\d{7,}(?=[ \t]{0,20}秒)", "999999", body)
    body = re.sub(r"(?<!\s)[ \u3000]{2,20}(?=\S{1,16}$)", " ", body)
    body = _in_seconds(body)
    match = _LENGTH_ONLY.fullmatch(body) or _DURATION_LAST.search(body) or _SET_APART.search(body)
    if match and (_OF_AN_EVENT if match.re is _SET_APART else _PART_OR_COUNT).search(body[max(0, match.start()-20):match.start()]):
        match = None
    if not match and (match := _DURATION_FIRST.match(body)) and _DURATION_ANYWHERE.match(body, match.end()):
        match = None
    if not match:
        return None, text
    rest = (body[:match.start()]+body[match.end():]).strip()
    return _whole_seconds(match[1], limit), re.sub(r"[、。,，]?[ \u3000]?長さ[はを]?$", "", rest)


NO_PICTURE_NOTICE = "絵の内容が書かれていません。何を映すかを書いてください（例: 猫が歩く 4秒）。"


def require_picture(prompt, engine, marked=False):
    """設定の語や記号しか無い依頼の文を、作成を始める前に断る。marked は、「生成: 」の印を外した文かどうか。

    作成を始めてからワーカーが断ると、準備の時間を待ったあとで、エラーの窓になる。
    読み方は、ワーカーが英訳の前に使う物（generate_ai）をそのまま使い、断る文と言葉をそろえる。
    断るのは、ワーカーが必ず断る文（日本語の設定の語だけ）。記号や英字の設定だけの文は、ワーカーがそのまま渡して
    作成に進むので、止めない。ただし、文章だけから作る動画モデルと AI 作画に、新しい動画と決めて送った文は、
    絵の内容が無ければ何も映せないので、ここで断る。"""
    from .generate_ai import _JAPANESE, picture_clauses, translation_units
    # 長い文を貼ったときは、始めの方に絵の内容があれば、残りを読まない。全部を読むと、その間、画面が止まる。
    if len(prompt) > 800 and (head := re.match(r"[\s\S]{1,400}[。\n]", prompt)) and translation_units(head[0]):
        return
    if translation_units(prompt) or picture_clauses(prompt):
        return
    if _JAPANESE.search(prompt) or (marked and engine in ("wan14", "wan", "turbo")):
        raise ValueError(NO_PICTURE_NOTICE)


def require_startable(text, engine, fps):
    """資料絵から作る生成モデルに送った文を、作成と同じ順（秒数、fps、絵の内容）と言葉で断る。断る所が無ければ何もしない。

    資料絵を選んでもらう前に呼ぶ。選んだあとで断ると、選んだ手間が無駄になる。"""
    if engine not in ("wan14i", "h3", "wan22", "vace", "ltx"):
        return
    from .long_movie import longest
    prompt = video_prompt(text, longest(engine))[1]
    output_fps(text, fps)
    require_picture(prompt, engine)


def shrink_notice(req):
    """LTX-Video の上限に合わせて資料絵を縮める依頼なら、利用者に知らせる 1 行を返す。"""
    if req.engine != "ltx":
        return ""
    from .ltx_input import oversize, shrunk_size
    from .reference_picture import load
    try:
        image = load(req.reference)
    except ValueError:
        return ""
    width, height = image.width(), image.height()
    if not oversize(width, height):
        return ""
    w, h = shrunk_size(width, height, req.size)
    return f"資料絵（{width}×{height}）は LTX-Video の上限を超えるため、縦横比を保って {w}×{h} に縮小して使います。"


# 横長・縦長の資料絵に使う寸法。Wan 2.2 と MiniMax H3 は 32 の倍数、VACE は 16 の倍数に限られる。
# Wan 2.2 は、画素数を 768x512 とほぼ同じにして、GPU のメモリーと作成の時間を増やさない。
_WIDE = {"wan14i": ((832,480),(480,832)), "h3": ((864,480),(480,864)), "wan22": ((832,480),(480,832)), "vace": ((768,432),(432,768))}


def closest_size(width, height, engine):
    """縦横比がいちばん近い寸法を選び、足す帯と切り落とす端を少なくする。

    比の差ではなく、比どうしの割合で比べる。差で比べると、縦長（比が 1 より小さい）の違いが小さく見え、
    縦と横を入れ替えた絵に、入れ替えた寸法が選ばれない。"""
    def kept(size):
        across, down = size[0] * height, size[1] * width
        return min(across, down) / max(across, down)
    return max(((512,768),(768,512),(640,640),*_WIDE[engine]), key=kept)


def video_size(reference, engine):
    """資料絵から、生成モデル engine で作る動画の寸法を選ぶ。

    寸法の決まりは生成モデルごとに違う。あるモデルで選んだ寸法は、ほかのモデルでは作れないことがあるので、
    モデルを替えたら持ち越さずに選び直す。
    """
    from .reference_picture import load
    image = load(reference)
    if engine == "ltx":
        from .ltx_input import reference_size
        return reference_size(image.width(), image.height())
    return closest_size(image.width(), image.height(), engine)


def require_reference(reference):
    reference = Path(reference)
    if not reference.is_file():
        raise ValueError("資料絵を選び直してください。")
    return reference


def require_length(engine, seconds):
    """前の依頼の秒数が、選択中の生成モデルの上限を超えるときは、短くして作らずに断る。"""
    from .long_movie import longest
    if seconds>longest(engine):
        raise ValueError(f"このモデルは{longest(engine)}秒までです。条件を維持するには別のモデルを選んでください。")


# 前の依頼を作り直す頼み方。「別案の衣装を着た人が歩く」のような普通の依頼を取り違えないよう、
# 言葉のあとが、頼む言い方か、空白か、句読点の物だけを読む。
_VARIANT = re.compile(r"\s*(?:再生成|別案|作り直し)(?:[をでも]?(?:作って|出して|(?:作成|生成)(?:して)?|お願い(?:します)?)?|し?て)"
                      r"(?:ください|下さい|ほしい|欲しい)?(?:[\s：:、,。．.！!？?]+(?!と[言い書]|という|と、|され)(.*))?", re.S)


def variant_change(text):
    """前の依頼を作り直す文なら、足す変更（無ければ空の文字列）を返す。作り直す文でなければ None を返す。"""
    match = _VARIANT.fullmatch(text)
    return (match[1] or "").strip() if match else None


def variant(previous, change, reference, output, *, engine, fps):
    """前の依頼 previous の文に change を足し、資料絵 reference と生成モデル engine で作り直す依頼を返す。

    前と同じ動画にならないよう、シードを変える。変更に秒数と fps が書かれていれば、初めての依頼と同じ読み方で使う。"""
    from .long_movie import changed_whole, longest, of_length, settled
    require_reference(reference)
    previous = settled(previous)
    seconds, change = video_prompt(change, longest(engine), None)
    if seconds is None:
        seconds = previous.seconds
        require_length(engine, seconds)
    previous = of_length(previous, seconds)
    parts = changed_whole(previous, change) if change else previous.parts
    return replace(previous, parts=parts, prompt=(previous.prompt.rstrip("。")+"。"+change if change else previous.prompt), seconds=seconds,
                   fps=output_fps(change,output_fps(previous.prompt,fps)), destination=str(output), size=video_size(reference,engine),
                   anchor=previous.anchor or _anchored(change), engine=engine, reference=str(reference),
                   seed=(previous.seed+1)%2147483648)


# 文に書かれた、画面の向き。絵の中身を言う言葉（「縦長の窓」「正方形の箱」「横向きの女性」）で向きを変えないよう、
# 動画や画面を指す語か、形を言い切る助詞が続く物だけを読む。
_FOR_PHONE = (r"(?:(?:スマホ|スマートフォン|携帯|TikTok|ティックトック|インスタ(?:グラム)?|Instagram|YouTube ?ショート|ショート(?:動画)?|リール)"
              r"(?:用|向け)(?:に|の)?[ \u3000]*)?")
_RATIO = r"(?<![\d０-９:：]){}[ ]?[:：][ ]?{}(?![\d０-９:：])"
_SHAPE_WORDS = (
    ("tall", r"縦長|縦型|縦向き|縦位置|縦画面|縦動画|縦(?=の?(?:動画|画面|映像))|" + _RATIO.format("(?:9|９)", "(?:16|１６)")),
    ("wide", r"横長|横型|横画面|横動画|横(?=の?(?:動画|画面|映像))|" + _RATIO.format("(?:16|１６)", "(?:9|９)")),
    ("square", r"正方形|真四角|ましかく|スクエア|" + _RATIO.format("(?:1|１)", "(?:1|１)")),
)
_SHAPE_TAIL = (r" ?(?:の?(?:動画|画面|映像|ムービー|サイズ|比率))?"
               r"(?:を?(?:作って|作成して|生成して|お願い(?:します)?)(?:ください)?|で|に(?:して)?(?=[、。 \u3000\n]|$)|(?=[、。 \u3000\n]|$))"
               r"[、。]?[ \u3000]*")
_SHAPE = re.compile(_FOR_PHONE + "(?:" + "|".join(f"(?P<{name}>{words})" for name, words in _SHAPE_WORDS) + ")" + _SHAPE_TAIL)

# 文章だけから作る生成モデルの、縦と正方形の大きさ。横は、生成モデルごとのいつもの大きさのまま。
# Wan は 832×480、480×832、624×624 で作ってから、この大きさに合わせる（generate_ai.wan_size）。
SHAPED = {"turbo": {"tall": (720, 1280), "square": (1080, 1080)},
          "h3": {"tall": (480, 864), "square": (640, 640)},
          "wan14": {"tall": (480, 832), "square": (624, 624)},
          "wan": {"tall": (360, 640), "square": (480, 480)}}
_ASPECT = {"tall": (720, 1280), "square": (1080, 1080)}


def shaped(text):
    """依頼の文から（向き, 向きの言葉を除いた文）を読む。向きは "tall"、"wide"、"square" で、書かれていなければ ""。

    向きの言葉を文に残すと、絵の指示として訳され、出来事の数（長さ）にも数えられるので、読んだら除く。
    2 つ書かれていたら、先の物を使う。"""
    found = ""
    def take(match):
        nonlocal found
        found = found or match.lastgroup
        return ""
    rest = _SHAPE.sub(take, text)
    if not found:
        return "", text
    return found, re.sub(r"[ \u3000]{2,}", " ", rest).strip(" \u3000、。\n")


def shaped_size(engine, shape):
    """文章だけから作る生成モデル engine で、shape の向きに作る大きさ。横と、向きを決めていない生成モデルは None。"""
    return SHAPED.get(engine, {}).get(shape)


def shape_text(size):
    """横でない大きさを、返事に書く形にする。横は、いつもの形なので書かない。"""
    width, height = size
    return "" if width > height else f"{'縦' if height > width else '正方形'} {width}×{height}"


def _anchored(text):
    return bool(re.search(r"待機|元の姿勢に戻|\bidle\b", text, re.I))


DRAWN_FIRST = "資料絵が選ばれていないので、文章から最初の絵を描いて、その絵から動画にします。絵を指定するときは「＋ 資料絵を選ぶ」で選んでください。"


def request_from_text(text, output, *, engine, model_path="", seed=41, fps=60, stabilize=False):
    """資料絵を選ばずに、絵から作る生成モデル engine へ送った文の依頼。最初の絵は、作成の始めに文章から描く（reference は空）。

    絵が無いので、寸法は、文に書かれた向き（書かれていなければ横長の 16:9）に近い物を選ぶ。"""
    shape, text = shaped(text)
    if shape and not text:
        raise ValueError(NO_PICTURE_NOTICE)  # 向きだけの文では、最初の絵を描けない
    aspect = _ASPECT.get(shape, (1280, 720))
    if engine == "ltx":
        from .ltx_input import reference_size
        size = reference_size(*aspect)
    else:
        size = closest_size(*aspect, engine)
    from .long_movie import read
    seconds, prompt = read(text, engine)
    return Request(prompt, None, seconds, output_fps(text, fps), str(output), stabilize=stabilize, size=size, anchor=_anchored(text),
                   engine=engine, reference="", model_path=model_path, seed=seed)


def request(reference,text,output,previous=None,wan=False,*,engine=None,model_path="",seed=41,fps=60,stabilize=False):
    reference = require_reference(reference)
    engine = engine or ("wan22" if wan else "portrait")
    if engine in ("wan14i","h3","wan22","ltx","vace"):
        size = video_size(reference, engine)
        from .long_movie import read
        seconds, prompt = read(text, engine)
        anchor = _anchored(text)
        return Request(prompt,None,seconds,output_fps(text,fps),str(output),stabilize=stabilize,size=size,anchor=anchor,engine=engine,reference=str(reference),model_path=model_path,seed=seed)
    if re.search("歩[くきい]|走[るりっ]|踊|ジャンプ|飛び|振り向|手を振|回転|ダンス|立ち上が",text):
        raise ValueError("待機モデルではその全身動作を生成できません。Wan 2.2 を選んでください。")
    digest = sha256(reference.read_bytes()).hexdigest()
    config = Path(previous).with_suffix(".motion.json") if previous else sample().with_name("idle.motion.json")
    if not previous and digest!=sha256(sample().read_bytes()).hexdigest():
        return None
    plan = MotionPlan.load(config,digest)
    if not previous:
        plan = replace(plan,breeze=45)
    from .chat import normalized
    prompt = normalized(text)
    if re.search(r"\d\.\d+秒",prompt):
        raise ValueError("秒数は整数で指定してください。")
    try:
        plan = acting(plan,prompt)
    except ValueError:
        if not re.fullmatch(r"(?:待機(?:モーション|アニメ)?|動画|再生成|別案)(?:を?作って|を?作成)?",prompt):
            raise
    return Request(text+"  "+describe(plan),None,plan.seconds,24,str(output),
                   engine="portrait",reference=str(reference),plan=plan)
