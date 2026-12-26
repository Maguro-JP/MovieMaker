"""1 回で作るひと続きの動画に、続けて起きる場面がいくつも頼まれているかを見分け、作り始めるときの案内を決める。

動画モデルが 1 回で作るのは数秒のひと続きの映像で、AI 作画が描くのは 1 枚の絵。続きの場面は、出ないか、1 つの絵に混ざる。
待ったあとに気づくと待ち時間が無駄になるので、始めるときに伝える。迷う文では、伝えない側に倒す。
"""
import re

from .fine_choice import _ACTION

BUTTON = "この文で短編をつくる…"

# かぎかっこの中は、作品の名前やせりふのことが多い
_QUOTED = re.compile("「[^」]*」|『[^』]*』|\"[^\"]*\"")
_NEXT = r"(?:その後|そのあと|それから|次に|つぎに|続いて|やがて|最後に|さいごに)(?!も|なる|残)"
# 時間か場所が飛ぶ語。前にも後ろにも中身があるときだけ、別の場面と数える
_CUT = (r"(?:場面が(?:変わ|切り替わ)[^、。\n]*|シーンが(?:変わ|切り替わ)[^、。\n]*|翌朝|翌日|次の[日朝]|(?:数|[0-9０-９一二三四五六七八九十]+)(?:日|週間|[かヶカケ]月|年)後)")
_ENGLISH = r"(?:and then|then|after that|finally)\b"
_ENGLISH_CUT = r"(?:the next (?:day|morning)|cut to)\b"
_CLAUSES = re.compile(r"[、。，．！？\n]+|(?<=[てで])(?=" + _NEXT + r")|,|\.(?=\s|$)")
_STARTS = re.compile(rf"^\s*(?:(?P<cut>{_CUT}|{_ENGLISH_CUT})|{_NEXT}|{_ENGLISH})", re.I)
# 「歩く人、走る子ども」「犬が走り、鳥が飛ぶ」は、1 つの画面に一緒に映る。続けて起きる動作は、同じ主語のまま、動作で終わる句が並ぶ
_GOES_ON = re.compile(r"(?<!ながら)(?<!つつ)(?:[てでうくぐすつぬぶむるたきぎしちびみりいえけげせべめれ]|[a-z])$", re.I)
_SUBJECT = re.compile("[がは]")
# 続けて並ぶと別の場面になる、暮らしの動作。「座っている」「開いた窓」のような様子は、動作に数えない
_DAILY = re.compile(r"(?:起き|(?:顔|手|体|皿|服|車)を洗[っいう]|着替え|(?:ドア|扉|窓|箱|門)を(?:開け|閉め)|に入[っりる]|に座[っりる]|(?:外|家|旅|店|町|街)[をへに]出|"
                    r"[へに]行[っくき]|帰[っりる]|(?:に|と)出会|を見つけ|を拾[っいう]|に着[いくき]|眠りに(?:つ|落ち))")
_STATE = re.compile(r"て(?:い[るてた]?|おり)$")
_APPEARS = re.compile("が(?:現れ|あらわれ|登場[しす]|やって(?:来|き|く))")  # 途中から出る人や物


def scenes(prompt):
    """prompt に書かれた、続けて起きる場面の数と、時間か場所が飛ぶか。"""
    count, jumped, acts, filled = 1, False, 0, False
    for clause in _CLAUSES.split(_QUOTED.sub("〓", prompt)):
        clause = clause.strip()
        start = _STARTS.match(clause)
        if filled and (start or _APPEARS.search(clause)):
            count += 1
            jumped = jumped or bool(start and start["cut"])
        rest = clause[start.end():] if start else clause
        filled = filled or bool(re.search(r"\w", rest))
        if (_ACTION.search(rest) or _DAILY.search(rest) and not _STATE.search(rest)) and _GOES_ON.search(rest) and not (acts and _SUBJECT.search(rest)):
            acts += 1
    return max(count, acts), jumped


def note(prompt, engine, seconds):
    """作り始めるときに足す案内。1 回で作れる見込みの指示では空。"""
    count, jumped = scenes(prompt)
    # 数秒の動画でも、続いた 2 つの動作は入る。AI 作画は 1 枚の絵なので、2 つ目から出ない
    if count < 2 or not (jumped or count >= 3 or engine == "turbo" and re.search(_NEXT, _QUOTED.sub("", prompt))):
        return ""
    made = "描くのは 1 枚の絵" if engine == "turbo" else f"作るのは {seconds} 秒のひと続きの映像"
    return (f"続けて起きる場面が {count} つほど書かれています。この作り方で{made}なので、あとの場面は出ないか、混ざりやすくなります。"
            f"場面ごとに作ってつなぐなら、下の「{BUTTON}」を押してください（作りかけの動画は止めます）。")
