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

from . import fine_choice, one_cut, own_picture
from .ai_movie import generate
from .atomic_output import atomic_output, publish_new_file
from .cutting import run_ffmpeg
from .disposal import own_work
from .first_setup import rest_text
from .media_check import require_decodable_video
from .save_location import ready_work_folder, system_temp

TEXT = ("turbo", "wan14", "wan")  # 文章だけで作れる生成モデル
GOES_ON = ("wan22", "ltx")        # 資料絵を最初のコマにする生成モデル。前の場面の最後のコマを渡せば、続きになる
ENGINES = (*TEXT, *GOES_ON, "vace")
LONGEST = 180   # 頼める長さ（秒）
LONGEST_FROM_PICTURE = 60  # 資料絵から続けて作る長さ。続けるほど、元の絵から少しずつ離れる
CLIP = 5        # 1 場面の長さの上限（秒）
STOPPED = "できている場面は残っています。同じ文をもう一度送ると、続きから作ります。"
SHORTEST = 2    # これより短い場面は、何が起きたかが見えない
WHOLE = {"turbo": 10, "ltx": 10}  # 出来事が 1 つなら、ここまでは分けずに作れる生成モデル（AI 作画は、1 枚の絵の中でカメラを動かす）
# 同じ出来事を続けて映すときの、カメラの置き方。映画と同じに、広く見せてから寄る
VIEWS = ("", "クローズアップ", "遠景", "横からの構図", "俯瞰", "正面")

_LEADS = re.compile(r"^\s*(?:その後|そのあと|それから|次に|つぎに|続いて|やがて|最後に|さいごに|そして|すると|まず|はじめに|最初に|突然|急に|いきなり|ふと(?=[^い])"
                    r"|(?:and then|then|after that|finally|next|suddenly)\b)(?![なのもるを])[、,\s]*", re.I)
# 出来事ではなく、動画の全体に掛かる指定。作り直しに足した変え方（夜にして、雨を降らせて）と、カメラや背景
_WHOLE_MOVIE = re.compile(r"(?:に|く|と)して(?:ください|ほしい)?$|^(?:カメラ|背景|照明|画面|画角|構図|全体|アングル|視点|ズーム|パン)|^もっと|(?:さ|ら)せて(?:ください|ほしい)?$"
                          r"|を(?:追加して|削除して|変更して|強調して|足して|消して|増やして|減らして|変えて|替えて|外して|入れて|加えて)(?:ください|ほしい)?$")
_SENTENCE = re.compile(r"[。．！？!?\n]+|\.(?=\s|$)|;")
_CLAUSE = re.compile(r"[、，]+|(?<=[てで])(?=その後|そのあと|それから|次に|続いて|やがて|最後に)|,\s+")
_FIGURES = re.compile(r"(?:^|(?<=[\s　、。,，．.]))(?:長さは?[:：]?\s*)?[0-9０-９]+\s*(?:秒間?|fps|seconds?|secs?|s)(?:で|くらい|ぐらい|ほど)?[\s　。、.,]*$", re.I)
_BULLET = re.compile(r"^[ \t　]{0,8}(?:[・●■◆\-*]|[0-9０-９]{1,2}[.．)）、](?![0-9])|[①-⑳])", re.M)
_QUOTED = re.compile("「[^」]*」|『[^』]*』|\"[^\"]*\"")
_HELD = 0xF0000  # 台詞の代わりに置く文字。貼り付けた文にある絵文字の書体（U+E000 から）とは、重ならない
_ENDS = re.compile(r"(?:[うくぐすつぬぶむる]|[てで]|た|(?:ん|い)だ)$")      # 走る、走って、走った
_GOES_ON_WITH = re.compile(r"[をにがはへでと].*[いきぎしちにびみりえけげせてねべめれ]$")  # 旗を立て、月面を歩き。文の途中でだけ、出来事と読む（夕焼け、は物の名前）
_TOGETHER = re.compile(r"(?:ながら|つつ|まま|ように|ために|ので|から|けど|けれど|とき|時|ところ)$")
_LOOK = re.compile(r"(?:風|調|画質|雰囲気|アニメ|実写|映画|構図|照明|光|ライティング|スタイル|高画質|リアル|に|(?<![んい])で)$")
_SUBJECT = re.compile(r"^(.{1,24}?)(?:が(?![るっりら])|は(?!し|い|や))")
# 主役の周りで起きること。続く文の主役にはならず、起きている間も、主役は画面にいる
_AROUND = re.compile(r"(?:雨|雪|風|嵐|雷|霧|雲|空|日|夕日|朝日|太陽|月|星|虹|花火|光|明かり|照明|電気|煙|湯気|炎|火|音|波|桜|花びら|落ち葉"
                     r"|目|瞳|髪|手|足|腕|尻尾|しっぽ|耳|翼|羽|涙|口|顔|表情|ドア|扉|窓|幕)$")
_NOBODY = re.compile(r"^(?:誰|だれ|何|なに)も")  # 誰もいない。主語は足せない
_NAMED = re.compile(r"(?:[うくぐすつぬぶむる]|た)([^ぁ-ん、]{1,12})$")  # コーヒーを淹れるバリスタ。物の名前で終わる文も、初めの場面になる
_NUMBERED = re.compile(r"\s{1,3}(?=[0-9０-９]{1,2}[.．)）](?![0-9]))")
_TIME_PASSES = re.compile(r"^(?:朝|昼|夕方|夜|夜明け|日暮れ|春|夏|秋|冬|明るく|暗く|静かに|晴れ)(?:に|と)?(?:なる|なって|なった|変わる)")
_PRONOUN = re.compile(r"^(?:彼女|彼ら|彼|それら|それ|その子|この子|みんな|全員)(?=[がは])")
_ENGLISH_SUBJECT = re.compile(r"^((?:an?|the|two|three|my|his|her)(?:\s+[a-z-]+){1,4}?)\s+(?:is|are|[a-z]+s)(?=\s|$)", re.I)
_ENGLISH_PRONOUN = re.compile(r"^(?:it|he|she|they)\s+", re.I)


def _sentence(text, english):
    """1 つの文を、（出来事の並び, 全体に掛かる説明の並び）に分ける。"""
    if not english and _WHOLE_MOVIE.search(text) and not _LEADS.match(text) and "、" not in text:
        return [], [text]
    if not english and _NAMED.search(text) and one_cut.scenes(text)[0] < 2 and not _LEADS.match(text):
        return [text], []
    clauses = [part.strip() for part in _CLAUSE.split(text) if part.strip()]
    many = not english and one_cut.scenes(text)[0] > 1
    events, around, waiting, before = [], [], [], ""
    for at, clause in enumerate(clauses):
        lead = _LEADS.match(clause)
        told = clause[lead.end():].strip() if lead else clause
        if not told:
            continue
        last = at == len(clauses) - 1
        if english:
            act = bool(lead or _ENGLISH_SUBJECT.match(told) or _ENGLISH_PRONOUN.match(told))
        elif lead:
            act = True
        else:
            act = not (_WHOLE_MOVIE.search(told) or _TOGETHER.search(told) or _LOOK.search(told)) and bool(
                _ENDS.search(told) or last and told.endswith(("ない", "ません", "ます")) or not last and _GOES_ON_WITH.search(told))
        if not act:
            (waiting if _TOGETHER.search(told) or english else around).append(told)
            continue
        whole = "、".join([*waiting, told])
        waiting = []
        # 1 つの画面に映る物（犬が走り、鳥が飛ぶ）と、動作の様子（髪をなびかせて、走る）は、分けない
        apart = lead or many or english or (not _SUBJECT.search(told) and not re.search("(?<![立当捨建育慌撫茹])[てで]$", before))
        if events and not apart:
            events[-1] += "、" + whole
        else:
            events.append(whole)
        before = told
    if waiting and events:
        events[-1] += (", " if english else "、") + "、".join(waiting)
        waiting = []
    return events, [*around, *waiting]


def _place_of(subject):
    """「夜の街を車」を「夜の街で車」にする。次の場面でも、同じ場所にいる。"""
    return re.sub(r"^(.+)[をに](?=[^をにで]+$)", r"\1で", subject)


def _with_subjects(events, english):
    """2 つ目からの出来事に、省かれた主語を足す。場面は別々に作るので、書かないと、別の人になるか、誰も映らない。"""
    main, told = "", []
    for event in events:
        if english:
            if found := _ENGLISH_SUBJECT.match(event):
                main = found[1]
            elif main:
                event = f"{main} {_ENGLISH_PRONOUN.sub('', event)}"
            told.append(event)
            continue
        if main and not _PRONOUN.match(main + "が"):
            event = _PRONOUN.sub(lambda _found: main, event)
        found = _SUBJECT.match(event)
        if named := _NAMED.search(event):
            main = named[1]
            told.append(event)
        elif _TIME_PASSES.match(event) or _NOBODY.match(event) or found and _AROUND.search(found[1]):
            told.append(f"{event}、{main}" if main else event)
        elif found:
            main = _place_of(found[1])
            told.append(event)
        else:
            told.append(f"{main}が{event}" if main else event)
    return told


def scenes(prompt):
    """prompt を、続けて起きる出来事ごとの指示に分ける。1 つなら、書かれたままを返す。"""
    said = []

    def hide(found):  # 台詞の中の句読点で、場面を分けない
        said.append(found[0])
        return chr(_HELD + len(said) - 1)
    text = _QUOTED.sub(hide, prompt)
    if re.match(r"\s*[1１][.．)）]", text):
        text = _NUMBERED.sub("\n", text)
    text = _BULLET.sub("", text)
    while (cut := _FIGURES.sub("", text)) != text:  # 終わりに書かれた秒数と fps は、もう読んである
        text = cut
    english = not re.search("[ぁ-んァ-ヶ一-龥]", prompt)
    events, whole = [], []
    for sentence in _SENTENCE.split(text):
        if _FIGURES.sub("", sentence).strip():
            made, around = _sentence(_FIGURES.sub("", sentence).strip(), english)
            events += made
            whole += around
    if len(events) < 2:
        return [prompt]
    told = [(", " if english else "、").join([event, *whole]) for event in _with_subjects(events, english)]
    return [re.sub("[\U000f0000-\U0010ffff]", lambda found: said[ord(found[0]) - _HELD] if ord(found[0]) - _HELD < len(said) else found[0], event) for event in told]


def longest(engine):
    return LONGEST if engine in TEXT else LONGEST_FROM_PICTURE


def read(text, engine="turbo", fit=False):
    """依頼の文から（秒数, 指示）を読む。長さが書かれていなければ、出来事 1 つに 4 秒ずつ取る。fit は chat_video.video_prompt と同じ。"""
    from .chat_video import video_prompt
    seconds, prompt = video_prompt(text, longest(engine), None, fit)
    return seconds or min(longest(engine), 4 * len(scenes(prompt))), prompt


def split(prompt, seconds, engine):
    """（指示, 秒数）の並び。1 回で作れる物は 1 つだけになる。"""
    events = scenes(prompt)
    if engine not in ENGINES or seconds <= (WHOLE.get(engine, CLIP) if len(events) == 1 else CLIP):
        return [(prompt, seconds)]
    count = max(-(-seconds // CLIP), min(len(events), seconds // SHORTEST))
    if len(events) > count:  # 書かれた出来事を捨てずに、短い動画に収める
        step = len(events) / count
        events = ["。".join(events[int(at * step):int((at + 1) * step)]) for at in range(count)]
    shares = [count // len(events) + (at < count % len(events)) for at in range(len(events))]
    views = VIEWS if engine in TEXT else ("",)  # 資料絵の続きでは、カメラを切り替えると、つながらない
    parts = ["。".join(filter(None, (event, views[at % len(views)]))) for event, share in zip(events, shares) for at in range(share)]
    return [(part, seconds // count + (at < seconds % count)) for at, part in enumerate(parts)]


def plan_note(req):
    """作り始めるときに伝える、場面の分け方。1 回で作るときは空。"""
    parts = split(req.prompt, req.seconds, req.engine)
    if len(parts) == 1:
        return ""
    rows = [f"{at}. {text}（{seconds}秒）" for at, (text, seconds) in enumerate(parts, 1)]
    return f"{len(parts)} 場面に分けて作り、1 本の動画につなぎます。\n" + "\n".join(rows)


def _keep(req, parts):
    """できた場面を置く所。途中で止めても、同じ依頼なら続きから作れるように、依頼の中身から名前を決める。"""
    marks = {name: value for name, value in vars(req).items() if name != "destination"}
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


def forget(req):
    """動画を保存し終えたあとに、場面を消す。保存に失敗したときに、もう一度つなぐだけで済むように、それまでは残す。"""
    if folder := _joined.pop((req.destination, req.prompt), None):
        shutil.rmtree(folder, ignore_errors=True)


def make(req, destination, check, stage, preview=None):
    folder = _keep(req, split(req.prompt, req.seconds, req.engine))
    try:
        with own_picture.kept():  # 作っている間に「絵」の欄を替えても、この動画は、同じモデルで描き終える
            poster = _make(req, destination, check, stage, preview, folder)
            _joined[req.destination, req.prompt] = folder
            return poster
    except BaseException:
        if not _cleaned_later(folder):
            shutil.rmtree(folder, ignore_errors=True)
        raise


def _make(req, destination, check, stage, preview, folder):
    """req の動画を destination に作り、表紙の絵を返す。"""
    parts = split(req.prompt, req.seconds, req.engine)
    if len(parts) == 1:
        return generate(req, destination, check, stage, preview)
    folder.mkdir(parents=True, exist_ok=True)
    own_work(folder)
    poster, files = None, []
    spent = made_seconds = 0  # この回に作った場面の、かかった時間と、動画の長さ
    for at, (prompt, seconds) in enumerate(parts, 1):
        check()
        file = folder / f"clip-{at:02d}.mp4"
        reference = req.reference
        # 同じ指示が続く所は、シードを変える。同じままだと、同じ映像が繰り返される
        seed = (req.seed + sum(text == prompt for text, _ in parts[:at - 1])) % 2 ** 31
        if files and req.engine in GOES_ON and not req.anchor:
            reference = str(_last(files[-1], folder / f"last-{at - 1:02d}.png"))
        head = f"場面 {at} / {len(parts)}"
        if made_seconds and spent > 10 * (at - 1):  # すぐに終わる物では、目安を出さない
            left = sum(length for _, length in parts[at - 1:])
            head += f"（ここから全部で 約 {rest_text(spent / made_seconds * left)}）"
        if _usable(file):
            stage(head, "前に作った場面を使います。")
        else:
            def one(tmp):
                nonlocal poster
                made = generate(replace(req, prompt=prompt, seconds=seconds, reference=reference, seed=seed), tmp, check,
                                lambda title, detail: stage(title if title in _KEPT_TITLES else f"{head}　{title}", detail), preview)
                poster = made if at == 1 else poster
            began = time.monotonic()
            try:
                file.unlink(missing_ok=True)
                atomic_output(file, one, ".mp4", publish=publish_new_file)
                spent += time.monotonic() - began
                made_seconds += seconds
            except Exception as exc:
                if at > 1 and type(exc).__name__ != "Stopped":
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
