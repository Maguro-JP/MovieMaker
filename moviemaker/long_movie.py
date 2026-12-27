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

from . import fine_choice, one_cut
from .ai_movie import generate
from .atomic_output import atomic_output, publish_new_file
from .cutting import run_ffmpeg
from .disposal import own_work
from .media_check import require_decodable_video
from .save_location import system_temp

TEXT = ("turbo", "wan14", "wan")  # 文章だけで作れる生成モデル
GOES_ON = ("wan22", "ltx")        # 資料絵を最初のコマにする生成モデル。前の場面の最後のコマを渡せば、続きになる
ENGINES = (*TEXT, *GOES_ON, "vace")
LONGEST = 180   # 頼める長さ（秒）
LONGEST_FROM_PICTURE = 60  # 資料絵から続けて作る長さ。続けるほど、元の絵から少しずつ離れる
CLIP = 5        # 1 場面の長さの上限（秒）
SHORTEST = 2    # これより短い場面は、何が起きたかが見えない
WHOLE = {"turbo": 10, "ltx": 10}  # 出来事が 1 つなら、ここまでは分けずに作れる生成モデル（AI 作画は、1 枚の絵の中でカメラを動かす）
# 同じ出来事を続けて映すときの、カメラの置き方。映画と同じに、広く見せてから寄る
VIEWS = ("", "クローズアップ", "遠景", "横からの構図", "俯瞰", "正面")

_LEADS = re.compile(r"^\s*(?:その後|そのあと|それから|次に|つぎに|続いて|やがて|最後に|さいごに|そして|すると|まず|はじめに|最初に"
                    r"|and then|then|after that|finally|next)(?![なのもるを])[、,\s]*", re.I)
_SETTING = re.compile(r"(?:に|く|と)して(?:ください|ほしい)?$")  # 夜にして、明るくして。作り直しに足した変え方
_CLAUSE = re.compile(r"[、。，．！？!?\n]+|(?<=[てで])(?=その後|そのあと|それから|次に|続いて|やがて|最後に)|,\s+|\.(?=\s|$)|;")
_ACTS = re.compile(r"(?:[うくぐすつぬぶむる]|[いきぎしちにびみり]|[えけげせてでねべめれ]|した|った|んだ|いた|いだ|えた|けた|せた|てた|めた|れた|べた|げた|きた|ちた|びた|みた|りた)$")
_TOGETHER = re.compile(r"(?:ながら|つつ|まま|ように|ために|ので|から|けど|けれど|とき|時|ところ)$")
_LOOK = re.compile(r"(?:風|調|画質|雰囲気|アニメ|実写|映画|構図|照明|光|ライティング|スタイル|高画質|リアル|に|で)$")
_SUBJECT = re.compile(r"^(.{1,24}?)(?:が(?![るっりら])|は(?!し|い|や))")

_ENGLISH_SUBJECT = re.compile(r"^((?:an?|the|two|three|my|his|her)(?:\s+[a-z-]+){1,4}?)\s+(?:is|are|[a-z]+s)\s", re.I)


def _clauses(prompt):
    """（句, 出来事か）の並び。出来事でない句は、場所や画風の説明。"""
    out = []
    english = not re.search("[ぁ-んァ-ヶ一-龥]", prompt)
    for part in _CLAUSE.split(prompt):
        lead = _LEADS.match(part)
        text = part[lead.end():].strip() if lead else part.strip()
        if not text:
            continue
        act = len(text.split()) >= 3 if english else not _SETTING.search(text) and (bool(lead) or bool(_ACTS.search(text)) and not _TOGETHER.search(text) and not _LOOK.search(text))
        out.append((text, act))
    return out


def scenes(prompt):
    """prompt を、続けて起きる出来事ごとの指示に分ける。1 つの画面に映る物（犬が走り、鳥が飛ぶ）は、分けない。"""
    clauses = _clauses(prompt)
    count, _ = one_cut.scenes(prompt)
    # 「目を覚ます。立ち上がる。」のように、主語を省いて続く文は、同じ人の、次の出来事
    follows = [text for text in re.split(r"[。！？\n]+", prompt)[1:] if text.strip() and _ACTS.search(text) and not re.search("[がは]", text) and not _SETTING.search(text)]
    if count < 2 and not follows:
        return [prompt]
    setting, events, waiting, english = [], [], [], prompt.isascii()
    for text, act in clauses:
        if act:
            events.append("、".join([*waiting, text]))
            waiting = []
        elif _TOGETHER.search(text) or english:
            waiting.append(text)
        else:
            setting.append(text)
    if len(events) < 2:
        return [prompt]
    if waiting:
        events[-1] += (", then " if english else "、") + "、".join(waiting)
    # 日本語は、2 つ目からの主語を省く。場面は別々に作るので、書かないと、別の人になるか、誰も映らない
    subject, told = "", []
    for event in events:
        if found := _SUBJECT.match(event) or _ENGLISH_SUBJECT.match(event):
            subject = found[1]
            told.append(event)
        else:
            told.append(f"{subject}{' ' if subject.isascii() else 'が'}{event}" if subject else event)
    return ["、".join([event, *setting]) for event in told]


def longest(engine):
    return LONGEST if engine in TEXT else LONGEST_FROM_PICTURE


def read(text, engine="turbo", fit=False):
    """依頼の文から（秒数, 指示）を読む。長さが書かれていなければ、出来事 1 つに 4 秒ずつ取る。fit は chat_video.video_prompt と同じ。"""
    from .chat_video import video_prompt
    seconds, prompt = video_prompt(text, longest(engine), None, fit)
    return seconds or min(LONGEST, 4 * len(scenes(prompt))), prompt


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
    name = sha256(json.dumps([marks, parts], ensure_ascii=False, default=str, sort_keys=True).encode()).hexdigest()[:8]
    folder = Path(system_temp()) / f"moviemaker-long-{name}"
    folder.mkdir(parents=True, exist_ok=True)
    return own_work(folder)


def make(req, destination, check, stage, preview=None):
    """req の動画を destination に作り、表紙の絵を返す。"""
    parts = split(req.prompt, req.seconds, req.engine)
    if len(parts) == 1:
        return generate(req, destination, check, stage, preview)
    folder, poster, files = _keep(req, parts), None, []
    for at, (prompt, seconds) in enumerate(parts, 1):
        check()
        file = folder / f"clip-{at:02d}.mp4"
        reference = req.reference
        if files and req.engine in GOES_ON and not req.anchor:
            reference = str(_last(files[-1], folder / f"last-{at - 1:02d}.png"))
        head = f"場面 {at} / {len(parts)}"
        if _usable(file):
            stage(head, "前に作った場面を使います。")
        else:
            def one(tmp):
                nonlocal poster
                made = generate(replace(req, prompt=prompt, seconds=seconds, reference=reference), tmp, check,
                                lambda title, detail: stage(title if title in _KEPT_TITLES else f"{head}　{title}", detail), preview)
                poster = poster or made
            try:
                file.unlink(missing_ok=True)
                atomic_output(file, one, ".mp4", publish=publish_new_file)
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
    shutil.rmtree(folder, ignore_errors=True)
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
